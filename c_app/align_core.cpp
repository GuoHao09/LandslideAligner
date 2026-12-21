#include "align_core.h"
#include "ba_solver.h"
#include "displacement_report.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cwctype>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <windows.h>

#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace {

static std::wstring utf8_to_wide(const std::string &s) {
    if (s.empty()) return std::wstring();
    int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int)s.size(), nullptr, 0);
    std::wstring w(n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int)s.size(), &w[0], n);
    return w;
}

static std::string wide_to_utf8(const std::wstring &w) {
    if (w.empty()) return std::string();
    int n = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), (int)w.size(), nullptr, 0, nullptr, nullptr);
    std::string s(n, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.c_str(), (int)w.size(), &s[0], n, nullptr, nullptr);
    return s;
}

static void mkdir_recursive_w(const std::wstring &path) {
    if (path.empty()) return;
    size_t pos = 0;
    while (pos < path.size()) {
        size_t next = path.find_first_of(L"\\/", pos);
        std::wstring sub = (next == std::wstring::npos) ? path : path.substr(0, next);
        if (sub.size() >= 2 && !(sub.size() == 2 && sub[1] == L':')) {
            CreateDirectoryW(sub.c_str(), nullptr);
        }
        if (next == std::wstring::npos) break;
        pos = next + 1;
    }
}

static std::wstring path_basename(const std::wstring &p) {
    size_t pos = p.find_last_of(L"\\/");
    return (pos == std::wstring::npos) ? p : p.substr(pos + 1);
}

static std::wstring path_stem(const std::wstring &p) {
    std::wstring base = path_basename(p);
    size_t dot = base.find_last_of(L'.');
    return (dot == std::wstring::npos) ? base : base.substr(0, dot);
}

static std::wstring path_join(const std::wstring &a, const std::wstring &b) {
    if (a.empty()) return b;
    if (a.back() == L'\\' || a.back() == L'/') return a + b;
    return a + L"\\" + b;
}

static cv::Mat imread_w(const std::wstring &path, int flags) {
    FILE *fp = _wfopen(path.c_str(), L"rb");
    if (!fp) return cv::Mat();
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (sz <= 0) {
        fclose(fp);
        return cv::Mat();
    }
    std::vector<uchar> buf((size_t)sz);
    size_t rd = fread(buf.data(), 1, (size_t)sz, fp);
    fclose(fp);
    if (rd != (size_t)sz) return cv::Mat();
    return cv::imdecode(buf, flags);
}

static bool imwrite_w(const std::wstring &path, const cv::Mat &img, int fmt) {
    std::string ext = ".png";
    std::vector<int> params;
    if (fmt == ALIGN_FMT_PNG) {
        ext = ".png";
        params = {cv::IMWRITE_PNG_COMPRESSION, 3};
    } else if (fmt == ALIGN_FMT_JPG) {
        ext = ".jpg";
        params = {cv::IMWRITE_JPEG_QUALITY, 95};
    } else if (fmt == ALIGN_FMT_TIF) {
        ext = ".tif";
    }
    std::vector<uchar> buf;
    if (!cv::imencode(ext, img, buf, params)) return false;
    FILE *fp = _wfopen(path.c_str(), L"wb");
    if (!fp) return false;
    size_t wr = fwrite(buf.data(), 1, buf.size(), fp);
    fclose(fp);
    return wr == buf.size();
}

static bool normalize_box(const AlignBox &in, int w, int h, AlignBox &out) {
    int x1 = std::min(in.x1, in.x2);
    int x2 = std::max(in.x1, in.x2);
    int y1 = std::min(in.y1, in.y2);
    int y2 = std::max(in.y1, in.y2);
    x1 = std::max(0, std::min(w - 1, x1));
    x2 = std::max(0, std::min(w, x2));
    y1 = std::max(0, std::min(h - 1, y1));
    y2 = std::max(0, std::min(h, y2));
    if (x2 - x1 < 4 || y2 - y1 < 4) return false;
    out = {x1, y1, x2, y2};
    return true;
}

static double vec_median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    size_t mid = v.size() / 2;
    std::nth_element(v.begin(), v.begin() + (ptrdiff_t)mid, v.end());
    double m = v[mid];
    if (v.size() % 2 == 0) {
        double m2 = *std::max_element(v.begin(), v.begin() + (ptrdiff_t)mid);
        return 0.5 * (m + m2);
    }
    return m;
}

static double vec_percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    double idx = (p / 100.0) * (double)(v.size() - 1);
    size_t lo = (size_t)std::floor(idx);
    size_t hi = std::min(v.size() - 1, lo + 1);
    double t = idx - (double)lo;
    return v[lo] * (1.0 - t) + v[hi] * t;
}

static cv::Mat compute_rootsift(const cv::Mat &des) {
    if (des.empty()) return cv::Mat();
    cv::Mat f;
    des.convertTo(f, CV_32F);
    for (int r = 0; r < f.rows; ++r) {
        float *row = f.ptr<float>(r);
        float sum = 1e-7f;
        for (int c = 0; c < f.cols; ++c) sum += std::fabs(row[c]);
        float inv = 1.0f / sum;
        for (int c = 0; c < f.cols; ++c) row[c] = std::sqrt(std::max(0.0f, row[c] * inv));
    }
    return f;
}

static std::vector<cv::Point2d> undistort_pts(
    const std::vector<cv::Point2d> &pts, const cv::Mat &K, const cv::Mat &D
) {
    if (pts.empty()) return {};
    std::vector<cv::Point2d> out;
    cv::undistortPoints(pts, out, K, D, cv::noArray(), K);
    return out;
}

static cv::Point2d project_radial(
    const cv::Vec3d &Xc, double f, double cx, double cy, double k1, double k2
) {
    double z = std::max(1e-6, Xc[2]);
    double x = Xc[0] / z;
    double y = Xc[1] / z;
    double r2 = x * x + y * y;
    double rad = 1.0 + k1 * r2 + k2 * r2 * r2;
    return cv::Point2d(f * x * rad + cx, f * y * rad + cy);
}

static std::vector<cv::Point> poly_to_cv(const AlignPolygon &p, double dx = 0.0, double dy = 0.0) {
    std::vector<cv::Point> pts;
    pts.reserve((size_t)std::max(0, p.n_pts));
    for (int i = 0; i < p.n_pts && i < ALIGN_MAX_POLY_PTS; ++i) {
        pts.emplace_back(
            (int)std::llround((double)p.pts[i].x - dx),
            (int)std::llround((double)p.pts[i].y - dy)
        );
    }
    return pts;
}

static void fill_poly_mask(cv::Mat &mask, const AlignPolygon &p, double dx, double dy, uchar val) {
    if (p.n_pts < 3) return;
    AlignBox rc;
    if (dx == 0.0 && dy == 0.0 && align_polygon_is_rect(&p, &rc)) {
        int x1 = std::max(0, std::min(mask.cols, rc.x1));
        int y1 = std::max(0, std::min(mask.rows, rc.y1));
        int x2 = std::max(0, std::min(mask.cols, rc.x2));
        int y2 = std::max(0, std::min(mask.rows, rc.y2));
        if (x2 > x1 && y2 > y1) {
            mask(cv::Rect(x1, y1, x2 - x1, y2 - y1)).setTo(val);
        }
        return;
    }
    std::vector<std::vector<cv::Point>> polys = { poly_to_cv(p, dx, dy) };
    cv::fillPoly(mask, polys, cv::Scalar(val));
}

static void estimate_coarse_shift(
    const cv::Mat &gray1,
    const cv::Mat &grayk,
    const std::vector<AlignPolygon> &sensor_masks,
    double &out_dx,
    double &out_dy
) {
    int h = gray1.rows, w = gray1.cols;
    cv::Mat mask(h, w, CV_8UC1, cv::Scalar(255));
    for (const auto &p : sensor_masks) {
        fill_poly_mask(mask, p, 0.0, 0.0, 0);
    }
    auto sift = cv::SIFT::create(4000);
    std::vector<cv::KeyPoint> k1, kk;
    cv::Mat d1, dk;
    sift->detectAndCompute(gray1, mask, k1, d1);
    sift->detectAndCompute(grayk, mask, kk, dk);
    if (d1.empty() || dk.empty() || k1.size() < 10 || kk.size() < 10) {
        out_dx = 0.0; out_dy = 0.0;
        return;
    }
    cv::BFMatcher bf(cv::NORM_L2);
    std::vector<std::vector<cv::DMatch>> raw;
    bf.knnMatch(dk, d1, raw, 2);
    std::vector<cv::Point2d> dp;
    for (const auto &pair : raw) {
        if (pair.size() == 2 && pair[0].distance < 0.72f * pair[1].distance) {
            const auto &p1 = k1[pair[0].trainIdx].pt;
            const auto &pk = kk[pair[0].queryIdx].pt;
            dp.emplace_back(p1.x - pk.x, p1.y - pk.y);
        }
    }
    if (dp.size() < 8) {
        out_dx = 0.0; out_dy = 0.0;
        return;
    }
    std::mt19937 rng(0);
    std::uniform_int_distribution<size_t> dist(0, dp.size() - 1);
    double tol = std::max(12.0, 0.0065 * w);
    int best_cnt = 0;
    double best_x = 0.0, best_y = 0.0;
    for (int it = 0; it < 300; ++it) {
        cv::Point2d c = dp[dist(rng)];
        int cnt = 0;
        for (const auto &p : dp) {
            if (std::hypot(p.x - c.x, p.y - c.y) < tol) cnt++;
        }
        if (cnt > best_cnt) {
            best_cnt = cnt;
            std::vector<double> xs, ys;
            xs.reserve((size_t)cnt); ys.reserve((size_t)cnt);
            for (const auto &p : dp) {
                if (std::hypot(p.x - c.x, p.y - c.y) < tol) {
                    xs.push_back(p.x);
                    ys.push_back(p.y);
                }
            }
            best_x = vec_median(std::move(xs));
            best_y = vec_median(std::move(ys));
        }
    }
    out_dx = best_x;
    out_dy = best_y;
}

static cv::Mat make_static_mask(
    int h, int w,
    const AlignPolygon &subject_poly,
    const std::vector<AlignPolygon> &sensor_masks,
    const std::vector<AlignPolygon> &scene_masks,
    double dx_from_ref,
    double dy_from_ref
) {
    cv::Mat mask(h, w, CV_8UC1, cv::Scalar(255));
    for (const auto &p : sensor_masks) {
        fill_poly_mask(mask, p, 0.0, 0.0, 0);
    }
    fill_poly_mask(mask, subject_poly, dx_from_ref, dy_from_ref, 0);
    for (const auto &p : scene_masks) {
        fill_poly_mask(mask, p, dx_from_ref, dy_from_ref, 0);
    }
    return mask;
}

static void extract_grid_rootsift(
    const cv::Mat &gray,
    const cv::Mat &mask,
    int nx, int ny, int per_cell,
    std::vector<cv::Point2d> &out_pts,
    cv::Mat &out_des
) {
    out_pts.clear();
    int h = gray.rows, w = gray.cols;
    int cw = w / nx, ch = h / ny;
    auto sift = cv::SIFT::create(per_cell * 2, 3, 0.01);
    std::vector<cv::Mat> des_parts;
    for (int iy = 0; iy < ny; ++iy) {
        for (int ix = 0; ix < nx; ++ix) {
            int x0 = ix * cw;
            int x1 = (ix == nx - 1) ? w : (ix + 1) * cw;
            int y0 = iy * ch;
            int y1 = (iy == ny - 1) ? h : (iy + 1) * ch;
            cv::Rect rc(x0, y0, x1 - x0, y1 - y0);
            cv::Mat m = mask(rc);
            if (cv::mean(m)[0] < 3.0) continue;
            std::vector<cv::KeyPoint> kp;
            cv::Mat des;
            sift->detectAndCompute(gray(rc), m, kp, des);
            if (kp.empty() || des.empty()) continue;
            std::vector<int> order(kp.size());
            std::iota(order.begin(), order.end(), 0);
            std::sort(order.begin(), order.end(), [&](int a, int b) {
                return kp[a].response > kp[b].response;
            });
            int take = std::min((int)kp.size(), per_cell);
            cv::Mat sub_des(take, des.cols, des.type());
            for (int t = 0; t < take; ++t) {
                int idx = order[t];
                out_pts.emplace_back(kp[idx].pt.x + x0, kp[idx].pt.y + y0);
                des.row(idx).copyTo(sub_des.row(t));
            }
            des_parts.push_back(sub_des);
        }
    }
    if (des_parts.empty()) {
        out_des.release();
        return;
    }
    cv::Mat merged;
    cv::vconcat(des_parts, merged);
    out_des = compute_rootsift(merged);
}

struct UnionFind {
    std::unordered_map<uint64_t, uint64_t> parent;
    static uint64_t key(int cam, int kp) {
        return ((uint64_t)(uint32_t)cam << 32) | (uint32_t)kp;
    }
    uint64_t find(uint64_t x) {
        auto it = parent.find(x);
        if (it == parent.end()) {
            parent[x] = x;
            return x;
        }
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    }
    void unite(uint64_t a, uint64_t b) {
        uint64_t ra = find(a), rb = find(b);
        if (ra != rb) parent[rb] = ra;
    }
};

static std::vector<std::pair<int, int>> compute_pair_list(int n) {
    std::set<std::pair<int, int>> pairs;
    if (n <= 10) {
        for (int i = 0; i < n; ++i)
            for (int j = i + 1; j < n; ++j)
                pairs.emplace(i, j);
    } else {
        for (int k = 1; k < n; ++k) pairs.emplace(0, k);
        for (int i = 0; i < n; ++i) {
            if (i + 1 < n) pairs.emplace(i, i + 1);
            if (i + 2 < n) pairs.emplace(i, i + 2);
        }
        int nk = std::min(6, n);
        std::vector<int> kfs;
        for (int i = 0; i < nk; ++i) {
            kfs.push_back((int)std::llround((double)i * (n - 1) / (nk - 1)));
        }
        for (size_t a = 0; a < kfs.size(); ++a) {
            for (size_t b = a + 1; b < kfs.size(); ++b) {
                int i = std::min(kfs[a], kfs[b]);
                int j = std::max(kfs[a], kfs[b]);
                if (i != j) pairs.emplace(i, j);
            }
        }
    }
    return std::vector<std::pair<int, int>>(pairs.begin(), pairs.end());
}

static bool triangulate_multiview(
    const std::vector<std::tuple<int, double, double>> &obs,
    const cv::Mat &K,
    const std::vector<cv::Mat> &Rs,
    const std::vector<cv::Mat> &ts,
    cv::Vec3d &out_X
) {
    int n = (int)obs.size();
    cv::Mat A(2 * n, 4, CV_64F);
    for (int i = 0; i < n; ++i) {
        int c = std::get<0>(obs[i]);
        double u = std::get<1>(obs[i]);
        double v = std::get<2>(obs[i]);
        cv::Mat Rt(3, 4, CV_64F);
        Rs[c].copyTo(Rt(cv::Rect(0, 0, 3, 3)));
        ts[c].reshape(1, 3).copyTo(Rt(cv::Rect(3, 0, 1, 3)));
        cv::Mat P = K * Rt;
        for (int j = 0; j < 4; ++j) {
            A.at<double>(2 * i, j) = u * P.at<double>(2, j) - P.at<double>(0, j);
            A.at<double>(2 * i + 1, j) = v * P.at<double>(2, j) - P.at<double>(1, j);
        }
    }
    cv::Mat w, u_m, vt;
    cv::SVD::compute(A, w, u_m, vt, cv::SVD::MODIFY_A);
    double h3 = vt.at<double>(3, 3);
    if (std::fabs(h3) < 1e-9) return false;
    out_X = cv::Vec3d(vt.at<double>(3, 0) / h3, vt.at<double>(3, 1) / h3, vt.at<double>(3, 2) / h3);
    return std::isfinite(out_X[0]) && std::isfinite(out_X[1]) && std::isfinite(out_X[2]);
}

static cv::Vec3d cam_center(const cv::Mat &R, const cv::Mat &t) {
    cv::Mat C = -R.t() * t.reshape(1, 3);
    return cv::Vec3d(C.at<double>(0), C.at<double>(1), C.at<double>(2));
}

static double tri_angle_deg(const cv::Vec3d &X, const cv::Vec3d &C1, const cv::Vec3d &C2) {
    cv::Vec3d v1 = X - C1, v2 = X - C2;
    double n1 = cv::norm(v1), n2 = cv::norm(v2);
    if (n1 < 1e-9 || n2 < 1e-9) return 0.0;
    double cos_a = std::max(-1.0, std::min(1.0, v1.dot(v2) / (n1 * n2)));
    return std::acos(cos_a) * (180.0 / 3.14159265358979323846);
}

static double reproj_err_und(
    const cv::Vec3d &X, const cv::Mat &R, const cv::Mat &t, const cv::Mat &K, const cv::Point2d &uv
) {
    cv::Mat Xm = (cv::Mat_<double>(3, 1) << X[0], X[1], X[2]);
    cv::Mat Xc = R * Xm + t.reshape(1, 3);
    double z = Xc.at<double>(2);
    if (z <= 1e-6) return 1e9;
    cv::Mat p = K * Xc;
    double px = p.at<double>(0) / p.at<double>(2);
    double py = p.at<double>(1) / p.at<double>(2);
    return std::hypot(px - uv.x, py - uv.y);
}

static void compute_spatial_weights(
    int n_cams, int img_w, int img_h,
    const std::vector<int> &obs_cam,
    const std::vector<double> &obs_uv,
    std::vector<double> &w_obs
) {
    size_t n_obs = obs_cam.size();
    w_obs.assign(n_obs, 1.0);
    const int gx = 4, gy = 3;
    for (int c = 0; c < n_cams; ++c) {
        int counts[gx * gy] = {0};
        for (size_t i = 0; i < n_obs; ++i) {
            if (obs_cam[i] != c) continue;
            int bx = std::max(0, std::min(gx - 1, (int)(obs_uv[2 * i] / img_w * gx)));
            int by = std::max(0, std::min(gy - 1, (int)(obs_uv[2 * i + 1] / img_h * gy)));
            counts[by * gx + bx]++;
        }
        for (size_t i = 0; i < n_obs; ++i) {
            if (obs_cam[i] != c) continue;
            int bx = std::max(0, std::min(gx - 1, (int)(obs_uv[2 * i] / img_w * gx)));
            int by = std::max(0, std::min(gy - 1, (int)(obs_uv[2 * i + 1] / img_h * gy)));
            int cnt = std::max(counts[by * gx + bx], 8);
            w_obs[i] = 1.0 / std::sqrt((double)cnt);
        }
    }
    double mean_w = 0.0;
    for (double v : w_obs) mean_w += v;
    mean_w /= std::max<size_t>(1, w_obs.size());
    if (mean_w > 1e-12) {
        for (double &v : w_obs) v /= mean_w;
    }
}

static void build_remap_3d(
    int w, int h,
    const cv::Mat &K, const cv::Mat &D,
    const cv::Mat &R, const cv::Mat &t,
    const double quad_coef[6],
    bool is_ref,
    double z_min, double z_max,
    cv::Mat &map_x, cv::Mat &map_y
) {
    map_x.create(h, w, CV_32FC1);
    map_y.create(h, w, CV_32FC1);
    float f = (float)K.at<double>(0, 0);
    float cx = (float)K.at<double>(0, 2);
    float cy = (float)K.at<double>(1, 2);
    float k1 = (float)D.at<double>(0);
    float k2 = (float)D.at<double>(1);
    float inv_f = 1.0f / f;

    float R00 = (float)R.at<double>(0, 0), R01 = (float)R.at<double>(0, 1), R02 = (float)R.at<double>(0, 2);
    float R10 = (float)R.at<double>(1, 0), R11 = (float)R.at<double>(1, 1), R12 = (float)R.at<double>(1, 2);
    float R20 = (float)R.at<double>(2, 0), R21 = (float)R.at<double>(2, 1), R22 = (float)R.at<double>(2, 2);
    float tx = (float)t.at<double>(0), ty = (float)t.at<double>(1), tz = (float)t.at<double>(2);

    float c0 = (float)quad_coef[0], c1 = (float)quad_coef[1], c2 = (float)quad_coef[2];
    float c3 = (float)quad_coef[3], c4 = (float)quad_coef[4], c5 = (float)quad_coef[5];
    float x_lim = std::min(0.85f, std::max(0.55f, 0.55f * (w * 0.5f) * inv_f));
    float y_lim = std::min(0.85f, std::max(0.55f, 0.55f * (h * 0.5f) * inv_f));
    float zlo = (float)z_min, zhi = (float)z_max;

    for (int y = 0; y < h; ++y) {
        float y1 = (y - cy) * inv_f;
        float yc = std::max(-y_lim, std::min(y_lim, y1));
        float *mx = map_x.ptr<float>(y);
        float *my = map_y.ptr<float>(y);
        for (int x = 0; x < w; ++x) {
            float x1 = (x - cx) * inv_f;
            float xn = x1, yn = y1;
            if (!is_ref) {
                float xc = std::max(-x_lim, std::min(x_lim, x1));
                float Z = c0 + c1 * xc + c2 * yc + c3 * xc * xc + c4 * xc * yc + c5 * yc * yc;
                Z = std::max(zlo, std::min(zhi, Z));
                float X = x1 * Z, Y = y1 * Z;
                float Xk = R00 * X + R01 * Y + R02 * Z + tx;
                float Yk = R10 * X + R11 * Y + R12 * Z + ty;
                float Zk = R20 * X + R21 * Y + R22 * Z + tz;
                if (Zk < 0.1f) Zk = 0.1f;
                float inv_z = 1.0f / Zk;
                xn = Xk * inv_z;
                yn = Yk * inv_z;
            }
            float r2 = xn * xn + yn * yn;
            float rad = 1.0f + k1 * r2 + k2 * r2 * r2;
            mx[x] = f * xn * rad + cx;
            my[x] = f * yn * rad + cy;
        }
    }
}

static void build_remap_2d(
    int w, int h,
    const cv::Mat &K, const cv::Mat &D,
    const cv::Mat &H_ref_to_k,
    cv::Mat &map_x, cv::Mat &map_y
) {
    map_x.create(h, w, CV_32FC1);
    map_y.create(h, w, CV_32FC1);
    float f = (float)K.at<double>(0, 0), cx = (float)K.at<double>(0, 2), cy = (float)K.at<double>(1, 2);
    float k1 = (float)D.at<double>(0), k2 = (float)D.at<double>(1);
    float inv_f = 1.0f / f;
    float H00 = (float)H_ref_to_k.at<double>(0, 0), H01 = (float)H_ref_to_k.at<double>(0, 1), H02 = (float)H_ref_to_k.at<double>(0, 2);
    float H10 = (float)H_ref_to_k.at<double>(1, 0), H11 = (float)H_ref_to_k.at<double>(1, 1), H12 = (float)H_ref_to_k.at<double>(1, 2);
    float H20 = (float)H_ref_to_k.at<double>(2, 0), H21 = (float)H_ref_to_k.at<double>(2, 1), H22 = (float)H_ref_to_k.at<double>(2, 2);

    for (int y = 0; y < h; ++y) {
        float *mx = map_x.ptr<float>(y);
        float *my = map_y.ptr<float>(y);
        for (int x = 0; x < w; ++x) {
            float wx = H00 * x + H01 * y + H02;
            float wy = H10 * x + H11 * y + H12;
            float wz = H20 * x + H21 * y + H22;
            if (std::fabs(wz) < 1e-6f) wz = 1e-6f;
            float xn = (wx / wz - cx) * inv_f;
            float yn = (wy / wz - cy) * inv_f;
            float r2 = xn * xn + yn * yn;
            float rad = 1.0f + k1 * r2 + k2 * r2 * r2;
            mx[x] = f * xn * rad + cx;
            my[x] = f * yn * rad + cy;
        }
    }
}

static AlignPreviewImg mat_to_preview_rgb(const cv::Mat &bgr, int max_edge) {
    AlignPreviewImg out = {0, 0, nullptr};
    cv::Mat src = bgr;
    double sc = std::min(1.0, (double)max_edge / std::max(bgr.rows, bgr.cols));
    if (sc < 1.0) {
        int nw = std::max(1, (int)std::llround(bgr.cols * sc));
        int nh = std::max(1, (int)std::llround(bgr.rows * sc));
        cv::resize(bgr, src, cv::Size(nw, nh), 0, 0, cv::INTER_AREA);
    }
    cv::Mat rgb;
    cv::cvtColor(src, rgb, cv::COLOR_BGR2RGB);
    size_t nbytes = (size_t)rgb.rows * (size_t)rgb.cols * 3;
    out.width = rgb.cols;
    out.height = rgb.rows;
    out.rgb = (unsigned char *)std::malloc(nbytes);
    if (out.rgb) {
        for (int r = 0; r < rgb.rows; ++r) {
            std::memcpy(out.rgb + (size_t)r * rgb.cols * 3, rgb.ptr<uchar>(r), (size_t)rgb.cols * 3);
        }
    }
    return out;
}

static void export_anaglyph_sheet(
    const std::wstring &out_dir,
    const std::vector<std::wstring> &orig_names,
    int ref_idx,
    const AlignPreviewImg *previews,
    const char *mode_ascii
) {
    std::wstring ver_dir = path_join(out_dir, L"verification");
    mkdir_recursive_w(ver_dir);
    int n_total = (int)orig_names.size();
    std::vector<int> others;
    for (int i = 0; i < n_total; ++i) {
        if (i != ref_idx) others.push_back(i);
    }
    if (others.size() > 6) {
        std::vector<int> pick;
        for (int i = 0; i < 6; ++i) {
            pick.push_back(others[(size_t)std::llround((double)i * (others.size() - 1) / 5.0)]);
        }
        others = pick;
    }
    int n_panels = (int)others.size();
    if (n_panels == 0) return;

    int cols = std::min(3, n_panels);
    int rows = (n_panels + cols - 1) / cols;
    const AlignPreviewImg &ref_p = previews[ref_idx];
    cv::Mat ref_rgb(ref_p.height, ref_p.width, CV_8UC3, ref_p.rgb);
    cv::Mat ref_g;
    cv::cvtColor(ref_rgb, ref_g, cv::COLOR_RGB2GRAY);

    int cell_h = std::min(720, ref_p.height);
    int cell_w = std::max(1, (int)std::llround((double)ref_p.width * cell_h / ref_p.height));
    int title_h = 34;
    int pad = 14;
    int sheet_w = cols * cell_w + (cols + 1) * pad;
    int sheet_h = rows * (cell_h + title_h) + (rows + 1) * pad;

    cv::Mat sheet(sheet_h, sheet_w, CV_8UC3, cv::Scalar(248, 250, 252));
    cv::Mat ref_small;
    cv::resize(ref_g, ref_small, cv::Size(cell_w, cell_h), 0, 0, cv::INTER_AREA);

    for (int i = 0; i < n_panels; ++i) {
        int k = others[i];
        int r = i / cols, c = i % cols;
        int ox = pad + c * (cell_w + pad);
        int oy = pad + r * (cell_h + title_h + pad);

        const AlignPreviewImg &mp = previews[k];
        cv::Mat mov_rgb(mp.height, mp.width, CV_8UC3, mp.rgb);
        cv::Mat mov_g, mov_small;
        cv::cvtColor(mov_rgb, mov_g, cv::COLOR_RGB2GRAY);
        cv::resize(mov_g, mov_small, cv::Size(cell_w, cell_h), 0, 0, cv::INTER_AREA);

        /* OpenCV BGR order: B=Cyan(mov), G=Cyan(mov), R=Ref */
        std::vector<cv::Mat> chs = {mov_small, mov_small, ref_small};
        cv::Mat ana_bgr;
        cv::merge(chs, ana_bgr);
        ana_bgr.copyTo(sheet(cv::Rect(ox, oy + title_h, cell_w, cell_h)));
        cv::rectangle(sheet, cv::Rect(ox, oy + title_h, cell_w, cell_h), cv::Scalar(160, 160, 160), 1);

        std::string lbl = wide_to_utf8(path_stem(orig_names[ref_idx])) + " vs " + wide_to_utf8(path_stem(orig_names[k]));
        cv::putText(sheet, lbl, cv::Point(ox + 6, oy + 23), cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(20, 24, 32), 2, cv::LINE_AA);
    }

    imwrite_w(path_join(ver_dir, L"anaglyph_comparison.png"), sheet, ALIGN_FMT_PNG);

    std::vector<uchar> jpg_buf;
    if (cv::imencode(".jpg", sheet, jpg_buf, {cv::IMWRITE_JPEG_QUALITY, 92})) {
        char title[192];
        snprintf(title, sizeof(title), "Red-Cyan Anaglyph Verification (%s) | Ref: %s",
                 mode_ascii, wide_to_utf8(path_stem(orig_names[ref_idx])).c_str());
        write_pdf_from_jpeg_c(
            path_join(ver_dir, L"anaglyph_comparison.pdf").c_str(),
            jpg_buf.data(), jpg_buf.size(), sheet.cols, sheet.rows, title
        );
    }
}

static void write_json_poly(std::ostringstream &ss, const AlignPolygon &p) {
    ss << "[";
    for (int i = 0; i < p.n_pts; ++i) {
        if (i > 0) ss << ", ";
        ss << "[" << p.pts[i].x << ", " << p.pts[i].y << "]";
    }
    ss << "]";
}

static std::string json_escape(const std::string &s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char ch : s) {
        if (ch == '\\') out += "\\\\";
        else if (ch == '"') out += "\\\"";
        else if (ch == '\n') out += "\\n";
        else if (ch == '\r') out += "\\r";
        else if (ch == '\t') out += "\\t";
        else out += (char)ch;
    }
    return out;
}

static std::wstring fmt_ext(int fmt) {
    if (fmt == ALIGN_FMT_JPG) return L".jpg";
    if (fmt == ALIGN_FMT_TIF) return L".tif";
    return L".png";
}

struct SlopeObs {
    int pair_idx;
    double x1;
    double y1;
    double Z0;
    double pa_x;
    double pa_y;
    double pb_x;
    double pb_y;
};

struct SlopeCamCache {
    bool ready = false;
    cv::Mat mask_eroded;
    cv::Mat mask_dilated;
    std::vector<cv::KeyPoint> kps;
    cv::Mat des;
};

static cv::Rect clamp_rect(int x1, int y1, int x2, int y2, int w, int h) {
    int cx1 = std::max(0, std::min(w, x1));
    int cy1 = std::max(0, std::min(h, y1));
    int cx2 = std::max(0, std::min(w, x2));
    int cy2 = std::max(0, std::min(h, y2));
    if (cx2 <= cx1 || cy2 <= cy1) return cv::Rect();
    return cv::Rect(cx1, cy1, cx2 - cx1, cy2 - cy1);
}

static AlignPolygon project_poly_to_cam(
    const AlignPolygon &poly_ref,
    int cam_idx,
    const cv::Mat &K,
    const cv::Mat &D,
    const cv::Mat &R,
    const cv::Mat &t,
    double z_ref,
    double shift_x,
    double shift_y,
    int w,
    int h
) {
    if (cam_idx == 0) return poly_ref;
    AlignPolygon out;
    out.n_pts = 0;
    std::vector<cv::Point2d> src_pts;
    src_pts.reserve((size_t)poly_ref.n_pts);
    for (int i = 0; i < poly_ref.n_pts && i < ALIGN_MAX_POLY_PTS; ++i) {
        src_pts.emplace_back((double)poly_ref.pts[i].x, (double)poly_ref.pts[i].y);
    }
    if (src_pts.empty()) return poly_ref;
    auto und = undistort_pts(src_pts, K, D);
    double f = K.at<double>(0, 0), cx = K.at<double>(0, 2), cy = K.at<double>(1, 2);
    double k1 = D.at<double>(0), k2 = D.at<double>(1);
    double R_arr[9];
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            R_arr[r * 3 + c] = R.at<double>(r, c);
    double tx = t.at<double>(0), ty = t.at<double>(1), tz = t.at<double>(2);

    for (size_t i = 0; i < und.size(); ++i) {
        double x1 = (und[i].x - cx) / f;
        double y1 = (und[i].y - cy) / f;
        double X0 = x1 * z_ref, Y0 = y1 * z_ref, Z0 = z_ref;
        double Xc = R_arr[0] * X0 + R_arr[1] * Y0 + R_arr[2] * Z0 + tx;
        double Yc = R_arr[3] * X0 + R_arr[4] * Y0 + R_arr[5] * Z0 + ty;
        double Zc = R_arr[6] * X0 + R_arr[7] * Y0 + R_arr[8] * Z0 + tz;
        int px = 0, py = 0;
        if (Zc > 0.1) {
            cv::Point2d pr = project_radial(cv::Vec3d(Xc, Yc, Zc), f, cx, cy, k1, k2);
            px = (int)std::llround(pr.x);
            py = (int)std::llround(pr.y);
        } else {
            px = (int)std::llround(src_pts[i].x - shift_x);
            py = (int)std::llround(src_pts[i].y - shift_y);
        }
        px = std::max(0, std::min(w - 1, px));
        py = std::max(0, std::min(h - 1, py));
        out.pts[out.n_pts++] = {px, py};
    }
    return out;
}

static void build_slope_masks_for_cam(
    int cam_idx,
    int w, int h,
    const AlignPolygon &subject_poly,
    const std::vector<AlignPolygon> &sensor_masks,
    const std::vector<AlignPolygon> &scene_masks,
    const cv::Mat &K, const cv::Mat &D,
    const cv::Mat &R, const cv::Mat &t,
    double z_ref,
    double shift_x, double shift_y,
    cv::Mat &out_eroded,
    cv::Mat &out_dilated
) {
    AlignPolygon proj_sub = project_poly_to_cam(
        subject_poly, cam_idx, K, D, R, t, z_ref, shift_x, shift_y, w, h
    );
    AlignBox bb;
    align_polygon_bbox(&proj_sub, &bb);
    int pad_m = std::max(60, (int)(0.05 * w));

    out_eroded = cv::Mat(h, w, CV_8UC1, cv::Scalar(0));
    out_dilated = cv::Mat(h, w, CV_8UC1, cv::Scalar(0));

    AlignBox rect_sub;
    if (align_polygon_is_rect(&proj_sub, &rect_sub)) {
        int sx1 = rect_sub.x1, sy1 = rect_sub.y1, sx2 = rect_sub.x2, sy2 = rect_sub.y2;
        int px_pad = std::max(10, (int)(0.03 * (sx2 - sx1)));
        int py_pad = std::max(10, (int)(0.02 * (sy2 - sy1)));
        cv::Rect r_er = clamp_rect(sx1 + px_pad, sy1 + py_pad, sx2 - px_pad, sy2 - py_pad, w, h);
        if (r_er.area() >= 400) {
            out_eroded(r_er).setTo(255);
        } else {
            cv::Rect r_fb = clamp_rect(sx1, sy1, sx2, sy2, w, h);
            if (r_fb.area() > 0) out_eroded(r_fb).setTo(255);
        }
        cv::Rect r_dl = clamp_rect(sx1 - pad_m, sy1 - pad_m, sx2 + pad_m, sy2 + pad_m, w, h);
        if (r_dl.area() > 0) out_dilated(r_dl).setTo(255);
    } else {
        fill_poly_mask(out_eroded, proj_sub, 0.0, 0.0, 255);
        int orig_nz = cv::countNonZero(out_eroded);
        int min_dim = std::min(bb.x2 - bb.x1, bb.y2 - bb.y1);
        if (min_dim >= 40) {
            int er = std::max(4, std::min(18, (int)(0.015 * min_dim)));
            cv::Mat ker = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(2 * er + 1, 2 * er + 1));
            cv::Mat m_er;
            cv::erode(out_eroded, m_er, ker, cv::Point(-1, -1), 1, cv::BORDER_CONSTANT, cv::Scalar(0));
            if (cv::countNonZero(m_er) >= std::max(400, (int)(0.35 * orig_nz))) {
                out_eroded = m_er;
            }
        }
        int sw = std::max(1, w / 8), sh = std::max(1, h / 8);
        cv::Mat m_small(sh, sw, CV_8UC1, cv::Scalar(0));
        std::vector<cv::Point> pts_sh;
        pts_sh.reserve((size_t)proj_sub.n_pts);
        for (int i = 0; i < proj_sub.n_pts; ++i) {
            pts_sh.emplace_back(
                (int)std::llround(proj_sub.pts[i].x * (double)sw / w),
                (int)std::llround(proj_sub.pts[i].y * (double)sh / h)
            );
        }
        std::vector<std::vector<cv::Point>> pv = {pts_sh};
        cv::fillPoly(m_small, pv, cv::Scalar(255));
        int dil_r = std::max(2, (int)std::llround(pad_m * (double)sw / w));
        cv::Mat dker = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(2 * dil_r + 1, 2 * dil_r + 1));
        cv::dilate(m_small, m_small, dker, cv::Point(-1, -1), 1, cv::BORDER_CONSTANT, cv::Scalar(0));
        cv::resize(m_small, out_dilated, cv::Size(w, h), 0, 0, cv::INTER_NEAREST);
        if (cv::countNonZero(out_dilated) < 400) {
            cv::Rect r_dl = clamp_rect(bb.x1 - pad_m, bb.y1 - pad_m, bb.x2 + pad_m, bb.y2 + pad_m, w, h);
            if (r_dl.area() > 0) out_dilated(r_dl).setTo(255);
        }
    }

    int orig_er_nz = cv::countNonZero(out_eroded);
    cv::Mat er_clean = out_eroded.clone();
    for (const auto &mp : sensor_masks) fill_poly_mask(er_clean, mp, 0.0, 0.0, 0);
    for (const auto &mp : scene_masks) {
        AlignPolygon pm = project_poly_to_cam(mp, cam_idx, K, D, R, t, z_ref, shift_x, shift_y, w, h);
        fill_poly_mask(er_clean, pm, 0.0, 0.0, 0);
    }
    if (cv::countNonZero(er_clean) >= std::max(400, (int)(0.25 * orig_er_nz))) {
        out_eroded = er_clean;
    }

    int orig_dl_nz = cv::countNonZero(out_dilated);
    cv::Mat dl_clean = out_dilated.clone();
    for (const auto &mp : sensor_masks) fill_poly_mask(dl_clean, mp, 0.0, 0.0, 0);
    if (cv::countNonZero(dl_clean) >= std::max(400, (int)(0.25 * orig_dl_nz))) {
        out_dilated = dl_clean;
    }
}

static SlopeCamCache &ensure_slope_cache(
    int cam_idx,
    std::vector<SlopeCamCache> &cache,
    const std::vector<cv::Mat> &grays,
    const AlignPolygon &subject_poly,
    const std::vector<AlignPolygon> &sensor_masks,
    const std::vector<AlignPolygon> &scene_masks,
    const cv::Mat &K, const cv::Mat &D,
    const std::vector<cv::Mat> &Rs, const std::vector<cv::Mat> &ts,
    double z_ref,
    const std::vector<std::pair<double, double>> &shifts,
    bool use_clahe
) {
    SlopeCamCache &sc = cache[cam_idx];
    if (sc.ready) return sc;
    int h = grays[cam_idx].rows, w = grays[cam_idx].cols;
    build_slope_masks_for_cam(
        cam_idx, w, h, subject_poly, sensor_masks, scene_masks,
        K, D, Rs[cam_idx], ts[cam_idx], z_ref,
        shifts[cam_idx].first, shifts[cam_idx].second,
        sc.mask_eroded, sc.mask_dilated
    );
    cv::Mat img = grays[cam_idx];
    if (use_clahe) {
        auto clahe = cv::createCLAHE(2.5, cv::Size(8, 8));
        cv::Mat eq;
        clahe->apply(img, eq);
        img = eq;
    }
    auto sift = cv::SIFT::create(25000, 3, use_clahe ? 0.012 : 0.015);
    sift->detectAndCompute(img, sc.mask_dilated, sc.kps, sc.des);
    sc.des = compute_rootsift(sc.des);
    sc.ready = true;
    return sc;
}

static std::vector<SlopeObs> match_slope_pair(
    int pair_idx,
    int ca, int cb,
    const SlopeCamCache &cache_a,
    const SlopeCamCache &cache_b,
    const cv::Mat &K, const cv::Mat &D,
    const cv::Mat &Ra, const cv::Mat &ta,
    const cv::Mat &Rb, const cv::Mat &tb,
    const AlignBox &subject_box,
    double z_valid_lo, double z_valid_hi,
    double ratio_first, double ratio_fallback, int min_mut_before_fb,
    double ortho_lim,
    int w, int h,
    int &out_axis
) {
    std::vector<SlopeObs> out;
    cv::Mat Rab = Rb * Ra.t();
    cv::Mat tab = tb - Rab * ta;
    double R_arr[9];
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            R_arr[r * 3 + c] = Rab.at<double>(r, c);
    double t_arr[3] = {tab.at<double>(0), tab.at<double>(1), tab.at<double>(2)};
    out_axis = (std::fabs(t_arr[0]) >= std::fabs(t_arr[1])) ? 0 : 1;
    int axis = out_axis;
    int ortho = 1 - axis;

    if (cache_a.des.empty() || cache_b.des.empty() || cache_a.kps.size() < 15 || cache_b.kps.size() < 15) {
        return out;
    }

    /* Filter cam_a keypoints to those inside cam_a's eroded subject mask */
    std::vector<int> idx_a;
    idx_a.reserve(cache_a.kps.size());
    for (size_t i = 0; i < cache_a.kps.size(); ++i) {
        int px = (int)std::llround(cache_a.kps[i].pt.x);
        int py = (int)std::llround(cache_a.kps[i].pt.y);
        if (px >= 0 && px < w && py >= 0 && py < h && cache_a.mask_eroded.at<uchar>(py, px) > 0) {
            idx_a.push_back((int)i);
        }
    }
    if (idx_a.size() < 15) return out;
    cv::Mat des_a((int)idx_a.size(), cache_a.des.cols, cache_a.des.type());
    for (size_t i = 0; i < idx_a.size(); ++i) {
        cache_a.des.row(idx_a[i]).copyTo(des_a.row((int)i));
    }

    cv::BFMatcher bf(cv::NORM_L2);
    std::vector<std::vector<cv::DMatch>> r_ab, r_ba;
    bf.knnMatch(des_a, cache_b.des, r_ab, 2);
    bf.knnMatch(cache_b.des, des_a, r_ba, 2);

    auto collect_mutual = [&](float thr) {
        std::unordered_map<int, int> gab, gba;
        for (const auto &p : r_ab) if (p.size() == 2 && p[0].distance < thr * p[1].distance) gab[p[0].queryIdx] = p[0].trainIdx;
        for (const auto &p : r_ba) if (p.size() == 2 && p[0].distance < thr * p[1].distance) gba[p[0].queryIdx] = p[0].trainIdx;
        std::vector<std::pair<int, int>> mut;
        for (const auto &kv : gab) {
            auto it = gba.find(kv.second);
            if (it != gba.end() && it->second == kv.first) mut.emplace_back(kv.first, kv.second);
        }
        return mut;
    };

    auto mut = collect_mutual((float)ratio_first);
    if ((int)mut.size() < min_mut_before_fb && ratio_fallback > ratio_first) {
        mut = collect_mutual((float)ratio_fallback);
    }
    if (mut.size() < 8) return out;

    std::vector<cv::Point2d> spa, spb;
    spa.reserve(mut.size()); spb.reserve(mut.size());
    for (const auto &m : mut) {
        spa.push_back(cache_a.kps[idx_a[m.first]].pt);
        spb.push_back(cache_b.kps[m.second].pt);
    }
    auto sua = undistort_pts(spa, K, D);
    auto sub = undistort_pts(spb, K, D);

    double f = K.at<double>(0, 0), cx = K.at<double>(0, 2), cy = K.at<double>(1, 2);
    cv::Mat RaT = Ra.t();
    int pad_chk = std::max(40, (int)(0.03 * w));
    double bx1 = (double)(subject_box.x1 - pad_chk);
    double bx2 = (double)(subject_box.x2 + pad_chk);
    double by1 = (double)(subject_box.y1 - pad_chk);
    double by2 = (double)(subject_box.y2 + pad_chk);

    for (size_t i = 0; i < sua.size(); ++i) {
        double xa = (sua[i].x - cx) / f;
        double ya = (sua[i].y - cy) / f;
        double xb = (sub[i].x - cx) / f;
        double yb = (sub[i].y - cy) / f;
        double rx0 = R_arr[0] * xa + R_arr[1] * ya + R_arr[2];
        double rx1 = R_arr[3] * xa + R_arr[4] * ya + R_arr[5];
        double rx2 = R_arr[6] * xa + R_arr[7] * ya + R_arr[8];
        double rxa = (axis == 0) ? rx0 : rx1;
        double xba = (axis == 0) ? xb : yb;
        double den = xba * rx2 - rxa;
        if (std::fabs(den) < 1e-6) continue;
        double Za = (t_arr[axis] - xba * t_arr[2]) / den;
        if (Za <= 0.1) continue;
        double Xb0 = rx0 * Za + t_arr[0];
        double Xb1 = rx1 * Za + t_arr[1];
        double Xb2 = rx2 * Za + t_arr[2];
        if (Xb2 <= 0.1) continue;
        double po = (ortho == 0) ? (f * Xb0 / Xb2 + cx) : (f * Xb1 / Xb2 + cy);
        double ubo = (ortho == 0) ? sub[i].x : sub[i].y;
        if (std::fabs(ubo - po) >= ortho_lim) continue;

        /* Map 3D point from cam_a into cam_0 coordinates */
        cv::Mat Xa_m = (cv::Mat_<double>(3, 1) << xa * Za, ya * Za, Za);
        cv::Mat X0_m = RaT * (Xa_m - ta);
        double Z0 = X0_m.at<double>(2);
        if (Z0 <= z_valid_lo || Z0 >= z_valid_hi) continue;
        double x1 = X0_m.at<double>(0) / Z0;
        double y1 = X0_m.at<double>(1) / Z0;
        double u0 = f * x1 + cx;
        double v0 = f * y1 + cy;
        if (u0 < bx1 || u0 > bx2 || v0 < by1 || v0 > by2) continue;

        out.push_back({pair_idx, x1, y1, Z0, spa[i].x, spa[i].y, spb[i].x, spb[i].y});
    }
    return out;
}

static bool fit_static_ba_plane_fallback(
    const std::vector<double> &Xs2,
    int np2,
    double f, double cx, double cy,
    const AlignBox &subject_box,
    double out_coef[6]
) {
    if (np2 < 6) return false;
    double scx = 0.5 * (subject_box.x1 + subject_box.x2);
    double scy = 0.5 * (subject_box.y1 + subject_box.y2);
    double rad = 1.5 * std::max(100.0, 0.5 * std::hypot((double)(subject_box.x2 - subject_box.x1), (double)(subject_box.y2 - subject_box.y1)));
    std::vector<double> x1v, y1v, zv, wt;
    for (int i = 0; i < np2; ++i) {
        double X = Xs2[3 * i], Y = Xs2[3 * i + 1], Z = Xs2[3 * i + 2];
        if (!std::isfinite(X) || !std::isfinite(Y) || !std::isfinite(Z) || Z <= 0.1) continue;
        double x1 = X / Z, y1 = Y / Z;
        double u = f * x1 + cx, v = f * y1 + cy;
        double d = std::hypot(u - scx, v - scy);
        double w = (d <= rad) ? 2.0 : 0.5;
        x1v.push_back(x1); y1v.push_back(y1); zv.push_back(Z); wt.push_back(w);
    }
    if (zv.size() < 6) return false;
    double z_med = vec_median(zv);
    double c[3] = {z_med, 0.0, 0.0};
    for (int it = 0; it < 8; ++it) {
        cv::Mat ATA = cv::Mat::zeros(3, 3, CV_64F);
        cv::Mat ATb = cv::Mat::zeros(3, 1, CV_64F);
        for (size_t i = 0; i < zv.size(); ++i) {
            double r = (c[0] + c[1] * x1v[i] + c[2] * y1v[i]) - zv[i];
            double delta = std::max(0.1, 0.08 * z_med);
            double hw = (std::fabs(r) <= delta) ? 1.0 : (delta / std::fabs(r));
            double wi = wt[i] * hw;
            double row[3] = {1.0, x1v[i], y1v[i]};
            for (int a = 0; a < 3; ++a) {
                ATb.at<double>(a) += wi * row[a] * zv[i];
                for (int b = 0; b < 3; ++b) ATA.at<double>(a, b) += wi * row[a] * row[b];
            }
        }
        ATA.at<double>(0, 0) += 1e-6;
        ATA.at<double>(1, 1) += 1e-6;
        ATA.at<double>(2, 2) += 1e-6;
        cv::Mat sol;
        if (!cv::solve(ATA, ATb, sol, cv::DECOMP_SVD)) break;
        c[0] = sol.at<double>(0);
        c[1] = sol.at<double>(1);
        c[2] = sol.at<double>(2);
    }
    out_coef[0] = c[0]; out_coef[1] = c[1]; out_coef[2] = c[2];
    out_coef[3] = 0.0;  out_coef[4] = 0.0;  out_coef[5] = 0.0;
    return std::isfinite(c[0]) && c[0] > 0.2;
}

} /* anonymous namespace */

extern "C" {

void align_box_to_polygon(AlignBox b, AlignPolygon *out) {
    if (!out) return;
    int x1 = std::min(b.x1, b.x2), x2 = std::max(b.x1, b.x2);
    int y1 = std::min(b.y1, b.y2), y2 = std::max(b.y1, b.y2);
    out->n_pts = 4;
    out->pts[0] = {x1, y1};
    out->pts[1] = {x2, y1};
    out->pts[2] = {x2, y2};
    out->pts[3] = {x1, y2};
}

void align_polygon_bbox(const AlignPolygon *p, AlignBox *out) {
    if (!out) return;
    if (!p || p->n_pts <= 0) {
        *out = {0, 0, 0, 0};
        return;
    }
    int x1 = p->pts[0].x, x2 = p->pts[0].x;
    int y1 = p->pts[0].y, y2 = p->pts[0].y;
    for (int i = 1; i < p->n_pts && i < ALIGN_MAX_POLY_PTS; ++i) {
        x1 = std::min(x1, p->pts[i].x);
        x2 = std::max(x2, p->pts[i].x);
        y1 = std::min(y1, p->pts[i].y);
        y2 = std::max(y2, p->pts[i].y);
    }
    *out = {x1, y1, x2, y2};
}

int align_polygon_is_rect(const AlignPolygon *p, AlignBox *out_rect) {
    if (!p || p->n_pts != 4) return 0;
    int x1 = p->pts[0].x, x2 = p->pts[0].x;
    int y1 = p->pts[0].y, y2 = p->pts[0].y;
    for (int i = 1; i < 4; ++i) {
        x1 = std::min(x1, p->pts[i].x);
        x2 = std::max(x2, p->pts[i].x);
        y1 = std::min(y1, p->pts[i].y);
        y2 = std::max(y2, p->pts[i].y);
    }
    if (x1 == x2 || y1 == y2) return 0;
    bool has[4] = {false, false, false, false};
    for (int i = 0; i < 4; ++i) {
        int px = p->pts[i].x, py = p->pts[i].y;
        if (px == x1 && py == y1) has[0] = true;
        else if (px == x2 && py == y1) has[1] = true;
        else if (px == x2 && py == y2) has[2] = true;
        else if (px == x1 && py == y2) has[3] = true;
        else return 0;
    }
    if (!(has[0] && has[1] && has[2] && has[3])) return 0;
    if (out_rect) *out_rect = {x1, y1, x2, y2};
    return 1;
}

int align_normalize_polygon(const AlignPolygon *in, int w, int h, AlignPolygon *out) {
    if (!in || !out || in->n_pts < 3 || w <= 0 || h <= 0) return 0;
    AlignPolygon tmp;
    tmp.n_pts = 0;
    int n_in = std::min(in->n_pts, ALIGN_MAX_POLY_PTS);
    for (int i = 0; i < n_in; ++i) {
        int x = std::max(0, std::min(w, in->pts[i].x));
        int y = std::max(0, std::min(h, in->pts[i].y));
        if (tmp.n_pts == 0 || tmp.pts[tmp.n_pts - 1].x != x || tmp.pts[tmp.n_pts - 1].y != y) {
            tmp.pts[tmp.n_pts++] = {x, y};
        }
    }
    if (tmp.n_pts >= 2 &&
        tmp.pts[tmp.n_pts - 1].x == tmp.pts[0].x &&
        tmp.pts[tmp.n_pts - 1].y == tmp.pts[0].y) {
        tmp.n_pts--;
    }
    if (tmp.n_pts < 3) return 0;
    AlignBox bb;
    align_polygon_bbox(&tmp, &bb);
    if (bb.x2 - bb.x1 < 4 || bb.y2 - bb.y1 < 4) return 0;
    double area2 = 0.0;
    for (int i = 0; i < tmp.n_pts; ++i) {
        int j = (i + 1) % tmp.n_pts;
        area2 += (double)tmp.pts[i].x * (double)tmp.pts[j].y
               - (double)tmp.pts[j].x * (double)tmp.pts[i].y;
    }
    if (0.5 * std::fabs(area2) < 16.0) return 0;
    *out = tmp;
    return 1;
}

void align_default_boxes(
    int w, int h,
    AlignBox *subject_out,
    AlignBox *sensor_out, int *n_sensor_out,
    AlignBox *scene_out, int *n_scene_out
) {
    if (w == 3840 && h == 2160) {
        if (subject_out) *subject_out = {1140, 175, 2690, 1965};
        if (sensor_out && n_sensor_out) {
            sensor_out[0] = {0, 0, 1560, 235};
            *n_sensor_out = 1;
        }
        if (scene_out && n_scene_out) {
            scene_out[0] = {2660, 210, 3220, 1280};
            scene_out[1] = {940, 200, 1180, 620};
            *n_scene_out = 2;
        }
    } else {
        if (subject_out) *subject_out = {(int)(0.30 * w), (int)(0.08 * h), (int)(0.70 * w), (int)(0.91 * h)};
        if (sensor_out && n_sensor_out) {
            sensor_out[0] = {0, 0, (int)(0.41 * w), (int)(0.11 * h)};
            *n_sensor_out = 1;
        }
        if (n_scene_out) *n_scene_out = 0;
    }
}

int align_load_preview_rgb_w(
    const wchar_t *path,
    int max_edge,
    int *out_orig_w,
    int *out_orig_h,
    AlignPreviewImg *out_img
) {
    if (!path || !out_img) return -1;
    out_img->width = 0; out_img->height = 0; out_img->rgb = nullptr;
    cv::Mat bgr = imread_w(path, cv::IMREAD_COLOR);
    if (bgr.empty()) return -2;
    if (out_orig_w) *out_orig_w = bgr.cols;
    if (out_orig_h) *out_orig_h = bgr.rows;
    *out_img = mat_to_preview_rgb(bgr, max_edge > 0 ? max_edge : 1400);
    return out_img->rgb ? 0 : -3;
}

int align_save_bgra_png_w(
    const wchar_t *path,
    const unsigned char *bgra,
    int w,
    int h
) {
    if (!path || !bgra || w <= 0 || h <= 0) return -1;
    cv::Mat src(h, w, CV_8UC4, const_cast<unsigned char *>(bgra));
    cv::Mat bgr;
    cv::cvtColor(src, bgr, cv::COLOR_BGRA2BGR);
    return imwrite_w(path, bgr, ALIGN_FMT_PNG) ? 0 : -2;
}

void align_free_preview(AlignPreviewImg *img) {
    if (img && img->rgb) {
        std::free(img->rgb);
        img->rgb = nullptr;
        img->width = 0;
        img->height = 0;
    }
}

void align_free_result(AlignResultC *res) {
    if (!res) return;
    if (res->preview_roi) {
        for (int i = 0; i < res->n_frames; ++i) {
            align_free_preview(&res->preview_roi[i]);
        }
        std::free(res->preview_roi);
        res->preview_roi = nullptr;
    }
    res->n_frames = 0;
}

int align_run_c(
    const AlignConfigC *cfg,
    AlignProgressFn prog_cb,
    AlignLogFn log_cb,
    AlignCancelFn cancel_cb,
    void *userdata,
    AlignResultC *out_res,
    wchar_t *err_buf,
    int err_buf_len
) {
    auto set_err = [&](const std::wstring &msg) {
        if (err_buf && err_buf_len > 0) {
            wcsncpy(err_buf, msg.c_str(), (size_t)err_buf_len - 1);
            err_buf[err_buf_len - 1] = L'\0';
        }
    };
    auto prog = [&](int pct, const std::wstring &msg) {
        if (prog_cb) prog_cb(std::max(0, std::min(100, pct)), msg.c_str(), userdata);
    };
    auto logw = [&](const std::wstring &msg) {
        if (log_cb) log_cb(msg.c_str(), userdata);
    };
    auto is_cancelled = [&]() -> bool {
        return cancel_cb && cancel_cb(userdata);
    };

    try {
        if (!cfg || !out_res || cfg->n_images < 2 || !cfg->image_paths) {
            set_err(L"至少需要导入 2 张图像。");
            return -1;
        }
        std::memset(out_res, 0, sizeof(AlignResultC));
        if (cfg->export_displacement) displacement_scale_c(*cfg);

        int n_cams = cfg->n_images;
        int ref_orig = std::max(0, std::min(n_cams - 1, cfg->ref_index));
        std::vector<std::wstring> orig_paths(n_cams), orig_names(n_cams);
        for (int i = 0; i < n_cams; ++i) {
            orig_paths[i] = cfg->image_paths[i];
            orig_names[i] = path_basename(orig_paths[i]);
        }

        std::wstring out_dir = (cfg->output_dir && cfg->output_dir[0])
            ? std::wstring(cfg->output_dir)
            : path_join(orig_paths[0].substr(0, orig_paths[0].find_last_of(L"\\/")), L"aligned_c_output");
        mkdir_recursive_w(out_dir);

        std::vector<int> order_orig;
        order_orig.push_back(ref_orig);
        for (int i = 0; i < n_cams; ++i) if (i != ref_orig) order_orig.push_back(i);

        prog(2, L"正在读取图像序列...");
        std::vector<cv::Mat> imgs_bgr(n_cams), grays(n_cams);
        int w0 = 0, h0 = 0;
        for (int i = 0; i < n_cams; ++i) {
            if (is_cancelled()) return 1;
            imgs_bgr[i] = imread_w(orig_paths[order_orig[i]], cv::IMREAD_COLOR);
            if (imgs_bgr[i].empty()) {
                set_err(L"无法读取图像: " + orig_names[order_orig[i]]);
                return -2;
            }
            if (i == 0) {
                w0 = imgs_bgr[i].cols;
                h0 = imgs_bgr[i].rows;
            } else if (imgs_bgr[i].cols != w0 || imgs_bgr[i].rows != h0) {
                set_err(L"图像分辨率不一致: " + orig_names[order_orig[i]]);
                return -3;
            }
            cv::cvtColor(imgs_bgr[i], grays[i], cv::COLOR_BGR2GRAY);
        }

        wchar_t buf[256];
        swprintf(buf, 256, L"共加载 %d 张图像 (%dx%d)，参考帧: %ls", n_cams, w0, h0, orig_names[ref_orig].c_str());
        logw(buf);

        AlignBox def_sub, def_sen[ALIGN_MAX_MASKS], def_scn[ALIGN_MAX_MASKS];
        int def_ns = 0, def_nc = 0;
        align_default_boxes(w0, h0, &def_sub, def_sen, &def_ns, def_scn, &def_nc);

        AlignPolygon subject_poly;
        align_box_to_polygon(def_sub, &subject_poly);
        if (cfg->has_subject) {
            AlignPolygon norm_sub;
            if (align_normalize_polygon(&cfg->subject_poly, w0, h0, &norm_sub)) {
                subject_poly = norm_sub;
            }
        }
        AlignBox subject_box;
        align_polygon_bbox(&subject_poly, &subject_box);

        std::vector<AlignPolygon> sensor_masks, scene_masks;
        for (int i = 0; i < cfg->n_sensor_masks && i < ALIGN_MAX_MASKS; ++i) {
            AlignPolygon np;
            if (align_normalize_polygon(&cfg->sensor_masks[i], w0, h0, &np)) sensor_masks.push_back(np);
        }
        for (int i = 0; i < cfg->n_scene_masks && i < ALIGN_MAX_MASKS; ++i) {
            AlignPolygon np;
            if (align_normalize_polygon(&cfg->scene_masks[i], w0, h0, &np)) scene_masks.push_back(np);
        }

        double f_init = (cfg->f_init > 0.0) ? cfg->f_init : (2200.0 * (double)w0 / 3840.0);
        double k1_init = cfg->k1_init, k2_init = cfg->k2_init;
        double cx = w0 * 0.5, cy = h0 * 0.5;
        cv::Mat K_init = (cv::Mat_<double>(3, 3) << f_init, 0, cx, 0, f_init, cy, 0, 0, 1);
        cv::Mat D_init = (cv::Mat_<double>(5, 1) << k1_init, k2_init, 0, 0, 0);

        prog(8, L"正在估计粗位移并提取静态区域特征...");
        std::vector<std::pair<double, double>> shifts(n_cams, {0.0, 0.0});
        for (int k = 1; k < n_cams; ++k) {
            if (is_cancelled()) return 1;
            estimate_coarse_shift(grays[0], grays[k], sensor_masks, shifts[k].first, shifts[k].second);
            swprintf(buf, 256, L"  粗位移 %ls: dx=%+.1f px, dy=%+.1f px",
                     orig_names[order_orig[k]].c_str(), shifts[k].first, shifts[k].second);
            logw(buf);
        }

        std::vector<std::vector<cv::Point2d>> kpts_raw(n_cams), kpts_und(n_cams);
        std::vector<cv::Mat> des_list(n_cams);
        for (int k = 0; k < n_cams; ++k) {
            if (is_cancelled()) return 1;
            cv::Mat mask = make_static_mask(h0, w0, subject_poly, sensor_masks, scene_masks, shifts[k].first, shifts[k].second);
            extract_grid_rootsift(grays[k], mask, 8, 5, 450, kpts_raw[k], des_list[k]);
            kpts_und[k] = undistort_pts(kpts_raw[k], K_init, D_init);
            swprintf(buf, 256, L"  静态特征 %ls: %zu 点", orig_names[order_orig[k]].c_str(), kpts_raw[k].size());
            logw(buf);
        }

        int mode_used = cfg->mode;
        cv::Mat K_opt = K_init.clone(), D_opt = D_init.clone();
        std::vector<cv::Mat> Rs_opt(n_cams), ts_opt(n_cams);
        for (int k = 0; k < n_cams; ++k) {
            Rs_opt[k] = cv::Mat::eye(3, 3, CV_64F);
            ts_opt[k] = cv::Mat::zeros(3, 1, CV_64F);
        }
        double quad_coef[6] = {7.5, 0, 0, 0, 0, 0};
        std::vector<cv::Mat> Hs_2d(n_cams, cv::Mat::eye(3, 3, CV_64F));
        double ba_med_all = 0.0, quad_med = 0.0, plane_med = 0.0, ortho_creep = 0.0;
        double z_p5 = 3.0, z_p95 = 20.0;
        std::vector<double> per_cam_err(n_cams, 0.0);
        std::vector<double> per_cam_rmse(n_cams, 0.0);
        std::vector<int> per_cam_obs(n_cams, 0);
        std::vector<int> per_cam_matches(n_cams, 0);
        std::vector<double> per_cam_ratio(n_cams, 1.0);

        if (mode_used == ALIGN_MODE_3D_SURFACE) {
            double max_sh = 0.0;
            for (int k = 1; k < n_cams; ++k) {
                max_sh = std::max(max_sh, std::hypot(shifts[k].first, shifts[k].second));
            }
            if (max_sh < 15.0) {
                logw(L"提示：最大相机平移过小，自动切换为二维静态背景单应性模式。");
                mode_used = ALIGN_MODE_2D_HOMOGRAPHY;
            }
        }

        if (mode_used == ALIGN_MODE_3D_SURFACE) {
            prog(18, L"正在匹配静态图像对与构建轨迹...");
            auto pairs = compute_pair_list(n_cams);
            cv::BFMatcher bf(cv::NORM_L2);
            std::map<std::pair<int, int>, std::vector<std::pair<int, int>>> pair_matches;
            UnionFind uf;

            for (size_t pi = 0; pi < pairs.size(); ++pi) {
                if (is_cancelled()) return 1;
                int i = pairs[pi].first, j = pairs[pi].second;
                if (des_list[i].rows < 10 || des_list[j].rows < 10) continue;
                std::vector<std::vector<cv::DMatch>> r_ij, r_ji;
                bf.knnMatch(des_list[i], des_list[j], r_ij, 2);
                bf.knnMatch(des_list[j], des_list[i], r_ji, 2);
                std::unordered_map<int, int> g_ij, g_ji;
                for (const auto &p : r_ij) if (p.size() == 2 && p[0].distance < 0.75f * p[1].distance) g_ij[p[0].queryIdx] = p[0].trainIdx;
                for (const auto &p : r_ji) if (p.size() == 2 && p[0].distance < 0.75f * p[1].distance) g_ji[p[0].queryIdx] = p[0].trainIdx;
                std::vector<std::pair<int, int>> mutual;
                for (const auto &kv : g_ij) {
                    auto it = g_ji.find(kv.second);
                    if (it != g_ji.end() && it->second == kv.first) mutual.emplace_back(kv.first, kv.second);
                }
                if (mutual.size() < 20) continue;
                std::vector<cv::Point2d> ui, uj;
                ui.reserve(mutual.size()); uj.reserve(mutual.size());
                for (const auto &m : mutual) {
                    ui.push_back(kpts_und[i][m.first]);
                    uj.push_back(kpts_und[j][m.second]);
                }
                cv::Mat inl;
                cv::findFundamentalMat(ui, uj, cv::USAC_MAGSAC, 2.0, 0.999, 5000, inl);
                if (inl.empty()) continue;
                std::vector<std::pair<int, int>> verified;
                for (size_t t = 0; t < mutual.size(); ++t) {
                    if (inl.at<uchar>((int)t)) {
                        verified.push_back(mutual[t]);
                        uf.unite(UnionFind::key(i, mutual[t].first), UnionFind::key(j, mutual[t].second));
                    }
                }
                if (verified.size() >= 15) {
                    pair_matches[{i, j}] = std::move(verified);
                }
                prog(18 + (int)(20.0 * (pi + 1) / std::max<size_t>(1, pairs.size())), L"正在匹配静态图像对...");
            }

            std::unordered_map<uint64_t, std::vector<std::pair<int, int>>> raw_tracks;
            for (const auto &kv : uf.parent) {
                uint64_t root = uf.find(kv.first);
                int cam = (int)(kv.first >> 32);
                int kp = (int)(kv.first & 0xFFFFFFFFu);
                raw_tracks[root].emplace_back(cam, kp);
            }
            std::vector<std::map<int, int>> tracks;
            for (const auto &kv : raw_tracks) {
                if (kv.second.size() < 2) continue;
                std::map<int, int> tr;
                bool dup = false;
                for (const auto &ck : kv.second) {
                    if (tr.count(ck.first)) { dup = true; break; }
                    tr[ck.first] = ck.second;
                }
                if (!dup) tracks.push_back(std::move(tr));
            }
            swprintf(buf, 256, L"纯净静态轨迹: %zu 条（%zu/%zu 匹配对有效）", tracks.size(), pair_matches.size(), pairs.size());
            logw(buf);

            int s_idx = -1, best_cnt = 0;
            for (int k = 1; k < n_cams; ++k) {
                auto it = pair_matches.find({0, k});
                if (it != pair_matches.end()) {
                    double sh = std::hypot(shifts[k].first, shifts[k].second);
                    int cnt = (int)it->second.size();
                    if (sh >= 40.0 && cnt >= 40 && cnt > best_cnt) {
                        best_cnt = cnt;
                        s_idx = k;
                    }
                }
            }
            if (s_idx >= 1) {
                for (int k = 1; k < n_cams; ++k) {
                    auto it = pair_matches.find({0, k});
                    if (it != pair_matches.end() && std::hypot(shifts[k].first, shifts[k].second) >= 40.0) {
                        if ((int)it->second.size() >= (int)(0.65 * best_cnt)) {
                            s_idx = k;
                            break;
                        }
                    }
                }
            } else {
                for (int k = 1; k < n_cams; ++k) {
                    auto it = pair_matches.find({0, k});
                    if (it != pair_matches.end() && (int)it->second.size() > best_cnt) {
                        best_cnt = (int)it->second.size();
                        s_idx = k;
                    }
                }
            }

            if (s_idx < 1) {
                logw(L"提示：静态三维匹配对不足，自动回退为二维静态背景单应性模式。");
                mode_used = ALIGN_MODE_2D_HOMOGRAPHY;
            } else {
                prog(40, L"正在求解三维静态相机位姿 (SfM)...");
                const auto &m0s = pair_matches[{0, s_idx}];
                std::vector<cv::Point2d> u0, us;
                for (const auto &m : m0s) {
                    u0.push_back(kpts_und[0][m.first]);
                    us.push_back(kpts_und[s_idx][m.second]);
                }
                cv::Mat inl_e;
                cv::Mat E0s = cv::findEssentialMat(u0, us, K_init, cv::USAC_MAGSAC, 0.999, 2.0, inl_e);
                if (E0s.empty() || inl_e.empty()) {
                    logw(L"提示：Essential Matrix 求解失败，自动回退为二维模式。");
                    mode_used = ALIGN_MODE_2D_HOMOGRAPHY;
                } else {
                    cv::Mat Rs_i, ts_i;
                    int n_pose = cv::recoverPose(E0s, u0, us, K_init, Rs_i, ts_i, inl_e);
                    Rs_opt[s_idx] = Rs_i;
                    ts_opt[s_idx] = ts_i.reshape(1, 3);
                    std::set<int> reg = {0, s_idx};
                    std::map<int, cv::Vec3d> track_X;

                    auto triangulate_all = [&]() -> int {
                        int added = 0;
                        for (int tid = 0; tid < (int)tracks.size(); ++tid) {
                            if (track_X.count(tid)) continue;
                            std::vector<std::tuple<int, double, double>> obs;
                            for (const auto &ck : tracks[tid]) {
                                if (reg.count(ck.first)) {
                                    const auto &pt = kpts_und[ck.first][ck.second];
                                    obs.emplace_back(ck.first, pt.x, pt.y);
                                }
                            }
                            if (obs.size() < 2) continue;
                            cv::Vec3d X;
                            if (!triangulate_multiview(obs, K_init, Rs_opt, ts_opt, X)) continue;
                            bool ok_p = true;
                            for (const auto &o : obs) {
                                int c = std::get<0>(o);
                                cv::Mat Xm = (cv::Mat_<double>(3, 1) << X[0], X[1], X[2]);
                                cv::Mat Xc = Rs_opt[c] * Xm + ts_opt[c];
                                if (Xc.at<double>(2) <= 0.3 || Xc.at<double>(2) > 80.0) { ok_p = false; break; }
                                if (reproj_err_und(X, Rs_opt[c], ts_opt[c], K_init, cv::Point2d(std::get<1>(o), std::get<2>(o))) > 3.5) {
                                    ok_p = false; break;
                                }
                            }
                            if (!ok_p) continue;
                            std::vector<cv::Vec3d> ctrs;
                            for (const auto &o : obs) ctrs.push_back(cam_center(Rs_opt[std::get<0>(o)], ts_opt[std::get<0>(o)]));
                            double max_ang = 0.0;
                            for (size_t a = 0; a < ctrs.size(); ++a)
                                for (size_t b = a + 1; b < ctrs.size(); ++b)
                                    max_ang = std::max(max_ang, tri_angle_deg(X, ctrs[a], ctrs[b]));
                            if (max_ang < 0.6) continue;
                            track_X[tid] = X;
                            added++;
                        }
                        return added;
                    };

                    int add0 = triangulate_all();
                    swprintf(buf, 256, L"初始像对 (%ls, %ls): 位姿内点=%d, 3D点=%d",
                             orig_names[order_orig[0]].c_str(), orig_names[order_orig[s_idx]].c_str(), n_pose, add0);
                    logw(buf);

                    if (add0 < 25) {
                        logw(L"提示：初始3D点数不足，自动回退为二维模式。");
                        mode_used = ALIGN_MODE_2D_HOMOGRAPHY;
                    } else {
                        while ((int)reg.size() < n_cams) {
                            if (is_cancelled()) return 1;
                            int best_c = -1;
                            std::vector<cv::Point3d> p3, bp3;
                            std::vector<cv::Point2d> p2, bp2;
                            for (int c = 0; c < n_cams; ++c) {
                                if (reg.count(c)) continue;
                                p3.clear(); p2.clear();
                                for (const auto &kv : track_X) {
                                    auto it = tracks[kv.first].find(c);
                                    if (it != tracks[kv.first].end()) {
                                        p3.emplace_back(kv.second[0], kv.second[1], kv.second[2]);
                                        p2.push_back(kpts_und[c][it->second]);
                                    }
                                }
                                if (best_c < 0 || p3.size() > bp3.size()) {
                                    best_c = c;
                                    bp3 = p3;
                                    bp2 = p2;
                                }
                            }
                            if (best_c < 0 || bp3.size() < 12) {
                                set_err(L"静态 3D-2D 对应点不足，无法注册所有图像。");
                                return -4;
                            }
                            cv::Mat rvec, tvec, inl;
                            bool ok = cv::solvePnPRansac(bp3, bp2, K_init, cv::noArray(), rvec, tvec, false, 2000, 4.0, 0.999, inl, cv::SOLVEPNP_EPNP);
                            if (!ok || inl.rows < 10) {
                                set_err(L"PnP 位姿估计失败: " + orig_names[order_orig[best_c]]);
                                return -5;
                            }
                            std::vector<cv::Point3d> ip3;
                            std::vector<cv::Point2d> ip2;
                            for (int i = 0; i < inl.rows; ++i) {
                                int id = inl.at<int>(i);
                                ip3.push_back(bp3[id]);
                                ip2.push_back(bp2[id]);
                            }
                            cv::solvePnP(ip3, ip2, K_init, cv::noArray(), rvec, tvec, true, cv::SOLVEPNP_ITERATIVE);
                            cv::Rodrigues(rvec, Rs_opt[best_c]);
                            ts_opt[best_c] = tvec.reshape(1, 3);
                            reg.insert(best_c);
                            int addk = triangulate_all();
                            swprintf(buf, 256, L"  注册 %ls: PnP=%d/%zu, 新增3D点=%d",
                                     orig_names[order_orig[best_c]].c_str(), inl.rows, bp3.size(), addk);
                            logw(buf);
                        }

                        /* Pure C Schur-complement sparse global Bundle Adjustment (2-stage) */
                        prog(54, L"正在执行纯 C Schur 补全局 Bundle Adjustment...");
                        std::vector<int> obs_cam, obs_pt;
                        std::vector<double> obs_uv, Xs_flat;
                        int pid = 0;
                        for (const auto &kv : track_X) {
                            Xs_flat.push_back(kv.second[0]);
                            Xs_flat.push_back(kv.second[1]);
                            Xs_flat.push_back(kv.second[2]);
                            for (const auto &ck : tracks[kv.first]) {
                                obs_cam.push_back(ck.first);
                                obs_pt.push_back(pid);
                                const auto &pt = kpts_raw[ck.first][ck.second];
                                obs_uv.push_back(pt.x);
                                obs_uv.push_back(pt.y);
                            }
                            pid++;
                        }
                        std::vector<double> rvecs_flat(3 * n_cams, 0.0), ts_flat(3 * n_cams, 0.0);
                        for (int c = 1; c < n_cams; ++c) {
                            cv::Mat rv;
                            cv::Rodrigues(Rs_opt[c], rv);
                            rvecs_flat[3 * c + 0] = rv.at<double>(0);
                            rvecs_flat[3 * c + 1] = rv.at<double>(1);
                            rvecs_flat[3 * c + 2] = rv.at<double>(2);
                            ts_flat[3 * c + 0] = ts_opt[c].at<double>(0);
                            ts_flat[3 * c + 1] = ts_opt[c].at<double>(1);
                            ts_flat[3 * c + 2] = ts_opt[c].at<double>(2);
                        }

                        BAIntrinsics intr = {
                            f_init, cx, cy, k1_init, k2_init,
                            std::max(600.0, 0.55 * f_init), std::max(2500.0, 1.90 * f_init),
                            -0.35, 0.15, -0.30, 0.30
                        };
                        std::vector<double> w_obs1, errs1(obs_cam.size(), 0.0);
                        compute_spatial_weights(n_cams, w0, h0, obs_cam, obs_uv, w_obs1);

                        BAProblem prob1 = {
                            n_cams, pid, (int)obs_cam.size(), s_idx, 35, 1.0,
                            obs_cam.data(), obs_pt.data(), obs_uv.data(), w_obs1.data(),
                            rvecs_flat.data(), ts_flat.data(), Xs_flat.data(), &intr,
                            errs1.data(), nullptr, nullptr
                        };
                        ba_run_global(&prob1);

                        /* Prune > 3.5 px and re-run Stage 2 */
                        std::vector<int> pt_cnt(pid, 0);
                        for (size_t i = 0; i < obs_cam.size(); ++i) {
                            if (errs1[i] < 3.5) pt_cnt[obs_pt[i]]++;
                        }
                        std::vector<int> remap_pt(pid, -1);
                        std::vector<double> Xs2;
                        int np2 = 0;
                        for (int m = 0; m < pid; ++m) {
                            if (pt_cnt[m] >= 2) {
                                remap_pt[m] = np2++;
                                Xs2.push_back(Xs_flat[3 * m + 0]);
                                Xs2.push_back(Xs_flat[3 * m + 1]);
                                Xs2.push_back(Xs_flat[3 * m + 2]);
                            }
                        }
                        std::vector<int> oc2, op2;
                        std::vector<double> ouv2;
                        for (size_t i = 0; i < obs_cam.size(); ++i) {
                            if (errs1[i] < 3.5 && remap_pt[obs_pt[i]] >= 0) {
                                oc2.push_back(obs_cam[i]);
                                op2.push_back(remap_pt[obs_pt[i]]);
                                ouv2.push_back(obs_uv[2 * i]);
                                ouv2.push_back(obs_uv[2 * i + 1]);
                            }
                        }
                        std::vector<double> w_obs2, errs2(oc2.size(), 0.0);
                        compute_spatial_weights(n_cams, w0, h0, oc2, ouv2, w_obs2);
                        int it2 = 0, conv2 = 0;
                        BAProblem prob2 = {
                            n_cams, np2, (int)oc2.size(), s_idx, 60, 1.0,
                            oc2.data(), op2.data(), ouv2.data(), w_obs2.data(),
                            rvecs_flat.data(), ts_flat.data(), Xs2.data(), &intr,
                            errs2.data(), &it2, &conv2
                        };
                        ba_run_global(&prob2);

                        K_opt = (cv::Mat_<double>(3, 3) << intr.f, 0, cx, 0, intr.f, cy, 0, 0, 1);
                        D_opt = (cv::Mat_<double>(5, 1) << intr.k1, intr.k2, 0, 0, 0);
                        for (int c = 1; c < n_cams; ++c) {
                            cv::Mat rv = (cv::Mat_<double>(3, 1) << rvecs_flat[3 * c], rvecs_flat[3 * c + 1], rvecs_flat[3 * c + 2]);
                            cv::Rodrigues(rv, Rs_opt[c]);
                            ts_opt[c] = (cv::Mat_<double>(3, 1) << ts_flat[3 * c], ts_flat[3 * c + 1], ts_flat[3 * c + 2]);
                        }
                        ba_med_all = vec_median(errs2);
                        swprintf(buf, 256, L"全局 BA 完成 (iter=%d, conv=%d): f=%.2f, k1=%+.5f, k2=%+.5f, 静态点=%d, 观测=%zu, 总中位=%.3f px",
                                 it2, conv2, intr.f, intr.k1, intr.k2, np2, oc2.size(), ba_med_all);
                        logw(buf);

                        for (int c = 0; c < n_cams; ++c) {
                            std::vector<double> ec;
                            for (size_t i = 0; i < oc2.size(); ++i) if (oc2[i] == c) ec.push_back(errs2[i]);
                            per_cam_obs[c] = (int)ec.size();
                            per_cam_matches[c] = per_cam_obs[c];
                            per_cam_err[c] = vec_median(ec);
                            double sum_sq = 0.0;
                            for (double e : ec) sum_sq += e * e;
                            per_cam_rmse[c] = ec.empty() ? 0.0 : std::sqrt(sum_sq / ec.size());
                            swprintf(buf, 256, L"  %ls: n=%4d, med=%.3f px, R=(%+.2f,%+.2f,%+.2f) deg",
                                     orig_names[order_orig[c]].c_str(), per_cam_obs[c], per_cam_err[c],
                                     rvecs_flat[3 * c] * 57.29578, rvecs_flat[3 * c + 1] * 57.29578, rvecs_flat[3 * c + 2] * 57.29578);
                            logw(buf);
                        }

                        /* Recover 6-parameter smooth quadratic 3D reference surface (multi-pair aware) */
                        prog(68, L"正在拟合 6 参数三维滑坡参考曲面...");
                        if (is_cancelled()) return 1;

                        /* Anchor depth validity range to BA static 3D point cloud */
                        std::vector<double> ba_zs;
                        ba_zs.reserve((size_t)np2);
                        for (int m = 0; m < np2; ++m) {
                            double zm = Xs2[3 * m + 2];
                            if (std::isfinite(zm) && zm > 0.1) ba_zs.push_back(zm);
                        }
                        double z_ba_p5 = ba_zs.empty() ? 3.0 : vec_percentile(ba_zs, 5.0);
                        double z_ba_med = ba_zs.empty() ? 7.5 : vec_median(ba_zs);
                        double z_ba_p95 = ba_zs.empty() ? 20.0 : vec_percentile(ba_zs, 95.0);
                        double z_valid_lo = std::max(0.3, std::min(1.5, 0.25 * z_ba_p5));
                        double z_valid_hi = std::max(60.0, 3.0 * z_ba_p95);

                        std::vector<cv::Vec3d> cam_ctrs(n_cams);
                        for (int c = 0; c < n_cams; ++c) cam_ctrs[c] = cam_center(Rs_opt[c], ts_opt[c]);
                        double max_bl = 0.0;
                        for (int a = 0; a < n_cams; ++a)
                            for (int b = a + 1; b < n_cams; ++b)
                                max_bl = std::max(max_bl, cv::norm(cam_ctrs[b] - cam_ctrs[a]));

                        std::vector<SlopeCamCache> scache_norm(n_cams);
                        std::vector<std::pair<int, int>> used_pairs;
                        std::vector<double> pair_Ra, pair_ta, pair_Rb, pair_tb;
                        std::vector<int> pair_axis_v;
                        std::vector<SlopeObs> all_obs;
                        double ortho_lim = std::max(30.0, 0.012 * w0);

                        auto append_pair_to_model = [&](int ca, int cb, int ax, const std::vector<SlopeObs> &obs_list) {
                            int p_idx = (int)used_pairs.size();
                            used_pairs.emplace_back(ca, cb);
                            for (int r = 0; r < 3; ++r)
                                for (int c = 0; c < 3; ++c)
                                    pair_Ra.push_back(Rs_opt[ca].at<double>(r, c));
                            for (int r = 0; r < 3; ++r)
                                pair_ta.push_back(ts_opt[ca].at<double>(r));
                            for (int r = 0; r < 3; ++r)
                                for (int c = 0; c < 3; ++c)
                                    pair_Rb.push_back(Rs_opt[cb].at<double>(r, c));
                            for (int r = 0; r < 3; ++r)
                                pair_tb.push_back(ts_opt[cb].at<double>(r));
                            pair_axis_v.push_back(ax);
                            for (SlopeObs o : obs_list) {
                                o.pair_idx = p_idx;
                                all_obs.push_back(o);
                            }
                        };

                        /* Pass 1: Fast path on primary stereo pair (0, s_idx) */
                        {
                            auto &ca_cache = ensure_slope_cache(0, scache_norm, grays, subject_poly, sensor_masks, scene_masks, K_opt, D_opt, Rs_opt, ts_opt, z_ba_med, shifts, false);
                            auto &cb_cache = ensure_slope_cache(s_idx, scache_norm, grays, subject_poly, sensor_masks, scene_masks, K_opt, D_opt, Rs_opt, ts_opt, z_ba_med, shifts, false);
                            int ax0 = 0;
                            auto obs0 = match_slope_pair(
                                0, 0, s_idx, ca_cache, cb_cache, K_opt, D_opt,
                                Rs_opt[0], ts_opt[0], Rs_opt[s_idx], ts_opt[s_idx],
                                subject_box, z_valid_lo, z_valid_hi,
                                0.72, 0.78, 40, ortho_lim, w0, h0, ax0
                            );
                            if (obs0.size() >= 60) {
                                append_pair_to_model(0, s_idx, ax0, obs0);
                            } else if (obs0.size() >= 10) {
                                append_pair_to_model(0, s_idx, ax0, obs0);
                            }
                        }

                        /* Build candidate high-baseline pairs for Pass 2 / Pass 3 */
                        struct CandPair {
                            int ca;
                            int cb;
                            int dt_orig;
                            double lat_bl;
                            bool has_ref;
                        };
                        std::vector<CandPair> cands;
                        auto build_cands = [&](double min_bl_frac, double min_lat_frac) {
                            cands.clear();
                            for (int a = 0; a < n_cams; ++a) {
                                for (int b = a + 1; b < n_cams; ++b) {
                                    if (a == 0 && b == s_idx) continue;
                                    int ca = a, cb = b;
                                    if (order_orig[ca] > order_orig[cb]) std::swap(ca, cb);
                                    double B = cv::norm(cam_ctrs[cb] - cam_ctrs[ca]);
                                    if (B < std::max(min_bl_frac * max_bl, 0.15)) continue;
                                    cv::Mat Rab = Rs_opt[cb] * Rs_opt[ca].t();
                                    cv::Mat tab = ts_opt[cb] - Rab * ts_opt[ca];
                                    double lat = std::max(std::fabs(tab.at<double>(0)), std::fabs(tab.at<double>(1)));
                                    if (lat < min_lat_frac * B) continue;
                                    cands.push_back({ca, cb, std::abs(order_orig[ca] - order_orig[cb]), lat, (ca == 0 || cb == 0)});
                                }
                            }
                            std::sort(cands.begin(), cands.end(), [](const CandPair &x, const CandPair &y) {
                                if (x.dt_orig != y.dt_orig) return x.dt_orig < y.dt_orig;
                                if (std::fabs(x.lat_bl - y.lat_bl) > 1e-6) return x.lat_bl > y.lat_bl;
                                return x.has_ref > y.has_ref;
                            });
                        };

                        /* Pass 2: Multi-pair expansion if fast path had < 60 valid points */
                        if (all_obs.size() < 60) {
                            build_cands(0.25, 0.25);
                            if (cands.empty()) build_cands(0.20, 0.0);
                            size_t n_try = std::min<size_t>(8, cands.size());
                            for (size_t ci = 0; ci < n_try; ++ci) {
                                if (is_cancelled()) return 1;
                                const auto &cp = cands[ci];
                                if (cp.dt_orig > 1 && all_obs.size() >= 120) break;
                                auto &ca_cache = ensure_slope_cache(cp.ca, scache_norm, grays, subject_poly, sensor_masks, scene_masks, K_opt, D_opt, Rs_opt, ts_opt, z_ba_med, shifts, false);
                                auto &cb_cache = ensure_slope_cache(cp.cb, scache_norm, grays, subject_poly, sensor_masks, scene_masks, K_opt, D_opt, Rs_opt, ts_opt, z_ba_med, shifts, false);
                                int ax = 0;
                                auto obs_p = match_slope_pair(
                                    0, cp.ca, cp.cb, ca_cache, cb_cache, K_opt, D_opt,
                                    Rs_opt[cp.ca], ts_opt[cp.ca], Rs_opt[cp.cb], ts_opt[cp.cb],
                                    subject_box, z_valid_lo, z_valid_hi,
                                    0.72, 0.78, 40, ortho_lim, w0, h0, ax
                                );
                                if (obs_p.size() >= 10) {
                                    append_pair_to_model(cp.ca, cp.cb, ax, obs_p);
                                }
                            }
                        }

                        /* Pass 3: CLAHE retry if total valid points < 20 */
                        if (all_obs.size() < 20) {
                            if (cands.empty()) {
                                build_cands(0.25, 0.25);
                                if (cands.empty()) build_cands(0.20, 0.0);
                            }
                            std::vector<SlopeCamCache> scache_clahe(n_cams);
                            std::vector<std::pair<int, int>> retry_pairs;
                            retry_pairs.emplace_back(0, s_idx);
                            for (size_t ci = 0; ci < std::min<size_t>(4, cands.size()); ++ci) {
                                retry_pairs.emplace_back(cands[ci].ca, cands[ci].cb);
                            }
                            used_pairs.clear();
                            pair_Ra.clear(); pair_ta.clear(); pair_Rb.clear(); pair_tb.clear(); pair_axis_v.clear();
                            all_obs.clear();
                            double ortho_tight = std::max(20.0, 0.008 * w0);
                            for (const auto &rp : retry_pairs) {
                                if (is_cancelled()) return 1;
                                auto &ca_cache = ensure_slope_cache(rp.first, scache_clahe, grays, subject_poly, sensor_masks, scene_masks, K_opt, D_opt, Rs_opt, ts_opt, z_ba_med, shifts, true);
                                auto &cb_cache = ensure_slope_cache(rp.second, scache_clahe, grays, subject_poly, sensor_masks, scene_masks, K_opt, D_opt, Rs_opt, ts_opt, z_ba_med, shifts, true);
                                int ax = 0;
                                auto obs_p = match_slope_pair(
                                    0, rp.first, rp.second, ca_cache, cb_cache, K_opt, D_opt,
                                    Rs_opt[rp.first], ts_opt[rp.first], Rs_opt[rp.second], ts_opt[rp.second],
                                    subject_box, z_valid_lo, z_valid_hi,
                                    0.80, 0.80, 0, ortho_tight, w0, h0, ax
                                );
                                if (obs_p.size() >= 8) {
                                    append_pair_to_model(rp.first, rp.second, ax, obs_p);
                                }
                            }
                        }

                        if (all_obs.size() >= 12 && !used_pairs.empty()) {
                            std::vector<int> pt_pair(all_obs.size());
                            std::vector<double> vx1(2 * all_obs.size()), vz(all_obs.size());
                            std::vector<double> vpa(2 * all_obs.size()), vpb(2 * all_obs.size());
                            for (size_t i = 0; i < all_obs.size(); ++i) {
                                pt_pair[i] = all_obs[i].pair_idx;
                                vx1[2 * i] = all_obs[i].x1;
                                vx1[2 * i + 1] = all_obs[i].y1;
                                vz[i] = all_obs[i].Z0;
                                vpa[2 * i] = all_obs[i].pa_x;
                                vpa[2 * i + 1] = all_obs[i].pa_y;
                                vpb[2 * i] = all_obs[i].pb_x;
                                vpb[2 * i + 1] = all_obs[i].pb_y;
                            }
                            std::vector<unsigned char> q_inl(all_obs.size(), 0);
                            int n_qinl = fit_quadratic_surface_multipair_c(
                                (int)used_pairs.size(),
                                pair_Ra.data(), pair_ta.data(),
                                pair_Rb.data(), pair_tb.data(),
                                pair_axis_v.data(),
                                (int)all_obs.size(), pt_pair.data(),
                                vx1.data(), vz.data(), vpa.data(), vpb.data(),
                                intr.f, cx, cy, intr.k1, intr.k2,
                                quad_coef, q_inl.data()
                            );
                            if (n_qinl < 0) {
                                set_err(L"三维二次参考曲面拟合失败。");
                                return -8;
                            }
                            z_p5 = vec_percentile(vz, 5.0);
                            z_p95 = vec_percentile(vz, 95.0);

                            /* Measure residual & rigid plane comparison across all used pairs */
                            std::vector<double> d_prim, d_ortho, d_pl;
                            cv::Mat Ap((int)vz.size(), 3, CV_64F), bp((int)vz.size(), 1, CV_64F);
                            for (size_t i = 0; i < vz.size(); ++i) {
                                Ap.at<double>((int)i, 0) = vx1[2 * i];
                                Ap.at<double>((int)i, 1) = vx1[2 * i + 1];
                                Ap.at<double>((int)i, 2) = 1.0;
                                bp.at<double>((int)i, 0) = vz[i];
                            }
                            cv::Mat cp;
                            cv::solve(Ap, bp, cp, cv::DECOMP_SVD);

                            for (size_t i = 0; i < all_obs.size(); ++i) {
                                const auto &o = all_obs[i];
                                int p = o.pair_idx;
                                int ax = pair_axis_v[p];
                                int ortho = 1 - ax;
                                const double *Ra_p = &pair_Ra[9 * p];
                                const double *ta_p = &pair_ta[3 * p];
                                const double *Rb_p = &pair_Rb[9 * p];
                                const double *tb_p = &pair_tb[3 * p];

                                auto eval_disp_err = [&](double zval, double &out_dp, double &out_do) {
                                    if (zval < 0.2) zval = 0.2;
                                    double X = o.x1 * zval, Y = o.y1 * zval, Z = zval;
                                    cv::Vec3d Xca(
                                        Ra_p[0] * X + Ra_p[1] * Y + Ra_p[2] * Z + ta_p[0],
                                        Ra_p[3] * X + Ra_p[4] * Y + Ra_p[5] * Z + ta_p[1],
                                        Ra_p[6] * X + Ra_p[7] * Y + Ra_p[8] * Z + ta_p[2]
                                    );
                                    cv::Vec3d Xcb(
                                        Rb_p[0] * X + Rb_p[1] * Y + Rb_p[2] * Z + tb_p[0],
                                        Rb_p[3] * X + Rb_p[4] * Y + Rb_p[5] * Z + tb_p[1],
                                        Rb_p[6] * X + Rb_p[7] * Y + Rb_p[8] * Z + tb_p[2]
                                    );
                                    auto pa = project_radial(Xca, intr.f, cx, cy, intr.k1, intr.k2);
                                    auto pb = project_radial(Xcb, intr.f, cx, cy, intr.k1, intr.k2);
                                    double obs_dx = o.pb_x - o.pa_x, obs_dy = o.pb_y - o.pa_y;
                                    double pre_dx = pb.x - pa.x, pre_dy = pb.y - pa.y;
                                    out_dp = (ax == 0) ? (obs_dx - pre_dx) : (obs_dy - pre_dy);
                                    out_do = (ortho == 0) ? (obs_dx - pre_dx) : (obs_dy - pre_dy);
                                };

                                double zq = quad_coef[0] + quad_coef[1] * o.x1 + quad_coef[2] * o.y1
                                          + quad_coef[3] * o.x1 * o.x1 + quad_coef[4] * o.x1 * o.y1 + quad_coef[5] * o.y1 * o.y1;
                                double dp_q = 0.0, do_q = 0.0;
                                eval_disp_err(zq, dp_q, do_q);
                                d_prim.push_back(std::fabs(dp_q));
                                d_ortho.push_back(do_q);

                                double zp = cp.at<double>(0) * o.x1 + cp.at<double>(1) * o.y1 + cp.at<double>(2);
                                double dp_p = 0.0, do_p = 0.0;
                                eval_disp_err(zp, dp_p, do_p);
                                d_pl.push_back(std::fabs(dp_p));
                            }
                            quad_med = vec_median(d_prim);
                            plane_med = vec_median(d_pl);
                            ortho_creep = vec_median(d_ortho);

                            std::wostringstream pdesc;
                            for (size_t pi = 0; pi < used_pairs.size(); ++pi) {
                                if (pi > 0) pdesc << L", ";
                                pdesc << L"(" << orig_names[order_orig[used_pairs[pi].first]]
                                      << L"-" << orig_names[order_orig[used_pairs[pi].second]] << L")";
                            }
                            const wchar_t *ax_lbl = (pair_axis_v[0] == 0) ? L"水平" : L"竖直";
                            const wchar_t *or_lbl = (pair_axis_v[0] == 0) ? L"竖向" : L"水平";
                            swprintf(buf, 256, L"三维参考曲面完成 (%zu对): %d/%zu 内点, %ls中位误差=%.2f px (刚性平面 %.2f px), 保留%ls位移=%+.2f px",
                                     used_pairs.size(), n_qinl, all_obs.size(), ax_lbl, quad_med, plane_med, or_lbl, ortho_creep);
                            logw(buf);
                            logw(L"  曲面匹配像对: " + pdesc.str());
                        } else if (fit_static_ba_plane_fallback(Xs2, np2, intr.f, cx, cy, subject_box, quad_coef)) {
                            z_p5 = z_ba_p5;
                            z_p95 = z_ba_p95;
                            quad_med = 0.0;
                            plane_med = 0.0;
                            ortho_creep = 0.0;
                            logw(L"警告：滑坡主体区域跨像对有效纹理过少，已自动回退为静态背景三维点云参考平面进行补偿。");
                        } else {
                            set_err(L"滑坡主体区域匹配点过少，且静态点云不足以拟合参考平面，请检查主体框。");
                            return -6;
                        }
                    }
                }
            }
        }

        if (mode_used == ALIGN_MODE_2D_HOMOGRAPHY) {
            prog(40, L"正在计算二维静态背景单应性...");
            cv::BFMatcher bf(cv::NORM_L2);
            for (int k = 1; k < n_cams; ++k) {
                if (is_cancelled()) return 1;
                std::vector<std::vector<cv::DMatch>> r0k;
                bf.knnMatch(des_list[0], des_list[k], r0k, 2);
                std::vector<cv::Point2d> u0, uk;
                for (const auto &p : r0k) {
                    if (p.size() == 2 && p[0].distance < 0.75f * p[1].distance) {
                        u0.push_back(kpts_und[0][p[0].queryIdx]);
                        uk.push_back(kpts_und[k][p[0].trainIdx]);
                    }
                }
                if (u0.size() < 8) {
                    set_err(L"二维背景匹配点不足: " + orig_names[order_orig[k]]);
                    return -9;
                }
                cv::Mat inl;
                cv::Mat H = cv::findHomography(u0, uk, cv::USAC_MAGSAC, 2.5, inl);
                if (H.empty()) {
                    set_err(L"二维单应性求解失败: " + orig_names[order_orig[k]]);
                    return -10;
                }
                Hs_2d[k] = H;
                per_cam_obs[k] = cv::countNonZero(inl);
                per_cam_matches[k] = (int)u0.size();
                per_cam_ratio[k] = u0.empty() ? 0.0 : (double)per_cam_obs[k] / (double)u0.size();
                std::vector<double> errors;
                errors.reserve((size_t)per_cam_obs[k]);
                for (size_t i = 0; i < u0.size(); ++i) {
                    if (!inl.at<unsigned char>((int)i, 0)) continue;
                    std::vector<cv::Point2d> src(1, u0[i]), projected;
                    cv::perspectiveTransform(src, projected, H);
                    errors.push_back(cv::norm(projected[0] - uk[i]));
                }
                per_cam_err[k] = vec_median(errors);
                double sum_sq = 0.0;
                for (double e : errors) sum_sq += e * e;
                per_cam_rmse[k] = errors.empty() ? 0.0 : std::sqrt(sum_sq / errors.size());
            }
            per_cam_obs[0] = (int)kpts_und[0].size();
            per_cam_matches[0] = per_cam_obs[0];
        }

        /* Single-pass INTER_LANCZOS4 remap for all frames */
        prog(74, L"正在执行单次高精度重采样 (INTER_LANCZOS4)...");
        std::vector<cv::Mat> aligned(n_cams);
        cv::Mat valid_overlap(h0, w0, CV_8UC1, cv::Scalar(1));
        double z_lo = (mode_used == ALIGN_MODE_3D_SURFACE) ? std::max(1.0, 0.4 * z_p5) : 1.5;
        double z_hi = (mode_used == ALIGN_MODE_3D_SURFACE) ? std::max(15.0, 2.2 * z_p95) : 60.0;

        for (int k = 0; k < n_cams; ++k) {
            if (is_cancelled()) return 1;
            cv::Mat mx, my;
            if (mode_used == ALIGN_MODE_3D_SURFACE) {
                build_remap_3d(w0, h0, K_opt, D_opt, Rs_opt[k], ts_opt[k], quad_coef, (k == 0), z_lo, z_hi, mx, my);
            } else {
                build_remap_2d(w0, h0, K_opt, D_opt, Hs_2d[k], mx, my);
            }
            cv::remap(imgs_bgr[k], aligned[k], mx, my, cv::INTER_LANCZOS4, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));
            cv::Mat vk = (mx >= 1.0f) & (mx <= (float)(w0 - 2)) & (my >= 1.0f) & (my <= (float)(h0 - 2));
            vk.convertTo(vk, CV_8UC1, 1.0 / 255.0);
            cv::bitwise_and(valid_overlap, vk, valid_overlap);
            prog(74 + (int)(15.0 * (k + 1) / n_cams), L"重采样完成: " + orig_names[order_orig[k]]);
        }

        /* Compute zero-border ROI crop box */
        int rx0, ry0, rx1, ry1;
        if (cfg->has_roi_box) {
            AlignBox nb;
            if (normalize_box(cfg->roi_box, w0, h0, nb)) {
                rx0 = nb.x1; ry0 = nb.y1; rx1 = nb.x2; ry1 = nb.y2;
            } else {
                rx0 = 0; ry0 = 0; rx1 = w0; ry1 = h0;
            }
        } else {
            int pad_x = std::max(20, (int)(0.03 * (subject_box.x2 - subject_box.x1)));
            int pad_top = std::max(20, (int)(0.02 * (subject_box.y2 - subject_box.y1)));
            int pad_bot = std::max(40, (int)(0.095 * (subject_box.y2 - subject_box.y1)));
            rx0 = std::max(0, subject_box.x1 - pad_x);
            rx1 = std::min(w0, subject_box.x2 + pad_x);
            ry0 = std::max(0, subject_box.y1 - pad_top);
            ry1 = std::min(h0, subject_box.y2 + pad_bot);
        }

        cv::Mat sub_v = valid_overlap(cv::Rect(rx0, ry0, rx1 - rx0, ry1 - ry0));
        int cx0 = rx0, cx1 = rx1, cy0 = ry0, cy1 = ry1;
        std::vector<int> row_ok, col_ok;
        for (int r = 0; r < sub_v.rows; ++r) {
            if (cv::countNonZero(sub_v.row(r)) == sub_v.cols) row_ok.push_back(r);
        }
        for (int c = 0; c < sub_v.cols; ++c) {
            if (cv::countNonZero(sub_v.col(c)) == sub_v.rows) col_ok.push_back(c);
        }
        if (row_ok.size() > 10 && col_ok.size() > 10) {
            cx0 = rx0 + col_ok.front();
            cx1 = rx0 + col_ok.back() + 1;
            cy0 = ry0 + row_ok.front();
            cy1 = ry0 + row_ok.back() + 1;
        }
        cv::Rect roi_rc(cx0, cy0, cx1 - cx0, cy1 - cy0);
        int invalid_oob = roi_rc.area() - cv::countNonZero(valid_overlap(roi_rc));

        swprintf(buf, 256, L"零黑边 ROI: x=[%d,%d) w=%d, y=[%d,%d) h=%d, 越界像素=%d",
                 cx0, cx1, cx1 - cx0, cy0, cy1, cy1 - cy0, invalid_oob);
        logw(buf);

        /* Export in original user list order */
        std::vector<int> inv_map(n_cams, 0);
        for (int int_i = 0; int_i < n_cams; ++int_i) inv_map[order_orig[int_i]] = int_i;

        std::wstring full_dir = path_join(out_dir, L"aligned_full");
        std::wstring roi_dir = path_join(out_dir, L"aligned_roi");
        if (cfg->export_full) mkdir_recursive_w(full_dir);
        if (cfg->export_roi) mkdir_recursive_w(roi_dir);
        std::wstring ext = fmt_ext(cfg->export_format);

        out_res->preview_roi = (AlignPreviewImg *)std::calloc((size_t)n_cams, sizeof(AlignPreviewImg));
        out_res->n_frames = n_cams;
        out_res->ref_index = ref_orig;
        out_res->mode_used = mode_used;
        out_res->full_w = w0;
        out_res->full_h = h0;
        out_res->roi_crop = {cx0, cy0, cx1, cy1};
        out_res->invalid_oob_px = invalid_oob;
        out_res->f_opt = K_opt.at<double>(0, 0);
        out_res->k1_opt = D_opt.at<double>(0);
        out_res->k2_opt = D_opt.at<double>(1);
        out_res->ba_med_px = ba_med_all;
        out_res->quad_med_px = quad_med;
        out_res->plane_med_px = plane_med;
        out_res->ortho_creep_med_px = ortho_creep;
        for (int orig_i = 0; orig_i < n_cams; ++orig_i) {
            int int_i = inv_map[orig_i];
            out_res->quality_obs[orig_i] = per_cam_obs[int_i];
            out_res->quality_matches[orig_i] = per_cam_matches[int_i];
            out_res->quality_inlier_ratio[orig_i] = per_cam_ratio[int_i];
            out_res->quality_med_px[orig_i] = per_cam_err[int_i];
            out_res->quality_rmse_px[orig_i] = per_cam_rmse[int_i];
        }
        wcsncpy(out_res->out_dir, out_dir.c_str(), 1023);

        prog(90, L"正在导出对齐图像...");
        for (int orig_i = 0; orig_i < n_cams; ++orig_i) {
            if (is_cancelled()) return 1;
            int int_i = inv_map[orig_i];
            std::wstring stem = path_stem(orig_paths[orig_i]);
            cv::Mat im_full = aligned[int_i];
            cv::Mat im_roi = im_full(roi_rc);
            if (cfg->export_full) {
                imwrite_w(path_join(full_dir, stem + L"_aligned" + ext), im_full, cfg->export_format);
            }
            if (cfg->export_roi) {
                imwrite_w(path_join(roi_dir, stem + L"_roi" + ext), im_roi, cfg->export_format);
            }
            out_res->preview_roi[orig_i] = mat_to_preview_rgb(im_roi, 1400);
        }

        if (cfg->export_displacement) {
            prog(92, L"正在测量主体位移并导出报告...");
            cv::Mat raw_mask(h0, w0, CV_8U, cv::Scalar(0));
            fill_poly_mask(raw_mask, subject_poly, 0, 0, 255);
            for (const auto &p : sensor_masks) fill_poly_mask(raw_mask, p, 0, 0, 0);
            for (const auto &p : scene_masks) fill_poly_mask(raw_mask, p, 0, 0, 0);
            cv::Mat mx, my, mask, valid_mask;
            cv::initUndistortRectifyMap(K_opt, D_opt, cv::Mat(), K_opt, raw_mask.size(), CV_32FC1, mx, my);
            cv::remap(raw_mask, mask, mx, my, cv::INTER_NEAREST);
            valid_overlap.convertTo(valid_mask, CV_8U, 255);
            cv::bitwise_and(mask, valid_mask, mask);
            cv::erode(mask, mask, cv::Mat::ones(9, 9, CV_8U));
            std::vector<cv::Mat> ordered;
            for (int i = 0; i < n_cams; ++i) ordered.push_back(aligned[inv_map[i]]);
            AlignConfigC report_cfg = *cfg;
            report_cfg.mode = mode_used;
            if (!export_displacement_report_cxx(ordered, orig_names, ref_orig, mask, valid_mask,
                                                report_cfg, out_dir, cancel_cb, userdata)) return 1;
            out_res->has_displacement_report = 1;
            logw(L"已导出位移测量报告: displacement_report.html / .csv / .json");
        }

        if (cfg->export_anaglyph) {
            prog(95, L"正在生成红青叠影验证图 (PNG + PDF)...");
            export_anaglyph_sheet(
                out_dir, orig_names, ref_orig, out_res->preview_roi,
                (mode_used == ALIGN_MODE_3D_SURFACE) ? "3D Quadratic Surface" : "2D Homography"
            );
            logw(L"已导出红青叠影验证图: verification\\anaglyph_comparison.png 与同名 .pdf");
        }

        if (cfg->export_metadata) {
            std::wstring meta_p = path_join(out_dir, L"alignment_metadata.json");
            FILE *fp = _wfopen(meta_p.c_str(), L"wb");
            if (fp) {
                std::ostringstream ss;
                ss << "{\n";
                ss << "  \"mode_used\": \"" << (mode_used == ALIGN_MODE_3D_SURFACE ? "3d_surface" : "2d_homography") << "\",\n";
                ss << "  \"ref_name\": \"" << json_escape(wide_to_utf8(orig_names[ref_orig])) << "\",\n";
                ss << "  \"full_size\": [" << w0 << ", " << h0 << "],\n";
                ss << "  \"roi_crop_xyxy\": [" << cx0 << ", " << cy0 << ", " << cx1 << ", " << cy1 << "],\n";
                ss << "  \"roi_size\": [" << (cx1 - cx0) << ", " << (cy1 - cy0) << "],\n";
                ss << "  \"roi_invalid_oob_px\": " << invalid_oob << ",\n";
                ss << "  \"has_displacement_report\": " << (out_res->has_displacement_report ? "true" : "false") << ",\n";
                ss << "  \"f\": " << out_res->f_opt << ", \"k1\": " << out_res->k1_opt << ", \"k2\": " << out_res->k2_opt << ",\n";
                ss << "  \"ba_median_px\": " << ba_med_all << ",\n";
                ss << "  \"quad_err_med_abs_px\": " << quad_med << ",\n";
                ss << "  \"plane_err_med_abs_px\": " << plane_med << ",\n";
                ss << "  \"ortho_creep_med_px\": " << ortho_creep << ",\n";
                ss << "  \"subject_box\": [" << subject_box.x1 << ", " << subject_box.y1 << ", " << subject_box.x2 << ", " << subject_box.y2 << "],\n";
                ss << "  \"subject_polygon\": "; write_json_poly(ss, subject_poly); ss << ",\n";
                ss << "  \"sensor_mask_polygons\": [";
                for (size_t i = 0; i < sensor_masks.size(); ++i) {
                    if (i > 0) ss << ", ";
                    write_json_poly(ss, sensor_masks[i]);
                }
                ss << "],\n";
                ss << "  \"scene_mask_polygons\": [";
                for (size_t i = 0; i < scene_masks.size(); ++i) {
                    if (i > 0) ss << ", ";
                    write_json_poly(ss, scene_masks[i]);
                }
                ss << "],\n";
                ss << "  \"quad_coef\": ["
                   << quad_coef[0] << ", " << quad_coef[1] << ", " << quad_coef[2] << ", "
                   << quad_coef[3] << ", " << quad_coef[4] << ", " << quad_coef[5] << "],\n";
                ss << "  \"frames\": [\n";
                for (int orig_i = 0; orig_i < n_cams; ++orig_i) {
                    int int_i = inv_map[orig_i];
                    ss << "    {\"name\": \"" << json_escape(wide_to_utf8(orig_names[orig_i]))
                       << "\", \"n_static_obs\": " << per_cam_obs[int_i]
                       << ", \"ba_median_px\": " << per_cam_err[int_i] << "}"
                       << (orig_i + 1 < n_cams ? "," : "") << "\n";
                }
                ss << "  ]\n}\n";
                std::string str = ss.str();
                fwrite(str.data(), 1, str.size(), fp);
                fclose(fp);
            }
        }

        if (mode_used == ALIGN_MODE_3D_SURFACE) {
            swprintf(out_res->summary, 512,
                     L"三维曲面配准完成 (%d张) | BA中位=%.2f px | 坡面水平误差=%.2f px | ROI=%dx%d (越界=%d)",
                     n_cams, ba_med_all, quad_med, cx1 - cx0, cy1 - cy0, invalid_oob);
        } else {
            swprintf(out_res->summary, 512,
                     L"二维单应性配准完成 (%d张) | ROI=%dx%d (越界=%d)",
                     n_cams, cx1 - cx0, cy1 - cy0, invalid_oob);
        }
        prog(100, out_res->summary);
        logw(out_res->summary);
        return 0;
    } catch (const std::exception &e) {
        set_err(utf8_to_wide(e.what()));
        return -99;
    }
}

} /* extern "C" */
