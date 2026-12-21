#include "align_core.h"
#include "ba_solver.h"
#include "independent_reference.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cwctype>
#include <limits>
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

/* ---------------- Pure Image-Only Calibration (Stage 1 + Stage 2 KG-IDR) ---------------- */

static double mad_sigma(const std::vector<double> &vals) {
    if (vals.empty()) return 0.0;
    double med = vec_median(vals);
    std::vector<double> ad;
    ad.reserve(vals.size());
    for (double v : vals) ad.push_back(std::fabs(v - med));
    return 1.4826 * vec_median(ad);
}

static cv::Vec3d cam_center_c(const cv::Mat &R, const cv::Mat &t) {
    cv::Mat c = -R.t() * t;
    return cv::Vec3d(c.at<double>(0), c.at<double>(1), c.at<double>(2));
}

static double tri_angle_deg(const cv::Vec3d &X, const cv::Vec3d &C1, const cv::Vec3d &C2) {
    cv::Vec3d v1 = X - C1, v2 = X - C2;
    double n1 = cv::norm(v1), n2 = cv::norm(v2);
    if (n1 < 1e-9 || n2 < 1e-9) return 0.0;
    double ca = std::max(-1.0, std::min(1.0, v1.dot(v2) / (n1 * n2)));
    return std::acos(ca) * (180.0 / 3.14159265358979323846);
}

static double hull_area_frac(const std::vector<cv::Point2d> &pts, int w, int h) {
    if (pts.size() < 3 || w <= 0 || h <= 0) return 0.0;
    std::vector<cv::Point2f> pf;
    pf.reserve(pts.size());
    for (const auto &p : pts) pf.emplace_back((float)p.x, (float)p.y);
    std::vector<cv::Point2f> hull;
    cv::convexHull(pf, hull);
    return cv::contourArea(hull) / ((double)w * (double)h);
}

static int64_t days_from_civil(int y, unsigned m, unsigned d) {
    y -= (m <= 2);
    const int64_t era = (y >= 0 ? y : y - 399) / 400;
    const unsigned yoe = (unsigned)(y - era * 400);
    const unsigned doy = (153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + d - 1;
    const unsigned doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    return era * 146097 + (int64_t)doe - 719468;
}

static bool parse_filename_timestamp_sec(const std::wstring &name, double &out_sec) {
    std::string s = wide_to_utf8(path_stem(name));
    auto parse_digits = [&](size_t pos, int len, int &val) -> bool {
        if (pos + (size_t)len > s.size()) return false;
        val = 0;
        for (int i = 0; i < len; ++i) {
            if (!std::isdigit((unsigned char)s[pos + i])) return false;
            val = val * 10 + (s[pos + i] - '0');
        }
        return true;
    };
    auto valid_dt = [&](int Y, int M, int D, int h, int mi, int se) -> bool {
        return Y >= 2000 && Y <= 2099 && M >= 1 && M <= 12 && D >= 1 && D <= 31 &&
               h >= 0 && h <= 23 && mi >= 0 && mi <= 59 && se >= 0 && se <= 59;
    };
    for (size_t i = 0; i + 14 <= s.size(); ++i) {
        if (s[i] != '2' || s[i + 1] != '0') continue;
        int Y, M, D, h, mi, se;
        if (parse_digits(i, 4, Y) && parse_digits(i + 4, 2, M) && parse_digits(i + 6, 2, D) &&
            parse_digits(i + 8, 2, h) && parse_digits(i + 10, 2, mi) && parse_digits(i + 12, 2, se) &&
            valid_dt(Y, M, D, h, mi, se)) {
            out_sec = (double)days_from_civil(Y, (unsigned)M, (unsigned)D) * 86400.0 + h * 3600.0 + mi * 60.0 + se;
            return true;
        }
        if (i + 15 <= s.size() && (s[i + 8] == '_' || s[i + 8] == '-') &&
            parse_digits(i, 4, Y) && parse_digits(i + 4, 2, M) && parse_digits(i + 6, 2, D) &&
            parse_digits(i + 9, 2, h) && parse_digits(i + 11, 2, mi) && parse_digits(i + 13, 2, se) &&
            valid_dt(Y, M, D, h, mi, se)) {
            out_sec = (double)days_from_civil(Y, (unsigned)M, (unsigned)D) * 86400.0 + h * 3600.0 + mi * 60.0 + se;
            return true;
        }
        if (i + 19 <= s.size() && (s[i + 4] == '-' || s[i + 4] == '_') &&
            (s[i + 7] == '-' || s[i + 7] == '_') &&
            (s[i + 10] == '_' || s[i + 10] == ' ' || s[i + 10] == 'T' || s[i + 10] == '-') &&
            (s[i + 13] == '-' || s[i + 13] == '_' || s[i + 13] == ':') &&
            (s[i + 16] == '-' || s[i + 16] == '_' || s[i + 16] == ':') &&
            parse_digits(i, 4, Y) && parse_digits(i + 5, 2, M) && parse_digits(i + 8, 2, D) &&
            parse_digits(i + 11, 2, h) && parse_digits(i + 14, 2, mi) && parse_digits(i + 17, 2, se) &&
            valid_dt(Y, M, D, h, mi, se)) {
            out_sec = (double)days_from_civil(Y, (unsigned)M, (unsigned)D) * 86400.0 + h * 3600.0 + mi * 60.0 + se;
            return true;
        }
    }
    return false;
}

static std::vector<double> extract_epoch_timestamps_c(
    const std::vector<std::wstring> &orig_names, std::string &out_src
) {
    int n = (int)orig_names.size();
    std::vector<double> secs(n, 0.0);
    bool all_ok = true;
    for (int i = 0; i < n; ++i) {
        if (!parse_filename_timestamp_sec(orig_names[i], secs[i])) {
            all_ok = false;
            break;
        }
    }
    if (all_ok && n >= 2) {
        bool inc = true;
        double sum_d = 0.0;
        for (int i = 1; i < n; ++i) {
            double d = secs[i] - secs[i - 1];
            if (!std::isfinite(d) || d <= 0.0) { inc = false; break; }
            sum_d += d;
        }
        if (inc && sum_d > 0.0) {
            double mean_step = sum_d / (double)(n - 1);
            std::vector<double> tau(n);
            for (int i = 0; i < n; ++i) tau[i] = (secs[i] - secs[0]) / mean_step;
            out_src = "parsed_timestamp";
            return tau;
        }
    }
    out_src = "uniform_index";
    std::vector<double> tau(n);
    for (int i = 0; i < n; ++i) tau[i] = (double)i;
    return tau;
}

static cv::Mat dilate_excl_mask(const cv::Mat &excl, int margin) {
    if (margin <= 0 || cv::countNonZero(excl) == 0) return excl.clone();
    cv::Mat ker = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(2 * margin + 1, 2 * margin + 1));
    cv::Mat out;
    cv::dilate(excl, out, ker, cv::Point(-1, -1), 1, cv::BORDER_CONSTANT, cv::Scalar(0));
    return out;
}

static AlignPolygon transform_poly_affine(const AlignPolygon &p, const cv::Mat &A) {
    AlignPolygon out;
    out.n_pts = std::min(p.n_pts, ALIGN_MAX_POLY_PTS);
    for (int i = 0; i < out.n_pts; ++i) {
        double x = (double)p.pts[i].x, y = (double)p.pts[i].y;
        double nx = A.at<double>(0, 0) * x + A.at<double>(0, 1) * y + A.at<double>(0, 2);
        double ny = A.at<double>(1, 0) * x + A.at<double>(1, 1) * y + A.at<double>(1, 2);
        out.pts[i] = {(int)std::llround(nx), (int)std::llround(ny)};
    }
    return out;
}

static cv::Mat fit_rigid_2d_soft_l1_c(
    const std::vector<cv::Point2f> &p0,
    const std::vector<cv::Point2f> &pk,
    double tol
) {
    size_t n = p0.size();
    cv::Mat A = (cv::Mat_<double>(2, 3) << 1.0, 0.0, 0.0, 0.0, 1.0, 0.0);
    if (n == 0) return A;
    double tol_s = std::max(tol, 1e-6);

    auto rigid_cost = [&](const cv::Mat &M) -> double {
        double a00 = M.at<double>(0, 0), a01 = M.at<double>(0, 1), tx = M.at<double>(0, 2);
        double a10 = M.at<double>(1, 0), a11 = M.at<double>(1, 1), ty = M.at<double>(1, 2);
        double sum = 0.0;
        for (size_t i = 0; i < n; ++i) {
            double ex = (a00 * p0[i].x + a01 * p0[i].y + tx - pk[i].x) / tol_s;
            double ey = (a10 * p0[i].x + a11 * p0[i].y + ty - pk[i].y) / tol_s;
            sum += std::sqrt(1.0 + ex * ex + ey * ey);
        }
        return sum;
    };

    size_t n_cand = std::min(n, (size_t)400);
    double best_cost = std::numeric_limits<double>::infinity();
    double best_tx = 0.0, best_ty = 0.0;
    for (size_t ci = 0; ci < n_cand; ++ci) {
        size_t idx = (n <= 400) ? ci : (size_t)((ci * (n - 1)) / 399);
        double tx = (double)pk[idx].x - (double)p0[idx].x;
        double ty = (double)pk[idx].y - (double)p0[idx].y;
        cv::Mat At = (cv::Mat_<double>(2, 3) << 1.0, 0.0, tx, 0.0, 1.0, ty);
        double c = rigid_cost(At);
        if (c < best_cost) { best_cost = c; best_tx = tx; best_ty = ty; }
    }
    A = (cv::Mat_<double>(2, 3) << 1.0, 0.0, best_tx, 0.0, 1.0, best_ty);

    // Large-roll fallback seed (projected strictly to scale == 1.0).
    if (n >= 6) {
        cv::Mat inl;
        cv::Mat A_r = cv::estimateAffinePartial2D(p0, pk, inl, cv::RANSAC, tol_s, 2000, 0.99);
        if (!A_r.empty() && !inl.empty() && cv::countNonZero(inl) >= 6 && cv::checkRange(A_r)) {
            double sc_r = std::hypot(A_r.at<double>(0, 0), A_r.at<double>(1, 0));
            if (sc_r >= 0.85 && sc_r <= 1.18) {
                double th_r = std::atan2(A_r.at<double>(1, 0), A_r.at<double>(0, 0));
                double cr = std::cos(th_r), sr = std::sin(th_r);
                std::vector<double> dxs, dys;
                for (size_t i = 0; i < n; ++i) {
                    if (!inl.at<uchar>((int)i, 0)) continue;
                    double rx = cr * p0[i].x - sr * p0[i].y;
                    double ry = sr * p0[i].x + cr * p0[i].y;
                    dxs.push_back((double)pk[i].x - rx);
                    dys.push_back((double)pk[i].y - ry);
                }
                if (!dxs.empty()) {
                    cv::Mat Ac = (cv::Mat_<double>(2, 3) << cr, -sr, vec_median(std::move(dxs)),
                                                            sr,  cr, vec_median(std::move(dys)));
                    if (rigid_cost(Ac) < 0.85 * best_cost) A = Ac;
                }
            }
        }
    }

    for (int it = 0; it < 8; ++it) {
        double a00 = A.at<double>(0, 0), a01 = A.at<double>(0, 1), tx = A.at<double>(0, 2);
        double a10 = A.at<double>(1, 0), a11 = A.at<double>(1, 1), ty = A.at<double>(1, 2);
        std::vector<double> wt(n, 0.0);
        double sw = 0.0, m0x = 0.0, m0y = 0.0, mkx = 0.0, mky = 0.0;
        for (size_t i = 0; i < n; ++i) {
            double ex = (a00 * p0[i].x + a01 * p0[i].y + tx - pk[i].x) / tol_s;
            double ey = (a10 * p0[i].x + a11 * p0[i].y + ty - pk[i].y) / tol_s;
            double w = 1.0 / std::sqrt(1.0 + ex * ex + ey * ey);
            wt[i] = w;
            sw += w;
            m0x += w * p0[i].x; m0y += w * p0[i].y;
            mkx += w * pk[i].x; mky += w * pk[i].y;
        }
        if (!std::isfinite(sw) || sw < 1e-12) break;
        m0x /= sw; m0y /= sw; mkx /= sw; mky /= sw;
        double sin_s = 0.0, cos_s = 0.0;
        for (size_t i = 0; i < n; ++i) {
            double q0x = p0[i].x - m0x, q0y = p0[i].y - m0y;
            double qkx = pk[i].x - mkx, qky = pk[i].y - mky;
            sin_s += wt[i] * (q0x * qky - q0y * qkx);
            cos_s += wt[i] * (q0x * qkx + q0y * qky);
        }
        double th = std::atan2(sin_s, cos_s);
        double ct = std::cos(th), st = std::sin(th);
        double ntx = mkx - (ct * m0x - st * m0y);
        double nty = mky - (st * m0x + ct * m0y);
        A = (cv::Mat_<double>(2, 3) << ct, -st, ntx, st, ct, nty);
    }
    return A;
}

static void estimate_coarse_affine_and_masks(
    const std::vector<cv::Mat> &grays,
    const AlignPolygon &subject_poly,
    const std::vector<AlignPolygon> &sensor_masks,
    const std::vector<AlignPolygon> &scene_masks,
    std::vector<std::pair<double, double>> &out_shifts,
    std::vector<cv::Mat> &out_static_masks
) {
    int n_cams = (int)grays.size();
    int h = grays[0].rows, w = grays[0].cols;
    int margin = std::max(12, (int)(0.005 * w));

    cv::Mat excl_sensor(h, w, CV_8UC1, cv::Scalar(0));
    for (const auto &p : sensor_masks) fill_poly_mask(excl_sensor, p, 0.0, 0.0, 255);
    cv::Mat excl_sensor_dil = dilate_excl_mask(excl_sensor, margin);
    cv::Mat sensor_valid;
    cv::bitwise_not(excl_sensor_dil, sensor_valid);

    cv::Mat excl_0 = excl_sensor.clone();
    fill_poly_mask(excl_0, subject_poly, 0.0, 0.0, 255);
    for (const auto &p : scene_masks) fill_poly_mask(excl_0, p, 0.0, 0.0, 255);
    cv::Mat static0;
    cv::bitwise_not(dilate_excl_mask(excl_0, margin), static0);

    auto sift = cv::SIFT::create(4000);
    std::vector<cv::KeyPoint> kp0;
    cv::Mat d0;
    sift->detectAndCompute(grays[0], static0, kp0, d0);
    cv::Mat d0r = compute_rootsift(d0);
    cv::BFMatcher bf(cv::NORM_L2);
    double tol = std::max(12.0, 0.0065 * w);

    out_shifts.assign(n_cams, {0.0, 0.0});
    out_static_masks.assign(n_cams, cv::Mat());
    out_static_masks[0] = static0;

    for (int k = 1; k < n_cams; ++k) {
        std::vector<cv::KeyPoint> kpk;
        cv::Mat dk;
        sift->detectAndCompute(grays[k], sensor_valid, kpk, dk);
        cv::Mat dkr = compute_rootsift(dk);
        cv::Mat A = (cv::Mat_<double>(2, 3) << 1.0, 0.0, 0.0, 0.0, 1.0, 0.0);

        if (!d0r.empty() && !dkr.empty() && kp0.size() >= 8 && kpk.size() >= 8) {
            std::vector<std::vector<cv::DMatch>> r0k, rk0;
            bf.knnMatch(d0r, dkr, r0k, 2);
            bf.knnMatch(dkr, d0r, rk0, 2);
            std::unordered_map<int, int> g0k, gk0;
            for (const auto &p : r0k) if (p.size() == 2 && p[0].distance < 0.75f * p[1].distance) g0k[p[0].queryIdx] = p[0].trainIdx;
            for (const auto &p : rk0) if (p.size() == 2 && p[0].distance < 0.75f * p[1].distance) gk0[p[0].queryIdx] = p[0].trainIdx;
            std::vector<cv::Point2f> p0, pk;
            for (const auto &kv : g0k) {
                auto it = gk0.find(kv.second);
                if (it != gk0.end() && it->second == kv.first) {
                    p0.push_back(kp0[kv.first].pt);
                    pk.push_back(kpk[kv.second].pt);
                }
            }
            if (p0.size() < 10) {
                p0.clear(); pk.clear();
                for (const auto &kv : g0k) {
                    p0.push_back(kp0[kv.first].pt);
                    pk.push_back(kpk[kv.second].pt);
                }
            }
            if (p0.size() >= 6) {
                A = fit_rigid_2d_soft_l1_c(p0, pk, tol);
            }
        }
        double cx0 = w * 0.5, cy0 = h * 0.5;
        double ckx = A.at<double>(0, 0) * cx0 + A.at<double>(0, 1) * cy0 + A.at<double>(0, 2);
        double cky = A.at<double>(1, 0) * cx0 + A.at<double>(1, 1) * cy0 + A.at<double>(1, 2);
        double dx_k = cx0 - ckx, dy_k = cy0 - cky;
        out_shifts[k] = {dx_k, dy_k};

        double shift_mag = std::hypot(dx_k, dy_k);
        int margin_k = std::min(std::max(margin, (int)std::llround(0.08 * shift_mag)), (int)(0.025 * w));
        cv::Mat excl_scene_k(h, w, CV_8UC1, cv::Scalar(0));
        fill_poly_mask(excl_scene_k, transform_poly_affine(subject_poly, A), 0.0, 0.0, 255);
        for (const auto &p : scene_masks) fill_poly_mask(excl_scene_k, transform_poly_affine(p, A), 0.0, 0.0, 255);
        cv::Mat excl_k_dil;
        cv::bitwise_or(excl_sensor_dil, dilate_excl_mask(excl_scene_k, margin_k), excl_k_dil);
        cv::bitwise_not(excl_k_dil, out_static_masks[k]);
    }
}

static void extract_grid_rootsift_scaled(
    const cv::Mat &gray,
    const cv::Mat &mask,
    int nx, int ny, int per_cell,
    std::vector<cv::Point2d> &out_pts,
    cv::Mat &out_des,
    std::vector<double> &out_weights
) {
    out_pts.clear();
    out_weights.clear();
    int h = gray.rows, w = gray.cols;
    int cw = w / nx, ch = h / ny;
    auto sift = cv::SIFT::create(per_cell * 2, 3, 0.01);
    std::vector<cv::Mat> des_parts;
    for (int iy = 0; iy < ny; ++iy) {
        for (int ix = 0; ix < nx; ++ix) {
            int x0 = ix * cw, x1 = (ix == nx - 1) ? w : (ix + 1) * cw;
            int y0 = iy * ch, y1 = (iy == ny - 1) ? h : (iy + 1) * ch;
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
                double sz = (double)kp[idx].size;
                out_weights.push_back(1.0 / std::sqrt(1.0 + (sz / 6.0) * (sz / 6.0)));
                des.row(idx).copyTo(sub_des.row(t));
            }
            des_parts.push_back(sub_des);
        }
    }
    if (des_parts.empty()) { out_des.release(); return; }
    cv::Mat merged;
    cv::vconcat(des_parts, merged);
    out_des = compute_rootsift(merged);
}

static void select_initial_distortion_c(
    const std::vector<std::vector<cv::Point2d>> &kpts_raw,
    const std::vector<cv::Mat> &des_list,
    int w, int h,
    double f_start, double k1_init, double k2_init,
    const std::vector<std::pair<double, double>> &shifts,
    double &out_k1, double &out_k2, bool &out_switched,
    double &out_init_med80, double &out_best_med80
) {
    out_k1 = k1_init; out_k2 = k2_init; out_switched = false;
    out_init_med80 = 0.0; out_best_med80 = 0.0;
    int n_cams = (int)kpts_raw.size();
    std::vector<int> order;
    for (int k = 1; k < n_cams; ++k) order.push_back(k);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return std::hypot(shifts[a].first, shifts[a].second) > std::hypot(shifts[b].first, shifts[b].second);
    });
    cv::BFMatcher bf(cv::NORM_L2);
    std::vector<cv::Point2d> p0, pk;
    for (int k : order) {
        if (des_list[0].rows < 20 || des_list[k].rows < 20) continue;
        std::vector<std::vector<cv::DMatch>> r0k, rk0;
        bf.knnMatch(des_list[0], des_list[k], r0k, 2);
        bf.knnMatch(des_list[k], des_list[0], rk0, 2);
        std::unordered_map<int, int> g0k, gk0;
        for (const auto &p : r0k) if (p.size() == 2 && p[0].distance < 0.75f * p[1].distance) g0k[p[0].queryIdx] = p[0].trainIdx;
        for (const auto &p : rk0) if (p.size() == 2 && p[0].distance < 0.75f * p[1].distance) gk0[p[0].queryIdx] = p[0].trainIdx;
        p0.clear(); pk.clear();
        for (const auto &kv : g0k) {
            auto it = gk0.find(kv.second);
            if (it != gk0.end() && it->second == kv.first) {
                p0.push_back(kpts_raw[0][kv.first]);
                pk.push_back(kpts_raw[k][kv.second]);
            }
        }
        if (p0.size() >= 40) break;
    }
    if (p0.size() < 40) return;

    cv::Mat K = (cv::Mat_<double>(3, 3) << f_start, 0, w * 0.5, 0, f_start, h * 0.5, 0, 0, 1);
    cv::Mat K_inv = K.inv();
    std::vector<std::pair<double, double>> cands = {{k1_init, k2_init}};
    for (double ck1 : {0.0, -0.05, -0.10, -0.15, 0.05}) {
        bool dup = false;
        for (const auto &e : cands) if (std::fabs(ck1 - e.first) < 1e-6 && std::fabs(e.second) < 1e-6) dup = true;
        if (!dup) cands.emplace_back(ck1, 0.0);
    }
    struct RawCandRes { double k1, k2; int inl; std::vector<double> errs; };
    struct CandRes { double k1, k2; int inl; double med80; };
    std::vector<RawCandRes> raw_res;
    int max_inl = 0;
    for (const auto &cd : cands) {
        cv::Mat D = (cv::Mat_<double>(5, 1) << cd.first, cd.second, 0, 0, 0);
        auto u0 = undistort_pts(p0, K, D);
        auto uk = undistort_pts(pk, K, D);
        bool pts_ok = true;
        for (size_t i = 0; i < u0.size(); ++i) {
            if (!std::isfinite(u0[i].x) || !std::isfinite(u0[i].y) ||
                !std::isfinite(uk[i].x) || !std::isfinite(uk[i].y)) {
                pts_ok = false; break;
            }
        }
        if (!pts_ok) continue;
        cv::Mat F, inl;
        cv::Mat E = cv::findEssentialMat(u0, uk, K, cv::USAC_MAGSAC, 0.999, 1.5, inl);
        if (!E.empty() && !inl.empty() && E.rows == 3 && E.cols == 3 && cv::countNonZero(inl) >= 20) {
            F = K_inv.t() * E * K_inv;
        } else {
            F = cv::findFundamentalMat(u0, uk, cv::USAC_MAGSAC, 1.5, 0.999, 3000, inl);
        }
        if (F.empty() || inl.empty() || F.rows != 3 || F.cols != 3) continue;
        int ninl = cv::countNonZero(inl);
        if (ninl < 20) continue;
        std::vector<double> errs;
        errs.reserve(u0.size());
        for (size_t i = 0; i < u0.size(); ++i) {
            cv::Vec3d x1(u0[i].x, u0[i].y, 1.0), x2(uk[i].x, uk[i].y, 1.0);
            cv::Mat l2m = F * cv::Mat(x1), l1m = F.t() * cv::Mat(x2);
            double d2 = std::fabs(l2m.at<double>(0) * x2[0] + l2m.at<double>(1) * x2[1] + l2m.at<double>(2)) /
                        (std::hypot(l2m.at<double>(0), l2m.at<double>(1)) + 1e-12);
            double d1 = std::fabs(l1m.at<double>(0) * x1[0] + l1m.at<double>(1) * x1[1] + l1m.at<double>(2)) /
                        (std::hypot(l1m.at<double>(0), l1m.at<double>(1)) + 1e-12);
            errs.push_back(0.5 * (d1 + d2));
        }
        std::sort(errs.begin(), errs.end());
        max_inl = std::max(max_inl, ninl);
        raw_res.push_back({cd.first, cd.second, ninl, std::move(errs)});
    }
    if (raw_res.empty()) return;
    int k_eval = std::max(20, std::min((int)p0.size(), (int)(0.80 * max_inl)));
    std::vector<CandRes> res;
    res.reserve(raw_res.size());
    for (const auto &rr : raw_res) {
        double med80 = (k_eval % 2 == 1)
            ? rr.errs[(size_t)(k_eval / 2)]
            : 0.5 * (rr.errs[(size_t)(k_eval / 2 - 1)] + rr.errs[(size_t)(k_eval / 2)]);
        res.push_back({rr.k1, rr.k2, rr.inl, med80});
    }
    out_init_med80 = res[0].med80;
    int min_inl = std::max(res[0].inl, (int)(0.90 * max_inl));
    CandRes best = res[0];
    bool has_best = false;
    for (const auto &r : res) {
        if (r.inl >= min_inl) {
            if (!has_best || r.med80 < best.med80) { best = r; has_best = true; }
        }
    }
    out_best_med80 = best.med80;
    if ((best.k1 != res[0].k1 || best.k2 != res[0].k2) &&
        res[0].med80 >= 1.0 &&
        best.med80 <= 0.60 * res[0].med80 && (res[0].med80 - best.med80) >= 0.40) {
        out_k1 = best.k1; out_k2 = best.k2; out_switched = true;
    }
}

static cv::Mat wahba_2pt(const cv::Vec3d &a1, const cv::Vec3d &a2, const cv::Vec3d &b1, const cv::Vec3d &b2) {
    cv::Mat H = cv::Mat::zeros(3, 3, CV_64F);
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            H.at<double>(r, c) = b1[r] * a1[c] + b2[r] * a2[c];
    cv::Mat W, U, Vt;
    cv::SVD::compute(H, W, U, Vt);
    cv::Mat R = U * Vt;
    if (cv::determinant(R) < 0.0) {
        cv::Mat S = cv::Mat::eye(3, 3, CV_64F);
        S.at<double>(2, 2) = -1.0;
        R = U * S * Vt;
    }
    return R;
}

static double wahba_global_p90_c(
    const std::vector<cv::Point2d> &ui, const std::vector<cv::Point2d> &uj, const cv::Mat &K
) {
    size_t n = ui.size();
    if (n < 3) return 0.0;
    double f = K.at<double>(0, 0), cx = K.at<double>(0, 2), cy = K.at<double>(1, 2);
    std::vector<cv::Vec3d> r0(n), b0(n), bk(n);
    cv::Mat H = cv::Mat::zeros(3, 3, CV_64F);
    for (size_t i = 0; i < n; ++i) {
        r0[i] = cv::Vec3d((ui[i].x - cx) / f, (ui[i].y - cy) / f, 1.0);
        cv::Vec3d rk((uj[i].x - cx) / f, (uj[i].y - cy) / f, 1.0);
        b0[i] = r0[i] / (cv::norm(r0[i]) + 1e-12);
        bk[i] = rk / (cv::norm(rk) + 1e-12);
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                H.at<double>(r, c) += bk[i][r] * b0[i][c];
    }
    cv::Mat W, U, Vt;
    cv::SVD::compute(H, W, U, Vt);
    cv::Mat R = U * Vt;
    if (cv::determinant(R) < 0.0) {
        cv::Mat S = cv::Mat::eye(3, 3, CV_64F);
        S.at<double>(2, 2) = -1.0;
        R = U * S * Vt;
    }
    std::vector<double> errs;
    errs.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        double X = R.at<double>(0, 0) * r0[i][0] + R.at<double>(0, 1) * r0[i][1] + R.at<double>(0, 2);
        double Y = R.at<double>(1, 0) * r0[i][0] + R.at<double>(1, 1) * r0[i][1] + R.at<double>(1, 2);
        double Z = std::max(1e-6, R.at<double>(2, 0) * r0[i][0] + R.at<double>(2, 1) * r0[i][1] + R.at<double>(2, 2));
        errs.push_back(std::hypot(f * (X / Z) + cx - uj[i].x, f * (Y / Z) + cy - uj[i].y));
    }
    return vec_percentile(std::move(errs), 90.0);
}

static void fit_pure_rotation_pair_c(
    const std::vector<cv::Point2d> &u0, const std::vector<cv::Point2d> &uk, const cv::Mat &K,
    cv::Mat &out_R, double &out_med, double &out_p90
) {
    size_t n = u0.size();
    out_R = cv::Mat::eye(3, 3, CV_64F);
    out_med = out_p90 = 1e9;
    if (n < 3) return;
    double f = K.at<double>(0, 0), cx = K.at<double>(0, 2), cy = K.at<double>(1, 2);
    std::vector<cv::Vec3d> r0(n), b0(n), bk(n);
    for (size_t i = 0; i < n; ++i) {
        r0[i] = cv::Vec3d((u0[i].x - cx) / f, (u0[i].y - cy) / f, 1.0);
        cv::Vec3d rk((uk[i].x - cx) / f, (uk[i].y - cy) / f, 1.0);
        b0[i] = r0[i] / (cv::norm(r0[i]) + 1e-12);
        bk[i] = rk / (cv::norm(rk) + 1e-12);
    }
    auto eval_errs = [&](const cv::Mat &R, std::vector<double> &errs) {
        errs.resize(n);
        for (size_t i = 0; i < n; ++i) {
            double X = R.at<double>(0, 0) * r0[i][0] + R.at<double>(0, 1) * r0[i][1] + R.at<double>(0, 2);
            double Y = R.at<double>(1, 0) * r0[i][0] + R.at<double>(1, 1) * r0[i][1] + R.at<double>(1, 2);
            double Z = R.at<double>(2, 0) * r0[i][0] + R.at<double>(2, 1) * r0[i][1] + R.at<double>(2, 2);
            if (Z <= 1e-6) { errs[i] = 1e9; continue; }
            errs[i] = std::hypot(f * (X / Z) + cx - uk[i].x, f * (Y / Z) + cy - uk[i].y);
        }
    };
    std::mt19937 rng(0);
    std::uniform_int_distribution<size_t> dist(0, n - 1);
    int best_cnt = 0;
    std::vector<double> errs;
    int n_iter = std::min(300, std::max(60, (int)n * 3));
    for (int it = 0; it < n_iter; ++it) {
        size_t i1 = dist(rng), i2 = dist(rng);
        if (i1 == i2) continue;
        cv::Mat Rc = wahba_2pt(b0[i1], b0[i2], bk[i1], bk[i2]);
        eval_errs(Rc, errs);
        int cnt = 0;
        for (double e : errs) if (e < 2.5) cnt++;
        if (cnt > best_cnt) { best_cnt = cnt; out_R = Rc.clone(); }
    }
    if (best_cnt >= 3) {
        eval_errs(out_R, errs);
        std::vector<size_t> inl;
        for (size_t i = 0; i < n; ++i) if (errs[i] < 2.5) inl.push_back(i);
        cv::Mat rv;
        cv::Rodrigues(out_R, rv);
        double lambda = 1e-3;
        auto cost_fn = [&](const cv::Mat &R_c) {
            double c = 0.0;
            for (size_t idx : inl) {
                double X = R_c.at<double>(0, 0) * r0[idx][0] + R_c.at<double>(0, 1) * r0[idx][1] + R_c.at<double>(0, 2);
                double Y = R_c.at<double>(1, 0) * r0[idx][0] + R_c.at<double>(1, 1) * r0[idx][1] + R_c.at<double>(1, 2);
                double Z = std::max(1e-6, R_c.at<double>(2, 0) * r0[idx][0] + R_c.at<double>(2, 1) * r0[idx][1] + R_c.at<double>(2, 2));
                double rx = f * (X / Z) + cx - uk[idx].x, ry = f * (Y / Z) + cy - uk[idx].y;
                c += std::sqrt(1.0 + rx * rx) - 1.0 + std::sqrt(1.0 + ry * ry) - 1.0;
            }
            return c;
        };
        cv::Mat Rcur = out_R.clone();
        double cost = cost_fn(Rcur);
        for (int it = 0; it < 20; ++it) {
            cv::Matx33d H = cv::Matx33d::zeros();
            cv::Vec3d g(0, 0, 0);
            for (size_t idx : inl) {
                double X = Rcur.at<double>(0, 0) * r0[idx][0] + Rcur.at<double>(0, 1) * r0[idx][1] + Rcur.at<double>(0, 2);
                double Y = Rcur.at<double>(1, 0) * r0[idx][0] + Rcur.at<double>(1, 1) * r0[idx][1] + Rcur.at<double>(1, 2);
                double Z = std::max(1e-6, Rcur.at<double>(2, 0) * r0[idx][0] + Rcur.at<double>(2, 1) * r0[idx][1] + Rcur.at<double>(2, 2));
                double px = f * (X / Z) + cx, py = f * (Y / Z) + cy;
                double rx = px - uk[idx].x, ry = py - uk[idx].y;
                double wx = 1.0 / std::sqrt(1.0 + rx * rx), wy = 1.0 / std::sqrt(1.0 + ry * ry);
                double Jx[3], Jy[3];
                for (int a = 0; a < 3; ++a) {
                    cv::Mat rvp = rv.clone();
                    rvp.at<double>(a) += 1e-6;
                    cv::Mat Rp;
                    cv::Rodrigues(rvp, Rp);
                    double Xp = Rp.at<double>(0, 0) * r0[idx][0] + Rp.at<double>(0, 1) * r0[idx][1] + Rp.at<double>(0, 2);
                    double Yp = Rp.at<double>(1, 0) * r0[idx][0] + Rp.at<double>(1, 1) * r0[idx][1] + Rp.at<double>(1, 2);
                    double Zp = std::max(1e-6, Rp.at<double>(2, 0) * r0[idx][0] + Rp.at<double>(2, 1) * r0[idx][1] + Rp.at<double>(2, 2));
                    Jx[a] = (f * (Xp / Zp) + cx - px) / 1e-6;
                    Jy[a] = (f * (Yp / Zp) + cy - py) / 1e-6;
                }
                for (int a = 0; a < 3; ++a) {
                    g[a] -= wx * Jx[a] * rx + wy * Jy[a] * ry;
                    for (int b = 0; b < 3; ++b) H(a, b) += wx * Jx[a] * Jx[b] + wy * Jy[a] * Jy[b];
                }
            }
            for (int a = 0; a < 3; ++a) H(a, a) += lambda * (H(a, a) > 1e-6 ? H(a, a) : 1.0) + 1e-9;
            cv::Vec3d dr;
            if (!cv::solve(H, g, dr)) break;
            cv::Mat rvn = rv + cv::Mat(dr);
            cv::Mat Rn;
            cv::Rodrigues(rvn, Rn);
            double cn = cost_fn(Rn);
            if (std::isfinite(cn) && cn < cost) {
                double rel = (cost - cn) / (cost + 1e-12);
                rv = rvn; Rcur = Rn; cost = cn; lambda = std::max(1e-7, lambda * 0.3);
                if (rel < 1e-7) break;
            } else {
                lambda *= 5.0;
                if (lambda > 1e10) break;
            }
        }
        out_R = Rcur;
    }
    eval_errs(out_R, errs);
    out_med = vec_median(errs);
    out_p90 = vec_percentile(errs, 90.0);
}

static void undistort_raw_vec_c(
    const cv::Point2d &pt, double f, double cx, double cy, double k1, double k2, double &x, double &y
) {
    double xd = (pt.x - cx) / f, yd = (pt.y - cy) / f;
    x = xd; y = yd;
    for (int it = 0; it < 5; ++it) {
        double r2 = x * x + y * y;
        double rad = 1.0 + k1 * r2 + k2 * r2 * r2;
        if (std::fabs(rad) < 1e-6) rad = 1.0;
        x = xd / rad; y = yd / rad;
    }
}

static void run_rotation_only_ba_c(
    const std::map<std::pair<int, int>, std::vector<std::pair<int, int>>> &pair_matches,
    const std::vector<std::vector<cv::Point2d>> &kpts_raw,
    int n_cams, double f_start, double cx, double cy, double k1_start, double k2_start,
    const std::vector<cv::Mat> &Rs_init,
    cv::Mat &out_K, cv::Mat &out_D, std::vector<cv::Mat> &out_Rs,
    std::vector<int> &per_obs, std::vector<int> &per_mat, std::vector<double> &per_rat,
    std::vector<double> &per_med, std::vector<double> &per_rmse
) {
    struct RObs { int a, b; cv::Point2d pa, pb; };
    std::vector<RObs> obs;
    for (const auto &kv : pair_matches) {
        int a = kv.first.first, b = kv.first.second;
        for (const auto &m : kv.second) obs.push_back({a, b, kpts_raw[a][m.first], kpts_raw[b][m.second]});
    }
    out_K = (cv::Mat_<double>(3, 3) << f_start, 0, cx, 0, f_start, cy, 0, 0, 1);
    out_D = (cv::Mat_<double>(5, 1) << k1_start, k2_start, 0, 0, 0);
    out_Rs = Rs_init;
    per_obs.assign(n_cams, 0); per_mat.assign(n_cams, 0);
    per_rat.assign(n_cams, 0.0); per_med.assign(n_cams, 0.0); per_rmse.assign(n_cams, 0.0);
    if (obs.empty()) return;

    auto eval_all = [&](double k1, double k2, const std::vector<cv::Mat> &Rs, std::vector<double> &errs) {
        errs.resize(obs.size());
        for (size_t i = 0; i < obs.size(); ++i) {
            double xa, ya;
            undistort_raw_vec_c(obs[i].pa, f_start, cx, cy, k1, k2, xa, ya);
            cv::Mat Rab = Rs[obs[i].b] * Rs[obs[i].a].t();
            cv::Vec3d rb(
                Rab.at<double>(0, 0) * xa + Rab.at<double>(0, 1) * ya + Rab.at<double>(0, 2),
                Rab.at<double>(1, 0) * xa + Rab.at<double>(1, 1) * ya + Rab.at<double>(1, 2),
                Rab.at<double>(2, 0) * xa + Rab.at<double>(2, 1) * ya + Rab.at<double>(2, 2)
            );
            cv::Point2d pr = project_radial(rb, f_start, cx, cy, k1, k2);
            errs[i] = cv::norm(pr - obs[i].pb);
        }
    };

    auto solve_rot = [&](const std::vector<uchar> &keep, bool opt_d,
                         double &k1, double &k2, std::vector<cv::Mat> &Rs) {
        int nd = (opt_d ? 2 : 0) + 3 * (n_cams - 1);
        std::vector<cv::Vec3d> rvs(n_cams, cv::Vec3d(0, 0, 0));
        for (int c = 1; c < n_cams; ++c) {
            cv::Mat rv; cv::Rodrigues(Rs[c], rv);
            rvs[c] = cv::Vec3d(rv.at<double>(0), rv.at<double>(1), rv.at<double>(2));
        }
        auto huber_c = [](double r) { return std::sqrt(1.0 + r * r) - 1.0; };
        auto huber_w = [](double r) { return 1.0 / std::sqrt(1.0 + r * r); };
        auto pack_eval = [&](double ck1, double ck2, const std::vector<cv::Vec3d> &crvs,
                             std::vector<cv::Mat> &Rm) {
            Rm.resize(n_cams); Rm[0] = cv::Mat::eye(3, 3, CV_64F);
            for (int c = 1; c < n_cams; ++c) cv::Rodrigues(crvs[c], Rm[c]);
            double cost = 0.0;
            for (size_t i = 0; i < obs.size(); ++i) {
                if (!keep[i]) continue;
                double xa, ya;
                undistort_raw_vec_c(obs[i].pa, f_start, cx, cy, ck1, ck2, xa, ya);
                cv::Mat Rab = Rm[obs[i].b] * Rm[obs[i].a].t();
                cv::Vec3d rb(
                    Rab.at<double>(0, 0) * xa + Rab.at<double>(0, 1) * ya + Rab.at<double>(0, 2),
                    Rab.at<double>(1, 0) * xa + Rab.at<double>(1, 1) * ya + Rab.at<double>(1, 2),
                    Rab.at<double>(2, 0) * xa + Rab.at<double>(2, 1) * ya + Rab.at<double>(2, 2)
                );
                cv::Point2d pr = project_radial(rb, f_start, cx, cy, ck1, ck2);
                cost += huber_c(pr.x - obs[i].pb.x) + huber_c(pr.y - obs[i].pb.y);
            }
            if (opt_d) {
                cost += huber_c(3.0 * (ck1 - k1_start)) + huber_c(8.0 * ck2);
            }
            return cost;
        };
        std::vector<cv::Mat> Rm;
        double cost = pack_eval(k1, k2, rvs, Rm);
        double lambda = 1e-3;
        for (int it = 0; it < 25; ++it) {
            cv::Mat H = cv::Mat::zeros(nd, nd, CV_64F);
            cv::Mat g = cv::Mat::zeros(nd, 1, CV_64F);
            int off_r = opt_d ? 2 : 0;
            for (size_t i = 0; i < obs.size(); ++i) {
                if (!keep[i]) continue;
                double xa, ya;
                undistort_raw_vec_c(obs[i].pa, f_start, cx, cy, k1, k2, xa, ya);
                cv::Mat Rab = Rm[obs[i].b] * Rm[obs[i].a].t();
                cv::Vec3d rb(
                    Rab.at<double>(0, 0) * xa + Rab.at<double>(0, 1) * ya + Rab.at<double>(0, 2),
                    Rab.at<double>(1, 0) * xa + Rab.at<double>(1, 1) * ya + Rab.at<double>(1, 2),
                    Rab.at<double>(2, 0) * xa + Rab.at<double>(2, 1) * ya + Rab.at<double>(2, 2)
                );
                cv::Point2d pr = project_radial(rb, f_start, cx, cy, k1, k2);
                double rx = pr.x - obs[i].pb.x, ry = pr.y - obs[i].pb.y;
                double wx = huber_w(rx), wy = huber_w(ry);
                int idxs[8]; double Jx[8], Jy[8]; int nc = 0;
                auto add_diff = [&](int pi, double dpx, double dpy) {
                    idxs[nc] = pi; Jx[nc] = dpx; Jy[nc] = dpy; nc++;
                };
                if (opt_d) {
                    double ek = 1e-6;
                    double x1, y1; undistort_raw_vec_c(obs[i].pa, f_start, cx, cy, k1 + ek, k2, x1, y1);
                    cv::Point2d p1 = project_radial(cv::Vec3d(
                        Rab.at<double>(0, 0) * x1 + Rab.at<double>(0, 1) * y1 + Rab.at<double>(0, 2),
                        Rab.at<double>(1, 0) * x1 + Rab.at<double>(1, 1) * y1 + Rab.at<double>(1, 2),
                        Rab.at<double>(2, 0) * x1 + Rab.at<double>(2, 1) * y1 + Rab.at<double>(2, 2)), f_start, cx, cy, k1 + ek, k2);
                    add_diff(0, (p1.x - pr.x) / ek, (p1.y - pr.y) / ek);
                    undistort_raw_vec_c(obs[i].pa, f_start, cx, cy, k1, k2 + ek, x1, y1);
                    cv::Point2d p2 = project_radial(cv::Vec3d(
                        Rab.at<double>(0, 0) * x1 + Rab.at<double>(0, 1) * y1 + Rab.at<double>(0, 2),
                        Rab.at<double>(1, 0) * x1 + Rab.at<double>(1, 1) * y1 + Rab.at<double>(1, 2),
                        Rab.at<double>(2, 0) * x1 + Rab.at<double>(2, 1) * y1 + Rab.at<double>(2, 2)), f_start, cx, cy, k1, k2 + ek);
                    add_diff(1, (p2.x - pr.x) / ek, (p2.y - pr.y) / ek);
                }
                for (int which = 0; which < 2; ++which) {
                    int c = (which == 0) ? obs[i].a : obs[i].b;
                    if (c == 0) continue;
                    for (int a = 0; a < 3; ++a) {
                        cv::Vec3d rp = rvs[c]; rp[a] += 1e-6;
                        cv::Mat Rp; cv::Rodrigues(rp, Rp);
                        cv::Mat Ra_m = (which == 0) ? Rp : Rm[obs[i].a];
                        cv::Mat Rb_m = (which == 1) ? Rp : Rm[obs[i].b];
                        cv::Mat R2 = Rb_m * Ra_m.t();
                        cv::Point2d pp = project_radial(cv::Vec3d(
                            R2.at<double>(0, 0) * xa + R2.at<double>(0, 1) * ya + R2.at<double>(0, 2),
                            R2.at<double>(1, 0) * xa + R2.at<double>(1, 1) * ya + R2.at<double>(1, 2),
                            R2.at<double>(2, 0) * xa + R2.at<double>(2, 1) * ya + R2.at<double>(2, 2)), f_start, cx, cy, k1, k2);
                        add_diff(off_r + 3 * (c - 1) + a, (pp.x - pr.x) / 1e-6, (pp.y - pr.y) / 1e-6);
                    }
                }
                for (int p = 0; p < nc; ++p) {
                    g.at<double>(idxs[p]) -= wx * Jx[p] * rx + wy * Jy[p] * ry;
                    for (int q = 0; q < nc; ++q)
                        H.at<double>(idxs[p], idxs[q]) += wx * Jx[p] * Jx[q] + wy * Jy[p] * Jy[q];
                }
            }
            if (opt_d) {
                double r1 = 3.0 * (k1 - k1_start), r2 = 8.0 * k2;
                double w1 = huber_w(r1), w2 = huber_w(r2);
                H.at<double>(0, 0) += w1 * 9.0;  g.at<double>(0) -= w1 * 3.0 * r1;
                H.at<double>(1, 1) += w2 * 64.0; g.at<double>(1) -= w2 * 8.0 * r2;
            }
            for (int a = 0; a < nd; ++a) H.at<double>(a, a) += lambda * std::max(1.0, H.at<double>(a, a)) + 1e-9;
            cv::Mat dp;
            if (!cv::solve(H, g, dp, cv::DECOMP_LU)) break;
            double nk1 = opt_d ? std::max(-0.35, std::min(0.15, k1 + dp.at<double>(0))) : k1;
            double nk2 = opt_d ? std::max(-0.25, std::min(0.25, k2 + dp.at<double>(1))) : k2;
            std::vector<cv::Vec3d> nrvs = rvs;
            for (int c = 1; c < n_cams; ++c)
                for (int a = 0; a < 3; ++a) nrvs[c][a] += dp.at<double>(off_r + 3 * (c - 1) + a);
            std::vector<cv::Mat> nRm;
            double nc = pack_eval(nk1, nk2, nrvs, nRm);
            if (std::isfinite(nc) && nc < cost) {
                double rel = (cost - nc) / (cost + 1e-12);
                k1 = nk1; k2 = nk2; rvs = nrvs; Rm = nRm; cost = nc;
                lambda = std::max(1e-7, lambda * 0.3);
                if (rel < 1e-7) break;
            } else {
                lambda *= 5.0;
                if (lambda > 1e10) break;
            }
        }
        Rs = Rm;
    };

    std::vector<uchar> keep(obs.size(), 1);
    double k1_1 = k1_start, k2_1 = k2_start;
    std::vector<cv::Mat> Rs1 = Rs_init;
    solve_rot(keep, true, k1_1, k2_1, Rs1);
    std::vector<double> e1;
    eval_all(k1_1, k2_1, Rs1, e1);
    double thr = std::max(2.5, 3.5 * mad_sigma(e1));
    int kept = 0;
    for (size_t i = 0; i < obs.size(); ++i) { keep[i] = (e1[i] <= thr) ? 1 : 0; kept += keep[i]; }
    if (kept < 10) keep.assign(obs.size(), 1);

    double k1_f = k1_1, k2_f = k2_1;
    std::vector<cv::Mat> Rs_f = Rs1;
    solve_rot(keep, true, k1_f, k2_f, Rs_f);
    std::vector<double> ef;
    eval_all(k1_f, k2_f, Rs_f, ef);

    double k1_x = k1_start, k2_x = k2_start;
    std::vector<cv::Mat> Rs_x = Rs_init;
    solve_rot(keep, false, k1_x, k2_x, Rs_x);
    std::vector<double> ex;
    eval_all(k1_start, k2_start, Rs_x, ex);

    double sf = 0.0, sx = 0.0; int cn = 0;
    for (size_t i = 0; i < obs.size(); ++i) if (keep[i]) { sf += ef[i] * ef[i]; sx += ex[i] * ex[i]; cn++; }
    bool hit_b = (std::fabs(k1_f + 0.35) < 1e-3 || std::fabs(k1_f - 0.15) < 1e-3 ||
                  std::fabs(k2_f + 0.25) < 1e-3 || std::fabs(k2_f - 0.25) < 1e-3);
    std::vector<double> e_opt;
    if (hit_b || (cn > 0 && std::sqrt(sf / cn) > std::sqrt(sx / cn) * 1.02)) {
        out_D = (cv::Mat_<double>(5, 1) << k1_start, k2_start, 0, 0, 0);
        out_Rs = Rs_x; e_opt = ex;
    } else {
        out_D = (cv::Mat_<double>(5, 1) << k1_f, k2_f, 0, 0, 0);
        out_Rs = Rs_f; e_opt = ef;
    }
    per_obs[0] = per_mat[0] = (int)kpts_raw[0].size(); per_rat[0] = 1.0;
    for (int c = 1; c < n_cams; ++c) {
        std::vector<double> ec; double sq = 0.0; int mt = 0;
        for (size_t i = 0; i < obs.size(); ++i) {
            if (obs[i].a == 0 && obs[i].b == c) {
                mt++;
                if (keep[i]) { ec.push_back(e_opt[i]); sq += e_opt[i] * e_opt[i]; }
            }
        }
        per_obs[c] = (int)ec.size(); per_mat[c] = mt;
        per_rat[c] = mt > 0 ? (double)ec.size() / mt : 0.0;
        per_med[c] = vec_median(ec);
        per_rmse[c] = ec.empty() ? 0.0 : std::sqrt(sq / ec.size());
    }
}

static cv::Vec3d triangulate_mv_c(
    const std::vector<std::tuple<int, double, double>> &obs,
    const cv::Mat &K, const std::vector<cv::Mat> &Rs, const std::vector<cv::Mat> &ts, bool &ok
) {
    cv::Mat A((int)obs.size() * 2, 4, CV_64F);
    for (size_t i = 0; i < obs.size(); ++i) {
        int c = std::get<0>(obs[i]);
        double u = std::get<1>(obs[i]), v = std::get<2>(obs[i]);
        cv::Mat Rt;
        cv::hconcat(Rs[c], ts[c], Rt);
        cv::Mat P = K * Rt;
        for (int j = 0; j < 4; ++j) {
            A.at<double>((int)i * 2, j) = u * P.at<double>(2, j) - P.at<double>(0, j);
            A.at<double>((int)i * 2 + 1, j) = v * P.at<double>(2, j) - P.at<double>(1, j);
        }
    }
    cv::Mat W, U, Vt;
    cv::SVD::compute(A, W, U, Vt, cv::SVD::FULL_UV);
    double w3 = Vt.at<double>(3, 3);
    if (std::fabs(w3) < 1e-9) { ok = false; return cv::Vec3d(0, 0, 0); }
    ok = true;
    return cv::Vec3d(Vt.at<double>(3, 0) / w3, Vt.at<double>(3, 1) / w3, Vt.at<double>(3, 2) / w3);
}

static std::vector<std::pair<int, int>> compute_pair_list_c(int n) {
    std::set<std::pair<int, int>> s;
    if (n <= 10) {
        for (int i = 0; i < n; ++i)
            for (int j = i + 1; j < n; ++j) s.emplace(i, j);
    } else {
        for (int k = 1; k < n; ++k) s.emplace(0, k);
        for (int i = 0; i < n; ++i)
            for (int st : {1, 2}) if (i + st < n) s.emplace(i, i + st);
        int nk = std::min(6, n);
        std::vector<int> kf(nk);
        for (int i = 0; i < nk; ++i) kf[i] = (int)std::llround((double)i * (n - 1) / std::max(1, nk - 1));
        for (int a = 0; a < nk; ++a)
            for (int b = a + 1; b < nk; ++b)
                if (kf[a] != kf[b]) s.emplace(std::min(kf[a], kf[b]), std::max(kf[a], kf[b]));
    }
    return std::vector<std::pair<int, int>>(s.begin(), s.end());
}

static bool match_patch_params(
    const cv::Mat &tpl, const cv::Mat &image, const cv::Point2d &guess,
    int radius, double min_score, double min_gap, double min_std, cv::Point2d &point
) {
    if (!std::isfinite(guess.x) || !std::isfinite(guess.y)) return false;
    cv::Scalar mean, stddev;
    cv::meanStdDev(tpl, mean, stddev);
    if (stddev[0] < min_std) return false;
    int pr_x = tpl.cols / 2, pr_y = tpl.rows / 2;
    int x0 = std::max(0, cvRound(guess.x) - radius - pr_x);
    int y0 = std::max(0, cvRound(guess.y) - radius - pr_y);
    int x1 = std::min(image.cols, cvRound(guess.x) + radius + pr_x + 1);
    int y1 = std::min(image.rows, cvRound(guess.y) + radius + pr_y + 1);
    if (x1 - x0 < tpl.cols + 2 || y1 - y0 < tpl.rows + 2) return false;
    cv::Mat response;
    cv::matchTemplate(image(cv::Rect(x0, y0, x1 - x0, y1 - y0)), tpl, response, cv::TM_CCOEFF_NORMED);
    double score = -1.0, second = -1.0;
    cv::Point peak;
    cv::minMaxLoc(response, nullptr, &score, nullptr, &peak);
    if (!std::isfinite(score) || score < min_score) return false;
    if (min_gap > 0.0) {
        if (peak.x <= 0 || peak.y <= 0 || peak.x >= response.cols - 1 || peak.y >= response.rows - 1) return false;
        auto a = [&](int x, int y) { return (double)response.at<float>(peak.y + y, peak.x + x); };
        double gx = (a(1, 0) - a(-1, 0)) * 0.5, gy = (a(0, 1) - a(0, -1)) * 0.5;
        double hxx = a(1, 0) - 2.0 * a(0, 0) + a(-1, 0);
        double hyy = a(0, 1) - 2.0 * a(0, 0) + a(0, -1);
        double hxy = (a(1, 1) - a(-1, 1) - a(1, -1) + a(-1, -1)) * 0.25;
        double max_eig = 0.5 * (hxx + hyy + std::hypot(hxx - hyy, 2.0 * hxy));
        cv::Matx22d H(hxx, hxy, hxy, hyy);
        cv::Vec2d grad(-gx, -gy), delta;
        if (max_eig >= -1e-6 || !cv::solve(H, grad, delta) || std::abs(delta[0]) > 1.0 || std::abs(delta[1]) > 1.0) return false;
        int ex0 = std::max(0, peak.x - 5), ey0 = std::max(0, peak.y - 5);
        int ex1 = std::min(response.cols, peak.x + 6), ey1 = std::min(response.rows, peak.y + 6);
        response(cv::Rect(ex0, ey0, ex1 - ex0, ey1 - ey0)).setTo(-1);
        cv::minMaxLoc(response, nullptr, &second);
        if (score - second < min_gap) return false;
        point = cv::Point2d(x0 + peak.x + pr_x + delta[0], y0 + peak.y + pr_y + delta[1]);
    } else {
        point = cv::Point2d(x0 + peak.x + pr_x, y0 + peak.y + pr_y);
    }
    return point.x >= pr_x + 1 && point.x < image.cols - pr_x - 1 &&
           point.y >= pr_y + 1 && point.y < image.rows - pr_y - 1;
}

static bool coarse_to_fine_fb_track_c(
    const cv::Mat &im_b, const cv::Mat &im_t, const cv::Mat &im_bc, const cv::Mat &im_tc,
    const cv::Point2d &pt_b, int patch_sz, int patch_c, double sc_eff, int coarse_rad_c,
    cv::Point2d &out_pt
) {
    cv::Point2d pt_bc(pt_b.x * sc_eff, pt_b.y * sc_eff), hit_c, hit_f, back;
    cv::Mat tpl_c, tpl_f, tpl_rev;
    cv::getRectSubPix(im_bc, cv::Size(patch_c, patch_c), cv::Point2f((float)pt_bc.x, (float)pt_bc.y), tpl_c);
    if (!match_patch_params(tpl_c, im_tc, pt_bc, coarse_rad_c, 0.55, 0.0, 2.0, hit_c)) return false;
    cv::Point2d guess_f(hit_c.x / sc_eff, hit_c.y / sc_eff);
    cv::getRectSubPix(im_b, cv::Size(patch_sz, patch_sz), cv::Point2f((float)pt_b.x, (float)pt_b.y), tpl_f);
    if (!match_patch_params(tpl_f, im_t, guess_f, 14, 0.78, 0.04, 3.0, hit_f)) return false;
    cv::getRectSubPix(im_t, cv::Size(patch_sz, patch_sz), cv::Point2f((float)hit_f.x, (float)hit_f.y), tpl_rev);
    if (!match_patch_params(tpl_rev, im_b, pt_b, 6, 0.78, 0.04, 3.0, back)) return false;
    if (cv::norm(back - pt_b) > 0.5) return false;
    out_pt = hit_f;
    return true;
}

static std::vector<uchar> local_flow_coherence_c(
    const std::vector<cv::Point2d> &pts, const std::vector<cv::Point2d> &flows
) {
    size_t n = pts.size();
    std::vector<uchar> keep(n, 1);
    if (n < 5) return keep;
    size_t k = std::min((size_t)15, n - 1);
    for (size_t i = 0; i < n; ++i) {
        std::vector<std::pair<double, size_t>> dists;
        dists.reserve(n - 1);
        for (size_t j = 0; j < n; ++j) if (j != i) dists.emplace_back(cv::norm(pts[j] - pts[i]), j);
        std::nth_element(dists.begin(), dists.begin() + (ptrdiff_t)k, dists.end());
        std::vector<double> fx, fy;
        fx.reserve(k); fy.reserve(k);
        for (size_t t = 0; t < k; ++t) { fx.push_back(flows[dists[t].second].x); fy.push_back(flows[dists[t].second].y); }
        cv::Point2d med(vec_median(fx), vec_median(fy));
        std::vector<double> devs;
        for (size_t t = 0; t < k; ++t) devs.push_back(cv::norm(flows[dists[t].second] - med));
        double thr = std::max(12.0, 4.0 * mad_sigma(devs));
        if (cv::norm(flows[i] - med) > thr) keep[i] = 0;
    }
    return keep;
}

static void build_inverse_depth_roi_remap_c(
    int rw, int rh, int ox, int oy, const cv::Mat &K, const cv::Mat &D,
    const double coef[6], const cv::Mat &R, const cv::Mat &t, cv::Mat &mx, cv::Mat &my
) {
    mx.create(rh, rw, CV_32F); my.create(rh, rw, CV_32F);
    double f = K.at<double>(0, 0), cx = K.at<double>(0, 2), cy = K.at<double>(1, 2);
    double k1 = D.at<double>(0), k2 = D.at<double>(1);
    for (int v = 0; v < rh; ++v) {
        float *px = mx.ptr<float>(v), *py = my.ptr<float>(v);
        for (int u = 0; u < rw; ++u) {
            double x = ((double)(u + ox) - cx) / f, y = ((double)(v + oy) - cy) / f;
            double rho = coef[0] + coef[1] * x + coef[2] * y + coef[3] * x * x + coef[4] * x * y + coef[5] * y * y;
            double a = R.at<double>(0, 0) * x + R.at<double>(0, 1) * y + R.at<double>(0, 2) + t.at<double>(0) * rho;
            double b = R.at<double>(1, 0) * x + R.at<double>(1, 1) * y + R.at<double>(1, 2) + t.at<double>(1) * rho;
            double z = R.at<double>(2, 0) * x + R.at<double>(2, 1) * y + R.at<double>(2, 2) + t.at<double>(2) * rho;
            px[u] = py[u] = -1.0f;
            if (!std::isfinite(rho) || rho <= 1e-12 || !std::isfinite(z) || z <= 1e-12) continue;
            double xn = a / z, yn = b / z, r2 = xn * xn + yn * yn;
            double rad = 1.0 + k1 * r2 + k2 * r2 * r2;
            double sx = f * xn * rad + cx, sy = f * yn * rad + cy;
            if (std::isfinite(sx) && std::isfinite(sy) && std::abs(sx) < 1e7 && std::abs(sy) < 1e7) {
                px[u] = (float)sx; py[u] = (float)sy;
            }
        }
    }
}

static bool find_largest_valid_rect(
    const cv::Mat &sub_v, int rx0, int ry0,
    int &bx0, int &by0, int &bx1, int &by1
) {
    int rh = sub_v.rows, rw = sub_v.cols;
    if (rh <= 0 || rw <= 0) return false;
    if (cv::countNonZero(sub_v) == rh * rw) {
        bx0 = rx0; by0 = ry0; bx1 = rx0 + rw; by1 = ry0 + rh;
        return true;
    }
    std::vector<int> heights((size_t)rw, 0);
    std::vector<std::pair<int, int>> st;
    st.reserve((size_t)rw + 1);
    long long best_area = 0;
    bool found = false;
    for (int r = 0; r < rh; ++r) {
        const uchar *row = sub_v.ptr<uchar>(r);
        for (int c = 0; c < rw; ++c) {
            heights[(size_t)c] = row[c] ? (heights[(size_t)c] + 1) : 0;
        }
        st.clear();
        for (int c = 0; c <= rw; ++c) {
            int cur_h = (c < rw) ? heights[(size_t)c] : 0;
            int start = c;
            while (!st.empty() && st.back().second > cur_h) {
                int s_col = st.back().first;
                int s_h = st.back().second;
                st.pop_back();
                long long area = (long long)s_h * (long long)(c - s_col);
                if (area > best_area) {
                    best_area = area;
                    bx0 = rx0 + s_col;
                    by0 = ry0 + r - s_h + 1;
                    bx1 = rx0 + c;
                    by1 = ry0 + r + 1;
                    found = true;
                }
                start = s_col;
            }
            if (cur_h > 0 && (st.empty() || st.back().second < cur_h)) {
                st.emplace_back(start, cur_h);
            }
        }
    }
    return found;
}

static cv::Vec3d prealigned_pt_to_world_ray(
    const cv::Point2d &pt, const cv::Mat &K, const double c_static[6], const cv::Mat &R, const cv::Mat &t
) {
    double f = K.at<double>(0, 0), cx = K.at<double>(0, 2), cy = K.at<double>(1, 2);
    double x0 = (pt.x - cx) / f, y0 = (pt.y - cy) / f;
    double rho0 = c_static[0] + c_static[1] * x0 + c_static[2] * y0;
    cv::Mat r0 = (cv::Mat_<double>(3, 1) << x0, y0, 1.0);
    cv::Mat Xk = R * r0 + rho0 * t;
    double z = std::max(1e-8, Xk.at<double>(2));
    cv::Mat dk = (cv::Mat_<double>(3, 1) << Xk.at<double>(0) / z, Xk.at<double>(1) / z, 1.0);
    cv::Mat vw = R.t() * dk;
    return cv::Vec3d(vw.at<double>(0), vw.at<double>(1), vw.at<double>(2));
}

struct SelfCalResult {
    std::string surface_model;
    bool use_inverse_depth = false;
    bool subject_used_for_est = false;
    bool has_surface_error = false;
    double surface_error_px = 0.0;
    double plane_med_px = 0.0;
    double coef[6] = {0, 0, 0, 0, 0, 0};
    cv::Mat K, D;
    std::vector<cv::Mat> Rs, ts, Hs_2d;
    std::vector<std::pair<double, double>> shifts;
    std::vector<int> per_obs, per_mat;
    std::vector<double> per_rat, per_med, per_rmse;
    double ba_med_all = 0.0;
    int n_triplets = 0;
};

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
        if (cfg->mode != ALIGN_MODE_3D_SURFACE && cfg->mode != ALIGN_MODE_2D_HOMOGRAPHY) {
            set_err(L"不支持的配准模式。");
            return -1;
        }
        bool use_self_cal = (cfg->mode == ALIGN_MODE_3D_SURFACE &&
                             (!cfg->reference_geometry_path || !cfg->reference_geometry_path[0]));
        if (cfg->n_images > ALIGN_MAX_FRAMES) {
            set_err(L"图像数量超过上限。");
            return -1;
        }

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
        independent::Geometry geometry;
        std::vector<cv::Point2f> reference_uv;
        bool use_inv_depth = false;
        std::string surface_model = (cfg->mode == ALIGN_MODE_3D_SURFACE) ? "independent_inverse_depth" : "2d_homography";
        bool subject_used_est = false;
        bool has_surface_err = false;
        double surface_err_val = NAN;
        double plane_med_val = NAN;
        int kg_n_triplets = 0;

        if (cfg->mode == ALIGN_MODE_3D_SURFACE && !use_self_cal) {
            geometry = independent::load(cfg->reference_geometry_path, wide_to_utf8(orig_names[ref_orig]), w0, h0);
            K_init = geometry.K.clone();
            D_init = geometry.D.clone();
            cv::Mat mask = make_static_mask(h0, w0, subject_poly, sensor_masks, scene_masks, 0, 0);
            reference_uv = independent::validate_controls(geometry, mask);
            use_inv_depth = true;
            logw(L"使用独立参考几何，固定内参与坡面；仅使用静态三维控制点估计相机位姿。");
        } else if (use_self_cal) {
            logw(L"模式：纯图像多期三维自标定与视差补偿（无需外部 JSON）。");
        } else {
            logw(L"警告：二维单应性仅适用于平面或可忽略平移视差的场景，不保证非平面坡面的定量位移精度。");
        }

        std::vector<std::pair<double, double>> shifts(n_cams, {0.0, 0.0});
        std::vector<cv::Mat> static_masks_sc;
        std::vector<std::vector<cv::Point2d>> kpts_raw(n_cams), kpts_und(n_cams);
        std::vector<std::vector<double>> kpts_w(n_cams);
        std::vector<cv::Mat> des_list(n_cams);

        if (use_self_cal) {
            prog(8, L"正在执行主体隔离仿射粗对齐...");
            estimate_coarse_affine_and_masks(grays, subject_poly, sensor_masks, scene_masks, shifts, static_masks_sc);
            for (int k = 1; k < n_cams; ++k) {
                swprintf(buf, 256, L"  粗位移 %ls: dx=%+.1f px, dy=%+.1f px",
                         orig_names[order_orig[k]].c_str(), shifts[k].first, shifts[k].second);
                logw(buf);
            }
            prog(16, L"正在提取静态区域空间均衡 RootSIFT 特征...");
            for (int k = 0; k < n_cams; ++k) {
                if (is_cancelled()) return 1;
                extract_grid_rootsift_scaled(grays[k], static_masks_sc[k], 8, 5, 450, kpts_raw[k], des_list[k], kpts_w[k]);
                swprintf(buf, 256, L"  静态特征 %ls: %zu 点", orig_names[order_orig[k]].c_str(), kpts_raw[k].size());
                logw(buf);
            }
        } else {
            prog(8, L"正在估计粗位移并提取静态区域特征...");
            for (int k = 1; k < n_cams; ++k) {
                if (is_cancelled()) return 1;
                estimate_coarse_shift(grays[0], grays[k], sensor_masks, shifts[k].first, shifts[k].second);
                swprintf(buf, 256, L"  粗位移 %ls: dx=%+.1f px, dy=%+.1f px",
                         orig_names[order_orig[k]].c_str(), shifts[k].first, shifts[k].second);
                logw(buf);
            }
            for (int k = 0; k < n_cams; ++k) {
                if (is_cancelled()) return 1;
                if (cfg->mode == ALIGN_MODE_3D_SURFACE) continue;
                cv::Mat mask = make_static_mask(h0, w0, subject_poly, sensor_masks, scene_masks, shifts[k].first, shifts[k].second);
                extract_grid_rootsift(grays[k], mask, 8, 5, 450, kpts_raw[k], des_list[k]);
                kpts_und[k] = undistort_pts(kpts_raw[k], K_init, D_init);
                swprintf(buf, 256, L"  静态特征 %ls: %zu 点", orig_names[order_orig[k]].c_str(), kpts_raw[k].size());
                logw(buf);
            }
        }

        int mode_used = cfg->mode;
        cv::Mat K_opt = K_init.clone(), D_opt = D_init.clone();
        std::vector<cv::Mat> Rs_opt(n_cams), ts_opt(n_cams);
        for (int k = 0; k < n_cams; ++k) {
            Rs_opt[k] = cv::Mat::eye(3, 3, CV_64F);
            ts_opt[k] = cv::Mat::zeros(3, 1, CV_64F);
        }
        std::vector<cv::Mat> Hs_2d(n_cams, cv::Mat::eye(3, 3, CV_64F));
        double ba_med_all = 0.0;
        std::vector<double> per_cam_err(n_cams, 0.0);
        std::vector<double> per_cam_rmse(n_cams, 0.0);
        std::vector<int> per_cam_obs(n_cams, 0);
        std::vector<int> per_cam_matches(n_cams, 0);
        std::vector<double> per_cam_ratio(n_cams, 1.0);

        if (use_self_cal) {
            double k1_s = k1_init, k2_s = k2_init, init_m80 = 0.0, best_m80 = 0.0;
            bool sw_dist = false;
            select_initial_distortion_c(kpts_raw, des_list, w0, h0, f_init, k1_init, k2_init, shifts,
                                        k1_s, k2_s, sw_dist, init_m80, best_m80);
            if (sw_dist) {
                swprintf(buf, 256, L"畸变初值预检: k1=%.3f->%.3f, k2=%.3f->%.3f (极线误差 %.2f->%.2f px)",
                         k1_init, k1_s, k2_init, k2_s, init_m80, best_m80);
                logw(buf);
            }
            cv::Mat K_start = (cv::Mat_<double>(3, 3) << f_init, 0, cx, 0, f_init, cy, 0, 0, 1);
            cv::Mat D_start = (cv::Mat_<double>(5, 1) << k1_s, k2_s, 0, 0, 0);
            for (int k = 0; k < n_cams; ++k) kpts_und[k] = undistort_pts(kpts_raw[k], K_start, D_start);

            prog(28, L"正在执行静态特征匹配、几何模式判定与鲁棒平差...");
            auto pairs = compute_pair_list_c(n_cams);
            cv::BFMatcher bf(cv::NORM_L2);
            std::map<std::pair<int, int>, std::vector<std::pair<int, int>>> pair_matches;
            std::map<std::pair<int, int>, std::pair<int, int>> uf;
            auto uf_find = [&](std::pair<int, int> x) {
                while (uf.count(x) && uf[x] != x) {
                    if (uf.count(uf[x])) uf[x] = uf[uf[x]];
                    x = uf[x];
                }
                if (!uf.count(x)) uf[x] = x;
                return x;
            };
            auto uf_union = [&](std::pair<int, int> a, std::pair<int, int> b) {
                auto ra = uf_find(a), rb = uf_find(b);
                if (ra != rb) uf[rb] = ra;
            };
            for (const auto &pr : pairs) {
                if (is_cancelled()) return 1;
                int i = pr.first, j = pr.second;
                if (des_list[i].rows < 10 || des_list[j].rows < 10) continue;
                std::vector<std::vector<cv::DMatch>> rij, rji;
                bf.knnMatch(des_list[i], des_list[j], rij, 2);
                bf.knnMatch(des_list[j], des_list[i], rji, 2);
                std::unordered_map<int, int> gij, gji;
                for (const auto &p : rij) if (p.size() == 2 && p[0].distance < 0.75f * p[1].distance) gij[p[0].queryIdx] = p[0].trainIdx;
                for (const auto &p : rji) if (p.size() == 2 && p[0].distance < 0.75f * p[1].distance) gji[p[0].queryIdx] = p[0].trainIdx;
                std::vector<std::pair<int, int>> mut;
                for (const auto &kv : gij) {
                    auto it = gji.find(kv.second);
                    if (it != gji.end() && it->second == kv.first) mut.emplace_back(kv.first, kv.second);
                }
                if (mut.size() < 15) continue;
                // MAGSAC samples by index; unordered-map iteration is not geometry.
                std::sort(mut.begin(), mut.end(), [&](const auto &a, const auto &b) {
                    const auto &a0 = kpts_und[i][a.first], &ak = kpts_und[j][a.second];
                    const auto &b0 = kpts_und[i][b.first], &bk = kpts_und[j][b.second];
                    if (a0.x != b0.x) return a0.x < b0.x;
                    if (a0.y != b0.y) return a0.y < b0.y;
                    if (ak.x != bk.x) return ak.x < bk.x;
                    return ak.y < bk.y;
                });
                std::vector<cv::Point2d> ui, uj;
                for (const auto &m : mut) { ui.push_back(kpts_und[i][m.first]); uj.push_back(kpts_und[j][m.second]); }
                cv::Mat inl;
                cv::Mat F = cv::findFundamentalMat(ui, uj, cv::USAC_MAGSAC, 1.5, 0.999, 5000, inl);
                if (F.empty() || inl.empty()) continue;
                std::vector<std::pair<int, int>> ver;
                for (size_t t = 0; t < mut.size(); ++t) {
                    if (inl.at<uchar>((int)t, 0)) {
                        ver.push_back(mut[t]);
                        uf_union({i, mut[t].first}, {j, mut[t].second});
                    }
                }
                if (ver.size() >= 15) pair_matches[{i, j}] = std::move(ver);
            }
            std::map<std::pair<int, int>, std::vector<std::pair<int, int>>> raw_tracks;
            for (const auto &kv : uf) raw_tracks[uf_find(kv.first)].push_back(kv.first);
            std::vector<std::map<int, int>> tracks;
            for (const auto &kv : raw_tracks) {
                std::set<int> seen; bool dup = false;
                std::map<int, int> tr;
                for (const auto &nd : kv.second) {
                    if (seen.count(nd.first)) { dup = true; break; }
                    seen.insert(nd.first);
                    tr[nd.first] = nd.second;
                }
                if (!dup && tr.size() >= 2) tracks.push_back(std::move(tr));
            }
            swprintf(buf, 256, L"纯净静态轨迹: %zu 条（%zu/%zu 匹配对有效）", tracks.size(), pair_matches.size(), pairs.size());
            logw(buf);

            auto solve_planar = [&](const wchar_t *reason) {
                logw(reason);
                surface_model = "planar_static_homography";
                use_inv_depth = false;
                K_opt = K_start.clone(); D_opt = D_start.clone();
                Hs_2d[0] = cv::Mat::eye(3, 3, CV_64F);
                per_cam_obs[0] = per_cam_matches[0] = (int)kpts_und[0].size();
                per_cam_ratio[0] = 1.0;
                for (int k = 1; k < n_cams; ++k) {
                    std::vector<std::pair<int, int>> m0k;
                    auto it = pair_matches.find({0, k});
                    if (it != pair_matches.end()) m0k = it->second;
                    if (m0k.size() < 8 && des_list[0].rows >= 8 && des_list[k].rows >= 8) {
                        std::vector<std::vector<cv::DMatch>> r0k;
                        bf.knnMatch(des_list[0], des_list[k], r0k, 2);
                        m0k.clear();
                        for (const auto &p : r0k) if (p.size() == 2 && p[0].distance < 0.75f * p[1].distance)
                            m0k.emplace_back(p[0].queryIdx, p[0].trainIdx);
                    }
                    independent::require(m0k.size() >= 8, "Static background matches insufficient for planar homography.");
                    std::vector<cv::Point2d> u0, uk;
                    for (const auto &m : m0k) { u0.push_back(kpts_und[0][m.first]); uk.push_back(kpts_und[k][m.second]); }
                    cv::Mat inl;
                    cv::Mat H = cv::findHomography(u0, uk, cv::USAC_MAGSAC, 2.0, inl);
                    independent::require(!H.empty() && !inl.empty(), "Planar static homography failed.");
                    Hs_2d[k] = H;
                    per_cam_obs[k] = cv::countNonZero(inl);
                    per_cam_matches[k] = (int)m0k.size();
                    per_cam_ratio[k] = (double)per_cam_obs[k] / std::max(1, per_cam_matches[k]);
                    std::vector<double> errs; double sq = 0.0;
                    for (size_t i = 0; i < u0.size(); ++i) {
                        if (!inl.at<uchar>((int)i, 0)) continue;
                        std::vector<cv::Point2d> src(1, u0[i]), pr;
                        cv::perspectiveTransform(src, pr, H);
                        double e = cv::norm(pr[0] - uk[i]);
                        errs.push_back(e); sq += e * e;
                    }
                    per_cam_err[k] = vec_median(errs);
                    per_cam_rmse[k] = errs.empty() ? 0.0 : std::sqrt(sq / errs.size());
                }
                std::vector<double> fe(per_cam_err.begin() + 1, per_cam_err.end());
                ba_med_all = vec_median(fe);
            };

            // Test 1: Pure calibrated rotation.
            std::map<std::pair<int, int>, double> rot_p90_cache;
            std::vector<cv::Mat> Rs_rot(n_cams, cv::Mat::eye(3, 3, CV_64F));
            bool all_rot_ok = true;
            for (int k = 1; k < n_cams; ++k) {
                auto it = pair_matches.find({0, k});
                if (it == pair_matches.end() || it->second.size() < 15) { all_rot_ok = false; break; }
                std::vector<cv::Point2d> u0, uk;
                for (const auto &m : it->second) { u0.push_back(kpts_und[0][m.first]); uk.push_back(kpts_und[k][m.second]); }
                double med_r, p90_r;
                fit_pure_rotation_pair_c(u0, uk, K_start, Rs_rot[k], med_r, p90_r);
                rot_p90_cache[{0, k}] = p90_r;
                if (!(med_r < 1.2 && p90_r < 2.5)) all_rot_ok = false;
            }

            if (all_rot_ok) {
                logw(L"几何判定: 纯旋转主导，启用深度无关旋转 BA。");
                surface_model = "pure_rotation";
                use_inv_depth = false;
                run_rotation_only_ba_c(pair_matches, kpts_raw, n_cams, f_init, cx, cy, k1_s, k2_s, Rs_rot,
                                       K_opt, D_opt, Rs_opt, per_cam_obs, per_cam_matches, per_cam_ratio,
                                       per_cam_err, per_cam_rmse);
                cv::Mat Kinv = K_opt.inv();
                for (int k = 0; k < n_cams; ++k) Hs_2d[k] = K_opt * Rs_opt[k] * Kinv;
                std::vector<double> fe(per_cam_err.begin() + 1, per_cam_err.end());
                ba_med_all = vec_median(fe);
            } else {
                // Test 2: Planar static background degeneracy guard.
                bool all_planar_ok = true;
                for (int k = 1; k < n_cams; ++k) {
                    auto it = pair_matches.find({0, k});
                    if (it == pair_matches.end() || it->second.size() < 15) { all_planar_ok = false; break; }
                    std::vector<cv::Point2d> u0, uk;
                    for (const auto &m : it->second) { u0.push_back(kpts_und[0][m.first]); uk.push_back(kpts_und[k][m.second]); }
                    cv::Mat inl;
                    cv::Mat H = cv::findHomography(u0, uk, cv::USAC_MAGSAC, 2.0, inl);
                    if (H.empty() || inl.empty()) { all_planar_ok = false; break; }
                    double hr = (double)cv::countNonZero(inl) / (double)u0.size();
                    std::vector<cv::Point2d> pr;
                    cv::perspectiveTransform(u0, pr, H);
                    std::vector<double> errs;
                    for (size_t i = 0; i < u0.size(); ++i) errs.push_back(cv::norm(pr[i] - uk[i]));
                    if (!(vec_median(errs) < 1.2 && vec_percentile(errs, 90.0) < 2.5 && hr >= 0.90)) {
                        all_planar_ok = false; break;
                    }
                }
                if (all_planar_ok) {
                    solve_planar(L"几何判定: 静态背景近似共面，启用纯静态背景平面单应性。");
                } else {
                    // Test 3: Full 3D Static SfM with globally optimal deterministic seed pair.
                    double p90_cap = 0.15 * (double)std::max(w0, h0);
                    struct SeedCand { double score; int a, b; };
                    std::vector<SeedCand> prim, fb;
                    for (const auto &kv : pair_matches) {
                        int i = kv.first.first, j = kv.first.second;
                        if (kv.second.size() < 20) continue;
                        std::vector<cv::Point2d> ui, uj;
                        for (const auto &m : kv.second) { ui.push_back(kpts_und[i][m.first]); uj.push_back(kpts_und[j][m.second]); }
                        double p90_w = wahba_global_p90_c(ui, uj, K_start);
                        double ai = std::min(1.0, hull_area_frac(ui, w0, h0));
                        double aj = std::min(1.0, hull_area_frac(uj, w0, h0));
                        fb.push_back({(double)kv.second.size() * p90_w, i, j});
                        if (kv.second.size() >= 30 && p90_w >= 2.5) {
                            prim.push_back({std::sqrt(std::min((double)kv.second.size(), 400.0)) * std::min(p90_w, p90_cap) * std::max(1e-4, ai * aj), i, j});
                        }
                    }
                    auto cmp_s = [](const SeedCand &x, const SeedCand &y) { return x.score > y.score; };
                    std::sort(prim.begin(), prim.end(), cmp_s);
                    std::sort(fb.begin(), fb.end(), cmp_s);
                    std::vector<std::pair<int, int>> cands;
                    for (const auto &c : prim) cands.emplace_back(c.a, c.b);
                    for (const auto &c : fb) {
                        bool ex = false;
                        for (const auto &e : cands) if (e.first == c.a && e.second == c.b) ex = true;
                        if (!ex) cands.emplace_back(c.a, c.b);
                    }

                    bool sfm_ok = false;
                    int chosen_a = -1, chosen_b = -1, chosen_pose = 0, chosen_init3d = 0;
                    std::vector<cv::Mat> Rs_sfm(n_cams), ts_sfm(n_cams);
                    std::map<int, cv::Vec3d> track_X;
                    for (size_t si = 0; si < cands.size() && si < 12; ++si) {
                        if (is_cancelled()) return 1;
                        int sa = cands[si].first, sb = cands[si].second;
                        const auto &mab = pair_matches[{sa, sb}];
                        std::vector<cv::Point2d> ua, ub;
                        for (const auto &m : mab) { ua.push_back(kpts_und[sa][m.first]); ub.push_back(kpts_und[sb][m.second]); }
                        cv::Mat inl_e;
                        cv::Mat E = cv::findEssentialMat(ua, ub, K_start, cv::USAC_MAGSAC, 0.999, 1.5, inl_e);
                        if (E.empty() || inl_e.empty() || E.rows != 3 || E.cols != 3) {
                            swprintf(buf, 256, L"种子候选 (cam %d, cam %d) 跳过: 本质矩阵求解失败", sa, sb);
                            logw(buf);
                            continue;
                        }
                        cv::Mat Rab, tab;
                        int npose = cv::recoverPose(E, ua, ub, K_start, Rab, tab, inl_e);
                        if (npose < 15) {
                            swprintf(buf, 256, L"种子候选 (cam %d, cam %d) 跳过: 位姿内点不足 (%d < 15)", sa, sb, npose);
                            logw(buf);
                            continue;
                        }
                        std::vector<cv::Mat> Rs_t(n_cams), ts_t(n_cams);
                        std::set<int> reg;
                        Rs_t[sa] = cv::Mat::eye(3, 3, CV_64F); ts_t[sa] = cv::Mat::zeros(3, 1, CV_64F);
                        Rs_t[sb] = Rab; ts_t[sb] = tab;
                        reg.insert(sa); reg.insert(sb);
                        std::map<int, cv::Vec3d> tX;
                        auto tri_all = [&]() {
                            int added = 0;
                            for (size_t tid = 0; tid < tracks.size(); ++tid) {
                                if (tX.count((int)tid)) continue;
                                std::vector<std::tuple<int, double, double>> ob;
                                for (const auto &kv : tracks[tid]) {
                                    if (reg.count(kv.first))
                                        ob.emplace_back(kv.first, kpts_und[kv.first][kv.second].x, kpts_und[kv.first][kv.second].y);
                                }
                                if (ob.size() < 2) continue;
                                bool tok = false;
                                cv::Vec3d X = triangulate_mv_c(ob, K_start, Rs_t, ts_t, tok);
                                if (!tok || !std::isfinite(X[0]) || !std::isfinite(X[1]) || !std::isfinite(X[2])) continue;
                                bool okp = true;
                                for (const auto &o : ob) {
                                    int c = std::get<0>(o);
                                    cv::Mat Xm = (cv::Mat_<double>(3, 1) << X[0], X[1], X[2]);
                                    cv::Mat Xc = Rs_t[c] * Xm + ts_t[c];
                                    double z = Xc.at<double>(2);
                                    if (z <= 0.2 || z > 1000.0) { okp = false; break; }
                                    double pu = f_init * (Xc.at<double>(0) / z) + cx;
                                    double pv = f_init * (Xc.at<double>(1) / z) + cy;
                                    if (std::hypot(pu - std::get<1>(o), pv - std::get<2>(o)) > 3.5) { okp = false; break; }
                                }
                                if (!okp) continue;
                                double max_ang = 0.0;
                                for (size_t p = 0; p < ob.size(); ++p)
                                    for (size_t q = p + 1; q < ob.size(); ++q)
                                        max_ang = std::max(max_ang, tri_angle_deg(X, cam_center_c(Rs_t[std::get<0>(ob[p])], ts_t[std::get<0>(ob[p])]),
                                                                                     cam_center_c(Rs_t[std::get<0>(ob[q])], ts_t[std::get<0>(ob[q])])));
                                if (max_ang < 0.8) continue;
                                tX[(int)tid] = X; added++;
                            }
                            return added;
                        };
                        int ni3 = tri_all();
                        if (ni3 < 20) {
                            swprintf(buf, 256, L"种子候选 (cam %d, cam %d) 跳过: 初始3D点不足 (%d < 20)", sa, sb, ni3);
                            logw(buf);
                            continue;
                        }
                        bool reg_ok = true;
                        int fail_c = -1;
                        int fail_code = 0;
                        int fail_cnt = 0;
                        while ((int)reg.size() < n_cams) {
                            int best_c = -1;
                            std::vector<cv::Point3d> p3; std::vector<cv::Point2d> p2;
                            for (int c = 0; c < n_cams; ++c) {
                                if (reg.count(c)) continue;
                                std::vector<cv::Point3d> c3; std::vector<cv::Point2d> c2;
                                for (const auto &kv : tX) {
                                    auto it = tracks[kv.first].find(c);
                                    if (it != tracks[kv.first].end()) {
                                        c3.emplace_back(kv.second[0], kv.second[1], kv.second[2]);
                                        c2.push_back(kpts_und[c][it->second]);
                                    }
                                }
                                if (c3.size() > p3.size()) { best_c = c; p3 = std::move(c3); p2 = std::move(c2); }
                            }
                            if (best_c < 0 || p3.size() < 12) { fail_c = best_c; fail_code = 1; fail_cnt = (int)p3.size(); reg_ok = false; break; }
                            cv::Mat rv, tv, inl;
                            bool okp = cv::solvePnPRansac(p3, p2, K_start, cv::Mat(), rv, tv, false, 2000, 3.5, 0.999, inl, cv::SOLVEPNP_EPNP);
                            if (!okp || inl.rows < 10) { fail_c = best_c; fail_code = 2; fail_cnt = okp ? inl.rows : 0; reg_ok = false; break; }
                            std::vector<cv::Point3d> xi; std::vector<cv::Point2d> pi;
                            for (int i = 0; i < inl.rows; ++i) { int j = inl.at<int>(i); xi.push_back(p3[j]); pi.push_back(p2[j]); }
                            cv::solvePnPRefineLM(xi, pi, K_start, cv::Mat(), rv, tv);
                            cv::Rodrigues(rv, Rs_t[best_c]);
                            ts_t[best_c] = tv;
                            reg.insert(best_c);
                            tri_all();
                        }
                        if (reg_ok) {
                            sfm_ok = true; chosen_a = sa; chosen_b = sb; chosen_pose = npose; chosen_init3d = ni3;
                            Rs_sfm = std::move(Rs_t); ts_sfm = std::move(ts_t); track_X = std::move(tX);
                            break;
                        }
                        swprintf(buf, 256, L"种子候选 (cam %d, cam %d) 跳过: cam %d %hs (%d)",
                                 sa, sb, fail_c, fail_code == 1 ? "可见3D点不足" : "PnP内点不足", fail_cnt);
                        logw(buf);
                    }

                    if (!sfm_ok) {
                        solve_planar(L"警告: 静态三维 SfM 种子初始化或注册失败，回退至纯静态背景平面单应性。");
                    } else {
                        swprintf(buf, 256, L"全局最优种子像对: (cam %d, cam %d), 内点=%d, 初始3D点=%d",
                                 chosen_a, chosen_b, chosen_pose, chosen_init3d);
                        logw(buf);
                        // Re-anchor world frame to camera 0 and normalize max baseline to 1.0.
                        cv::Mat R0 = Rs_sfm[0].clone(), t0 = ts_sfm[0].clone();
                        for (int k = 0; k < n_cams; ++k) {
                            cv::Mat Rk = Rs_sfm[k] * R0.t();
                            cv::Mat tk = ts_sfm[k] - Rk * t0;
                            Rs_sfm[k] = Rk; ts_sfm[k] = tk;
                        }
                        int s_idx = 1; double scale = 0.0;
                        for (int k = 1; k < n_cams; ++k) {
                            double nm = cv::norm(ts_sfm[k]);
                            if (nm > scale) { scale = nm; s_idx = k; }
                        }
                        if (scale < 1e-9) {
                            solve_planar(L"警告: 静态三维基线退化接近零，回退至纯静态背景平面单应性。");
                        } else {
                            for (int k = 0; k < n_cams; ++k) ts_sfm[k] /= scale;
                            std::vector<int> tids;
                            std::vector<double> Xs;
                            for (const auto &kv : track_X) {
                                tids.push_back(kv.first);
                                cv::Mat Xm = (cv::Mat_<double>(3, 1) << kv.second[0], kv.second[1], kv.second[2]);
                                cv::Mat Xa = (R0 * Xm + t0) / scale;
                                Xs.push_back(Xa.at<double>(0)); Xs.push_back(Xa.at<double>(1)); Xs.push_back(Xa.at<double>(2));
                            }
                            std::vector<int> oc, op;
                            std::vector<double> ouv, ows;
                            for (size_t pid = 0; pid < tids.size(); ++pid) {
                                for (const auto &kv : tracks[tids[pid]]) {
                                    int c = kv.first, ki = kv.second;
                                    oc.push_back(c); op.push_back((int)pid);
                                    ouv.push_back(kpts_raw[c][ki].x); ouv.push_back(kpts_raw[c][ki].y);
                                    ows.push_back(kpts_w[c][ki]);
                                }
                            }
                            std::vector<double> rvecs(3 * n_cams, 0.0), ts_arr(3 * n_cams, 0.0);
                            for (int c = 1; c < n_cams; ++c) {
                                cv::Mat rv; cv::Rodrigues(Rs_sfm[c], rv);
                                for (int a = 0; a < 3; ++a) { rvecs[3 * c + a] = rv.at<double>(a); ts_arr[3 * c + a] = ts_sfm[c].at<double>(a); }
                            }

                            auto compute_weights = [&](const std::vector<int> &cam_v, const std::vector<double> &uv_v, const std::vector<double> &sc_v) {
                                (void)sc_v;
                                int no = (int)cam_v.size();
                                std::vector<double> w(no, 1.0);
                                int gxn = 4, gyn = 3;
                                double sum_w = 0.0;
                                for (int c = 0; c < n_cams; ++c) {
                                    int cnt[12] = {0};
                                    for (int i = 0; i < no; ++i) if (cam_v[i] == c) {
                                        int bx = std::max(0, std::min(gxn - 1, (int)(uv_v[2 * i] / w0 * gxn)));
                                        int by = std::max(0, std::min(gyn - 1, (int)(uv_v[2 * i + 1] / h0 * gyn)));
                                        cnt[by * gxn + bx]++;
                                    }
                                    for (int i = 0; i < no; ++i) if (cam_v[i] == c) {
                                        int bx = std::max(0, std::min(gxn - 1, (int)(uv_v[2 * i] / w0 * gxn)));
                                        int by = std::max(0, std::min(gyn - 1, (int)(uv_v[2 * i + 1] / h0 * gyn)));
                                        w[i] = 1.0 / std::sqrt(std::max(8.0, (double)cnt[by * gxn + bx]));
                                        sum_w += w[i];
                                    }
                                }
                                double mean_w = no > 0 ? sum_w / no : 1.0;
                                for (double &v : w) v /= (mean_w + 1e-12);
                                return w;
                            };

                            auto run_ba_stage = [&](std::vector<int> &cam_v, std::vector<int> &pt_v,
                                                    std::vector<double> &uv_v, std::vector<double> &sc_v,
                                                    std::vector<double> &rv_v, std::vector<double> &t_v, std::vector<double> &X_v,
                                                    BAIntrinsics &intr, int fix_i, int use_c, double delta,
                                                    std::vector<double> &errs, int &conv) {
                                auto bw = compute_weights(cam_v, uv_v, sc_v);
                                double ws = std::sqrt((double)cam_v.size());
                                errs.assign(cam_v.size(), 0.0);
                                BAProblem prob = {};
                                prob.n_cams = n_cams;
                                prob.n_pts = (int)(X_v.size() / 3);
                                prob.n_obs = (int)cam_v.size();
                                prob.scale_cam_idx = s_idx;
                                prob.max_iters = 55;
                                prob.huber_delta = delta;
                                prob.obs_cam = cam_v.data();
                                prob.obs_pt = pt_v.data();
                                prob.obs_uv = uv_v.data();
                                prob.obs_w = bw.data();
                                prob.rvecs = rv_v.data();
                                prob.ts = t_v.data();
                                prob.Xs = X_v.data();
                                prob.intr = &intr;
                                prob.out_errs = errs.data();
                                prob.out_converged = &conv;
                                prob.fix_intrinsics = fix_i;
                                prob.use_cauchy = use_c;
                                prob.prior_f = f_init; prob.w_f = 3.0 * ws;
                                prob.prior_k1 = k1_s;  prob.w_k1 = 2.0 * ws;
                                prob.prior_k2 = 0.0;   prob.w_k2 = 5.0 * ws;
                                ba_run_global(&prob);
                            };

                            auto prune_obs = [&](const std::vector<int> &cam_v, const std::vector<int> &pt_v,
                                                 const std::vector<double> &uv_v, const std::vector<double> &sc_v,
                                                 const std::vector<double> &errs, const std::vector<double> &rv_v,
                                                 const std::vector<double> &t_v, const std::vector<double> &X_v,
                                                 double thr, std::vector<int> &oc_o, std::vector<int> &op_o,
                                                 std::vector<double> &ouv_o, std::vector<double> &osc_o, std::vector<double> &X_o) {
                                std::vector<cv::Mat> Rm(n_cams);
                                std::vector<cv::Vec3d> Cs(n_cams);
                                for (int c = 0; c < n_cams; ++c) {
                                    cv::Vec3d r(rv_v[3 * c], rv_v[3 * c + 1], rv_v[3 * c + 2]);
                                    cv::Rodrigues(r, Rm[c]);
                                    cv::Mat tm = (cv::Mat_<double>(3, 1) << t_v[3 * c], t_v[3 * c + 1], t_v[3 * c + 2]);
                                    Cs[c] = cam_center_c(Rm[c], tm);
                                }
                                std::vector<uchar> keep(cam_v.size(), 0);
                                std::map<int, std::vector<int>> pt_cams;
                                for (size_t i = 0; i < cam_v.size(); ++i) {
                                    if (errs[i] > thr) continue;
                                    int c = cam_v[i], pid = pt_v[i];
                                    cv::Mat Xm = (cv::Mat_<double>(3, 1) << X_v[3 * pid], X_v[3 * pid + 1], X_v[3 * pid + 2]);
                                    cv::Mat tm = (cv::Mat_<double>(3, 1) << t_v[3 * c], t_v[3 * c + 1], t_v[3 * c + 2]);
                                    cv::Mat Xc = Rm[c] * Xm + tm;
                                    if (Xc.at<double>(2) <= 0.05 || !cv::checkRange(Xc)) continue;
                                    keep[i] = 1;
                                    pt_cams[pid].push_back(c);
                                }
                                std::map<int, int> remap;
                                X_o.clear();
                                for (const auto &kv : pt_cams) {
                                    int pid = kv.first;
                                    const auto &cs = kv.second;
                                    if (cs.size() < 2) continue;
                                    cv::Vec3d Xp(X_v[3 * pid], X_v[3 * pid + 1], X_v[3 * pid + 2]);
                                    double mang = 0.0;
                                    for (size_t a = 0; a < cs.size(); ++a)
                                        for (size_t b = a + 1; b < cs.size(); ++b)
                                            mang = std::max(mang, tri_angle_deg(Xp, Cs[cs[a]], Cs[cs[b]]));
                                    if (mang < 0.5) continue;
                                    remap[pid] = (int)(X_o.size() / 3);
                                    X_o.push_back(Xp[0]); X_o.push_back(Xp[1]); X_o.push_back(Xp[2]);
                                }
                                oc_o.clear(); op_o.clear(); ouv_o.clear(); osc_o.clear();
                                for (size_t i = 0; i < cam_v.size(); ++i) {
                                    if (!keep[i]) continue;
                                    auto it = remap.find(pt_v[i]);
                                    if (it == remap.end()) continue;
                                    oc_o.push_back(cam_v[i]); op_o.push_back(it->second);
                                    ouv_o.push_back(uv_v[2 * i]); ouv_o.push_back(uv_v[2 * i + 1]);
                                    osc_o.push_back(sc_v[i]);
                                }
                            };

                            double f_lo = std::max(300.0, 0.6 * f_init);
                            double f_hi = std::max(2500.0, 1.7 * f_init);
                            BAIntrinsics intr1 = {f_init, cx, cy, k1_s, k2_s, f_lo, f_hi, -0.35, 0.15, -0.25, 0.25};
                            std::vector<double> e1; int conv1 = 0;
                            run_ba_stage(oc, op, ouv, ows, rvecs, ts_arr, Xs, intr1, 1, 2, 1.5, e1, conv1);
                            std::vector<int> oc2, op2; std::vector<double> ouv2, ow2, X2;
                            prune_obs(oc, op, ouv, ows, e1, rvecs, ts_arr, Xs, std::max(2.5, 3.5 * mad_sigma(e1)), oc2, op2, ouv2, ow2, X2);
                            if (X2.size() / 3 < 12 || (int)oc2.size() < 2 * n_cams + 10) {
                                solve_planar(L"警告: 静态 BA 第一阶段裁剪后内点不足，回退至纯静态背景平面单应性。");
                            } else {
                                BAIntrinsics intr2 = intr1;
                                std::vector<double> e2; int conv2 = 0;
                                run_ba_stage(oc2, op2, ouv2, ow2, rvecs, ts_arr, X2, intr2, 0, 2, 1.0, e2, conv2);
                                std::vector<int> oc3, op3; std::vector<double> ouv3, ow3, X3;
                                prune_obs(oc2, op2, ouv2, ow2, e2, rvecs, ts_arr, X2, std::max(2.5, 3.5 * mad_sigma(e2)), oc3, op3, ouv3, ow3, X3);
                                if (X3.size() / 3 < 12 || (int)oc3.size() < 2 * n_cams + 10) {
                                    oc3 = oc2; op3 = op2; ouv3 = ouv2; ow3 = ow2; X3 = X2;
                                }

                                // Stage 3: Free intrinsics polish vs fixed-f comparison gate.
                                std::vector<double> rv_free = rvecs, t_free = ts_arr, X_free = X3, e_free;
                                BAIntrinsics intr_free = intr2; int conv_free = 0;
                                run_ba_stage(oc3, op3, ouv3, ow3, rv_free, t_free, X_free, intr_free, 0, 2, 1.0, e_free, conv_free);

                                std::vector<double> rv_fix = rvecs, t_fix = ts_arr, X_fix = X3, e_fix;
                                BAIntrinsics intr_fix = {f_init, cx, cy, k1_s, k2_s, f_lo, f_hi, -0.35, 0.15, -0.25, 0.25};
                                int conv_fix = 0;
                                run_ba_stage(oc3, op3, ouv3, ow3, rv_fix, t_fix, X_fix, intr_fix, 2, 2, 1.0, e_fix, conv_fix);

                                auto calc_rmse = [](const std::vector<double> &v) {
                                    double s = 0.0; for (double x : v) s += x * x; return v.empty() ? 0.0 : std::sqrt(s / v.size());
                                };
                                bool hit_b = (std::fabs(intr_free.f - f_lo) < 0.01 * f_init || std::fabs(intr_free.f - f_hi) < 0.01 * f_init ||
                                              std::fabs(intr_free.k1 + 0.35) < 1e-3 || std::fabs(intr_free.k1 - 0.15) < 1e-3 ||
                                              std::fabs(intr_free.k2 + 0.25) < 1e-3 || std::fabs(intr_free.k2 - 0.25) < 1e-3);
                                BAIntrinsics intr_opt;
                                std::vector<double> rv_opt, t_opt, X_opt, e_opt;
                                const char *gate_lbl = "free_intrinsics";
                                if (hit_b || calc_rmse(e_free) > calc_rmse(e_fix) * 1.02) {
                                    intr_opt = intr_fix; rv_opt = rv_fix; t_opt = t_fix; X_opt = X_fix; e_opt = e_fix; gate_lbl = "fixed_f";
                                } else {
                                    intr_opt = intr_free; rv_opt = rv_free; t_opt = t_free; X_opt = X_free; e_opt = e_free;
                                }
                                K_opt = (cv::Mat_<double>(3, 3) << intr_opt.f, 0, cx, 0, intr_opt.f, cy, 0, 0, 1);
                                D_opt = (cv::Mat_<double>(5, 1) << intr_opt.k1, intr_opt.k2, 0, 0, 0);
                                for (int c = 0; c < n_cams; ++c) {
                                    cv::Vec3d rv(rv_opt[3 * c], rv_opt[3 * c + 1], rv_opt[3 * c + 2]);
                                    cv::Rodrigues(rv, Rs_opt[c]);
                                    ts_opt[c] = (cv::Mat_<double>(3, 1) << t_opt[3 * c], t_opt[3 * c + 1], t_opt[3 * c + 2]);
                                    std::vector<double> ec; double sq = 0.0;
                                    for (size_t i = 0; i < oc3.size(); ++i) if (oc3[i] == c) { ec.push_back(e_opt[i]); sq += e_opt[i] * e_opt[i]; }
                                    per_cam_obs[c] = per_cam_matches[c] = (int)ec.size();
                                    per_cam_ratio[c] = 1.0;
                                    per_cam_err[c] = vec_median(ec);
                                    per_cam_rmse[c] = ec.empty() ? 0.0 : std::sqrt(sq / ec.size());
                                }
                                ba_med_all = vec_median(e_opt);
                                swprintf(buf, 256, L"静态 BA 收敛 (gate=%hs): f=%.2f, k1=%+.5f, k2=%+.5f, 3D点=%zu, 中位=%.3f px",
                                         gate_lbl, intr_opt.f, intr_opt.k1, intr_opt.k2, X_opt.size() / 3, ba_med_all);
                                logw(buf);

                                // Stage 2: Inverse-depth reference surface recovery (KG-IDR).
                                prog(60, L"正在恢复参考反深度曲面 (KG-IDR)...");
                                double c_static[6] = {0}, rho_med = 0.0, perim_spread = 0.0;
                                int n_val = 0, n_perim = 0;
                                int s_rc = fit_static_inverse_depth_plane_c(
                                    (int)(X_opt.size() / 3), X_opt.data(), intr_opt.f, cx, cy,
                                    subject_box.x1, subject_box.y1, subject_box.x2, subject_box.y2,
                                    w0, h0, c_static, &rho_med, &perim_spread, &n_val, &n_perim
                                );
                                independent::require(s_rc == 0, "Static inverse-depth plane fitting failed.");
                                std::string tau_src;
                                auto tau = extract_epoch_timestamps_c(orig_names, tau_src);
                                swprintf(buf, 256, L"纯静态边界平面: Z_med=%.3f, 周边离散度=%.3f; 时间戳=%hs",
                                         1.0 / std::max(rho_med, 1e-12), perim_spread, tau_src.c_str());
                                logw(buf);

                                // Select high-jump chronological triplets.
                                struct TripDef { int ca, cb, cc; double alpha, beta, s_trip; };
                                std::vector<int> inv_o(n_cams, 0);
                                for (int i = 0; i < n_cams; ++i) inv_o[order_orig[i]] = i;
                                double xs_c = (0.5 * (subject_box.x1 + subject_box.x2) - cx) / intr_opt.f;
                                double ys_c = (0.5 * (subject_box.y1 + subject_box.y2) - cy) / intr_opt.f;
                                double rho_sc = c_static[0] + c_static[1] * xs_c + c_static[2] * ys_c;
                                std::vector<cv::Vec3d> Cs_all(n_cams);
                                for (int k = 0; k < n_cams; ++k) Cs_all[k] = cam_center_c(Rs_opt[k], ts_opt[k]);
                                auto collect_trips = [&](int stride) {
                                    std::vector<TripDef> out;
                                    for (int t = stride; t < n_cams - stride; ++t) {
                                        int oa = t - stride, ob = t, oc_i = t + stride;
                                        double dt = tau[oc_i] - tau[oa];
                                        if (dt <= 1e-12) continue;
                                        double al = (tau[oc_i] - tau[ob]) / dt, be = (tau[ob] - tau[oa]) / dt;
                                        int ca = inv_o[oa], cb = inv_o[ob], cc = inv_o[oc_i];
                                        double pax = xs_c * Cs_all[ca][2] - Cs_all[ca][0], pay = ys_c * Cs_all[ca][2] - Cs_all[ca][1];
                                        double pbx = xs_c * Cs_all[cb][2] - Cs_all[cb][0], pby = ys_c * Cs_all[cb][2] - Cs_all[cb][1];
                                        double pcx = xs_c * Cs_all[cc][2] - Cs_all[cc][0], pcy = ys_c * Cs_all[cc][2] - Cs_all[cc][1];
                                        double st = intr_opt.f * std::fabs(rho_sc) * std::hypot(pbx - al * pax - be * pcx, pby - al * pay - be * pcy);
                                        if (st >= 8.0) out.push_back({ca, cb, cc, al, be, st});
                                    }
                                    return out;
                                };
                                std::vector<TripDef> trips = (n_cams >= 3) ? collect_trips(1) : std::vector<TripDef>{};
                                if (trips.empty() && n_cams >= 5) trips = collect_trips(2);

                                std::vector<KinematicTripletC> kin_obs;
                                if (!trips.empty()) {
                                    int pad_r = std::max(48, (int)(0.04 * w0));
                                    int rx0 = std::max(0, subject_box.x1 - pad_r), ry0 = std::max(0, subject_box.y1 - pad_r);
                                    int rx1 = std::min(w0, subject_box.x2 + pad_r), ry1 = std::min(h0, subject_box.y2 + pad_r);
                                    int rw = rx1 - rx0, rh = ry1 - ry0;
                                    int patch_sz = (std::min(w0, h0) >= 900) ? 31 : 21;
                                    int patch_r = patch_sz / 2;
                                    double sc_c = (std::max(rw, rh) <= 1200) ? 0.5 : 0.25;
                                    int patch_c = std::max(7, cvRound(patch_sz * sc_c));
                                    if (patch_c % 2 == 0) patch_c++;
                                    int crad_c = std::max(8, (int)std::ceil(std::max(64, (int)(0.04 * w0)) * sc_c));
                                    cv::Mat sensor_excl_raw(h0, w0, CV_8UC1, cv::Scalar(0));
                                    for (const auto &p : sensor_masks) fill_poly_mask(sensor_excl_raw, p, 0.0, 0.0, 255);
                                    cv::Mat sub_roi(rh, rw, CV_8UC1, cv::Scalar(0));
                                    fill_poly_mask(sub_roi, subject_poly, rx0, ry0, 255);
                                    for (const auto &p : scene_masks) fill_poly_mask(sub_roi, p, rx0, ry0, 0);
                                    int er = std::max(12, patch_r + 2);
                                    cv::Mat eker = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(2 * er + 1, 2 * er + 1));
                                    cv::Mat sub_er;
                                    cv::erode(sub_roi, sub_er, eker, cv::Point(-1, -1), 1, cv::BORDER_CONSTANT, cv::Scalar(0));

                                    std::map<int, std::tuple<cv::Mat, cv::Mat, cv::Mat>> cache;
                                    auto get_roi = [&](int c) -> const std::tuple<cv::Mat, cv::Mat, cv::Mat>& {
                                        auto it = cache.find(c);
                                        if (it != cache.end()) return it->second;
                                        cv::Mat mx, my, wr, wrc;
                                        build_inverse_depth_roi_remap_c(rw, rh, rx0, ry0, K_opt, D_opt, c_static, Rs_opt[c], ts_opt[c], mx, my);
                                        cv::remap(grays[c], wr, mx, my, cv::INTER_CUBIC, cv::BORDER_CONSTANT, cv::Scalar(0));
                                        cv::Mat vm(rh, rw, CV_8UC1, cv::Scalar(0));
                                        bool has_sen = cv::countNonZero(sensor_excl_raw) > 0;
                                        for (int v = 0; v < rh; ++v) {
                                            const float *px = mx.ptr<float>(v), *py = my.ptr<float>(v);
                                            uchar *pv = vm.ptr<uchar>(v);
                                            for (int u = 0; u < rw; ++u) {
                                                if (px[u] >= 2.0f && px[u] <= (float)(w0 - 3) && py[u] >= 2.0f && py[u] <= (float)(h0 - 3)) {
                                                    if (!has_sen || sensor_excl_raw.at<uchar>(std::max(0, std::min(h0 - 1, cvRound(py[u]))),
                                                                                              std::max(0, std::min(w0 - 1, cvRound(px[u])))) == 0)
                                                        pv[u] = 255;
                                                }
                                            }
                                        }
                                        cv::resize(wr, wrc, cv::Size(std::max(patch_c + 4, cvRound(rw * sc_c)),
                                                                     std::max(patch_c + 4, cvRound(rh * sc_c))), 0, 0, cv::INTER_AREA);
                                        return cache.emplace(c, std::make_tuple(wr, wrc, vm)).first->second;
                                    };

                                    int min_dist = std::max(12, std::min(rw, rh) / 45);
                                    for (const auto &tr : trips) {
                                        if (is_cancelled()) return 1;
                                        const auto &ra = get_roi(tr.ca);
                                        const auto &rb = get_roi(tr.cb);
                                        const auto &rc = get_roi(tr.cc);
                                        cv::Mat jv, jve, mb;
                                        cv::bitwise_and(std::get<2>(ra), std::get<2>(rb), jv);
                                        cv::bitwise_and(jv, std::get<2>(rc), jv);
                                        cv::erode(jv, jve, eker, cv::Point(-1, -1), 1, cv::BORDER_CONSTANT, cv::Scalar(0));
                                        cv::bitwise_and(sub_er, jve, mb);
                                        if (cv::countNonZero(mb) < 100) continue;
                                        std::vector<cv::Point2d> pts_b;
                                        int gx = 6, gy = 6, cw = rw / gx, ch = rh / gy;
                                        for (int iy = 0; iy < gy; ++iy) {
                                            for (int ix = 0; ix < gx; ++ix) {
                                                int x0 = ix * cw, x1 = (ix == gx - 1) ? rw : (ix + 1) * cw;
                                                int y0 = iy * ch, y1 = (iy == gy - 1) ? rh : (iy + 1) * ch;
                                                cv::Rect cell(x0, y0, x1 - x0, y1 - y0);
                                                if (cv::mean(mb(cell))[0] < 2.0) continue;
                                                std::vector<cv::Point2f> cs;
                                                cv::goodFeaturesToTrack(std::get<0>(rb)(cell), cs, 16, 0.01, min_dist, mb(cell), 7);
                                                for (const auto &cp : cs) pts_b.emplace_back(cp.x + x0, cp.y + y0);
                                            }
                                        }
                                        if (pts_b.empty()) continue;
                                        double sc_eff = 0.5 * ((double)std::get<1>(rb).cols / rw + (double)std::get<1>(rb).rows / rh);
                                        std::vector<cv::Point2d> ta, tb, tc, fa, fc;
                                        for (const auto &pb : pts_b) {
                                            cv::Point2d pa, pc;
                                            if (!coarse_to_fine_fb_track_c(std::get<0>(rb), std::get<0>(ra), std::get<1>(rb), std::get<1>(ra),
                                                                           pb, patch_sz, patch_c, sc_eff, crad_c, pa)) continue;
                                            if (!coarse_to_fine_fb_track_c(std::get<0>(rb), std::get<0>(rc), std::get<1>(rb), std::get<1>(rc),
                                                                           pb, patch_sz, patch_c, sc_eff, crad_c, pc)) continue;
                                            ta.push_back(pa); tb.push_back(pb); tc.push_back(pc);
                                            fa.push_back(pa - pb); fc.push_back(pc - pb);
                                        }
                                        if (tb.size() < 3) continue;
                                        auto ca_ok = local_flow_coherence_c(tb, fa);
                                        auto cc_ok = local_flow_coherence_c(tb, fc);
                                        for (size_t i = 0; i < tb.size(); ++i) {
                                            if (!ca_ok[i] || !cc_ok[i]) continue;
                                            cv::Point2d pa_g(ta[i].x + rx0, ta[i].y + ry0);
                                            cv::Point2d pb_g(tb[i].x + rx0, tb[i].y + ry0);
                                            cv::Point2d pc_g(tc[i].x + rx0, tc[i].y + ry0);
                                            double xr = (pb_g.x - cx) / intr_opt.f, yr = (pb_g.y - cy) / intr_opt.f;
                                            double pax = xr * Cs_all[tr.ca][2] - Cs_all[tr.ca][0], pay = yr * Cs_all[tr.ca][2] - Cs_all[tr.ca][1];
                                            double pbx = xr * Cs_all[tr.cb][2] - Cs_all[tr.cb][0], pby = yr * Cs_all[tr.cb][2] - Cs_all[tr.cb][1];
                                            double pcx = xr * Cs_all[tr.cc][2] - Cs_all[tr.cc][0], pcy = yr * Cs_all[tr.cc][2] - Cs_all[tr.cc][1];
                                            double px_v = pbx - tr.alpha * pax - tr.beta * pcx;
                                            double py_v = pby - tr.alpha * pay - tr.beta * pcy;
                                            double pnm = std::hypot(px_v, py_v);
                                            double rp = c_static[0] + c_static[1] * xr + c_static[2] * yr;
                                            double spt = intr_opt.f * std::fabs(rp) * pnm;
                                            if (pnm < 1e-9 || spt < 2.0) continue;
                                            cv::Vec3d va = prealigned_pt_to_world_ray(pa_g, K_opt, c_static, Rs_opt[tr.ca], ts_opt[tr.ca]);
                                            cv::Vec3d vb = prealigned_pt_to_world_ray(pb_g, K_opt, c_static, Rs_opt[tr.cb], ts_opt[tr.cb]);
                                            cv::Vec3d vc = prealigned_pt_to_world_ray(pc_g, K_opt, c_static, Rs_opt[tr.cc], ts_opt[tr.cc]);
                                            KinematicTripletC ob;
                                            ob.alpha = tr.alpha; ob.beta = tr.beta;
                                            for (int d = 0; d < 3; ++d) {
                                                ob.va[d] = va[d]; ob.vb[d] = vb[d]; ob.vc[d] = vc[d];
                                                ob.Ca[d] = Cs_all[tr.ca][d]; ob.Cb[d] = Cs_all[tr.cb][d]; ob.Cc[d] = Cs_all[tr.cc][d];
                                            }
                                            ob.e_hat[0] = px_v / pnm; ob.e_hat[1] = py_v / pnm;
                                            ob.u_ref = pb_g.x; ob.v_ref = pb_g.y; ob.s_trip = spt;
                                            kin_obs.push_back(ob);
                                        }
                                    }
                                }

                                geometry.K = K_opt.clone();
                                geometry.D = D_opt.clone();
                                geometry.provenance = "image_only_self_calibration";
                                use_inv_depth = true;
                                kg_n_triplets = (int)kin_obs.size();

                                if (kin_obs.size() >= 15) {
                                    std::vector<cv::Point2f> sub_f;
                                    for (int i = 0; i < subject_poly.n_pts; ++i)
                                        sub_f.emplace_back((float)subject_poly.pts[i].x, (float)subject_poly.pts[i].y);
                                    double sub_area = cv::contourArea(sub_f);
                                    KinematicFitStatsC ks = {};
                                    int krc = fit_kinematic_inverse_depth_c(
                                        (int)kin_obs.size(), kin_obs.data(), c_static, intr_opt.f, cx, cy,
                                        subject_box.x1, subject_box.y1, subject_box.x2, subject_box.y2,
                                        sub_area, geometry.coef, &ks
                                    );
                                    if (krc == 0) {
                                        surface_model = ks.is_quad ? "kg_idr_quadratic" : "kg_idr_plane";
                                        subject_used_est = true;
                                        has_surface_err = true;
                                        surface_err_val = ks.kin_med_px;
                                        plane_med_val = ks.plane_med_px;
                                        swprintf(buf, 256, L"KG-IDR 完成 (%hs): 轨迹=%d (内点=%d, 覆盖=%.1f%%), 残差中位=%.3f px (静态平面=%.3f px)",
                                                 surface_model.c_str(), ks.n_triplets, ks.n_inliers, 100.0 * ks.coverage_frac, ks.kin_med_px, ks.static_med_px);
                                        logw(buf);
                                    } else {
                                        std::memcpy(geometry.coef, c_static, sizeof(c_static));
                                        surface_model = "static_boundary_plane";
                                        logw(L"提示: KG-IDR 求解回退为纯静态边界反深度平面。");
                                    }
                                } else {
                                    std::memcpy(geometry.coef, c_static, sizeof(c_static));
                                    surface_model = "static_boundary_plane";
                                    swprintf(buf, 256, L"提示: 有效三帧跳变轨迹不足 (%zu < 15)，回退为纯静态边界反深度平面。", kin_obs.size());
                                    logw(buf);
                                }
                            }
                        }
                    }
                }
            }
        } else if (mode_used == ALIGN_MODE_3D_SURFACE) {
            prog(30, L"正在跟踪独立静态控制点并求解相机位姿...");
            per_cam_obs[0] = per_cam_matches[0] = (int)reference_uv.size();
            std::vector<double> frame_errors;
            for (int k = 1; k < n_cams; ++k) {
                if (is_cancelled()) return 1;
                auto pose = independent::track_pose(geometry, grays[0], grays[k], reference_uv,
                                                    shifts[k].first, shifts[k].second);
                Rs_opt[k] = pose.R;
                ts_opt[k] = pose.t;
                per_cam_obs[k] = pose.inliers;
                per_cam_matches[k] = pose.tracked;
                per_cam_ratio[k] = (double)pose.inliers / pose.tracked;
                per_cam_err[k] = pose.median;
                per_cam_rmse[k] = pose.rmse;
                frame_errors.push_back(pose.median);
                swprintf(buf, 256, L"  %ls: 静态控制点=%d/%d, 中位误差=%.3f px",
                         orig_names[order_orig[k]].c_str(), pose.inliers, pose.tracked, pose.median);
                logw(buf);
            }
            ba_med_all = vec_median(frame_errors);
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

        for (int k = 0; k < n_cams; ++k) {
            if (is_cancelled()) return 1;
            cv::Mat mx, my;
            if (use_inv_depth) {
                independent::build_remap(w0, h0, geometry, Rs_opt[k], ts_opt[k], mx, my);
            } else {
                build_remap_2d(w0, h0, K_opt, D_opt, Hs_2d[k], mx, my);
            }
            cv::remap(imgs_bgr[k], aligned[k], mx, my, cv::INTER_LANCZOS4, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));
            cv::Mat vk = (mx >= 4.0f) & (mx <= (float)(w0 - 5)) & (my >= 4.0f) & (my <= (float)(h0 - 5));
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
        int bx0 = rx0, by0 = ry0, bx1 = rx1, by1 = ry1;
        if (find_largest_valid_rect(sub_v, rx0, ry0, bx0, by0, bx1, by1) &&
            (bx1 - bx0) > 10 && (by1 - by0) > 10) {
            cx0 = bx0; cy0 = by0; cx1 = bx1; cy1 = by1;
        }
        cv::Rect roi_rc(cx0, cy0, cx1 - cx0, cy1 - cy0);
        int invalid_oob = roi_rc.area() - cv::countNonZero(valid_overlap(roi_rc));
        if ((cfg->export_roi || mode_used == ALIGN_MODE_3D_SURFACE) && invalid_oob) {
            set_err(L"ROI 含无效几何或越界采样，已停止导出；请缩小 ROI 或检查独立参考面。");
            return -11;
        }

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
        out_res->quad_med_px = has_surface_err ? surface_err_val : NAN;
        out_res->plane_med_px = std::isfinite(plane_med_val) ? plane_med_val : NAN;
        out_res->ortho_creep_med_px = NAN;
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

        if (cfg->export_anaglyph) {
            prog(95, L"正在生成红青叠影验证图 (PNG + PDF)...");
            export_anaglyph_sheet(
                out_dir, orig_names, ref_orig, out_res->preview_roi,
                surface_model.c_str()
            );
            logw(L"已导出红青叠影验证图: verification\\anaglyph_comparison.png 与同名 .pdf");
        }

        if (cfg->export_metadata) {
            std::wstring meta_p = path_join(out_dir, L"alignment_metadata.json");
            FILE *fp = _wfopen(meta_p.c_str(), L"wb");
            if (fp) {
                std::ostringstream ss;
                ss.precision(17);
                ss << "{\n";
                ss << "  \"mode_used\": \"" << (mode_used == ALIGN_MODE_3D_SURFACE ? "3d_surface" : "2d_homography") << "\",\n";
                ss << "  \"ref_name\": \"" << json_escape(wide_to_utf8(orig_names[ref_orig])) << "\",\n";
                ss << "  \"full_size\": [" << w0 << ", " << h0 << "],\n";
                ss << "  \"roi_crop_xyxy\": [" << cx0 << ", " << cy0 << ", " << cx1 << ", " << cy1 << "],\n";
                ss << "  \"roi_size\": [" << (cx1 - cx0) << ", " << (cy1 - cy0) << "],\n";
                ss << "  \"roi_invalid_oob_px\": " << invalid_oob << ",\n";
                ss << "  \"f\": " << out_res->f_opt << ", \"k1\": " << out_res->k1_opt << ", \"k2\": " << out_res->k2_opt << ",\n";
                ss << "  \"ba_median_px\": " << ba_med_all << ",\n";
                if (has_surface_err && std::isfinite(surface_err_val))
                    ss << "  \"surface_error_px\": " << surface_err_val << ",\n";
                else
                    ss << "  \"surface_error_px\": null,\n";
                ss << "  \"subject_used_for_estimation\": " << (subject_used_est ? "true" : "false") << ",\n";
                ss << "  \"subject_used_for_pose\": false,\n";
                ss << "  \"surface_model\": \"" << surface_model << "\",\n";
                if (mode_used == ALIGN_MODE_3D_SURFACE && !use_self_cal) {
                    ss << "  \"geometry_source\": \"" << json_escape(wide_to_utf8(cfg->reference_geometry_path)) << "\",\n";
                    ss << "  \"provenance\": \"" << json_escape(geometry.provenance) << "\",\n";
                    ss << "  \"cx\": " << K_opt.at<double>(0, 2) << ", \"cy\": " << K_opt.at<double>(1, 2) << ",\n";
                    ss << "  \"inverse_depth_coef\": [";
                    for (int j = 0; j < 6; ++j) ss << (j ? ", " : "") << geometry.coef[j];
                    ss << "],\n  \"static_points\": [";
                    for (size_t j = 0; j < geometry.controls.size(); ++j) {
                        const auto &p = geometry.controls[j];
                        ss << (j ? ", " : "") << "[" << p.x << ", " << p.y << ", " << p.z << "]";
                    }
                    ss << "],\n";
                } else if (use_inv_depth) {
                    ss << "  \"cx\": " << K_opt.at<double>(0, 2) << ", \"cy\": " << K_opt.at<double>(1, 2) << ",\n";
                    ss << "  \"n_triplets\": " << kg_n_triplets << ",\n";
                    ss << "  \"inverse_depth_coef\": [";
                    for (int j = 0; j < 6; ++j) ss << (j ? ", " : "") << geometry.coef[j];
                    ss << "],\n";
                }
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
                ss << "  \"frames\": [\n";
                for (int orig_i = 0; orig_i < n_cams; ++orig_i) {
                    int int_i = inv_map[orig_i];
                    ss << "    {\"name\": \"" << json_escape(wide_to_utf8(orig_names[orig_i]))
                       << "\", \"n_static_obs\": " << per_cam_obs[int_i]
                       << ", \"ba_median_px\": " << per_cam_err[int_i]
                       << ", \"ba_rmse_px\": " << per_cam_rmse[int_i];
                    if (mode_used == ALIGN_MODE_3D_SURFACE) {
                        ss << ", \"R\": [";
                        for (int j = 0; j < 9; ++j) ss << (j ? ", " : "") << Rs_opt[int_i].at<double>(j / 3, j % 3);
                        ss << "], \"t\": [";
                        for (int j = 0; j < 3; ++j) ss << (j ? ", " : "") << ts_opt[int_i].at<double>(j);
                        ss << "]";
                    }
                    ss << "}" << (orig_i + 1 < n_cams ? "," : "") << "\n";
                }
                ss << "  ]\n}\n";
                std::string str = ss.str();
                fwrite(str.data(), 1, str.size(), fp);
                fclose(fp);
            }
        }

        if (mode_used == ALIGN_MODE_3D_SURFACE && !use_self_cal) {
            swprintf(out_res->summary, 512,
                     L"独立参考几何矫正完成 (%d张) | 静态点中位误差=%.2f px | ROI=%dx%d (越界=%d)",
                     n_cams, ba_med_all, cx1 - cx0, cy1 - cy0, invalid_oob);
        } else if (use_self_cal) {
            swprintf(out_res->summary, 512,
                     L"纯图像三维自标定完成 (%d张, %hs) | 中位=%.2f px | ROI=%dx%d (越界=%d)",
                     n_cams, surface_model.c_str(), ba_med_all, cx1 - cx0, cy1 - cy0, invalid_oob);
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
