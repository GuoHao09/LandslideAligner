#ifndef INDEPENDENT_REFERENCE_H
#define INDEPENDENT_REFERENCE_H

#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace independent {

struct Geometry {
    cv::Mat K, D;
    double coef[6];
    std::vector<cv::Point3d> controls;
    std::string provenance;
};

inline void require(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}

inline double number(const cv::FileNode &node) {
    require(node.isInt() || node.isReal(), "Geometry contains a missing/non-numeric value.");
    double value = (double)node;
    require(std::isfinite(value), "Geometry contains a non-finite value.");
    return value;
}

inline Geometry load(const wchar_t *path, const std::string &reference, int w, int h) {
    require(path && path[0], "3D requires independent reference geometry JSON; cross-time surface fitting is disabled.");
    FILE *fp = _wfopen(path, L"rb");
    require(fp != nullptr, "Cannot read independent geometry JSON.");
    std::string text;
    char buffer[8192];
    size_t count;
    while ((count = fread(buffer, 1, sizeof(buffer), fp)) != 0) text.append(buffer, count);
    bool failed = ferror(fp) != 0;
    fclose(fp);
    require(!failed, "Cannot read independent geometry JSON.");
    if (text.compare(0, 3, "\xEF\xBB\xBF") == 0) text.erase(0, 3);
    cv::FileStorage fs(text, cv::FileStorage::READ | cv::FileStorage::MEMORY | cv::FileStorage::FORMAT_JSON);
    require(fs.isOpened(), "Invalid independent geometry JSON.");
    require((std::string)fs["format"] == "LandslideAlignerIndependentGeometry" &&
            number(fs["version"]) == 1, "Unsupported independent geometry format/version.");
    require((std::string)fs["reference_image"] == reference, "Geometry belongs to a different reference image.");
    require(number(fs["width"]) == w && number(fs["height"]) == h, "Geometry image size does not match.");
    Geometry g;
    g.provenance = (std::string)fs["provenance"];
    require(g.provenance.find_first_not_of(" \t\r\n") != std::string::npos, "Geometry requires measurement provenance.");
    double f = number(fs["f"]), cx = number(fs["cx"]), cy = number(fs["cy"]);
    require(f > 0 && cx >= 0 && cx < w && cy >= 0 && cy < h, "Invalid independent camera calibration.");
    g.K = (cv::Mat_<double>(3, 3) << f, 0, cx, 0, f, cy, 0, 0, 1);
    g.D = (cv::Mat_<double>(5, 1) << number(fs["k1"]), number(fs["k2"]), 0, 0, 0);
    cv::FileNode co = fs["inverse_depth"], pts = fs["static_points"];
    require(co.isSeq() && co.size() == 6, "Geometry requires six inverse-depth coefficients.");
    for (int i = 0; i < 6; ++i) g.coef[i] = number(co[i]);
    require(pts.isSeq() && pts.size() >= 12, "Geometry requires at least 12 static 3D controls.");
    for (const auto &p : pts) {
        require(p.isSeq() && p.size() == 3, "Invalid static 3D control.");
        cv::Point3d xyz(number(p[0]), number(p[1]), number(p[2]));
        require(xyz.z > 0, "Static 3D controls must have positive reference depth.");
        for (const auto &q : g.controls) require(xyz != q, "Static controls must be distinct.");
        g.controls.push_back(xyz);
    }
    cv::Mat centered((int)g.controls.size(), 3, CV_64F);
    cv::Point3d mean(0, 0, 0);
    for (const auto &p : g.controls) mean += p;
    mean *= 1.0 / g.controls.size();
    for (int i = 0; i < centered.rows; ++i) {
        centered.at<double>(i, 0) = g.controls[i].x - mean.x;
        centered.at<double>(i, 1) = g.controls[i].y - mean.y;
        centered.at<double>(i, 2) = g.controls[i].z - mean.z;
    }
    cv::Mat singular;
    cv::SVD::compute(centered, singular);
    require(singular.at<double>(1) > 1e-10 * singular.at<double>(0), "Static controls must not be collinear.");
    return g;
}

inline double footprint(const std::vector<cv::Point2f> &uv) {
    if (uv.size() < 3) return 0;
    std::vector<cv::Point2f> hull;
    cv::convexHull(uv, hull);
    return cv::contourArea(hull);
}

inline std::vector<cv::Point2f> validate_controls(const Geometry &g, const cv::Mat &mask) {
    std::vector<cv::Point2d> projected;
    cv::projectPoints(g.controls, cv::Vec3d(0, 0, 0), cv::Vec3d(0, 0, 0), g.K, g.D, projected);
    cv::Mat safe;
    cv::erode(mask, safe, cv::Mat::ones(33, 33, CV_8U), cv::Point(-1, -1), 1, cv::BORDER_CONSTANT, 0);
    std::vector<cv::Point2f> uv;
    for (const auto &p : projected) {
        require(std::isfinite(p.x) && std::isfinite(p.y) &&
                p.x >= 17 && p.x < mask.cols - 17 && p.y >= 17 && p.y < mask.rows - 17,
                "Static controls project outside the tracking area.");
        require(safe.at<uchar>(cvRound(p.y), cvRound(p.x)) != 0,
                "Static control patches intersect the subject or exclusion masks.");
        uv.emplace_back((float)p.x, (float)p.y);
    }
    require(footprint(uv) >= 0.01 * mask.total(), "Static controls have insufficient image coverage.");
    return uv;
}

struct Pose {
    cv::Mat R, t;
    int tracked, inliers;
    double median, rmse, p95;
};

inline bool match_patch(const cv::Mat &tpl, const cv::Mat &image, const cv::Point2d &guess,
                        int radius, cv::Point2d &point) {
    if (!std::isfinite(guess.x) || !std::isfinite(guess.y)) return false;
    cv::Scalar mean, stddev;
    cv::meanStdDev(tpl, mean, stddev);
    if (stddev[0] < 3) return false;
    int x0 = std::max(0, (int)guess.x - radius - 15), y0 = std::max(0, (int)guess.y - radius - 15);
    int x1 = std::min(image.cols, (int)guess.x + radius + 16), y1 = std::min(image.rows, (int)guess.y + radius + 16);
    if (x1 - x0 < 33 || y1 - y0 < 33) return false;
    cv::Mat response;
    cv::matchTemplate(image(cv::Rect(x0, y0, x1 - x0, y1 - y0)), tpl, response, cv::TM_CCOEFF_NORMED);
    double score, second;
    cv::Point peak;
    cv::minMaxLoc(response, nullptr, &score, nullptr, &peak);
    if (score < 0.8 || peak.x <= 0 || peak.y <= 0 ||
        peak.x >= response.cols - 1 || peak.y >= response.rows - 1) return false;
    auto a = [&](int x, int y) { return (double)response.at<float>(peak.y + y, peak.x + x); };
    double gx = (a(1, 0) - a(-1, 0)) / 2, gy = (a(0, 1) - a(0, -1)) / 2;
    double hxx = a(1, 0) - 2 * a(0, 0) + a(-1, 0);
    double hyy = a(0, 1) - 2 * a(0, 0) + a(0, -1);
    double hxy = (a(1, 1) - a(-1, 1) - a(1, -1) + a(-1, -1)) / 4;
    cv::Matx22d H(hxx, hxy, hxy, hyy);
    cv::Vec2d grad(-gx, -gy), delta;
    double max_eig = 0.5 * (hxx + hyy + std::hypot(hxx - hyy, 2 * hxy));
    if (max_eig >= -1e-6 || !cv::solve(H, grad, delta) || std::abs(delta[0]) > 1 || std::abs(delta[1]) > 1) return false;
    cv::Rect exclusion(std::max(0, peak.x - 5), std::max(0, peak.y - 5),
                       std::min(response.cols, peak.x + 6) - std::max(0, peak.x - 5),
                       std::min(response.rows, peak.y + 6) - std::max(0, peak.y - 5));
    response(exclusion).setTo(-1);
    cv::minMaxLoc(response, nullptr, &second);
    if (score - second < 0.05) return false;
    point = cv::Point2d(x0 + peak.x + 15 + delta[0], y0 + peak.y + 15 + delta[1]);
    return point.x >= 17 && point.x < image.cols - 17 && point.y >= 17 && point.y < image.rows - 17;
}

inline Pose track_pose(const Geometry &g, const cv::Mat &ref, const cv::Mat &mov,
                       const std::vector<cv::Point2f> &uv, double dx, double dy) {
    std::vector<cv::Point3d> xyz;
    std::vector<cv::Point2d> pixels;
    for (size_t i = 0; i < uv.size(); ++i) {
        cv::Mat tpl, reverse;
        cv::getRectSubPix(ref, cv::Size(31, 31), uv[i], tpl);
        cv::Point2d point, back, p(uv[i].x, uv[i].y);
        if (!match_patch(tpl, mov, p - cv::Point2d(dx, dy), 64, point)) continue;
        cv::getRectSubPix(mov, cv::Size(31, 31), cv::Point2f((float)point.x, (float)point.y), reverse);
        if (match_patch(reverse, ref, p, 6, back) && cv::norm(back - p) <= 0.5) {
            xyz.push_back(g.controls[i]);
            pixels.push_back(point);
        }
    }
    require(xyz.size() >= 12, "Too few valid static control observations (minimum 12).");
    cv::Mat rv, tv, inliers;
    bool ok = cv::solvePnPRansac(xyz, pixels, g.K, g.D, rv, tv, false, 2000, 1.5, 0.999,
                                 inliers, cv::SOLVEPNP_EPNP);
    require(ok && inliers.rows >= 10 && inliers.rows >= 0.7 * xyz.size(),
            "Independent static-control pose failed quality checks.");
    std::vector<cv::Point3d> xi;
    std::vector<cv::Point2d> pi;
    std::vector<cv::Point2f> pf;
    for (int i = 0; i < inliers.rows; ++i) {
        int j = inliers.at<int>(i);
        xi.push_back(xyz[j]);
        pi.push_back(pixels[j]);
        pf.emplace_back((float)pixels[j].x, (float)pixels[j].y);
    }
    require(footprint(pf) >= 0.25 * footprint(uv), "Surviving controls have insufficient coverage.");
    cv::solvePnPRefineLM(xi, pi, g.K, g.D, rv, tv);
    Pose out;
    cv::Rodrigues(rv, out.R);
    out.t = tv;
    out.tracked = (int)xyz.size();
    out.inliers = inliers.rows;
    require(cv::checkRange(out.R) && cv::checkRange(out.t), "Non-finite camera pose.");
    std::vector<cv::Point2d> pred;
    cv::projectPoints(xi, rv, tv, g.K, g.D, pred);
    std::vector<double> residual;
    double sq = 0;
    for (size_t i = 0; i < xi.size(); ++i) {
        const auto &X = xi[i];
        double z = out.R.at<double>(2, 0) * X.x + out.R.at<double>(2, 1) * X.y +
                   out.R.at<double>(2, 2) * X.z + tv.at<double>(2);
        double e = cv::norm(pred[i] - pi[i]);
        require(z > 0 && std::isfinite(e), "Invalid static control projection.");
        residual.push_back(e);
        sq += e * e;
    }
    std::sort(residual.begin(), residual.end());
    auto percentile = [&](double p) {
        double index = p * (residual.size() - 1);
        size_t lo = (size_t)index, hi = std::min(lo + 1, residual.size() - 1);
        return residual[lo] + (index - lo) * (residual[hi] - residual[lo]);
    };
    out.median = percentile(0.5);
    out.p95 = percentile(0.95);
    out.rmse = std::sqrt(sq / residual.size());
    require(out.p95 <= 1.5, "Static-control pose exceeds reprojection tolerance.");
    return out;
}

inline void build_remap(int w, int h, const Geometry &g, const cv::Mat &R, const cv::Mat &t,
                        cv::Mat &mx, cv::Mat &my) {
    mx.create(h, w, CV_32F);
    my.create(h, w, CV_32F);
    double f = g.K.at<double>(0, 0), cx = g.K.at<double>(0, 2), cy = g.K.at<double>(1, 2);
    for (int v = 0; v < h; ++v) {
        float *px = mx.ptr<float>(v), *py = my.ptr<float>(v);
        for (int u = 0; u < w; ++u) {
            double x = (u - cx) / f, y = (v - cy) / f;
            const double *c = g.coef;
            double rho = c[0] + c[1] * x + c[2] * y + c[3] * x * x + c[4] * x * y + c[5] * y * y;
            double a = R.at<double>(0, 0) * x + R.at<double>(0, 1) * y + R.at<double>(0, 2) + t.at<double>(0) * rho;
            double b = R.at<double>(1, 0) * x + R.at<double>(1, 1) * y + R.at<double>(1, 2) + t.at<double>(1) * rho;
            double z = R.at<double>(2, 0) * x + R.at<double>(2, 1) * y + R.at<double>(2, 2) + t.at<double>(2) * rho;
            px[u] = py[u] = -1;
            if (!std::isfinite(rho) || rho <= 1e-12 || !std::isfinite(z) || z <= 1e-12) continue;
            double xn = a / z, yn = b / z, r2 = xn * xn + yn * yn;
            double radial = 1 + g.D.at<double>(0) * r2 + g.D.at<double>(1) * r2 * r2;
            double sx = f * xn * radial + cx, sy = f * yn * radial + cy;
            if (std::isfinite(sx) && std::isfinite(sy) && std::abs(sx) < 1e7 && std::abs(sy) < 1e7) {
                px[u] = (float)sx;
                py[u] = (float)sy;
            }
        }
    }
}

} // namespace independent
#endif
