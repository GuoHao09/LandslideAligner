#include "displacement_report.h"

#include <windows.h>
#include <opencv2/features2d.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <locale>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>

namespace {
const char *units[] = {"px", "mm", "cm", "m"};

std::string utf8(const std::wstring &text) {
    int n = WideCharToMultiByte(CP_UTF8, 0, text.data(), (int)text.size(), nullptr, 0, nullptr, nullptr);
    std::string result(n, '\0');
    WideCharToMultiByte(CP_UTF8, 0, text.data(), (int)text.size(), result.data(), n, nullptr, nullptr);
    return result;
}

std::string escaped(const std::string &text, bool json) {
    std::ostringstream out;
    for (unsigned char c : text) {
        if (json) {
            if (c == '"' || c == '\\') out << '\\' << c;
            else if (c < 32) out << "\\u" << std::hex << std::setw(4) << std::setfill('0') << (int)c;
            else out << c;
        } else {
            switch (c) {
            case '&': out << "&amp;"; break;
            case '<': out << "&lt;"; break;
            case '>': out << "&gt;"; break;
            case '"': out << "&quot;"; break;
            default: out << c;
            }
        }
    }
    return out.str();
}

std::string csv_name(std::string name) {
    size_t start = name.find_first_not_of(" \t\r\n");
    if (start != std::string::npos && std::string("=+-@").find(name[start]) != std::string::npos)
        name.insert(name.begin(), '\'');
    std::string result = "\"";
    for (char c : name) {
        if (c == '"') result += '"';
        result += c;
    }
    return result + '"';
}

void write_file(const std::wstring &path, const std::string &text) {
    FILE *file = _wfopen(path.c_str(), L"wb");
    if (!file) throw std::runtime_error("Cannot create displacement report file.");
    bool ok = fwrite(text.data(), 1, text.size(), file) == text.size();
    if (fclose(file) != 0) ok = false;
    if (!ok) throw std::runtime_error("Cannot write displacement report file.");
}

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    size_t n = values.size();
    return n % 2 ? values[n / 2] : (values[n / 2 - 1] + values[n / 2]) * 0.5;
}

struct Row {
    const char *status = "insufficient_matches";
    int matched = 0, valid = 0;
    bool measured = false;
    double dx = 0, dy = 0, length = 0, p95 = 0;
};
}

double displacement_scale_c(const AlignConfigC &cfg) {
    if (cfg.displacement_unit < 0 || cfg.displacement_unit > 3)
        throw std::runtime_error("Invalid displacement unit.");
    if (cfg.displacement_unit == 0) return 1.0;
    double px = cfg.calibration_pixel_length, physical = cfg.calibration_physical_length;
    if (!std::isfinite(px) || !std::isfinite(physical) || px <= 0 || physical <= 0 ||
        !std::isfinite(physical / px) || physical / px <= 0)
        throw std::runtime_error("Calibration pixel length and physical length must be finite and positive.");
    return physical / px;
}

bool export_displacement_report_cxx(
    const std::vector<cv::Mat> &images, const std::vector<std::wstring> &names,
    int ref_index, const cv::Mat &reference_mask, const cv::Mat &valid_mask,
    const AlignConfigC &cfg, const std::wstring &out_dir,
    AlignCancelFn cancel_cb, void *userdata) {
    double scale = displacement_scale_c(cfg);
    const char *unit = units[cfg.displacement_unit];
    auto sift = cv::SIFT::create(12000, 3, 0.015);
    cv::Mat gray, ref_des;
    std::vector<cv::KeyPoint> ref_points;
    cv::cvtColor(images[ref_index], gray, cv::COLOR_BGR2GRAY);
    sift->detectAndCompute(gray, reference_mask, ref_points, ref_des);
    cv::BFMatcher matcher(cv::NORM_L2);
    std::vector<Row> rows(images.size());
    for (size_t i = 0; i < images.size(); ++i) {
        if (cancel_cb && cancel_cb(userdata)) return false;
        Row &row = rows[i];
        if ((int)i == ref_index) {
            row.status = "reference";
            row.valid = (int)ref_points.size();
            row.measured = ref_points.size() >= 6;
            continue;
        }
        if (ref_des.rows < 2) continue;
        cv::Mat des;
        std::vector<cv::KeyPoint> points;
        cv::cvtColor(images[i], gray, cv::COLOR_BGR2GRAY);
        sift->detectAndCompute(gray, valid_mask, points, des);
        if (des.rows < 2) continue;
        std::vector<std::vector<cv::DMatch>> forward, reverse;
        matcher.knnMatch(ref_des, des, forward, 2);
        matcher.knnMatch(des, ref_des, reverse, 2);
        std::map<int, int> back;
        for (const auto &p : reverse)
            if (p.size() == 2 && p[0].distance < 0.7 * p[1].distance)
                back[p[0].queryIdx] = p[0].trainIdx;
        std::set<std::pair<int, int>> seen;
        std::vector<double> dxs, dys;
        for (const auto &p : forward) {
            if (p.size() != 2 || p[0].distance >= 0.7 * p[1].distance) continue;
            const auto &m = p[0];
            auto reverse_match = back.find(m.trainIdx);
            if (reverse_match == back.end() || reverse_match->second != m.queryIdx) continue;
            cv::Point2f start = ref_points[m.queryIdx].pt;
            if (!seen.insert({(int)std::round(start.x), (int)std::round(start.y)}).second) continue;
            cv::Point2f delta = points[m.trainIdx].pt - start;
            dxs.push_back(delta.x);
            dys.push_back(delta.y);
        }
        row.matched = (int)dxs.size();
        if (dxs.size() < 6) continue;
        double mx = median(dxs), my = median(dys);
        std::vector<double> residuals;
        for (size_t k = 0; k < dxs.size(); ++k)
            residuals.push_back(std::hypot(dxs[k] - mx, dys[k] - my));
        double limit = std::max(3.0, 3.5 * 1.4826 * median(residuals));
        std::vector<double> good_x, good_y, lengths;
        for (size_t k = 0; k < dxs.size(); ++k) {
            if (residuals[k] > limit) continue;
            good_x.push_back(dxs[k]); good_y.push_back(dys[k]);
            lengths.push_back(std::hypot(dxs[k], dys[k]));
        }
        row.valid = (int)good_x.size();
        if (row.valid < 6) continue;
        row.measured = true;
        row.status = row.valid >= 10 ? "ok" : "low_confidence";
        row.dx = median(good_x); row.dy = median(good_y);
        row.length = std::hypot(row.dx, row.dy);
        std::sort(lengths.begin(), lengths.end());
        double pos = 0.95 * (lengths.size() - 1);
        size_t low = (size_t)pos, high = (size_t)std::ceil(pos);
        row.p95 = lengths[low] + (lengths[high] - lengths[low]) * (pos - low);
    }
    if (cancel_cb && cancel_cb(userdata)) return false;

    std::ostringstream csv, html, json;
    for (auto *stream : {&csv, &html, &json}) {
        stream->imbue(std::locale::classic());
        *stream << std::setprecision(12);
    }
    SYSTEMTIME now;
    GetLocalTime(&now);
    const char *mode = cfg.mode == ALIGN_MODE_2D_HOMOGRAPHY ? "2d_homography" : "3d_surface";
    csv << "\xef\xbb\xbf"
        << "frame,name,is_ref,status,matched_points,valid_points,dx_px,dy_px,displacement_px,p95_px,unit,dx,dy,displacement,p95\r\n";
    json << "{\n\"title\":\"位移测量报告\",\"reference\":\"" << escaped(utf8(names[ref_index]), true)
         << "\",\"ref_index\":" << ref_index << ",\"mode\":\"" << mode
         << "\",\"method\":\"Aligned full-resolution SIFT, mutual ratio 0.7, median/MAD filtering\","
         << "\"calibration\":{\"unit\":\"" << unit << "\",\"units_per_px\":" << scale
         << ",\"pixel_length\":";
    if (cfg.displacement_unit) json << cfg.calibration_pixel_length; else json << "null";
    json << ",\"physical_length\":";
    if (cfg.displacement_unit) json << cfg.calibration_physical_length; else json << "null";
    json << ",\"coordinate_space\":\"full_resolution_aligned_reference\"},\"frames\":[\n";
    html << "<!doctype html><html lang=\"zh-CN\"><meta charset=\"utf-8\"><title>位移测量报告</title>"
         << "<style>body{font:14px 'Microsoft YaHei',sans-serif;color:#222;margin:32px}"
         << "h1{font-size:24px}p{line-height:1.7;overflow-wrap:anywhere}"
         << "table{border-collapse:collapse;width:100%;font-size:12px}"
         << "th,td{border:1px solid #bbb;padding:8px;text-align:right;overflow-wrap:anywhere}"
         << "th{background:#edf3f0}td:nth-child(2),td:nth-child(3){text-align:left;max-width:240px}"
         << "@media print{body{margin:0}thead{display:table-header-group}tr{break-inside:avoid}}"
         << "</style><h1>位移测量报告</h1><p>生成时间：" << now.wYear << "-" << now.wMonth << "-" << now.wDay
         << " " << now.wHour << ":" << now.wMinute << "<br>参考帧：" << escaped(utf8(names[ref_index]), false)
         << "<br>配准模式：" << mode << "<br>位移单位：" << unit << "<br>";
    if (cfg.displacement_unit)
        html << "标定物体：" << cfg.calibration_pixel_length << " px = " << cfg.calibration_physical_length
             << " " << unit << "；比例：" << scale << " " << unit << "/px。";
    else html << "未标定，使用像素位移。";
    html << "</p><p>所有帧均相对于参考帧，坐标为原始分辨率的对齐参考图像，x 向右、y 向下。"
         << "主体区排除屏蔽区和无效边界后，以 SIFT 双向匹配及离群点过滤估计代表位移。"
         << "dx、dy 为有效点分量中位数，合位移为这两个中位数的向量长度，P95 为点位移长度的第 95 百分位。</p>"
         << "<table><thead><tr><th>序号</th><th>图像</th><th>状态</th><th>有效点数</th>";
    for (const char *heading : {"dx", "dy", "合位移", "点位移 P95"})
        html << "<th>" << heading << " (" << unit << ")</th>";
    html << "<th>dx (px)</th><th>dy (px)</th></tr></thead><tbody>";
    for (size_t i = 0; i < rows.size(); ++i) {
        const Row &r = rows[i];
        csv << i + 1 << "," << csv_name(utf8(names[i])) << "," << ((int)i == ref_index ? "True" : "False")
            << "," << r.status << "," << r.matched << "," << r.valid;
        for (double value : {r.dx, r.dy, r.length, r.p95}) { csv << ","; if (r.measured) csv << value; }
        csv << "," << unit;
        for (double value : {r.dx, r.dy, r.length, r.p95}) { csv << ","; if (r.measured) csv << value * scale; }
        csv << "\r\n";
        const char *label = (int)i == ref_index ? "参考帧" : !r.measured ? "无法测量：有效特征不足"
                                             : r.valid < 10 ? "有效点较少，需复核" : "正常";
        html << "<tr><td>" << i + 1 << "</td><td>" << escaped(utf8(names[i]), false)
             << "</td><td>" << label << "</td><td>" << r.valid << "</td>";
        for (double value : {r.dx * scale, r.dy * scale, r.length * scale, r.p95 * scale, r.dx, r.dy}) {
            html << "<td>";
            if (r.measured) html << value; else html << "—";
            html << "</td>";
        }
        html << "</tr>";
        json << "{\"name\":\"" << escaped(utf8(names[i]), true) << "\",\"is_ref\":"
             << ((int)i == ref_index ? "true" : "false") << ",\"status\":\"" << r.status
             << "\",\"matched_points\":" << r.matched << ",\"valid_points\":" << r.valid
             << ",\"unit\":\"" << unit << "\"";
        const char *keys[] = {"dx_px", "dy_px", "displacement_px", "p95_px", "dx", "dy", "displacement", "p95"};
        double values[] = {r.dx, r.dy, r.length, r.p95, r.dx * scale, r.dy * scale, r.length * scale, r.p95 * scale};
        for (int k = 0; k < 8; ++k) {
            json << ",\"" << keys[k] << "\":";
            if (r.measured) json << values[k]; else json << "null";
        }
        json << "}" << (i + 1 < rows.size() ? ",\n" : "\n");
    }
    html << "</tbody></table><p>说明：至少需要 6 个有效匹配点；6–9 点需复核。无法测量的值留空，不代表零位移。"
         << "这是稀疏特征的二维图像平面位移估计，不是稠密 DIC、应变分析或三维物体位移。"
         << "标定物体的像素长度必须取自同分辨率的对齐参考图。单一比例仅适用于与标定物体同平面、相近深度的区域，"
         << "存在透视或深度变化时不可视为精确的真实空间位移。</p></html>";
    json << "]}\n";
    write_file(out_dir + L"\\displacement_report.html", html.str());
    write_file(out_dir + L"\\displacement_report.csv", csv.str());
    write_file(out_dir + L"\\displacement_report.json", json.str());
    return true;
}
