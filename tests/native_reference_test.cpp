#include "align_core.h"
#include "independent_reference.h"
#include <iostream>

int wmain(int argc, wchar_t **argv) {
    try {
        independent::require(argc == 2, "Expected fixture directory.");
        std::wstring root = argv[1], ref = root + L"\\ref.png", mov = root + L"\\moving.png";
        std::wstring geometry = root + L"\\geometry.json", output = root + L"\\native_output";
        const wchar_t *paths[2] = {ref.c_str(), mov.c_str()};
        AlignConfigC cfg = {};
        cfg.n_images = 2;
        cfg.image_paths = paths;
        cfg.mode = ALIGN_MODE_3D_SURFACE;
        cfg.output_dir = output.c_str();
        cfg.has_subject = 1;
        align_box_to_polygon({220, 120, 420, 360}, &cfg.subject_poly);
        cfg.has_roi_box = 1;
        cfg.roi_box = {200, 100, 440, 380};
        cfg.export_full = cfg.export_roi = cfg.export_metadata = 1;
        AlignResultC result = {};
        wchar_t error[1024] = {};
        // Missing geometry JSON now invokes pure image-only calibration (no external JSON required).
        int rc = align_run_c(&cfg, nullptr, nullptr, nullptr, nullptr, &result, error, 1024);
        if (rc != 0) {
            std::wcerr << L"Image-only mode failed: " << error << std::endl;
            throw std::runtime_error("Native image-only calibration failed.");
        }
        independent::require(result.mode_used == ALIGN_MODE_3D_SURFACE && result.invalid_oob_px == 0,
                             "Native image-only calibration changed mode or exported invalid ROI.");
        align_free_result(&result);

        // Explicit optional JSON mode still works and enforces strict validation.
        cfg.reference_geometry_path = geometry.c_str();
        rc = align_run_c(&cfg, nullptr, nullptr, nullptr, nullptr, &result, error, 1024);
        if (rc != 0) {
            std::wcerr << error << std::endl;
            throw std::runtime_error("Native independent pipeline failed.");
        }
        independent::require(result.mode_used == ALIGN_MODE_3D_SURFACE && result.invalid_oob_px == 0,
                             "Native pipeline changed mode or exported invalid ROI.");
        independent::require(std::isnan(result.quad_med_px), "Unmeasured surface error was reported as zero.");
        independent::require(result.quality_obs[1] >= 10 && result.quality_med_px[1] < 0.1,
                             "Native static-control accuracy regression.");
        align_free_result(&result);

        std::wstring invalid_geometry = root + L"\\invalid.json", invalid_output = root + L"\\invalid_output";
        cfg.reference_geometry_path = invalid_geometry.c_str();
        cfg.output_dir = invalid_output.c_str();
        cfg.export_roi = 0;
        rc = align_run_c(&cfg, nullptr, nullptr, nullptr, nullptr, &result, error, 1024);
        independent::require(rc < 0, "Invalid geometry was exported in full-image-only mode.");
        align_free_result(&result);

        auto g = independent::load(geometry.c_str(), "ref.png", 640, 480);
        bool rejected = false;
        try { independent::load(geometry.c_str(), "different.png", 640, 480); }
        catch (const std::exception &) { rejected = true; }
        independent::require(rejected, "Mismatched reference geometry was accepted.");
        cv::Mat mask(480, 640, CV_8U, cv::Scalar(255)), blank(480, 640, CV_8U, cv::Scalar(0));
        auto uv = independent::validate_controls(g, mask);
        rejected = false;
        try { independent::track_pose(g, blank, blank, uv, 0, 0); }
        catch (const std::exception &) { rejected = true; }
        independent::require(rejected, "Textureless static controls did not fail closed.");
        // A true inclined plane, with no empirical clipping or depth refitting.
        g.coef[0] = 0.1; g.coef[1] = 0.03; g.coef[2] = 0.05;
        cv::Mat R = cv::Mat::eye(3, 3, CV_64F);
        for (int axis = 0; axis < 2; ++axis) {
            cv::Mat t = cv::Mat::zeros(3, 1, CV_64F);
            t.at<double>(axis) = 0.4;
            cv::Mat mx, my;
            independent::build_remap(640, 480, g, R, t, mx, my);
            int u = 280, v = 210;
            double rho = 0.1 + 0.03 * ((u - 320.) / 500) + 0.05 * ((v - 240.) / 500);
            double sx = u + (axis == 0 ? 500 * 0.4 * rho : 0);
            double sy = v + (axis == 1 ? 500 * 0.4 * rho : 0);
            independent::require(std::abs(mx.at<float>(v, u) - sx) < 3e-5 &&
                                 std::abs(my.at<float>(v, u) - sy) < 3e-5, "Native inverse-depth plane regression.");
        }
        std::cout << "Native independent geometry and fail-closed checks passed." << std::endl;
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }
}
