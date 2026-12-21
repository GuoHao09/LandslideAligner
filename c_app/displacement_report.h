#ifndef DISPLACEMENT_REPORT_H
#define DISPLACEMENT_REPORT_H

#include "align_core.h"
#include <opencv2/core.hpp>
#include <string>
#include <vector>

double displacement_scale_c(const AlignConfigC &cfg);
bool export_displacement_report_cxx(
    const std::vector<cv::Mat> &images, const std::vector<std::wstring> &names,
    int ref_index, const cv::Mat &reference_mask, const cv::Mat &valid_mask,
    const AlignConfigC &cfg, const std::wstring &out_dir,
    AlignCancelFn cancel_cb, void *userdata);

#endif
