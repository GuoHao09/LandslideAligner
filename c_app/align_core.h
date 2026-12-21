#ifndef ALIGN_CORE_H
#define ALIGN_CORE_H

#include <wchar.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ALIGN_MODE_3D_SURFACE   0
#define ALIGN_MODE_2D_HOMOGRAPHY 1

#define ALIGN_FMT_PNG 0
#define ALIGN_FMT_TIF 1
#define ALIGN_FMT_JPG 2

#define ALIGN_MAX_MASKS 16
#define ALIGN_MAX_POLY_PTS 128
#define ALIGN_MAX_FRAMES 256

typedef struct {
    int x1;
    int y1;
    int x2;
    int y2;
} AlignBox;

typedef struct {
    int x;
    int y;
} AlignPoint;

typedef struct {
    int n_pts;
    AlignPoint pts[ALIGN_MAX_POLY_PTS];
} AlignPolygon;

typedef struct {
    int width;
    int height;
    unsigned char *rgb; /* tightly packed 3 bytes/pixel RGB */
} AlignPreviewImg;

typedef struct {
    int n_images;
    const wchar_t **image_paths;
    int ref_index;
    int mode;
    int has_subject;
    AlignPolygon subject_poly;
    int n_sensor_masks;
    AlignPolygon sensor_masks[ALIGN_MAX_MASKS];
    int n_scene_masks;
    AlignPolygon scene_masks[ALIGN_MAX_MASKS];
    int has_roi_box;
    AlignBox roi_box;
    double f_init;   /* <= 0 -> auto (2200 * w / 3840) */
    double k1_init;
    double k2_init;
    const wchar_t *output_dir;
    int export_format;
    int export_full;
    int export_roi;
    int export_anaglyph;
    int export_metadata;
    int export_displacement;
    int displacement_unit; /* 0 = px, 1 = mm, 2 = cm, 3 = m */
    double calibration_pixel_length;
    double calibration_physical_length;
} AlignConfigC;

typedef struct {
    int mode_used;
    int n_frames;
    int ref_index;
    int full_w;
    int full_h;
    AlignBox roi_crop;
    int invalid_oob_px;
    double f_opt;
    double k1_opt;
    double k2_opt;
    double ba_med_px;
    double quad_med_px;
    double plane_med_px;
    double ortho_creep_med_px;
    int quality_obs[ALIGN_MAX_FRAMES];
    int quality_matches[ALIGN_MAX_FRAMES];
    double quality_inlier_ratio[ALIGN_MAX_FRAMES];
    double quality_med_px[ALIGN_MAX_FRAMES];
    double quality_rmse_px[ALIGN_MAX_FRAMES];
    int has_displacement_report;
    wchar_t out_dir[1024];
    wchar_t summary[512];
    AlignPreviewImg *preview_roi; /* [n_frames] */
} AlignResultC;

typedef void (*AlignProgressFn)(int pct, const wchar_t *msg, void *userdata);
typedef void (*AlignLogFn)(const wchar_t *msg, void *userdata);
typedef int  (*AlignCancelFn)(void *userdata);

void align_default_boxes(
    int w, int h,
    AlignBox *subject_out,
    AlignBox *sensor_out, int *n_sensor_out,
    AlignBox *scene_out, int *n_scene_out
);

void align_box_to_polygon(AlignBox b, AlignPolygon *out);
void align_polygon_bbox(const AlignPolygon *p, AlignBox *out);
int  align_polygon_is_rect(const AlignPolygon *p, AlignBox *out_rect);
int  align_normalize_polygon(const AlignPolygon *in, int w, int h, AlignPolygon *out);

int align_load_preview_rgb_w(
    const wchar_t *path,
    int max_edge,
    int *out_orig_w,
    int *out_orig_h,
    AlignPreviewImg *out_img
);

int align_save_bgra_png_w(
    const wchar_t *path,
    const unsigned char *bgra,
    int w,
    int h
);

void align_free_preview(AlignPreviewImg *img);
void align_free_result(AlignResultC *res);

/* Returns 0 on success, 1 if cancelled, negative on error (details in err_buf). */
int align_run_c(
    const AlignConfigC *cfg,
    AlignProgressFn prog_cb,
    AlignLogFn log_cb,
    AlignCancelFn cancel_cb,
    void *userdata,
    AlignResultC *out_res,
    wchar_t *err_buf,
    int err_buf_len
);

#ifdef __cplusplus
}
#endif

#endif /* ALIGN_CORE_H */
