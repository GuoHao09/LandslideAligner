#ifndef BA_SOLVER_H
#define BA_SOLVER_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    double f;
    double cx;
    double cy;
    double k1;
    double k2;
    double f_min;
    double f_max;
    double k1_min;
    double k1_max;
    double k2_min;
    double k2_max;
} BAIntrinsics;

typedef struct {
    int n_cams;          /* camera 0 fixed at I, 0 */
    int n_pts;
    int n_obs;
    int scale_cam_idx;   /* >= 1, camera whose dominant t component is fixed */
    int max_iters;
    double huber_delta;
    const int *obs_cam;      /* [n_obs] */
    const int *obs_pt;       /* [n_obs] */
    const double *obs_uv;    /* [2 * n_obs]: (u, v) raw pixels */
    const double *obs_w;     /* [n_obs]: spatial density weights */
    double *rvecs;           /* [3 * n_cams], in/out */
    double *ts;              /* [3 * n_cams], in/out */
    double *Xs;              /* [3 * n_pts], in/out */
    BAIntrinsics *intr;      /* in/out */
    double *out_errs;        /* [n_obs], optional unweighted pixel error */
    int *out_iters;          /* optional */
    int *out_converged;      /* optional */
} BAProblem;

/* Returns 0 on success, non-zero on allocation/invalid input error. */
int ba_run_global(BAProblem *prob);

/* Fits 6-parameter quadratic 3D surface Z(x1,y1) = c0 + c1*x1 + c2*y1 + c3*x1^2 + c4*x1*y1 + c5*y1^2
 * across one or more calibrated stereo pairs (a, b). Each observation stores its normalized ray (x1, y1)
 * in camera 0, triangulated Z in camera 0, and raw observed pixels in cameras a and b.
 * Minimizes ONLY the primary-axis observed disparity residual (pb - pa)[axis] - (pred_b - pred_a)[axis]
 * via Huber Levenberg-Marquardt. Falls back to 3-parameter plane if fewer than 18 inliers.
 * Returns number of inliers, or -1 on error. */
int fit_quadratic_surface_multipair_c(
    int n_pairs,
    const double *R_a,        /* [9 * n_pairs] row-major */
    const double *t_a,        /* [3 * n_pairs] */
    const double *R_b,        /* [9 * n_pairs] row-major */
    const double *t_b,        /* [3 * n_pairs] */
    const int *pair_axis,     /* [n_pairs]: 0 or 1 */
    int n_pts,
    const int *pt_pair,       /* [n_pts]: index in [0, n_pairs) */
    const double *x1,         /* [2 * n_pts]: normalized undistorted rays (x1, y1) in cam 0 */
    const double *Z_meas,     /* [n_pts]: primary-axis triangulated depths in cam 0 */
    const double *pa_raw,     /* [2 * n_pts]: observed raw pixels in cam a */
    const double *pb_raw,     /* [2 * n_pts]: observed raw pixels in cam b */
    double f, double cx, double cy, double k1, double k2,
    double out_coef[6],
    unsigned char *out_inliers
);

/* Fits 6-parameter quadratic 3D surface Z(x1,y1) = c0 + c1*x1 + c2*y1 + c3*x1^2 + c4*x1*y1 + c5*y1^2
 * via IRLS initialization on Z_meas followed by Huber Levenberg-Marquardt minimizing ONLY
 * the primary-axis observed pixel residual (axis=0 for x, axis=1 for y).
 * out_inliers [n_pts] receives 1/0 mask. Returns number of inliers, or -1 on error. */
int fit_quadratic_surface_c(
    int n_pts,
    const double *x1,         /* [2 * n_pts]: normalized undistorted rays (x1, y1) */
    const double *Z_meas,     /* [n_pts]: primary-axis triangulated depths */
    const double *p2_raw,     /* [2 * n_pts]: observed raw pixels in secondary frame */
    const double R_s[9],      /* row-major 3x3 rotation from ref to secondary */
    const double t_s[3],      /* translation from ref to secondary */
    double f, double cx, double cy, double k1, double k2,
    int axis,                 /* 0 or 1 */
    double out_coef[6],
    unsigned char *out_inliers
);

/* Writes a minimal valid PDF 1.4 wrapping a JPEG byte stream (DCTDecode) with a vector border
 * and ASCII title. Supports Windows Unicode paths via _wfopen. Returns 0 on success. */
int write_pdf_from_jpeg_c(
    const wchar_t *pdf_path,
    const unsigned char *jpg_bytes,
    size_t jpg_len,
    int img_w,
    int img_h,
    const char *title_ascii
);

#ifdef __cplusplus
}
#endif

#endif /* BA_SOLVER_H */
