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
    /* Optional v2 extensions (zero-init preserves legacy behavior): */
    int fix_intrinsics;      /* 0=opt f,k1,k2; 1=fix all; 2=fix f, opt k1,k2 */
    int use_cauchy;          /* 0=Huber, 1=Cauchy, 2=Soft-L1 */
    double prior_f;
    double w_f;
    double prior_k1;
    double w_k1;
    double prior_k2;
    double w_k2;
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

/* Fits weighted 3-DOF inverse-depth plane rho = c0 + c1*x + c2*y on static BA 3D points. */
int fit_static_inverse_depth_plane_c(
    int n_pts,
    const double *X_ba,       /* [3 * n_pts] */
    double f, double cx, double cy,
    double sx1, double sy1, double sx2, double sy2,
    int img_w, int img_h,
    double out_coef[6],
    double *out_rho_med,
    double *out_perim_spread,
    int *out_n_valid,
    int *out_n_perim
);

typedef struct {
    double alpha, beta;
    double va[3], vb[3], vc[3]; /* world-frame rays R_k^T * d_k */
    double Ca[3], Cb[3], Cc[3]; /* optical centers -R_k^T * t_k */
    double e_hat[2];
    double u_ref, v_ref;
    double s_trip;
} KinematicTripletC;

typedef struct {
    int is_quad;              /* 0=kg_idr_plane, 1=kg_idr_quadratic */
    int n_triplets;
    int n_inliers;
    double coverage_frac;
    double kin_med_px;
    double kin_p90_px;
    double plane_med_px;
    double static_med_px;
    double max_parallax_px;
} KinematicFitStatsC;

/* Fits exact 3-DOF plane or 6-DOF inverse-depth surface via KG-IDR matched-filter Soft-L1 LM. */
int fit_kinematic_inverse_depth_c(
    int n_obs,
    const KinematicTripletC *obs,
    const double c_static[6],
    double f, double cx, double cy,
    double sx1, double sy1, double sx2, double sy2,
    double subject_area,
    double out_coef[6],
    KinematicFitStatsC *out_stats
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
