#include "ba_solver.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static double clamp_d(double v, double lo, double hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

static void rodrigues_to_mat(const double r[3], double R[9]) {
    double theta2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
    if (theta2 < 1e-16) {
        R[0] = 1.0; R[1] = -r[2]; R[2] = r[1];
        R[3] = r[2]; R[4] = 1.0; R[5] = -r[0];
        R[6] = -r[1]; R[7] = r[0]; R[8] = 1.0;
        return;
    }
    double theta = sqrt(theta2);
    double inv = 1.0 / theta;
    double kx = r[0] * inv, ky = r[1] * inv, kz = r[2] * inv;
    double c = cos(theta), s = sin(theta), c1 = 1.0 - c;
    R[0] = c + kx * kx * c1;      R[1] = kx * ky * c1 - kz * s; R[2] = kx * kz * c1 + ky * s;
    R[3] = ky * kx * c1 + kz * s; R[4] = c + ky * ky * c1;      R[5] = ky * kz * c1 - kx * s;
    R[6] = kz * kx * c1 - ky * s; R[7] = kz * ky * c1 + kx * s; R[8] = c + kz * kz * c1;
}

static void project_one(
    const double R[9], const double t[3], const double X[3],
    double f, double cx, double cy, double k1, double k2,
    double *u_out, double *v_out
) {
    double Xc = R[0] * X[0] + R[1] * X[1] + R[2] * X[2] + t[0];
    double Yc = R[3] * X[0] + R[4] * X[1] + R[5] * X[2] + t[1];
    double Zc = R[6] * X[0] + R[7] * X[1] + R[8] * X[2] + t[2];
    if (Zc < 1e-6) Zc = 1e-6;
    double x = Xc / Zc;
    double y = Yc / Zc;
    double r2 = x * x + y * y;
    double rad = 1.0 + k1 * r2 + k2 * r2 * r2;
    *u_out = f * x * rad + cx;
    *v_out = f * y * rad + cy;
}

static double huber_rho(double r, double delta) {
    double a = fabs(r);
    if (a <= delta) return 0.5 * r * r;
    return delta * (a - 0.5 * delta);
}

static double huber_weight(double r, double delta) {
    double a = fabs(r);
    if (a <= delta) return 1.0;
    return delta / a;
}

static int inv3x3(const double A[9], double invA[9]) {
    double c00 = A[4] * A[8] - A[5] * A[7];
    double c01 = A[5] * A[6] - A[3] * A[8];
    double c02 = A[3] * A[7] - A[4] * A[6];
    double det = A[0] * c00 + A[1] * c01 + A[2] * c02;
    if (fabs(det) < 1e-24) return -1;
    double id = 1.0 / det;
    invA[0] = c00 * id;
    invA[1] = (A[2] * A[7] - A[1] * A[8]) * id;
    invA[2] = (A[1] * A[5] - A[2] * A[4]) * id;
    invA[3] = c01 * id;
    invA[4] = (A[0] * A[8] - A[2] * A[6]) * id;
    invA[5] = (A[2] * A[3] - A[0] * A[5]) * id;
    invA[6] = c02 * id;
    invA[7] = (A[1] * A[6] - A[0] * A[7]) * id;
    invA[8] = (A[0] * A[4] - A[1] * A[3]) * id;
    return 0;
}

static int solve_linear_dense(int n, double *A, double *b, double *x) {
    /* Gaussian elimination with partial pivoting; destroys A and b. */
    for (int col = 0; col < n; ++col) {
        int piv = col;
        double maxv = fabs(A[col * n + col]);
        for (int row = col + 1; row < n; ++row) {
            double v = fabs(A[row * n + col]);
            if (v > maxv) {
                maxv = v;
                piv = row;
            }
        }
        if (maxv < 1e-24) return -1;
        if (piv != col) {
            for (int k = col; k < n; ++k) {
                double tmp = A[col * n + k];
                A[col * n + k] = A[piv * n + k];
                A[piv * n + k] = tmp;
            }
            double tb = b[col];
            b[col] = b[piv];
            b[piv] = tb;
        }
        double diag = A[col * n + col];
        for (int row = col + 1; row < n; ++row) {
            double fac = A[row * n + col] / diag;
            A[row * n + col] = 0.0;
            for (int k = col + 1; k < n; ++k) {
                A[row * n + k] -= fac * A[col * n + k];
            }
            b[row] -= fac * b[col];
        }
    }
    for (int row = n - 1; row >= 0; --row) {
        double sum = b[row];
        for (int k = row + 1; k < n; ++k) {
            sum -= A[row * n + k] * x[k];
        }
        x[row] = sum / A[row * n + row];
    }
    return 0;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

static double median_copy(int n, const double *vals) {
    if (n <= 0) return 0.0;
    double *tmp = (double *)malloc((size_t)n * sizeof(double));
    if (!tmp) return 0.0;
    memcpy(tmp, vals, (size_t)n * sizeof(double));
    qsort(tmp, (size_t)n, sizeof(double), cmp_double);
    double med = (n % 2 == 1) ? tmp[n / 2] : 0.5 * (tmp[n / 2 - 1] + tmp[n / 2]);
    free(tmp);
    return med;
}

/* Sparse entry for W_m: stores camera parameter index and 3 values for point X_m */
typedef struct {
    int cam_p;
    double val[3];
} WEntry;

static double robust_rho(double r, double delta, int loss_mode) {
    if (loss_mode == 2) {
        double q = r / delta;
        return delta * delta * (sqrt(1.0 + q * q) - 1.0);
    }
    if (loss_mode == 1) {
        double q = r / delta;
        return 0.5 * delta * delta * log(1.0 + q * q);
    }
    return huber_rho(r, delta);
}

static double robust_weight(double r, double delta, int loss_mode) {
    if (loss_mode == 2) {
        double q = r / delta;
        return 1.0 / sqrt(1.0 + q * q);
    }
    if (loss_mode == 1) {
        double q = r / delta;
        return 1.0 / (1.0 + q * q);
    }
    return huber_weight(r, delta);
}

static double eval_ba_cost(
    const BAProblem *prob, const double *Rmats,
    double f, double k1, double k2, const double *rvecs, const double *ts, const double *Xs
) {
    (void)rvecs;
    double cost = 0.0;
    double cx = prob->intr->cx, cy = prob->intr->cy, delta = prob->huber_delta;
    int uc = prob->use_cauchy;
    for (int i = 0; i < prob->n_obs; ++i) {
        int c = prob->obs_cam[i];
        int p = prob->obs_pt[i];
        double w = prob->obs_w ? prob->obs_w[i] : 1.0;
        double pu, pv;
        project_one(Rmats + 9 * c, ts + 3 * c, Xs + 3 * p, f, cx, cy, k1, k2, &pu, &pv);
        double rx = (pu - prob->obs_uv[2 * i]) * w;
        double ry = (pv - prob->obs_uv[2 * i + 1]) * w;
        cost += robust_rho(rx, delta, uc) + robust_rho(ry, delta, uc);
    }
    if (prob->fix_intrinsics == 0 && prob->w_f > 0.0 && prob->prior_f > 0.0) {
        double rf = prob->w_f * (f - prob->prior_f) / prob->prior_f;
        cost += 0.5 * rf * rf;
    }
    if (prob->fix_intrinsics != 1) {
        if (prob->w_k1 > 0.0) {
            double rk1 = prob->w_k1 * (k1 - prob->prior_k1);
            cost += 0.5 * rk1 * rk1;
        }
        if (prob->w_k2 > 0.0) {
            double rk2 = prob->w_k2 * (k2 - prob->prior_k2);
            cost += 0.5 * rk2 * rk2;
        }
    }
    return cost;
}

int ba_run_global(BAProblem *prob) {
    if (!prob || prob->n_cams < 2 || prob->n_pts < 1 || prob->n_obs < 1) return -1;
    int N = prob->n_cams;
    int M = prob->n_pts;
    int n_obs = prob->n_obs;
    int scale_cam = prob->scale_cam_idx;
    if (scale_cam < 1 || scale_cam >= N) scale_cam = 1;

    /* Determine fixed component of t[scale_cam] */
    int fixed_t_comp = 0;
    double best_abs = fabs(prob->ts[3 * scale_cam]);
    for (int k = 1; k < 3; ++k) {
        double a = fabs(prob->ts[3 * scale_cam + k]);
        if (a > best_abs) {
            best_abs = a;
            fixed_t_comp = k;
        }
    }

    int opt_f = (prob->fix_intrinsics == 0);
    int opt_d = (prob->fix_intrinsics != 1);
    int n_intr = (opt_f ? 1 : 0) + (opt_d ? 2 : 0);
    int off_f = opt_f ? 0 : -1;
    int off_k1 = opt_d ? (opt_f ? 1 : 0) : -1;
    int off_k2 = opt_d ? (opt_f ? 2 : 1) : -1;
    int uc = prob->use_cauchy;

    /* Camera block parameter layout:
     * [0..n_intr-1]: optional f, k1, k2
     * cam 1..N-1: rvec(3) + t(2 if scale_cam else 3) */
    int *cam_off = (int *)calloc((size_t)N, sizeof(int));
    int *cam_dof = (int *)calloc((size_t)N, sizeof(int));
    int C = n_intr;
    for (int c = 1; c < N; ++c) {
        cam_off[c] = C;
        cam_dof[c] = (c == scale_cam) ? 5 : 6;
        C += cam_dof[c];
    }

    /* Build CSR index of observations grouped by 3D point */
    int *pt_cnt = (int *)calloc((size_t)M, sizeof(int));
    int *pt_off = (int *)calloc((size_t)(M + 1), sizeof(int));
    int *pt_obs = (int *)malloc((size_t)n_obs * sizeof(int));
    if (!cam_off || !cam_dof || !pt_cnt || !pt_off || !pt_obs) {
        free(cam_off); free(cam_dof); free(pt_cnt); free(pt_off); free(pt_obs);
        return -2;
    }
    for (int i = 0; i < n_obs; ++i) pt_cnt[prob->obs_pt[i]]++;
    for (int m = 0; m < M; ++m) pt_off[m + 1] = pt_off[m] + pt_cnt[m];
    int *cursor = (int *)malloc((size_t)M * sizeof(int));
    memcpy(cursor, pt_off, (size_t)M * sizeof(int));
    for (int i = 0; i < n_obs; ++i) {
        int m = prob->obs_pt[i];
        pt_obs[cursor[m]++] = i;
    }
    free(cursor);

    double *Rmats = (double *)malloc((size_t)(9 * N) * sizeof(double));
    double *Rmats_new = (double *)malloc((size_t)(9 * N) * sizeof(double));
    double *rvecs_new = (double *)malloc((size_t)(3 * N) * sizeof(double));
    double *ts_new = (double *)malloc((size_t)(3 * N) * sizeof(double));
    double *Xs_new = (double *)malloc((size_t)(3 * M) * sizeof(double));

    double *U = (double *)calloc((size_t)(C * C), sizeof(double));
    double *S = (double *)malloc((size_t)(C * C) * sizeof(double));
    double *g_cam = (double *)calloc((size_t)C, sizeof(double));
    double *b_cam = (double *)calloc((size_t)C, sizeof(double));
    double *d_cam = (double *)calloc((size_t)C, sizeof(double));
    double *V_all = (double *)calloc((size_t)(9 * M), sizeof(double));
    double *V_inv_all = (double *)calloc((size_t)(9 * M), sizeof(double));
    double *g_pt_all = (double *)calloc((size_t)(3 * M), sizeof(double));

    /* Per-point W_m: since each observation touches 3 (intr) + cam_dof[c] <= 9 camera params,
     * store dense [9 * obs_for_point] or simply dense [C * 3] for small C (< 80) or sparse list */
    int *w_pt_off = (int *)calloc((size_t)(M + 1), sizeof(int));
    for (int m = 0; m < M; ++m) {
        w_pt_off[m + 1] = w_pt_off[m] + 9 * pt_cnt[m]; /* max 9 entries per obs */
    }
    int *w_pt_len = (int *)calloc((size_t)M, sizeof(int));
    WEntry *w_entries = (WEntry *)malloc((size_t)w_pt_off[M] * sizeof(WEntry));
    double *Wm_dense = (double *)malloc((size_t)(C * 3) * sizeof(double));
    double *WVinv = (double *)malloc((size_t)(C * 3) * sizeof(double));

    if (!Rmats || !Rmats_new || !rvecs_new || !ts_new || !Xs_new ||
        !U || !S || !g_cam || !b_cam || !d_cam ||
        !V_all || !V_inv_all || !g_pt_all ||
        !w_pt_off || !w_pt_len || !w_entries || !Wm_dense || !WVinv) {
        free(cam_off); free(cam_dof); free(pt_cnt); free(pt_off); free(pt_obs);
        free(Rmats); free(Rmats_new); free(rvecs_new); free(ts_new); free(Xs_new);
        free(U); free(S); free(g_cam); free(b_cam); free(d_cam);
        free(V_all); free(V_inv_all); free(g_pt_all);
        free(w_pt_off); free(w_pt_len); free(w_entries); free(Wm_dense); free(WVinv);
        return -3;
    }

    double f = prob->intr->f, cx = prob->intr->cx, cy = prob->intr->cy;
    double k1 = prob->intr->k1, k2 = prob->intr->k2;
    double delta = prob->huber_delta > 0.0 ? prob->huber_delta : 1.0;
    int max_iters = prob->max_iters > 0 ? prob->max_iters : 45;

    for (int c = 0; c < N; ++c) rodrigues_to_mat(prob->rvecs + 3 * c, Rmats + 9 * c);
    double cost = eval_ba_cost(prob, Rmats, f, k1, k2, prob->rvecs, prob->ts, prob->Xs);
    double lambda = 1e-3;
    int converged = 0;
    int it_done = 0;

    for (int iter = 0; iter < max_iters; ++iter) {
        it_done = iter + 1;
        memset(U, 0, (size_t)(C * C) * sizeof(double));
        memset(g_cam, 0, (size_t)C * sizeof(double));
        memset(V_all, 0, (size_t)(9 * M) * sizeof(double));
        memset(g_pt_all, 0, (size_t)(3 * M) * sizeof(double));

        /* Accumulate normal equations J^T W J and -J^T W r per 3D point */
        for (int m = 0; m < M; ++m) {
            int o0 = pt_off[m], o1 = pt_off[m + 1];
            double *Xm = prob->Xs + 3 * m;
            double *Vm = V_all + 9 * m;
            double *gm = g_pt_all + 3 * m;
            int w_base = w_pt_off[m];
            int w_cur = 0;
            /* Use small scratch per point to merge same-camera/intrinsic W columns */
            /* Actually: accumulate directly into Wm_dense (only reset used indices? fast memset for C<=100) */
            memset(Wm_dense, 0, (size_t)(C * 3) * sizeof(double));

            for (int oi = o0; oi < o1; ++oi) {
                int i = pt_obs[oi];
                int c = prob->obs_cam[i];
                double ws = prob->obs_w ? prob->obs_w[i] : 1.0;
                const double *Rc = Rmats + 9 * c;
                const double *tc = prob->ts + 3 * c;
                double pu, pv;
                project_one(Rc, tc, Xm, f, cx, cy, k1, k2, &pu, &pv);
                double rx = (pu - prob->obs_uv[2 * i]) * ws;
                double ry = (pv - prob->obs_uv[2 * i + 1]) * ws;
                double hx = robust_weight(rx, delta, uc);
                double hy = robust_weight(ry, delta, uc);
                double swx = sqrt(hx) * ws;
                double swy = sqrt(hy) * ws;
                double wrx = sqrt(hx) * rx;
                double wry = sqrt(hy) * ry;

                /* Build local camera Jacobian entries (max 9 params) */
                int idx_c[9];
                double Jcx[9], Jcy[9];
                int nc = 0;
                double tu, tv;

                /* Intrinsics: optional f, k1, k2 */
                double eps_f = 1e-3, eps_k = 1e-6, eps_p = 1e-6;
                if (opt_f) {
                    project_one(Rc, tc, Xm, f + eps_f, cx, cy, k1, k2, &tu, &tv);
                    idx_c[nc] = off_f; Jcx[nc] = (tu - pu) / eps_f * swx; Jcy[nc] = (tv - pv) / eps_f * swy; nc++;
                }
                if (opt_d) {
                    project_one(Rc, tc, Xm, f, cx, cy, k1 + eps_k, k2, &tu, &tv);
                    idx_c[nc] = off_k1; Jcx[nc] = (tu - pu) / eps_k * swx; Jcy[nc] = (tv - pv) / eps_k * swy; nc++;

                    project_one(Rc, tc, Xm, f, cx, cy, k1, k2 + eps_k, &tu, &tv);
                    idx_c[nc] = off_k2; Jcx[nc] = (tu - pu) / eps_k * swx; Jcy[nc] = (tv - pv) / eps_k * swy; nc++;
                }

                /* Pose (if cam != 0) */
                if (c > 0) {
                    int off = cam_off[c];
                    for (int a = 0; a < 3; ++a) {
                        double rv_p[3] = {prob->rvecs[3 * c], prob->rvecs[3 * c + 1], prob->rvecs[3 * c + 2]};
                        double Rp[9];
                        rv_p[a] += eps_p;
                        rodrigues_to_mat(rv_p, Rp);
                        project_one(Rp, tc, Xm, f, cx, cy, k1, k2, &tu, &tv);
                        idx_c[nc] = off + a;
                        Jcx[nc] = (tu - pu) / eps_p * swx;
                        Jcy[nc] = (tv - pv) / eps_p * swy;
                        nc++;
                    }
                    int t_local = 0;
                    for (int a = 0; a < 3; ++a) {
                        if (c == scale_cam && a == fixed_t_comp) continue;
                        double tp[3] = {tc[0], tc[1], tc[2]};
                        tp[a] += eps_p;
                        project_one(Rc, tp, Xm, f, cx, cy, k1, k2, &tu, &tv);
                        idx_c[nc] = off + 3 + t_local;
                        Jcx[nc] = (tu - pu) / eps_p * swx;
                        Jcy[nc] = (tv - pv) / eps_p * swy;
                        nc++;
                        t_local++;
                    }
                }

                /* Point Jacobian (3 params) */
                double Jpx[3], Jpy[3];
                for (int a = 0; a < 3; ++a) {
                    double Xp[3] = {Xm[0], Xm[1], Xm[2]};
                    Xp[a] += eps_p;
                    project_one(Rc, tc, Xp, f, cx, cy, k1, k2, &tu, &tv);
                    Jpx[a] = (tu - pu) / eps_p * swx;
                    Jpy[a] = (tv - pv) / eps_p * swy;
                }

                /* Accumulate U and g_cam */
                for (int a = 0; a < nc; ++a) {
                    int ia = idx_c[a];
                    g_cam[ia] -= Jcx[a] * wrx + Jcy[a] * wry;
                    for (int b = a; b < nc; ++b) {
                        int ib = idx_c[b];
                        double val = Jcx[a] * Jcx[b] + Jcy[a] * Jcy[b];
                        U[ia * C + ib] += val;
                        if (a != b) U[ib * C + ia] += val;
                    }
                    for (int b = 0; b < 3; ++b) {
                        Wm_dense[ia * 3 + b] += Jcx[a] * Jpx[b] + Jcy[a] * Jpy[b];
                    }
                }
                /* Accumulate V_m and g_pt_m */
                for (int a = 0; a < 3; ++a) {
                    gm[a] -= Jpx[a] * wrx + Jpy[a] * wry;
                    for (int b = a; b < 3; ++b) {
                        double val = Jpx[a] * Jpx[b] + Jpy[a] * Jpy[b];
                        Vm[a * 3 + b] += val;
                        if (a != b) Vm[b * 3 + a] += val;
                    }
                }
            }
            /* Pack non-zero rows of Wm_dense into w_entries */
            for (int r = 0; r < C; ++r) {
                double v0 = Wm_dense[r * 3], v1 = Wm_dense[r * 3 + 1], v2 = Wm_dense[r * 3 + 2];
                if (fabs(v0) > 0.0 || fabs(v1) > 0.0 || fabs(v2) > 0.0) {
                    if (w_base + w_cur < w_pt_off[M]) {
                        w_entries[w_base + w_cur].cam_p = r;
                        w_entries[w_base + w_cur].val[0] = v0;
                        w_entries[w_base + w_cur].val[1] = v1;
                        w_entries[w_base + w_cur].val[2] = v2;
                        w_cur++;
                    }
                }
            }
            w_pt_len[m] = w_cur;
        }

        /* Add pure L2 Gaussian priors on free intrinsics. */
        if (opt_f && prob->w_f > 0.0 && prob->prior_f > 0.0) {
            double j = prob->w_f / prob->prior_f;
            double r = j * (f - prob->prior_f);
            U[off_f * C + off_f] += j * j;
            g_cam[off_f] -= j * r;
        }
        if (opt_d) {
            if (prob->w_k1 > 0.0) {
                double j = prob->w_k1;
                double r = j * (k1 - prob->prior_k1);
                U[off_k1 * C + off_k1] += j * j;
                g_cam[off_k1] -= j * r;
            }
            if (prob->w_k2 > 0.0) {
                double j = prob->w_k2;
                double r = j * (k2 - prob->prior_k2);
                U[off_k2 * C + off_k2] += j * j;
                g_cam[off_k2] -= j * r;
            }
        }

        /* Try LM damping steps */
        int accepted = 0;
        for (int lm_try = 0; lm_try < 12; ++lm_try) {
            memcpy(S, U, (size_t)(C * C) * sizeof(double));
            memcpy(b_cam, g_cam, (size_t)C * sizeof(double));
            for (int i = 0; i < C; ++i) {
                double d = S[i * C + i];
                S[i * C + i] = d + lambda * (d > 1e-6 ? d : 1.0) + 1e-9;
            }

            int bad_inv = 0;
            for (int m = 0; m < M; ++m) {
                double Vd[9];
                memcpy(Vd, V_all + 9 * m, 9 * sizeof(double));
                for (int a = 0; a < 3; ++a) {
                    double d = Vd[a * 3 + a];
                    Vd[a * 3 + a] = d + lambda * (d > 1e-6 ? d : 1.0) + 1e-9;
                }
                double *Vinv = V_inv_all + 9 * m;
                if (inv3x3(Vd, Vinv) != 0) {
                    bad_inv = 1;
                    break;
                }
                int w0 = w_pt_off[m], wn = w_pt_len[m];
                const double *gm = g_pt_all + 3 * m;
                double Vinv_g[3] = {
                    Vinv[0] * gm[0] + Vinv[1] * gm[1] + Vinv[2] * gm[2],
                    Vinv[3] * gm[0] + Vinv[4] * gm[1] + Vinv[5] * gm[2],
                    Vinv[6] * gm[0] + Vinv[7] * gm[1] + Vinv[8] * gm[2],
                };
                /* Precompute W_m * V_inv for entries */
                for (int ei = 0; ei < wn; ++ei) {
                    const WEntry *e = &w_entries[w0 + ei];
                    int r = e->cam_p;
                    b_cam[r] -= e->val[0] * Vinv_g[0] + e->val[1] * Vinv_g[1] + e->val[2] * Vinv_g[2];
                    WVinv[ei * 3 + 0] = e->val[0] * Vinv[0] + e->val[1] * Vinv[3] + e->val[2] * Vinv[6];
                    WVinv[ei * 3 + 1] = e->val[0] * Vinv[1] + e->val[1] * Vinv[4] + e->val[2] * Vinv[7];
                    WVinv[ei * 3 + 2] = e->val[0] * Vinv[2] + e->val[1] * Vinv[5] + e->val[2] * Vinv[8];
                }
                for (int ei = 0; ei < wn; ++ei) {
                    int r = w_entries[w0 + ei].cam_p;
                    double a0 = WVinv[ei * 3], a1 = WVinv[ei * 3 + 1], a2 = WVinv[ei * 3 + 2];
                    for (int ej = ei; ej < wn; ++ej) {
                        const WEntry *ej_e = &w_entries[w0 + ej];
                        int col = ej_e->cam_p;
                        double s_sub = a0 * ej_e->val[0] + a1 * ej_e->val[1] + a2 * ej_e->val[2];
                        S[r * C + col] -= s_sub;
                        if (ei != ej) S[col * C + r] -= s_sub;
                    }
                }
            }

            if (bad_inv || solve_linear_dense(C, S, b_cam, d_cam) != 0) {
                lambda *= 10.0;
                if (lambda > 1e12) break;
                continue;
            }

            /* Construct trial parameters */
            double f_new = opt_f ? clamp_d(f + d_cam[off_f], prob->intr->f_min, prob->intr->f_max) : f;
            double k1_new = opt_d ? clamp_d(k1 + d_cam[off_k1], prob->intr->k1_min, prob->intr->k1_max) : k1;
            double k2_new = opt_d ? clamp_d(k2 + d_cam[off_k2], prob->intr->k2_min, prob->intr->k2_max) : k2;
            memcpy(rvecs_new, prob->rvecs, (size_t)(3 * N) * sizeof(double));
            memcpy(ts_new, prob->ts, (size_t)(3 * N) * sizeof(double));
            for (int c = 1; c < N; ++c) {
                int off = cam_off[c];
                rvecs_new[3 * c + 0] += d_cam[off + 0];
                rvecs_new[3 * c + 1] += d_cam[off + 1];
                rvecs_new[3 * c + 2] += d_cam[off + 2];
                int tl = 0;
                for (int a = 0; a < 3; ++a) {
                    if (c == scale_cam && a == fixed_t_comp) continue;
                    ts_new[3 * c + a] += d_cam[off + 3 + tl];
                    tl++;
                }
            }
            for (int c = 0; c < N; ++c) rodrigues_to_mat(rvecs_new + 3 * c, Rmats_new + 9 * c);

            for (int m = 0; m < M; ++m) {
                int w0 = w_pt_off[m], wn = w_pt_len[m];
                const double *gm = g_pt_all + 3 * m;
                double rhs[3] = {gm[0], gm[1], gm[2]};
                for (int ei = 0; ei < wn; ++ei) {
                    const WEntry *e = &w_entries[w0 + ei];
                    double dc = d_cam[e->cam_p];
                    rhs[0] -= e->val[0] * dc;
                    rhs[1] -= e->val[1] * dc;
                    rhs[2] -= e->val[2] * dc;
                }
                const double *Vinv = V_inv_all + 9 * m;
                Xs_new[3 * m + 0] = prob->Xs[3 * m + 0] + (Vinv[0] * rhs[0] + Vinv[1] * rhs[1] + Vinv[2] * rhs[2]);
                Xs_new[3 * m + 1] = prob->Xs[3 * m + 1] + (Vinv[3] * rhs[0] + Vinv[4] * rhs[1] + Vinv[5] * rhs[2]);
                Xs_new[3 * m + 2] = prob->Xs[3 * m + 2] + (Vinv[6] * rhs[0] + Vinv[7] * rhs[1] + Vinv[8] * rhs[2]);
            }

            double cost_new = eval_ba_cost(prob, Rmats_new, f_new, k1_new, k2_new, rvecs_new, ts_new, Xs_new);
            if (isfinite(cost_new) && cost_new < cost) {
                double rel = (cost - cost_new) / (cost + 1e-12);
                f = f_new; k1 = k1_new; k2 = k2_new;
                memcpy(prob->rvecs, rvecs_new, (size_t)(3 * N) * sizeof(double));
                memcpy(prob->ts, ts_new, (size_t)(3 * N) * sizeof(double));
                memcpy(prob->Xs, Xs_new, (size_t)(3 * M) * sizeof(double));
                memcpy(Rmats, Rmats_new, (size_t)(9 * N) * sizeof(double));
                cost = cost_new;
                lambda = clamp_d(lambda * 0.35, 1e-7, 1e12);
                accepted = 1;
                if (rel < 1e-6) converged = 1;
                break;
            } else {
                lambda *= 5.0;
                if (lambda > 1e12) break;
            }
        }
        if (converged || !accepted) {
            if (!accepted && lambda > 1e9) converged = 1;
            break;
        }
    }

    prob->intr->f = f;
    prob->intr->k1 = k1;
    prob->intr->k2 = k2;
    if (prob->out_iters) *prob->out_iters = it_done;
    if (prob->out_converged) *prob->out_converged = converged;

    if (prob->out_errs) {
        for (int i = 0; i < n_obs; ++i) {
            int c = prob->obs_cam[i];
            int p = prob->obs_pt[i];
            double pu, pv;
            project_one(Rmats + 9 * c, prob->ts + 3 * c, prob->Xs + 3 * p, f, cx, cy, k1, k2, &pu, &pv);
            double dx = pu - prob->obs_uv[2 * i];
            double dy = pv - prob->obs_uv[2 * i + 1];
            prob->out_errs[i] = sqrt(dx * dx + dy * dy);
        }
    }

    free(cam_off); free(cam_dof); free(pt_cnt); free(pt_off); free(pt_obs);
    free(Rmats); free(Rmats_new); free(rvecs_new); free(ts_new); free(Xs_new);
    free(U); free(S); free(g_cam); free(b_cam); free(d_cam);
    free(V_all); free(V_inv_all); free(g_pt_all);
    free(w_pt_off); free(w_pt_len); free(w_entries); free(Wm_dense); free(WVinv);
    return 0;
}

static int fit_plane_irls(
    int n_pts, const double *x1, const double *Z_meas, const unsigned char *mask, double c[6]
) {
    double ATA[9], ATb[3];
    memset(ATA, 0, sizeof(ATA));
    memset(ATb, 0, sizeof(ATb));
    int cnt = 0;
    for (int i = 0; i < n_pts; ++i) {
        if (mask && !mask[i]) continue;
        double x = x1[2 * i], y = x1[2 * i + 1];
        double row[3] = {1.0, x, y};
        double z = Z_meas[i];
        for (int a = 0; a < 3; ++a) {
            ATb[a] += row[a] * z;
            for (int b = 0; b < 3; ++b) ATA[a * 3 + b] += row[a] * row[b];
        }
        cnt++;
    }
    if (cnt < 3) return -1;
    for (int a = 0; a < 3; ++a) ATA[a * 3 + a] += 1e-8;
    double p3[3] = {0, 0, 0};
    if (solve_linear_dense(3, ATA, ATb, p3) != 0) return -1;
    c[0] = p3[0]; c[1] = p3[1]; c[2] = p3[2];
    c[3] = 0.0;   c[4] = 0.0;   c[5] = 0.0;
    return 0;
}

static int fit_quad_irls(
    int n_pts, const double *x1, const double *Z_meas, const unsigned char *mask, double c[6]
) {
    double ATA[36], ATb[6];
    memset(ATA, 0, sizeof(ATA));
    memset(ATb, 0, sizeof(ATb));
    int cnt = 0;
    for (int i = 0; i < n_pts; ++i) {
        if (mask && !mask[i]) continue;
        double x = x1[2 * i], y = x1[2 * i + 1];
        double row[6] = {1.0, x, y, x * x, x * y, y * y};
        double z = Z_meas[i];
        for (int a = 0; a < 6; ++a) {
            ATb[a] += row[a] * z;
            for (int b = 0; b < 6; ++b) ATA[a * 6 + b] += row[a] * row[b];
        }
        cnt++;
    }
    if (cnt < 6) return -1;
    for (int a = 0; a < 6; ++a) ATA[a * 6 + a] += 1e-8;
    return solve_linear_dense(6, ATA, ATb, c);
}

static double run_surface_lm(
    int n_dof,
    int n_pairs,
    const double *R_a,
    const double *t_a,
    const double *R_b,
    const double *t_b,
    const int *pair_axis,
    int n_pts,
    const int *pt_pair,
    const double *x1,
    const double *pa_raw,
    const double *pb_raw,
    const unsigned char *inliers,
    double f, double cx, double cy, double k1, double k2,
    double reg,
    double c[6]
) {
    double delta = 1.0;
    double lambda = 1e-3;
    double cost = 0.0;
    for (int i = 0; i < n_pts; ++i) {
        if (!inliers[i]) continue;
        int p = pt_pair[i];
        if (p < 0 || p >= n_pairs) continue;
        int ax = pair_axis[p];
        double x = x1[2 * i], y = x1[2 * i + 1];
        double basis[6] = {1.0, x, y, x * x, x * y, y * y};
        double z = 0.0;
        for (int a = 0; a < n_dof; ++a) z += basis[a] * c[a];
        if (z < 0.2) z = 0.2;
        double X[3] = {x * z, y * z, z};
        double pua, pva, pub, pvb;
        project_one(R_a + 9 * p, t_a + 3 * p, X, f, cx, cy, k1, k2, &pua, &pva);
        project_one(R_b + 9 * p, t_b + 3 * p, X, f, cx, cy, k1, k2, &pub, &pvb);
        double pred_d = (ax == 0 ? pub : pvb) - (ax == 0 ? pua : pva);
        double obs_d = pb_raw[2 * i + ax] - pa_raw[2 * i + ax];
        cost += huber_rho(pred_d - obs_d, delta);
    }
    if (n_dof == 6 && reg > 0.0) {
        cost += 0.5 * reg * (c[3] * c[3] + c[4] * c[4] + c[5] * c[5]);
    }

    for (int it = 0; it < 40; ++it) {
        double H[36], g[6];
        memset(H, 0, sizeof(H));
        memset(g, 0, sizeof(g));
        for (int i = 0; i < n_pts; ++i) {
            if (!inliers[i]) continue;
            int p = pt_pair[i];
            if (p < 0 || p >= n_pairs) continue;
            int ax = pair_axis[p];
            double x = x1[2 * i], y = x1[2 * i + 1];
            double basis[6] = {1.0, x, y, x * x, x * y, y * y};
            double z = 0.0;
            for (int a = 0; a < n_dof; ++a) z += basis[a] * c[a];
            if (z < 0.2) z = 0.2;
            double X[3] = {x * z, y * z, z};
            double pua, pva, pub, pvb;
            project_one(R_a + 9 * p, t_a + 3 * p, X, f, cx, cy, k1, k2, &pua, &pva);
            project_one(R_b + 9 * p, t_b + 3 * p, X, f, cx, cy, k1, k2, &pub, &pvb);
            double pred_d = (ax == 0 ? pub : pvb) - (ax == 0 ? pua : pva);
            double obs_d = pb_raw[2 * i + ax] - pa_raw[2 * i + ax];
            double r = pred_d - obs_d;
            double hw = huber_weight(r, delta);
            double eps = 1e-5;
            double z2 = z + eps;
            double X2[3] = {x * z2, y * z2, z2};
            double pua2, pva2, pub2, pvb2;
            project_one(R_a + 9 * p, t_a + 3 * p, X2, f, cx, cy, k1, k2, &pua2, &pva2);
            project_one(R_b + 9 * p, t_b + 3 * p, X2, f, cx, cy, k1, k2, &pub2, &pvb2);
            double pred_d2 = (ax == 0 ? pub2 : pvb2) - (ax == 0 ? pua2 : pva2);
            double dr_dz = (pred_d2 - pred_d) / eps;
            for (int a = 0; a < n_dof; ++a) {
                double ja = dr_dz * basis[a];
                g[a] -= hw * ja * r;
                for (int b = 0; b < n_dof; ++b) {
                    H[a * n_dof + b] += hw * ja * (dr_dz * basis[b]);
                }
            }
        }
        if (n_dof == 6 && reg > 0.0) {
            for (int a = 3; a < 6; ++a) {
                H[a * n_dof + a] += reg;
                g[a] -= reg * c[a];
            }
        }

        int ok = 0;
        for (int t = 0; t < 10; ++t) {
            double Hd[36], gd[6], dc[6];
            memcpy(Hd, H, sizeof(H));
            memcpy(gd, g, sizeof(g));
            for (int a = 0; a < n_dof; ++a) {
                double d = Hd[a * n_dof + a];
                Hd[a * n_dof + a] = d + lambda * (d > 1e-6 ? d : 1.0) + 1e-9;
            }
            if (solve_linear_dense(n_dof, Hd, gd, dc) != 0) {
                lambda *= 10.0;
                continue;
            }
            double cn[6] = {0, 0, 0, 0, 0, 0};
            for (int a = 0; a < n_dof; ++a) cn[a] = c[a] + dc[a];
            double cost_n = 0.0;
            for (int i = 0; i < n_pts; ++i) {
                if (!inliers[i]) continue;
                int p = pt_pair[i];
                if (p < 0 || p >= n_pairs) continue;
                int ax = pair_axis[p];
                double x = x1[2 * i], y = x1[2 * i + 1];
                double basis[6] = {1.0, x, y, x * x, x * y, y * y};
                double z = 0.0;
                for (int a = 0; a < n_dof; ++a) z += basis[a] * cn[a];
                if (z < 0.2) z = 0.2;
                double X[3] = {x * z, y * z, z};
                double pua, pva, pub, pvb;
                project_one(R_a + 9 * p, t_a + 3 * p, X, f, cx, cy, k1, k2, &pua, &pva);
                project_one(R_b + 9 * p, t_b + 3 * p, X, f, cx, cy, k1, k2, &pub, &pvb);
                double pred_d = (ax == 0 ? pub : pvb) - (ax == 0 ? pua : pva);
                double obs_d = pb_raw[2 * i + ax] - pa_raw[2 * i + ax];
                cost_n += huber_rho(pred_d - obs_d, delta);
            }
            if (n_dof == 6 && reg > 0.0) {
                cost_n += 0.5 * reg * (cn[3] * cn[3] + cn[4] * cn[4] + cn[5] * cn[5]);
            }
            if (isfinite(cost_n) && cost_n < cost) {
                double rel = (cost - cost_n) / (cost + 1e-12);
                memcpy(c, cn, 6 * sizeof(double));
                cost = cost_n;
                lambda = clamp_d(lambda * 0.3, 1e-7, 1e10);
                ok = 1;
                if (rel < 1e-7) it = 40;
                break;
            } else {
                lambda *= 5.0;
            }
        }
        if (!ok) break;
    }

    if (n_dof < 6) {
        c[3] = 0.0; c[4] = 0.0; c[5] = 0.0;
    }

    /* Compute median absolute primary-axis residual over inliers */
    double *abs_res = (double *)malloc((size_t)n_pts * sizeof(double));
    if (!abs_res) return 1e9;
    int cnt = 0;
    for (int i = 0; i < n_pts; ++i) {
        if (!inliers[i]) continue;
        int p = pt_pair[i];
        if (p < 0 || p >= n_pairs) continue;
        int ax = pair_axis[p];
        double x = x1[2 * i], y = x1[2 * i + 1];
        double z = c[0] + c[1] * x + c[2] * y + c[3] * x * x + c[4] * x * y + c[5] * y * y;
        if (z < 0.2) z = 0.2;
        double X[3] = {x * z, y * z, z};
        double pua, pva, pub, pvb;
        project_one(R_a + 9 * p, t_a + 3 * p, X, f, cx, cy, k1, k2, &pua, &pva);
        project_one(R_b + 9 * p, t_b + 3 * p, X, f, cx, cy, k1, k2, &pub, &pvb);
        double pred_d = (ax == 0 ? pub : pvb) - (ax == 0 ? pua : pva);
        double obs_d = pb_raw[2 * i + ax] - pa_raw[2 * i + ax];
        abs_res[cnt++] = fabs(pred_d - obs_d);
    }
    double med = (cnt > 0) ? median_copy(cnt, abs_res) : 1e9;
    free(abs_res);
    return med;
}

int fit_quadratic_surface_multipair_c(
    int n_pairs,
    const double *R_a,
    const double *t_a,
    const double *R_b,
    const double *t_b,
    const int *pair_axis,
    int n_pts,
    const int *pt_pair,
    const double *x1,
    const double *Z_meas,
    const double *pa_raw,
    const double *pb_raw,
    double f, double cx, double cy, double k1, double k2,
    double out_coef[6],
    unsigned char *out_inliers
) {
    if (n_pairs < 1 || n_pts < 6 || !R_a || !t_a || !R_b || !t_b || !pair_axis ||
        !pt_pair || !x1 || !Z_meas || !pa_raw || !pb_raw || !out_coef || !out_inliers) {
        return -1;
    }

    double z_med = median_copy(n_pts, Z_meas);
    double z_tol_plane = 0.08 * fabs(z_med);
    if (z_tol_plane < 0.08) z_tol_plane = 0.08;
    double z_tol_quad = 0.05 * fabs(z_med);
    if (z_tol_quad < 0.05) z_tol_quad = 0.05;

    double c_pl_init[6] = {z_med, 0, 0, 0, 0, 0};
    double c_q_init[6] = {z_med, 0, 0, 0, 0, 0};
    memset(out_inliers, 1, (size_t)n_pts);

    /* Step 1: Robust 3-parameter plane initialization */
    if (fit_plane_irls(n_pts, x1, Z_meas, out_inliers, c_pl_init) != 0) {
        c_pl_init[0] = z_med; c_pl_init[1] = c_pl_init[2] = c_pl_init[3] = c_pl_init[4] = c_pl_init[5] = 0.0;
    } else {
        int pl_inl = 0;
        for (int i = 0; i < n_pts; ++i) {
            double x = x1[2 * i], y = x1[2 * i + 1];
            double zp = c_pl_init[0] + c_pl_init[1] * x + c_pl_init[2] * y;
            if (fabs(Z_meas[i] - zp) < z_tol_plane) {
                out_inliers[i] = 1;
                pl_inl++;
            } else {
                out_inliers[i] = 0;
            }
        }
        if (pl_inl < 12) {
            memset(out_inliers, 1, (size_t)n_pts);
        } else {
            double c_try[6];
            if (fit_plane_irls(n_pts, x1, Z_meas, out_inliers, c_try) == 0) {
                memcpy(c_pl_init, c_try, sizeof(c_pl_init));
            }
        }
    }

    /* Step 2: Upgrade to 6-parameter quadratic if enough points */
    int use_plane = 1;
    if (n_pts >= 30) {
        double c_q[6];
        if (fit_quad_irls(n_pts, x1, Z_meas, out_inliers, c_q) == 0) {
            memcpy(c_q_init, c_q, sizeof(c_q_init));
            use_plane = 0;
            for (int it = 0; it < 5; ++it) {
                int inl_cnt = 0;
                unsigned char *tmp_mask = (unsigned char *)malloc((size_t)n_pts);
                if (!tmp_mask) break;
                for (int i = 0; i < n_pts; ++i) {
                    double x = x1[2 * i], y = x1[2 * i + 1];
                    double zp = c_q_init[0] + c_q_init[1] * x + c_q_init[2] * y
                              + c_q_init[3] * x * x + c_q_init[4] * x * y + c_q_init[5] * y * y;
                    if (fabs(Z_meas[i] - zp) < z_tol_quad) {
                        tmp_mask[i] = 1;
                        inl_cnt++;
                    } else {
                        tmp_mask[i] = 0;
                    }
                }
                if (inl_cnt < 12) {
                    free(tmp_mask);
                    break;
                }
                memcpy(out_inliers, tmp_mask, (size_t)n_pts);
                free(tmp_mask);
                double c_try[6];
                if (fit_quad_irls(n_pts, x1, Z_meas, out_inliers, c_try) == 0) {
                    memcpy(c_q_init, c_try, sizeof(c_q_init));
                }
            }
        }
    }

    int final_inl = 0;
    for (int i = 0; i < n_pts; ++i) final_inl += out_inliers[i];
    if (final_inl < 6) {
        memset(out_inliers, 1, (size_t)n_pts);
        final_inl = n_pts;
    }

    if (!use_plane && final_inl < 30) {
        use_plane = 1;
    }
    if (use_plane) {
        double c_pl[6];
        if (fit_plane_irls(n_pts, x1, Z_meas, out_inliers, c_pl) == 0) {
            memcpy(c_pl_init, c_pl, sizeof(c_pl_init));
        }
    }

    /* Always compute 3-param Huber-LM plane baseline */
    double c_pl_opt[6];
    memcpy(c_pl_opt, c_pl_init, sizeof(c_pl_opt));
    double med_pl = run_surface_lm(
        3, n_pairs, R_a, t_a, R_b, t_b, pair_axis, n_pts, pt_pair, x1, pa_raw, pb_raw,
        out_inliers, f, cx, cy, k1, k2, 0.0, c_pl_opt
    );

    if (use_plane) {
        memcpy(out_coef, c_pl_opt, sizeof(c_pl_opt));
        return final_inl;
    }

    double reg = (final_inl < 50) ? 1e-2 : 0.0;
    double c_q_opt[6];
    memcpy(c_q_opt, c_q_init, sizeof(c_q_opt));
    double med_q = run_surface_lm(
        6, n_pairs, R_a, t_a, R_b, t_b, pair_axis, n_pts, pt_pair, x1, pa_raw, pb_raw,
        out_inliers, f, cx, cy, k1, k2, reg, c_q_opt
    );

    /* Guard against quadratic blowup or overfitting on sparse points */
    int bad_quad = (med_q > med_pl * 1.02) ? 1 : 0;
    double z_lo = 0.35 * fabs(z_med);
    double z_hi = 2.5 * fabs(z_med);
    if (!bad_quad) {
        for (int i = 0; i < n_pts; ++i) {
            if (!out_inliers[i]) continue;
            double x = x1[2 * i], y = x1[2 * i + 1];
            double zq = c_q_opt[0] + c_q_opt[1] * x + c_q_opt[2] * y
                      + c_q_opt[3] * x * x + c_q_opt[4] * x * y + c_q_opt[5] * y * y;
            if (!isfinite(zq) || zq < z_lo || zq > z_hi) {
                bad_quad = 1;
                break;
            }
        }
    }

    if (bad_quad) {
        memcpy(out_coef, c_pl_opt, sizeof(c_pl_opt));
    } else {
        memcpy(out_coef, c_q_opt, sizeof(c_q_opt));
    }
    return final_inl;
}

int fit_quadratic_surface_c(
    int n_pts,
    const double *x1,
    const double *Z_meas,
    const double *p2_raw,
    const double R_s[9],
    const double t_s[3],
    double f, double cx, double cy, double k1, double k2,
    int axis,
    double out_coef[6],
    unsigned char *out_inliers
) {
    if (n_pts < 6 || !x1 || !Z_meas || !p2_raw || !R_s || !t_s || !out_coef || !out_inliers) {
        return -1;
    }
    double R_I[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    double t_0[3] = {0, 0, 0};
    int *pt_pair = (int *)calloc((size_t)n_pts, sizeof(int));
    double *pa_raw = (double *)malloc((size_t)(2 * n_pts) * sizeof(double));
    if (!pt_pair || !pa_raw) {
        free(pt_pair);
        free(pa_raw);
        return -1;
    }
    for (int i = 0; i < n_pts; ++i) {
        double X0[3] = {x1[2 * i], x1[2 * i + 1], 1.0};
        project_one(R_I, t_0, X0, f, cx, cy, k1, k2, &pa_raw[2 * i], &pa_raw[2 * i + 1]);
    }
    int rc = fit_quadratic_surface_multipair_c(
        1, R_I, t_0, R_s, t_s, &axis,
        n_pts, pt_pair, x1, Z_meas, pa_raw, p2_raw,
        f, cx, cy, k1, k2, out_coef, out_inliers
    );
    free(pt_pair);
    free(pa_raw);
    return rc;
}

typedef struct { double x, y; } Pt2D_C;

static int cmp_pt2d(const void *a, const void *b) {
    const Pt2D_C *pa = (const Pt2D_C *)a;
    const Pt2D_C *pb = (const Pt2D_C *)b;
    if (pa->x != pb->x) return (pa->x < pb->x) ? -1 : 1;
    return (pa->y < pb->y) ? -1 : (pa->y > pb->y ? 1 : 0);
}

static double cross2d(Pt2D_C o, Pt2D_C a, Pt2D_C b) {
    return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
}

static double convex_hull_area_c(int n, const Pt2D_C *pts) {
    if (n < 3) return 0.0;
    Pt2D_C *p = (Pt2D_C *)malloc((size_t)n * sizeof(Pt2D_C));
    Pt2D_C *h = (Pt2D_C *)malloc((size_t)(2 * n) * sizeof(Pt2D_C));
    if (!p || !h) { free(p); free(h); return 0.0; }
    memcpy(p, pts, (size_t)n * sizeof(Pt2D_C));
    qsort(p, (size_t)n, sizeof(Pt2D_C), cmp_pt2d);
    int k = 0;
    for (int i = 0; i < n; ++i) {
        while (k >= 2 && cross2d(h[k - 2], h[k - 1], p[i]) <= 0.0) k--;
        h[k++] = p[i];
    }
    int t = k + 1;
    for (int i = n - 2; i >= 0; --i) {
        while (k >= t && cross2d(h[k - 2], h[k - 1], p[i]) <= 0.0) k--;
        h[k++] = p[i];
    }
    int m = k - 1;
    double area2 = 0.0;
    for (int i = 0; i < m; ++i) {
        int j = (i + 1) % m;
        area2 += h[i].x * h[j].y - h[j].x * h[i].y;
    }
    free(p);
    free(h);
    return 0.5 * fabs(area2);
}

static double percentile_copy_c(int n, const double *vals, double pct) {
    if (n <= 0) return 0.0;
    double *tmp = (double *)malloc((size_t)n * sizeof(double));
    if (!tmp) return 0.0;
    memcpy(tmp, vals, (size_t)n * sizeof(double));
    qsort(tmp, (size_t)n, sizeof(double), cmp_double);
    double idx = (pct / 100.0) * (double)(n - 1);
    int lo = (int)floor(idx);
    int hi = (lo + 1 < n) ? lo + 1 : n - 1;
    double t = idx - (double)lo;
    double out = tmp[lo] * (1.0 - t) + tmp[hi] * t;
    free(tmp);
    return out;
}

static double eval_rho_c(const double c[6], double x, double y) {
    return c[0] + c[1] * x + c[2] * y + c[3] * x * x + c[4] * x * y + c[5] * y * y;
}

int fit_static_inverse_depth_plane_c(
    int n_pts,
    const double *X_ba,
    double f, double cx, double cy,
    double sx1, double sy1, double sx2, double sy2,
    int img_w, int img_h,
    double out_coef[6],
    double *out_rho_med,
    double *out_perim_spread,
    int *out_n_valid,
    int *out_n_perim
) {
    if (n_pts < 3 || !X_ba || !out_coef) return -1;
    double *xs = (double *)malloc((size_t)n_pts * sizeof(double));
    double *ys = (double *)malloc((size_t)n_pts * sizeof(double));
    double *rhos = (double *)malloc((size_t)n_pts * sizeof(double));
    double *dists = (double *)malloc((size_t)n_pts * sizeof(double));
    double *wd = (double *)malloc((size_t)n_pts * sizeof(double));
    if (!xs || !ys || !rhos || !dists || !wd) {
        free(xs); free(ys); free(rhos); free(dists); free(wd);
        return -2;
    }
    double scale_d = fmax(120.0, 0.12 * (double)(img_w > img_h ? img_w : img_h));
    int nv = 0;
    for (int i = 0; i < n_pts; ++i) {
        double X = X_ba[3 * i], Y = X_ba[3 * i + 1], Z = X_ba[3 * i + 2];
        if (!isfinite(X) || !isfinite(Y) || !isfinite(Z) || Z <= 0.1) continue;
        double x = X / Z, y = Y / Z, rho = 1.0 / Z;
        double u = f * x + cx, v = f * y + cy;
        double dx = fmax(0.0, fmax(sx1 - u, u - sx2));
        double dy = fmax(0.0, fmax(sy1 - v, v - sy2));
        double d = hypot(dx, dy);
        xs[nv] = x; ys[nv] = y; rhos[nv] = rho; dists[nv] = d;
        wd[nv] = 1.0 / (1.0 + (d / scale_d) * (d / scale_d));
        nv++;
    }
    if (nv < 3) {
        free(xs); free(ys); free(rhos); free(dists); free(wd);
        return -3;
    }
    double rho_med = median_copy(nv, rhos);
    double *abs_dev = (double *)malloc((size_t)nv * sizeof(double));
    if (!abs_dev) {
        free(xs); free(ys); free(rhos); free(dists); free(wd);
        return -2;
    }
    for (int i = 0; i < nv; ++i) abs_dev[i] = fabs(rhos[i] - rho_med);
    double mad_rho = 1.4826 * median_copy(nv, abs_dev);
    free(abs_dev);

    double delta = fmax(fmax(0.01 * fabs(rho_med), 0.08 * mad_rho), 1e-6);
    double c3[3] = {rho_med, 0.0, 0.0};
    for (int it = 0; it < 8; ++it) {
        double ATA[9] = {0}, ATb[3] = {0};
        for (int i = 0; i < nv; ++i) {
            double row[3] = {1.0, xs[i], ys[i]};
            double pred = c3[0] + c3[1] * xs[i] + c3[2] * ys[i];
            double r = fabs(pred - rhos[i]);
            double hw = (r <= delta) ? 1.0 : (delta / fmax(r, 1e-12));
            double wt = wd[i] * hw;
            for (int a = 0; a < 3; ++a) {
                ATb[a] += wt * row[a] * rhos[i];
                for (int b = 0; b < 3; ++b) ATA[a * 3 + b] += wt * row[a] * row[b];
            }
        }
        for (int a = 0; a < 3; ++a) ATA[a * 3 + a] += 1e-10;
        double sol[3];
        if (solve_linear_dense(3, ATA, ATb, sol) == 0 &&
            isfinite(sol[0]) && isfinite(sol[1]) && isfinite(sol[2])) {
            c3[0] = sol[0]; c3[1] = sol[1]; c3[2] = sol[2];
        }
    }

    int roi_ok = 1;
    for (int iy = 0; iy < 5; ++iy) {
        double y = ((sy1 + (sy2 - sy1) * (double)iy / 4.0) - cy) / f;
        for (int ix = 0; ix < 5; ++ix) {
            double x = ((sx1 + (sx2 - sx1) * (double)ix / 4.0) - cx) / f;
            double rv = c3[0] + c3[1] * x + c3[2] * y;
            if (!isfinite(rv) || rv <= 0.1 * fabs(rho_med)) roi_ok = 0;
        }
    }
    if (!roi_ok) {
        c3[0] = rho_med; c3[1] = 0.0; c3[2] = 0.0;
    }

    double *rho_near = (double *)malloc((size_t)nv * sizeof(double));
    int n_near = 0;
    if (rho_near) {
        for (int i = 0; i < nv; ++i) {
            if (dists[i] <= 1.5 * scale_d) rho_near[n_near++] = rhos[i];
        }
    }
    double spread = 0.0;
    if (rho_near && n_near >= 5) {
        double nmed = median_copy(n_near, rho_near);
        double q25 = percentile_copy_c(n_near, rho_near, 25.0);
        double q75 = percentile_copy_c(n_near, rho_near, 75.0);
        spread = (q75 - q25) / fmax(fabs(nmed), 1e-12);
    } else {
        double q25 = percentile_copy_c(nv, rhos, 25.0);
        double q75 = percentile_copy_c(nv, rhos, 75.0);
        spread = (q75 - q25) / fmax(fabs(rho_med), 1e-12);
    }
    free(rho_near);
    free(xs); free(ys); free(rhos); free(dists); free(wd);

    out_coef[0] = c3[0]; out_coef[1] = c3[1]; out_coef[2] = c3[2];
    out_coef[3] = 0.0;   out_coef[4] = 0.0;   out_coef[5] = 0.0;
    if (out_rho_med) *out_rho_med = rho_med;
    if (out_perim_spread) *out_perim_spread = spread;
    if (out_n_valid) *out_n_valid = nv;
    if (out_n_perim) *out_n_perim = n_near;
    return 0;
}

static int intersect_ray_surface_c(
    const double C[3], const double v[3], const double c[6], int is_quad,
    double f, double cx, double cy, double *u_out, double *v_out
) {
    double nx = c[1], ny = c[2], nz = c[0];
    double denom = nx * v[0] + ny * v[1] + nz * v[2];
    if (fabs(denom) <= 1e-12) return 0;
    double num = 1.0 - (nx * C[0] + ny * C[1] + nz * C[2]);
    double lam = num / denom;
    if (is_quad) {
        for (int it = 0; it < 4; ++it) {
            double X = C[0] + lam * v[0];
            double Y = C[1] + lam * v[1];
            double Z = C[2] + lam * v[2];
            if (!isfinite(Z) || Z <= 1e-8) return 0;
            double x = X / Z, y = Y / Z;
            double rho = eval_rho_c(c, x, y);
            double rx = c[1] + 2.0 * c[3] * x + c[4] * y;
            double ry = c[2] + c[4] * x + 2.0 * c[5] * y;
            double F = Z * rho - 1.0;
            double Fp = v[2] * rho + rx * (v[0] - x * v[2]) + ry * (v[1] - y * v[2]);
            if (!isfinite(Fp) || fabs(Fp) <= 1e-12) return 0;
            double delta = F / Fp;
            double cap = 0.5 * fmax(fabs(lam), 1.0);
            delta = clamp_d(delta, -cap, cap);
            lam -= delta;
        }
    }
    double X = C[0] + lam * v[0];
    double Y = C[1] + lam * v[1];
    double Z = C[2] + lam * v[2];
    if (!isfinite(X) || !isfinite(Y) || !isfinite(Z) || Z <= 1e-8) return 0;
    *u_out = f * (X / Z) + cx;
    *v_out = f * (Y / Z) + cy;
    return isfinite(*u_out) && isfinite(*v_out);
}

static double eval_kin_res_one_c(
    const KinematicTripletC *o, const double c[6], int is_quad, double f, double cx, double cy
) {
    double ua, va, ub, vb, uc, vc;
    if (!intersect_ray_surface_c(o->Ca, o->va, c, is_quad, f, cx, cy, &ua, &va) ||
        !intersect_ray_surface_c(o->Cb, o->vb, c, is_quad, f, cx, cy, &ub, &vb) ||
        !intersect_ray_surface_c(o->Cc, o->vc, c, is_quad, f, cx, cy, &uc, &vc)) {
        return 100.0;
    }
    double dx = ub - o->alpha * ua - o->beta * uc;
    double dy = vb - o->alpha * va - o->beta * vc;
    double r = dx * o->e_hat[0] + dy * o->e_hat[1];
    return isfinite(r) ? r : 100.0;
}

static double eval_kin_cost_c(
    int n_dof, int n_obs, const KinematicTripletC *obs,
    const double c[6], const double ax[9], const double ay[9], const double rho_ref[9],
    double w_anchor, double max_par, double w_curv_den,
    double f, double cx, double cy, double delta
) {
    int is_quad = (n_dof == 6);
    double cost = 0.0;
    for (int i = 0; i < n_obs; ++i) {
        double r = eval_kin_res_one_c(&obs[i], c, is_quad, f, cx, cy);
        cost += robust_rho(r, delta, 2);
    }
    for (int i = 0; i < 9; ++i) {
        double r = w_anchor * (eval_rho_c(c, ax[i], ay[i]) - rho_ref[i]) * max_par;
        cost += robust_rho(r, delta, 2);
    }
    if (is_quad && w_curv_den > 0.0) {
        for (int a = 3; a < 6; ++a) {
            double r = 0.5 * c[a] / w_curv_den;
            cost += robust_rho(r, delta, 2);
        }
    }
    return cost;
}

static void run_kin_lm_c(
    int n_dof, int n_obs, const KinematicTripletC *obs,
    const double ax[9], const double ay[9], const double rho_ref[9],
    double w_anchor, double max_par, double w_curv_den,
    double f, double cx, double cy, double c[6]
) {
    double delta = 1.5;
    double lambda = 1e-3;
    int is_quad = (n_dof == 6);
    double cost = eval_kin_cost_c(n_dof, n_obs, obs, c, ax, ay, rho_ref, w_anchor, max_par, w_curv_den, f, cx, cy, delta);

    for (int it = 0; it < 50; ++it) {
        double H[36] = {0}, g[6] = {0};
        for (int i = 0; i < n_obs; ++i) {
            double r = eval_kin_res_one_c(&obs[i], c, is_quad, f, cx, cy);
            double hw = robust_weight(r, delta, 2);
            double J[6] = {0};
            for (int a = 0; a < n_dof; ++a) {
                double eps = fmax(1e-7, 1e-6 * fabs(c[a]));
                double cp[6];
                memcpy(cp, c, sizeof(cp));
                cp[a] += eps;
                double rp = eval_kin_res_one_c(&obs[i], cp, is_quad, f, cx, cy);
                J[a] = (rp - r) / eps;
            }
            for (int a = 0; a < n_dof; ++a) {
                g[a] -= hw * J[a] * r;
                for (int b = 0; b < n_dof; ++b) H[a * n_dof + b] += hw * J[a] * J[b];
            }
        }
        for (int i = 0; i < 9; ++i) {
            double r = w_anchor * (eval_rho_c(c, ax[i], ay[i]) - rho_ref[i]) * max_par;
            double hw = robust_weight(r, delta, 2);
            double basis[6] = {1.0, ax[i], ay[i], ax[i] * ax[i], ax[i] * ay[i], ay[i] * ay[i]};
            double sc = w_anchor * max_par;
            for (int a = 0; a < n_dof; ++a) {
                double ja = sc * basis[a];
                g[a] -= hw * ja * r;
                for (int b = 0; b < n_dof; ++b) H[a * n_dof + b] += hw * ja * (sc * basis[b]);
            }
        }
        if (is_quad && w_curv_den > 0.0) {
            double sc = 0.5 / w_curv_den;
            for (int a = 3; a < 6; ++a) {
                double r = sc * c[a];
                double hw = robust_weight(r, delta, 2);
                g[a] -= hw * sc * r;
                H[a * n_dof + a] += hw * sc * sc;
            }
        }

        int accepted = 0;
        for (int t = 0; t < 10; ++t) {
            double Hd[36], gd[6], dc[6];
            memcpy(Hd, H, sizeof(Hd));
            memcpy(gd, g, sizeof(gd));
            for (int a = 0; a < n_dof; ++a) {
                double d = Hd[a * n_dof + a];
                Hd[a * n_dof + a] = d + lambda * (d > 1e-8 ? d : 1.0) + 1e-10;
            }
            if (solve_linear_dense(n_dof, Hd, gd, dc) != 0) {
                lambda *= 10.0;
                continue;
            }
            double cn[6] = {0};
            for (int a = 0; a < n_dof; ++a) cn[a] = c[a] + dc[a];
            double cost_n = eval_kin_cost_c(n_dof, n_obs, obs, cn, ax, ay, rho_ref, w_anchor, max_par, w_curv_den, f, cx, cy, delta);
            if (isfinite(cost_n) && cost_n < cost) {
                double rel = (cost - cost_n) / (cost + 1e-12);
                memcpy(c, cn, sizeof(cn));
                cost = cost_n;
                lambda = clamp_d(lambda * 0.3, 1e-8, 1e12);
                accepted = 1;
                if (rel < 1e-7) it = 50;
                break;
            } else {
                lambda *= 5.0;
            }
        }
        if (!accepted) break;
    }
    if (!is_quad) { c[3] = 0.0; c[4] = 0.0; c[5] = 0.0; }
}

int fit_kinematic_inverse_depth_c(
    int n_obs,
    const KinematicTripletC *obs,
    const double c_static[6],
    double f, double cx, double cy,
    double sx1, double sy1, double sx2, double sy2,
    double subject_area,
    double out_coef[6],
    KinematicFitStatsC *out_stats
) {
    if (n_obs < 15 || !obs || !c_static || !out_coef || !out_stats) return -1;
    double ax[9], ay[9], rho_ref[9];
    int k = 0;
    for (int iy = 0; iy < 3; ++iy) {
        double y = ((sy1 + (sy2 - sy1) * (double)iy / 2.0) - cy) / f;
        for (int ix = 0; ix < 3; ++ix) {
            double x = ((sx1 + (sx2 - sx1) * (double)ix / 2.0) - cx) / f;
            ax[k] = x; ay[k] = y;
            rho_ref[k] = eval_rho_c(c_static, x, y);
            k++;
        }
    }
    double max_par = 0.0;
    for (int i = 0; i < n_obs; ++i) {
        if (obs[i].s_trip > max_par) max_par = obs[i].s_trip;
    }
    double w_anchor = 0.08 * sqrt((double)n_obs) / 9.0;

    double *res_abs = (double *)malloc((size_t)n_obs * sizeof(double));
    Pt2D_C *inl_pts = (Pt2D_C *)malloc((size_t)n_obs * sizeof(Pt2D_C));
    if (!res_abs || !inl_pts) {
        free(res_abs); free(inl_pts);
        return -2;
    }

    for (int i = 0; i < n_obs; ++i) {
        res_abs[i] = fabs(eval_kin_res_one_c(&obs[i], c_static, 0, f, cx, cy));
    }
    double static_med = median_copy(n_obs, res_abs);

    double c_pl[6];
    memcpy(c_pl, c_static, sizeof(c_pl));
    run_kin_lm_c(3, n_obs, obs, ax, ay, rho_ref, w_anchor, max_par, 0.0, f, cx, cy, c_pl);

    /* Validate plane positivity over 7x7 subject grid. */
    int pl_ok = 1;
    for (int iy = 0; iy < 7; ++iy) {
        double y = ((sy1 + (sy2 - sy1) * (double)iy / 6.0) - cy) / f;
        for (int ix = 0; ix < 7; ++ix) {
            double x = ((sx1 + (sx2 - sx1) * (double)ix / 6.0) - cx) / f;
            double rv = eval_rho_c(c_pl, x, y);
            if (!isfinite(rv) || rv <= 1e-8) pl_ok = 0;
        }
    }
    if (!pl_ok) memcpy(c_pl, c_static, sizeof(c_pl));

    int n_inl = 0;
    for (int i = 0; i < n_obs; ++i) {
        double e = fabs(eval_kin_res_one_c(&obs[i], c_pl, 0, f, cx, cy));
        res_abs[i] = e;
        if (e < 3.0) {
            inl_pts[n_inl].x = obs[i].u_ref;
            inl_pts[n_inl].y = obs[i].v_ref;
            n_inl++;
        }
    }
    double pl_med = median_copy(n_obs, res_abs);
    double pl_p90 = percentile_copy_c(n_obs, res_abs, 90.0);
    double cov = (n_inl >= 3 && subject_area > 1.0) ? (convex_hull_area_c(n_inl, inl_pts) / subject_area) : 0.0;

    int is_quad = 0;
    double best_c[6];
    memcpy(best_c, c_pl, sizeof(best_c));
    double best_med = pl_med, best_p90 = pl_p90;
    int best_inl = n_inl;

    if (n_inl >= 60 && cov >= 0.25) {
        double rho_pl_grid[9];
        for (int i = 0; i < 9; ++i) rho_pl_grid[i] = eval_rho_c(c_pl, ax[i], ay[i]);
        double rho_med_pl = median_copy(9, rho_pl_grid);
        double curv_den = fmax(fabs(rho_med_pl), 1e-6);

        double c_q[6];
        memcpy(c_q, c_pl, sizeof(c_q));
        run_kin_lm_c(6, n_obs, obs, ax, ay, rho_ref, w_anchor, max_par, curv_den, f, cx, cy, c_q);

        int q_ok = 1;
        for (int iy = 0; iy < 7; ++iy) {
            double y = ((sy1 + (sy2 - sy1) * (double)iy / 6.0) - cy) / f;
            for (int ix = 0; ix < 7; ++ix) {
                double x = ((sx1 + (sx2 - sx1) * (double)ix / 6.0) - cx) / f;
                double rv = eval_rho_c(c_q, x, y);
                if (!isfinite(rv) || rv < 0.30 * fabs(rho_med_pl) || rv > 2.50 * fabs(rho_med_pl)) q_ok = 0;
            }
        }
        if (q_ok) {
            int qi = 0;
            for (int i = 0; i < n_obs; ++i) {
                double e = fabs(eval_kin_res_one_c(&obs[i], c_q, 1, f, cx, cy));
                res_abs[i] = e;
                if (e < 3.0) qi++;
            }
            double q_med = median_copy(n_obs, res_abs);
            double q_p90 = percentile_copy_c(n_obs, res_abs, 90.0);
            int med_ok = (q_med <= 0.88 * pl_med && (pl_med - q_med) >= 0.15);
            int p90_ok = (q_med <= 0.88 * pl_med && q_p90 <= 0.75 * pl_p90 && (pl_p90 - q_p90) >= 0.50);
            if (med_ok || p90_ok) {
                is_quad = 1;
                memcpy(best_c, c_q, sizeof(best_c));
                best_med = q_med;
                best_p90 = q_p90;
                best_inl = qi;
            }
        }
    }

    free(res_abs);
    free(inl_pts);

    memcpy(out_coef, best_c, sizeof(best_c));
    out_stats->is_quad = is_quad;
    out_stats->n_triplets = n_obs;
    out_stats->n_inliers = best_inl;
    out_stats->coverage_frac = cov;
    out_stats->kin_med_px = best_med;
    out_stats->kin_p90_px = best_p90;
    out_stats->plane_med_px = pl_med;
    out_stats->static_med_px = static_med;
    out_stats->max_parallax_px = max_par;
    return 0;
}

int write_pdf_from_jpeg_c(
    const wchar_t *pdf_path,
    const unsigned char *jpg_bytes,
    size_t jpg_len,
    int img_w,
    int img_h,
    const char *title_ascii
) {
    if (!pdf_path || !jpg_bytes || jpg_len == 0 || img_w <= 0 || img_h <= 0) return -1;
    FILE *fp = _wfopen(pdf_path, L"wb");
    if (!fp) return -2;

    /* Page sized nicely to landscape/portrait fitting 842 pt max edge with margin */
    double max_dim = 842.0;
    double margin = 28.0;
    double title_h = (title_ascii && title_ascii[0]) ? 24.0 : 0.0;
    double avail_w = max_dim - 2.0 * margin;
    double avail_h = max_dim - 2.0 * margin - title_h;
    double sc = fmin(avail_w / (double)img_w, avail_h / (double)img_h);
    double dw = img_w * sc;
    double dh = img_h * sc;
    double pw = dw + 2.0 * margin;
    double ph = dh + 2.0 * margin + title_h;

    char content[512];
    int clen = 0;
    clen += snprintf(content + clen, sizeof(content) - (size_t)clen,
        "q %.2f 0 0 %.2f %.2f %.2f cm /Im0 Do Q\n"
        "q 0.6 w 0.25 0.25 0.25 RG %.2f %.2f %.2f %.2f re S Q\n",
        dw, dh, margin, margin, margin, margin, dw, dh);
    if (title_h > 0.0) {
        char safe_title[180];
        size_t ti = 0;
        for (const char *p = title_ascii; *p && ti < sizeof(safe_title) - 2; ++p) {
            if (*p == '(' || *p == ')' || *p == '\\') {
                safe_title[ti++] = '\\';
            }
            safe_title[ti++] = (*p >= 32 && *p < 127) ? *p : ' ';
        }
        safe_title[ti] = '\0';
        clen += snprintf(content + clen, sizeof(content) - (size_t)clen,
            "BT /F1 11 Tf 0.1 0.1 0.1 rg %.2f %.2f Td (%s) Tj ET\n",
            margin, margin + dh + 8.0, safe_title);
    }

    long off[7] = {0};
    fprintf(fp, "%%PDF-1.4\n%%\xE2\xE3\xCF\xD3\n");

    off[1] = ftell(fp);
    fprintf(fp, "1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");

    off[2] = ftell(fp);
    fprintf(fp, "2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n");

    off[3] = ftell(fp);
    fprintf(fp,
        "3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 %.2f %.2f] "
        "/Resources << /XObject << /Im0 4 0 R >> /Font << /F1 6 0 R >> >> "
        "/Contents 5 0 R >>\nendobj\n", pw, ph);

    off[4] = ftell(fp);
    fprintf(fp,
        "4 0 obj\n<< /Type /XObject /Subtype /Image /Width %d /Height %d "
        "/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length %zu >>\nstream\n",
        img_w, img_h, jpg_len);
    fwrite(jpg_bytes, 1, jpg_len, fp);
    fprintf(fp, "\nendstream\nendobj\n");

    off[5] = ftell(fp);
    fprintf(fp, "5 0 obj\n<< /Length %d >>\nstream\n%s\nendstream\nendobj\n", clen, content);

    off[6] = ftell(fp);
    fprintf(fp, "6 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n");

    long xref_off = ftell(fp);
    fprintf(fp, "xref\n0 7\n0000000000 65535 f \n");
    for (int i = 1; i <= 6; ++i) {
        fprintf(fp, "%010ld 00000 n \n", off[i]);
    }
    fprintf(fp, "trailer\n<< /Size 7 /Root 1 0 R >>\nstartxref\n%ld\n%%%%EOF\n", xref_off);
    fclose(fp);
    return 0;
}
