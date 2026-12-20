import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

WORK_DIR = Path(__file__).resolve().parent
IMG_NAMES = [f"3_{i}.jpg" for i in range(1, 7)]
N_CAMS = len(IMG_NAMES)


def cv_imread(path: Path, flags=cv2.IMREAD_COLOR):
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, flags)
    if img is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    return img


def undistort_pts(pts, K, D):
    pts_arr = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
    out = cv2.undistortPoints(pts_arr, K, D, P=K)
    return out.reshape(-1, 2)


def project_points_radial(X_cam, f, cx, cy, k1, k2):
    """Project 3D points in camera frame (N, 3) to distorted pixel coords (N, 2)."""
    z = X_cam[:, 2]
    x = X_cam[:, 0] / z
    y = X_cam[:, 1] / z
    r2 = x * x + y * y
    radial = 1.0 + k1 * r2 + k2 * r2 * r2
    u = f * x * radial + cx
    v = f * y * radial + cy
    return np.stack([u, v], axis=1)


def extract_curved_line_ransac(points, axis="x", band_tol=14.0, n_iter=600, rng=None):
    """Fit a quadratic curve u = a*v^2 + b*v + c (axis='x') or v = a*u^2 + b*u + c (axis='y') via RANSAC."""
    if rng is None:
        rng = np.random.default_rng(42)
    if len(points) < 30:
        return np.empty((0, 2), dtype=np.float64)

    if axis == "x":
        indep, dep = points[:, 1], points[:, 0]
    else:
        indep, dep = points[:, 0], points[:, 1]

    # Normalize independent coordinate for numerical stability
    mean_i = np.mean(indep)
    std_i = np.std(indep) + 1e-9
    t = (indep - mean_i) / std_i

    best_inliers = None
    best_count = 0
    n = len(points)
    for _ in range(n_iter):
        idx = rng.choice(n, size=3, replace=False)
        ts = t[idx]
        if np.min(np.abs(np.diff(np.sort(ts)))) < 0.15:
            continue
        A = np.stack([ts * ts, ts, np.ones(3)], axis=1)
        try:
            coef = np.linalg.solve(A, dep[idx])
        except np.linalg.LinAlgError:
            continue
        # Reject absurdly curved fits
        if abs(coef[0]) > 180.0:
            continue
        pred = coef[0] * t * t + coef[1] * t + coef[2]
        inl = np.abs(pred - dep) < band_tol
        cnt = int(inl.sum())
        if cnt > best_count:
            best_count = cnt
            best_inliers = inl

    if best_inliers is None or best_count < 30:
        return np.empty((0, 2), dtype=np.float64)

    # Refit quadratic on inliers and tighten
    t_in, d_in = t[best_inliers], dep[best_inliers]
    A_in = np.stack([t_in * t_in, t_in, np.ones(len(t_in))], axis=1)
    coef, _, _, _ = np.linalg.lstsq(A_in, d_in, rcond=None)
    pred = coef[0] * t * t + coef[1] * t + coef[2]
    inl = np.abs(pred - dep) < min(band_tol, 8.0)

    # Bin along independent axis to get uniform weight across the whole bar length
    pts_in = points[inl]
    indep_in = indep[inl]
    dep_in = dep[inl]
    edges = np.linspace(indep_in.min(), indep_in.max(), 81)
    binned = []
    for k in range(len(edges) - 1):
        m = (indep_in >= edges[k]) & (indep_in < edges[k + 1])
        if m.sum() >= 3:
            med_i = float(np.median(indep_in[m]))
            med_d = float(np.median(dep_in[m]))
            binned.append([med_d, med_i] if axis == "x" else [med_i, med_d])
    return np.asarray(binned, dtype=np.float64)


def detect_plumb_lines(gray_img):
    """Detect the 3 main straight glass-tank bars in 3_1.jpg for plumb-line distortion calibration."""
    h, w = gray_img.shape
    blur = cv2.GaussianBlur(gray_img, (5, 5), 1.0)
    gx = cv2.Sobel(blur, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_64F, 0, 1, ksize=3)
    rng = np.random.default_rng(123)

    lines = {}

    # 1. Left black vertical frame bar (strong horizontal gradient on dark bar edges)
    sub_gx = np.abs(gx[260:2000, 180:650])
    # Pick strong vertical edges (x in 220..620)
    thresh_l = np.percentile(sub_gx, 98.5)
    ys, xs = np.where(sub_gx > max(thresh_l, 80.0))
    pts_l = np.stack([xs + 180.0, ys + 260.0], axis=1)
    # Keep the outer-left strong continuous bar (two edges per bar; RANSAC picks one straight edge)
    line_l = extract_curved_line_ransac(pts_l, axis="x", band_tol=12.0, n_iter=800, rng=rng)
    if len(line_l) >= 20:
        lines["left_bar"] = line_l

    # 2. Right black vertical frame bar
    sub_gx_r = np.abs(gx[250:2100, 3050:3600])
    thresh_r = np.percentile(sub_gx_r, 98.5)
    ys, xs = np.where(sub_gx_r > max(thresh_r, 80.0))
    pts_r = np.stack([xs + 3050.0, ys + 250.0], axis=1)
    line_r = extract_curved_line_ransac(pts_r, axis="x", band_tol=12.0, n_iter=800, rng=rng)
    if len(line_r) >= 20:
        lines["right_bar"] = line_r

    # 3. Bottom front glass horizontal rim (curved upward at ends -> barrel distortion)
    sub_gy_b = np.abs(gy[1900:2155, 580:3120])
    thresh_b = np.percentile(sub_gy_b, 98.0)
    ys, xs = np.where(sub_gy_b > max(thresh_b, 60.0))
    pts_b = np.stack([xs + 580.0, ys + 1900.0], axis=1)
    line_b = extract_curved_line_ransac(pts_b, axis="y", band_tol=14.0, n_iter=1000, rng=rng)
    if len(line_b) >= 20:
        lines["bottom_glass"] = line_b

    # 4. Top-right glass upper rim (straight edge from right bar going left-upward)
    sub_gy_tr = np.abs(gy[40:380, 2250:3160])
    thresh_tr = np.percentile(sub_gy_tr, 98.0)
    ys, xs = np.where(sub_gy_tr > max(thresh_tr, 55.0))
    pts_tr = np.stack([xs + 2250.0, ys + 40.0], axis=1)
    line_tr = extract_curved_line_ransac(pts_tr, axis="y", band_tol=10.0, n_iter=800, rng=rng)
    if len(line_tr) >= 20:
        lines["top_right_glass"] = line_tr

    return lines


def line_point_residuals(pts_2d):
    """Perpendicular signed distance of 2D points to their best-fit TLS straight line."""
    mean = np.mean(pts_2d, axis=0)
    centered = pts_2d - mean
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    normal = vt[1]  # unit normal to line
    return centered @ normal


def evaluate_plumb_lines(lines_dict, K, D):
    stats = {}
    for name, pts in lines_dict.items():
        u = undistort_pts(pts, K, D)
        d = line_point_residuals(u)
        stats[name] = {
            "n": int(len(pts)),
            "rms_px": float(np.sqrt(np.mean(d * d))),
            "max_px": float(np.max(np.abs(d))),
        }
    return stats


def calibrate_plumb_lines(lines_dict, w, h, f_init=2200.0):
    cx, cy = w / 2.0, h / 2.0

    def res_fn(params):
        k1, k2 = params
        K = np.array([[f_init, 0.0, cx], [0.0, f_init, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        D = np.array([k1, k2, 0.0, 0.0, 0.0], dtype=np.float64)
        rs = []
        for pts in lines_dict.values():
            u = undistort_pts(pts, K, D)
            rs.append(line_point_residuals(u))
        return np.concatenate(rs)

    K0 = np.array([[f_init, 0.0, cx], [0.0, f_init, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    D0 = np.zeros(5, dtype=np.float64)
    before = evaluate_plumb_lines(lines_dict, K0, D0)

    opt = least_squares(
        res_fn,
        x0=np.array([-0.10, 0.02], dtype=np.float64),
        bounds=([-0.6, -0.4], [0.2, 0.5]),
        loss="soft_l1",
        f_scale=1.5,
    )
    k1, k2 = float(opt.x[0]), float(opt.x[1])
    D_opt = np.array([k1, k2, 0.0, 0.0, 0.0], dtype=np.float64)
    after = evaluate_plumb_lines(lines_dict, K0, D_opt)
    return f_init, k1, k2, before, after


def compute_rootsift(des):
    if des is None or len(des) == 0:
        return None
    des = des.astype(np.float32)
    des /= (np.sum(np.abs(des), axis=1, keepdims=True) + 1e-7)
    return np.sqrt(des)


def estimate_coarse_shift(gray1, grayk):
    """Estimate rough bulk pixel shift (p1 - pk) using SIFT on non-timestamp area."""
    h, w = gray1.shape
    m = np.ones((h, w), dtype=np.uint8) * 255
    m[0:235, 0:1550] = 0
    sift = cv2.SIFT_create(4000)
    k1, d1 = sift.detectAndCompute(gray1, m)
    kk, dk = sift.detectAndCompute(grayk, m)
    bf = cv2.BFMatcher()
    raw = bf.knnMatch(dk, d1, k=2)
    good = [a for a, b in raw if a.distance < 0.72 * b.distance]
    p1 = np.float32([k1[a.trainIdx].pt for a in good])
    pk = np.float32([kk[a.queryIdx].pt for a in good])
    # Focus on background-like matches using histogram/median of shifts
    dp = p1 - pk
    # Simple RANSAC translation
    rng = np.random.default_rng(0)
    best_cnt = 0
    best_med = np.array([0.0, 0.0])
    for _ in range(300):
        c = dp[rng.integers(0, len(dp))]
        inl = np.linalg.norm(dp - c, axis=1) < 25.0
        cnt = int(inl.sum())
        if cnt > best_cnt:
            best_cnt = cnt
            best_med = np.median(dp[inl], axis=0)
    return float(best_med[0]), float(best_med[1])


def make_static_mask(h, w, dx_from_1=0.0, dy_from_1=0.0):
    """Create binary static mask excluding timestamp, entire landslide mound, and right glass reflection."""
    mask = np.ones((h, w), dtype=np.uint8) * 255
    # 1. Timestamp watermark (fixed in sensor coords)
    mask[0:235, 0:1560] = 0

    # 2. Landslide mound trapezoid in 3_1 shifted by (-dx, -dy) with generous safety margin
    # Stop at y=1965 so the static front bottom glass rim (BotGlass) stays available for BA!
    poly_1 = np.array(
        [
            [1140, 175],
            [2660, 175],
            [2730, 1965],
            [1060, 1965],
        ],
        dtype=np.float64,
    )
    poly_k = poly_1 - np.array([dx_from_1, dy_from_1])
    cv2.fillPoly(mask, [np.round(poly_k).astype(np.int32)], 0)

    # 3. Inner right-side glass reflection zone (reflected landslide moves with camera/slope)
    refl_1 = np.array(
        [
            [2660, 210],
            [3220, 210],
            [3160, 1280],
            [2700, 1280],
        ],
        dtype=np.float64,
    )
    refl_k = refl_1 - np.array([dx_from_1, dy_from_1])
    cv2.fillPoly(mask, [np.round(refl_k).astype(np.int32)], 0)

    # 4. Also mask out a small moving reflection on the left glass behind the soil edge
    lrefl_1 = np.array(
        [
            [980, 200],
            [1180, 200],
            [1140, 620],
            [940, 620],
        ],
        dtype=np.float64,
    )
    lrefl_k = lrefl_1 - np.array([dx_from_1, dy_from_1])
    cv2.fillPoly(mask, [np.round(lrefl_k).astype(np.int32)], 0)

    return mask


class UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        if x not in self.parent:
            self.parent[x] = x
            return x
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def triangulate_two_views(K, R1, t1, R2, t2, pt1, pt2):
    P1 = K @ np.hstack([R1, t1.reshape(3, 1)])
    P2 = K @ np.hstack([R2, t2.reshape(3, 1)])
    X4 = cv2.triangulatePoints(P1, P2, pt1.T, pt2.T)
    w = X4[3:4, :]
    valid = np.abs(w.ravel()) > 1e-9
    X = np.zeros((pt1.shape[0], 3), dtype=np.float64)
    X[valid] = (X4[:3, valid] / w[:, valid]).T
    return X, valid


def triangulate_multi_view(obs_list, Ks, Rs, ts):
    """Linear DLT triangulation of a single 3D point from >=2 observations [(cam_idx, u, v), ...]."""
    A = []
    for c, u, v in obs_list:
        P = Ks[c] @ np.hstack([Rs[c], ts[c].reshape(3, 1)])
        A.append(u * P[2, :] - P[0, :])
        A.append(v * P[2, :] - P[1, :])
    A = np.asarray(A, dtype=np.float64)
    _, _, vt = np.linalg.svd(A, full_matrices=False)
    X4 = vt[-1]
    if abs(X4[3]) < 1e-9:
        return None
    return X4[:3] / X4[3]


def triangulation_angle_deg(X, C1, C2):
    v1 = X - C1
    v2 = X - C2
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    if n1 < 1e-9 or n2 < 1e-9:
        return 0.0
    cos_a = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_a)))


def cam_center(R, t):
    return -R.T @ t.reshape(3)


def reproject_err_undist(X, R, t, K, uv_und):
    Xc = R @ X + t.reshape(3)
    if Xc[2] <= 1e-6:
        return 1e9
    p = K @ Xc
    p = p[:2] / p[2]
    return float(np.linalg.norm(p - uv_und))


def extract_grid_rootsift(gray, mask, nx=8, ny=5, per_cell=450):
    """Extract spatially balanced RootSIFT features across an nx x ny grid."""
    h, w = gray.shape
    sift = cv2.SIFT_create(nfeatures=per_cell * 2, contrastThreshold=0.01)
    kps, dess = [], []
    cw, ch = w // nx, h // ny
    for iy in range(ny):
        for ix in range(nx):
            x0, x1 = ix * cw, w if ix == nx - 1 else (ix + 1) * cw
            y0, y1 = iy * ch, h if iy == ny - 1 else (iy + 1) * ch
            m = mask[y0:y1, x0:x1]
            if m.mean() < 3.0:
                continue
            kp, des = sift.detectAndCompute(gray[y0:y1, x0:x1], m)
            if des is None or len(kp) == 0:
                continue
            order = np.argsort([-p.response for p in kp])[:per_cell]
            for idx in order:
                p = kp[idx]
                p.pt = (p.pt[0] + x0, p.pt[1] + y0)
                kps.append(p)
            dess.append(des[order])
    if not dess:
        return np.empty((0, 2), dtype=np.float64), np.empty((0, 128), dtype=np.float32)
    pts = np.float64([p.pt for p in kps])
    des_all = compute_rootsift(np.vstack(dess))
    return pts, des_all


def run_global_ba(obs_cam, obs_pt, obs_uv_raw, rvecs_init, ts_init, X_init, f_init, cx, cy, k1_init, k2_init, plumb_lines=None, plumb_weight=1.0, img_w=3840, img_h=2160):
    """
    Sparse Bundle Adjustment optimizing:
      - intrinsics: f, k1, k2 (3 params)
      - cam poses for cams 1..N-1 (cam 0 fixed at I, 0). To fix global scale, cam 1's tx (largest component) is fixed.
      - 3D landmarks X_init (M x 3)
    """
    n_cams = len(rvecs_init)
    n_pts = len(X_init)
    n_obs = len(obs_cam)

    # Choose which component of t_1 (camera index 1, i.e., 3_2) to fix for scale gauge
    scale_idx = int(np.argmax(np.abs(ts_init[1])))
    scale_val = float(ts_init[1][scale_idx])

    # Parameter layout:
    # [0..2]: f, k1, k2
    # [3..3+5-1]: cam 1 (rvec (3), free 2 comps of t)
    # [3+5 .. 3+5+6*(n_cams-2)-1]: cams 2..n_cams-1 (rvec (3), t (3))
    # [pose_end .. pose_end + 3*n_pts - 1]: 3D points
    free_t1 = [i for i in range(3) if i != scale_idx]

    def pack(f, k1, k2, rvecs, ts, Xs):
        p = [f, k1, k2]
        p.extend(rvecs[1].ravel())
        p.extend([ts[1][i] for i in free_t1])
        for c in range(2, n_cams):
            p.extend(rvecs[c].ravel())
            p.extend(ts[c].ravel())
        p.extend(Xs.ravel())
        return np.asarray(p, dtype=np.float64)

    def unpack(p):
        f, k1, k2 = p[0], p[1], p[2]
        rvecs = [np.zeros(3, dtype=np.float64)]
        ts = [np.zeros(3, dtype=np.float64)]
        rvecs.append(p[3:6].copy())
        t1 = np.zeros(3, dtype=np.float64)
        t1[scale_idx] = scale_val
        t1[free_t1[0]] = p[6]
        t1[free_t1[1]] = p[7]
        ts.append(t1)
        idx = 8
        for c in range(2, n_cams):
            rvecs.append(p[idx:idx + 3].copy())
            ts.append(p[idx + 3:idx + 6].copy())
            idx += 6
        Xs = p[idx:].reshape(n_pts, 3)
        return f, k1, k2, rvecs, ts, Xs

    pose_end = 8 + 6 * (n_cams - 2)
    x0 = pack(f_init, k1_init, k2_init, rvecs_init, ts_init, X_init)

    # Precompute parameter indices for each camera
    cam_param_indices = {0: []}
    cam_param_indices[1] = list(range(3, 8))
    idx = 8
    for c in range(2, n_cams):
        cam_param_indices[c] = list(range(idx, idx + 6))
        idx += 6

    plumb_list = list(plumb_lines.values()) if plumb_lines else []
    n_plumb_res = sum(len(pts) for pts in plumb_list)

    # Build sparse Jacobian pattern
    n_res = 2 * n_obs + n_plumb_res
    A = lil_matrix((n_res, len(x0)), dtype=int)
    # Intrinsics affect all obs
    A[:, 0:3] = 1
    for i in range(n_obs):
        r0 = 2 * i
        c = obs_cam[i]
        p_id = obs_pt[i]
        for ci in cam_param_indices[c]:
            A[r0:r0 + 2, ci] = 1
        px0 = pose_end + 3 * p_id
        A[r0:r0 + 2, px0:px0 + 3] = 1

    # Bounds
    lb = np.full(len(x0), -np.inf)
    ub = np.full(len(x0), np.inf)
    lb[0], ub[0] = 1400.0, 4000.0   # f
    lb[1], ub[1] = -0.35, 0.15      # k1
    lb[2], ub[2] = -0.30, 0.30      # k2

    obs_cam_np = np.asarray(obs_cam, dtype=np.int32)
    obs_pt_np = np.asarray(obs_pt, dtype=np.int32)
    obs_uv_np = np.asarray(obs_uv_raw, dtype=np.float64)

    # Spatially-balanced observation weights via 4x3 grid per camera
    w_obs = np.ones(n_obs, dtype=np.float64)
    gx_n, gy_n = 4, 3
    for c in range(n_cams):
        m = obs_cam_np == c
        if not np.any(m):
            continue
        uvc = obs_uv_np[m]
        bx = np.clip((uvc[:, 0] / img_w * gx_n).astype(int), 0, gx_n - 1)
        by = np.clip((uvc[:, 1] / img_h * gy_n).astype(int), 0, gy_n - 1)
        bid = by * gx_n + bx
        counts = np.bincount(bid, minlength=gx_n * gy_n)
        w_obs[m] = 1.0 / np.sqrt(np.maximum(counts[bid], 8.0))
    w_obs /= np.mean(w_obs)

    def residuals(p, weighted=True):
        f, k1, k2, rvecs, ts, Xs = unpack(p)
        Rs = [cv2.Rodrigues(rv)[0] for rv in rvecs]
        out = np.empty(n_res, dtype=np.float64)
        for c in range(n_cams):
            m = obs_cam_np == c
            if not np.any(m):
                continue
            Xc = (Xs[obs_pt_np[m]] @ Rs[c].T) + ts[c].reshape(1, 3)
            pred = project_points_radial(Xc, f, cx, cy, k1, k2)
            diff = pred - obs_uv_np[m]
            if weighted:
                diff = diff * w_obs[m, None]
            diff = diff.ravel()
            # Scatter back into out
            idxs = np.where(m)[0]
            out[2 * idxs] = diff[0::2]
            out[2 * idxs + 1] = diff[1::2]
        if n_plumb_res > 0:
            K_cur = np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
            D_cur = np.array([k1, k2, 0.0, 0.0, 0.0], dtype=np.float64)
            pos = 2 * n_obs
            for pts in plumb_list:
                u = undistort_pts(pts, K_cur, D_cur)
                rp = line_point_residuals(u) * plumb_weight
                out[pos:pos + len(rp)] = rp
                pos += len(rp)
        return out

    opt = least_squares(
        residuals,
        x0,
        jac_sparsity=A,
        bounds=(lb, ub),
        loss="huber",
        f_scale=1.0,
        x_scale="jac",
        max_nfev=300,
        verbose=0,
    )
    f_opt, k1_opt, k2_opt, rvecs_opt, ts_opt, Xs_opt = unpack(opt.x)
    # Report unweighted pixel reprojection errors!
    res_obs = residuals(opt.x, weighted=False)[:2 * n_obs].reshape(n_obs, 2)
    errs = np.linalg.norm(res_obs, axis=1)
    return f_opt, k1_opt, k2_opt, rvecs_opt, ts_opt, Xs_opt, errs, opt


def compute_epipolar_errors(F, p1, p2):
    """Symmetric point-to-epipolar-line distance in pixels."""
    p1h = np.hstack([p1, np.ones((len(p1), 1))])
    p2h = np.hstack([p2, np.ones((len(p2), 1))])
    l2 = (F @ p1h.T).T
    d2 = np.abs(np.sum(l2 * p2h, axis=1)) / (np.linalg.norm(l2[:, :2], axis=1) + 1e-12)
    l1 = (F.T @ p2h.T).T
    d1 = np.abs(np.sum(l1 * p1h, axis=1)) / (np.linalg.norm(l1[:, :2], axis=1) + 1e-12)
    return 0.5 * (d1 + d2), d2


def skew(v):
    return np.array(
        [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=np.float64
    )


def fit_slope_surface(gray1, gray2, K, D, R2, t2):
    """
    Recover the fixed 3D reference surface Z(x1, y1) in Camera-1 coordinates from 3_1 <-> 3_2
    using strictly horizontal disparity (immune to real vertical/downslope creep +3..+12 px).

    Models Z(x1, y1) = c0 + c1*x1 + c2*y1 + c3*x1^2 + c4*x1*y1 + c5*y1^2 (6 smooth parameters),
    initialized by IRLS on Z_x and refined minimizing ONLY the horizontal observed-pixel residual
    (p2_x - pred_raw_x) with Huber loss.
    Also fits a rigid 3-parameter plane for comparison logging.
    """
    h, w = gray1.shape
    f = float(K[0, 0])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    k1v, k2v = float(D[0]), float(D[1])
    K_inv = np.linalg.inv(K)
    t2v = t2.ravel()

    poly_slope_1 = np.array(
        [
            [1250, 225],
            [2580, 225],
            [2665, 2000],
            [1160, 2000],
        ],
        dtype=np.int32,
    )
    m1 = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(m1, [poly_slope_1], 255)
    poly_slope_2 = np.array(
        [
            [860, 200],
            [2360, 200],
            [2460, 2060],
            [780, 2060],
        ],
        dtype=np.int32,
    )
    m2 = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(m2, [poly_slope_2], 255)

    sift = cv2.SIFT_create(nfeatures=25000, contrastThreshold=0.02)
    k1, d1 = sift.detectAndCompute(gray1, m1)
    k2, d2 = sift.detectAndCompute(gray2, m2)
    d1, d2 = compute_rootsift(d1), compute_rootsift(d2)

    bf = cv2.BFMatcher(cv2.NORM_L2)
    raw_12 = bf.knnMatch(d1, d2, k=2)
    good_12 = {a.queryIdx: a.trainIdx for a, b in raw_12 if a.distance < 0.72 * b.distance}
    raw_21 = bf.knnMatch(d2, d1, k=2)
    good_21 = {a.queryIdx: a.trainIdx for a, b in raw_21 if a.distance < 0.72 * b.distance}
    mutual = [(i, j) for i, j in good_12.items() if good_21.get(j) == i]

    p1_raw = np.float64([k1[i].pt for i, _ in mutual])
    p2_raw = np.float64([k2[j].pt for _, j in mutual])
    u1 = undistort_pts(p1_raw, K, D)
    u2 = undistort_pts(p2_raw, K, D)

    x1 = (K_inv @ np.hstack([u1, np.ones((len(u1), 1))]).T).T
    x2 = (K_inv @ np.hstack([u2, np.ones((len(u2), 1))]).T).T
    Rx1 = (R2 @ x1.T).T

    # Exact horizontal-disparity triangulation (immune to vertical creep!)
    denom = x2[:, 0] * Rx1[:, 2] - Rx1[:, 0]
    safe = np.abs(denom) > 1e-6
    Z_x = np.full(len(u1), -1.0, dtype=np.float64)
    Z_x[safe] = (t2v[0] - x2[safe, 0] * t2v[2]) / denom[safe]
    X3 = x1 * Z_x[:, None]
    Xc2 = (R2 @ X3.T).T + t2v
    pr2 = (K @ Xc2.T).T
    pr2 = pr2[:, :2] / pr2[:, 2:3]
    dv_raw = u2[:, 1] - pr2[:, 1]

    # Retain intact + crept slope points while rejecting gross SIFT mismatches
    ok = safe & (Z_x > 2.0) & (Z_x < 40.0) & (np.abs(dv_raw) < 30.0)
    X_s = X3[ok]
    x1_e = x1[ok]
    p1_e, p2_e = p1_raw[ok], p2_raw[ok]
    Z_e = Z_x[ok]

    print("\n=== Slope 3D Reference Surface via Horizontal Disparity Z_x (3_1 <-> 3_2) ===")
    print(f"Mutual slope matches: {len(mutual)} -> valid Z_x & |dv|<30px: {len(X_s)} (Z med={np.median(Z_e):.3f}, IQR={np.percentile(Z_e,75)-np.percentile(Z_e,25):.3f})")

    def proj_from_Z(Z_vals):
        Xp = x1_e * Z_vals[:, None]
        Xc = (R2 @ Xp.T).T + t2v
        return project_points_radial(Xc, f, cx, cy, k1v, k2v)

    # 1. Rigid 3-parameter plane fit (IRLS) purely for comparison logging
    Ap = np.column_stack([X_s[:, 0], X_s[:, 1], np.ones(len(X_s))])
    cp, _, _, _ = np.linalg.lstsq(Ap, X_s[:, 2], rcond=None)
    in_p = np.abs(X_s[:, 2] - Ap @ cp) < 0.08 * np.median(Z_e)
    for _ in range(5):
        if in_p.sum() < 10:
            break
        cp, _, _, _ = np.linalg.lstsq(Ap[in_p], X_s[in_p, 2], rcond=None)
        in_p = np.abs(X_s[:, 2] - Ap @ cp) < 0.08 * np.median(Z_e)
    n_plane = np.array([-cp[0], -cp[1], 1.0], dtype=np.float64)
    n_norm = np.linalg.norm(n_plane)
    n_plane /= n_norm
    d_plane = float(cp[2] / n_norm)
    Z_plane = d_plane / (x1_e @ n_plane)
    pr_plane = proj_from_Z(Z_plane)
    du_plane = p2_e[:, 0] - pr_plane[:, 0]
    tilt_deg = float(np.degrees(np.arccos(np.clip(abs(n_plane[2]), 0.0, 1.0))))
    print(f"[Compare] Rigid 3-param plane: n=({n_plane[0]:+.4f},{n_plane[1]:+.4f},{n_plane[2]:+.4f}), d={d_plane:.4f}, tilt={tilt_deg:.2f} deg, |du|_med={np.median(np.abs(du_plane)):.3f} px, p90={np.percentile(np.abs(du_plane),90):.3f} px")

    # 2. Smooth 6-parameter quadratic 3D reference surface Z(x1, y1)
    nx, ny = x1_e[:, 0], x1_e[:, 1]
    Aq = np.column_stack([np.ones(len(nx)), nx, ny, nx * nx, nx * ny, ny * ny])
    c_init, _, _, _ = np.linalg.lstsq(Aq, Z_e, rcond=None)
    in_q = np.abs(Z_e - Aq @ c_init) < 0.05 * np.median(Z_e)
    for _ in range(5):
        if in_q.sum() < 20:
            break
        c_init, _, _, _ = np.linalg.lstsq(Aq[in_q], Z_e[in_q], rcond=None)
        in_q = np.abs(Z_e - Aq @ c_init) < 0.05 * np.median(Z_e)
    print(f"IRLS Quadratic Z(x1,y1) init: coef={np.round(c_init, 4)}, inliers={int(in_q.sum())}/{len(Z_e)}")

    # Refine 6 coefficients minimizing ONLY observed horizontal residual (p2_x - pred_raw_x)!
    Aq_in = Aq[in_q]
    x1_in = x1_e[in_q]
    p2_x_in = p2_e[in_q, 0]

    def quad_res_x(c):
        Zv = Aq_in @ c
        Xp = x1_in * Zv[:, None]
        Xc = (R2 @ Xp.T).T + t2v
        pr = project_points_radial(Xc, f, cx, cy, k1v, k2v)
        return p2_x_in - pr[:, 0]

    opt = least_squares(quad_res_x, c_init, loss="huber", f_scale=1.0, max_nfev=200)
    c_opt = opt.x
    Z_quad = Aq @ c_opt
    pr_quad = proj_from_Z(Z_quad)
    du_all = p2_e[:, 0] - pr_quad[:, 0]    # horizontal alignment error (should be ~0)
    dv_all = p2_e[:, 1] - pr_quad[:, 1]    # real vertical/downslope creep (+ = downward)
    abs_du = np.abs(du_all)

    print(f"Refined Quadratic Z(x1,y1) (ok={opt.success}): coef={np.round(c_opt, 4)}")
    print(
        f"Horizontal error |du| on ALL valid slope (n={len(abs_du)}): "
        f"med={np.median(abs_du):.3f}, p90={np.percentile(abs_du, 90):.3f}, p95={np.percentile(abs_du, 95):.3f}, bias={np.median(du_all):+.3f}"
    )
    print(
        f"Horizontal error |du| on IRLS inliers (n={int(in_q.sum())}): "
        f"med={np.median(abs_du[in_q]):.3f}, rmse={np.sqrt(np.mean(du_all[in_q]**2)):.3f}, p95={np.percentile(abs_du[in_q], 95):.3f}"
    )
    print(f"Measured vertical creep dv (3_1 -> 3_2) on slope: med={np.median(dv_all):+.2f} px (p10={np.percentile(dv_all,10):+.2f}, p90={np.percentile(dv_all,90):+.2f})")

    zone_stats = {}
    for zname, y0, y1 in [("Slope_top", 225, 850), ("Slope_mid", 850, 1450), ("Slope_bot", 1450, 2000)]:
        zm = (p1_e[:, 1] >= y0) & (p1_e[:, 1] < y1)
        if zm.sum() > 0:
            mL = zm & (p1_e[:, 0] < 1700)
            mC = zm & (p1_e[:, 0] >= 1700) & (p1_e[:, 0] < 2150)
            mR = zm & (p1_e[:, 0] >= 2150)
            s = {
                "n": int(zm.sum()),
                "du_med_signed": float(np.median(du_all[zm])),
                "du_med_abs": float(np.median(abs_du[zm])),
                "du_rmse": float(np.sqrt(np.mean(du_all[zm] ** 2))),
                "du_L": float(np.median(du_all[mL])) if mL.sum() else None,
                "du_C": float(np.median(du_all[mC])) if mC.sum() else None,
                "du_R": float(np.median(du_all[mR])) if mR.sum() else None,
                "dv_creep_med": float(np.median(dv_all[zm])),
                "dv_creep_iqr": float(np.percentile(dv_all[zm], 75) - np.percentile(dv_all[zm], 25)),
                "Z_med": float(np.median(Z_e[zm])),
            }
            zone_stats[zname] = s
            print(
                f"  {zname:9s}: n={s['n']:4d} Z={s['Z_med']:.3f} | du_med={s['du_med_signed']:+.3f} |du|_med={s['du_med_abs']:.3f} "
                f"(L={s['du_L']:+.2f}, C={s['du_C']:+.2f}, R={s['du_R']:+.2f}) | dv_creep={s['dv_creep_med']:+.2f} (iqr={s['dv_creep_iqr']:.2f})"
            )

    return {
        "quad_coef": c_opt,
        "n": n_plane,
        "d": d_plane,
        "tilt_deg": tilt_deg,
        "plane_du_all_med_abs_px": float(np.median(np.abs(du_plane))),
        "plane_du_all_p90_px": float(np.percentile(np.abs(du_plane), 90)),
        "n_mutual": int(len(mutual)),
        "n_valid_zx": int(len(X_s)),
        "n_quad_inliers": int(in_q.sum()),
        "du_all_med_abs_px": float(np.median(abs_du)),
        "du_all_bias_px": float(np.median(du_all)),
        "du_all_p90_px": float(np.percentile(abs_du, 90)),
        "du_all_p95_px": float(np.percentile(abs_du, 95)),
        "du_inl_med_abs_px": float(np.median(abs_du[in_q])),
        "du_inl_rmse_px": float(np.sqrt(np.mean(du_all[in_q] ** 2))),
        "dv_creep_med_px": float(np.median(dv_all)),
        "zones": zone_stats,
        "slope_p1_all": p1_raw,
        "slope_p2_all": p2_raw,
        "slope_X3d": X_s,
        "slope_quad_inl": in_q,
        "slope_p1_e": p1_e,
        "slope_p2_e": p2_e,
    }


def main():
    print("Loading images...")
    grays = [cv_imread(WORK_DIR / name, cv2.IMREAD_GRAYSCALE) for name in IMG_NAMES]
    h, w = grays[0].shape
    cx, cy = w / 2.0, h / 2.0
    print(f"Image size: {w} x {h}")

    # Step 1: Initialize intrinsics cleanly (sweep k1 on 3_1 <-> 3_2 static F-inliers)
    # Note: the camera already has near-rectilinear output; raw edge-based plumb-line fitting
    # can be fooled by crossing tripod legs or tank bowing at the bottom acrylic rim.
    print("\n=== Stage 1: Intrinsic Distortion Init (Multi-View Static Check) ===")
    plumb_lines = detect_plumb_lines(grays[0])
    f_init = 2200.0
    k1_init, k2_init = -0.09, 0.005
    # Quick diagnostic plumb-line stats at init
    K_init = np.array([[f_init, 0.0, cx], [0.0, f_init, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    D_init = np.array([k1_init, k2_init, 0.0, 0.0, 0.0], dtype=np.float64)
    pl_before = evaluate_plumb_lines(plumb_lines, K_init, np.zeros(5, dtype=np.float64))
    pl_after = evaluate_plumb_lines(plumb_lines, K_init, D_init)
    print(f"Init intrinsics: f={f_init:.1f}, k1={k1_init:+.5f}, k2={k2_init:+.5f} (refined freely in global BA)")
    for name in plumb_lines:
        b, a = pl_before[name], pl_after[name]
        print(f"  [diag] {name:16s} (n={b['n']:2d}): raw rms={b['rms_px']:.2f} -> init rms={a['rms_px']:.2f}")

    # Step 2: Static masks + coarse shifts
    print("\n=== Stage 2: Static Masks & Dense RootSIFT Extraction ===")
    shifts = [(0.0, 0.0)]
    for k in range(1, N_CAMS):
        dx, dy = estimate_coarse_shift(grays[0], grays[k])
        shifts.append((dx, dy))
        print(f"  {IMG_NAMES[k]} coarse shift from 3_1: dx={dx:+.1f}, dy={dy:+.1f}")

    kpts_raw = []
    des_list = []
    kpts_und = []
    static_masks = []
    for k in range(N_CAMS):
        mask = make_static_mask(h, w, shifts[k][0], shifts[k][1])
        static_masks.append(mask)
        pts, des = extract_grid_rootsift(grays[k], mask, nx=8, ny=5, per_cell=450)
        pts_u = undistort_pts(pts, K_init, D_init)
        kpts_raw.append(pts)
        kpts_und.append(pts_u)
        des_list.append(des)
        print(f"  {IMG_NAMES[k]}: {len(pts)} grid-balanced static RootSIFT features (mask area {100.0 * (mask > 0).mean():.1f}%)")

    # Step 3: All-pairs exhaustive matching & geometric verification
    print("\n=== Stage 3: All-Pairs Static Matching (15 pairs) ===")
    bf = cv2.BFMatcher(cv2.NORM_L2)
    pair_matches = {}
    uf = UnionFind()
    for i in range(N_CAMS):
        for j in range(i + 1, N_CAMS):
            raw_ij = bf.knnMatch(des_list[i], des_list[j], k=2)
            good_ij = {a.queryIdx: a.trainIdx for a, b in raw_ij if a.distance < 0.75 * b.distance}
            raw_ji = bf.knnMatch(des_list[j], des_list[i], k=2)
            good_ji = {a.queryIdx: a.trainIdx for a, b in raw_ji if a.distance < 0.75 * b.distance}
            mutual = [(a, b) for a, b in good_ij.items() if good_ji.get(b) == a]
            if len(mutual) < 20:
                print(f"  Pair ({i+1},{j+1}): mutual={len(mutual)} (skipped)")
                continue
            ui = kpts_und[i][[a for a, _ in mutual]]
            uj = kpts_und[j][[b for _, b in mutual]]
            F, inl = cv2.findFundamentalMat(ui, uj, cv2.USAC_MAGSAC, 2.0, 0.999, 5000)
            if inl is None:
                continue
            inl = inl.ravel().astype(bool)
            verified = [mutual[t] for t in range(len(mutual)) if inl[t]]
            pair_matches[(i, j)] = verified
            for a, b in verified:
                uf.union((i, a), (j, b))
            print(f"  Pair ({i+1},{j+1}): mutual={len(mutual):4d} -> F_inliers={len(verified):4d}")

    # Build tracks with no duplicate camera collision
    raw_tracks = {}
    for node in list(uf.parent.keys()):
        r = uf.find(node)
        raw_tracks.setdefault(r, []).append(node)

    tracks = []
    discarded_dup = 0
    for nodes in raw_tracks.values():
        cams_seen = set()
        dup = False
        for c, _ in nodes:
            if c in cams_seen:
                dup = True
                break
            cams_seen.add(c)
        if dup:
            discarded_dup += 1
            continue
        if len(nodes) >= 2:
            tracks.append(dict(nodes))  # {cam_idx: kp_idx}

    len_hist = {}
    for tr in tracks:
        len_hist[len(tr)] = len_hist.get(len(tr), 0) + 1
    print(f"Built {len(tracks)} clean static tracks (discarded {discarded_dup} duplicate-cam tracks). Length hist: {sorted(len_hist.items())}")

    # Step 4: Incremental SfM initialization (cam 0 = I, 0)
    print("\n=== Stage 4: Incremental Static 3D SfM Init ===")
    Rs = [None] * N_CAMS
    ts = [None] * N_CAMS
    Rs[0] = np.eye(3, dtype=np.float64)
    ts[0] = np.zeros(3, dtype=np.float64)

    # Init cam 1 (3_2) from pair (0, 1)
    m01 = pair_matches[(0, 1)]
    u0 = kpts_und[0][[a for a, _ in m01]]
    u1 = kpts_und[1][[b for _, b in m01]]
    E01, inl_e = cv2.findEssentialMat(u0, u1, K_init, cv2.USAC_MAGSAC, 0.999, 1.5)
    n_pose, R1, t1, mask_p = cv2.recoverPose(E01, u0, u1, K_init, mask=inl_e)
    Rs[1] = R1
    ts[1] = t1.ravel()
    rvec1 = cv2.Rodrigues(R1)[0].ravel()
    print(f"  Registered 3_2 (cam 1): pose_inliers={n_pose}, rvec_deg={np.degrees(rvec1)}, t={ts[1]}")

    # Track -> 3D point dictionary
    track_X = {}
    registered = {0, 1}
    Ks_init = [K_init] * N_CAMS

    def triangulate_tracks():
        added = 0
        for tid, tr in enumerate(tracks):
            if tid in track_X:
                continue
            obs = [(c, kpts_und[c][kp_i][0], kpts_und[c][kp_i][1]) for c, kp_i in tr.items() if c in registered]
            if len(obs) < 2:
                continue
            X = triangulate_multi_view(obs, Ks_init, Rs, ts)
            if X is None or not np.all(np.isfinite(X)):
                continue
            # Check positive depth & reprojection error across all observing registered cams
            ok = True
            for c, u, v in obs:
                Xc = Rs[c] @ X + ts[c]
                if Xc[2] <= 0.3 or Xc[2] > 60.0:
                    ok = False
                    break
                if reproject_err_undist(X, Rs[c], ts[c], K_init, np.array([u, v])) > 3.5:
                    ok = False
                    break
            if not ok:
                continue
            # Check maximum pairwise triangulation angle
            centers = [cam_center(Rs[c], ts[c]) for c, _, _ in obs]
            max_ang = 0.0
            for a in range(len(centers)):
                for b in range(a + 1, len(centers)):
                    ang = triangulation_angle_deg(X, centers[a], centers[b])
                    if ang > max_ang:
                        max_ang = ang
            if max_ang < 0.8:
                continue
            track_X[tid] = X
            added += 1
        return added

    added01 = triangulate_tracks()
    print(f"  Initial triangulated 3D static points from (3_1, 3_2): {added01}")

    for c in range(2, N_CAMS):
        pts3d = []
        pts2d = []
        for tid, X in track_X.items():
            if c in tracks[tid]:
                pts3d.append(X)
                pts2d.append(kpts_und[c][tracks[tid][c]])
        pts3d = np.asarray(pts3d, dtype=np.float64)
        pts2d = np.asarray(pts2d, dtype=np.float64)
        ok, rvec, tvec, inl = cv2.solvePnPRansac(
            pts3d, pts2d, K_init, None,
            iterationsCount=2000, reprojectionError=4.0, confidence=0.999,
            flags=cv2.SOLVEPNP_EPNP,
        )
        if not ok or inl is None or len(inl) < 15:
            raise RuntimeError(f"Failed to register camera {IMG_NAMES[c]} via PnP (corr={len(pts3d)})")
        inl_idx = inl.ravel()
        rvec, tvec = cv2.solvePnP(
            pts3d[inl_idx], pts2d[inl_idx], K_init, None,
            rvec=rvec, tvec=tvec, useExtrinsicGuess=True,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )[1:3]
        Rs[c] = cv2.Rodrigues(rvec)[0]
        ts[c] = tvec.ravel()
        registered.add(c)
        added = triangulate_tracks()
        print(f"  Registered {IMG_NAMES[c]} (cam {c}): PnP inl={len(inl_idx)}/{len(pts3d)}, new 3D pts={added}, rvec_deg={np.degrees(rvec.ravel())}, t={ts[c]}")

    # Step 5: Global Bundle Adjustment (2-stage with outlier pruning)
    print("\n=== Stage 5: Global Static Bundle Adjustment ===")
    obs_cam, obs_pt, obs_uv_raw = [], [], []
    tids = sorted(track_X.keys())
    X_init = np.asarray([track_X[tid] for tid in tids], dtype=np.float64)
    for pt_id, tid in enumerate(tids):
        for c, kp_i in tracks[tid].items():
            obs_cam.append(c)
            obs_pt.append(pt_id)
            obs_uv_raw.append(kpts_raw[c][kp_i])

    rvecs_init = [cv2.Rodrigues(Rs[c])[0].ravel() for c in range(N_CAMS)]
    print(f"BA Stage 1: {N_CAMS} cams, {len(X_init)} 3D static points, {len(obs_cam)} observations")
    f1, k1_1, k2_1, rvecs1, ts1, Xs1, errs1, opt1 = run_global_ba(
        obs_cam, obs_pt, obs_uv_raw, rvecs_init, ts, X_init, f_init, cx, cy, k1_init, k2_init,
        plumb_lines=None, plumb_weight=0.0, img_w=w, img_h=h,
    )
    print(f"  Stage 1 done (ok={opt1.success}, nfev={opt1.nfev}): f={f1:.2f}, k1={k1_1:+.5f}, k2={k2_1:+.5f}, med={np.median(errs1):.3f} px, rmse={np.sqrt(np.mean(errs1**2)):.3f} px")

    # Prune observations with error > 3.5 px and keep points with >= 2 surviving observations
    keep_obs = errs1 < 3.5
    pt_counts = np.zeros(len(Xs1), dtype=np.int32)
    for i, ok in enumerate(keep_obs):
        if ok:
            pt_counts[obs_pt[i]] += 1
    valid_pts = np.where(pt_counts >= 2)[0]
    remap_pt = {int(old): new for new, old in enumerate(valid_pts)}
    obs_cam2, obs_pt2, obs_uv2 = [], [], []
    for i, ok in enumerate(keep_obs):
        if ok and obs_pt[i] in remap_pt:
            obs_cam2.append(obs_cam[i])
            obs_pt2.append(remap_pt[obs_pt[i]])
            obs_uv2.append(obs_uv_raw[i])
    Xs_in2 = Xs1[valid_pts]

    print(f"BA Stage 2 (after pruning >3.5 px): {len(Xs_in2)} 3D static points, {len(obs_cam2)} observations")
    f_opt, k1_opt, k2_opt, rvecs_opt, ts_opt, Xs_opt, errs_opt, opt2 = run_global_ba(
        obs_cam2, obs_pt2, obs_uv2, rvecs1, ts1, Xs_in2, f1, cx, cy, k1_1, k2_1,
        plumb_lines=None, plumb_weight=0.0, img_w=w, img_h=h,
    )
    Rs_opt = [cv2.Rodrigues(rv)[0] for rv in rvecs_opt]
    K_opt = np.array([[f_opt, 0.0, cx], [0.0, f_opt, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    D_opt = np.array([k1_opt, k2_opt, 0.0, 0.0, 0.0], dtype=np.float64)

    print(f"  Stage 2 done (ok={opt2.success}, nfev={opt2.nfev}): f={f_opt:.2f}, k1={k1_opt:+.5f}, k2={k2_opt:+.5f}")
    pl_final = evaluate_plumb_lines(plumb_lines, K_opt, D_opt)
    print("  Final plumb-line straightness:")
    for name, s in pl_final.items():
        print(f"    {name:16s}: rms={s['rms_px']:.3f} px, max={s['max_px']:.3f} px")

    obs_cam2_np = np.asarray(obs_cam2, dtype=np.int32)
    obs_uv2_print = np.asarray(obs_uv2, dtype=np.float64)
    cam_stats = {}
    print("  Per-camera static BA reprojection error (px) & spatial coverage:")
    for c in range(N_CAMS):
        m = obs_cam2_np == c
        e = errs_opt[m]
        uvc = obs_uv2_print[m]
        dx_s, dy_s = shifts[c]
        uvc_1 = uvc + np.array([dx_s, dy_s])
        lt = int(((uvc_1[:, 0] < 1100) & (uvc_1[:, 1] >= 235) & (uvc_1[:, 1] < 1000)).sum())
        lb = int(((uvc_1[:, 0] < 1100) & (uvc_1[:, 1] >= 1000)).sum())
        tp = int((uvc_1[:, 1] < 235).sum())
        rt = int(((uvc_1[:, 0] > 2660) & (uvc_1[:, 1] >= 235) & (uvc_1[:, 1] < 1000)).sum())
        rb = int(((uvc_1[:, 0] > 2660) & (uvc_1[:, 1] >= 1000)).sum())
        bg = int(((uvc_1[:, 0] >= 1100) & (uvc_1[:, 0] <= 2660) & (uvc_1[:, 1] >= 1965)).sum())
        st = {
            "n_obs": int(m.sum()),
            "median_px": float(np.median(e)),
            "rmse_px": float(np.sqrt(np.mean(e ** 2))),
            "p95_px": float(np.percentile(e, 95)),
            "rvec_deg": [float(x) for x in np.degrees(rvecs_opt[c])],
            "t": [float(x) for x in ts_opt[c]],
            "spatial": {"Lt": lt, "Lb": lb, "Top": tp, "Rt": rt, "Rb": rb, "BotG": bg},
        }
        cam_stats[IMG_NAMES[c]] = st
        print(
            f"    {IMG_NAMES[c]}: n={st['n_obs']:4d} (Lt={lt:3d},Lb={lb:3d},Top={tp:3d},Rt={rt:3d},Rb={rb:3d},BotG={bg:3d}) "
            f"med={st['median_px']:.3f} rmse={st['rmse_px']:.3f} | "
            f"R_deg=({st['rvec_deg'][0]:+5.2f},{st['rvec_deg'][1]:+5.2f},{st['rvec_deg'][2]:+5.2f}) "
            f"t=({st['t'][0]:+6.3f},{st['t'][1]:+6.3f},{st['t'][2]:+6.3f})"
        )

    # Check static 3D point cloud depth range
    print(f"  Static 3D points Z range: p5={np.percentile(Xs_opt[:,2], 5):.2f}, med={np.median(Xs_opt[:,2]):.2f}, p95={np.percentile(Xs_opt[:,2], 95):.2f}")

    # Step 6: Recover fixed 3D reference slope surface from 3_1 <-> 3_2 under frozen static poses
    slope_res = fit_slope_surface(grays[0], grays[1], K_opt, D_opt, Rs_opt[1], ts_opt[1])

    # Cross-check: distance of static soil-adjacent points (bottom glass edge / tank rim) to plane
    n_s, d_s = slope_res["n"], slope_res["d"]
    q_coef = slope_res["quad_coef"]
    obs_uv2_np = np.asarray(obs_uv2, dtype=np.float64)
    cam0_m = obs_cam2_np == 0
    cam0_pts_id = np.asarray(obs_pt2, dtype=np.int32)[cam0_m]
    cam0_uv = obs_uv2_np[cam0_m]
    # Look at static points near the bottom-left and bottom-right of the tank
    static_X_cam0 = Xs_opt[cam0_pts_id]
    plane_dist = static_X_cam0 @ n_s - d_s
    # Note: floor/glass frame points far from slope will have nonzero distance (showing parallax!)
    l_bar = (cam0_uv[:, 0] < 900) & (cam0_uv[:, 1] > 1000)
    r_bar = (cam0_uv[:, 0] > 2800) & (cam0_uv[:, 1] > 1000)
    top_wall = cam0_uv[:, 1] < 220
    print("\n=== Depth-to-Slope-Plane Check (Static Background Zones) ===")
    for zname, m in [("Left_low", l_bar), ("Right_low", r_bar), ("Top_wall", top_wall)]:
        if m.sum() > 0:
            print(f"  {zname:10s}: n={int(m.sum()):3d} med_dist={np.median(plane_dist[m]):+.3f} (iqr={np.percentile(plane_dist[m],75)-np.percentile(plane_dist[m],25):.3f}) med_Z={np.median(static_X_cam0[m,2]):.2f}")

    # Step 7: Save calibration outputs
    npz_path = WORK_DIR / "calibration_sfm.npz"
    np.savez(
        str(npz_path),
        img_names=np.array(IMG_NAMES),
        width=w,
        height=h,
        K=K_opt,
        D=D_opt,
        f=f_opt,
        k1=k1_opt,
        k2=k2_opt,
        Rs=np.asarray(Rs_opt, dtype=np.float64),
        ts=np.asarray(ts_opt, dtype=np.float64),
        rvecs=np.asarray(rvecs_opt, dtype=np.float64),
        slope_n=n_s,
        slope_d=d_s,
        slope_quad_coef=q_coef,
        static_X=Xs_opt,
        slope_X3d=slope_res["slope_X3d"],
        slope_quad_inl=slope_res["slope_quad_inl"],
        slope_p1_e=slope_res["slope_p1_e"],
        slope_p2_e=slope_res["slope_p2_e"],
        obs_cam=obs_cam2_np,
        obs_pt=np.asarray(obs_pt2, dtype=np.int32),
        obs_uv=obs_uv2_np,
        obs_errs=errs_opt,
    )

    summary = {
        "image_size": [w, h],
        "intrinsics_init": {"f": f_init, "cx": cx, "cy": cy, "k1": k1_init, "k2": k2_init},
        "intrinsics_opt": {"f": f_opt, "cx": cx, "cy": cy, "k1": k1_opt, "k2": k2_opt},
        "plumb_lines_before": pl_before,
        "plumb_lines_after_init": pl_after,
        "plumb_lines_after_ba": pl_final,
        "static_ba": {
            "n_points_3d": int(len(Xs_opt)),
            "n_obs": int(len(obs_cam2)),
            "all_median_px": float(np.median(errs_opt)),
            "all_rmse_px": float(np.sqrt(np.mean(errs_opt ** 2))),
            "all_p95_px": float(np.percentile(errs_opt, 95)),
            "per_camera": cam_stats,
        },
        "slope_surface": {
            "model": "quadratic_Z_x1_y1",
            "quad_coef": [float(x) for x in q_coef],
            "compare_rigid_plane": {
                "normal": [float(x) for x in n_s],
                "d": float(d_s),
                "tilt_deg": slope_res["tilt_deg"],
                "du_all_med_abs_px": slope_res["plane_du_all_med_abs_px"],
                "du_all_p90_px": slope_res["plane_du_all_p90_px"],
            },
            "n_mutual": slope_res["n_mutual"],
            "n_valid_zx": slope_res["n_valid_zx"],
            "n_quad_inliers": slope_res["n_quad_inliers"],
            "du_all_med_abs_px": slope_res["du_all_med_abs_px"],
            "du_all_bias_px": slope_res["du_all_bias_px"],
            "du_all_p90_px": slope_res["du_all_p90_px"],
            "du_all_p95_px": slope_res["du_all_p95_px"],
            "du_inl_med_abs_px": slope_res["du_inl_med_abs_px"],
            "du_inl_rmse_px": slope_res["du_inl_rmse_px"],
            "dv_creep_med_px": slope_res["dv_creep_med_px"],
            "zones": slope_res["zones"],
        },
    }
    json_path = WORK_DIR / "calibration_summary.json"
    with open(json_path, "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2, ensure_ascii=False)
    print(f"\nSaved {npz_path} and {json_path}")


if __name__ == "__main__":
    main()
