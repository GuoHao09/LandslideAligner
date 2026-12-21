"""Pure image-only multi-epoch camera calibration and KG-IDR reference surface recovery.

Stage 1 uses strictly static pixels (zero pixels from subject_polygon):
  - Subject-excluded affine coarse alignment & dilated exclusion masks
  - Scale-aware grid-balanced RootSIFT & quick k1 epipolar pre-check
  - 3-way geometric regime selection:
      1. pure_rotation (depth-free exact rotation homography)
      2. planar_static_homography (exact on coplanar static background)
      3. 3D Static SfM (globally optimal seed pair, world re-anchored to ref 0)
         + 3-stage robust regularized global Bundle Adjustment

Stage 2 recovers the reference inverse-depth surface rho(x, y) = 1 / Z(x, y):
  - Tier A: KG-IDR (Multi-epoch kinematic-geometric separation via 2-level
    coarse-to-fine FB-ZNCC triplet tracking & exact ray-surface matched-filter LM)
  - Tier B: Pure-static boundary inverse-depth plane fallback (when N=2 or no
    chronological kinematic jump >= 8 px exists)
"""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import least_squares

Box = Tuple[int, int, int, int]
Point = Tuple[int, int]
Polygon = List[Point]


# ---------------------------------------------------------------------------
# EXIF & timestamp helpers
# ---------------------------------------------------------------------------

def read_exif_focal_px(path: str | Path, width: int) -> Optional[float]:
    """Estimate focal length in pixels from EXIF FocalLengthIn35mmFilm if valid."""
    try:
        with Image.open(path) as im:
            exif = im.getexif()
            if not exif:
                return None
            f35 = exif.get(41989)
            if f35 is None:
                exif_ifd = exif.get_ifd(0x8769)
                if exif_ifd:
                    f35 = exif_ifd.get(41989)
            if f35 is None:
                return None
            val = float(f35)
            if 10.0 <= val <= 300.0 and np.isfinite(val):
                return float(width) * val / 36.0
    except Exception:
        return None
    return None


def _parse_single_timestamp(path: str | Path) -> Optional[float]:
    stem = Path(path).stem
    patterns = (
        r"(20\d{2})(\d{2})(\d{2})[_-]?(\d{2})(\d{2})(\d{2})",
        r"(20\d{2})[-_](\d{2})[-_](\d{2})[_ T-](\d{2})[-_:](\d{2})[-_:](\d{2})",
    )
    for pat in patterns:
        m = re.search(pat, stem)
        if m:
            try:
                vals = [int(g) for g in m.groups()]
                dt = datetime(*vals)
                return (dt - datetime(2000, 1, 1)).total_seconds()
            except ValueError:
                pass
    try:
        with Image.open(path) as im:
            exif = im.getexif()
            if exif:
                exif_ifd = exif.get_ifd(0x8769)
                raw = (exif_ifd.get(36867) if exif_ifd else None) or exif.get(306)
                if isinstance(raw, str):
                    dt = datetime.strptime(raw.strip()[:19], "%Y:%m:%d %H:%M:%S")
                    return (dt - datetime(2000, 1, 1)).total_seconds()
    except Exception:
        pass
    return None


def extract_epoch_timestamps(paths: Sequence[str | Path]) -> Tuple[np.ndarray, str]:
    """Return normalized chronological timestamps tau in original input order."""
    parsed: List[float] = []
    for p in paths:
        ts = _parse_single_timestamp(p)
        if ts is None:
            return np.arange(len(paths), dtype=np.float64), "uniform_index"
        parsed.append(ts)
    arr = np.asarray(parsed, dtype=np.float64)
    diffs = np.diff(arr)
    if len(diffs) > 0 and np.all(np.isfinite(diffs)) and np.all(diffs > 0):
        mean_step = float(np.mean(diffs))
        if mean_step > 0:
            return (arr - arr[0]) / mean_step, "parsed_timestamp"
    return np.arange(len(paths), dtype=np.float64), "uniform_index"


# ---------------------------------------------------------------------------
# Basic geometry & descriptor helpers
# ---------------------------------------------------------------------------

def _is_axis_aligned_rect(poly: Polygon) -> Optional[Box]:
    if len(poly) != 4:
        return None
    xs = sorted({p[0] for p in poly})
    ys = sorted({p[1] for p in poly})
    if len(xs) != 2 or len(ys) != 2:
        return None
    corners = {(xs[0], ys[0]), (xs[1], ys[0]), (xs[1], ys[1]), (xs[0], ys[1])}
    if set(poly) != corners:
        return None
    return (xs[0], ys[0], xs[1], ys[1])


def _fill_poly(img: np.ndarray, poly: Polygon, val: int) -> None:
    rect = _is_axis_aligned_rect(poly)
    if rect is not None:
        img[rect[1]:rect[3], rect[0]:rect[2]] = val
    else:
        cv2.fillPoly(img, [np.asarray(poly, dtype=np.int32)], val)


def _compute_rootsift(des: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if des is None or len(des) == 0:
        return None
    d = des.astype(np.float32)
    d /= np.sum(np.abs(d), axis=1, keepdims=True) + 1e-7
    return np.sqrt(d)


def _undistort_pts(pts: np.ndarray, K: np.ndarray, D: np.ndarray) -> np.ndarray:
    if len(pts) == 0:
        return np.empty((0, 2), dtype=np.float64)
    return cv2.undistortPoints(
        np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2), K, D, P=K
    ).reshape(-1, 2)


def _project_points_radial(
    X_cam: np.ndarray, f: float, cx: float, cy: float, k1: float, k2: float
) -> np.ndarray:
    z = np.maximum(X_cam[:, 2], 1e-6)
    x = X_cam[:, 0] / z
    y = X_cam[:, 1] / z
    r2 = x * x + y * y
    radial = 1.0 + k1 * r2 + k2 * r2 * r2
    return np.stack([f * x * radial + cx, f * y * radial + cy], axis=1)


def _cam_center(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    return -R.T @ t.reshape(3)


def _triangulate_multi_view(obs_list, Ks, Rs, ts) -> Optional[np.ndarray]:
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


def _tri_angle_deg(X: np.ndarray, C1: np.ndarray, C2: np.ndarray) -> float:
    v1, v2 = X - C1, X - C2
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-9 or n2 < 1e-9:
        return 0.0
    return float(np.degrees(np.arccos(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))))


def _reproj_err_und(X: np.ndarray, R: np.ndarray, t: np.ndarray, K: np.ndarray, uv_und: np.ndarray) -> float:
    Xc = R @ X + t.reshape(3)
    if Xc[2] <= 1e-6:
        return 1e9
    p = K @ Xc
    return float(np.linalg.norm(p[:2] / p[2] - uv_und))


def _hull_area_frac(pts: np.ndarray, w: int, h: int) -> float:
    if len(pts) < 3 or w <= 0 or h <= 0:
        return 0.0
    return float(cv2.contourArea(cv2.convexHull(pts.astype(np.float32)))) / float(w * h)


def _mad_sigma(vals: np.ndarray) -> float:
    if len(vals) == 0:
        return 0.0
    med = float(np.median(vals))
    return 1.4826 * float(np.median(np.abs(vals - med)))


def _compute_pair_list(n: int) -> List[Tuple[int, int]]:
    if n <= 10:
        return [(i, j) for i in range(n) for j in range(i + 1, n)]
    pairs = set()
    for k in range(1, n):
        pairs.add((0, k))
    for i in range(n):
        for step in (1, 2):
            if i + step < n:
                pairs.add((i, i + step))
    keyframes = np.linspace(0, n - 1, min(6, n), dtype=int).tolist()
    for a in range(len(keyframes)):
        for b in range(a + 1, len(keyframes)):
            i, j = sorted((int(keyframes[a]), int(keyframes[b])))
            if i != j:
                pairs.add((i, j))
    return sorted(pairs)


def build_inverse_depth_remap(
    w: int,
    h: int,
    K: np.ndarray,
    D: np.ndarray,
    coef: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    offset_xy: Tuple[int, int] = (0, 0),
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact homogeneous inverse-depth remap from undistorted cam-0 canvas to raw cam-k."""
    f = float(K[0, 0])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    ox, oy = offset_xy
    u, v = np.meshgrid(
        np.arange(ox, ox + w, dtype=np.float64),
        np.arange(oy, oy + h, dtype=np.float64),
    )
    x, y = (u - cx) / f, (v - cy) / f
    c = np.asarray(coef, dtype=np.float64)
    rho = c[0] + c[1] * x + c[2] * y + c[3] * x * x + c[4] * x * y + c[5] * y * y
    valid = np.isfinite(rho) & (rho > 1e-12)
    a = R[0, 0] * x + R[0, 1] * y + R[0, 2] + t[0] * rho
    b = R[1, 0] * x + R[1, 1] * y + R[1, 2] + t[1] * rho
    z = R[2, 0] * x + R[2, 1] * y + R[2, 2] + t[2] * rho
    valid &= np.isfinite(z) & (z > 1e-12)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        xn, yn = a / z, b / z
        r2 = xn * xn + yn * yn
        factor = 1.0 + D[0] * r2 + D[1] * r2 * r2
        mx, my = f * xn * factor + cx, f * yn * factor + cy
    valid &= np.isfinite(mx) & np.isfinite(my) & (np.abs(mx) < 1e7) & (np.abs(my) < 1e7)
    return (
        np.where(valid, mx, -1.0).astype(np.float32),
        np.where(valid, my, -1.0).astype(np.float32),
    )


def eval_rho(coef: np.ndarray, x: np.ndarray | float, y: np.ndarray | float):
    c = coef
    return c[0] + c[1] * x + c[2] * y + c[3] * x * x + c[4] * x * y + c[5] * y * y


def intersect_rays_with_surface(
    d_k: np.ndarray,
    R_k: np.ndarray,
    t_k: np.ndarray,
    coef: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Intersect camera-k normalized rays (N, 3) with rho(x,y)=1/Z surface in cam-0 coords."""
    v = (R_k.T @ d_k.T).T
    C_k = _cam_center(R_k, t_k)
    c = np.asarray(coef, dtype=np.float64)
    n_c = np.array([c[1], c[2], c[0]], dtype=np.float64)
    denom = v @ n_c
    num = 1.0 - float(np.dot(n_c, C_k))
    valid = np.abs(denom) > 1e-12
    lam = np.where(valid, num / np.where(valid, denom, 1.0), -1.0)
    is_quad = abs(c[3]) + abs(c[4]) + abs(c[5]) > 1e-15
    if is_quad:
        for _ in range(4):
            X = C_k[None, :] + lam[:, None] * v
            Z = X[:, 2]
            ok_z = valid & (Z > 1e-8)
            Zs = np.where(ok_z, Z, 1.0)
            x = X[:, 0] / Zs
            y = X[:, 1] / Zs
            rho = c[0] + c[1] * x + c[2] * y + c[3] * x * x + c[4] * x * y + c[5] * y * y
            rx = c[1] + 2.0 * c[3] * x + c[4] * y
            ry = c[2] + c[4] * x + 2.0 * c[5] * y
            F = Z * rho - 1.0
            Fp = v[:, 2] * rho + rx * (v[:, 0] - x * v[:, 2]) + ry * (v[:, 1] - y * v[:, 2])
            step_ok = ok_z & (np.abs(Fp) > 1e-12)
            delta = np.where(step_ok, F / np.where(step_ok, Fp, 1.0), 0.0)
            lam = lam - np.clip(delta, -0.5 * np.maximum(np.abs(lam), 1.0), 0.5 * np.maximum(np.abs(lam), 1.0))
            valid &= step_ok
    X = C_k[None, :] + lam[:, None] * v
    valid &= np.all(np.isfinite(X), axis=1) & (X[:, 2] > 1e-8)
    return X, valid


# ---------------------------------------------------------------------------
# Stage 1.1: Subject-excluded affine coarse alignment & strict static masks
# ---------------------------------------------------------------------------

def _dilate_excl_mask(excl: np.ndarray, margin: int) -> np.ndarray:
    if margin <= 0 or not np.any(excl):
        return excl
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin + 1, 2 * margin + 1))
    return cv2.dilate(excl, ker, borderType=cv2.BORDER_CONSTANT, borderValue=0)


def _transform_poly(poly: Polygon, A: np.ndarray) -> Polygon:
    pts = np.asarray(poly, dtype=np.float64)
    ones = np.ones((len(pts), 1), dtype=np.float64)
    tp = (A @ np.hstack([pts, ones]).T).T
    return [(int(round(p[0])), int(round(p[1]))) for p in tp]


def _fit_rigid_2d_soft_l1(p0: np.ndarray, pk: np.ndarray, tol: float) -> np.ndarray:
    """Deterministic 2D rigid (scale == 1.0) Soft-L1 IRLS fitter."""
    n = len(p0)
    if n == 0:
        return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    tol_s = max(float(tol), 1e-6)

    def rigid_cost(A_mat: np.ndarray) -> float:
        pred = (p0 @ A_mat[:, :2].T) + A_mat[:, 2]
        err = np.linalg.norm(pred - pk, axis=1) / tol_s
        return float(np.sum(np.sqrt(1.0 + err * err)))

    dp = pk - p0
    if n <= 400:
        cand_ids = list(range(n))
    else:
        cand_ids = [int(i * (n - 1) / 399) for i in range(400)]

    best_cost = float("inf")
    best_t = np.zeros(2, dtype=np.float64)
    for idx in cand_ids:
        t_c = dp[idx]
        A_t = np.array([[1.0, 0.0, t_c[0]], [0.0, 1.0, t_c[1]]], dtype=np.float64)
        c_val = rigid_cost(A_t)
        if c_val < best_cost:
            best_cost = c_val
            best_t = t_c
    A = np.array([[1.0, 0.0, best_t[0]], [0.0, 1.0, best_t[1]]], dtype=np.float64)

    # Large-roll fallback seed (projected strictly to scale == 1.0).
    if n >= 6:
        A_r, inl = cv2.estimateAffinePartial2D(
            p0, pk, method=cv2.RANSAC, ransacReprojThreshold=tol_s,
            maxIters=2000, confidence=0.99,
        )
        if A_r is not None and inl is not None and int(inl.sum()) >= 6 and np.all(np.isfinite(A_r)):
            sc_r = float(np.hypot(A_r[0, 0], A_r[1, 0]))
            if 0.85 <= sc_r <= 1.18:
                th_r = float(np.arctan2(A_r[1, 0], A_r[0, 0]))
                cr, sr = float(np.cos(th_r)), float(np.sin(th_r))
                R_r = np.array([[cr, -sr], [sr, cr]], dtype=np.float64)
                ib = inl.ravel().astype(bool)
                t_r = np.median(pk[ib] - (p0[ib] @ R_r.T), axis=0)
                A_cand = np.array([[cr, -sr, t_r[0]], [sr, cr, t_r[1]]], dtype=np.float64)
                if rigid_cost(A_cand) < 0.85 * best_cost:
                    A = A_cand

    for _ in range(8):
        pred = (p0 @ A[:, :2].T) + A[:, 2]
        err = np.linalg.norm(pred - pk, axis=1) / tol_s
        wt = 1.0 / np.sqrt(1.0 + err * err)
        sw = float(np.sum(wt))
        if not np.isfinite(sw) or sw < 1e-12:
            break
        m0 = np.sum(p0 * wt[:, None], axis=0) / sw
        mk = np.sum(pk * wt[:, None], axis=0) / sw
        q0 = p0 - m0
        qk = pk - mk
        sin_s = float(np.sum(wt * (q0[:, 0] * qk[:, 1] - q0[:, 1] * qk[:, 0])))
        cos_s = float(np.sum(wt * (q0[:, 0] * qk[:, 0] + q0[:, 1] * qk[:, 1])))
        th = float(np.arctan2(sin_s, cos_s))
        ct, st = float(np.cos(th)), float(np.sin(th))
        R = np.array([[ct, -st], [st, ct]], dtype=np.float64)
        t_vec = mk - R @ m0
        A = np.array([[ct, -st, t_vec[0]], [st, ct, t_vec[1]]], dtype=np.float64)
    return A


def estimate_coarse_affine_and_masks(
    grays: List[np.ndarray],
    subject_poly: Polygon,
    sensor_polys: List[Polygon],
    scene_polys: List[Polygon],
) -> Tuple[List[np.ndarray], List[Tuple[float, float]], List[np.ndarray]]:
    """Estimate coarse 2D partial affine A_{0->k} strictly excluding subject & masks."""
    n_cams = len(grays)
    h, w = grays[0].shape
    margin = max(12, int(0.005 * w))

    # Sensor mask is fixed in sensor coordinates.
    excl_sensor = np.zeros((h, w), dtype=np.uint8)
    for p in sensor_polys:
        _fill_poly(excl_sensor, p, 255)
    excl_sensor_dil = _dilate_excl_mask(excl_sensor, margin)
    sensor_valid_mask = cv2.bitwise_not(excl_sensor_dil)

    # Frame-0 strict static mask.
    excl_scene0 = np.zeros((h, w), dtype=np.uint8)
    _fill_poly(excl_scene0, subject_poly, 255)
    for p in scene_polys:
        _fill_poly(excl_scene0, p, 255)
    excl_0 = cv2.bitwise_or(excl_sensor, excl_scene0)
    static0 = cv2.bitwise_not(_dilate_excl_mask(excl_0, margin))

    sift = cv2.SIFT_create(4000)
    kp0, des0 = sift.detectAndCompute(grays[0], static0)
    des0_r = _compute_rootsift(des0)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    tol = max(12.0, 0.0065 * w)
    center = np.array([w * 0.5, h * 0.5, 1.0], dtype=np.float64)

    affines: List[np.ndarray] = [np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)]
    shifts: List[Tuple[float, float]] = [(0.0, 0.0)]
    static_masks: List[np.ndarray] = [static0]

    for k in range(1, n_cams):
        kpk, desk = sift.detectAndCompute(grays[k], sensor_valid_mask)
        desk_r = _compute_rootsift(desk)
        A = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)

        if des0_r is not None and desk_r is not None and len(kp0) >= 8 and len(kpk) >= 8:
            r0k = bf.knnMatch(des0_r, desk_r, k=2)
            g0k = {p[0].queryIdx: p[0].trainIdx for p in r0k if len(p) == 2 and p[0].distance < 0.75 * p[1].distance}
            rk0 = bf.knnMatch(desk_r, des0_r, k=2)
            gk0 = {p[0].queryIdx: p[0].trainIdx for p in rk0 if len(p) == 2 and p[0].distance < 0.75 * p[1].distance}
            pairs = [(a, b) for a, b in g0k.items() if gk0.get(b) == a]
            if len(pairs) < 10:
                pairs = list(g0k.items())
            if len(pairs) >= 6:
                p0 = np.float64([kp0[a].pt for a, _ in pairs])
                pk = np.float64([kpk[b].pt for _, b in pairs])
                A = _fit_rigid_2d_soft_l1(p0, pk, tol)

        ck = A @ center
        dx_k, dy_k = float(center[0] - ck[0]), float(center[1] - ck[1])
        shifts.append((dx_k, dy_k))
        affines.append(A)

        shift_mag = float(np.hypot(dx_k, dy_k))
        margin_k = min(max(margin, int(round(0.08 * shift_mag))), int(0.025 * w))
        excl_scene_k = np.zeros((h, w), dtype=np.uint8)
        _fill_poly(excl_scene_k, _transform_poly(subject_poly, A), 255)
        for p in scene_polys:
            _fill_poly(excl_scene_k, _transform_poly(p, A), 255)
        excl_k_dil = cv2.bitwise_or(excl_sensor_dil, _dilate_excl_mask(excl_scene_k, margin_k))
        static_masks.append(cv2.bitwise_not(excl_k_dil))

    return affines, shifts, static_masks


# ---------------------------------------------------------------------------
# Stage 1.2: Scale-aware grid-balanced RootSIFT & quick k1 pre-check
# ---------------------------------------------------------------------------

def extract_grid_rootsift_with_size(
    gray: np.ndarray,
    mask: np.ndarray,
    nx: int = 8,
    ny: int = 5,
    per_cell: int = 450,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w = gray.shape
    sift = cv2.SIFT_create(nfeatures=per_cell * 2, contrastThreshold=0.01)
    pts_list: List[Tuple[float, float]] = []
    size_list: List[float] = []
    dess: List[np.ndarray] = []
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
                pts_list.append((p.pt[0] + x0, p.pt[1] + y0))
                size_list.append(float(p.size))
            dess.append(des[order])
    if not dess:
        return (
            np.empty((0, 2), dtype=np.float64),
            np.empty((0, 128), dtype=np.float32),
            np.empty((0,), dtype=np.float64),
        )
    return (
        np.asarray(pts_list, dtype=np.float64),
        _compute_rootsift(np.vstack(dess)),
        np.asarray(size_list, dtype=np.float64),
    )


def _symmetric_epipolar_err(F: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    p1h = np.hstack([p1, np.ones((len(p1), 1))])
    p2h = np.hstack([p2, np.ones((len(p2), 1))])
    l2 = (F @ p1h.T).T
    d2 = np.abs(np.sum(l2 * p2h, axis=1)) / (np.linalg.norm(l2[:, :2], axis=1) + 1e-12)
    l1 = (F.T @ p2h.T).T
    d1 = np.abs(np.sum(l1 * p1h, axis=1)) / (np.linalg.norm(l1[:, :2], axis=1) + 1e-12)
    return 0.5 * (d1 + d2)


def _find_static_fundamental(p0: np.ndarray, pk: np.ndarray):
    """Canonicalize samples so descriptor/container order cannot change MAGSAC."""
    order = np.lexsort((pk[:, 1], pk[:, 0], p0[:, 1], p0[:, 0]))
    F, mask = cv2.findFundamentalMat(
        p0[order], pk[order], cv2.USAC_MAGSAC, 1.5, 0.999, 5000
    )
    if mask is not None:
        restored = np.empty_like(mask)
        restored[order] = mask
        mask = restored
    return F, mask


def select_initial_distortion(
    kpts_raw: List[np.ndarray],
    des_list: List[np.ndarray],
    w: int,
    h: int,
    f_start: float,
    k1_init: float,
    k2_init: float,
    shifts: List[Tuple[float, float]],
) -> Tuple[float, float, Dict]:
    """Quick k1 pre-check via epipolar error on largest-shift static pair."""
    bf = cv2.BFMatcher(cv2.NORM_L2)
    order = sorted(range(1, len(kpts_raw)), key=lambda k: np.hypot(shifts[k][0], shifts[k][1]), reverse=True)
    chosen_pair = None
    p0 = pk = None
    for k in order:
        if len(des_list[0]) < 20 or len(des_list[k]) < 20:
            continue
        r0k = bf.knnMatch(des_list[0], des_list[k], k=2)
        g0k = {p[0].queryIdx: p[0].trainIdx for p in r0k if len(p) == 2 and p[0].distance < 0.75 * p[1].distance}
        rk0 = bf.knnMatch(des_list[k], des_list[0], k=2)
        gk0 = {p[0].queryIdx: p[0].trainIdx for p in rk0 if len(p) == 2 and p[0].distance < 0.75 * p[1].distance}
        mut = [(a, b) for a, b in g0k.items() if gk0.get(b) == a]
        if len(mut) >= 40:
            chosen_pair = (0, k)
            p0 = kpts_raw[0][[a for a, _ in mut]]
            pk = kpts_raw[k][[b for _, b in mut]]
            break
    if chosen_pair is None:
        return k1_init, k2_init, {"precheck_used": False}

    cx, cy = w * 0.5, h * 0.5
    K = np.array([[f_start, 0.0, cx], [0.0, f_start, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    K_inv = np.linalg.inv(K)
    cands: List[Tuple[float, float]] = [(float(k1_init), float(k2_init))]
    for ck1 in (0.0, -0.05, -0.10, -0.15, 0.05):
        if all(abs(ck1 - e[0]) > 1e-6 or abs(0.0 - e[1]) > 1e-6 for e in cands):
            cands.append((ck1, 0.0))

    raw_results = []
    for ck1, ck2 in cands:
        D = np.array([ck1, ck2, 0.0, 0.0, 0.0], dtype=np.float64)
        u0 = _undistort_pts(p0, K, D)
        uk = _undistort_pts(pk, K, D)
        if not (np.all(np.isfinite(u0)) and np.all(np.isfinite(uk))):
            continue
        F = None
        inl = None
        E, inl_e = cv2.findEssentialMat(u0, uk, K, cv2.USAC_MAGSAC, 0.999, 1.5)
        if E is not None and inl_e is not None and E.shape == (3, 3) and int(inl_e.ravel().astype(bool).sum()) >= 20:
            F = K_inv.T @ E @ K_inv
            inl = inl_e
        else:
            F_est, inl_f = cv2.findFundamentalMat(u0, uk, cv2.USAC_MAGSAC, 1.5, 0.999, 3000)
            if F_est is not None and inl_f is not None and F_est.shape == (3, 3):
                F = F_est
                inl = inl_f
        if F is None or inl is None or F.shape != (3, 3):
            continue
        n_inl = int(inl.ravel().astype(bool).sum())
        if n_inl < 20:
            continue
        errs_all = np.sort(_symmetric_epipolar_err(F, u0, uk))
        raw_results.append((ck1, ck2, n_inl, errs_all))

    if not raw_results:
        return k1_init, k2_init, {"precheck_used": False}

    max_inl = max(r[2] for r in raw_results)
    k_eval = max(20, min(len(p0), int(0.80 * max_inl)))
    results = [(ck1, ck2, n_inl, float(np.median(errs_all[:k_eval]))) for ck1, ck2, n_inl, errs_all in raw_results]

    init_entry = results[0]
    min_inl = max(init_entry[2], int(0.90 * max_inl))
    eligible = [r for r in results if r[2] >= min_inl]
    best = min(eligible, key=lambda r: r[3])
    if (
        (best[0] != init_entry[0] or best[1] != init_entry[1])
        and init_entry[3] >= 1.0
        and best[3] <= 0.60 * init_entry[3]
        and (init_entry[3] - best[3]) >= 0.40
    ):
        return best[0], best[1], {
            "precheck_used": True,
            "switched": True,
            "init_med80_px": init_entry[3],
            "best_med80_px": best[3],
            "k1_selected": best[0],
            "k2_selected": best[1],
            "pair": chosen_pair,
        }
    return k1_init, k2_init, {
        "precheck_used": True,
        "switched": False,
        "init_med80_px": init_entry[3],
        "best_med80_px": best[3],
        "k1_selected": init_entry[0],
        "k2_selected": init_entry[1],
        "pair": chosen_pair,
    }


# ---------------------------------------------------------------------------
# Stage 1.3: Pure rotation, planar homography & 3-way regime selection
# ---------------------------------------------------------------------------

def _wahba_rotation(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute R in SO(3) minimizing sum ||R a_i - b_i||^2."""
    H = b.T @ a
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(U @ Vt)
    S = np.diag([1.0, 1.0, 1.0 if d >= 0 else -1.0])
    return U @ S @ Vt


def _wahba_global_p90(ui: np.ndarray, uj: np.ndarray, K: np.ndarray) -> float:
    """Deterministic all-points Wahba SVD 90th-percentile pixel residual."""
    n = len(ui)
    if n < 3:
        return 0.0
    f, cx, cy = float(K[0, 0]), float(K[0, 2]), float(K[1, 2])
    r0 = np.column_stack([(ui[:, 0] - cx) / f, (ui[:, 1] - cy) / f, np.ones(n)])
    rk = np.column_stack([(uj[:, 0] - cx) / f, (uj[:, 1] - cy) / f, np.ones(n)])
    b0 = r0 / (np.linalg.norm(r0, axis=1, keepdims=True) + 1e-12)
    bk = rk / (np.linalg.norm(rk, axis=1, keepdims=True) + 1e-12)
    R = _wahba_rotation(b0, bk)
    rp = (R @ r0.T).T
    zs = np.maximum(rp[:, 2], 1e-6)
    pu = f * rp[:, 0] / zs + cx
    pv = f * rp[:, 1] / zs + cy
    return float(np.percentile(np.hypot(pu - uj[:, 0], pv - uj[:, 1]), 90))


def fit_pure_rotation_pair(
    u0: np.ndarray, uk: np.ndarray, K: np.ndarray
) -> Tuple[np.ndarray, float, float, int]:
    """Fit calibrated 3-DOF pure rotation R (cam 0 -> cam k) via RANSAC Wahba + LM."""
    n = len(u0)
    if n < 3:
        return np.eye(3, dtype=np.float64), 1e9, 1e9, 0
    f, cx, cy = float(K[0, 0]), float(K[0, 2]), float(K[1, 2])
    r0 = np.column_stack([(u0[:, 0] - cx) / f, (u0[:, 1] - cy) / f, np.ones(n)])
    rk = np.column_stack([(uk[:, 0] - cx) / f, (uk[:, 1] - cy) / f, np.ones(n)])
    b0 = r0 / (np.linalg.norm(r0, axis=1, keepdims=True) + 1e-12)
    bk = rk / (np.linalg.norm(rk, axis=1, keepdims=True) + 1e-12)

    def proj_err(R: np.ndarray) -> np.ndarray:
        rp = (R @ r0.T).T
        z = rp[:, 2]
        valid = z > 1e-6
        zs = np.where(valid, z, 1.0)
        pu = f * rp[:, 0] / zs + cx
        pv = f * rp[:, 1] / zs + cy
        e = np.hypot(pu - uk[:, 0], pv - uk[:, 1])
        return np.where(valid, e, 1e9)

    rng = np.random.default_rng(0)
    best_inl = None
    best_cnt = 0
    best_R = np.eye(3, dtype=np.float64)
    n_iter = min(300, max(60, n * 3))
    for _ in range(n_iter):
        idx = rng.choice(n, size=2, replace=False)
        R_cand = _wahba_rotation(b0[idx], bk[idx])
        e = proj_err(R_cand)
        inl = e < 2.5
        cnt = int(inl.sum())
        if cnt > best_cnt:
            best_cnt = cnt
            best_inl = inl
            best_R = R_cand

    if best_inl is not None and best_cnt >= 3:
        r0_in = r0[best_inl]
        uk_in = uk[best_inl]
        rv0 = cv2.Rodrigues(best_R)[0].ravel()

        def res_fn(rv):
            R = cv2.Rodrigues(rv)[0]
            rp = (R @ r0_in.T).T
            zs = np.maximum(rp[:, 2], 1e-6)
            pu = f * rp[:, 0] / zs + cx
            pv = f * rp[:, 1] / zs + cy
            return np.column_stack([pu - uk_in[:, 0], pv - uk_in[:, 1]]).ravel()

        opt = least_squares(res_fn, rv0, loss="soft_l1", f_scale=1.0, max_nfev=80)
        best_R = cv2.Rodrigues(opt.x)[0]

    all_err = proj_err(best_R)
    return (
        best_R,
        float(np.median(all_err)),
        float(np.percentile(all_err, 90)),
        int(np.sum(all_err < 2.5)),
    )


def _undistort_raw_vec(pts: np.ndarray, f: float, cx: float, cy: float, k1: float, k2: float) -> np.ndarray:
    """Fast vectorized 5-iter fixed-point radial undistortion to normalized rays (x, y)."""
    xd = (pts[:, 0] - cx) / f
    yd = (pts[:, 1] - cy) / f
    x, y = xd.copy(), yd.copy()
    for _ in range(5):
        r2 = x * x + y * y
        rad = 1.0 + k1 * r2 + k2 * r2 * r2
        rad = np.where(np.abs(rad) > 1e-6, rad, 1.0)
        x = xd / rad
        y = yd / rad
    return x, y


def run_rotation_only_ba(
    pair_matches: Dict[Tuple[int, int], List[Tuple[int, int]]],
    kpts_raw: List[np.ndarray],
    n_cams: int,
    f_start: float,
    cx: float,
    cy: float,
    k1_start: float,
    k2_start: float,
    Rs_init: List[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray], Dict[int, Dict]]:
    """Multi-view rotation-only static BA optimizing {rvec_k} and regularized (k1, k2)."""
    obs_i, obs_j, p_i, p_j = [], [], [], []
    for (i, j), matches in pair_matches.items():
        if not matches:
            continue
        ai = [a for a, _ in matches]
        bi = [b for _, b in matches]
        obs_i.append(np.full(len(matches), i, dtype=np.int32))
        obs_j.append(np.full(len(matches), j, dtype=np.int32))
        p_i.append(kpts_raw[i][ai])
        p_j.append(kpts_raw[j][bi])

    if not obs_i:
        K = np.array([[f_start, 0.0, cx], [0.0, f_start, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        D = np.array([k1_start, k2_start, 0.0, 0.0, 0.0], dtype=np.float64)
        stats = {c: {"n_static_obs": 0, "n_static_matches": 0, "static_inlier_ratio": 0.0,
                     "rot_median_px": 0.0, "rot_rmse_px": 0.0, "ba_median_px": 0.0, "ba_rmse_px": 0.0}
                 for c in range(n_cams)}
        return K, D, Rs_init, stats

    oi = np.concatenate(obs_i)
    oj = np.concatenate(obs_j)
    pi = np.vstack(p_i)
    pj = np.vstack(p_j)
    unique_pairs = sorted({(int(a), int(b)) for a, b in zip(oi, oj)})
    pair_masks = {pair: (oi == pair[0]) & (oj == pair[1]) for pair in unique_pairs}

    rvecs0 = np.concatenate([cv2.Rodrigues(Rs_init[c])[0].ravel() for c in range(1, n_cams)])
    x0_full = np.concatenate([[k1_start, k2_start], rvecs0])
    lb_full = np.full_like(x0_full, -np.inf)
    ub_full = np.full_like(x0_full, np.inf)
    lb_full[0], ub_full[0] = -0.35, 0.15
    lb_full[1], ub_full[1] = -0.25, 0.25

    def solve(keep_mask: np.ndarray, opt_dist: bool, x_init: np.ndarray):
        def res_fn(p):
            k1, k2 = (p[0], p[1]) if opt_dist else (k1_start, k2_start)
            off = 2 if opt_dist else 0
            Rs = [np.eye(3, dtype=np.float64)]
            for c in range(1, n_cams):
                Rs.append(cv2.Rodrigues(p[off + 3 * (c - 1):off + 3 * c])[0])
            res_parts = []
            for a, b in unique_pairs:
                m = pair_masks[(a, b)] & keep_mask
                if not np.any(m):
                    continue
                xa, ya = _undistort_raw_vec(pi[m], f_start, cx, cy, k1, k2)
                ra = np.column_stack([xa, ya, np.ones_like(xa)])
                Rab = Rs[b] @ Rs[a].T
                rb = (Rab @ ra.T).T
                prb = _project_points_radial(rb, f_start, cx, cy, k1, k2)
                res_parts.append((prb - pj[m]).ravel())
            if opt_dist:
                res_parts.append(np.array([3.0 * (k1 - k1_start), 8.0 * k2], dtype=np.float64))
            return np.concatenate(res_parts)

        if opt_dist:
            return least_squares(res_fn, x_init, bounds=(lb_full, ub_full), loss="soft_l1", f_scale=1.0, max_nfev=120)
        return least_squares(res_fn, x_init[2:], loss="soft_l1", f_scale=1.0, max_nfev=120)

    def eval_errs(k1: float, k2: float, Rs: List[np.ndarray]) -> np.ndarray:
        errs = np.empty(len(oi), dtype=np.float64)
        for a, b in unique_pairs:
            m = pair_masks[(a, b)]
            xa, ya = _undistort_raw_vec(pi[m], f_start, cx, cy, k1, k2)
            ra = np.column_stack([xa, ya, np.ones_like(xa)])
            rb = ((Rs[b] @ Rs[a].T) @ ra.T).T
            prb = _project_points_radial(rb, f_start, cx, cy, k1, k2)
            errs[m] = np.linalg.norm(prb - pj[m], axis=1)
        return errs

    all_m = np.ones(len(oi), dtype=bool)
    opt1 = solve(all_m, opt_dist=True, x_init=x0_full)
    k1_1, k2_1 = float(opt1.x[0]), float(opt1.x[1])
    Rs_1 = [np.eye(3, dtype=np.float64)] + [cv2.Rodrigues(opt1.x[2 + 3 * (c - 1):2 + 3 * c])[0] for c in range(1, n_cams)]
    e1 = eval_errs(k1_1, k2_1, Rs_1)
    thr = max(2.5, 3.5 * _mad_sigma(e1))
    keep = e1 <= thr
    if int(keep.sum()) < 10:
        keep = all_m

    opt2 = solve(keep, opt_dist=True, x_init=opt1.x)
    k1_f, k2_f = float(opt2.x[0]), float(opt2.x[1])
    Rs_f = [np.eye(3, dtype=np.float64)] + [cv2.Rodrigues(opt2.x[2 + 3 * (c - 1):2 + 3 * c])[0] for c in range(1, n_cams)]
    ef = eval_errs(k1_f, k2_f, Rs_f)

    # Compare against fixed distortion on clean inliers.
    opt_fix = solve(keep, opt_dist=False, x_init=x0_full)
    Rs_fix = [np.eye(3, dtype=np.float64)] + [cv2.Rodrigues(opt_fix.x[3 * (c - 1):3 * c])[0] for c in range(1, n_cams)]
    efix = eval_errs(k1_start, k2_start, Rs_fix)

    hit_bound = abs(k1_f - (-0.35)) < 1e-3 or abs(k1_f - 0.15) < 1e-3 or abs(k2_f - (-0.25)) < 1e-3 or abs(k2_f - 0.25) < 1e-3
    rmse_f = float(np.sqrt(np.mean(ef[keep] ** 2)))
    rmse_fix = float(np.sqrt(np.mean(efix[keep] ** 2)))
    if hit_bound or rmse_f > rmse_fix * 1.02:
        k1_opt, k2_opt, Rs_opt, e_opt = k1_start, k2_start, Rs_fix, efix
    else:
        k1_opt, k2_opt, Rs_opt, e_opt = k1_f, k2_f, Rs_f, ef

    K_opt = np.array([[f_start, 0.0, cx], [0.0, f_start, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    D_opt = np.array([k1_opt, k2_opt, 0.0, 0.0, 0.0], dtype=np.float64)

    stats: Dict[int, Dict] = {}
    for c in range(n_cams):
        if c == 0:
            stats[0] = {
                "n_static_obs": len(kpts_raw[0]),
                "n_static_matches": len(kpts_raw[0]),
                "static_inlier_ratio": 1.0,
                "rot_median_px": 0.0,
                "rot_rmse_px": 0.0,
                "ba_median_px": 0.0,
                "ba_rmse_px": 0.0,
                "rvec_deg": [0.0, 0.0, 0.0],
                "t": [0.0, 0.0, 0.0],
            }
        else:
            mc = (oi == 0) & (oj == c)
            ec = e_opt[mc]
            kc = keep[mc]
            rv_d = np.degrees(cv2.Rodrigues(Rs_opt[c])[0].ravel())
            stats[c] = {
                "n_static_obs": int(kc.sum()),
                "n_static_matches": int(mc.sum()),
                "static_inlier_ratio": float(kc.mean()) if len(kc) else 0.0,
                "rot_median_px": float(np.median(ec[kc])) if np.any(kc) else 0.0,
                "rot_rmse_px": float(np.sqrt(np.mean(ec[kc] ** 2))) if np.any(kc) else 0.0,
                "ba_median_px": float(np.median(ec[kc])) if np.any(kc) else 0.0,
                "ba_rmse_px": float(np.sqrt(np.mean(ec[kc] ** 2))) if np.any(kc) else 0.0,
                "rvec_deg": [float(v) for v in rv_d],
                "t": [0.0, 0.0, 0.0],
            }
    return K_opt, D_opt, Rs_opt, stats


# ---------------------------------------------------------------------------
# Stage 1.3 (cont.): Global Static SfM & 3-Stage Regularized BA
# ---------------------------------------------------------------------------

class _UnionFind:
    def __init__(self) -> None:
        self.parent: Dict = {}

    def find(self, x):
        if x not in self.parent:
            self.parent[x] = x
            return x
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def _run_global_ba_regularized(
    obs_cam: List[int],
    obs_pt: List[int],
    obs_uv_raw: List[np.ndarray],
    obs_scale_w: List[float],
    rvecs_init: List[np.ndarray],
    ts_init: List[np.ndarray],
    X_init: np.ndarray,
    f_cur: float,
    k1_cur: float,
    k2_cur: float,
    f_start: float,
    k1_start: float,
    k2_start: float,
    cx: float,
    cy: float,
    scale_cam_idx: int,
    img_w: int,
    img_h: int,
    opt_f: bool,
    opt_dist: bool,
    loss: str = "soft_l1",
    f_scale: float = 1.0,
    w_f: float = 2.0,
    w_k1: float = 3.0,
    w_k2: float = 8.0,
    max_nfev: int = 55,
):
    """Exact Schur-complement Soft-L1 Levenberg-Marquardt BA with L2 intrinsic priors."""
    del obs_scale_w, loss  # Pure spatial balancing + Soft-L1 avoids foreground scale bias and Triggs stall.
    n_cams = len(rvecs_init)
    n_pts = len(X_init)
    n_obs = len(obs_cam)
    f_lo = max(300.0, 0.6 * f_start)
    f_hi = max(2500.0, 1.7 * f_start)
    bounds_info = (f_lo, f_hi, -0.35, 0.15, -0.25, 0.25)

    if n_obs == 0 or n_pts == 0 or n_cams < 2:
        return (
            float(f_cur), float(k1_cur), float(k2_cur),
            [rv.copy() for rv in rvecs_init], [t.copy() for t in ts_init], X_init.copy(),
            np.empty((0,), dtype=np.float64), SimpleNamespace(success=False), bounds_info,
        )

    fix_comp = int(np.argmax(np.abs(ts_init[scale_cam_idx])))
    n_intr = (1 if opt_f else 0) + (2 if opt_dist else 0)
    cam_off = [0] * n_cams
    C = n_intr
    for c in range(1, n_cams):
        cam_off[c] = C
        C += 5 if c == scale_cam_idx else 6

    obs_cam_np = np.asarray(obs_cam, dtype=np.int32)
    obs_pt_np = np.asarray(obs_pt, dtype=np.int32)
    obs_uv_np = np.asarray(obs_uv_raw, dtype=np.float64)

    # Pure 4x3 spatial density balancing normalized to mean 1.0.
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
    w_obs /= float(np.mean(w_obs)) + 1e-12

    cam_idxs = [np.where(obs_cam_np == c)[0] for c in range(n_cams)]
    delta = float(f_scale) if f_scale > 0.0 else 1.0
    max_iters = max(1, int(max_nfev))
    o_dist = 1 if opt_f else 0

    f = float(f_cur)
    k1 = float(k1_cur)
    k2 = float(k2_cur)
    rvs = np.asarray([rv.ravel() for rv in rvecs_init], dtype=np.float64).copy()
    ts = np.asarray([t.ravel() for t in ts_init], dtype=np.float64).copy()
    Xs = np.asarray(X_init, dtype=np.float64).copy()

    def project_all(f_, k1_, k2_, rvs_, ts_, Xs_):
        Rs_ = [cv2.Rodrigues(rvs_[c])[0] for c in range(n_cams)]
        pred = np.empty((n_obs, 2), dtype=np.float64)
        for c in range(n_cams):
            idxs = cam_idxs[c]
            if len(idxs) == 0:
                continue
            Xc = (Xs_[obs_pt_np[idxs]] @ Rs_[c].T) + ts_[c].reshape(1, 3)
            pred[idxs] = _project_points_radial(Xc, f_, cx, cy, k1_, k2_)
        return pred, Rs_

    def eval_cost(f_, k1_, k2_, rvs_, ts_, Xs_):
        pred, _ = project_all(f_, k1_, k2_, rvs_, ts_, Xs_)
        diff = (pred - obs_uv_np) * w_obs[:, None]
        qx = diff[:, 0] / delta
        qy = diff[:, 1] / delta
        c_val = float(delta * delta * np.sum((np.sqrt(1.0 + qx * qx) - 1.0) + (np.sqrt(1.0 + qy * qy) - 1.0)))
        if opt_f and w_f > 0.0 and f_start > 0.0:
            c_val += 0.5 * (w_f * (f_ - f_start) / f_start) ** 2
        if opt_dist:
            if w_k1 > 0.0:
                c_val += 0.5 * (w_k1 * (k1_ - k1_start)) ** 2
            if w_k2 > 0.0:
                c_val += 0.5 * (w_k2 * k2_) ** 2
        return c_val

    cost = eval_cost(f, k1, k2, rvs, ts, Xs)
    lam = 1e-3
    converged = False
    diag_idx = np.arange(C)

    for _ in range(max_iters):
        pred, Rs = project_all(f, k1, k2, rvs, ts, Xs)
        diff = (pred - obs_uv_np) * w_obs[:, None]
        wx = 1.0 / np.sqrt(1.0 + (diff[:, 0] / delta) ** 2)
        wy = 1.0 / np.sqrt(1.0 + (diff[:, 1] / delta) ** 2)

        R_obs = np.asarray([Rs[c] for c in obs_cam_np], dtype=np.float64)
        Xc = np.einsum("nij,nj->ni", R_obs, Xs[obs_pt_np]) + ts[obs_cam_np]
        z = np.maximum(Xc[:, 2], 1e-6)
        iz = 1.0 / z
        x = Xc[:, 0] * iz
        y = Xc[:, 1] * iz
        r2 = x * x + y * y
        rad = 1.0 + k1 * r2 + k2 * r2 * r2
        drad_dr2 = k1 + 2.0 * k2 * r2

        du_dx = f * (rad + 2.0 * x * x * drad_dr2)
        du_dy = f * (2.0 * x * y * drad_dr2)
        dv_dy = f * (rad + 2.0 * y * y * drad_dr2)
        dx_dXc = np.stack([iz, np.zeros(n_obs, dtype=np.float64), -x * iz], axis=1)
        dy_dXc = np.stack([np.zeros(n_obs, dtype=np.float64), iz, -y * iz], axis=1)
        Ju_Xc = (du_dx[:, None] * dx_dXc + du_dy[:, None] * dy_dXc) * w_obs[:, None]
        Jv_Xc = (du_dy[:, None] * dx_dXc + dv_dy[:, None] * dy_dXc) * w_obs[:, None]

        Jp_u = np.einsum("ni,nij->nj", Ju_Xc, R_obs)
        Jp_v = np.einsum("ni,nij->nj", Jv_Xc, R_obs)

        Jc_u = np.zeros((n_obs, C), dtype=np.float64)
        Jc_v = np.zeros((n_obs, C), dtype=np.float64)
        if opt_f:
            Jc_u[:, 0] = x * rad * w_obs
            Jc_v[:, 0] = y * rad * w_obs
        if opt_dist:
            Jc_u[:, o_dist] = f * x * r2 * w_obs
            Jc_v[:, o_dist] = f * y * r2 * w_obs
            Jc_u[:, o_dist + 1] = f * x * r2 * r2 * w_obs
            Jc_v[:, o_dist + 1] = f * y * r2 * r2 * w_obs

        eps = 1e-6
        for c in range(1, n_cams):
            idxs = cam_idxs[c]
            if len(idxs) == 0:
                continue
            co = cam_off[c]
            Xc_pts = Xs[obs_pt_np[idxs]]
            Rc = Rs[c]
            for a in range(3):
                rvp = rvs[c].copy()
                rvp[a] += eps
                Rp = cv2.Rodrigues(rvp)[0]
                dXc = (Xc_pts @ (Rp - Rc).T) / eps
                Jc_u[idxs, co + a] = np.sum(Ju_Xc[idxs] * dXc, axis=1)
                Jc_v[idxs, co + a] = np.sum(Jv_Xc[idxs] * dXc, axis=1)
            tl = 0
            for a in range(3):
                if c == scale_cam_idx and a == fix_comp:
                    continue
                Jc_u[idxs, co + 3 + tl] = Ju_Xc[idxs, a]
                Jc_v[idxs, co + 3 + tl] = Jv_Xc[idxs, a]
                tl += 1

        U = (Jc_u.T * wx) @ Jc_u + (Jc_v.T * wy) @ Jc_v
        gc = -(Jc_u.T @ (wx * diff[:, 0]) + Jc_v.T @ (wy * diff[:, 1]))
        if opt_f and w_f > 0.0 and f_start > 0.0:
            jf = w_f / f_start
            U[0, 0] += jf * jf
            gc[0] -= jf * jf * (f - f_start)
        if opt_dist:
            if w_k1 > 0.0:
                U[o_dist, o_dist] += w_k1 * w_k1
                gc[o_dist] -= w_k1 * w_k1 * (k1 - k1_start)
            if w_k2 > 0.0:
                U[o_dist + 1, o_dist + 1] += w_k2 * w_k2
                gc[o_dist + 1] -= w_k2 * w_k2 * k2

        V = np.zeros((n_pts, 3, 3), dtype=np.float64)
        gp = np.zeros((n_pts, 3), dtype=np.float64)
        W = np.zeros((n_pts, C, 3), dtype=np.float64)
        wup = wx[:, None] * Jp_u
        wvp = wy[:, None] * Jp_v
        np.add.at(V, obs_pt_np, wup[:, :, None] * Jp_u[:, None, :] + wvp[:, :, None] * Jp_v[:, None, :])
        np.add.at(gp, obs_pt_np, -(wup * diff[:, 0:1] + wvp * diff[:, 1:2]))
        np.add.at(
            W, obs_pt_np,
            (Jc_u * wx[:, None])[:, :, None] * Jp_u[:, None, :]
            + (Jc_v * wy[:, None])[:, :, None] * Jp_v[:, None, :],
        )

        accepted = False
        rel = 0.0
        for _ in range(12):
            Ud = U.copy()
            Ud[diag_idx, diag_idx] += lam * np.maximum(np.diag(U), 1.0) + 1e-9
            Vd = V.copy()
            for a in range(3):
                Vd[:, a, a] += lam * np.maximum(V[:, a, a], 1.0) + 1e-9
            try:
                Vinv = np.linalg.inv(Vd)
            except np.linalg.LinAlgError:
                lam *= 10.0
                if lam > 1e12:
                    break
                continue
            S = Ud - np.einsum("mci,mij,mdj->cd", W, Vinv, W)
            bc = gc - np.einsum("mci,mij,mj->c", W, Vinv, gp)
            try:
                dc = np.linalg.solve(S, bc)
            except np.linalg.LinAlgError:
                lam *= 10.0
                if lam > 1e12:
                    break
                continue
            dp = np.einsum("mij,mj->mi", Vinv, gp - np.einsum("mci,c->mi", W, dc))
            if not (np.all(np.isfinite(dc)) and np.all(np.isfinite(dp))):
                lam *= 10.0
                if lam > 1e12:
                    break
                continue

            fn = float(np.clip(f + (dc[0] if opt_f else 0.0), f_lo, f_hi))
            k1n = float(np.clip(k1 + (dc[o_dist] if opt_dist else 0.0), -0.35, 0.15))
            k2n = float(np.clip(k2 + (dc[o_dist + 1] if opt_dist else 0.0), -0.25, 0.25))
            rvsn = rvs.copy()
            tsn = ts.copy()
            Xsn = Xs + dp
            for c in range(1, n_cams):
                co = cam_off[c]
                rvsn[c] += dc[co:co + 3]
                tl = 0
                for a in range(3):
                    if c == scale_cam_idx and a == fix_comp:
                        continue
                    tsn[c, a] += dc[co + 3 + tl]
                    tl += 1

            cn = eval_cost(fn, k1n, k2n, rvsn, tsn, Xsn)
            if np.isfinite(cn) and cn < cost:
                rel = (cost - cn) / (cost + 1e-12)
                f, k1, k2, rvs, ts, Xs, cost = fn, k1n, k2n, rvsn, tsn, Xsn, cn
                lam = max(1e-7, lam * 0.35)
                accepted = True
                if rel < 1e-6:
                    converged = True
                break
            lam *= 5.0
            if lam > 1e12:
                break

        if converged or not accepted:
            if not accepted and lam > 1e9:
                converged = True
            break

    pred_final, _ = project_all(f, k1, k2, rvs, ts, Xs)
    errs = np.linalg.norm(pred_final - obs_uv_np, axis=1)
    rvecs_opt = [rvs[c].copy() for c in range(n_cams)]
    ts_opt = [ts[c].copy() for c in range(n_cams)]
    return f, k1, k2, rvecs_opt, ts_opt, Xs, errs, SimpleNamespace(success=bool(converged)), bounds_info


def _prune_ba_obs(
    obs_cam, obs_pt, obs_uv, obs_w, errs, rvecs, ts, Xs, thr_px: float, min_ang_deg: float = 0.5
):
    Rs = [cv2.Rodrigues(rv)[0] for rv in rvecs]
    centers = [_cam_center(Rs[c], ts[c]) for c in range(len(Rs))]
    keep = errs <= thr_px
    # Also enforce positive depth.
    for i in range(len(obs_cam)):
        if not keep[i]:
            continue
        c, pid = obs_cam[i], obs_pt[i]
        Xc = Rs[c] @ Xs[pid] + ts[c]
        if Xc[2] <= 0.05 or not np.all(np.isfinite(Xc)):
            keep[i] = False

    pt_cams: Dict[int, List[int]] = {}
    for i, ok in enumerate(keep):
        if ok:
            pt_cams.setdefault(obs_pt[i], []).append(obs_cam[i])

    valid_pts = []
    for pid in sorted(pt_cams.keys()):
        cams = pt_cams[pid]
        if len(cams) < 2:
            continue
        max_ang = 0.0
        for a in range(len(cams)):
            for b in range(a + 1, len(cams)):
                ang = _tri_angle_deg(Xs[pid], centers[cams[a]], centers[cams[b]])
                if ang > max_ang:
                    max_ang = ang
        if max_ang >= min_ang_deg:
            valid_pts.append(pid)

    remap = {old: new for new, old in enumerate(valid_pts)}
    oc, op, ouv, ow = [], [], [], []
    for i, ok in enumerate(keep):
        if ok and obs_pt[i] in remap:
            oc.append(obs_cam[i])
            op.append(remap[obs_pt[i]])
            ouv.append(obs_uv[i])
            ow.append(obs_w[i])
    return oc, op, ouv, ow, Xs[valid_pts]


def calibrate_cameras_static(
    grays: List[np.ndarray],
    kpts_raw: List[np.ndarray],
    des_list: List[np.ndarray],
    kpts_sizes: List[np.ndarray],
    f_start: float,
    k1_start: float,
    k2_start: float,
    log_cb: Callable[[str], None],
    cancel_check: Optional[Callable[[], None]] = None,
) -> Dict:
    """Run all-pairs static matching, 3-way regime selection, and static calibration."""
    n_cams = len(grays)
    h, w = grays[0].shape
    cx, cy = w * 0.5, h * 0.5
    K_start = np.array([[f_start, 0.0, cx], [0.0, f_start, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    D_start = np.array([k1_start, k2_start, 0.0, 0.0, 0.0], dtype=np.float64)
    kpts_und = [_undistort_pts(pts, K_start, D_start) for pts in kpts_raw]
    kpts_w = [1.0 / np.sqrt(1.0 + (sz / 6.0) ** 2) for sz in kpts_sizes]

    # All-pairs (or sparse graph for N > 10) mutual RootSIFT + USAC_MAGSAC F.
    pairs = _compute_pair_list(n_cams)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    pair_matches: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    uf = _UnionFind()
    for i, j in pairs:
        if cancel_check:
            cancel_check()
        if len(des_list[i]) < 10 or len(des_list[j]) < 10:
            continue
        r_ij = bf.knnMatch(des_list[i], des_list[j], k=2)
        g_ij = {p[0].queryIdx: p[0].trainIdx for p in r_ij if len(p) == 2 and p[0].distance < 0.75 * p[1].distance}
        r_ji = bf.knnMatch(des_list[j], des_list[i], k=2)
        g_ji = {p[0].queryIdx: p[0].trainIdx for p in r_ji if len(p) == 2 and p[0].distance < 0.75 * p[1].distance}
        mutual = [(a, b) for a, b in g_ij.items() if g_ji.get(b) == a]
        if len(mutual) < 15:
            continue
        ui = kpts_und[i][[a for a, _ in mutual]]
        uj = kpts_und[j][[b for _, b in mutual]]
        F, inl = _find_static_fundamental(ui, uj)
        if F is None or inl is None:
            continue
        ib = inl.ravel().astype(bool)
        verified = [mutual[t] for t in range(len(mutual)) if ib[t]]
        if len(verified) >= 15:
            pair_matches[(i, j)] = verified
            for a, b in verified:
                uf.union((i, a), (j, b))

    raw_tracks: Dict = {}
    for node in list(uf.parent.keys()):
        raw_tracks.setdefault(uf.find(node), []).append(node)
    tracks: List[Dict[int, int]] = []
    for nodes in raw_tracks.values():
        seen = set()
        dup = False
        for c, _ in nodes:
            if c in seen:
                dup = True
                break
            seen.add(c)
        if not dup and len(nodes) >= 2:
            tracks.append(dict(nodes))
    log_cb(f"纯净静态特征轨迹: {len(tracks)} 条（{len(pair_matches)}/{len(pairs)} 对有效）")

    # Test 1: Pure calibrated rotation across all frames vs ref 0.
    rot_cache: Dict[Tuple[int, int], Tuple[np.ndarray, float, float, int]] = {}
    all_rot_ok = True
    Rs_rot = [np.eye(3, dtype=np.float64)]
    for k in range(1, n_cams):
        m0k = pair_matches.get((0, k), [])
        if len(m0k) < 15:
            all_rot_ok = False
            break
        u0 = kpts_und[0][[a for a, _ in m0k]]
        uk = kpts_und[k][[b for _, b in m0k]]
        R_k, med_r, p90_r, inl_r = fit_pure_rotation_pair(u0, uk, K_start)
        rot_cache[(0, k)] = (R_k, med_r, p90_r, inl_r)
        Rs_rot.append(R_k)
        if not (med_r < 1.2 and p90_r < 2.5):
            all_rot_ok = False

    if all_rot_ok and len(Rs_rot) == n_cams:
        log_cb("几何判定: 纯旋转主导（所有帧旋转残差中位 < 1.2 px 且 P90 < 2.5 px），启用深度无关旋转 BA。")
        K_opt, D_opt, Rs_opt, stats = run_rotation_only_ba(
            pair_matches, kpts_raw, n_cams, f_start, cx, cy, k1_start, k2_start, Rs_rot
        )
        Hs_2d = [K_opt @ Rs_opt[k] @ np.linalg.inv(K_opt) for k in range(n_cams)]
        return {
            "regime": "pure_rotation",
            "K": K_opt,
            "D": D_opt,
            "Rs": Rs_opt,
            "ts": [np.zeros(3, dtype=np.float64) for _ in range(n_cams)],
            "Hs_2d": Hs_2d,
            "X_ba": np.empty((0, 3), dtype=np.float64),
            "cam_stats": stats,
        }

    def solve_planar_fallback(reason: str) -> Dict:
        log_cb(reason)
        Hs_2d = [np.eye(3, dtype=np.float64)]
        stats: Dict[int, Dict] = {
            0: {"n_static_obs": len(kpts_und[0]), "n_static_matches": len(kpts_und[0]),
                "static_inlier_ratio": 1.0, "h_median_px": 0.0, "h_rmse_px": 0.0}
        }
        for k in range(1, n_cams):
            m0k = pair_matches.get((0, k), [])
            if len(m0k) < 8:
                if len(des_list[0]) < 8 or len(des_list[k]) < 8:
                    raise RuntimeError(f"静态背景匹配点不足，无法对齐第 {k+1} 帧。")
                r0k = bf.knnMatch(des_list[0], des_list[k], k=2)
                g0k = [(p[0].queryIdx, p[0].trainIdx) for p in r0k if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
                m0k = g0k
            if len(m0k) < 8:
                raise RuntimeError(f"静态背景匹配点不足 ({len(m0k)})，无法求解平面单应性。")
            u0 = kpts_und[0][[a for a, _ in m0k]]
            uk = kpts_und[k][[b for _, b in m0k]]
            H, inl = cv2.findHomography(u0, uk, cv2.USAC_MAGSAC, 2.0)
            if H is None or inl is None:
                raise RuntimeError(f"静态背景平面单应性求解失败（第 {k+1} 帧）。")
            ib = inl.ravel().astype(bool)
            pr = cv2.perspectiveTransform(u0[ib].reshape(-1, 1, 2), H).reshape(-1, 2)
            err = np.linalg.norm(pr - uk[ib], axis=1)
            Hs_2d.append(H)
            stats[k] = {
                "n_static_obs": int(ib.sum()),
                "n_static_matches": len(m0k),
                "static_inlier_ratio": float(ib.mean()),
                "h_median_px": float(np.median(err)),
                "h_rmse_px": float(np.sqrt(np.mean(err ** 2))),
            }
        return {
            "regime": "planar_static_homography",
            "K": K_start,
            "D": D_start,
            "Rs": [np.eye(3, dtype=np.float64) for _ in range(n_cams)],
            "ts": [np.zeros(3, dtype=np.float64) for _ in range(n_cams)],
            "Hs_2d": Hs_2d,
            "X_ba": np.empty((0, 3), dtype=np.float64),
            "cam_stats": stats,
        }

    # Test 2: Planar static background degeneracy guard.
    all_planar_ok = True
    for k in range(1, n_cams):
        m0k = pair_matches.get((0, k), [])
        if len(m0k) < 15:
            all_planar_ok = False
            break
        u0 = kpts_und[0][[a for a, _ in m0k]]
        uk = kpts_und[k][[b for _, b in m0k]]
        H, inl = cv2.findHomography(u0, uk, cv2.USAC_MAGSAC, 2.0)
        if H is None or inl is None:
            all_planar_ok = False
            break
        ib = inl.ravel().astype(bool)
        h_ratio = float(ib.mean())
        pr = cv2.perspectiveTransform(u0.reshape(-1, 1, 2), H).reshape(-1, 2)
        err = np.linalg.norm(pr - uk, axis=1)
        if not (float(np.median(err)) < 1.2 and float(np.percentile(err, 90)) < 2.5 and h_ratio >= 0.90):
            all_planar_ok = False
            break

    if all_planar_ok:
        return solve_planar_fallback(
            "几何判定: 静态背景近似共面（单应性中位 < 1.2 px、P90 < 2.5 px、内点比 >= 90%），启用纯静态背景平面单应性。"
        )

    # Test 3: Full 3D Static SfM with globally optimal deterministic seed pair.
    p90_cap = 0.15 * max(w, h)
    seed_primary = []
    seed_fallback = []
    for (i, j), matches in pair_matches.items():
        if len(matches) < 20:
            continue
        ui = kpts_und[i][[a for a, _ in matches]]
        uj = kpts_und[j][[b for _, b in matches]]
        p90_w = _wahba_global_p90(ui, uj, K_start)
        ai = min(1.0, _hull_area_frac(ui, w, h))
        aj = min(1.0, _hull_area_frac(uj, w, h))
        fb_score = len(matches) * p90_w
        seed_fallback.append((fb_score, i, j))
        if len(matches) >= 30 and p90_w >= 2.5:
            score = float(np.sqrt(min(float(len(matches)), 400.0)) * min(float(p90_w), p90_cap) * max(1e-4, ai * aj))
            seed_primary.append((score, i, j))

    seed_primary.sort(reverse=True)
    seed_fallback.sort(reverse=True)
    seed_candidates = [(i, j) for _, i, j in seed_primary]
    for _, i, j in seed_fallback:
        if (i, j) not in seed_candidates:
            seed_candidates.append((i, j))

    Ks_start = [K_start] * n_cams
    chosen_sfm = None
    for seed_a, seed_b in seed_candidates[:12]:
        if cancel_check:
            cancel_check()
        mab = pair_matches[(seed_a, seed_b)]
        ua = kpts_und[seed_a][[a for a, _ in mab]]
        ub = kpts_und[seed_b][[b for _, b in mab]]
        Eab, inl_e = cv2.findEssentialMat(ua, ub, K_start, cv2.USAC_MAGSAC, 0.999, 1.5)
        if Eab is None or inl_e is None or Eab.shape != (3, 3):
            log_cb(f"种子候选 (cam {seed_a}, cam {seed_b}) 跳过: 本质矩阵求解失败")
            continue
        n_pose, R_ab, t_ab, _ = cv2.recoverPose(Eab, ua, ub, K_start, mask=inl_e)
        if n_pose < 15:
            log_cb(f"种子候选 (cam {seed_a}, cam {seed_b}) 跳过: 位姿内点不足 ({n_pose} < 15)")
            continue

        Rs: List[Optional[np.ndarray]] = [None] * n_cams
        ts: List[Optional[np.ndarray]] = [None] * n_cams
        Rs[seed_a] = np.eye(3, dtype=np.float64)
        ts[seed_a] = np.zeros(3, dtype=np.float64)
        Rs[seed_b] = R_ab
        ts[seed_b] = t_ab.ravel()
        registered = {seed_a, seed_b}
        track_X: Dict[int, np.ndarray] = {}

        def triangulate_all() -> int:
            added = 0
            for tid, tr in enumerate(tracks):
                if tid in track_X:
                    continue
                obs = [(c, kpts_und[c][ki][0], kpts_und[c][ki][1]) for c, ki in tr.items() if c in registered]
                if len(obs) < 2:
                    continue
                X = _triangulate_multi_view(obs, Ks_start, Rs, ts)
                if X is None or not np.all(np.isfinite(X)):
                    continue
                ok_p = True
                for c, u, v in obs:
                    Xc = Rs[c] @ X + ts[c]
                    if Xc[2] <= 0.2 or Xc[2] > 1000.0:
                        ok_p = False
                        break
                    if _reproj_err_und(X, Rs[c], ts[c], K_start, np.array([u, v])) > 3.5:
                        ok_p = False
                        break
                if not ok_p:
                    continue
                centers = [_cam_center(Rs[c], ts[c]) for c, _, _ in obs]
                max_ang = max(
                    _tri_angle_deg(X, centers[p], centers[q])
                    for p in range(len(centers))
                    for q in range(p + 1, len(centers))
                )
                if max_ang < 0.8:
                    continue
                track_X[tid] = X
                added += 1
            return added

        n_init_3d = triangulate_all()
        if n_init_3d < 20:
            log_cb(f"种子候选 (cam {seed_a}, cam {seed_b}) 跳过: 初始3D点不足 ({n_init_3d} < 20)")
            continue

        reg_ok = True
        fail_reason = ""
        while len(registered) < n_cams:
            if cancel_check:
                cancel_check()
            best_c, best_3d, best_2d = -1, None, None
            for c in range(n_cams):
                if c in registered:
                    continue
                p3, p2 = [], []
                for tid, X in track_X.items():
                    if c in tracks[tid]:
                        p3.append(X)
                        p2.append(kpts_und[c][tracks[tid][c]])
                if best_3d is None or len(p3) > len(best_3d):
                    best_c, best_3d, best_2d = c, p3, p2
            if best_c < 0 or len(best_3d) < 12:
                fail_reason = f"cam {best_c} 可见3D点不足 ({0 if best_3d is None else len(best_3d)})"
                reg_ok = False
                break
            pts3d = np.asarray(best_3d, dtype=np.float64)
            pts2d = np.asarray(best_2d, dtype=np.float64)
            ok_pnp, rvec, tvec, inl = cv2.solvePnPRansac(
                pts3d, pts2d, K_start, None,
                iterationsCount=2000, reprojectionError=3.5, confidence=0.999,
                flags=cv2.SOLVEPNP_EPNP,
            )
            if not ok_pnp or inl is None or len(inl) < 10:
                fail_reason = f"cam {best_c} PnP 内点不足 ({0 if inl is None else len(inl)})"
                reg_ok = False
                break
            ii = inl.ravel()
            rvec, tvec = cv2.solvePnPRefineLM(pts3d[ii], pts2d[ii], K_start, None, rvec, tvec)
            Rs[best_c] = cv2.Rodrigues(rvec)[0]
            ts[best_c] = tvec.ravel()
            registered.add(best_c)
            triangulate_all()

        if reg_ok:
            chosen_sfm = (seed_a, seed_b, Rs, ts, track_X, n_pose, n_init_3d)
            break
        log_cb(f"种子候选 (cam {seed_a}, cam {seed_b}) 跳过: {fail_reason}")

    if chosen_sfm is None:
        return solve_planar_fallback(
            "警告: 静态三维 SfM 种子像对初始化或相机注册失败（视差过小或退化），回退至纯静态背景平面单应性。"
        )

    seed_a, seed_b, Rs, ts, track_X, n_pose, n_init_3d = chosen_sfm
    log_cb(f"全局最优种子像对: (cam {seed_a}, cam {seed_b}), 位姿内点={n_pose}, 初始 3D 静态点={n_init_3d}")

    # Re-anchor world frame to reference camera 0 and normalize max baseline to 1.0.
    R0 = Rs[0].copy()
    t0 = ts[0].copy()
    Rs_a: List[np.ndarray] = []
    ts_a: List[np.ndarray] = []
    for k in range(n_cams):
        Rk = Rs[k] @ R0.T
        tk = ts[k] - Rk @ t0
        Rs_a.append(Rk)
        ts_a.append(tk)
    tids = sorted(track_X.keys())
    X_arr = np.asarray([R0 @ track_X[tid] + t0 for tid in tids], dtype=np.float64)

    norms = [float(np.linalg.norm(ts_a[k])) for k in range(1, n_cams)]
    s_idx = 1 + int(np.argmax(norms))
    scale = norms[s_idx - 1]
    if scale < 1e-9:
        return solve_planar_fallback("警告: 静态三维基线退化接近零，回退至纯静态背景平面单应性。")
    ts_a = [t / scale for t in ts_a]
    X_arr = X_arr / scale

    obs_cam, obs_pt, obs_uv, obs_w = [], [], [], []
    for pid, tid in enumerate(tids):
        for c, ki in tracks[tid].items():
            obs_cam.append(c)
            obs_pt.append(pid)
            obs_uv.append(kpts_raw[c][ki])
            obs_w.append(float(kpts_w[c][ki]))
    rvecs_0 = [cv2.Rodrigues(Rs_a[c])[0].ravel() for c in range(n_cams)]

    # Stage 1: Fixed intrinsics (Soft-L1 delta=1.5 px).
    if cancel_check:
        cancel_check()
    f1, k1_1, k2_1, rv1, t1, X1, e1, _, _ = _run_global_ba_regularized(
        obs_cam, obs_pt, obs_uv, obs_w, rvecs_0, ts_a, X_arr,
        f_start, k1_start, k2_start, f_start, k1_start, k2_start, cx, cy,
        scale_cam_idx=s_idx, img_w=w, img_h=h,
        opt_f=False, opt_dist=False, loss="soft_l1", f_scale=1.5, max_nfev=55,
    )
    thr1 = max(2.5, 3.5 * _mad_sigma(e1))
    oc2, op2, ouv2, ow2, X1_p = _prune_ba_obs(obs_cam, obs_pt, obs_uv, obs_w, e1, rv1, t1, X1, thr1, 0.5)
    if len(X1_p) < 12 or len(oc2) < 2 * n_cams + 10:
        return solve_planar_fallback("警告: 静态 BA 第一阶段裁剪后内点不足，回退至纯静态背景平面单应性。")

    # Stage 2: Jointly optimize regularized intrinsics (f, k1, k2) + poses + points (Soft-L1 delta=1.0).
    if cancel_check:
        cancel_check()
    ws2 = float(np.sqrt(len(oc2)))
    f2, k1_2, k2_2, rv2, t2, X2, e2, _, _ = _run_global_ba_regularized(
        oc2, op2, ouv2, ow2, rv1, t1, X1_p,
        f1, k1_1, k2_1, f_start, k1_start, k2_start, cx, cy,
        scale_cam_idx=s_idx, img_w=w, img_h=h,
        opt_f=True, opt_dist=True, loss="soft_l1", f_scale=1.0,
        w_f=3.0 * ws2, w_k1=2.0 * ws2, w_k2=5.0 * ws2, max_nfev=55,
    )
    thr2 = max(2.5, 3.5 * _mad_sigma(e2))
    oc3, op3, ouv3, ow3, X2_p = _prune_ba_obs(oc2, op2, ouv2, ow2, e2, rv2, t2, X2, thr2, 0.5)
    if len(X2_p) < 12 or len(oc3) < 2 * n_cams + 10:
        oc3, op3, ouv3, ow3, X2_p = oc2, op2, ouv2, ow2, X1_p

    # Stage 3: Final polish + intrinsic acceptance gate.
    if cancel_check:
        cancel_check()
    ws3 = float(np.sqrt(len(oc3)))
    f3, k1_3, k2_3, rv3, t3, X3, e3, opt3, bounds = _run_global_ba_regularized(
        oc3, op3, ouv3, ow3, rv2, t2, X2_p,
        f2, k1_2, k2_2, f_start, k1_start, k2_start, cx, cy,
        scale_cam_idx=s_idx, img_w=w, img_h=h,
        opt_f=True, opt_dist=True, loss="soft_l1", f_scale=1.0,
        w_f=3.0 * ws3, w_k1=2.0 * ws3, w_k2=5.0 * ws3, max_nfev=55,
    )
    # Fixed-f comparison (still allow k1, k2 optimization if f rejected).
    ff, k1_f, k2_f, rvf, tf, Xf, ef, optf, _ = _run_global_ba_regularized(
        oc3, op3, ouv3, ow3, rv2, t2, X2_p,
        f_start, k1_start, k2_start, f_start, k1_start, k2_start, cx, cy,
        scale_cam_idx=s_idx, img_w=w, img_h=h,
        opt_f=False, opt_dist=True, loss="soft_l1", f_scale=1.0,
        w_f=3.0 * ws3, w_k1=2.0 * ws3, w_k2=5.0 * ws3, max_nfev=55,
    )
    f_lo, f_hi, k1_lo, k1_hi, k2_lo, k2_hi = bounds
    hit_bound = (
        abs(f3 - f_lo) < 0.01 * f_start or abs(f3 - f_hi) < 0.01 * f_start
        or abs(k1_3 - k1_lo) < 1e-3 or abs(k1_3 - k1_hi) < 1e-3
        or abs(k2_3 - k2_lo) < 1e-3 or abs(k2_3 - k2_hi) < 1e-3
    )
    rmse_free = float(np.sqrt(np.mean(e3 ** 2)))
    rmse_fixf = float(np.sqrt(np.mean(ef ** 2)))
    if hit_bound or rmse_free > rmse_fixf * 1.02:
        f_opt, k1_opt, k2_opt, rv_opt, ts_opt, X_opt, e_opt, conv_ok = ff, k1_f, k2_f, rvf, tf, Xf, ef, bool(optf.success)
        intr_gate = "fixed_f"
    else:
        f_opt, k1_opt, k2_opt, rv_opt, ts_opt, X_opt, e_opt, conv_ok = f3, k1_3, k2_3, rv3, t3, X3, e3, bool(opt3.success)
        intr_gate = "free_intrinsics"

    Rs_opt = [cv2.Rodrigues(rv)[0] for rv in rv_opt]
    K_opt = np.array([[f_opt, 0.0, cx], [0.0, f_opt, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    D_opt = np.array([k1_opt, k2_opt, 0.0, 0.0, 0.0], dtype=np.float64)

    log_cb(
        f"静态 BA 收敛 (ok={conv_ok}, gate={intr_gate}): f={f_opt:.2f}, k1={k1_opt:+.5f}, k2={k2_opt:+.5f}, "
        f"静态3D点={len(X_opt)}, 观测={len(oc3)}, 总中位={np.median(e_opt):.3f} px"
    )
    oc3_np = np.asarray(oc3, dtype=np.int32)
    stats = {}
    for c in range(n_cams):
        mc = oc3_np == c
        ec = e_opt[mc]
        rv_d = np.degrees(rv_opt[c])
        stats[c] = {
            "n_static_obs": int(mc.sum()),
            "ba_median_px": float(np.median(ec)) if len(ec) else 0.0,
            "ba_rmse_px": float(np.sqrt(np.mean(ec ** 2))) if len(ec) else 0.0,
            "rvec_deg": [float(v) for v in rv_d],
            "t": [float(v) for v in ts_opt[c]],
        }
    return {
        "regime": "3d_static_ba",
        "K": K_opt,
        "D": D_opt,
        "Rs": Rs_opt,
        "ts": ts_opt,
        "Hs_2d": None,
        "X_ba": X_opt,
        "s_idx": s_idx,
        "intrinsic_gate": intr_gate,
        "ba_median_px": float(np.median(e_opt)),
        "ba_rmse_px": float(np.sqrt(np.mean(e_opt ** 2))),
        "cam_stats": stats,
    }


# ---------------------------------------------------------------------------
# Stage 2.1: Pure-static boundary inverse-depth plane
# ---------------------------------------------------------------------------

def fit_static_inverse_depth_plane(
    X_ba: np.ndarray,
    K: np.ndarray,
    subject_box: Box,
    w: int,
    h: int,
) -> Tuple[np.ndarray, Dict]:
    """Fit weighted 3-DOF inverse-depth plane rho = c0 + c1*x + c2*y on static BA points."""
    ok = np.all(np.isfinite(X_ba), axis=1) & (X_ba[:, 2] > 0.1)
    Xv = X_ba[ok]
    if len(Xv) < 3:
        raise RuntimeError("静态三维点不足，无法拟合边界参考平面。")
    f, cx, cy = float(K[0, 0]), float(K[0, 2]), float(K[1, 2])
    x = Xv[:, 0] / Xv[:, 2]
    y = Xv[:, 1] / Xv[:, 2]
    rho = 1.0 / Xv[:, 2]
    u = f * x + cx
    v = f * y + cy
    sx1, sy1, sx2, sy2 = subject_box
    dx = np.maximum(0.0, np.maximum(sx1 - u, u - sx2))
    dy = np.maximum(0.0, np.maximum(sy1 - v, v - sy2))
    dist = np.hypot(dx, dy)
    scale_d = max(120.0, 0.12 * max(w, h))
    w_dist = 1.0 / (1.0 + (dist / scale_d) ** 2)

    rho_med = float(np.median(rho))
    mad_rho = float(np.median(np.abs(rho - rho_med))) * 1.4826
    delta = max(0.01 * abs(rho_med), 0.08 * mad_rho, 1e-6)
    A = np.column_stack([np.ones(len(x)), x, y])
    c3 = np.array([rho_med, 0.0, 0.0], dtype=np.float64)
    for _ in range(8):
        r = np.abs(A @ c3 - rho)
        hw = np.where(r <= delta, 1.0, delta / np.maximum(r, 1e-12))
        sw = np.sqrt(w_dist * hw)
        sol, _, _, _ = np.linalg.lstsq(A * sw[:, None], rho * sw, rcond=None)
        if np.all(np.isfinite(sol)):
            c3 = sol

    # Verify positive rho across subject ROI 5x5 grid.
    gx = (np.linspace(sx1, sx2, 5) - cx) / f
    gy = (np.linspace(sy1, sy2, 5) - cy) / f
    ggx, ggy = np.meshgrid(gx, gy)
    rho_roi = c3[0] + c3[1] * ggx + c3[2] * ggy
    if not np.all(np.isfinite(rho_roi)) or float(np.min(rho_roi)) <= 0.1 * abs(rho_med):
        c3 = np.array([rho_med, 0.0, 0.0], dtype=np.float64)

    near = dist <= 1.5 * scale_d
    rho_near = rho[near] if int(near.sum()) >= 5 else rho
    near_med = float(np.median(rho_near))
    spread = float((np.percentile(rho_near, 75) - np.percentile(rho_near, 25)) / max(abs(near_med), 1e-12))

    coef = np.array([c3[0], c3[1], c3[2], 0.0, 0.0, 0.0], dtype=np.float64)
    info = {
        "n_static_points": int(len(Xv)),
        "n_perimeter_points": int(near.sum()),
        "perimeter_rel_rho_iqr": spread,
        "rho_med": float(rho_med),
        "Z_med": float(1.0 / max(rho_med, 1e-12)),
        "Z_p5": float(np.percentile(Xv[:, 2], 5)),
        "Z_p95": float(np.percentile(Xv[:, 2], 95)),
    }
    return coef, info


# ---------------------------------------------------------------------------
# Stage 2.3: KG-IDR Pre-aligned ROI 2-level FB-ZNCC triplet tracking
# ---------------------------------------------------------------------------

def _subpixel_peak_match(
    template: np.ndarray,
    image: np.ndarray,
    guess: np.ndarray,
    radius: int,
    min_score: float,
    min_gap: float,
    min_std: float = 3.0,
) -> Optional[np.ndarray]:
    if not np.all(np.isfinite(guess)):
        return None
    if float(template.std()) < min_std:
        return None
    ph, pw = template.shape
    pr_x, pr_y = pw // 2, ph // 2
    ih, iw = image.shape
    x0 = max(0, int(round(guess[0])) - radius - pr_x)
    y0 = max(0, int(round(guess[1])) - radius - pr_y)
    x1 = min(iw, int(round(guess[0])) + radius + pr_x + 1)
    y1 = min(ih, int(round(guess[1])) + radius + pr_y + 1)
    if x1 - x0 < pw + 2 or y1 - y0 < ph + 2:
        return None
    response = cv2.matchTemplate(image[y0:y1, x0:x1], template, cv2.TM_CCOEFF_NORMED)
    _, score, _, (px, py) = cv2.minMaxLoc(response)
    if not np.isfinite(score) or score < min_score:
        return None
    if min_gap > 0.0:
        if not (0 < px < response.shape[1] - 1 and 0 < py < response.shape[0] - 1):
            return None
        a = response[py - 1:py + 2, px - 1:px + 2].astype(np.float64)
        grad = np.array([(a[1, 2] - a[1, 0]) * 0.5, (a[2, 1] - a[0, 1]) * 0.5])
        mixed = (a[2, 2] - a[2, 0] - a[0, 2] + a[0, 0]) * 0.25
        H = np.array([
            [a[1, 2] - 2.0 * a[1, 1] + a[1, 0], mixed],
            [mixed, a[2, 1] - 2.0 * a[1, 1] + a[0, 1]],
        ])
        if float(np.max(np.linalg.eigvalsh(H))) >= -1e-6:
            return None
        delta = np.linalg.solve(H, -grad)
        if np.any(np.abs(delta) > 1.0):
            return None
        r_ex = 5
        response[max(0, py - r_ex):py + r_ex + 1, max(0, px - r_ex):px + r_ex + 1] = -1.0
        if score - float(response.max()) < min_gap:
            return None
        pt = np.array([x0 + px + pr_x, y0 + py + pr_y], dtype=np.float64) + delta
    else:
        pt = np.array([x0 + px + pr_x, y0 + py + pr_y], dtype=np.float64)
    if pt[0] < pr_x + 1 or pt[0] >= iw - pr_x - 1 or pt[1] < pr_y + 1 or pt[1] >= ih - pr_y - 1:
        return None
    return pt


def _coarse_to_fine_fb_track(
    img_b: np.ndarray,
    img_t: np.ndarray,
    img_b_c: np.ndarray,
    img_t_c: np.ndarray,
    pt_b: np.ndarray,
    patch_sz: int,
    patch_c: int,
    scale_c: float,
    coarse_rad_c: int,
    fine_rad: int = 14,
) -> Optional[np.ndarray]:
    # Coarse level.
    pt_bc = pt_b * scale_c
    tpl_c = cv2.getRectSubPix(img_b_c, (patch_c, patch_c), (float(pt_bc[0]), float(pt_bc[1])))
    hit_c = _subpixel_peak_match(
        tpl_c, img_t_c, pt_bc, radius=coarse_rad_c, min_score=0.55, min_gap=0.0, min_std=2.0
    )
    if hit_c is None:
        return None
    guess_f = hit_c / scale_c

    # Fine level forward.
    tpl_f = cv2.getRectSubPix(img_b, (patch_sz, patch_sz), (float(pt_b[0]), float(pt_b[1])))
    hit_f = _subpixel_peak_match(
        tpl_f, img_t, guess_f, radius=fine_rad, min_score=0.78, min_gap=0.04, min_std=3.0
    )
    if hit_f is None:
        return None

    # Fine level reverse check.
    tpl_rev = cv2.getRectSubPix(img_t, (patch_sz, patch_sz), (float(hit_f[0]), float(hit_f[1])))
    back = _subpixel_peak_match(
        tpl_rev, img_b, pt_b, radius=6, min_score=0.78, min_gap=0.04, min_std=3.0
    )
    if back is None or float(np.linalg.norm(back - pt_b)) > 0.5:
        return None
    return hit_f


def _local_flow_coherence_mask(pts: np.ndarray, flows: np.ndarray) -> np.ndarray:
    n = len(pts)
    if n < 5:
        return np.ones(n, dtype=bool)
    keep = np.ones(n, dtype=bool)
    k = min(15, n - 1)
    for i in range(n):
        d2 = np.sum((pts - pts[i]) ** 2, axis=1)
        d2[i] = np.inf
        nn = np.argpartition(d2, k)[:k]
        med = np.median(flows[nn], axis=0)
        devs = np.linalg.norm(flows[nn] - med, axis=1)
        mad = 1.4826 * float(np.median(np.abs(devs - np.median(devs))))
        thr = max(12.0, 4.0 * mad)
        if float(np.linalg.norm(flows[i] - med)) > thr:
            keep[i] = False
    return keep


def _prealign_subject_roi(
    gray: np.ndarray,
    sensor_excl_raw: np.ndarray,
    K: np.ndarray,
    D: np.ndarray,
    c_static: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    roi_xyxy: Tuple[int, int, int, int],
) -> Tuple[np.ndarray, np.ndarray]:
    h, w = gray.shape
    rx0, ry0, rx1, ry1 = roi_xyxy
    rw, rh = rx1 - rx0, ry1 - ry0
    mx, my = build_inverse_depth_remap(rw, rh, K, D, c_static, R, t, offset_xy=(rx0, ry0))
    warped = cv2.remap(
        gray, mx, my, interpolation=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )
    valid = (mx >= 2.0) & (mx <= w - 3.0) & (my >= 2.0) & (my <= h - 3.0)
    if np.any(sensor_excl_raw):
        sx = np.clip(np.rint(mx).astype(np.int32), 0, w - 1)
        sy = np.clip(np.rint(my).astype(np.int32), 0, h - 1)
        valid &= sensor_excl_raw[sy, sx] == 0
    return warped, (valid.astype(np.uint8) * 255)


def _points_to_cam_rays(
    uv_pre: np.ndarray, K: np.ndarray, c_static: np.ndarray, R: np.ndarray, t: np.ndarray
) -> np.ndarray:
    f, cx, cy = float(K[0, 0]), float(K[0, 2]), float(K[1, 2])
    x0 = (uv_pre[:, 0] - cx) / f
    y0 = (uv_pre[:, 1] - cy) / f
    rho0 = eval_rho(c_static, x0, y0)
    # Xk = R @ [x0, y0, 1] + rho0 * t
    rays0 = np.column_stack([x0, y0, np.ones_like(x0)])
    Xk = (R @ rays0.T).T + rho0[:, None] * t.reshape(1, 3)
    z = np.maximum(Xk[:, 2], 1e-8)
    return np.column_stack([Xk[:, 0] / z, Xk[:, 1] / z, np.ones_like(z)])


def select_jump_triplets(
    order_orig: List[int],
    tau: np.ndarray,
    K: np.ndarray,
    c_static: np.ndarray,
    Rs: List[np.ndarray],
    ts: List[np.ndarray],
    subject_box: Box,
    min_jump_px: float = 8.0,
) -> List[Tuple[int, int, int, float, float, float]]:
    """Select chronological triplets (ca, cb, cc, alpha, beta, s_trip_center) with jump >= min_jump_px."""
    n = len(order_orig)
    if n < 3:
        return []
    inv_map = {orig_i: int_i for int_i, orig_i in enumerate(order_orig)}
    f, cx, cy = float(K[0, 0]), float(K[0, 2]), float(K[1, 2])
    xs = (0.5 * (subject_box[0] + subject_box[2]) - cx) / f
    ys = (0.5 * (subject_box[1] + subject_box[3]) - cy) / f
    rho_s = float(eval_rho(c_static, xs, ys))
    Cs = [_cam_center(Rs[k], ts[k]) for k in range(n)]
    bs = [np.array([xs * C[2] - C[0], ys * C[2] - C[1]], dtype=np.float64) for C in Cs]

    def collect(stride: int):
        out = []
        for t in range(stride, n - stride):
            oa, ob, oc = t - stride, t, t + stride
            dt = float(tau[oc] - tau[oa])
            if dt <= 1e-12:
                continue
            alpha = float(tau[oc] - tau[ob]) / dt
            beta = float(tau[ob] - tau[oa]) / dt
            ca, cb, cc = inv_map[oa], inv_map[ob], inv_map[oc]
            p_trip = bs[cb] - alpha * bs[ca] - beta * bs[cc]
            s_trip = f * abs(rho_s) * float(np.linalg.norm(p_trip))
            if s_trip >= min_jump_px:
                out.append((ca, cb, cc, alpha, beta, s_trip))
        return out

    triplets = collect(1)
    if not triplets and n >= 5:
        triplets = collect(2)
    return triplets


def track_kinematic_triplets(
    grays: List[np.ndarray],
    order_orig: List[int],
    orig_names: List[str],
    tau: np.ndarray,
    K: np.ndarray,
    D: np.ndarray,
    c_static: np.ndarray,
    Rs: List[np.ndarray],
    ts: List[np.ndarray],
    subject_poly: Polygon,
    sensor_polys: List[Polygon],
    scene_polys: List[Polygon],
    cancel_check: Optional[Callable[[], None]] = None,
) -> Tuple[List[Dict], List[Dict]]:
    """Track subject interior Shi-Tomasi corners across high-jump triplets."""
    h, w = grays[0].shape
    sx1 = min(p[0] for p in subject_poly)
    sy1 = min(p[1] for p in subject_poly)
    sx2 = max(p[0] for p in subject_poly)
    sy2 = max(p[1] for p in subject_poly)
    subject_box = (sx1, sy1, sx2, sy2)

    triplets = select_jump_triplets(order_orig, tau, K, c_static, Rs, ts, subject_box, min_jump_px=8.0)
    if not triplets:
        return [], []

    pad = max(48, int(0.04 * w))
    rx0, ry0 = max(0, sx1 - pad), max(0, sy1 - pad)
    rx1, ry1 = min(w, sx2 + pad), min(h, sy2 + pad)
    rw, rh = rx1 - rx0, ry1 - ry0
    roi_xyxy = (rx0, ry0, rx1, ry1)

    patch_sz = 31 if min(w, h) >= 900 else 21
    patch_r = patch_sz // 2
    scale_c = 0.5 if max(rw, rh) <= 1200 else 0.25
    patch_c = max(7, int(round(patch_sz * scale_c)))
    if patch_c % 2 == 0:
        patch_c += 1
    coarse_rad_c = max(8, int(np.ceil(max(64, int(0.04 * w)) * scale_c)))

    sensor_excl_raw = np.zeros((h, w), dtype=np.uint8)
    for p in sensor_polys:
        _fill_poly(sensor_excl_raw, p, 255)

    # Interior subject mask in ROI (excluding scene_polys).
    sub_mask_roi = np.zeros((rh, rw), dtype=np.uint8)
    poly_shift = np.asarray(subject_poly, dtype=np.int32) - np.array([rx0, ry0], dtype=np.int32)
    cv2.fillPoly(sub_mask_roi, [poly_shift], 255)
    for p in scene_polys:
        ps = np.asarray(p, dtype=np.int32) - np.array([rx0, ry0], dtype=np.int32)
        cv2.fillPoly(sub_mask_roi, [ps], 0)
    er = max(12, patch_r + 2)
    eker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * er + 1, 2 * er + 1))
    sub_eroded = cv2.erode(sub_mask_roi, eker, borderType=cv2.BORDER_CONSTANT, borderValue=0)

    # Cache pre-aligned subject ROIs.
    roi_cache: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    used_cams = sorted({c for tr in triplets for c in tr[:3]})
    for c in used_cams:
        if cancel_check:
            cancel_check()
        wr, val = _prealign_subject_roi(grays[c], sensor_excl_raw, K, D, c_static, Rs[c], ts[c], roi_xyxy)
        wr_c = cv2.resize(wr, (max(patch_c + 4, int(round(rw * scale_c))), max(patch_c + 4, int(round(rh * scale_c)))), interpolation=cv2.INTER_AREA)
        roi_cache[c] = (wr, wr_c, val)

    f, cx, cy = float(K[0, 0]), float(K[0, 2]), float(K[1, 2])
    Cs = [_cam_center(Rs[k], ts[k]) for k in range(len(grays))]
    min_dist = max(12, min(rw, rh) // 45)
    obs_list: List[Dict] = []
    trip_info: List[Dict] = []

    for ca, cb, cc, alpha, beta, s_trip_c in triplets:
        if cancel_check:
            cancel_check()
        im_a, im_ac, va = roi_cache[ca]
        im_b, im_bc, vb = roi_cache[cb]
        im_c, im_cc, vc = roi_cache[cc]
        joint_v = cv2.bitwise_and(cv2.bitwise_and(va, vb), vc)
        mask_b = cv2.bitwise_and(sub_eroded, cv2.erode(joint_v, eker, borderType=cv2.BORDER_CONSTANT, borderValue=0))
        if int(cv2.countNonZero(mask_b)) < 100:
            continue

        # 6x6 grid-balanced Shi-Tomasi corners (up to 16 per cell).
        corners_all: List[np.ndarray] = []
        gx, gy = 6, 6
        cw, ch = rw // gx, rh // gy
        for iy in range(gy):
            for ix in range(gx):
                x0, x1 = ix * cw, rw if ix == gx - 1 else (ix + 1) * cw
                y0, y1 = iy * ch, rh if iy == gy - 1 else (iy + 1) * ch
                mc = mask_b[y0:y1, x0:x1]
                if mc.mean() < 2.0:
                    continue
                pts = cv2.goodFeaturesToTrack(
                    im_b[y0:y1, x0:x1], maxCorners=16, qualityLevel=0.01,
                    minDistance=min_dist, mask=mc, blockSize=7,
                )
                if pts is not None:
                    pts = pts.reshape(-1, 2).astype(np.float64)
                    pts[:, 0] += x0
                    pts[:, 1] += y0
                    corners_all.append(pts)
        if not corners_all:
            continue
        pts_b = np.vstack(corners_all)

        # Actual coarse-to-fine scale (may differ slightly due to rounding floor).
        sc_x = im_bc.shape[1] / float(rw)
        sc_y = im_bc.shape[0] / float(rh)
        sc_eff = 0.5 * (sc_x + sc_y)

        tracked_a, tracked_b, tracked_c = [], [], []
        for pb in pts_b:
            pa = _coarse_to_fine_fb_track(im_b, im_a, im_bc, im_ac, pb, patch_sz, patch_c, sc_eff, coarse_rad_c, 14)
            if pa is None:
                continue
            pc = _coarse_to_fine_fb_track(im_b, im_c, im_bc, im_cc, pb, patch_sz, patch_c, sc_eff, coarse_rad_c, 14)
            if pc is None:
                continue
            tracked_a.append(pa)
            tracked_b.append(pb)
            tracked_c.append(pc)

        if len(tracked_b) < 3:
            continue
        pa_arr = np.asarray(tracked_a, dtype=np.float64)
        pb_arr = np.asarray(tracked_b, dtype=np.float64)
        pc_arr = np.asarray(tracked_c, dtype=np.float64)

        coh = _local_flow_coherence_mask(pb_arr, pa_arr - pb_arr) & _local_flow_coherence_mask(pb_arr, pc_arr - pb_arr)
        pa_arr = pa_arr[coh] + np.array([rx0, ry0])
        pb_arr = pb_arr[coh] + np.array([rx0, ry0])
        pc_arr = pc_arr[coh] + np.array([rx0, ry0])
        if len(pb_arr) == 0:
            continue

        da = _points_to_cam_rays(pa_arr, K, c_static, Rs[ca], ts[ca])
        db = _points_to_cam_rays(pb_arr, K, c_static, Rs[cb], ts[cb])
        dc = _points_to_cam_rays(pc_arr, K, c_static, Rs[cc], ts[cc])

        x_ref = (pb_arr[:, 0] - cx) / f
        y_ref = (pb_arr[:, 1] - cy) / f
        Ca, Cb, Cc = Cs[ca], Cs[cb], Cs[cc]
        ba = np.column_stack([x_ref * Ca[2] - Ca[0], y_ref * Ca[2] - Ca[1]])
        bb = np.column_stack([x_ref * Cb[2] - Cb[0], y_ref * Cb[2] - Cb[1]])
        bc = np.column_stack([x_ref * Cc[2] - Cc[0], y_ref * Cc[2] - Cc[1]])
        p_vec = bb - alpha * ba - beta * bc
        p_norm = np.linalg.norm(p_vec, axis=1)
        rho_pts = eval_rho(c_static, x_ref, y_ref)
        s_pts = f * np.abs(rho_pts) * p_norm

        kept_trip = 0
        for i in range(len(pb_arr)):
            if p_norm[i] < 1e-9 or s_pts[i] < 2.0:
                continue
            obs_list.append({
                "ca": ca, "cb": cb, "cc": cc,
                "alpha": alpha, "beta": beta,
                "da": da[i], "db": db[i], "dc": dc[i],
                "u_ref": pb_arr[i, 0], "v_ref": pb_arr[i, 1],
                "x_ref": x_ref[i], "y_ref": y_ref[i],
                "e_hat": p_vec[i] / p_norm[i],
                "s_trip": float(s_pts[i]),
            })
            kept_trip += 1
        trip_info.append({
            "triplet": f"{orig_names[order_orig[ca]]}-{orig_names[order_orig[cb]]}-{orig_names[order_orig[cc]]}",
            "s_trip_center_px": float(s_trip_c),
            "alpha": float(alpha),
            "beta": float(beta),
            "n_tracks": kept_trip,
        })

    return obs_list, trip_info


# ---------------------------------------------------------------------------
# Stage 2.3 (cont.): Exact ray-surface matched-filter kinematic LM solver
# ---------------------------------------------------------------------------

def fit_kinematic_inverse_depth_surface(
    obs_list: List[Dict],
    c_static: np.ndarray,
    K: np.ndarray,
    Rs: List[np.ndarray],
    ts: List[np.ndarray],
    subject_poly: Polygon,
) -> Tuple[np.ndarray, Dict]:
    """Fit exact 3-DOF plane or 6-DOF curved inverse-depth surface via KG-IDR."""
    f, cx, cy = float(K[0, 0]), float(K[0, 2]), float(K[1, 2])
    n_obs = len(obs_list)
    unique_cams = sorted({o[k] for o in obs_list for k in ("ca", "cb", "cc")})

    da = np.asarray([o["da"] for o in obs_list], dtype=np.float64)
    db = np.asarray([o["db"] for o in obs_list], dtype=np.float64)
    dc = np.asarray([o["dc"] for o in obs_list], dtype=np.float64)
    ca_arr = np.asarray([o["ca"] for o in obs_list], dtype=np.int32)
    cb_arr = np.asarray([o["cb"] for o in obs_list], dtype=np.int32)
    cc_arr = np.asarray([o["cc"] for o in obs_list], dtype=np.int32)
    alpha = np.asarray([o["alpha"] for o in obs_list], dtype=np.float64)
    beta = np.asarray([o["beta"] for o in obs_list], dtype=np.float64)
    e_hat = np.asarray([o["e_hat"] for o in obs_list], dtype=np.float64)
    uv_ref = np.asarray([[o["u_ref"], o["v_ref"]] for o in obs_list], dtype=np.float64)
    max_parallax_px = float(np.max([o["s_trip"] for o in obs_list]))

    # Precompute world-frame rays v = R_k^T d_k and optical centers C_k.
    va = np.empty_like(da)
    vb = np.empty_like(db)
    vc = np.empty_like(dc)
    Ca_w = np.empty_like(da)
    Cb_w = np.empty_like(db)
    Cc_w = np.empty_like(dc)
    Cs = {c: _cam_center(Rs[c], ts[c]) for c in unique_cams}
    for c in unique_cams:
        RcT = Rs[c].T
        Cc = Cs[c]
        ma = ca_arr == c
        if np.any(ma):
            va[ma] = (RcT @ da[ma].T).T
            Ca_w[ma] = Cc
        mb = cb_arr == c
        if np.any(mb):
            vb[mb] = (RcT @ db[mb].T).T
            Cb_w[mb] = Cc
        mc = cc_arr == c
        if np.any(mc):
            vc[mc] = (RcT @ dc[mc].T).T
            Cc_w[mc] = Cc

    def _intersect_pre(C_w: np.ndarray, v: np.ndarray, c6: np.ndarray):
        n_c = np.array([c6[1], c6[2], c6[0]], dtype=np.float64)
        denom = v @ n_c
        num = 1.0 - (C_w @ n_c)
        ok = np.abs(denom) > 1e-12
        lam = np.where(ok, num / np.where(ok, denom, 1.0), -1.0)
        if abs(c6[3]) + abs(c6[4]) + abs(c6[5]) > 1e-15:
            for _ in range(4):
                X = C_w + lam[:, None] * v
                Z = X[:, 2]
                ok_z = ok & (Z > 1e-8)
                Zs = np.where(ok_z, Z, 1.0)
                x = X[:, 0] / Zs
                y = X[:, 1] / Zs
                rho = c6[0] + c6[1] * x + c6[2] * y + c6[3] * x * x + c6[4] * x * y + c6[5] * y * y
                rx = c6[1] + 2.0 * c6[3] * x + c6[4] * y
                ry = c6[2] + c6[4] * x + 2.0 * c6[5] * y
                F = Z * rho - 1.0
                Fp = v[:, 2] * rho + rx * (v[:, 0] - x * v[:, 2]) + ry * (v[:, 1] - y * v[:, 2])
                step_ok = ok_z & (np.abs(Fp) > 1e-12)
                delta = np.where(step_ok, F / np.where(step_ok, Fp, 1.0), 0.0)
                lam = lam - np.clip(delta, -0.5 * np.maximum(np.abs(lam), 1.0), 0.5 * np.maximum(np.abs(lam), 1.0))
                ok &= step_ok
        X = C_w + lam[:, None] * v
        ok &= np.all(np.isfinite(X), axis=1) & (X[:, 2] > 1e-8)
        Zs = np.where(ok, X[:, 2], 1.0)
        uv = np.column_stack([f * X[:, 0] / Zs + cx, f * X[:, 1] / Zs + cy])
        return uv, ok

    def eval_r_kin(c6: np.ndarray) -> np.ndarray:
        ua, oka = _intersect_pre(Ca_w, va, c6)
        ub, okb = _intersect_pre(Cb_w, vb, c6)
        uc, okc = _intersect_pre(Cc_w, vc, c6)
        ok = oka & okb & okc
        d2 = ub - alpha[:, None] * ua - beta[:, None] * uc
        r = np.sum(d2 * e_hat, axis=1)
        return np.where(ok & np.isfinite(r), r, 100.0)

    # 9-point weak static-anchor prior across subject bounding box.
    sx1 = min(p[0] for p in subject_poly)
    sy1 = min(p[1] for p in subject_poly)
    sx2 = max(p[0] for p in subject_poly)
    sy2 = max(p[1] for p in subject_poly)
    gx = (np.linspace(sx1, sx2, 3) - cx) / f
    gy = (np.linspace(sy1, sy2, 3) - cy) / f
    agx, agy = np.meshgrid(gx, gy)
    ax_p, ay_p = agx.ravel(), agy.ravel()
    rho_anchor_ref = eval_rho(c_static, ax_p, ay_p)
    rho_med_ref = float(np.median(rho_anchor_ref))
    w_anchor = 0.08 * np.sqrt(float(n_obs)) / 9.0

    # ROI 7x7 grid for strict positivity/boundedness verification of 6-DOF upgrade.
    vgx = (np.linspace(sx1, sx2, 7) - cx) / f
    vgy = (np.linspace(sy1, sy2, 7) - cy) / f
    vggx, vggy = np.meshgrid(vgx, vgy)

    r_static = eval_r_kin(c_static)
    static_med = float(np.median(np.abs(r_static)))

    def res_3(c3):
        c6 = np.array([c3[0], c3[1], c3[2], 0.0, 0.0, 0.0], dtype=np.float64)
        rk = eval_r_kin(c6)
        ra = w_anchor * (eval_rho(c6, ax_p, ay_p) - rho_anchor_ref) * max_parallax_px
        return np.concatenate([rk, ra])

    opt3 = least_squares(res_3, c_static[:3], loss="soft_l1", f_scale=1.5, x_scale="jac", max_nfev=150)
    c_plane = np.array([opt3.x[0], opt3.x[1], opt3.x[2], 0.0, 0.0, 0.0], dtype=np.float64)
    r_plane = eval_r_kin(c_plane)
    plane_med = float(np.median(np.abs(r_plane)))
    plane_p90 = float(np.percentile(np.abs(r_plane), 90))

    inliers = np.abs(r_plane) < 3.0
    n_inliers = int(inliers.sum())
    sub_area = float(cv2.contourArea(np.asarray(subject_poly, dtype=np.float32)))
    if n_inliers >= 3 and sub_area > 1.0:
        hull_area = float(cv2.contourArea(cv2.convexHull(uv_ref[inliers].astype(np.float32))))
        coverage = hull_area / sub_area
    else:
        coverage = 0.0

    # 3-DOF validity check.
    rho_plane_grid = eval_rho(c_plane, vggx, vggy)
    if not np.all(np.isfinite(rho_plane_grid)) or float(np.min(rho_plane_grid)) <= 1e-8:
        c_plane = c_static.copy()
        r_plane = r_static
        plane_med = static_med
        plane_p90 = float(np.percentile(np.abs(r_plane), 90))
        inliers = np.abs(r_plane) < 3.0
        n_inliers = int(inliers.sum())

    model_used = "kg_idr_plane"
    c_opt = c_plane
    r_opt = r_plane
    med_opt = plane_med
    p90_opt = plane_p90

    # 6-DOF upgrade gate.
    if n_inliers >= 60 and coverage >= 0.25:
        rho_med_pl = float(np.median(eval_rho(c_plane, ax_p, ay_p)))
        denom_curv = max(abs(rho_med_pl), 1e-6)

        def res_6(c6):
            rk = eval_r_kin(c6)
            ra = w_anchor * (eval_rho(c6, ax_p, ay_p) - rho_anchor_ref) * max_parallax_px
            rc = 0.5 * c6[3:6] / denom_curv
            return np.concatenate([rk, ra, rc])

        opt6 = least_squares(res_6, c_plane, loss="soft_l1", f_scale=1.5, x_scale="jac", max_nfev=180)
        c_quad = opt6.x.copy()
        rho_quad_grid = eval_rho(c_quad, vggx, vggy)
        grid_ok = (
            np.all(np.isfinite(rho_quad_grid))
            and float(np.min(rho_quad_grid)) >= 0.30 * abs(rho_med_pl)
            and float(np.max(rho_quad_grid)) <= 2.50 * abs(rho_med_pl)
        )
        if grid_ok:
            r_quad = eval_r_kin(c_quad)
            quad_med = float(np.median(np.abs(r_quad)))
            quad_p90 = float(np.percentile(np.abs(r_quad), 90))
            med_improved = quad_med <= 0.88 * plane_med and (plane_med - quad_med) >= 0.15
            p90_improved = quad_med <= 0.88 * plane_med and quad_p90 <= 0.75 * plane_p90 and (plane_p90 - quad_p90) >= 0.50
            if med_improved or p90_improved:
                model_used = "kg_idr_quadratic"
                c_opt = c_quad
                r_opt = r_quad
                med_opt = quad_med
                p90_opt = quad_p90
                n_inliers = int(np.sum(np.abs(r_opt) < 3.0))

    info = {
        "model": model_used,
        "n_triplets": int(n_obs),
        "n_inliers": int(n_inliers),
        "inlier_coverage_frac": float(coverage),
        "kinematic_med_px": float(med_opt),
        "kinematic_p90_px": float(p90_opt),
        "plane_kinematic_med_px": float(plane_med),
        "static_plane_med_px": float(static_med),
        "inverse_depth_coef": c_opt.tolist(),
        "static_inverse_depth_coef": c_static.tolist(),
        "subject_used_for_pose": False,
        "max_parallax_px": float(max_parallax_px),
    }
    return c_opt, info


# ---------------------------------------------------------------------------
# Combined pure image-only pipeline entry point
# ---------------------------------------------------------------------------

def run_image_only_calibration(
    image_paths: Sequence[str],
    grays: List[np.ndarray],
    order_orig: List[int],
    orig_names: List[str],
    subject_poly: Polygon,
    sensor_polys: List[Polygon],
    scene_polys: List[Polygon],
    f_init: float,
    k1_init: float,
    k2_init: float,
    progress_cb: Callable[[int, str], None],
    log_cb: Callable[[str], None],
    cancel_check: Callable[[], None],
) -> Dict:
    """Execute complete pure image-only Stage 1 + Stage 2 calibration."""
    n_cams = len(grays)
    h, w = grays[0].shape

    # Focal length initialization: explicit -> EXIF -> proportional default.
    if f_init and f_init > 0:
        f_start = float(f_init)
        f_src = "user"
    else:
        exif_f = read_exif_focal_px(image_paths[order_orig[0]], w)
        if exif_f is not None:
            f_start = exif_f
            f_src = "exif"
        else:
            f_start = float(2200.0 * w / 3840.0)
            f_src = "default"
    log_cb(f"焦距初值: f={f_start:.1f} px ({f_src})")

    # Stage 1.1: Subject-excluded affine coarse alignment & strict static masks.
    progress_cb(8, "正在执行主体隔离仿射粗对齐...")
    cancel_check()
    _, shifts, static_masks = estimate_coarse_affine_and_masks(
        grays, subject_poly, sensor_polys, scene_polys
    )
    for k in range(1, n_cams):
        log_cb(f"  粗位移 {orig_names[order_orig[k]]}: dx={shifts[k][0]:+.1f} px, dy={shifts[k][1]:+.1f} px")

    # Stage 1.2: Grid-balanced scale-aware RootSIFT.
    progress_cb(16, "正在提取静态区域空间均衡 RootSIFT 特征...")
    kpts_raw, des_list, kpts_sizes = [], [], []
    for k in range(n_cams):
        cancel_check()
        pts, des, sz = extract_grid_rootsift_with_size(grays[k], static_masks[k], nx=8, ny=5, per_cell=450)
        kpts_raw.append(pts)
        des_list.append(des)
        kpts_sizes.append(sz)
        log_cb(f"  静态特征 {orig_names[order_orig[k]]}: {len(pts)} 点（掩膜有效面积 {100.0*(static_masks[k]>0).mean():.1f}%）")

    # Quick k1 epipolar pre-check.
    k1_start, k2_start, dist_info = select_initial_distortion(
        kpts_raw, des_list, w, h, f_start, k1_init, k2_init, shifts
    )
    if dist_info.get("switched"):
        log_cb(
            f"畸变初值预检: k1={k1_init:+.3f}->{k1_start:+.3f}, k2={k2_init:+.3f}->{k2_start:+.3f} "
            f"（极线误差 {dist_info['init_med80_px']:.2f}->{dist_info['best_med80_px']:.2f} px）"
        )

    # Stage 1.3: 3-way regime selection + static calibration.
    progress_cb(28, "正在执行静态特征匹配、几何模式判定与鲁棒平差...")
    cancel_check()
    cal = calibrate_cameras_static(
        grays, kpts_raw, des_list, kpts_sizes, f_start, k1_start, k2_start, log_cb, cancel_check
    )
    cal["shifts"] = shifts
    cal["distortion_precheck"] = dist_info
    regime = cal["regime"]

    if regime in ("pure_rotation", "planar_static_homography"):
        cal["inverse_depth_coef"] = None
        cal["surface_metrics"] = {
            "model": regime,
            "subject_used_for_pose": False,
            "subject_used_for_estimation": False,
            "surface_error_px": None,
            "distortion_precheck": dist_info,
        }
        return cal

    # Stage 2: Inverse-depth reference surface recovery (for 3d_static_ba).
    progress_cb(60, "正在恢复参考反深度曲面 (KG-IDR)...")
    cancel_check()
    K_opt, D_opt = cal["K"], cal["D"]
    Rs_opt, ts_opt = cal["Rs"], cal["ts"]
    sx1 = min(p[0] for p in subject_poly)
    sy1 = min(p[1] for p in subject_poly)
    sx2 = max(p[0] for p in subject_poly)
    sy2 = max(p[1] for p in subject_poly)
    subject_box = (sx1, sy1, sx2, sy2)

    c_static, static_info = fit_static_inverse_depth_plane(cal["X_ba"], K_opt, subject_box, w, h)
    tau, tau_src = extract_epoch_timestamps(image_paths)
    log_cb(
        f"纯静态边界反深度平面: Z_med={static_info['Z_med']:.3f}, "
        f"周边深度离散度(IQR/med)={static_info['perimeter_rel_rho_iqr']:.3f}; 时间戳来源={tau_src}"
    )

    obs_list, trip_info = track_kinematic_triplets(
        grays, order_orig, orig_names, tau, K_opt, D_opt, c_static, Rs_opt, ts_opt,
        subject_poly, sensor_polys, scene_polys, cancel_check=cancel_check,
    )

    if len(obs_list) >= 15:
        progress_cb(68, f"正在求解 KG-IDR 运动-几何分离参考面（{len(obs_list)} 条三帧轨迹）...")
        cancel_check()
        c_opt, surf_info = fit_kinematic_inverse_depth_surface(
            obs_list, c_static, K_opt, Rs_opt, ts_opt, subject_poly
        )
        surf_info["triplets_used"] = trip_info
        surf_info["timestamp_source"] = tau_src
        surf_info["static_boundary"] = static_info
        surf_info["subject_used_for_estimation"] = True
        surf_info["surface_error_px"] = surf_info["kinematic_med_px"]
        surf_info["distortion_precheck"] = dist_info
        log_cb(
            f"KG-IDR 完成 ({surf_info['model']}): 轨迹={surf_info['n_triplets']}（内点={surf_info['n_inliers']}, "
            f"覆盖率={100*surf_info['inlier_coverage_frac']:.1f}%），"
            f"运动学残差中位={surf_info['kinematic_med_px']:.3f} px（P90={surf_info['kinematic_p90_px']:.3f} px，"
            f"静态边界平面={surf_info['static_plane_med_px']:.3f} px）"
        )
    else:
        c_opt = c_static
        reason = "仅 2 帧无法构成三帧运动学约束" if n_cams < 3 else f"有效三帧跳变轨迹不足 ({len(obs_list)} < 15)"
        log_cb(
            f"提示：{reason}，回退为纯静态边界反深度平面（未使用主体变形；"
            f"静态周边相对离散度 IQR/med={static_info['perimeter_rel_rho_iqr']:.3f}）。"
        )
        surf_info = {
            "model": "static_boundary_plane",
            "fallback_reason": reason,
            "n_triplets": int(len(obs_list)),
            "triplets_used": trip_info,
            "timestamp_source": tau_src,
            "static_boundary": static_info,
            "inverse_depth_coef": c_opt.tolist(),
            "subject_used_for_pose": False,
            "subject_used_for_estimation": False,
            "surface_error_px": None,
            "distortion_precheck": dist_info,
        }

    cal["inverse_depth_coef"] = c_opt
    cal["surface_metrics"] = surf_info
    return cal
