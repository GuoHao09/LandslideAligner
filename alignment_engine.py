"""Reusable, thread-safe image alignment engine for landslide DIC sequences.

Supports:
  1. 3D Static-BA + 6-parameter Smooth Quadratic Reference Surface alignment (recommended):
     eliminates camera rotation, 3D translation parallax, and radial distortion while
     preserving 100% of real landslide deformation / creep.
  2. Fast 2D Static-Background Homography alignment (when camera baseline is negligible).

All image I/O is Unicode-safe on Windows (supports Chinese folder/file names).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from displacement_report import displacement_scale, export_displacement_report, measure_displacements

plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}

Box = Tuple[int, int, int, int]  # (x1, y1, x2, y2)
Point = Tuple[int, int]  # (x, y)
Polygon = List[Point]


class CancelledError(Exception):
    """Raised when the user cancels a running alignment task."""


def natural_sort_key(path: str | Path) -> List:
    name = Path(path).name
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", name)]


def cv_imread(path: str | Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
    p = Path(path)
    data = np.fromfile(str(p), dtype=np.uint8)
    img = cv2.imdecode(data, flags)
    if img is None:
        raise FileNotFoundError(f"无法读取图像文件: {p}")
    return img


def cv_imwrite(path: str | Path, img: np.ndarray, fmt: str = "png") -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ext = "." + fmt.lower().lstrip(".")
    if ext in (".png",):
        params = [cv2.IMWRITE_PNG_COMPRESSION, 3]
    elif ext in (".jpg", ".jpeg"):
        params = [cv2.IMWRITE_JPEG_QUALITY, 95]
    elif ext in (".tif", ".tiff"):
        params = []
    else:
        ext = ".png"
        params = [cv2.IMWRITE_PNG_COMPRESSION, 3]
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        raise RuntimeError(f"图像编码失败: {p}")
    buf.tofile(str(p))


def normalize_box(box: Optional[Box], w: int, h: int) -> Optional[Box]:
    if box is None:
        return None
    x1, y1, x2, y2 = box
    x1, x2 = sorted((int(round(x1)), int(round(x2))))
    y1, y2 = sorted((int(round(y1)), int(round(y2))))
    x1 = max(0, min(w - 1, x1))
    x2 = max(0, min(w, x2))
    y1 = max(0, min(h - 1, y1))
    y2 = max(0, min(h, y2))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    return (x1, y1, x2, y2)


def box_to_polygon(box: Box) -> Polygon:
    x1, y1, x2, y2 = box
    return [(int(x1), int(y1)), (int(x2), int(y1)), (int(x2), int(y2)), (int(x1), int(y2))]


def polygon_area(poly: Sequence[Tuple[float, float]]) -> float:
    n = len(poly)
    if n < 3:
        return 0.0
    s = 0.0
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return 0.5 * abs(s)


def polygon_bbox(poly: Polygon) -> Box:
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return (min(xs), min(ys), max(xs), max(ys))


def normalize_polygon(
    poly: Optional[Sequence[Tuple[float, float]]],
    w: int,
    h: int,
) -> Optional[Polygon]:
    if poly is None or len(poly) < 3:
        return None
    pts: Polygon = []
    for raw in poly:
        x = max(0, min(w, int(round(raw[0]))))
        y = max(0, min(h, int(round(raw[1]))))
        if not pts or pts[-1] != (x, y):
            pts.append((x, y))
    if len(pts) >= 2 and pts[-1] == pts[0]:
        pts.pop()
    if len(pts) < 3:
        return None
    x1, y1, x2, y2 = polygon_bbox(pts)
    if x2 - x1 < 4 or y2 - y1 < 4 or polygon_area(pts) < 16.0:
        return None
    return pts


def is_axis_aligned_rect(poly: Polygon) -> Optional[Box]:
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


def default_boxes_for_size(w: int, h: int) -> Dict:
    """Return exact verified default boxes for 3840x2160, or proportional defaults otherwise."""
    if w == 3840 and h == 2160:
        return {
            "subject_box": (1140, 175, 2690, 1965),
            "sensor_mask_boxes": [(0, 0, 1560, 235)],
            "scene_mask_boxes": [
                (2660, 210, 3220, 1280),
                (940, 200, 1180, 620),
            ],
            "roi_crop_box": None,
        }
    return {
        "subject_box": (int(0.30 * w), int(0.08 * h), int(0.70 * w), int(0.91 * h)),
        "sensor_mask_boxes": [(0, 0, int(0.41 * w), int(0.11 * h))],
        "scene_mask_boxes": [],
        "roi_crop_box": None,
    }


def make_downscaled_rgb(img_bgr: np.ndarray, max_edge: int = 1400) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    scale = min(1.0, max_edge / max(h, w))
    if scale < 1.0:
        nw = max(1, int(round(w * scale)))
        nh = max(1, int(round(h * scale)))
        img_bgr = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def make_anaglyph_rgb(ref_rgb: np.ndarray, mov_rgb: np.ndarray) -> np.ndarray:
    r = cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2GRAY)
    c = cv2.cvtColor(mov_rgb, cv2.COLOR_RGB2GRAY)
    return np.stack([r, c, c], axis=2)


@dataclass
class AlignConfig:
    image_paths: List[str]
    ref_index: int = 0
    mode: str = "3d_surface"  # "3d_surface" | "2d_homography"
    subject_box: Optional[Box] = None
    sensor_mask_boxes: List[Box] = field(default_factory=list)
    scene_mask_boxes: List[Box] = field(default_factory=list)
    subject_polygon: Optional[Polygon] = None
    sensor_mask_polygons: List[Polygon] = field(default_factory=list)
    scene_mask_polygons: List[Polygon] = field(default_factory=list)
    roi_crop_box: Optional[Box] = None
    f_init: float = 0.0  # 0 -> auto (2200 * w / 3840)
    k1_init: float = -0.09
    k2_init: float = 0.005
    output_dir: str = ""
    export_format: str = "png"  # "png" | "tif" | "jpg"
    export_full: bool = True
    export_roi: bool = True
    export_anaglyph: bool = True
    export_gif: bool = False
    export_metadata: bool = True
    export_displacement: bool = True
    displacement_unit: str = "px"
    calibration_pixel_length: float = 0.0
    calibration_physical_length: float = 0.0


@dataclass
class AlignmentResult:
    mode_used: str
    output_dir: str
    image_names: List[str]
    ref_index: int
    full_size: Tuple[int, int]
    roi_crop_xyxy: Tuple[int, int, int, int]
    roi_size: Tuple[int, int]
    exported_full_paths: List[str]
    exported_roi_paths: List[str]
    anaglyph_png: Optional[str]
    anaglyph_pdf: Optional[str]
    gif_path: Optional[str]
    metadata_path: Optional[str]
    npz_path: Optional[str]
    per_frame_metrics: List[Dict]
    surface_metrics: Dict
    summary_text: str
    displacement_report_paths: Dict[str, str] = field(default_factory=dict)
    displacement_metrics: List[Dict] = field(default_factory=list)
    preview_full_rgb: List[np.ndarray] = field(default_factory=list)
    preview_roi_rgb: List[np.ndarray] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Computer-vision & photogrammetry helpers
# ---------------------------------------------------------------------------

def _undistort_pts(pts: np.ndarray, K: np.ndarray, D: np.ndarray) -> np.ndarray:
    if len(pts) == 0:
        return np.empty((0, 2), dtype=np.float64)
    return cv2.undistortPoints(np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2), K, D, P=K).reshape(-1, 2)


def _project_points_radial(X_cam: np.ndarray, f: float, cx: float, cy: float, k1: float, k2: float) -> np.ndarray:
    z = X_cam[:, 2]
    x = X_cam[:, 0] / z
    y = X_cam[:, 1] / z
    r2 = x * x + y * y
    radial = 1.0 + k1 * r2 + k2 * r2 * r2
    return np.stack([f * x * radial + cx, f * y * radial + cy], axis=1)


def _compute_rootsift(des: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if des is None or len(des) == 0:
        return None
    d = des.astype(np.float32)
    d /= np.sum(np.abs(d), axis=1, keepdims=True) + 1e-7
    return np.sqrt(d)


def _estimate_coarse_shift(
    gray1: np.ndarray,
    grayk: np.ndarray,
    sensor_polys: List[Polygon],
) -> Tuple[float, float, int]:
    """Estimate rough bulk pixel shift (p1 - pk) excluding fixed sensor-space masks."""
    h, w = gray1.shape
    mask = np.ones((h, w), dtype=np.uint8) * 255
    for poly in sensor_polys:
        rect = is_axis_aligned_rect(poly)
        if rect is not None:
            mask[rect[1]:rect[3], rect[0]:rect[2]] = 0
        else:
            cv2.fillPoly(mask, [np.asarray(poly, dtype=np.int32)], 0)
    sift = cv2.SIFT_create(4000)
    k1, d1 = sift.detectAndCompute(gray1, mask)
    kk, dk = sift.detectAndCompute(grayk, mask)
    if d1 is None or dk is None or len(k1) < 10 or len(kk) < 10:
        return 0.0, 0.0, 0
    bf = cv2.BFMatcher()
    raw = bf.knnMatch(dk, d1, k=2)
    good = [pair[0] for pair in raw if len(pair) == 2 and pair[0].distance < 0.72 * pair[1].distance]
    if len(good) < 8:
        return 0.0, 0.0, 0
    p1 = np.float32([k1[a.trainIdx].pt for a in good])
    pk = np.float32([kk[a.queryIdx].pt for a in good])
    dp = p1 - pk
    rng = np.random.default_rng(0)
    best_cnt = 0
    best_med = np.array([0.0, 0.0], dtype=np.float32)
    tol = max(12.0, 0.0065 * w)
    for _ in range(300):
        c = dp[rng.integers(0, len(dp))]
        inl = np.linalg.norm(dp - c, axis=1) < tol
        cnt = int(inl.sum())
        if cnt > best_cnt:
            best_cnt = cnt
            best_med = np.median(dp[inl], axis=0)
    return float(best_med[0]), float(best_med[1]), best_cnt


def _make_static_mask(
    h: int,
    w: int,
    subject_poly: Optional[Polygon],
    sensor_polys: List[Polygon],
    scene_polys: List[Polygon],
    dx_from_ref: float = 0.0,
    dy_from_ref: float = 0.0,
) -> np.ndarray:
    mask = np.ones((h, w), dtype=np.uint8) * 255
    shift = np.array([dx_from_ref, dy_from_ref], dtype=np.float64)

    # Fixed sensor-space masks (timestamps, watermarks) - NEVER shifted
    for poly in sensor_polys:
        rect = is_axis_aligned_rect(poly)
        if rect is not None:
            mask[rect[1]:rect[3], rect[0]:rect[2]] = 0
        else:
            cv2.fillPoly(mask, [np.asarray(poly, dtype=np.int32)], 0)

    # Moving subject polygon - shifted by (-dx, -dy)
    if subject_poly is not None:
        pts = np.round(np.asarray(subject_poly, dtype=np.float64) - shift).astype(np.int32)
        cv2.fillPoly(mask, [pts], 0)

    # Static-scene interference zones (e.g. side-glass reflections) - shifted by (-dx, -dy)
    for poly in scene_polys:
        pts = np.round(np.asarray(poly, dtype=np.float64) - shift).astype(np.int32)
        cv2.fillPoly(mask, [pts], 0)

    return mask


def _extract_grid_rootsift(
    gray: np.ndarray,
    mask: np.ndarray,
    nx: int = 8,
    ny: int = 5,
    per_cell: int = 450,
) -> Tuple[np.ndarray, np.ndarray]:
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
    return pts, _compute_rootsift(np.vstack(dess))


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


def _cam_center(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    return -R.T @ t.reshape(3)


def _tri_angle_deg(X: np.ndarray, C1: np.ndarray, C2: np.ndarray) -> float:
    v1, v2 = X - C1, X - C2
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-9 or n2 < 1e-9:
        return 0.0
    return float(np.degrees(np.arccos(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))))


def _reproj_err(X: np.ndarray, R: np.ndarray, t: np.ndarray, K: np.ndarray, uv_und: np.ndarray) -> float:
    Xc = R @ X + t.reshape(3)
    if Xc[2] <= 1e-6:
        return 1e9
    p = K @ Xc
    return float(np.linalg.norm(p[:2] / p[2] - uv_und))


def _run_global_ba(
    obs_cam: List[int],
    obs_pt: List[int],
    obs_uv_raw: List[np.ndarray],
    rvecs_init: List[np.ndarray],
    ts_init: List[np.ndarray],
    X_init: np.ndarray,
    f_init: float,
    cx: float,
    cy: float,
    k1_init: float,
    k2_init: float,
    scale_cam_idx: int,
    img_w: int,
    img_h: int,
):
    n_cams = len(rvecs_init)
    n_pts = len(X_init)
    n_obs = len(obs_cam)

    scale_idx = int(np.argmax(np.abs(ts_init[scale_cam_idx])))
    scale_val = float(ts_init[scale_cam_idx][scale_idx])
    free_t_scale = [i for i in range(3) if i != scale_idx]

    cam_param_indices: Dict[int, List[int]] = {0: []}
    idx = 3
    for c in range(1, n_cams):
        if c == scale_cam_idx:
            cam_param_indices[c] = list(range(idx, idx + 5))
            idx += 5
        else:
            cam_param_indices[c] = list(range(idx, idx + 6))
            idx += 6
    pose_end = idx

    def pack(f, k1, k2, rvecs, ts, Xs):
        p = [f, k1, k2]
        for c in range(1, n_cams):
            p.extend(rvecs[c].ravel())
            if c == scale_cam_idx:
                p.extend([ts[c][i] for i in free_t_scale])
            else:
                p.extend(ts[c].ravel())
        p.extend(Xs.ravel())
        return np.asarray(p, dtype=np.float64)

    def unpack(p):
        f, k1, k2 = p[0], p[1], p[2]
        rvecs = [np.zeros(3, dtype=np.float64)]
        ts = [np.zeros(3, dtype=np.float64)]
        cur = 3
        for c in range(1, n_cams):
            rvecs.append(p[cur:cur + 3].copy())
            cur += 3
            if c == scale_cam_idx:
                tc = np.zeros(3, dtype=np.float64)
                tc[scale_idx] = scale_val
                tc[free_t_scale[0]] = p[cur]
                tc[free_t_scale[1]] = p[cur + 1]
                ts.append(tc)
                cur += 2
            else:
                ts.append(p[cur:cur + 3].copy())
                cur += 3
        Xs = p[cur:].reshape(n_pts, 3)
        return f, k1, k2, rvecs, ts, Xs

    x0 = pack(f_init, k1_init, k2_init, rvecs_init, ts_init, X_init)

    n_res = 2 * n_obs
    A = lil_matrix((n_res, len(x0)), dtype=int)
    A[:, 0:3] = 1
    for i in range(n_obs):
        r0 = 2 * i
        c = obs_cam[i]
        p_id = obs_pt[i]
        for ci in cam_param_indices[c]:
            A[r0:r0 + 2, ci] = 1
        px0 = pose_end + 3 * p_id
        A[r0:r0 + 2, px0:px0 + 3] = 1

    f_lo = max(600.0, 0.55 * f_init)
    f_hi = max(2500.0, 1.90 * f_init)
    lb = np.full(len(x0), -np.inf)
    ub = np.full(len(x0), np.inf)
    lb[0], ub[0] = f_lo, f_hi
    lb[1], ub[1] = -0.35, 0.15
    lb[2], ub[2] = -0.30, 0.30

    obs_cam_np = np.asarray(obs_cam, dtype=np.int32)
    obs_pt_np = np.asarray(obs_pt, dtype=np.int32)
    obs_uv_np = np.asarray(obs_uv_raw, dtype=np.float64)

    # 4x3 spatially-balanced observation weights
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
            pred = _project_points_radial(Xc, f, cx, cy, k1, k2)
            diff = pred - obs_uv_np[m]
            if weighted:
                diff = diff * w_obs[m, None]
            diff = diff.ravel()
            idxs = np.where(m)[0]
            out[2 * idxs] = diff[0::2]
            out[2 * idxs + 1] = diff[1::2]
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
    res_obs = residuals(opt.x, weighted=False).reshape(n_obs, 2)
    errs = np.linalg.norm(res_obs, axis=1)
    return f_opt, k1_opt, k2_opt, rvecs_opt, ts_opt, Xs_opt, errs, opt


def _project_poly_to_cam(
    poly_ref: Polygon,
    cam_idx: int,
    K: np.ndarray,
    D: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    z_ref: float,
    shift_xy: Tuple[float, float],
    w: int,
    h: int,
) -> Polygon:
    if cam_idx == 0:
        return list(poly_ref)
    src = np.asarray(poly_ref, dtype=np.float64)
    if len(src) == 0:
        return list(poly_ref)
    und = _undistort_pts(src, K, D)
    f = float(K[0, 0])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    k1v, k2v = float(D[0]), float(D[1])
    tv = t.ravel()
    sx_fb, sy_fb = shift_xy
    out: Polygon = []
    for i in range(len(und)):
        x1 = (und[i, 0] - cx) / f
        y1 = (und[i, 1] - cy) / f
        X0 = np.array([x1 * z_ref, y1 * z_ref, z_ref], dtype=np.float64)
        Xc = R @ X0 + tv
        if Xc[2] > 0.1:
            pr = _project_points_radial(Xc.reshape(1, 3), f, cx, cy, k1v, k2v)[0]
            px, py = int(round(pr[0])), int(round(pr[1]))
        else:
            px, py = int(round(src[i, 0] - sx_fb)), int(round(src[i, 1] - sy_fb))
        px = max(0, min(w - 1, px))
        py = max(0, min(h - 1, py))
        out.append((px, py))
    return out


def _build_slope_masks_for_cam(
    cam_idx: int,
    w: int,
    h: int,
    subject_poly: Polygon,
    sensor_polys: List[Polygon],
    scene_polys: List[Polygon],
    K: np.ndarray,
    D: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    z_ref: float,
    shift_xy: Tuple[float, float],
) -> Tuple[np.ndarray, np.ndarray]:
    proj_sub = _project_poly_to_cam(subject_poly, cam_idx, K, D, R, t, z_ref, shift_xy, w, h)
    sx1, sy1, sx2, sy2 = polygon_bbox(proj_sub)
    pad_m = max(60, int(0.05 * w))

    m_er = np.zeros((h, w), dtype=np.uint8)
    m_dl = np.zeros((h, w), dtype=np.uint8)
    rect = is_axis_aligned_rect(proj_sub)
    if rect is not None:
        rx1, ry1, rx2, ry2 = rect
        px_pad = max(10, int(0.03 * (rx2 - rx1)))
        py_pad = max(10, int(0.02 * (ry2 - ry1)))
        ex1, ey1 = max(0, min(w, rx1 + px_pad)), max(0, min(h, ry1 + py_pad))
        ex2, ey2 = max(0, min(w, rx2 - px_pad)), max(0, min(h, ry2 - py_pad))
        if (ex2 - ex1) * (ey2 - ey1) >= 400:
            m_er[ey1:ey2, ex1:ex2] = 255
        else:
            m_er[max(0, ry1):min(h, ry2), max(0, rx1):min(w, rx2)] = 255
        m_dl[max(0, ry1 - pad_m):min(h, ry2 + pad_m), max(0, rx1 - pad_m):min(w, rx2 + pad_m)] = 255
    else:
        cv2.fillPoly(m_er, [np.asarray(proj_sub, dtype=np.int32)], 255)
        orig_nz = int(cv2.countNonZero(m_er))
        if min(sx2 - sx1, sy2 - sy1) >= 40:
            er = max(4, min(18, int(0.015 * min(sx2 - sx1, sy2 - sy1))))
            ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * er + 1, 2 * er + 1))
            eroded = cv2.erode(m_er, ker, borderType=cv2.BORDER_CONSTANT, borderValue=0)
            if cv2.countNonZero(eroded) >= max(400, int(0.35 * orig_nz)):
                m_er = eroded

        sw, sh = max(1, w // 8), max(1, h // 8)
        m_small = np.zeros((sh, sw), dtype=np.uint8)
        pts_sh = np.asarray(proj_sub, dtype=np.float64).copy()
        pts_sh[:, 0] *= sw / float(w)
        pts_sh[:, 1] *= sh / float(h)
        cv2.fillPoly(m_small, [np.round(pts_sh).astype(np.int32)], 255)
        dil_r = max(2, int(round(pad_m * sw / float(w))))
        dker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dil_r + 1, 2 * dil_r + 1))
        m_small = cv2.dilate(m_small, dker, borderType=cv2.BORDER_CONSTANT, borderValue=0)
        m_dl = cv2.resize(m_small, (w, h), interpolation=cv2.INTER_NEAREST)
        if cv2.countNonZero(m_dl) < 400:
            m_dl = np.zeros((h, w), dtype=np.uint8)
            m_dl[max(0, sy1 - pad_m):min(h, sy2 + pad_m), max(0, sx1 - pad_m):min(w, sx2 + pad_m)] = 255

    orig_er_nz = int(cv2.countNonZero(m_er))
    er_clean = m_er.copy()
    for mp in sensor_polys:
        cv2.fillPoly(er_clean, [np.asarray(mp, dtype=np.int32)], 0)
    for mp in scene_polys:
        pm = _project_poly_to_cam(mp, cam_idx, K, D, R, t, z_ref, shift_xy, w, h)
        cv2.fillPoly(er_clean, [np.asarray(pm, dtype=np.int32)], 0)
    if cv2.countNonZero(er_clean) >= max(400, int(0.25 * orig_er_nz)):
        m_er = er_clean

    orig_dl_nz = int(cv2.countNonZero(m_dl))
    dl_clean = m_dl.copy()
    for mp in sensor_polys:
        cv2.fillPoly(dl_clean, [np.asarray(mp, dtype=np.int32)], 0)
    if cv2.countNonZero(dl_clean) >= max(400, int(0.25 * orig_dl_nz)):
        m_dl = dl_clean

    return m_er, m_dl


def _fit_static_ba_plane_fallback(
    X_ba: np.ndarray,
    K: np.ndarray,
    subject_box: Box,
) -> Optional[np.ndarray]:
    if X_ba is None or len(X_ba) < 6:
        return None
    f = float(K[0, 0])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    ok = np.all(np.isfinite(X_ba), axis=1) & (X_ba[:, 2] > 0.1)
    Xv = X_ba[ok]
    if len(Xv) < 6:
        return None
    x1 = Xv[:, 0] / Xv[:, 2]
    y1 = Xv[:, 1] / Xv[:, 2]
    zv = Xv[:, 2]
    u = f * x1 + cx
    v = f * y1 + cy
    scx = 0.5 * (subject_box[0] + subject_box[2])
    scy = 0.5 * (subject_box[1] + subject_box[3])
    rad = 1.5 * max(100.0, 0.5 * float(np.hypot(subject_box[2] - subject_box[0], subject_box[3] - subject_box[1])))
    d = np.hypot(u - scx, v - scy)
    wt = np.where(d <= rad, 2.0, 0.5)
    z_med = float(np.median(zv))
    delta = max(0.1, 0.08 * z_med)
    A = np.column_stack([np.ones(len(x1)), x1, y1])
    c = np.array([z_med, 0.0, 0.0], dtype=np.float64)
    for _ in range(8):
        r = np.abs(A @ c - zv)
        hw = np.where(r <= delta, 1.0, delta / np.maximum(r, 1e-12))
        sw = np.sqrt(wt * hw)
        sol, _, _, _ = np.linalg.lstsq(A * sw[:, None], zv * sw, rcond=None)
        c = sol
    if not np.isfinite(c[0]) or c[0] <= 0.2:
        return None
    return np.array([c[0], c[1], c[2], 0.0, 0.0, 0.0], dtype=np.float64)


def _fit_slope_surface(
    grays: List[np.ndarray],
    order_orig: List[int],
    orig_names: List[str],
    K: np.ndarray,
    D: np.ndarray,
    Rs_opt: List[np.ndarray],
    ts_opt: List[np.ndarray],
    X_ba: np.ndarray,
    s_idx: int,
    subject_poly: Polygon,
    sensor_polys: List[Polygon],
    scene_polys: List[Polygon],
    shifts: List[Tuple[float, float]],
    log_cb: Callable[[str], None],
) -> Tuple[np.ndarray, Dict]:
    """Fit 6-parameter smooth quadratic 3D reference surface Z(x1, y1) using multi-pair primary-axis disparity."""
    n_cams = len(grays)
    h, w = grays[0].shape
    f = float(K[0, 0])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    k1v, k2v = float(D[0]), float(D[1])
    subject_box = polygon_bbox(subject_poly)

    # Anchor depth bounds to BA static 3D point cloud
    ba_zs = X_ba[:, 2] if X_ba is not None and len(X_ba) else np.array([], dtype=np.float64)
    ba_zs = ba_zs[np.isfinite(ba_zs) & (ba_zs > 0.1)]
    z_ba_p5 = float(np.percentile(ba_zs, 5)) if len(ba_zs) else 3.0
    z_ba_med = float(np.median(ba_zs)) if len(ba_zs) else 7.5
    z_ba_p95 = float(np.percentile(ba_zs, 95)) if len(ba_zs) else 20.0
    z_valid_lo = max(0.3, min(1.5, 0.25 * z_ba_p5))
    z_valid_hi = max(60.0, 3.0 * z_ba_p95)

    cam_ctrs = [_cam_center(Rs_opt[c], ts_opt[c]) for c in range(n_cams)]
    max_bl = max(
        (float(np.linalg.norm(cam_ctrs[b] - cam_ctrs[a])) for a in range(n_cams) for b in range(a + 1, n_cams)),
        default=0.0,
    )
    ortho_lim = max(30.0, 0.012 * w)
    pad_chk = max(40, int(0.03 * w))
    bf = cv2.BFMatcher(cv2.NORM_L2)

    def ensure_cam_cache(cache: Dict[int, Dict], cam_idx: int, use_clahe: bool) -> Dict:
        if cam_idx in cache:
            return cache[cam_idx]
        m_er, m_dl = _build_slope_masks_for_cam(
            cam_idx, w, h, subject_poly, sensor_polys, scene_polys,
            K, D, Rs_opt[cam_idx], ts_opt[cam_idx], z_ba_med, shifts[cam_idx],
        )
        img = grays[cam_idx]
        if use_clahe:
            img = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(img)
        sift = cv2.SIFT_create(nfeatures=25000, contrastThreshold=0.012 if use_clahe else 0.015)
        kps, des = sift.detectAndCompute(img, m_dl)
        des = _compute_rootsift(des)
        entry = {"m_er": m_er, "m_dl": m_dl, "kps": kps, "des": des}
        cache[cam_idx] = entry
        return entry

    def match_pair(
        ca: int,
        cb: int,
        cache: Dict[int, Dict],
        use_clahe: bool,
        ratio_first: float,
        ratio_fb: float,
        min_mut_fb: int,
        o_lim: float,
    ) -> Tuple[int, List[Dict]]:
        ea = ensure_cam_cache(cache, ca, use_clahe)
        eb = ensure_cam_cache(cache, cb, use_clahe)
        Ra, ta = Rs_opt[ca], ts_opt[ca].ravel()
        Rb, tb = Rs_opt[cb], ts_opt[cb].ravel()
        Rab = Rb @ Ra.T
        tab = tb - Rab @ ta
        axis = 0 if abs(tab[0]) >= abs(tab[1]) else 1
        ortho = 1 - axis
        if ea["des"] is None or eb["des"] is None or len(ea["kps"]) < 15 or len(eb["kps"]) < 15:
            return axis, []
        m_er_a = ea["m_er"]
        idx_a = [
            i for i, kp in enumerate(ea["kps"])
            if 0 <= int(round(kp.pt[0])) < w and 0 <= int(round(kp.pt[1])) < h
            and m_er_a[int(round(kp.pt[1])), int(round(kp.pt[0]))] > 0
        ]
        if len(idx_a) < 15:
            return axis, []
        des_a = ea["des"][idx_a]
        r_ab = bf.knnMatch(des_a, eb["des"], k=2)
        r_ba = bf.knnMatch(eb["des"], des_a, k=2)

        def collect(thr: float):
            gab = {p[0].queryIdx: p[0].trainIdx for p in r_ab if len(p) == 2 and p[0].distance < thr * p[1].distance}
            gba = {p[0].queryIdx: p[0].trainIdx for p in r_ba if len(p) == 2 and p[0].distance < thr * p[1].distance}
            return [(i, j) for i, j in gab.items() if gba.get(j) == i]

        mut = collect(ratio_first)
        if len(mut) < min_mut_fb and ratio_fb > ratio_first:
            mut = collect(ratio_fb)
        if len(mut) < 8:
            return axis, []

        spa = np.float64([ea["kps"][idx_a[i]].pt for i, _ in mut])
        spb = np.float64([eb["kps"][j].pt for _, j in mut])
        sua = _undistort_pts(spa, K, D)
        sub = _undistort_pts(spb, K, D)
        bx1, bx2 = subject_box[0] - pad_chk, subject_box[2] + pad_chk
        by1, by2 = subject_box[1] - pad_chk, subject_box[3] + pad_chk
        RaT = Ra.T
        obs = []
        for i in range(len(sua)):
            xa, ya = (sua[i, 0] - cx) / f, (sua[i, 1] - cy) / f
            xb, yb = (sub[i, 0] - cx) / f, (sub[i, 1] - cy) / f
            rx = Rab @ np.array([xa, ya, 1.0], dtype=np.float64)
            xba = xb if axis == 0 else yb
            den = xba * rx[2] - rx[axis]
            if abs(den) < 1e-6:
                continue
            Za = (tab[axis] - xba * tab[2]) / den
            if Za <= 0.1:
                continue
            Xb = rx * Za + tab
            if Xb[2] <= 0.1:
                continue
            po = (f * Xb[0] / Xb[2] + cx) if ortho == 0 else (f * Xb[1] / Xb[2] + cy)
            ubo = sub[i, 0] if ortho == 0 else sub[i, 1]
            if abs(ubo - po) >= o_lim:
                continue
            X0 = RaT @ (np.array([xa * Za, ya * Za, Za], dtype=np.float64) - ta)
            Z0 = float(X0[2])
            if Z0 <= z_valid_lo or Z0 >= z_valid_hi:
                continue
            x1 = float(X0[0] / Z0)
            y1 = float(X0[1] / Z0)
            u0, v0 = f * x1 + cx, f * y1 + cy
            if u0 < bx1 or u0 > bx2 or v0 < by1 or v0 > by2:
                continue
            obs.append({"x1": x1, "y1": y1, "Z0": Z0, "pa": spa[i], "pb": spb[i]})
        return axis, obs

    def build_candidates(min_bl_frac: float, min_lat_frac: float):
        cands = []
        for a in range(n_cams):
            for b in range(a + 1, n_cams):
                if a == 0 and b == s_idx:
                    continue
                ca, cb = (a, b) if order_orig[a] < order_orig[b] else (b, a)
                B = float(np.linalg.norm(cam_ctrs[cb] - cam_ctrs[ca]))
                if B < max(min_bl_frac * max_bl, 0.15):
                    continue
                Rab = Rs_opt[cb] @ Rs_opt[ca].T
                tab = ts_opt[cb].ravel() - Rab @ ts_opt[ca].ravel()
                lat = max(abs(float(tab[0])), abs(float(tab[1])))
                if lat < min_lat_frac * B:
                    continue
                cands.append((abs(order_orig[ca] - order_orig[cb]), -lat, -(1 if (ca == 0 or cb == 0) else 0), ca, cb))
        cands.sort()
        return [(ca, cb, dt) for dt, _, _, ca, cb in cands]

    cache_norm: Dict[int, Dict] = {}
    used_pairs: List[Tuple[int, int, int]] = []  # (ca, cb, axis)
    all_obs: List[Dict] = []

    # Pass 1: Fast path on (0, s_idx)
    ax0, obs0 = match_pair(0, s_idx, cache_norm, False, 0.72, 0.78, 40, ortho_lim)
    if len(obs0) >= 10:
        p_idx = len(used_pairs)
        used_pairs.append((0, s_idx, ax0))
        for o in obs0:
            o["pair_idx"] = p_idx
            all_obs.append(o)

    cands: List[Tuple[int, int, int]] = []
    # Pass 2: Multi-pair expansion if fast path had < 60 valid points
    if len(all_obs) < 60:
        cands = build_candidates(0.25, 0.25) or build_candidates(0.20, 0.0)
        for ca, cb, dt in cands[:8]:
            if dt > 1 and len(all_obs) >= 120:
                break
            ax_p, obs_p = match_pair(ca, cb, cache_norm, False, 0.72, 0.78, 40, ortho_lim)
            if len(obs_p) >= 10:
                p_idx = len(used_pairs)
                used_pairs.append((ca, cb, ax_p))
                for o in obs_p:
                    o["pair_idx"] = p_idx
                    all_obs.append(o)

    # Pass 3: CLAHE retry if still < 20 valid points
    if len(all_obs) < 20:
        if not cands:
            cands = build_candidates(0.25, 0.25) or build_candidates(0.20, 0.0)
        cache_clahe: Dict[int, Dict] = {}
        retry_pairs = [(0, s_idx)] + [(ca, cb) for ca, cb, _ in cands[:4]]
        used_pairs = []
        all_obs = []
        ortho_tight = max(20.0, 0.008 * w)
        for ca, cb in retry_pairs:
            ax_p, obs_p = match_pair(ca, cb, cache_clahe, True, 0.80, 0.80, 0, ortho_tight)
            if len(obs_p) >= 8:
                p_idx = len(used_pairs)
                used_pairs.append((ca, cb, ax_p))
                for o in obs_p:
                    o["pair_idx"] = p_idx
                    all_obs.append(o)

    # Ultimate fallback: static BA 3D reference plane
    if len(all_obs) < 12 or not used_pairs:
        c_fb = _fit_static_ba_plane_fallback(X_ba, K, subject_box)
        if c_fb is None:
            raise RuntimeError("滑坡主体区域匹配点过少，且静态点云不足以拟合参考平面，请检查主体框。")
        log_cb("警告：滑坡主体区域跨像对有效纹理过少，已自动回退为静态背景三维点云参考平面进行补偿。")
        return c_fb, {
            "model": "static_ba_plane_fallback",
            "primary_axis": "x",
            "pairs_used": [],
            "n_mutual": 0,
            "n_valid": 0,
            "n_inliers": 0,
            "quad_coef": [float(v) for v in c_fb],
            "Z_median": z_ba_med,
            "Z_p5": z_ba_p5,
            "Z_p95": z_ba_p95,
            "quad_err_med_abs_px": 0.0,
            "quad_err_bias_px": 0.0,
            "quad_err_p90_px": 0.0,
            "plane_err_med_abs_px": 0.0,
            "ortho_creep_med_px": 0.0,
        }

    x1_arr = np.float64([[o["x1"], o["y1"]] for o in all_obs])
    Z_arr = np.float64([o["Z0"] for o in all_obs])
    pa_arr = np.float64([o["pa"] for o in all_obs])
    pb_arr = np.float64([o["pb"] for o in all_obs])
    pid_arr = np.int32([o["pair_idx"] for o in all_obs])

    nx, ny = x1_arr[:, 0], x1_arr[:, 1]
    Aq = np.column_stack([np.ones(len(nx)), nx, ny, nx * nx, nx * ny, ny * ny])
    Ap = np.column_stack([np.ones(len(nx)), nx, ny])

    z_med = float(np.median(Z_arr))
    c_pl, _, _, _ = np.linalg.lstsq(Ap, Z_arr, rcond=None)
    in_q = np.abs(Z_arr - Ap @ c_pl) < max(0.08 * abs(z_med), 0.08)
    if in_q.sum() < 12:
        in_q = np.ones(len(Z_arr), dtype=bool)
    else:
        c_pl, _, _, _ = np.linalg.lstsq(Ap[in_q], Z_arr[in_q], rcond=None)

    use_plane = len(Z_arr) < 30
    c_init = np.array([c_pl[0], c_pl[1], c_pl[2], 0.0, 0.0, 0.0], dtype=np.float64)
    if not use_plane:
        c_q, _, _, _ = np.linalg.lstsq(Aq[in_q], Z_arr[in_q], rcond=None)
        c_init = c_q
        for _ in range(5):
            cand_in = np.abs(Z_arr - Aq @ c_init) < max(0.05 * abs(z_med), 0.05)
            if cand_in.sum() < 12:
                break
            in_q = cand_in
            c_init, _, _, _ = np.linalg.lstsq(Aq[in_q], Z_arr[in_q], rcond=None)
        if in_q.sum() < 30:
            use_plane = True
    if use_plane:
        c_pl, _, _, _ = np.linalg.lstsq(Ap[in_q], Z_arr[in_q], rcond=None)

    def eval_pair_residuals(coef6: np.ndarray, mask: Optional[np.ndarray] = None):
        idxs = np.where(mask)[0] if mask is not None else np.arange(len(all_obs))
        dp = np.empty(len(idxs), dtype=np.float64)
        do = np.empty(len(idxs), dtype=np.float64)
        Zv = np.maximum(0.2, Aq[idxs] @ coef6)
        X0_all = np.column_stack([x1_arr[idxs, 0] * Zv, x1_arr[idxs, 1] * Zv, Zv])
        for p_i, (ca, cb, ax_p) in enumerate(used_pairs):
            sel = pid_arr[idxs] == p_i
            if not np.any(sel):
                continue
            ortho_p = 1 - ax_p
            X0 = X0_all[sel]
            Xca = (X0 @ Rs_opt[ca].T) + ts_opt[ca].reshape(1, 3)
            Xcb = (X0 @ Rs_opt[cb].T) + ts_opt[cb].reshape(1, 3)
            pra = _project_points_radial(Xca, f, cx, cy, k1v, k2v)
            prb = _project_points_radial(Xcb, f, cx, cy, k1v, k2v)
            obs_d = pb_arr[idxs[sel]] - pa_arr[idxs[sel]]
            pre_d = prb - pra
            dp[sel] = obs_d[:, ax_p] - pre_d[:, ax_p]
            do[sel] = obs_d[:, ortho_p] - pre_d[:, ortho_p]
        return dp, do

    # Always solve 3-parameter Huber-LM plane baseline
    def plane_res(c3):
        dp, _ = eval_pair_residuals(np.array([c3[0], c3[1], c3[2], 0.0, 0.0, 0.0]), in_q)
        return dp
    opt_pl = least_squares(plane_res, c_pl[:3], loss="huber", f_scale=1.0, max_nfev=200)
    c_pl_opt = np.array([opt_pl.x[0], opt_pl.x[1], opt_pl.x[2], 0.0, 0.0, 0.0], dtype=np.float64)

    if use_plane:
        c_opt = c_pl_opt
    else:
        reg = 1e-2 if int(in_q.sum()) < 50 else 0.0
        def quad_res(c6):
            dp, _ = eval_pair_residuals(c6, in_q)
            if reg > 0.0:
                return np.concatenate([dp, np.sqrt(reg) * c6[3:]])
            return dp
        opt_q = least_squares(quad_res, c_init, loss="huber", f_scale=1.0, max_nfev=200)
        c_q_opt = opt_q.x
        dp_q_in, _ = eval_pair_residuals(c_q_opt, in_q)
        dp_pl_in, _ = eval_pair_residuals(c_pl_opt, in_q)
        med_q = float(np.median(np.abs(dp_q_in)))
        med_pl = float(np.median(np.abs(dp_pl_in)))
        Z_q_in = Aq[in_q] @ c_q_opt
        if (
            med_q > med_pl * 1.02
            or not np.all(np.isfinite(Z_q_in))
            or float(Z_q_in.min()) < 0.35 * abs(z_med)
            or float(Z_q_in.max()) > 2.5 * abs(z_med)
        ):
            c_opt = c_pl_opt
            use_plane = True
        else:
            c_opt = c_q_opt

    d_prim, d_ortho = eval_pair_residuals(c_opt, None)
    cp_cmp, _, _, _ = np.linalg.lstsq(Ap[in_q], Z_arr[in_q], rcond=None)
    d_prim_pl, _ = eval_pair_residuals(np.array([cp_cmp[0], cp_cmp[1], cp_cmp[2], 0.0, 0.0, 0.0]), None)

    pairs_desc = [f"{orig_names[order_orig[ca]]}-{orig_names[order_orig[cb]]}" for ca, cb, _ in used_pairs]
    axis0 = used_pairs[0][2]
    metrics = {
        "model": "plane_multipair" if use_plane else "quadratic_multipair",
        "primary_axis": "x" if axis0 == 0 else "y",
        "pairs_used": pairs_desc,
        "n_mutual": int(len(all_obs)),
        "n_valid": int(len(Z_arr)),
        "n_inliers": int(in_q.sum()),
        "quad_coef": [float(v) for v in c_opt],
        "Z_median": float(np.median(Z_arr)),
        "Z_p5": float(np.percentile(Z_arr, 5)),
        "Z_p95": float(np.percentile(Z_arr, 95)),
        "quad_err_med_abs_px": float(np.median(np.abs(d_prim))),
        "quad_err_bias_px": float(np.median(d_prim)),
        "quad_err_p90_px": float(np.percentile(np.abs(d_prim), 90)),
        "plane_err_med_abs_px": float(np.median(np.abs(d_prim_pl))),
        "ortho_creep_med_px": float(np.median(d_ortho)),
    }
    axis_label = "水平" if axis0 == 0 else "竖直"
    ortho_label = "竖直" if axis0 == 0 else "水平"
    log_cb(
        f"三维参考曲面拟合完成（{len(used_pairs)} 对）：{int(in_q.sum())}/{len(Z_arr)} 内点，"
        f"{axis_label}中位误差 = {metrics['quad_err_med_abs_px']:.2f} px"
        f"（刚性平面 {metrics['plane_err_med_abs_px']:.2f} px），"
        f"保留{ortho_label}位移中位数 = {metrics['ortho_creep_med_px']:+.2f} px | 像对: {', '.join(pairs_desc)}"
    )
    return c_opt, metrics


def _build_remap_3d(
    w: int,
    h: int,
    K: np.ndarray,
    D: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    quad_coef: np.ndarray,
    is_ref: bool = False,
    z_min: float = 1.5,
    z_max: float = 60.0,
) -> Tuple[np.ndarray, np.ndarray]:
    f = float(K[0, 0])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    k1, k2 = float(D[0]), float(D[1])
    u = np.arange(w, dtype=np.float32)
    v = np.arange(h, dtype=np.float32)
    ug, vg = np.meshgrid(u, v)
    x1 = (ug - cx) / f
    y1 = (vg - cy) / f

    if is_ref:
        x_n, y_n = x1, y1
    else:
        c0, c1, c2, c3, c4, c5 = [float(c) for c in quad_coef]
        x_lim = min(0.85, max(0.55, 0.55 * (w / 2.0) / f))
        y_lim = min(0.85, max(0.55, 0.55 * (h / 2.0) / f))
        xc = np.clip(x1, -x_lim, x_lim)
        yc = np.clip(y1, -y_lim, y_lim)
        Z = c0 + c1 * xc + c2 * yc + c3 * xc * xc + c4 * xc * yc + c5 * yc * yc
        Z = np.clip(Z, z_min, z_max)

        X = x1 * Z
        Y = y1 * Z
        Rf = R.astype(np.float32)
        tf = t.ravel().astype(np.float32)
        Xk = Rf[0, 0] * X + Rf[0, 1] * Y + Rf[0, 2] * Z + tf[0]
        Yk = Rf[1, 0] * X + Rf[1, 1] * Y + Rf[1, 2] * Z + tf[1]
        Zk = Rf[2, 0] * X + Rf[2, 1] * Y + Rf[2, 2] * Z + tf[2]
        Zk = np.where(Zk > 0.1, Zk, 0.1)
        x_n = Xk / Zk
        y_n = Yk / Zk

    r2 = x_n * x_n + y_n * y_n
    radial = 1.0 + k1 * r2 + k2 * r2 * r2
    map_x = f * x_n * radial + cx
    map_y = f * y_n * radial + cy
    return map_x.astype(np.float32), map_y.astype(np.float32)


def _build_remap_2d(
    w: int,
    h: int,
    K: np.ndarray,
    D: np.ndarray,
    H_ref_to_k_und: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    f = float(K[0, 0])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    k1, k2 = float(D[0]), float(D[1])
    u = np.arange(w, dtype=np.float32)
    v = np.arange(h, dtype=np.float32)
    ug, vg = np.meshgrid(u, v)
    Hf = H_ref_to_k_und.astype(np.float32)
    wx = Hf[0, 0] * ug + Hf[0, 1] * vg + Hf[0, 2]
    wy = Hf[1, 0] * ug + Hf[1, 1] * vg + Hf[1, 2]
    wz = Hf[2, 0] * ug + Hf[2, 1] * vg + Hf[2, 2]
    wz = np.where(np.abs(wz) > 1e-6, wz, 1e-6)
    ux = wx / wz
    uy = wy / wz
    x_n = (ux - cx) / f
    y_n = (uy - cy) / f
    r2 = x_n * x_n + y_n * y_n
    radial = 1.0 + k1 * r2 + k2 * r2 * r2
    return (f * x_n * radial + cx).astype(np.float32), (f * y_n * radial + cy).astype(np.float32)


def _compute_pair_list(n: int) -> List[Tuple[int, int]]:
    if n <= 10:
        return [(i, j) for i in range(n) for j in range(i + 1, n)]
    pairs = set()
    # Every frame to ref
    for k in range(1, n):
        pairs.add((0, k))
    # Local sliding window
    for i in range(n):
        for step in (1, 2):
            if i + step < n:
                pairs.add((i, i + step))
    # Keyframe cross-links
    keyframes = np.linspace(0, n - 1, min(6, n), dtype=int).tolist()
    for a in range(len(keyframes)):
        for b in range(a + 1, len(keyframes)):
            i, j = sorted((int(keyframes[a]), int(keyframes[b])))
            if i != j:
                pairs.add((i, j))
    return sorted(pairs)


def _export_anaglyph_sheet(
    out_dir: Path,
    ref_name: str,
    names: List[str],
    ref_idx: int,
    preview_roi_rgb: List[np.ndarray],
    mode_label: str,
) -> Tuple[str, str]:
    ver_dir = out_dir / "verification"
    ver_dir.mkdir(parents=True, exist_ok=True)
    others = [i for i in range(len(names)) if i != ref_idx]
    if len(others) > 6:
        pick = np.linspace(0, len(others) - 1, 6, dtype=int)
        others = [others[int(p)] for p in pick]

    n_panels = len(others)
    cols = min(3, max(1, n_panels))
    rows = int(np.ceil(n_panels / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.0 * cols, 5.2 * rows), dpi=150, squeeze=False)
    ref_rgb = preview_roi_rgb[ref_idx]
    for ax_i, ax in enumerate(axes.ravel()):
        if ax_i >= n_panels:
            ax.axis("off")
            continue
        k = others[ax_i]
        ana = make_anaglyph_rgb(ref_rgb, preview_roi_rgb[k])
        ax.imshow(ana)
        ax.set_title(f"{Path(ref_name).stem} vs {Path(names[k]).stem}", fontsize=10, fontweight="bold")
        ax.axis("off")
    fig.suptitle(
        f"Red = {Path(ref_name).stem} (Ref)  |  Cyan = Aligned Frame  |  {mode_label}",
        fontsize=12,
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    png_path = ver_dir / "anaglyph_comparison.png"
    pdf_path = ver_dir / "anaglyph_comparison.pdf"
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return str(png_path), str(pdf_path)


def _export_timelapse_gif(out_dir: Path, names: List[str], preview_roi_rgb: List[np.ndarray]) -> str:
    ver_dir = out_dir / "verification"
    ver_dir.mkdir(parents=True, exist_ok=True)
    target_h = min(840, preview_roi_rgb[0].shape[0])
    scale = target_h / preview_roi_rgb[0].shape[0]
    target_w = max(1, int(round(preview_roi_rgb[0].shape[1] * scale)))
    frames = []
    for k, rgb in enumerate(preview_roi_rgb):
        small = cv2.resize(rgb, (target_w, target_h), interpolation=cv2.INTER_AREA)
        pil_im = Image.fromarray(small)
        draw = ImageDraw.Draw(pil_im)
        label = Path(names[k]).name
        draw.rectangle([10, 10, max(160, 18 * len(label) + 30), 40], fill=(0, 0, 0))
        draw.text((18, 17), label, fill=(255, 255, 100))
        frames.append(pil_im)
    gif_path = ver_dir / "aligned_roi_timelapse.gif"
    frames[0].save(gif_path, save_all=True, append_images=frames[1:], duration=800, loop=0)
    return str(gif_path)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_alignment(
    config: AlignConfig,
    progress_cb: Optional[Callable[[int, str], None]] = None,
    log_cb: Optional[Callable[[str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> AlignmentResult:
    def emit_progress(pct: int, msg: str) -> None:
        if progress_cb:
            progress_cb(int(np.clip(pct, 0, 100)), msg)

    def emit_log(msg: str) -> None:
        if log_cb:
            log_cb(msg)

    def check_cancel() -> None:
        if cancel_check and cancel_check():
            raise CancelledError("用户已取消对齐任务。")

    paths = [str(Path(p)) for p in config.image_paths]
    if config.export_displacement:
        displacement_scale(
            config.displacement_unit, config.calibration_pixel_length, config.calibration_physical_length,
        )
    if len(paths) < 2:
        raise ValueError("至少需要导入 2 张图像才能执行对齐。")
    ref_orig = int(np.clip(config.ref_index, 0, len(paths) - 1))
    out_dir = Path(config.output_dir) if config.output_dir else Path(paths[0]).parent / "aligned_ui_output"
    out_dir.mkdir(parents=True, exist_ok=True)
    fmt = config.export_format.lower().lstrip(".")

    # Order internally so camera 0 is the reference frame
    order_orig = [ref_orig] + [i for i in range(len(paths)) if i != ref_orig]
    n_cams = len(order_orig)

    emit_progress(2, "正在读取图像序列...")
    emit_log(f"共加载 {n_cams} 张图像，参考帧: {Path(paths[ref_orig]).name}，输出目录: {out_dir}")
    imgs_bgr: List[np.ndarray] = []
    grays: List[np.ndarray] = []
    h0, w0 = 0, 0
    for idx_i, orig_i in enumerate(order_orig):
        check_cancel()
        im = cv_imread(paths[orig_i], cv2.IMREAD_COLOR)
        if idx_i == 0:
            h0, w0 = im.shape[:2]
        elif im.shape[:2] != (h0, w0):
            raise ValueError(
                f"图像尺寸不一致: {Path(paths[orig_i]).name} 为 {im.shape[1]}x{im.shape[0]}，"
                f"与参考帧 {w0}x{h0} 不同。"
            )
        imgs_bgr.append(im)
        grays.append(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
    emit_log(f"统一分辨率: {w0} × {h0}")

    defaults = default_boxes_for_size(w0, h0)
    subject_poly = normalize_polygon(config.subject_polygon, w0, h0)
    if subject_poly is None:
        sb = normalize_box(config.subject_box, w0, h0) or defaults["subject_box"]
        subject_poly = box_to_polygon(sb)
    subject_box = polygon_bbox(subject_poly)

    sensor_polys: List[Polygon] = []
    for p in config.sensor_mask_polygons:
        np_poly = normalize_polygon(p, w0, h0)
        if np_poly is not None:
            sensor_polys.append(np_poly)
    for b in config.sensor_mask_boxes:
        nb = normalize_box(b, w0, h0)
        if nb is not None:
            sensor_polys.append(box_to_polygon(nb))

    scene_polys: List[Polygon] = []
    for p in config.scene_mask_polygons:
        np_poly = normalize_polygon(p, w0, h0)
        if np_poly is not None:
            scene_polys.append(np_poly)
    for b in config.scene_mask_boxes:
        nb = normalize_box(b, w0, h0)
        if nb is not None:
            scene_polys.append(box_to_polygon(nb))

    sensor_boxes = [polygon_bbox(p) for p in sensor_polys]
    scene_boxes = [polygon_bbox(p) for p in scene_polys]
    user_roi_box = normalize_box(config.roi_crop_box, w0, h0)

    f_init = float(config.f_init) if config.f_init and config.f_init > 0 else float(2200.0 * w0 / 3840.0)
    k1_init = float(config.k1_init)
    k2_init = float(config.k2_init)
    cx, cy = w0 / 2.0, h0 / 2.0
    K_init = np.array([[f_init, 0.0, cx], [0.0, f_init, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    D_init = np.array([k1_init, k2_init, 0.0, 0.0, 0.0], dtype=np.float64)

    emit_progress(8, "正在估计粗位移并提取静态区域特征...")
    shifts: List[Tuple[float, float]] = [(0.0, 0.0)]
    for k in range(1, n_cams):
        check_cancel()
        dx, dy, _ = _estimate_coarse_shift(grays[0], grays[k], sensor_polys)
        shifts.append((dx, dy))
        emit_log(f"  粗位移 {Path(paths[order_orig[k]]).name}: dx={dx:+.1f} px, dy={dy:+.1f} px")

    kpts_raw: List[np.ndarray] = []
    kpts_und: List[np.ndarray] = []
    des_list: List[np.ndarray] = []
    for k in range(n_cams):
        check_cancel()
        mask = _make_static_mask(
            h0, w0, subject_poly, sensor_polys, scene_polys, shifts[k][0], shifts[k][1]
        )
        pts, des = _extract_grid_rootsift(grays[k], mask, nx=8, ny=5, per_cell=450)
        kpts_raw.append(pts)
        kpts_und.append(_undistort_pts(pts, K_init, D_init))
        des_list.append(des)
        emit_log(f"  静态特征 {Path(paths[order_orig[k]]).name}: {len(pts)} 点（掩膜有效面积 {100.0*(mask>0).mean():.1f}%）")

    mode_used = config.mode
    K_opt, D_opt = K_init.copy(), D_init.copy()
    Rs_opt: List[np.ndarray] = [np.eye(3, dtype=np.float64) for _ in range(n_cams)]
    ts_opt: List[np.ndarray] = [np.zeros(3, dtype=np.float64) for _ in range(n_cams)]
    quad_coef: Optional[np.ndarray] = None
    Hs_2d: Optional[List[np.ndarray]] = None
    surface_metrics: Dict = {}
    ba_cam_stats: Dict[int, Dict] = {}

    if mode_used == "3d_surface":
        max_shift = max(np.hypot(dx, dy) for dx, dy in shifts[1:])
        if max_shift < 15.0:
            emit_log(f"提示：最大相机平移仅 {max_shift:.1f} px（基线过小），自动切换为二维静态背景单应性模式。")
            mode_used = "2d_homography"

    if mode_used == "3d_surface":
        emit_progress(18, "正在进行多视图静态特征匹配与几何验证...")
        pairs = _compute_pair_list(n_cams)
        bf = cv2.BFMatcher(cv2.NORM_L2)
        pair_matches: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
        uf = _UnionFind()
        for pi, (i, j) in enumerate(pairs):
            check_cancel()
            if len(des_list[i]) < 10 or len(des_list[j]) < 10:
                continue
            r_ij = bf.knnMatch(des_list[i], des_list[j], k=2)
            g_ij = {p[0].queryIdx: p[0].trainIdx for p in r_ij if len(p) == 2 and p[0].distance < 0.75 * p[1].distance}
            r_ji = bf.knnMatch(des_list[j], des_list[i], k=2)
            g_ji = {p[0].queryIdx: p[0].trainIdx for p in r_ji if len(p) == 2 and p[0].distance < 0.75 * p[1].distance}
            mutual = [(a, b) for a, b in g_ij.items() if g_ji.get(b) == a]
            if len(mutual) < 20:
                continue
            ui = kpts_und[i][[a for a, _ in mutual]]
            uj = kpts_und[j][[b for _, b in mutual]]
            _, inl = cv2.findFundamentalMat(ui, uj, cv2.USAC_MAGSAC, 2.0, 0.999, 5000)
            if inl is None:
                continue
            inl_b = inl.ravel().astype(bool)
            verified = [mutual[t] for t in range(len(mutual)) if inl_b[t]]
            if len(verified) >= 15:
                pair_matches[(i, j)] = verified
                for a, b in verified:
                    uf.union((i, a), (j, b))
            if progress_cb and (pi + 1) % max(1, len(pairs) // 6) == 0:
                emit_progress(18 + int(18 * (pi + 1) / len(pairs)), f"匹配静态图像对 ({pi+1}/{len(pairs)})...")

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
        emit_log(f"构建纯净静态特征轨迹: {len(tracks)} 条（来自 {len(pair_matches)}/{len(pairs)} 有效匹配对）")

        # Choose best initial stereo pair (0, s_idx) with strong baseline & many F-inliers
        candidates = []
        for k in range(1, n_cams):
            if (0, k) in pair_matches:
                sh = np.hypot(shifts[k][0], shifts[k][1])
                cnt = len(pair_matches[(0, k)])
                if sh >= 40.0 and cnt >= 40:
                    candidates.append((cnt, -k, k))
        if not candidates:
            for k in range(1, n_cams):
                if (0, k) in pair_matches:
                    candidates.append((len(pair_matches[(0, k)]), -k, k))

        if not candidates:
            emit_log("提示：未能找到足够的静态三维匹配对，自动回退为二维静态背景单应性模式。")
            mode_used = "2d_homography"
        else:
            candidates.sort(reverse=True)
            # Prefer earliest frame with at least 80% of max inliers and >= 40 px baseline
            s_idx = candidates[0][2]
            best_cnt = candidates[0][0]
            for k in range(1, n_cams):
                if (0, k) in pair_matches and np.hypot(shifts[k][0], shifts[k][1]) >= 40.0:
                    if len(pair_matches[(0, k)]) >= 0.65 * best_cnt:
                        s_idx = k
                        break

            emit_progress(38, "正在执行三维静态位姿重建 (SfM)...")
            m0s = pair_matches[(0, s_idx)]
            u0 = kpts_und[0][[a for a, _ in m0s]]
            us = kpts_und[s_idx][[b for _, b in m0s]]
            E0s, inl_e = cv2.findEssentialMat(u0, us, K_init, cv2.USAC_MAGSAC, 0.999, 2.0)
            if E0s is None or inl_e is None:
                emit_log("提示：Essential Matrix 求解失败，自动回退为二维静态背景单应性模式。")
                mode_used = "2d_homography"
            else:
                n_pose, Rs_init, ts_init, _ = cv2.recoverPose(E0s, u0, us, K_init, mask=inl_e)
                Rs = [None] * n_cams
                ts = [None] * n_cams
                Rs[0] = np.eye(3, dtype=np.float64)
                ts[0] = np.zeros(3, dtype=np.float64)
                Rs[s_idx] = Rs_init
                ts[s_idx] = ts_init.ravel()
                registered = {0, s_idx}
                Ks_init = [K_init] * n_cams
                track_X: Dict[int, np.ndarray] = {}

                def triangulate_all() -> int:
                    added = 0
                    for tid, tr in enumerate(tracks):
                        if tid in track_X:
                            continue
                        obs = [(c, kpts_und[c][ki][0], kpts_und[c][ki][1]) for c, ki in tr.items() if c in registered]
                        if len(obs) < 2:
                            continue
                        X = _triangulate_multi_view(obs, Ks_init, Rs, ts)
                        if X is None or not np.all(np.isfinite(X)):
                            continue
                        ok_p = True
                        for c, u, v in obs:
                            Xc = Rs[c] @ X + ts[c]
                            if Xc[2] <= 0.3 or Xc[2] > 80.0:
                                ok_p = False
                                break
                            if _reproj_err(X, Rs[c], ts[c], K_init, np.array([u, v])) > 3.5:
                                ok_p = False
                                break
                        if not ok_p:
                            continue
                        centers = [_cam_center(Rs[c], ts[c]) for c, _, _ in obs]
                        max_ang = 0.0
                        for a in range(len(centers)):
                            for b in range(a + 1, len(centers)):
                                ang = _tri_angle_deg(X, centers[a], centers[b])
                                if ang > max_ang:
                                    max_ang = ang
                        if max_ang < 0.6:
                            continue
                        track_X[tid] = X
                        added += 1
                    return added

                added0 = triangulate_all()
                emit_log(
                    f"初始立体像对: ({Path(paths[order_orig[0]]).name}, {Path(paths[order_orig[s_idx]]).name}), "
                    f"位姿内点={n_pose}, 初始3D静态点={added0}"
                )
                if added0 < 25:
                    emit_log("提示：初始3D三角化点数不足（视差过小），自动回退为二维静态背景单应性模式。")
                    mode_used = "2d_homography"
                else:
                    # Register remaining cameras greedily by max 3D-2D correspondences
                    while len(registered) < n_cams:
                        check_cancel()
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
                                best_c = c
                                best_3d = p3
                                best_2d = p2
                        if best_c < 0 or len(best_3d) < 12:
                            raise RuntimeError(f"相机 {Path(paths[order_orig[best_c]]).name} 的静态 3D-2D 对应点不足 ({len(best_3d or [])})。")
                        pts3d = np.asarray(best_3d, dtype=np.float64)
                        pts2d = np.asarray(best_2d, dtype=np.float64)
                        ok_pnp, rvec, tvec, inl = cv2.solvePnPRansac(
                            pts3d, pts2d, K_init, None,
                            iterationsCount=2000, reprojectionError=4.0, confidence=0.999,
                            flags=cv2.SOLVEPNP_EPNP,
                        )
                        if not ok_pnp or inl is None or len(inl) < 10:
                            raise RuntimeError(f"相机 {Path(paths[order_orig[best_c]]).name} PnP 位姿求解失败。")
                        ii = inl.ravel()
                        rvec, tvec = cv2.solvePnP(
                            pts3d[ii], pts2d[ii], K_init, None,
                            rvec=rvec, tvec=tvec, useExtrinsicGuess=True,
                            flags=cv2.SOLVEPNP_ITERATIVE,
                        )[1:3]
                        Rs[best_c] = cv2.Rodrigues(rvec)[0]
                        ts[best_c] = tvec.ravel()
                        registered.add(best_c)
                        add_k = triangulate_all()
                        emit_log(f"  注册 {Path(paths[order_orig[best_c]]).name}: PnP内点={len(ii)}/{len(pts3d)}, 新增3D点={add_k}")

                    # Global spatially-weighted sparse Bundle Adjustment (2-stage)
                    emit_progress(52, "正在执行空间均衡全局 Bundle Adjustment...")
                    obs_cam, obs_pt, obs_uv_raw = [], [], []
                    tids = sorted(track_X.keys())
                    X_init_arr = np.asarray([track_X[tid] for tid in tids], dtype=np.float64)
                    for pid, tid in enumerate(tids):
                        for c, ki in tracks[tid].items():
                            obs_cam.append(c)
                            obs_pt.append(pid)
                            obs_uv_raw.append(kpts_raw[c][ki])
                    rvecs_init = [cv2.Rodrigues(Rs[c])[0].ravel() for c in range(n_cams)]

                    check_cancel()
                    f1, k1_1, k2_1, rv1, t1, X1, e1, opt1 = _run_global_ba(
                        obs_cam, obs_pt, obs_uv_raw, rvecs_init, ts, X_init_arr,
                        f_init, cx, cy, k1_init, k2_init, scale_cam_idx=s_idx, img_w=w0, img_h=h0,
                    )
                    keep = e1 < 3.5
                    pt_cnt = np.zeros(len(X1), dtype=np.int32)
                    for i, ok_i in enumerate(keep):
                        if ok_i:
                            pt_cnt[obs_pt[i]] += 1
                    valid_pts = np.where(pt_cnt >= 2)[0]
                    remap = {int(old): new for new, old in enumerate(valid_pts)}
                    oc2, op2, ouv2 = [], [], []
                    for i, ok_i in enumerate(keep):
                        if ok_i and obs_pt[i] in remap:
                            oc2.append(obs_cam[i])
                            op2.append(remap[obs_pt[i]])
                            ouv2.append(obs_uv_raw[i])

                    check_cancel()
                    f_opt, k1_opt, k2_opt, rv_opt, ts_opt, X_opt, e_opt, opt2 = _run_global_ba(
                        oc2, op2, ouv2, rv1, t1, X1[valid_pts],
                        f1, cx, cy, k1_1, k2_1, scale_cam_idx=s_idx, img_w=w0, img_h=h0,
                    )
                    Rs_opt = [cv2.Rodrigues(rv)[0] for rv in rv_opt]
                    K_opt = np.array([[f_opt, 0.0, cx], [0.0, f_opt, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
                    D_opt = np.array([k1_opt, k2_opt, 0.0, 0.0, 0.0], dtype=np.float64)
                    emit_log(
                        f"全局 BA 收敛 (ok={opt2.success}): f={f_opt:.2f}, k1={k1_opt:+.5f}, k2={k2_opt:+.5f}, "
                        f"静态点数={len(X_opt)}, 观测数={len(oc2)}, 总中位误差={np.median(e_opt):.3f} px"
                    )

                    oc2_np = np.asarray(oc2, dtype=np.int32)
                    for c in range(n_cams):
                        m = oc2_np == c
                        ec = e_opt[m]
                        rv_d = np.degrees(rv_opt[c])
                        ba_cam_stats[c] = {
                            "n_static_obs": int(m.sum()),
                            "ba_median_px": float(np.median(ec)) if len(ec) else 0.0,
                            "ba_rmse_px": float(np.sqrt(np.mean(ec ** 2))) if len(ec) else 0.0,
                            "rvec_deg": [float(v) for v in rv_d],
                            "t": [float(v) for v in ts_opt[c]],
                        }
                        emit_log(
                            f"  {Path(paths[order_orig[c]]).name}: n={int(m.sum()):4d}, "
                            f"med={ba_cam_stats[c]['ba_median_px']:.3f} px, "
                            f"R=({rv_d[0]:+.2f},{rv_d[1]:+.2f},{rv_d[2]:+.2f})°"
                        )

                    # Recover 6-parameter smooth quadratic 3D reference surface (multi-pair aware)
                    emit_progress(68, "正在拟合三维滑坡参考曲面...")
                    check_cancel()
                    quad_coef, surface_metrics = _fit_slope_surface(
                        grays, order_orig, [Path(p).name for p in paths],
                        K_opt, D_opt, Rs_opt, ts_opt, X_opt, s_idx,
                        subject_poly=subject_poly, sensor_polys=sensor_polys,
                        scene_polys=scene_polys, shifts=shifts, log_cb=emit_log,
                    )

    if mode_used == "2d_homography":
        emit_progress(35, "正在计算二维静态背景单应性...")
        Hs_2d = [np.eye(3, dtype=np.float64)]
        bf = cv2.BFMatcher(cv2.NORM_L2)
        for k in range(1, n_cams):
            check_cancel()
            r0k = bf.knnMatch(des_list[0], des_list[k], k=2)
            g0k = [p[0] for p in r0k if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
            if len(g0k) < 8:
                raise RuntimeError(f"图像 {Path(paths[order_orig[k]]).name} 的静态背景匹配点不足 ({len(g0k)})。")
            u0 = kpts_und[0][[m.queryIdx for m in g0k]]
            uk = kpts_und[k][[m.trainIdx for m in g0k]]
            H, inl = cv2.findHomography(u0, uk, cv2.USAC_MAGSAC, 2.5)
            if H is None or inl is None:
                raise RuntimeError(f"图像 {Path(paths[order_orig[k]]).name} 单应性求解失败。")
            inl_b = inl.ravel().astype(bool)
            pr = cv2.perspectiveTransform(u0[inl_b].reshape(-1, 1, 2), H).reshape(-1, 2)
            err = np.linalg.norm(pr - uk[inl_b], axis=1)
            Hs_2d.append(H)
            ba_cam_stats[k] = {
                "n_static_obs": int(inl_b.sum()),
                "n_static_matches": len(g0k),
                "static_inlier_ratio": float(inl_b.mean()),
                "h_median_px": float(np.median(err)),
                "h_rmse_px": float(np.sqrt(np.mean(err ** 2))),
            }
            emit_log(f"  {Path(paths[order_orig[k]]).name}: 内点={int(inl_b.sum())}/{len(g0k)}, 中位误差={np.median(err):.3f} px")
        ba_cam_stats[0] = {
            "n_static_obs": len(kpts_und[0]), "n_static_matches": len(kpts_und[0]),
            "static_inlier_ratio": 1.0, "h_median_px": 0.0, "h_rmse_px": 0.0,
        }
        surface_metrics = {"model": "2d_homography"}

    # Single-pass remap for ALL frames
    emit_progress(74, "正在执行单次高精度重采样 (INTER_LANCZOS4)...")
    aligned_internal: List[np.ndarray] = []
    valid_overlap = np.ones((h0, w0), dtype=bool)
    z_lo = max(1.0, 0.4 * surface_metrics.get("Z_p5", 3.0)) if mode_used == "3d_surface" else 1.5
    z_hi = max(15.0, 2.2 * surface_metrics.get("Z_p95", 20.0)) if mode_used == "3d_surface" else 60.0
    measurement_mask = None
    if config.export_displacement:
        raw_mask = np.zeros((h0, w0), dtype=np.uint8)
        cv2.fillPoly(raw_mask, [np.asarray(subject_poly, dtype=np.int32)], 255)
        for poly in sensor_polys + scene_polys:
            cv2.fillPoly(raw_mask, [np.asarray(poly, dtype=np.int32)], 0)

    for k in range(n_cams):
        check_cancel()
        if mode_used == "3d_surface":
            mx, my = _build_remap_3d(
                w0, h0, K_opt, D_opt, Rs_opt[k], ts_opt[k], quad_coef,
                is_ref=(k == 0), z_min=z_lo, z_max=z_hi,
            )
        else:
            mx, my = _build_remap_2d(w0, h0, K_opt, D_opt, Hs_2d[k])
        warped = cv2.remap(
            imgs_bgr[k], mx, my,
            interpolation=cv2.INTER_LANCZOS4,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
        valid_k = (mx >= 1.0) & (mx <= w0 - 2.0) & (my >= 1.0) & (my <= h0 - 2.0)
        valid_overlap &= valid_k
        if config.export_displacement and k == 0:
            measurement_mask = cv2.remap(raw_mask, mx, my, cv2.INTER_NEAREST)
        aligned_internal.append(warped)
        emit_progress(74 + int(14 * (k + 1) / n_cams), f"重采样完成 ({k+1}/{n_cams}): {Path(paths[order_orig[k]]).name}")

    # Determine zero-border ROI crop box
    if user_roi_box is not None:
        rx0, ry0, rx1, ry1 = user_roi_box
    else:
        sx1, sy1, sx2, sy2 = subject_box
        pad_x = max(20, int(0.03 * (sx2 - sx1)))
        pad_top = max(20, int(0.02 * (sy2 - sy1)))
        pad_bot = max(40, int(0.095 * (sy2 - sy1)))
        rx0 = max(0, sx1 - pad_x)
        rx1 = min(w0, sx2 + pad_x)
        ry0 = max(0, sy1 - pad_top)
        ry1 = min(h0, sy2 + pad_bot)

    sub_valid = valid_overlap[ry0:ry1, rx0:rx1]
    row_ok = np.where(np.all(sub_valid, axis=1))[0]
    col_ok = np.where(np.all(sub_valid, axis=0))[0]
    if len(row_ok) > 10 and len(col_ok) > 10:
        cx0, cx1 = rx0 + int(col_ok[0]), rx0 + int(col_ok[-1]) + 1
        cy0, cy1 = ry0 + int(row_ok[0]), ry0 + int(row_ok[-1]) + 1
    else:
        row_ok = np.where(np.mean(sub_valid, axis=1) > 0.99)[0]
        col_ok = np.where(np.mean(sub_valid, axis=0) > 0.99)[0]
        if len(row_ok) > 10 and len(col_ok) > 10:
            cx0, cx1 = rx0 + int(col_ok[0]), rx0 + int(col_ok[-1]) + 1
            cy0, cy1 = ry0 + int(row_ok[0]), ry0 + int(row_ok[-1]) + 1
        else:
            cx0, cy0, cx1, cy1 = rx0, ry0, rx1, ry1

    invalid_oob_px = int((~valid_overlap[cy0:cy1, cx0:cx1]).sum())
    emit_log(f"零黑边 ROI 裁剪框: x=[{cx0}, {cx1}) (w={cx1-cx0}), y=[{cy0}, {cy1}) (h={cy1-cy0}), 越界像素={invalid_oob_px}")

    # Reorder back to original user list order
    inv_map = {orig_i: int_i for int_i, orig_i in enumerate(order_orig)}
    orig_names = [Path(p).name for p in paths]
    exported_full: List[str] = []
    exported_roi: List[str] = []
    preview_full_rgb: List[np.ndarray] = []
    preview_roi_rgb: List[np.ndarray] = []
    per_frame_metrics: List[Dict] = []

    full_dir = out_dir / "aligned_full"
    roi_dir = out_dir / "aligned_roi"

    emit_progress(89, "正在导出对齐图像与预览...")
    for orig_i in range(n_cams):
        check_cancel()
        int_i = inv_map[orig_i]
        stem = Path(paths[orig_i]).stem
        im_full = aligned_internal[int_i]
        im_roi = im_full[cy0:cy1, cx0:cx1]

        if config.export_full:
            fp = full_dir / f"{stem}_aligned.{fmt}"
            cv_imwrite(fp, im_full, fmt)
            exported_full.append(str(fp))
        if config.export_roi:
            rp = roi_dir / f"{stem}_roi.{fmt}"
            cv_imwrite(rp, im_roi, fmt)
            exported_roi.append(str(rp))

        preview_full_rgb.append(make_downscaled_rgb(im_full, max_edge=1400))
        preview_roi_rgb.append(make_downscaled_rgb(im_roi, max_edge=1400))
        m_row = {
            "name": orig_names[orig_i],
            "is_ref": orig_i == ref_orig,
            "coarse_shift_dx": float(shifts[int_i][0]),
            "coarse_shift_dy": float(shifts[int_i][1]),
            "invalid_oob_px_in_roi": invalid_oob_px,
        }
        m_row.update(ba_cam_stats.get(int_i, {}))
        per_frame_metrics.append(m_row)

    report_paths: Dict[str, str] = {}
    displacement_metrics: List[Dict] = []
    if config.export_displacement:
        emit_progress(92, "正在测量主体位移并导出报告...")
        valid_mask = valid_overlap.astype(np.uint8) * 255
        measurement_mask = cv2.bitwise_and(measurement_mask, valid_mask)
        measurement_mask = cv2.erode(measurement_mask, np.ones((9, 9), dtype=np.uint8))
        displacement_metrics = measure_displacements(
            [aligned_internal[inv_map[i]] for i in range(n_cams)],
            orig_names, ref_orig, measurement_mask, valid_mask, check_cancel,
        )
        check_cancel()
        report_paths = export_displacement_report(
            out_dir, displacement_metrics, ref_orig, mode_used, config.displacement_unit,
            config.calibration_pixel_length, config.calibration_physical_length,
        )
        emit_log(f"已导出位移测量报告 (HTML / CSV / JSON)，单位：{config.displacement_unit}")

    anaglyph_png = None
    anaglyph_pdf = None
    if config.export_anaglyph:
        emit_progress(94, "正在生成红青叠影验证图 (PNG + 矢量 PDF)...")
        mode_lbl = "3D Quadratic Surface" if mode_used == "3d_surface" else "2D Static Homography"
        anaglyph_png, anaglyph_pdf = _export_anaglyph_sheet(
            out_dir, orig_names[ref_orig], orig_names, ref_orig, preview_roi_rgb, mode_lbl
        )
        emit_log(f"已导出红青叠影验证图: {anaglyph_png} 与同名 PDF")

    gif_path = None
    if config.export_gif:
        emit_progress(97, "正在生成轮播验证动图 (GIF)...")
        gif_path = _export_timelapse_gif(out_dir, orig_names, preview_roi_rgb)
        emit_log(f"已导出轮播动图: {gif_path}")

    meta_path = None
    npz_path = None
    if config.export_metadata:
        meta_path_obj = out_dir / "alignment_metadata.json"
        meta = {
            "mode_requested": config.mode,
            "mode_used": mode_used,
            "ref_index": ref_orig,
            "ref_name": orig_names[ref_orig],
            "full_size": [w0, h0],
            "roi_crop_xyxy": [cx0, cy0, cx1, cy1],
            "roi_size": [cx1 - cx0, cy1 - cy0],
            "roi_invalid_oob_px": invalid_oob_px,
            "subject_box": list(subject_box),
            "subject_polygon": [[int(x), int(y)] for x, y in subject_poly],
            "sensor_mask_boxes": [list(b) for b in sensor_boxes],
            "sensor_mask_polygons": [[[int(x), int(y)] for x, y in p] for p in sensor_polys],
            "scene_mask_boxes": [list(b) for b in scene_boxes],
            "scene_mask_polygons": [[[int(x), int(y)] for x, y in p] for p in scene_polys],
            "K": K_opt.tolist(),
            "D": D_opt.tolist(),
            "surface_metrics": surface_metrics,
            "frames": per_frame_metrics,
            "displacement_report_paths": report_paths,
            "displacement_unit": config.displacement_unit if config.export_displacement else None,
        }
        with open(meta_path_obj, "w", encoding="utf-8") as fp:
            json.dump(meta, fp, indent=2, ensure_ascii=False)
        meta_path = str(meta_path_obj)

        if mode_used == "3d_surface" and quad_coef is not None:
            npz_obj = out_dir / "calibration_sfm.npz"
            np.savez(
                str(npz_obj),
                img_names=np.array([orig_names[o] for o in order_orig]),
                width=w0,
                height=h0,
                K=K_opt,
                D=D_opt,
                Rs=np.asarray(Rs_opt, dtype=np.float64),
                ts=np.asarray(ts_opt, dtype=np.float64),
                slope_quad_coef=quad_coef,
                roi_crop_xyxy=np.array([cx0, cy0, cx1, cy1], dtype=np.int32),
            )
            npz_path = str(npz_obj)

    if mode_used == "3d_surface":
        summary = (
            f"三维曲面补偿配准完成（{n_cams} 张）："
            f"坡面主方向中位误差 {surface_metrics.get('quad_err_med_abs_px', 0.0):.2f} px，"
            f"ROI {cx1-cx0}×{cy1-cy0}（越界像素 {invalid_oob_px}）"
        )
    else:
        summary = (
            f"二维静态背景单应性配准完成（{n_cams} 张）："
            f"ROI {cx1-cx0}×{cy1-cy0}（越界像素 {invalid_oob_px}）"
        )
    emit_progress(100, summary)
    emit_log(summary)

    return AlignmentResult(
        mode_used=mode_used,
        output_dir=str(out_dir),
        image_names=orig_names,
        ref_index=ref_orig,
        full_size=(w0, h0),
        roi_crop_xyxy=(cx0, cy0, cx1, cy1),
        roi_size=(cx1 - cx0, cy1 - cy0),
        exported_full_paths=exported_full,
        exported_roi_paths=exported_roi,
        anaglyph_png=anaglyph_png,
        anaglyph_pdf=anaglyph_pdf,
        gif_path=gif_path,
        metadata_path=meta_path,
        npz_path=npz_path,
        per_frame_metrics=per_frame_metrics,
        surface_metrics=surface_metrics,
        summary_text=summary,
        displacement_report_paths=report_paths,
        displacement_metrics=displacement_metrics,
        preview_full_rgb=preview_full_rgb,
        preview_roi_rgb=preview_roi_rgb,
    )
