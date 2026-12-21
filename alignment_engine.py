"""Reusable, thread-safe image alignment engine for landslide DIC sequences.

Supports:
  1. Pure image-only multi-epoch 3D calibration (default, no external JSON needed):
     Subject-excluded Static-BA v2 + 3-tier geometric regime selection
     (pure_rotation / planar_static_homography / KG-IDR inverse-depth surface
      with static-boundary plane fallback).
  2. Optional independent reference geometry + static 3D controls (when JSON provided).
  3. Fast 2D Static-Background Homography alignment (when camera baseline is negligible).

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
from independent_reference import (
    build_reference_remap,
    load_reference_geometry,
    track_control_pose,
    validate_controls,
)
from self_calibration import build_inverse_depth_remap, run_image_only_calibration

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


def _find_largest_valid_rect(
    sub_valid: np.ndarray, rx0: int, ry0: int
) -> Optional[Tuple[int, int, int, int]]:
    """Return exact largest axis-aligned all-True rectangle (x0, y0, x1, y1)."""
    rh, rw = sub_valid.shape
    if rh <= 0 or rw <= 0:
        return None
    if bool(np.all(sub_valid)):
        return (rx0, ry0, rx0 + rw, ry0 + rh)
    heights = np.zeros(rw, dtype=np.int32)
    best_area = 0
    best_rect: Optional[Tuple[int, int, int, int]] = None
    for r in range(rh):
        heights = np.where(sub_valid[r], heights + 1, 0)
        changes = np.flatnonzero(heights[1:] != heights[:-1]) + 1
        stack: List[Tuple[int, int]] = []
        pts = [(0, int(heights[0]))] + [(int(c), int(heights[c])) for c in changes] + [(rw, 0)]
        for col, cur_h in pts:
            start = col
            while stack and stack[-1][1] > cur_h:
                s_col, s_h = stack.pop()
                area = s_h * (col - s_col)
                if area > best_area:
                    best_area = area
                    best_rect = (rx0 + s_col, ry0 + r - s_h + 1, rx0 + col, ry0 + r + 1)
                start = s_col
            if cur_h > 0 and (not stack or stack[-1][1] < cur_h):
                stack.append((start, cur_h))
    return best_rect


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
    reference_geometry_path: str = ""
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

    if config.mode not in {"3d_surface", "2d_homography"}:
        raise ValueError("Unsupported alignment mode.")
    paths = [str(Path(p)) for p in config.image_paths]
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
    geometry = None
    use_self_cal = (config.mode == "3d_surface" and not config.reference_geometry_path)
    if config.mode == "3d_surface" and not use_self_cal:
        geometry = load_reference_geometry(config.reference_geometry_path, paths[ref_orig], w0, h0)
        K_init, D_init = geometry.K.copy(), geometry.D.copy()
        reference_mask = _make_static_mask(h0, w0, subject_poly, sensor_polys, scene_polys)
        reference_uv = validate_controls(geometry, reference_mask)
        emit_log(f"独立参考几何：{geometry.source}；来源：{geometry.provenance}")
    elif use_self_cal:
        emit_log("模式：纯图像多期三维自标定与视差补偿（无需外部 JSON）。")
    else:
        emit_log("警告：二维单应性仅适合平面或可忽略平移视差的场景，不保证非平面坡面的定量位移精度。")

    shifts: List[Tuple[float, float]] = [(0.0, 0.0)]
    kpts_raw: List[np.ndarray] = []
    kpts_und: List[np.ndarray] = []
    des_list: List[np.ndarray] = []
    if not use_self_cal:
        emit_progress(8, "正在估计粗位移并提取静态区域特征...")
        for k in range(1, n_cams):
            check_cancel()
            dx, dy, _ = _estimate_coarse_shift(grays[0], grays[k], sensor_polys)
            shifts.append((dx, dy))
            emit_log(f"  粗位移 {Path(paths[order_orig[k]]).name}: dx={dx:+.1f} px, dy={dy:+.1f} px")
        for k in range(n_cams):
            check_cancel()
            if geometry is not None:
                continue
            mask = _make_static_mask(
                h0, w0, subject_poly, sensor_polys, scene_polys, shifts[k][0], shifts[k][1]
            )
            pts, des = _extract_grid_rootsift(grays[k], mask, nx=8, ny=5, per_cell=450)
            kpts_raw.append(pts)
            kpts_und.append(_undistort_pts(pts, K_init, D_init))
            des_list.append(des)
            emit_log(f"  静态特征 {Path(paths[order_orig[k]]).name}: {len(pts)} 点（掩膜有效面积 {100.0*(mask>0).mean():.1f}%）")

    mode_used = config.mode
    orig_names = [Path(p).name for p in paths]
    K_opt, D_opt = K_init.copy(), D_init.copy()
    Rs_opt: List[np.ndarray] = [np.eye(3, dtype=np.float64) for _ in range(n_cams)]
    ts_opt: List[np.ndarray] = [np.zeros(3, dtype=np.float64) for _ in range(n_cams)]
    Hs_2d: Optional[List[np.ndarray]] = None
    inv_depth_coef: Optional[np.ndarray] = None
    regime_used = "independent_inverse_depth" if geometry is not None else "2d_homography"
    surface_metrics: Dict = {}
    ba_cam_stats: Dict[int, Dict] = {}

    if use_self_cal:
        cal = run_image_only_calibration(
            paths, grays, order_orig, orig_names,
            subject_poly, sensor_polys, scene_polys,
            config.f_init, config.k1_init, config.k2_init,
            progress_cb=emit_progress, log_cb=emit_log, cancel_check=check_cancel,
        )
        regime_used = cal["regime"]
        K_opt = cal["K"]
        D_opt = cal["D"]
        Rs_opt = cal["Rs"]
        ts_opt = cal["ts"]
        Hs_2d = cal["Hs_2d"]
        inv_depth_coef = cal["inverse_depth_coef"]
        shifts = cal["shifts"]
        ba_cam_stats = cal["cam_stats"]
        surface_metrics = cal["surface_metrics"]
        if regime_used == "planar_static_homography":
            for c_i, st in ba_cam_stats.items():
                st.setdefault("ba_median_px", st.get("h_median_px", 0.0))
                st.setdefault("ba_rmse_px", st.get("h_rmse_px", 0.0))
    elif mode_used == "3d_surface":
        emit_progress(30, "正在跟踪独立静态控制点并求解相机位姿...")
        ba_cam_stats[0] = {
            "n_static_obs": len(reference_uv), "ba_median_px": 0.0, "ba_rmse_px": 0.0,
            "pose_method": "fixed_reference", "t": [0.0, 0.0, 0.0],
        }
        for k in range(1, n_cams):
            check_cancel()
            Rs_opt[k], ts_opt[k], ba_cam_stats[k] = track_control_pose(
                geometry, grays[0], grays[k], reference_uv, shifts[k]
            )
            emit_log(f"{Path(paths[order_orig[k]]).name}: 静态控制点 "
                     f"{ba_cam_stats[k]['n_static_obs']}，中位重投影误差 "
                     f"{ba_cam_stats[k]['ba_median_px']:.3f} px")
        inv_depth_coef = geometry.inverse_depth.copy()
        surface_metrics = {
            "model": "independent_inverse_depth", "geometry_source": geometry.source,
            "provenance": geometry.provenance,
            "inverse_depth_coef": geometry.inverse_depth.tolist(),
            "subject_used_for_estimation": False, "surface_error_px": None,
            "limitation": "Fixed reference surface; not a measurement of out-of-plane displacement.",
        }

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

    for k in range(n_cams):
        check_cancel()
        if geometry is not None:
            mx, my = build_reference_remap(w0, h0, geometry, Rs_opt[k], ts_opt[k], is_ref=(k == 0))
        elif inv_depth_coef is not None:
            mx, my = build_inverse_depth_remap(w0, h0, K_opt, D_opt, inv_depth_coef, Rs_opt[k], ts_opt[k])
        else:
            mx, my = _build_remap_2d(w0, h0, K_opt, D_opt, Hs_2d[k])
        warped = cv2.remap(
            imgs_bgr[k], mx, my,
            interpolation=cv2.INTER_LANCZOS4,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
        valid_k = (mx >= 4.0) & (mx <= w0 - 5.0) & (my >= 4.0) & (my <= h0 - 5.0)
        valid_overlap &= valid_k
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
    best_rect = _find_largest_valid_rect(sub_valid, rx0, ry0)
    if best_rect is not None and (best_rect[2] - best_rect[0]) > 10 and (best_rect[3] - best_rect[1]) > 10:
        cx0, cy0, cx1, cy1 = best_rect
    else:
        cx0, cy0, cx1, cy1 = rx0, ry0, rx1, ry1

    invalid_oob_px = int((~valid_overlap[cy0:cy1, cx0:cx1]).sum())
    if (config.export_roi or mode_used == "3d_surface") and invalid_oob_px:
        raise ValueError("ROI 含无效几何或越界采样，已停止导出；请缩小 ROI 或检查独立参考面。")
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

    anaglyph_png = None
    anaglyph_pdf = None
    if config.export_anaglyph:
        emit_progress(94, "正在生成红青叠影验证图 (PNG + 矢量 PDF)...")
        lbl_map = {
            "independent_inverse_depth": "Independent Reference Geometry",
            "pure_rotation": "Image-Only Pure Rotation BA",
            "planar_static_homography": "Image-Only Planar Static Homography",
            "kg_idr_plane": "Image-Only KG-IDR Inverse-Depth Plane",
            "kg_idr_quadratic": "Image-Only KG-IDR Inverse-Depth Surface",
            "static_boundary_plane": "Image-Only Static Boundary Plane",
            "2d_homography": "2D Static Homography",
        }
        mode_lbl = lbl_map.get(surface_metrics.get("model", regime_used), mode_used)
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
            "geometry": None if geometry is None else {
                "format": "LandslideAlignerIndependentGeometry", "version": 1,
                "reference_image": orig_names[ref_orig], "width": w0, "height": h0,
                "f": float(K_opt[0, 0]), "cx": float(K_opt[0, 2]), "cy": float(K_opt[1, 2]),
                "k1": float(D_opt[0]), "k2": float(D_opt[1]),
                "inverse_depth": geometry.inverse_depth.tolist(),
                "static_points": geometry.static_points.tolist(), "provenance": geometry.provenance,
            },
            "poses": [{"name": orig_names[o], "R": Rs_opt[i].tolist(), "t": ts_opt[i].tolist()}
                      for i, o in enumerate(order_orig)] if (geometry is not None or use_self_cal) else [],
            "frames": per_frame_metrics,
        }
        with open(meta_path_obj, "w", encoding="utf-8") as fp:
            json.dump(meta, fp, indent=2, ensure_ascii=False)
        meta_path = str(meta_path_obj)

        if mode_used == "3d_surface":
            npz_obj = out_dir / "calibration_sfm.npz"
            save_kwargs = dict(
                img_names=np.array([orig_names[o] for o in order_orig]),
                width=w0,
                height=h0,
                K=K_opt,
                D=D_opt,
                Rs=np.asarray(Rs_opt, dtype=np.float64),
                ts=np.asarray(ts_opt, dtype=np.float64),
                geometry_model=surface_metrics.get("model", regime_used),
                roi_crop_xyxy=np.array([cx0, cy0, cx1, cy1], dtype=np.int32),
            )
            if inv_depth_coef is not None:
                save_kwargs["inverse_depth_coef"] = inv_depth_coef
            if Hs_2d is not None:
                save_kwargs["Hs_2d"] = np.asarray(Hs_2d, dtype=np.float64)
            np.savez(str(npz_obj), **save_kwargs)
            npz_path = str(npz_obj)

    if geometry is not None:
        summary = (
            f"独立参考几何矫正完成（{n_cams} 张），未使用滑坡变形估计参数；"
            f"ROI {cx1-cx0}×{cy1-cy0}（越界像素 {invalid_oob_px}）"
        )
    elif use_self_cal:
        mdl = surface_metrics.get("model", regime_used)
        mdl_cn = {
            "pure_rotation": "纯旋转深度无关平差",
            "planar_static_homography": "纯静态背景平面单应性",
            "kg_idr_plane": "KG-IDR 反深度平面",
            "kg_idr_quadratic": "KG-IDR 二次反深度曲面",
            "static_boundary_plane": "纯静态边界反深度平面",
        }.get(mdl, mdl)
        summary = (
            f"纯图像三维自标定完成（{n_cams} 张，{mdl_cn}）；"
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
        preview_full_rgb=preview_full_rgb,
        preview_roi_rgb=preview_roi_rgb,
    )
