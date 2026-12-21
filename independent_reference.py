"""Camera compensation from independently measured geometry, never moving soil."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


SCHEMA = "LandslideAlignerIndependentGeometry"


@dataclass
class ReferenceGeometry:
    K: np.ndarray
    D: np.ndarray
    inverse_depth: np.ndarray
    static_points: np.ndarray
    source: str
    provenance: str


def load_reference_geometry(path: str, reference_image: str, width: int, height: int) -> ReferenceGeometry:
    if not path:
        raise ValueError(
            "3D correction requires independent reference geometry. "
            "Cross-time moving-subject depth estimation is disabled."
        )
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if data.get("format") != SCHEMA or data.get("version") != 1:
        raise ValueError("Unsupported independent geometry format/version.")
    if data.get("reference_image") != Path(reference_image).name:
        raise ValueError("Independent geometry belongs to a different reference image.")
    if data.get("width") != width or data.get("height") != height:
        raise ValueError("Independent geometry image size does not match.")
    provenance = data.get("provenance")
    if not isinstance(provenance, str) or not provenance.strip():
        raise ValueError("Independent geometry must document its measurement provenance.")
    intr = np.asarray([data[k] for k in ("f", "cx", "cy", "k1", "k2")], dtype=np.float64)
    coef = np.asarray(data["inverse_depth"], dtype=np.float64)
    points = np.asarray(data["static_points"], dtype=np.float64)
    if (
        intr.shape != (5,) or not np.all(np.isfinite(intr)) or intr[0] <= 0
        or not 0 <= intr[1] < width or not 0 <= intr[2] < height
        or coef.shape != (6,) or not np.all(np.isfinite(coef))
        or points.ndim != 2 or points.shape[1] != 3 or len(points) < 12
        or not np.all(np.isfinite(points)) or np.any(points[:, 2] <= 0)
    ):
        raise ValueError("Invalid calibration, inverse-depth surface, or static 3D controls (minimum 12).")
    if len(np.unique(points, axis=0)) != len(points):
        raise ValueError("Static 3D controls must be distinct.")
    if np.linalg.matrix_rank(points - points.mean(axis=0)) < 2:
        raise ValueError("Static 3D controls must not be collinear.")
    f, cx, cy, k1, k2 = intr
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]], dtype=np.float64)
    D = np.array([k1, k2, 0, 0, 0], dtype=np.float64)
    return ReferenceGeometry(K, D, coef, points, str(Path(path).resolve()), provenance)


def project_controls(geometry: ReferenceGeometry) -> np.ndarray:
    return cv2.projectPoints(
        geometry.static_points, np.zeros(3), np.zeros(3), geometry.K, geometry.D
    )[0].reshape(-1, 2)


def validate_controls(geometry: ReferenceGeometry, static_mask: np.ndarray) -> np.ndarray:
    uv = project_controls(geometry)
    h, w = static_mask.shape
    if not np.all(np.isfinite(uv)):
        raise ValueError("Static controls have non-finite projections.")
    # The entire tracking patch must stay outside the deforming subject and masks.
    safe = cv2.erode(static_mask, np.ones((33, 33), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    inside = (uv[:, 0] >= 17) & (uv[:, 0] < w - 17) & (uv[:, 1] >= 17) & (uv[:, 1] < h - 17)
    if not np.all(inside):
        raise ValueError("Static controls project outside the reference tracking area.")
    ix = np.rint(uv).astype(int)
    if not np.all(safe[ix[:, 1], ix[:, 0]]):
        raise ValueError("Static control patches intersect the subject or an exclusion mask.")
    if cv2.contourArea(cv2.convexHull(uv.astype(np.float32))) < 0.01 * w * h:
        raise ValueError("Static controls have insufficient image coverage.")
    return uv


def solve_control_pose(geometry: ReferenceGeometry, pixels: np.ndarray, indices: np.ndarray):
    indices = np.asarray(indices, dtype=int)
    pixels = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
    if len(indices) < 12 or len(indices) != len(pixels) or not np.all(np.isfinite(pixels)):
        raise ValueError("Too few valid static control observations (minimum 12).")
    xyz = geometry.static_points[indices]
    ok, rv, tv, inliers = cv2.solvePnPRansac(
        xyz, pixels, geometry.K, geometry.D, iterationsCount=2000,
        reprojectionError=1.5, confidence=0.999, flags=cv2.SOLVEPNP_EPNP,
    )
    if not ok or inliers is None or len(inliers) < 10 or len(inliers) < 0.7 * len(indices):
        raise ValueError("Independent static-control pose failed quality checks.")
    ii = inliers.ravel()
    rv, tv = cv2.solvePnPRefineLM(xyz[ii], pixels[ii], geometry.K, geometry.D, rv, tv)
    R = cv2.Rodrigues(rv)[0]
    prediction = cv2.projectPoints(xyz[ii], rv, tv, geometry.K, geometry.D)[0].reshape(-1, 2)
    errors = np.linalg.norm(prediction - pixels[ii], axis=1)
    depth = (xyz[ii] @ R.T + tv.ravel())[:, 2]
    area = cv2.contourArea(cv2.convexHull(pixels[ii].astype(np.float32)))
    if (
        not np.all(np.isfinite(errors)) or not np.all(np.isfinite(tv))
        or np.any(depth <= 0) or np.percentile(errors, 95) > 1.5
        or area < 0.25 * geometry_image_area(geometry)
    ):
        raise ValueError("Independent static-control pose is invalid or poorly constrained.")
    metrics = {
        "n_static_obs": len(ii), "n_static_matches": len(indices),
        "static_inlier_ratio": len(ii) / len(indices),
        "ba_median_px": float(np.median(errors)),
        "ba_rmse_px": float(np.sqrt(np.mean(errors ** 2))),
        "pose_p95_px": float(np.percentile(errors, 95)),
        "pose_method": "independent_static_controls_pnp",
        "rvec_deg": np.degrees(rv.ravel()).tolist(), "t": tv.ravel().tolist(),
    }
    return R, tv.ravel(), metrics


def geometry_image_area(geometry: ReferenceGeometry) -> float:
    # Coverage is checked against the actual image in validate_controls; here compare
    # surviving controls to the original projected control footprint.
    uv = project_controls(geometry)
    return float(cv2.contourArea(cv2.convexHull(uv.astype(np.float32))))


def _match_patch(template, image, guess, radius):
    if not np.all(np.isfinite(guess)) or float(template.std()) < 3.0:
        return None
    h, w = image.shape
    x0, y0 = max(0, int(guess[0]) - radius - 15), max(0, int(guess[1]) - radius - 15)
    x1, y1 = min(w, int(guess[0]) + radius + 16), min(h, int(guess[1]) + radius + 16)
    if x1 - x0 < 33 or y1 - y0 < 33:
        return None
    response = cv2.matchTemplate(image[y0:y1, x0:x1], template, cv2.TM_CCOEFF_NORMED)
    _, score, _, (px, py) = cv2.minMaxLoc(response)
    if score < 0.8 or not 0 < px < response.shape[1] - 1 or not 0 < py < response.shape[0] - 1:
        return None
    # Fit the local correlation peak in both axes, including its mixed derivative.
    a = response[py - 1:py + 2, px - 1:px + 2].astype(np.float64)
    gradient = np.array([(a[1, 2] - a[1, 0]) / 2, (a[2, 1] - a[0, 1]) / 2])
    mixed = (a[2, 2] - a[2, 0] - a[0, 2] + a[0, 0]) / 4
    H = np.array([[a[1, 2] - 2 * a[1, 1] + a[1, 0], mixed],
                  [mixed, a[2, 1] - 2 * a[1, 1] + a[0, 1]]])
    if np.max(np.linalg.eigvalsh(H)) >= -1e-6:
        return None
    delta = np.linalg.solve(H, -gradient)
    if np.any(np.abs(delta) > 1):
        return None
    response[max(0, py - 5):py + 6, max(0, px - 5):px + 6] = -1
    if score - float(response.max()) < 0.05:
        return None
    point = np.array([x0 + px + 15, y0 + py + 15]) + delta
    return point if 17 <= point[0] < w - 17 and 17 <= point[1] < h - 17 else None


def track_control_pose(geometry: ReferenceGeometry, ref_gray, moving_gray, reference_uv, shift):
    # Only full-resolution static patches contribute; no pyramid window can include soil.
    pixels, indices = [], []
    for i, p in enumerate(np.asarray(reference_uv, dtype=np.float64)):
        template = cv2.getRectSubPix(ref_gray, (31, 31), tuple(map(float, p)))
        point = _match_patch(template, moving_gray, p - shift, 64)
        if point is None:
            continue
        reverse = cv2.getRectSubPix(moving_gray, (31, 31), tuple(map(float, point)))
        back = _match_patch(reverse, ref_gray, p, 6)
        if back is not None and np.linalg.norm(back - p) <= 0.5:
            pixels.append(point)
            indices.append(i)
    return solve_control_pose(geometry, np.asarray(pixels), np.asarray(indices))


def build_reference_remap(w, h, geometry: ReferenceGeometry, R, t, is_ref=False):
    f = geometry.K[0, 0]
    cx, cy = geometry.K[0, 2], geometry.K[1, 2]
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    x, y = (u - cx) / f, (v - cy) / f
    c = geometry.inverse_depth
    rho = c[0] + c[1] * x + c[2] * y + c[3] * x * x + c[4] * x * y + c[5] * y * y
    valid = np.isfinite(rho) & (rho > 1e-12)
    # Homogeneous inverse-depth projection avoids dividing by near-zero depth.
    a = R[0, 0] * x + R[0, 1] * y + R[0, 2] + t[0] * rho
    b = R[1, 0] * x + R[1, 1] * y + R[1, 2] + t[1] * rho
    z = R[2, 0] * x + R[2, 1] * y + R[2, 2] + t[2] * rho
    valid &= np.isfinite(z) & (z > 1e-12)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        xn, yn = a / z, b / z
        r2 = xn * xn + yn * yn
        factor = 1 + geometry.D[0] * r2 + geometry.D[1] * r2 * r2
        mx, my = f * xn * factor + cx, f * yn * factor + cy
    valid &= np.isfinite(mx) & np.isfinite(my) & (np.abs(mx) < 1e7) & (np.abs(my) < 1e7)
    return np.where(valid, mx, -1).astype(np.float32), np.where(valid, my, -1).astype(np.float32)
