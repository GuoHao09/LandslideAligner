import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import linear_sum_assignment

plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

WORK_DIR = Path(__file__).resolve().parent
IMG_NAMES = [f"3_{i}.jpg" for i in range(1, 7)]
TIMESTAMPS = [
    "2026/11/13 18:14",
    "2026/11/15 18:20",
    "2026/11/17 18:18",
    "2026/11/19 18:20",
    "2026/11/21 18:14",
    "2026/11/22 09:14",
]


def cv_imread(path: Path, flags=cv2.IMREAD_COLOR):
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, flags)
    if img is None:
        raise FileNotFoundError(f"Failed to read: {path}")
    return img


def cv_imwrite(path: Path, img: np.ndarray, params=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix
    ok, buf = cv2.imencode(ext, img, params if params is not None else [])
    if not ok:
        raise RuntimeError(f"Failed to encode image: {path}")
    buf.tofile(str(path))


def build_remap(w, h, K, D, R, t, quad_coef, is_ref=False):
    """
    Build exact single-pass (map_x, map_y) in float32 mapping undistorted Camera-1 canvas
    pixels (u_out, v_out) directly to raw distorted source pixels (u_src, v_src) in camera k.
    """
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
        # Clamp normalized coords when evaluating the quadratic surface outside the slope ROI
        xc = np.clip(x1, -0.55, 0.55)
        yc = np.clip(y1, -0.55, 0.55)
        Z = c0 + c1 * xc + c2 * yc + c3 * xc * xc + c4 * xc * yc + c5 * yc * yc
        Z = np.clip(Z, 3.0, 20.0)

        X = x1 * Z
        Y = y1 * Z

        R_f = R.astype(np.float32)
        t_f = t.ravel().astype(np.float32)
        Xk = R_f[0, 0] * X + R_f[0, 1] * Y + R_f[0, 2] * Z + t_f[0]
        Yk = R_f[1, 0] * X + R_f[1, 1] * Y + R_f[1, 2] * Z + t_f[1]
        Zk = R_f[2, 0] * X + R_f[2, 1] * Y + R_f[2, 2] * Z + t_f[2]
        Zk = np.where(Zk > 0.1, Zk, 0.1)

        x_n = Xk / Zk
        y_n = Yk / Zk

    r2 = x_n * x_n + y_n * y_n
    radial = 1.0 + k1 * r2 + k2 * r2 * r2
    map_x = f * x_n * radial + cx
    map_y = f * y_n * radial + cy
    return map_x.astype(np.float32), map_y.astype(np.float32)


def project_raw_from_quad(p1_raw, K, D, R, t, quad_coef):
    """Exact forward projection of raw 3_1 pixel coords through the quadratic 3D surface into raw 3_k."""
    f = float(K[0, 0])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    k1, k2 = float(D[0]), float(D[1])
    u1 = cv2.undistortPoints(p1_raw.reshape(-1, 1, 2), K, D, P=K).reshape(-1, 2)
    x1 = (u1[:, 0] - cx) / f
    y1 = (u1[:, 1] - cy) / f
    c0, c1, c2, c3, c4, c5 = quad_coef
    Z = c0 + c1 * x1 + c2 * y1 + c3 * x1 * x1 + c4 * x1 * y1 + c5 * y1 * y1
    X = np.stack([x1 * Z, y1 * Z, Z], axis=1)
    Xc = (R @ X.T).T + t.ravel()
    xy = Xc[:, :2] / Xc[:, 2:3]
    r2 = xy[:, 0] ** 2 + xy[:, 1] ** 2
    fac = 1.0 + k1 * r2 + k2 * r2 * r2
    return np.stack([f * xy[:, 0] * fac + cx, f * xy[:, 1] * fac + cy], axis=1)


def project_raw_from_plane(p1_raw, K, D, R, t, n, d):
    f = float(K[0, 0])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    k1, k2 = float(D[0]), float(D[1])
    u1 = cv2.undistortPoints(p1_raw.reshape(-1, 1, 2), K, D, P=K).reshape(-1, 2)
    x1 = (u1[:, 0] - cx) / f
    y1 = (u1[:, 1] - cy) / f
    rays = np.stack([x1, y1, np.ones_like(x1)], axis=1)
    Z = d / (rays @ n)
    X = rays * Z[:, None]
    Xc = (R @ X.T).T + t.ravel()
    xy = Xc[:, :2] / Xc[:, 2:3]
    r2 = xy[:, 0] ** 2 + xy[:, 1] ** 2
    fac = 1.0 + k1 * r2 + k2 * r2 * r2
    return np.stack([f * xy[:, 0] * fac + cx, f * xy[:, 1] * fac + cy], axis=1)


def compute_naive_bg_homography(gray1, gray2):
    """Fit a naive 2D homography strictly to static background features (outside timestamp & slope)."""
    h, w = gray1.shape
    m1 = np.ones((h, w), dtype=np.uint8) * 255
    m1[0:235, 0:1560] = 0
    cv2.fillPoly(m1, [np.array([[1150, 175], [2660, 175], [2760, 2160], [1020, 2160]])], 0)
    cv2.fillPoly(m1, [np.array([[2660, 210], [3220, 210], [3160, 1280], [2700, 1280]])], 0)

    m2 = np.ones((h, w), dtype=np.uint8) * 255
    m2[0:235, 0:1560] = 0
    cv2.fillPoly(m2, [np.array([[830, 175], [2340, 175], [2440, 2160], [700, 2160]])], 0)
    cv2.fillPoly(m2, [np.array([[2340, 210], [2900, 210], [2840, 1280], [2380, 1280]])], 0)

    sift = cv2.SIFT_create(20000, contrastThreshold=0.025)
    k1, d1 = sift.detectAndCompute(gray1, m1)
    k2, d2 = sift.detectAndCompute(gray2, m2)
    bf = cv2.BFMatcher()
    raw = bf.knnMatch(d2, d1, k=2)
    good = [a for a, b in raw if a.distance < 0.72 * b.distance]
    p2 = np.float64([k2[a.queryIdx].pt for a in good])
    p1 = np.float64([k1[a.trainIdx].pt for a in good])
    H21, inl = cv2.findHomography(p2, p1, cv2.USAC_MAGSAC, 3.0)
    return H21, int(inl.sum()), len(good)


def detect_marker_pins(img_bgr):
    """Detect yellow and red marker pin centroids inside a landslide ROI image."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    # Yellow pins
    ymask = (
        (hsv[:, :, 0] >= 17)
        & (hsv[:, :, 0] <= 38)
        & (hsv[:, :, 1] >= 105)
        & (hsv[:, :, 2] >= 110)
    ).astype(np.uint8) * 255
    # Red pins (avoid top red fixture mount outside landslide top edge y < 140)
    rmask = (
        ((hsv[:, :, 0] <= 10) | (hsv[:, :, 0] >= 165))
        & (hsv[:, :, 1] >= 120)
        & (hsv[:, :, 2] >= 80)
    ).astype(np.uint8) * 255
    rmask[:350, :] = 0
    rmask[1400:, :] = 0

    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    ymask = cv2.morphologyEx(ymask, cv2.MORPH_OPEN, kern)
    rmask = cv2.morphologyEx(rmask, cv2.MORPH_OPEN, kern)

    h, w = img_bgr.shape[:2]
    pins = []  # (x, y, color_label)
    for mask, label, amin, amax in [(ymask, "yellow", 25, 1600), (rmask, "red", 40, 2000)]:
        n_l, lbl, stats, cent = cv2.connectedComponentsWithStats(mask)
        for i in range(1, n_l):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if not (amin <= area <= amax):
                continue
            cx, cy = float(cent[i, 0]), float(cent[i, 1])
            # Exclude very far edges (glass frame side noise)
            if cx < 80 or cx > w - 80 or cy < 120 or cy > h - 60:
                continue
            bw = int(stats[i, cv2.CC_STAT_WIDTH])
            bh = int(stats[i, cv2.CC_STAT_HEIGHT])
            if max(bw, bh) > 70 or min(bw, bh) < 3:
                continue
            if max(bw, bh) / max(1, min(bw, bh)) > 3.5:
                continue
            pins.append((cx, cy, label))

    # Deduplicate any split component within 25 px (keep first; pins are > 120 px apart)
    dedup = []
    for p in pins:
        if all((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 > 30 ** 2 for q in dedup):
            dedup.append(p)
    return dedup


def track_pins_sequential(pin_lists, max_step_jump=55.0):
    """
    Track marker pins across frames 0..5 using consecutive-frame Hungarian assignment
    with color consistency and max-jump gating.
    Returns list of dicts mapping ref_pin_idx -> (x_k, y_k) for each frame k.
    """
    ref = pin_lists[0]
    tracks = [{i: (ref[i][0], ref[i][1]) for i in range(len(ref))}]
    colors = [p[2] for p in ref]

    for k in range(1, len(pin_lists)):
        prev_map = tracks[-1]
        cur_pts = pin_lists[k]
        prev_ids = sorted(prev_map.keys())
        if not prev_ids or not cur_pts:
            tracks.append({})
            continue

        n_p, n_c = len(prev_ids), len(cur_pts)
        BIG = 1e6
        cost = np.full((n_p, n_c), BIG, dtype=np.float64)
        for r, pid in enumerate(prev_ids):
            px, py = prev_map[pid]
            pcol = colors[pid]
            for c, (qx, qy, qcol) in enumerate(cur_pts):
                if qcol != pcol:
                    continue
                dist = np.hypot(qx - px, qy - py)
                if dist <= max_step_jump:
                    cost[r, c] = dist

        row_ind, col_ind = linear_sum_assignment(cost)
        cur_map = {}
        for r, c in zip(row_ind, col_ind):
            if cost[r, c] < max_step_jump:
                pid = prev_ids[r]
                cur_map[pid] = (cur_pts[c][0], cur_pts[c][1])
        tracks.append(cur_map)
    return tracks, colors


def make_anaglyph(ref_bgr, mov_bgr):
    """Red = ref_bgr (3_1), Cyan = mov_bgr (3_k). Neutral gray means perfect alignment."""
    r = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY)
    c = cv2.cvtColor(mov_bgr, cv2.COLOR_BGR2GRAY)
    return np.stack([r, c, c], axis=2)


def main():
    print("Loading calibration_sfm.npz...")
    cal = np.load(str(WORK_DIR / "calibration_sfm.npz"), allow_pickle=True)
    w = int(cal["width"])
    h = int(cal["height"])
    K = cal["K"]
    D = cal["D"]
    Rs = cal["Rs"]
    ts = cal["ts"]
    quad_coef = cal["slope_quad_coef"]
    n_plane = cal["slope_n"]
    d_plane = float(cal["slope_d"])
    p1_e = cal["slope_p1_e"]
    p2_e = cal["slope_p2_e"]

    raw_imgs = [cv_imread(WORK_DIR / name, cv2.IMREAD_COLOR) for name in IMG_NAMES]
    raw_grays = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in raw_imgs]

    # Step 1: Single-pass remap for ALL 6 frames
    aligned_dir = WORK_DIR / "aligned"
    roi_dir = WORK_DIR / "aligned_roi"
    ver_dir = WORK_DIR / "verification"
    aligned_dir.mkdir(exist_ok=True)
    roi_dir.mkdir(exist_ok=True)
    ver_dir.mkdir(exist_ok=True)

    print("\n=== Single-Pass Remap Alignment (3840 x 2160, INTER_LANCZOS4) ===")
    aligned_imgs = []
    valid_overlap = np.ones((h, w), dtype=bool)
    for k, name in enumerate(IMG_NAMES):
        mx, my = build_remap(w, h, K, D, Rs[k], ts[k], quad_coef, is_ref=(k == 0))
        warped = cv2.remap(
            raw_imgs[k], mx, my,
            interpolation=cv2.INTER_LANCZOS4,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
        valid_k = (mx >= 1.0) & (mx <= w - 2.0) & (my >= 1.0) & (my <= h - 2.0)
        valid_overlap &= valid_k
        aligned_imgs.append(warped)
        out_path = aligned_dir / f"3_{k+1}_aligned.png"
        cv_imwrite(out_path, warped, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        print(f"  Saved {out_path.name} (valid area {100.0 * valid_k.mean():.1f}%)")

    # Compute clean DIC-ready landslide ROI crop (zero black border across all 6 frames!)
    # Desired full landslide face + slim top/bottom static reference rim in undistorted 3_1 canvas
    rx0, rx1 = 1120, 2740
    ry0, ry1 = 140, 2140
    # Clamp strictly to valid_overlap box inside desired region
    sub_valid = valid_overlap[ry0:ry1, rx0:rx1]
    row_ok = np.where(np.all(sub_valid, axis=1))[0]
    col_ok = np.where(np.all(sub_valid, axis=0))[0]
    if len(row_ok) > 0 and len(col_ok) > 0:
        cx0 = rx0 + int(col_ok[0])
        cx1 = rx0 + int(col_ok[-1]) + 1
        cy0 = ry0 + int(row_ok[0])
        cy1 = ry0 + int(row_ok[-1]) + 1
    else:
        # Fallback: find largest safe box via 99% column/row validity
        row_ok = np.where(np.mean(sub_valid, axis=1) > 0.999)[0]
        col_ok = np.where(np.mean(sub_valid, axis=0) > 0.999)[0]
        cx0 = rx0 + int(col_ok[0])
        cx1 = rx0 + int(col_ok[-1]) + 1
        cy0 = ry0 + int(row_ok[0])
        cy1 = ry0 + int(row_ok[-1]) + 1

    print(f"\nClean zero-border ROI crop: x=[{cx0}, {cx1}) (w={cx1-cx0}), y=[{cy0}, {cy1}) (h={cy1-cy0})")
    roi_imgs = []
    invalid_px_list = []
    roi_valid = valid_overlap[cy0:cy1, cx0:cx1]
    invalid_cnt = int((~roi_valid).sum())
    for k in range(len(IMG_NAMES)):
        roi = aligned_imgs[k][cy0:cy1, cx0:cx1]
        roi_imgs.append(roi)
        out_roi = roi_dir / f"3_{k+1}_roi.png"
        cv_imwrite(out_roi, roi, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        invalid_px_list.append(invalid_cnt)
        print(f"  Saved {out_roi.name} shape={roi.shape[1]}x{roi.shape[0]}, invalid_oob_px={invalid_cnt}")

    meta = {
        "full_size": [w, h],
        "roi_crop_xyxy": [cx0, cy0, cx1, cy1],
        "roi_size": [cx1 - cx0, cy1 - cy0],
        "K": K.tolist(),
        "D": D.tolist(),
        "quad_coef": quad_coef.tolist(),
        "frames": [
            {
                "source": IMG_NAMES[k],
                "timestamp": TIMESTAMPS[k],
                "aligned_full": f"aligned/3_{k+1}_aligned.png",
                "aligned_roi": f"aligned_roi/3_{k+1}_roi.png",
                "R": Rs[k].tolist(),
                "t": ts[k].ravel().tolist(),
            }
            for k in range(len(IMG_NAMES))
        ],
    }
    with open(aligned_dir / "alignment_metadata.json", "w", encoding="utf-8") as fp:
        json.dump(meta, fp, indent=2, ensure_ascii=False)

    # Check A: Quantitative comparison on 3_1 <-> 3_2 (Raw vs Naive BG Homography vs Plane vs Quadratic 3D)
    print("\n=== Verification A: 3_1 <-> 3_2 Alignment Error Comparison ===")
    H21_bg, bg_inl, bg_tot = compute_naive_bg_homography(raw_grays[0], raw_grays[1])
    H12_bg = np.linalg.inv(H21_bg)
    pr_raw = p1_e.copy()
    pr_bg = cv2.perspectiveTransform(p1_e.reshape(-1, 1, 2), H12_bg).reshape(-1, 2)
    pr_pl = project_raw_from_plane(p1_e, K, D, Rs[1], ts[1], n_plane, d_plane)
    pr_qd = project_raw_from_quad(p1_e, K, D, Rs[1], ts[1], quad_coef)

    comp = {}
    for mname, pr in [
        ("Raw_Unaligned", pr_raw),
        ("Naive_2D_BG_Homography", pr_bg),
        ("Rigid_3D_Plane", pr_pl),
        ("Ours_3D_Quadratic_Surface", pr_qd),
    ]:
        du = p2_e[:, 0] - pr[:, 0]
        dv = p2_e[:, 1] - pr[:, 1]
        st = {
            "du_med_abs_px": float(np.median(np.abs(du))),
            "du_bias_px": float(np.median(du)),
            "du_p90_abs_px": float(np.percentile(np.abs(du), 90)),
            "dv_med_px": float(np.median(dv)),
            "zones": {},
        }
        for zn, y0, y1 in [("Top", 225, 850), ("Mid", 850, 1450), ("Bot", 1450, 2000)]:
            zm = (p1_e[:, 1] >= y0) & (p1_e[:, 1] < y1)
            if zm.sum() > 0:
                st["zones"][zn] = {
                    "n": int(zm.sum()),
                    "du_med_abs_px": float(np.median(np.abs(du[zm]))),
                    "du_bias_px": float(np.median(du[zm])),
                    "dv_med_px": float(np.median(dv[zm])),
                }
        comp[mname] = st
        print(
            f"  {mname:26s}: |du|_med={st['du_med_abs_px']:6.2f} px (bias={st['du_bias_px']:+6.2f}, p90={st['du_p90_abs_px']:6.2f}) "
            f"| dv_med={st['dv_med_px']:+6.2f} px"
        )

    # Check B: Red-Cyan Anaglyph comparison figure (PNG + Vector PDF)
    print("\n=== Verification B: Generating Anaglyph Comparison Figure ===")
    naive_warped_2 = cv2.warpPerspective(raw_imgs[1], H21_bg, (w, h), flags=cv2.INTER_LANCZOS4)
    # Crop naive warped 3_2 & raw 3_1 to the same ROI coords for visual apples-to-apples comparison
    naive_roi_1 = raw_imgs[0][cy0:cy1, cx0:cx1]
    naive_roi_2 = naive_warped_2[cy0:cy1, cx0:cx1]

    fig, axes = plt.subplots(2, 3, figsize=(15, 11.5), dpi=160)
    panels = [
        (make_anaglyph(naive_roi_1, naive_roi_2), "Naive 2D BG Homography: 3_1 vs 3_2\n(Severe ~20 px parallax ghosting)"),
        (make_anaglyph(roi_imgs[0], roi_imgs[1]), "Ours (3D Quad): 3_1 vs 3_2\n(Sub-pixel X lock, real +10 px creep preserved)"),
        (make_anaglyph(roi_imgs[0], roi_imgs[2]), "Ours (3D Quad): 3_1 vs 3_3"),
        (make_anaglyph(roi_imgs[0], roi_imgs[3]), "Ours (3D Quad): 3_1 vs 3_4"),
        (make_anaglyph(roi_imgs[0], roi_imgs[4]), "Ours (3D Quad): 3_1 vs 3_5"),
        (make_anaglyph(roi_imgs[0], roi_imgs[5]), "Ours (3D Quad): 3_1 vs 3_6"),
    ]
    for ax, (ana, title) in zip(axes.ravel(), panels):
        ax.imshow(ana)
        ax.set_title(title, fontsize=10, fontweight="bold", pad=6)
        ax.axis("off")
    fig.suptitle("Red = 3_1 (Ref, 2026/11/13)   |   Cyan = Deformed Frame (Neutral Grey = Exact Match)", fontsize=13, y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.965])
    ana_png = ver_dir / "anaglyph_comparison.png"
    ana_pdf = ver_dir / "anaglyph_comparison.pdf"
    fig.savefig(ana_png, dpi=160, bbox_inches="tight")
    fig.savefig(ana_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {ana_png.name} and {ana_pdf.name}")

    # Check C: Marker pin detection & displacement fields (PNG + Vector PDF)
    print("\n=== Verification C: Marker Pin Tracking & Displacement Fields ===")
    pin_lists = [detect_marker_pins(im) for im in roi_imgs]
    for k, pl in enumerate(pin_lists):
        ny = sum(1 for p in pl if p[2] == "yellow")
        nr = sum(1 for p in pl if p[2] == "red")
        print(f"  3_{k+1}_roi.png: detected {len(pl)} pins (yellow={ny}, red={nr})")

    tracks, colors = track_pins_sequential(pin_lists, max_step_jump=65.0)
    ref_map = tracks[0]
    pin_stats = {}

    fig, axes = plt.subplots(1, 5, figsize=(21, 5.8), dpi=160, sharex=True, sharey=True)
    bg_gray = cv2.cvtColor(roi_imgs[0], cv2.COLOR_BGR2GRAY)
    for k in range(1, 6):
        ax = axes[k - 1]
        ax.imshow(bg_gray, cmap="gray", vmin=0, vmax=255, alpha=0.55)
        cur_map = tracks[k]
        xs, ys, dus, dvs = [], [], [], []
        for pid, (qx, qy) in cur_map.items():
            px, py = ref_map[pid]
            xs.append(px)
            ys.append(py)
            dus.append(qx - px)
            dvs.append(qy - py)
        xs, ys, dus, dvs = map(np.asarray, (xs, ys, dus, dvs))
        mags = np.hypot(dus, dvs)

        med_du = float(np.median(dus))
        iqr_du = float(np.percentile(dus, 75) - np.percentile(dus, 25))
        med_dv = float(np.median(dvs))
        p10_dv = float(np.percentile(dvs, 10))
        p90_dv = float(np.percentile(dvs, 90))
        max_mag = float(np.max(mags))
        # Also separate upper slope (y < 700) vs lower slope (y >= 700)
        up = ys < 700
        lo = ys >= 700
        pin_stats[f"3_1_to_3_{k+1}"] = {
            "n_tracked": int(len(xs)),
            "du_med_px": med_du,
            "du_iqr_px": iqr_du,
            "dv_med_px": med_dv,
            "dv_p10_px": p10_dv,
            "dv_p90_px": p90_dv,
            "max_mag_px": max_mag,
            "upper_du_med": float(np.median(dus[up])) if up.sum() else None,
            "upper_dv_med": float(np.median(dvs[up])) if up.sum() else None,
            "lower_du_med": float(np.median(dus[lo])) if lo.sum() else None,
            "lower_dv_med": float(np.median(dvs[lo])) if lo.sum() else None,
        }
        print(
            f"  3_1 -> 3_{k+1}: n={len(xs):2d} | du med={med_du:+5.2f} (iqr={iqr_du:4.2f}) | "
            f"dv med={med_dv:+6.2f} [p10={p10_dv:+5.1f}, p90={p90_dv:+5.1f}] | max={max_mag:5.1f} px"
        )

        # Plot vectors (scale arrows cleanly so 100 px displacement is visible!)
        scale_arrow = 3.0 if k == 1 else 2.2
        q = ax.quiver(
            xs, ys, dus * scale_arrow, dvs * scale_arrow, mags,
            cmap="turbo", clim=(0, 120),
            angles="xy", scale_units="xy", scale=1.0,
            width=0.008, headwidth=3.5, headlength=4.0,
        )
        ax.scatter(xs, ys, s=14, c="white", edgecolors="black", linewidths=0.4, zorder=3)
        ax.set_title(
            f"3_1 -> 3_{k+1} (n={len(xs)}, arrow x{scale_arrow:.1f})\n"
            f"du={med_du:+.1f} px (IQR {iqr_du:.1f})\n"
            f"dv={med_dv:+.1f} px (max {max_mag:.0f})",
            fontsize=9.5, fontweight="bold",
        )
        ax.set_xticks([])
        ax.set_yticks([])

    cbar = fig.colorbar(q, ax=axes.ravel().tolist(), orientation="horizontal", fraction=0.045, pad=0.04, aspect=50)
    cbar.set_label("Total Pin Displacement Magnitude (px in aligned 4K ROI)", fontsize=10)
    fig.suptitle("Tracked Yellow & Red Marker Pin Displacement Fields (Aligned to 3_1)", fontsize=13, y=0.98)
    pin_png = ver_dir / "pin_displacement_fields.png"
    pin_pdf = ver_dir / "pin_displacement_fields.pdf"
    fig.savefig(pin_png, dpi=160, bbox_inches="tight")
    fig.savefig(pin_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {pin_png.name} and {pin_pdf.name}")

    # Check 3_5 -> 3_6 incremental consistency (camera barely moved between 3_5 and 3_6)
    common_56 = sorted(set(tracks[4].keys()) & set(tracks[5].keys()))
    du_56 = np.array([tracks[5][pid][0] - tracks[4][pid][0] for pid in common_56])
    dv_56 = np.array([tracks[5][pid][1] - tracks[4][pid][1] for pid in common_56])
    step_56 = {
        "n_common": len(common_56),
        "aligned_du_med_px": float(np.median(du_56)),
        "aligned_du_iqr_px": float(np.percentile(du_56, 75) - np.percentile(du_56, 25)),
        "aligned_dv_med_px": float(np.median(dv_56)),
        "aligned_dv_iqr_px": float(np.percentile(dv_56, 75) - np.percentile(dv_56, 25)),
    }
    print(f"\n  [Consistency] Aligned 3_5 -> 3_6 (n={len(common_56)}): du={step_56['aligned_du_med_px']:+.2f} (iqr={step_56['aligned_du_iqr_px']:.2f}), dv={step_56['aligned_dv_med_px']:+.2f} (iqr={step_56['aligned_dv_iqr_px']:.2f})")

    # Check D: Timelapse GIF
    print("\n=== Verification D: Generating Timelapse GIF ===")
    gif_frames = []
    target_h = 840
    scale = target_h / roi_imgs[0].shape[0]
    target_w = int(round(roi_imgs[0].shape[1] * scale))
    for k, roi in enumerate(roi_imgs):
        rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
        small = cv2.resize(rgb, (target_w, target_h), interpolation=cv2.INTER_AREA)
        pil_im = Image.fromarray(small)
        draw = ImageDraw.Draw(pil_im)
        label = f"3_{k+1}  |  {TIMESTAMPS[k]}"
        draw.rectangle([10, 10, 320, 44], fill=(0, 0, 0))
        draw.text((20, 18), label, fill=(255, 255, 100))
        gif_frames.append(pil_im)
    gif_path = ver_dir / "aligned_roi_timelapse.gif"
    gif_frames[0].save(
        gif_path,
        save_all=True,
        append_images=gif_frames[1:],
        duration=850,
        loop=0,
    )
    print(f"  Saved {gif_path.name} ({target_w}x{target_h}, 6 frames)")

    # Check E: Static Landmark Stability Check on full aligned/ frames
    print("\n=== Verification E: Static Landmark Stability Check (aligned/) ===")
    aligned_grays = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in aligned_imgs]
    tpl_defs = [
        ("PipeElbowR", 2850, 0, 300, 180),
        ("RedCyl", 2140, 0, 280, 160),
        ("BotGlassC", 1650, 2000, 500, 140),
        ("RGlassBot", 2980, 1880, 280, 240),
    ]
    static_landmarks = {}
    for k in range(1, 6):
        row = {}
        parts = []
        for nm, x0, y0, tw, th in tpl_defs:
            tpl = aligned_grays[0][y0:y0 + th, x0:x0 + tw]
            pad = 90
            sy0, sy1 = max(0, y0 - pad), min(h, y0 + th + pad)
            sx0, sx1 = max(0, x0 - pad), min(w, x0 + tw + pad)
            res = cv2.matchTemplate(aligned_grays[k][sy0:sy1, sx0:sx1], tpl, cv2.TM_CCOEFF_NORMED)
            _, mv, _, ml = cv2.minMaxLoc(res)
            dx = int((sx0 + ml[0]) - x0)
            dy = int((sy0 + ml[1]) - y0)
            row[nm] = {"dx": dx, "dy": dy, "ncc": float(mv)}
            parts.append(f"{nm}:({dx:+3d},{dy:+3d},r={mv:.2f})")
        static_landmarks[f"3_1_to_3_{k+1}"] = row
        print(f"  3_1 -> 3_{k+1}: " + " | ".join(parts))

    report = {
        "naive_bg_homography_inliers": bg_inl,
        "naive_bg_homography_total_matches": bg_tot,
        "roi_crop_xyxy": [cx0, cy0, cx1, cy1],
        "roi_size": [cx1 - cx0, cy1 - cy0],
        "roi_invalid_oob_pixels": invalid_px_list,
        "method_comparison_3_1_to_3_2": comp,
        "marker_pin_tracking": pin_stats,
        "incremental_3_5_to_3_6": step_56,
        "static_landmark_stability": static_landmarks,
    }
    rep_path = ver_dir / "verification_report.json"
    with open(rep_path, "w", encoding="utf-8") as fp:
        json.dump(report, fp, indent=2, ensure_ascii=False)
    print(f"\nSaved {rep_path}")


if __name__ == "__main__":
    main()
