import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

import alignment_engine as engine
from self_calibration import intersect_rays_with_surface


def _make_rich_texture(h: int, w: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.integers(30, 225, (h, w), dtype=np.uint8)
    tex = cv2.GaussianBlur(base, (3, 3), 0.7).astype(np.float32)
    coarse = cv2.resize(rng.integers(0, 60, (h // 16, w // 16), dtype=np.uint8), (w, h), interpolation=cv2.INTER_CUBIC)
    tex = np.clip(0.8 * tex + 0.5 * coarse.astype(np.float32), 0, 255).astype(np.uint8)
    # Add crisp high-contrast corner dots for stable SIFT and Shi-Tomasi tracking.
    for _ in range(900):
        cx = int(rng.integers(6, w - 6))
        cy = int(rng.integers(6, h - 6))
        val = int(rng.choice([10, 245]))
        rad = int(rng.integers(2, 5))
        cv2.circle(tex, (cx, cy), rad, val, -1)
    return tex


def _render_3d_scene_epoch(
    w: int,
    h: int,
    K: np.ndarray,
    bg_tex: np.ndarray,
    mound_tex: np.ndarray,
    subject_box,
    R: np.ndarray,
    t: np.ndarray,
    mound_coef: np.ndarray,
    bg_planes,
    deformation=(0.0, 0.0),
    scramble_lower_half: bool = False,
    seed_scramble: int = 99,
) -> np.ndarray:
    """Render raw camera-k image using exact ray-surface intersection."""
    f, cx, cy = float(K[0, 0]), float(K[0, 2]), float(K[1, 2])
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    dk = np.column_stack([((u - cx) / f).ravel(), ((v - cy) / f).ravel(), np.ones(w * h)])

    # Intersect all rays against background planes; take closest positive Z.
    best_Z = np.full(w * h, np.inf, dtype=np.float64)
    best_uv0 = np.full((w * h, 2), -1.0, dtype=np.float64)
    for coef_p in bg_planes:
        Xp, ok = intersect_rays_with_surface(dk, R, t, np.asarray(coef_p, dtype=np.float64))
        ok &= Xp[:, 2] < best_Z
        Zs = np.where(ok, Xp[:, 2], 1.0)
        u0 = f * Xp[:, 0] / Zs + cx
        v0 = f * Xp[:, 1] / Zs + cy
        best_Z = np.where(ok, Xp[:, 2], best_Z)
        best_uv0[ok, 0] = u0[ok]
        best_uv0[ok, 1] = v0[ok]

    mx_bg = best_uv0[:, 0].reshape(h, w).astype(np.float32)
    my_bg = best_uv0[:, 1].reshape(h, w).astype(np.float32)
    out = cv2.remap(bg_tex, mx_bg, my_bg, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)

    # Overlay tilted 3D mound strictly inside subject_box in Cam-0 reference coords.
    Xm, okm = intersect_rays_with_surface(dk, R, t, np.asarray(mound_coef, dtype=np.float64))
    Zm = np.where(okm, Xm[:, 2], 1.0)
    u0m = f * Xm[:, 0] / Zm + cx
    v0m = f * Xm[:, 1] / Zm + cy
    sx1, sy1, sx2, sy2 = subject_box
    in_mound = okm & (u0m >= sx1) & (u0m < sx2) & (v0m >= sy1) & (v0m < sy2)

    mx_m = (u0m - deformation[0]).reshape(h, w).astype(np.float32)
    my_m = (v0m - deformation[1]).reshape(h, w).astype(np.float32)
    mound_img = cv2.remap(mound_tex, mx_m, my_m, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)

    if scramble_lower_half:
        rng = np.random.default_rng(seed_scramble)
        ymid = (sy1 + sy2) // 2
        scramble = cv2.GaussianBlur(rng.integers(0, 255, (h, w), dtype=np.uint8), (5, 5), 1.0)
        low_mask = in_mound.reshape(h, w) & (v0m.reshape(h, w) >= ymid)
        mound_img[low_mask] = scramble[low_mask]

    mask_m = in_mound.reshape(h, w)
    out[mask_m] = mound_img[mask_m]
    return out


def _measure_patch_shift(ref_gray: np.ndarray, aligned_gray: np.ndarray, box, pad: int = 35):
    x1, y1, x2, y2 = box
    tpl = ref_gray[y1:y2, x1:x2]
    h, w = ref_gray.shape
    sx0, sy0 = max(0, x1 - pad), max(0, y1 - pad)
    sx1, sy1 = min(w, x2 + pad), min(h, y2 + pad)
    res = cv2.matchTemplate(aligned_gray[sy0:sy1, sx0:sx1], tpl, cv2.TM_CCOEFF_NORMED)
    _, score, _, (px, py) = cv2.minMaxLoc(res)
    # 2D quadratic sub-pixel refinement.
    if 0 < px < res.shape[1] - 1 and 0 < py < res.shape[0] - 1:
        a = res[py - 1:py + 2, px - 1:px + 2].astype(np.float64)
        gx, gy = (a[1, 2] - a[1, 0]) * 0.5, (a[2, 1] - a[0, 1]) * 0.5
        hxx = a[1, 2] - 2 * a[1, 1] + a[1, 0]
        hyy = a[2, 1] - 2 * a[1, 1] + a[0, 1]
        hxy = (a[2, 2] - a[2, 0] - a[0, 2] + a[0, 0]) * 0.25
        delta = np.linalg.solve([[hxx, hxy], [hxy, hyy]], [-gx, -gy])
        dx = sx0 + px + delta[0] - x1
        dy = sy0 + py + delta[1] - y1
    else:
        dx = sx0 + px - x1
        dy = sy0 + py - y1
    return float(dx), float(dy), float(score)


class ImageOnlyCalibrationTests(unittest.TestCase):
    def setUp(self):
        self.w, self.h = 800, 600
        self.f, self.cx, self.cy = 700.0, 400.0, 300.0
        self.K = np.array([[self.f, 0.0, self.cx], [0.0, self.f, self.cy], [0.0, 0.0, 1.0]])
        self.subject_box = (270, 130, 530, 470)
        self.bg_tex = _make_rich_texture(self.h, self.w, seed=11)
        self.mound_tex = _make_rich_texture(self.h, self.w, seed=29)
        # Non-coplanar 3D static background: tilted side wall + deep back wall + sloped floor.
        self.bg_planes_3d = [
            np.array([1.0 / 12.0, 0.0, 0.0, 0.0, 0.0, 0.0]),         # back wall Z=12
            np.array([1.0 / 10.5, 0.09, 0.0, 0.0, 0.0, 0.0]),        # right side sloping closer
            np.array([1.0 / 10.5, -0.09, 0.0, 0.0, 0.0, 0.0]),       # left side sloping closer
            np.array([1.0 / 11.0, 0.0, 0.14, 0.0, 0.0, 0.0]),        # bottom floor sloping closer
        ]
        # Tilted 3D mound strictly closer than background (Z ~ 7.5..8.5).
        self.mound_coef = np.array([0.125, 0.03, -0.04, 0.0, 0.0, 0.0])

    def test_static_fundamental_is_invariant_to_match_order(self):
        from self_calibration import _find_static_fundamental

        rng = np.random.default_rng(601)
        xyz = rng.uniform([-3.0, -2.0, 5.0], [3.0, 2.0, 14.0], (240, 3))
        rv = np.radians([1.0, -2.0, 0.5])
        p0 = cv2.projectPoints(xyz, np.zeros(3), np.zeros(3), self.K, None)[0].reshape(-1, 2)
        pk = cv2.projectPoints(xyz, rv, np.array([0.8, 0.1, 0.05]), self.K, None)[0].reshape(-1, 2)
        p0 += rng.normal(0.0, 0.2, p0.shape)
        pk += rng.normal(0.0, 0.2, pk.shape)
        pk[:40] = rng.uniform([0.0, 0.0], [self.w, self.h], (40, 2))
        F, mask = _find_static_fundamental(p0, pk)
        self.assertIsNotNone(F)
        self.assertGreater(int(mask.sum()), 180)
        for perm in (np.arange(len(p0))[::-1], rng.permutation(len(p0))):
            F_perm, mask_perm = _find_static_fundamental(p0[perm], pk[perm])
            np.testing.assert_array_equal(F_perm, F)
            np.testing.assert_array_equal(mask_perm, mask[perm])

    def test_tier0_pure_rotation_3d_relief(self):
        rv_deg = np.array([1.5, -2.0, 1.0])
        R1 = cv2.Rodrigues(np.radians(rv_deg))[0]
        t0 = np.zeros(3)
        im0 = _render_3d_scene_epoch(
            self.w, self.h, self.K, self.bg_tex, self.mound_tex, self.subject_box,
            np.eye(3), t0, self.mound_coef, self.bg_planes_3d, deformation=(0.0, 0.0),
        )
        im1 = _render_3d_scene_epoch(
            self.w, self.h, self.K, self.bg_tex, self.mound_tex, self.subject_box,
            R1, t0, self.mound_coef, self.bg_planes_3d, deformation=(6.0, 11.0),
        )
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            p0, p1 = td / "f0.png", td / "f1.png"
            engine.cv_imwrite(p0, cv2.cvtColor(im0, cv2.COLOR_GRAY2BGR))
            engine.cv_imwrite(p1, cv2.cvtColor(im1, cv2.COLOR_GRAY2BGR))
            res = engine.run_alignment(engine.AlignConfig(
                [str(p0), str(p1)], ref_index=0, mode="3d_surface",
                subject_box=self.subject_box, f_init=self.f, k1_init=0.0, k2_init=0.0,
                output_dir=str(td / "out"), export_anaglyph=False, export_gif=False,
            ))
            self.assertEqual(res.surface_metrics["model"], "pure_rotation")
            ali0 = engine.cv_imread(res.exported_full_paths[0], cv2.IMREAD_GRAYSCALE)
            ali1 = engine.cv_imread(res.exported_full_paths[1], cv2.IMREAD_GRAYSCALE)
            dx, dy, sc = _measure_patch_shift(ali0, ali1, (340, 240, 460, 360))
            self.assertGreater(sc, 0.98)
            np.testing.assert_allclose([dx, dy], [6.0, 11.0], atol=0.3)

    def test_planar_static_2frame_retains_both_axes(self):
        rng = np.random.default_rng(8)
        ref = cv2.GaussianBlur(rng.integers(20, 235, (480, 640), dtype=np.uint8), (3, 3), 0.6)
        moving = cv2.warpAffine(ref, np.float32([[1, 0, 12], [0, 1, 8]]), (640, 480))
        moving[156:356, 257:422] = ref[140:340, 240:405]  # shift=(12,8) + deform=(5,8)
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            p0, p1 = td / "a.png", td / "b.png"
            engine.cv_imwrite(p0, cv2.cvtColor(ref, cv2.COLOR_GRAY2BGR))
            engine.cv_imwrite(p1, cv2.cvtColor(moving, cv2.COLOR_GRAY2BGR))
            res = engine.run_alignment(engine.AlignConfig(
                [str(p0), str(p1)], ref_index=0, mode="3d_surface",
                subject_box=(220, 120, 420, 360), roi_crop_box=(200, 100, 440, 380),
                f_init=500.0, k1_init=0.0, k2_init=0.0,
                output_dir=str(td / "out"), export_anaglyph=False, export_gif=False,
            ))
            self.assertEqual(res.surface_metrics["model"], "planar_static_homography")
            ali0 = engine.cv_imread(res.exported_full_paths[0], cv2.IMREAD_GRAYSCALE)
            ali1 = engine.cv_imread(res.exported_full_paths[1], cv2.IMREAD_GRAYSCALE)
            dx, dy, sc = _measure_patch_shift(ali0, ali1, (270, 190, 370, 290))
            self.assertGreater(sc, 0.98)
            np.testing.assert_allclose([dx, dy], [5.0, 8.0], atol=0.3)

    def test_kg_idr_3d_mound_preserves_horizontal_and_vertical_motion(self):
        txs = [0.0, 0.5, 0.2, 0.7]
        tys = [0.0, 0.1, -0.1, 0.05]
        tzs = [0.0, 0.05, -0.04, 0.08]
        rvecs = [(0, 0, 0), (0.3, -0.6, 0.4), (-0.4, 0.2, -0.5), (0.2, -0.8, 0.3)]
        defs = [(0.0, 0.0), (4.0, 8.0), (8.0, 14.0), (12.0, 22.0)]
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            paths = []
            for k in range(4):
                Rk = cv2.Rodrigues(np.radians(rvecs[k]))[0]
                tk = np.array([txs[k], tys[k], tzs[k]], dtype=np.float64)
                im = _render_3d_scene_epoch(
                    self.w, self.h, self.K, self.bg_tex, self.mound_tex, self.subject_box,
                    Rk, tk, self.mound_coef, self.bg_planes_3d, deformation=defs[k],
                )
                pk = td / f"ep_{k}.png"
                engine.cv_imwrite(pk, cv2.cvtColor(im, cv2.COLOR_GRAY2BGR))
                paths.append(str(pk))
            res = engine.run_alignment(engine.AlignConfig(
                paths, ref_index=0, mode="3d_surface",
                subject_box=self.subject_box, f_init=self.f, k1_init=0.0, k2_init=0.0,
                output_dir=str(td / "out"), export_anaglyph=False, export_gif=False,
            ))
            self.assertIn(res.surface_metrics["model"], ("kg_idr_plane", "kg_idr_quadratic"))
            self.assertGreaterEqual(res.surface_metrics["n_triplets"], 40)
            self.assertLess(res.surface_metrics["kinematic_med_px"], 1.0)
            ali0 = engine.cv_imread(res.exported_full_paths[0], cv2.IMREAD_GRAYSCALE)
            for k in (1, 2, 3):
                alik = engine.cv_imread(res.exported_full_paths[k], cv2.IMREAD_GRAYSCALE)
                dx, dy, sc = _measure_patch_shift(ali0, alik, (340, 220, 460, 340), pad=40)
                self.assertGreater(sc, 0.90)
                np.testing.assert_allclose([dx, dy], defs[k], atol=0.8)

    def test_kg_idr_collapsed_last_reference_frame(self):
        txs = [0.0, 0.45, 0.15, 0.65, 0.35]
        tys = [0.0, 0.08, -0.06, 0.10, -0.04]
        tzs = [0.0, 0.04, -0.03, 0.06, 0.02]
        rvecs = [(0, 0, 0), (0.2, -0.5, 0.3), (-0.3, 0.2, -0.4), (0.1, -0.6, 0.2), (-0.2, -0.3, 0.1)]
        defs = [(0.0, 0.0), (3.0, 6.0), (6.0, 12.0), (9.0, 18.0), (12.0, 24.0)]
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            paths = []
            for k in range(5):
                Rk = cv2.Rodrigues(np.radians(rvecs[k]))[0]
                tk = np.array([txs[k], tys[k], tzs[k]], dtype=np.float64)
                im = _render_3d_scene_epoch(
                    self.w, self.h, self.K, self.bg_tex, self.mound_tex, self.subject_box,
                    Rk, tk, self.mound_coef, self.bg_planes_3d, deformation=defs[k],
                    scramble_lower_half=(k == 4),
                )
                pk = td / f"col_{k}.png"
                engine.cv_imwrite(pk, cv2.cvtColor(im, cv2.COLOR_GRAY2BGR))
                paths.append(str(pk))
            res = engine.run_alignment(engine.AlignConfig(
                paths, ref_index=4, mode="3d_surface",
                subject_box=self.subject_box, f_init=self.f, k1_init=0.0, k2_init=0.0,
                output_dir=str(td / "out"), export_anaglyph=False, export_gif=False,
            ))
            self.assertIn(res.surface_metrics["model"], ("kg_idr_plane", "kg_idr_quadratic"))
            self.assertEqual(res.per_frame_metrics[0]["invalid_oob_px_in_roi"], 0)
            self.assertGreaterEqual(res.surface_metrics["n_triplets"], 30)

    def test_2frame_3d_static_boundary_fallback(self):
        im0 = _render_3d_scene_epoch(
            self.w, self.h, self.K, self.bg_tex, self.mound_tex, self.subject_box,
            np.eye(3), np.zeros(3), self.mound_coef, self.bg_planes_3d, deformation=(0.0, 0.0),
        )
        im1 = _render_3d_scene_epoch(
            self.w, self.h, self.K, self.bg_tex, self.mound_tex, self.subject_box,
            cv2.Rodrigues(np.radians([0.2, -0.5, 0.3]))[0], np.array([0.6, 0.1, 0.05]),
            self.mound_coef, self.bg_planes_3d, deformation=(5.0, 9.0),
        )
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            p0, p1 = td / "t0.png", td / "t1.png"
            engine.cv_imwrite(p0, cv2.cvtColor(im0, cv2.COLOR_GRAY2BGR))
            engine.cv_imwrite(p1, cv2.cvtColor(im1, cv2.COLOR_GRAY2BGR))
            res = engine.run_alignment(engine.AlignConfig(
                [str(p0), str(p1)], ref_index=0, mode="3d_surface",
                subject_box=self.subject_box, f_init=self.f, k1_init=0.0, k2_init=0.0,
                output_dir=str(td / "out"), export_anaglyph=False, export_gif=False,
            ))
            self.assertEqual(res.surface_metrics["model"], "static_boundary_plane")
            self.assertFalse(res.surface_metrics["subject_used_for_estimation"])
            meta = json.loads(Path(res.metadata_path).read_text(encoding="utf-8"))
            self.assertEqual(meta["surface_metrics"]["model"], "static_boundary_plane")

    def test_unequal_timestamps_constant_velocity(self):
        # Days: 0.0, 2.0, 2.5 -> alpha = 0.2, beta = 0.8
        names = ["20261101120000.png", "20261103120000.png", "20261104000000.png"]
        days = [0.0, 2.0, 2.5]
        # Strong non-linear camera jump at epoch 1 relative to weighted interpolation of 0 and 2.
        ts = [np.array([0.0, 0.0, 0.0]), np.array([0.6, 0.1, 0.05]), np.array([0.2, -0.05, 0.0])]
        rvecs = [(0, 0, 0), (0.2, -0.5, 0.3), (-0.1, 0.1, -0.2)]
        defs = [(4.0 * d, 8.0 * d) for d in days]  # (0,0), (8,16), (10,20)
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            paths = []
            for k, name in enumerate(names):
                Rk = cv2.Rodrigues(np.radians(rvecs[k]))[0]
                im = _render_3d_scene_epoch(
                    self.w, self.h, self.K, self.bg_tex, self.mound_tex, self.subject_box,
                    Rk, ts[k], self.mound_coef, self.bg_planes_3d, deformation=defs[k],
                )
                pk = td / name
                engine.cv_imwrite(pk, cv2.cvtColor(im, cv2.COLOR_GRAY2BGR))
                paths.append(str(pk))
            res = engine.run_alignment(engine.AlignConfig(
                paths, ref_index=0, mode="3d_surface",
                subject_box=self.subject_box, f_init=self.f, k1_init=0.0, k2_init=0.0,
                output_dir=str(td / "out"), export_anaglyph=False, export_gif=False,
            ))
            self.assertEqual(res.surface_metrics["timestamp_source"], "parsed_timestamp")
            self.assertIn(res.surface_metrics["model"], ("kg_idr_plane", "kg_idr_quadratic"))
            ali0 = engine.cv_imread(res.exported_full_paths[0], cv2.IMREAD_GRAYSCALE)
            for k in (1, 2):
                alik = engine.cv_imread(res.exported_full_paths[k], cv2.IMREAD_GRAYSCALE)
                dx, dy, sc = _measure_patch_shift(ali0, alik, (340, 220, 460, 340), pad=40)
                self.assertGreater(sc, 0.95)
                np.testing.assert_allclose([dx, dy], defs[k], atol=0.8)

    def test_distortion_precheck_no_false_switch_and_catches_mismatch(self):
        from self_calibration import select_initial_distortion

        w, h, f = 3840, 2160, 1800.0
        cx, cy = w * 0.5, h * 0.5
        K = np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        R = cv2.Rodrigues(np.radians([2.0, -3.5, 2.5]))[0]
        t = np.array([-1.2, 0.7, -0.25], dtype=np.float64)

        rng = np.random.default_rng(123)
        u_grid, v_grid = np.meshgrid(np.linspace(100, w - 100, 14), np.linspace(80, h - 80, 10))
        uv_und = np.column_stack([u_grid.ravel(), v_grid.ravel()])
        z = rng.uniform(4.5, 9.0, len(uv_und))
        X = np.column_stack([(uv_und[:, 0] - cx) / f * z, (uv_und[:, 1] - cy) / f * z, z])

        def make_distorted_pair(k1_true: float, k2_true: float):
            D_true = np.array([k1_true, k2_true, 0.0, 0.0, 0.0], dtype=np.float64)
            p0, _ = cv2.projectPoints(X, np.zeros(3), np.zeros(3), K, D_true)
            pk, _ = cv2.projectPoints(X, cv2.Rodrigues(R)[0], t, K, D_true)
            p0 = p0.reshape(-1, 2) + rng.normal(0.0, 0.25, (len(X), 2))
            pk = pk.reshape(-1, 2) + rng.normal(0.0, 0.25, (len(X), 2))
            des = rng.normal(size=(len(X), 128)).astype(np.float32)
            des /= np.linalg.norm(des, axis=1, keepdims=True) + 1e-12
            return [p0, pk], [des, des.copy()]

        # Case 1: Matching initial distortion (-0.09, 0.005) must NOT switch.
        kpts_m, des_m = make_distorted_pair(-0.09, 0.005)
        k1_s, k2_s, info_ok = select_initial_distortion(kpts_m, des_m, w, h, f, -0.09, 0.005, [(0.0, 0.0), (300.0, -20.0)])
        self.assertFalse(info_ok["switched"])
        self.assertEqual((k1_s, k2_s), (-0.09, 0.005))

        # Case 2: Strongly mismatched initial distortion (-0.09 on a k1=0.0 lens) MUST switch to 0.0.
        kpts_0, des_0 = make_distorted_pair(0.0, 0.0)
        k1_sw, k2_sw, info_sw = select_initial_distortion(kpts_0, des_0, w, h, f, -0.09, 0.005, [(0.0, 0.0), (300.0, -20.0)])
        self.assertTrue(info_sw["switched"])
        self.assertAlmostEqual(k1_sw, 0.0, places=3)
        self.assertAlmostEqual(k2_sw, 0.0, places=3)

        # Case 3: Strongly mismatched initial distortion (0.0 on a k1=-0.15 lens) MUST switch to -0.15.
        kpts_15, des_15 = make_distorted_pair(-0.15, 0.0)
        k1_sw2, k2_sw2, info_sw2 = select_initial_distortion(kpts_15, des_15, w, h, f, 0.0, 0.0, [(0.0, 0.0), (300.0, -20.0)])
        self.assertTrue(info_sw2["switched"])
        self.assertAlmostEqual(k1_sw2, -0.15, places=3)
        self.assertAlmostEqual(k2_sw2, 0.0, places=3)

    def test_largest_valid_roi_does_not_collapse_on_corner_wedge(self):
        mask = np.ones((200, 300), dtype=bool)
        mask[190:, :200] = False
        rect = engine._find_largest_valid_rect(mask, 10, 20)
        self.assertEqual(rect, (10, 20, 310, 210))
        x0, y0, x1, y1 = rect
        self.assertEqual((x1 - x0) * (y1 - y0), 57000)
        self.assertTrue(np.all(mask[y0 - 20:y1 - 20, x0 - 10:x1 - 10]))

        # All-invalid mask must return None so callers fail closed.
        self.assertIsNone(engine._find_largest_valid_rect(np.zeros((50, 60), dtype=bool), 0, 0))


if __name__ == "__main__":
    unittest.main()
