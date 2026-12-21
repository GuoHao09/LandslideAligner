import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

import alignment_engine as engine
from independent_reference import (
    SCHEMA, ReferenceGeometry, build_reference_remap, load_reference_geometry,
    project_controls, solve_control_pose, track_control_pose, validate_controls,
)


def geometry():
    f, cx, cy = 500.0, 320.0, 240.0
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
    pixels = np.array([(x, y) for x in (70, 130, 510, 570) for y in (80, 160, 240, 320, 400)], dtype=float)
    z = 10 + np.arange(len(pixels)) % 3
    xyz = np.column_stack([(pixels[:, 0] - cx) / f * z, (pixels[:, 1] - cy) / f * z, z])
    return ReferenceGeometry(K, np.zeros(5), np.array([0.1, 0, 0, 0, 0, 0.]), xyz, "test", "Synthetic independent geometry")


def payload(g):
    return {
        "format": SCHEMA, "version": 1, "reference_image": "ref.png",
        "width": 640, "height": 480, "provenance": g.provenance,
        "f": 500, "cx": 320, "cy": 240, "k1": 0, "k2": 0,
        "inverse_depth": g.inverse_depth.tolist(), "static_points": g.static_points.tolist(),
    }


def render_scene(camera_shift=(0, 0), deformation=(0, 0)):
    rng = np.random.default_rng(8)
    ref = cv2.GaussianBlur(rng.integers(20, 235, (480, 640), dtype=np.uint8), (3, 3), 0.6)
    dx, dy = camera_shift
    moving = cv2.warpAffine(ref, np.float32([[1, 0, dx], [0, 1, dy]]), (640, 480))
    subject = ref[140:340, 240:400]
    x, y = 240 + dx + deformation[0], 140 + dy + deformation[1]
    moving[y:y + 200, x:x + 160] = subject
    return ref, moving


class GeometryTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("LANDSLIDE_NATIVE_TEST_EXE"), "Native harness not configured")
    def test_native_pipeline_retains_deformation(self):
        g = geometry()
        uv = project_controls(g)
        g.static_points = np.column_stack([(uv - [320, 240]) / 500 * 10, np.full(len(uv), 10)])
        ref, moving = render_scene((12, 8), (5, 10))
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            for name, im in [("ref.png", ref), ("moving.png", moving)]:
                engine.cv_imwrite(td / name, cv2.cvtColor(im, cv2.COLOR_GRAY2BGR))
            (td / "geometry.json").write_text(json.dumps(payload(g)), encoding="utf-8")
            invalid = payload(g)
            invalid["inverse_depth"] = [0] * 6
            (td / "invalid.json").write_text(json.dumps(invalid), encoding="utf-8")
            done = subprocess.run([os.environ["LANDSLIDE_NATIVE_TEST_EXE"], str(td)], capture_output=True, timeout=60)
            self.assertEqual(done.returncode, 0, (done.stdout + done.stderr).decode("utf-8", errors="replace"))
            aligned = engine.cv_imread(td / "native_output/aligned_full/moving_aligned.png", cv2.IMREAD_GRAYSCALE)
            _, score, _, peak = cv2.minMaxLoc(cv2.matchTemplate(
                aligned[170:320, 250:400], ref[190:290, 270:370], cv2.TM_CCOEFF_NORMED))
            self.assertGreater(score, 0.99)
            self.assertEqual((peak[0] - 20, peak[1] - 20), (5, 10))
            meta = json.loads((td / "native_output/alignment_metadata.json").read_text(encoding="utf-8"))
            self.assertFalse(meta["subject_used_for_estimation"])
            self.assertIsNone(meta["surface_error_px"])
            self.assertEqual(meta["surface_model"], "independent_inverse_depth")
            self.assertNotIn("quad_coef", meta)
            self.assertFalse(list((td / "invalid_output").rglob("*_aligned.png")))

    def test_missing_geometry_uses_image_only_mode(self):
        with self.assertRaises(FileNotFoundError):
            engine.run_alignment(engine.AlignConfig(["missing1.png", "missing2.png"]))

    def test_load_and_reject_wrong_identity_and_values(self):
        with tempfile.TemporaryDirectory() as td:
            file = Path(td) / "geometry.json"
            data = payload(geometry())
            file.write_text(json.dumps(data), encoding="utf-8")
            g = load_reference_geometry(str(file), "ref.png", 640, 480)
            np.testing.assert_array_equal(g.inverse_depth, data["inverse_depth"])
            for key, value in [
                ("reference_image", "wrong.png"), ("width", 800), ("provenance", ""),
                ("inverse_depth", [float("nan")] * 6), ("f", -1),
                ("static_points", data["static_points"][:5]),
                ("static_points", [data["static_points"][0]] * 12),
            ]:
                with self.subTest(key=key, value=str(value)[:50]):
                    bad = dict(data)
                    bad[key] = value
                    file.write_text(json.dumps(bad), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        load_reference_geometry(str(file), "ref.png", 640, 480)

    def test_exclusion_and_patch_margin(self):
        g = geometry()
        mask = np.full((480, 640), 255, np.uint8)
        validate_controls(g, mask)
        mask[75:85, 75:85] = 0
        with self.assertRaisesRegex(ValueError, "patches"):
            validate_controls(g, mask)

    def test_tilted_plane_uses_exact_inverse_depth(self):
        g = geometry()
        # Plane: 0.3 X + 0.5 Y + Z = 10.
        g.inverse_depth = np.array([0.1, 0.03, 0.05, 0, 0, 0])
        t = np.array([0.4, 0.2, 0.1])
        R = cv2.Rodrigues(np.array([0.01, -0.02, 0.005]))[0]
        mx, my = build_reference_remap(640, 480, g, R, t)
        uv = np.array([[200, 150], [320, 240], [460, 350]], dtype=float)
        rays = np.column_stack([(uv - [320, 240]) / 500, np.ones(len(uv))])
        xyz = rays * (10 / (rays @ np.array([0.3, 0.5, 1])))[:, None]
        expected = cv2.projectPoints(xyz, cv2.Rodrigues(R)[0], t, g.K, g.D)[0].reshape(-1, 2)
        observed = np.column_stack([mx[uv[:, 1].astype(int), uv[:, 0].astype(int)],
                                    my[uv[:, 1].astype(int), uv[:, 0].astype(int)]])
        np.testing.assert_allclose(observed, expected, atol=3e-5)

    def test_known_static_pose_preserves_both_motion_components(self):
        g = geometry()
        motion = np.array([5.0, 10.0])
        for t in ([0.4, 0, 0], [0, 0.4, 0], [0.3, -0.2, 0]):
            with self.subTest(t=t):
                t = np.asarray(t)
                pixels = cv2.projectPoints(g.static_points, np.zeros(3), t, g.K, g.D)[0].reshape(-1, 2)
                R, fitted_t, stats = solve_control_pose(g, pixels, np.arange(len(pixels)))
                mx, my = build_reference_remap(640, 480, g, R, fitted_t)
                source = np.array([mx[240, 320], my[240, 320]])
                moving_point = np.array([320, 240]) + 500 * t[:2] / 10 + motion
                np.testing.assert_allclose(moving_point - source, motion, atol=1e-4)
                self.assertLess(stats["pose_p95_px"], 1e-4)
                np.testing.assert_array_equal(g.inverse_depth, [0.1, 0, 0, 0, 0, 0])

    def test_invalid_depth_is_not_clamped_into_a_fake_surface(self):
        g = geometry()
        g.inverse_depth[:] = 0
        mx, my = build_reference_remap(32, 32, g, np.eye(3), np.zeros(3))
        self.assertTrue(np.all(mx == -1) and np.all(my == -1))

    def test_static_tracking_ignores_changed_subject(self):
        g = geometry()
        # All background controls lie on Z=10 for this image-translation fixture.
        uv = project_controls(g)
        g.static_points = np.column_stack([(uv - [320, 240]) / 500 * 10, np.full(len(uv), 10)])
        ref, mov_a = render_scene((12, 8), (5, 10))
        _, mov_b = render_scene((12, 8), (-17, 24))
        first = track_control_pose(g, ref, mov_a, uv, (-12, -8))
        second = track_control_pose(g, ref, mov_b, uv, (-12, -8))
        np.testing.assert_allclose(first[1], [0.24, 0.16, 0], atol=0.003)
        np.testing.assert_allclose(first[1], second[1], atol=1e-8)

    def test_textureless_controls_fail_closed(self):
        g = geometry()
        image = np.zeros((480, 640), np.uint8)
        with self.assertRaisesRegex(ValueError, "Too few"):
            track_control_pose(g, image, image, project_controls(g), (0, 0))

    def test_fractional_camera_translation(self):
        g = geometry()
        uv = project_controls(g)
        g.static_points = np.column_stack([(uv - [320, 240]) / 500 * 10, np.full(len(uv), 10)])
        ref, _ = render_scene()
        for dx, dy in [(12.25, 8.6), (-4.4, 6.3), (0.15, -0.2)]:
            with self.subTest(translation=(dx, dy)):
                moving = cv2.warpAffine(
                    ref, np.float32([[1, 0, dx], [0, 1, dy]]), (640, 480), flags=cv2.INTER_CUBIC)
                R, t, _ = track_control_pose(g, ref, moving, uv, (-dx, -dy))
                mx, my = build_reference_remap(640, 480, g, R, t)
                np.testing.assert_allclose([mx[240, 320] - 320, my[240, 320] - 240],
                                           [dx, dy], atol=0.12)

    def test_end_to_end_retains_horizontal_and_vertical_deformation(self):
        g = geometry()
        uv = project_controls(g)
        g.static_points = np.column_stack([(uv - [320, 240]) / 500 * 10, np.full(len(uv), 10)])
        ref, moving = render_scene((12, 8), (5, 10))
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            for name, im in [("ref.png", ref), ("moving.png", moving)]:
                engine.cv_imwrite(td / name, cv2.cvtColor(im, cv2.COLOR_GRAY2BGR))
            geom = td / "geometry.json"
            geom.write_text(json.dumps(payload(g)), encoding="utf-8")
            config = engine.AlignConfig(
                [str(td / "ref.png"), str(td / "moving.png")],
                reference_geometry_path=str(geom), subject_box=(220, 120, 420, 360),
                roi_crop_box=(200, 100, 440, 380), output_dir=str(td / "output"),
                export_anaglyph=False, export_gif=False, k1_init=0, k2_init=0,
            )
            # Legacy self-calibration must never be involved.
            with patch.object(engine.cv2, "findEssentialMat", side_effect=AssertionError("Legacy SfM called")):
                result = engine.run_alignment(config)
            aligned = engine.cv_imread(result.exported_full_paths[1], cv2.IMREAD_GRAYSCALE)
            tpl = ref[190:290, 270:370]
            search = aligned[170:320, 250:400]
            _, score, _, peak = cv2.minMaxLoc(cv2.matchTemplate(search, tpl, cv2.TM_CCOEFF_NORMED))
            self.assertGreater(score, 0.99)
            self.assertEqual((peak[0] + 250 - 270, peak[1] + 170 - 190), (5, 10))
            meta = json.loads(Path(result.metadata_path).read_text(encoding="utf-8"))
            self.assertFalse(meta["surface_metrics"]["subject_used_for_estimation"])
            self.assertIsNone(meta["surface_metrics"]["surface_error_px"])
            self.assertEqual(meta["geometry"]["inverse_depth"], [0.1, 0, 0, 0, 0, 0])
            self.assertEqual(result.per_frame_metrics[1]["pose_method"], "independent_static_controls_pnp")
            with np.load(result.npz_path) as saved:
                self.assertNotIn("slope_quad_coef", saved)
                np.testing.assert_array_equal(saved["inverse_depth_coef"], g.inverse_depth)
            invalid = payload(g)
            invalid["inverse_depth"] = [0] * 6
            geom.write_text(json.dumps(invalid), encoding="utf-8")
            config.output_dir = str(td / "invalid_output")
            config.export_roi = False
            with self.assertRaisesRegex(ValueError, "ROI"):
                engine.run_alignment(config)
            self.assertFalse(list((td / "invalid_output").rglob("*_aligned.png")))


if __name__ == "__main__":
    unittest.main()
