import csv
import json
import math
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from displacement_report import displacement_scale, export_displacement_report, measure_displacements
from alignment_engine import AlignConfig, CancelledError, cv_imwrite, run_alignment


def textured_image():
    rng = np.random.default_rng(41)
    gray = rng.integers(0, 256, (360, 480), dtype=np.uint8)
    gray = cv2.GaussianBlur(gray, (3, 3), 0.6)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


class DisplacementTests(unittest.TestCase):
    def test_units_and_invalid_calibration(self):
        self.assertEqual(displacement_scale("px", 0, 0), 1)
        for unit in ("mm", "cm", "m"):
            self.assertEqual(displacement_scale(unit, 200, 50), 0.25)
            for invalid in (0, -1, math.inf, math.nan):
                with self.assertRaises(ValueError):
                    displacement_scale(unit, invalid, 1)
                with self.assertRaises(ValueError):
                    displacement_scale(unit, 1, invalid)
        with self.assertRaises(ValueError):
            displacement_scale("inch", 1, 1)

    def test_translation_and_nonfirst_reference(self):
        ref = textured_image()
        moving = cv2.warpAffine(ref, np.float32([[1, 0, 7], [0, 1, -4]]), (480, 360))
        mask = np.zeros((360, 480), np.uint8)
        mask[40:320, 40:440] = 255
        rows = measure_displacements([moving, ref], ["moving.png", "ref.png"], 1, mask, mask)
        self.assertEqual(rows[0]["status"], "ok")
        self.assertAlmostEqual(rows[0]["dx_px"], 7, delta=0.1)
        self.assertAlmostEqual(rows[0]["dy_px"], -4, delta=0.1)
        self.assertAlmostEqual(rows[0]["displacement_px"], math.hypot(7, -4), delta=0.1)
        self.assertEqual(rows[1]["displacement_px"], 0)

    def test_textureless_is_not_zero(self):
        blank = np.zeros((120, 160, 3), np.uint8)
        mask = np.full((120, 160), 255, np.uint8)
        rows = measure_displacements([blank, blank], ["ref", "blank"], 0, mask, mask)
        self.assertEqual(rows[1]["status"], "insufficient_matches")
        self.assertIsNone(rows[1]["dx_px"])
        self.assertIsNone(rows[1]["displacement_px"])

    def test_reports_conversion_escaping_and_missing_values(self):
        rows = [
            dict(name='<参考&图>.png', is_ref=True, status="reference", matched_points=0,
                 valid_points=100, dx_px=0, dy_px=0, displacement_px=0, p95_px=0),
            dict(name='=危险,"图".png', is_ref=False, status="ok", matched_points=90,
                 valid_points=80, dx_px=3, dy_px=-4, displacement_px=5, p95_px=6),
            dict(name="blank.png", is_ref=False, status="insufficient_matches", matched_points=0,
                 valid_points=0, dx_px=None, dy_px=None, displacement_px=None, p95_px=None),
        ]
        with tempfile.TemporaryDirectory() as directory:
            paths = export_displacement_report(Path(directory), rows, 0, "2d_homography", "mm", 200, 50)
            payload = json.loads(Path(paths["json"]).read_text(encoding="utf-8"))
            self.assertEqual(payload["calibration"]["units_per_px"], 0.25)
            self.assertEqual(payload["frames"][1]["displacement"], 1.25)
            self.assertEqual(payload["frames"][1]["displacement_px"], 5)
            self.assertIsNone(payload["frames"][2]["dx"])
            with open(paths["csv"], encoding="utf-8-sig", newline="") as stream:
                data = list(csv.DictReader(stream))
            self.assertEqual(data[1]["name"], "'=危险,\"图\".png")
            self.assertEqual(data[2]["dx"], "")
            content = Path(paths["html"]).read_text(encoding="utf-8")
            self.assertIn("&lt;参考&amp;图&gt;.png", content)
            self.assertNotIn("<参考&图>", content)

    def test_cancellation(self):
        image = textured_image()
        mask = np.full(image.shape[:2], 255, np.uint8)
        def cancel():
            raise CancelledError()
        with self.assertRaises(CancelledError):
            measure_displacements([image, image], ["a", "b"], 0, mask, mask, cancel)

    def test_alignment_report_only_removes_camera_motion(self):
        background = textured_image()
        patch = np.flip(textured_image()[100:240, 160:310], axis=1).copy()
        ref = background.copy()
        ref[100:240, 160:310] = patch
        moving = background.copy()
        moving[96:236, 167:317] = patch
        moving = cv2.warpAffine(moving, np.float32([[1, 0, 9], [0, 1, 6]]), (480, 360))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = [str(root / "moving.png"), str(root / "reference.png")]
            cv_imwrite(paths[0], moving)
            cv_imwrite(paths[1], ref)
            config = AlignConfig(
                image_paths=paths, ref_index=1, mode="2d_homography",
                subject_box=(155, 95, 320, 245), k1_init=0, k2_init=0,
                output_dir=str(root / "reports"), export_full=False, export_roi=False,
                export_anaglyph=False, export_metadata=True, export_displacement=True,
                displacement_unit="cm", calibration_pixel_length=100,
                calibration_physical_length=10,
            )
            result = run_alignment(config)
            self.assertFalse(result.exported_full_paths)
            self.assertFalse(result.exported_roi_paths)
            self.assertEqual(result.displacement_metrics[0]["status"], "ok")
            self.assertAlmostEqual(result.displacement_metrics[0]["dx_px"], 7, delta=0.3)
            self.assertAlmostEqual(result.displacement_metrics[0]["dy_px"], -4, delta=0.3)
            self.assertEqual(result.displacement_metrics[1]["displacement_px"], 0)
            payload = json.loads(Path(result.displacement_report_paths["json"]).read_text(encoding="utf-8"))
            self.assertAlmostEqual(payload["frames"][0]["dx"], 0.7, delta=0.03)
            config.export_displacement = False
            config.output_dir = str(root / "disabled")
            disabled = run_alignment(config)
            self.assertEqual(disabled.displacement_report_paths, {})
            self.assertFalse((root / "disabled" / "displacement_report.html").exists())


if __name__ == "__main__":
    unittest.main()
