import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from align_ui import AlignMainWindow, CalibrationView
from alignment_engine import cv_imwrite


class ReportUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.window = AlignMainWindow()

    def tearDown(self):
        self.window.close()

    def test_defaults_and_calibration_controls(self):
        w = self.window
        self.assertTrue(w.chk_displacement.isChecked())
        self.assertEqual(w.displacement_unit.currentText(), "px")
        self.assertFalse(w.calibration_pixels.isEnabled())
        self.assertFalse(w.report_btn.isEnabled())
        w.displacement_unit.setCurrentText("mm")
        self.assertTrue(w.calibration_pixels.isEnabled())
        self.assertTrue(w.calibration_length.isEnabled())
        w.chk_displacement.setChecked(False)
        self.assertFalse(w.displacement_unit.isEnabled())
        self.assertFalse(w.calibration_length.isEnabled())

    def test_calibration_picker_uses_full_resolution(self):
        rgb = np.zeros((180, 240, 3), np.uint8)
        view = CalibrationView(rgb, (480, 360), self.window)
        values = []
        view.length_selected.connect(values.append)
        view.show()
        self.app.processEvents()
        for point in (QPointF(40, 60), QPointF(140, 60)):
            QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=view.mapFromScene(point))
        self.assertAlmostEqual(values[-1], 200, delta=2)
        view.close()

    def test_project_roundtrip_and_reference_reset(self):
        w = self.window
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            images = [str(root / name) for name in ("a.png", "b.png")]
            for path in images:
                cv_imwrite(path, np.zeros((120, 160, 3), np.uint8))
            w.load_paths(images)
            w.displacement_unit.setCurrentText("cm")
            w.calibration_pixels.setValue(120)
            w.calibration_length.setValue(12)
            project = str(root / "project.json")
            with patch("align_ui.QFileDialog.getSaveFileName", return_value=(project, "")):
                w._save_project()
            w._reset_calibration()
            with patch("align_ui.QFileDialog.getOpenFileName", return_value=(project, "")):
                w._open_project()
            self.assertEqual(w.displacement_unit.currentText(), "cm")
            self.assertEqual(w.calibration_pixels.value(), 120)
            self.assertEqual(w.calibration_length.value(), 12)
            w.current_index = 1
            w._set_current_as_ref()
            self.assertEqual(w.displacement_unit.currentText(), "px")
            self.assertEqual(w.calibration_pixels.value(), 0)


if __name__ == "__main__":
    unittest.main()
