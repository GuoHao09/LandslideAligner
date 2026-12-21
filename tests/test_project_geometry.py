import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

import align_ui
from alignment_engine import cv_imwrite
import numpy as np


class ProjectGeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_geometry_project_roundtrip_and_cross_drive_fallback(self):
        window = align_ui.AlignMainWindow()
        try:
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                images = [str(root / name) for name in ("ref.png", "moving.png")]
                for file in images:
                    cv_imwrite(file, np.zeros((480, 640, 3), np.uint8))
                window.load_paths(images, append=False)
                geometry = root / "geometry.json"
                geometry.write_text("{}", encoding="utf-8")
                window.geometry_edit.setText(str(geometry))
                project = root / "project.json"
                with patch.object(align_ui.QFileDialog, "getSaveFileName", return_value=(str(project), "")):
                    window._save_project()
                data = json.loads(project.read_text(encoding="utf-8"))
                self.assertEqual(data["settings"]["reference_geometry_path"], "geometry.json")
                window.geometry_edit.clear()
                with patch.object(align_ui.QFileDialog, "getOpenFileName", return_value=(str(project), "")):
                    window._open_project()
                self.assertEqual(Path(window.geometry_edit.text()), geometry.resolve())
                with patch.object(align_ui.QFileDialog, "getSaveFileName", return_value=(str(project), "")), \
                     patch.object(align_ui.os.path, "relpath", side_effect=ValueError("different drives")):
                    window._save_project()
                data = json.loads(project.read_text(encoding="utf-8"))
                self.assertEqual(Path(data["settings"]["reference_geometry_path"]), geometry.resolve())
        finally:
            window.close()


if __name__ == "__main__":
    unittest.main()
