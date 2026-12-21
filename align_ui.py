"""PySide6 Desktop GUI for Landslide DIC Camera Pose Unification & Alignment.

Launch directly:
    python align_ui.py
or double-click `启动图像对齐工具.bat`.
"""

from __future__ import annotations

import json
import os
import sys
import traceback
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QThread, QTimer, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QImage,
    QKeySequence,
    QPainter,
    QPen,
    QPixmap,
    QPolygonF,
    QShortcut,
)
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsSimpleTextItem,
    QGraphicsView,
    QGroupBox,
    QHeaderView,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSplitter,
    QStyle,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from alignment_engine import (
    SUPPORTED_EXTS,
    AlignConfig,
    AlignmentResult,
    Box,
    CancelledError,
    Polygon,
    box_to_polygon,
    cv_imread,
    default_boxes_for_size,
    is_axis_aligned_rect,
    make_anaglyph_rgb,
    make_downscaled_rgb,
    natural_sort_key,
    normalize_box,
    normalize_polygon,
    polygon_bbox,
    run_alignment,
)
from displacement_report import DISPLACEMENT_UNITS, displacement_scale


def rgb_to_qpixmap(rgb: np.ndarray) -> QPixmap:
    rgb_c = np.ascontiguousarray(rgb)
    h, w, ch = rgb_c.shape
    qimg = QImage(rgb_c.data, w, h, w * ch, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(qimg.copy())


class AlignWorker(QThread):
    progress = Signal(int, str)
    log = Signal(str)
    finished_ok = Signal(object)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(self, config: AlignConfig, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._config = config
        self._cancel = False

    def request_cancel(self) -> None:
        self._cancel = True

    def run(self) -> None:
        try:
            res = run_alignment(
                self._config,
                progress_cb=lambda pct, msg: self.progress.emit(pct, msg),
                log_cb=lambda msg: self.log.emit(msg),
                cancel_check=lambda: self._cancel,
            )
            self.finished_ok.emit(res)
        except CancelledError:
            self.cancelled.emit()
        except Exception as exc:  # pragma: no cover
            detail = f"{exc}\n{traceback.format_exc()}"
            self.failed.emit(detail)


class CalibrationView(QGraphicsView):
    length_selected = Signal(float)

    def __init__(self, rgb: np.ndarray, full_size: Tuple[int, int], parent: QWidget) -> None:
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self._image = self.scene().addPixmap(rgb_to_qpixmap(rgb))
        self._size = full_size
        self._points: List[QPointF] = []
        self._marks: List = []
        self.setMinimumSize(600, 360)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.fitInView(self._image, Qt.AspectRatioMode.KeepAspectRatio)

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return super().mousePressEvent(event)
        point = self.mapToScene(event.position().toPoint())
        bounds = self._image.boundingRect()
        if not bounds.contains(point):
            return
        if len(self._points) == 2:
            self._points.clear()
            for mark in self._marks:
                self.scene().removeItem(mark)
            self._marks.clear()
            self.length_selected.emit(0.0)
        self._points.append(point)
        pen = QPen(QColor("#E53935"), 2)
        pen.setCosmetic(True)
        self._marks.append(self.scene().addEllipse(point.x() - 3, point.y() - 3, 6, 6, pen))
        if len(self._points) == 2:
            start, end = self._points
            self._marks.append(self.scene().addLine(start.x(), start.y(), end.x(), end.y(), pen))
            dx = (end.x() - start.x()) * self._size[0] / bounds.width()
            dy = (end.y() - start.y()) * self._size[1] / bounds.height()
            self.length_selected.emit(float(np.hypot(dx, dy)))


class ImageCanvas(QGraphicsView):
    """Interactive zoomable/pannable canvas supporting rectangle and manual polygon overlays."""

    box_drawn = Signal(str, tuple)      # (draw_mode, (x1, y1, x2, y2)) in original image coords
    polygon_drawn = Signal(str, list)   # (draw_mode, [(x, y), ...]) in original image coords
    drawing_status = Signal(str)        # transient status hint during polygon editing

    MODE_COLORS = {
        "subject": ("#E53935", "滑坡主体区", False),
        "sensor": ("#FB8C00", "固定水印屏蔽", False),
        "scene": ("#8E24AA", "场景干扰屏蔽", False),
        "roi": ("#2E7D32", "导出 ROI", True),
    }

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self.setRenderHints(
            QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform
        )
        self.setBackgroundBrush(QColor("#1E2228"))
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setFrameShape(QGraphicsView.Shape.NoFrame)
        self.setMouseTracking(True)
        self.viewport().setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self._pixmap_item = None
        self._overlay_items: List = []
        self._orig_size: Tuple[int, int] = (0, 0)
        self._disp_size: Tuple[int, int] = (0, 0)
        self._draw_mode: str = "pan"
        self._shape_mode: str = "rect"  # "rect" | "polygon"
        self._show_overlays: bool = True
        self._dragging_box: bool = False
        self._box_start: Optional[QPointF] = None
        self._temp_rect: Optional[QGraphicsRectItem] = None

        self._poly_pts: List[QPointF] = []
        self._poly_hover: Optional[QPointF] = None
        self._snap_close: bool = False
        self._temp_poly_items: List = []

        self._mid_panning: bool = False
        self._mid_last_pos = None

    def _uses_polygon_mode(self) -> bool:
        return self._shape_mode == "polygon" and self._draw_mode in ("subject", "sensor", "scene")

    def is_drawing_polygon(self) -> bool:
        return len(self._poly_pts) > 0

    def _restore_cursor(self) -> None:
        if self._draw_mode == "pan":
            self.setCursor(Qt.CursorShape.OpenHandCursor)
        else:
            self.setCursor(Qt.CursorShape.CrossCursor)

    def set_shape_mode(self, shape: str) -> None:
        self.cancel_polygon()
        self._shape_mode = shape if shape in ("rect", "polygon") else "rect"

    def set_draw_mode(self, mode: str) -> None:
        self.cancel_polygon()
        self._draw_mode = mode
        if mode == "pan":
            self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
            self.setCursor(Qt.CursorShape.OpenHandCursor)
        else:
            self.setDragMode(QGraphicsView.DragMode.NoDrag)
            self.setCursor(Qt.CursorShape.CrossCursor)

    def cancel_polygon(self) -> None:
        for item in self._temp_poly_items:
            if item.scene() is self._scene:
                self._scene.removeItem(item)
        self._temp_poly_items.clear()
        had = bool(self._poly_pts)
        self._poly_pts.clear()
        self._poly_hover = None
        self._snap_close = False
        if had:
            self.drawing_status.emit("已取消当前多边形绘制")

    def undo_polygon_vertex(self) -> bool:
        if not self._poly_pts:
            return False
        self._poly_pts.pop()
        if not self._poly_pts:
            self.cancel_polygon()
        else:
            self._snap_close = (
                len(self._poly_pts) >= 3
                and self._poly_hover is not None
                and self._screen_dist(self._poly_hover, self._poly_pts[0]) <= 12.0
            )
            self._update_temp_polygon()
            self.drawing_status.emit(f"已撤销顶点，当前共 {len(self._poly_pts)} 个顶点")
        return True

    def finish_polygon(self) -> bool:
        if len(self._poly_pts) < 3 or self._disp_size[0] <= 0 or self._disp_size[1] <= 0:
            self.drawing_status.emit("多边形至少需要 3 个顶点才能闭合")
            return False
        ix = self._orig_size[0] / self._disp_size[0]
        iy = self._orig_size[1] / self._disp_size[1]
        raw_pts = [(p.x() * ix, p.y() * iy) for p in self._poly_pts]
        poly = normalize_polygon(raw_pts, self._orig_size[0], self._orig_size[1])
        mode = self._draw_mode
        for item in self._temp_poly_items:
            if item.scene() is self._scene:
                self._scene.removeItem(item)
        self._temp_poly_items.clear()
        self._poly_pts.clear()
        self._poly_hover = None
        self._snap_close = False
        if poly is None:
            self.drawing_status.emit("多边形面积过小或顶点重合，已忽略")
            return False
        self.polygon_drawn.emit(mode, poly)
        return True

    def _screen_dist(self, p1_scene: QPointF, p2_scene: QPointF) -> float:
        a = self.mapFromScene(p1_scene)
        b = self.mapFromScene(p2_scene)
        return float(((a.x() - b.x()) ** 2 + (a.y() - b.y()) ** 2) ** 0.5)

    def _clamp_scene_pt(self, pos) -> QPointF:
        pt = self.mapToScene(pos)
        pt.setX(max(0.0, min(float(self._disp_size[0]), pt.x())))
        pt.setY(max(0.0, min(float(self._disp_size[1]), pt.y())))
        return pt

    def _update_temp_polygon(self) -> None:
        for item in self._temp_poly_items:
            if item.scene() is self._scene:
                self._scene.removeItem(item)
        self._temp_poly_items.clear()
        if not self._poly_pts or self._draw_mode not in self.MODE_COLORS:
            return

        hex_col, _, _ = self.MODE_COLORS[self._draw_mode]
        color = QColor(hex_col)

        # 1. Translucent fill preview
        preview_pts = list(self._poly_pts)
        if self._poly_hover is not None and not self._snap_close:
            preview_pts.append(self._poly_hover)
        if len(preview_pts) >= 3:
            fill = QColor(color)
            fill.setAlpha(36)
            p_item = self._scene.addPolygon(QPolygonF(preview_pts), QPen(Qt.PenStyle.NoPen), QBrush(fill))
            p_item.setZValue(18)
            self._temp_poly_items.append(p_item)

        # 2. Solid edges between placed vertices
        pen_solid = QPen(color, 2.5)
        pen_solid.setCosmetic(True)
        for i in range(len(self._poly_pts) - 1):
            ln = self._scene.addLine(
                self._poly_pts[i].x(),
                self._poly_pts[i].y(),
                self._poly_pts[i + 1].x(),
                self._poly_pts[i + 1].y(),
                pen_solid,
            )
            ln.setZValue(20)
            self._temp_poly_items.append(ln)

        # 3. Dashed rubber-band and closing preview line
        if self._poly_hover is not None:
            pen_dash = QPen(color, 2.0, Qt.PenStyle.DashLine)
            pen_dash.setCosmetic(True)
            target = self._poly_pts[0] if self._snap_close else self._poly_hover
            ln_rb = self._scene.addLine(
                self._poly_pts[-1].x(),
                self._poly_pts[-1].y(),
                target.x(),
                target.y(),
                pen_dash,
            )
            ln_rb.setZValue(20)
            self._temp_poly_items.append(ln_rb)

            if len(self._poly_pts) >= 2 and not self._snap_close:
                faint_col = QColor(color)
                faint_col.setAlpha(150)
                pen_close = QPen(faint_col, 1.5, Qt.PenStyle.DotLine)
                pen_close.setCosmetic(True)
                ln_cl = self._scene.addLine(
                    self._poly_hover.x(),
                    self._poly_hover.y(),
                    self._poly_pts[0].x(),
                    self._poly_pts[0].y(),
                    pen_close,
                )
                ln_cl.setZValue(19)
                self._temp_poly_items.append(ln_cl)

        # 4. Vertex markers (ignore view zoom scaling)
        for i, pt in enumerate(self._poly_pts):
            if i == 0 and self._snap_close:
                dot = self._scene.addEllipse(
                    -6.0, -6.0, 12.0, 12.0,
                    QPen(QColor("#FACC15"), 2.5),
                    QBrush(QColor("#FFFFFF")),
                )
            elif i == 0:
                dot = self._scene.addEllipse(
                    -4.5, -4.5, 9.0, 9.0,
                    QPen(color, 2.0),
                    QBrush(QColor("#FFFFFF")),
                )
            else:
                dot = self._scene.addEllipse(
                    -3.5, -3.5, 7.0, 7.0,
                    QPen(color, 1.8),
                    QBrush(QColor("#FFFFFF")),
                )
            dot.setPos(pt)
            dot.setFlag(dot.GraphicsItemFlag.ItemIgnoresTransformations, True)
            dot.setZValue(22)
            self._temp_poly_items.append(dot)

    def set_image(
        self,
        pixmap: Optional[QPixmap],
        orig_size: Tuple[int, int],
        fit: bool = False,
    ) -> None:
        self._scene.clear()
        self._overlay_items.clear()
        self._temp_poly_items.clear()
        self._poly_pts.clear()
        self._poly_hover = None
        self._snap_close = False
        self._temp_rect = None
        self._pixmap_item = None
        if pixmap is None or pixmap.isNull():
            self._orig_size = (0, 0)
            self._disp_size = (0, 0)
            return
        self._pixmap_item = self._scene.addPixmap(pixmap)
        self._orig_size = orig_size
        self._disp_size = (pixmap.width(), pixmap.height())
        self._scene.setSceneRect(0, 0, pixmap.width(), pixmap.height())
        if fit:
            self.fit_to_window()

    def fit_to_window(self) -> None:
        if self._pixmap_item is not None:
            self.resetTransform()
            self.fitInView(self._pixmap_item, Qt.AspectRatioMode.KeepAspectRatio)

    def zoom_actual(self) -> None:
        if self._pixmap_item is not None:
            self.resetTransform()

    def set_overlays(
        self,
        subject_poly: Optional[Polygon],
        sensor_polys: List[Polygon],
        scene_polys: List[Polygon],
        roi_box: Optional[Box],
        visible: bool = True,
    ) -> None:
        for item in self._overlay_items:
            if item.scene() is self._scene:
                self._scene.removeItem(item)
        self._overlay_items.clear()
        self._show_overlays = visible
        if not visible or self._orig_size[0] == 0 or self._disp_size[0] == 0:
            return

        sx = self._disp_size[0] / self._orig_size[0]
        sy = self._disp_size[1] / self._orig_size[1]

        def add_label(x: float, y: float, text: str) -> None:
            lbl = QGraphicsSimpleTextItem(text)
            font = QFont("Microsoft YaHei UI", 9, QFont.Weight.Bold)
            lbl.setFont(font)
            lbl.setBrush(QColor("#FFFFFF"))
            lbl.setFlag(QGraphicsSimpleTextItem.GraphicsItemFlag.ItemIgnoresTransformations, True)
            lbl.setPos(x + 4, y + 3)
            lbl.setZValue(13)

            shadow = QGraphicsSimpleTextItem(text)
            shadow.setFont(font)
            shadow.setBrush(QColor(0, 0, 0, 215))
            shadow.setFlag(QGraphicsSimpleTextItem.GraphicsItemFlag.ItemIgnoresTransformations, True)
            shadow.setPos(x + 5, y + 4)
            shadow.setZValue(12)
            self._scene.addItem(shadow)
            self._scene.addItem(lbl)
            self._overlay_items.append(shadow)
            self._overlay_items.append(lbl)

        def add_poly(poly: Polygon, kind: str, idx_label: str = "") -> None:
            hex_col, title, dashed = self.MODE_COLORS[kind]
            color = QColor(hex_col)
            fill = QColor(color)
            fill.setAlpha(36)
            pen = QPen(color, 2.5)
            pen.setCosmetic(True)
            if dashed:
                pen.setStyle(Qt.PenStyle.DashLine)
            qpts = [QPointF(x * sx, y * sy) for x, y in poly]
            p_item = self._scene.addPolygon(QPolygonF(qpts), pen, QBrush(fill))
            p_item.setZValue(10)
            self._overlay_items.append(p_item)

            if is_axis_aligned_rect(poly) is None:
                for qp in qpts:
                    dot = self._scene.addEllipse(
                        -2.5, -2.5, 5.0, 5.0,
                        QPen(color, 1.2),
                        QBrush(QColor("#FFFFFF")),
                    )
                    dot.setPos(qp)
                    dot.setFlag(dot.GraphicsItemFlag.ItemIgnoresTransformations, True)
                    dot.setZValue(11)
                    self._overlay_items.append(dot)

            anchor = min(poly, key=lambda p: (p[1], p[0]))
            add_label(anchor[0] * sx, anchor[1] * sy, f"{title}{idx_label}")

        def add_roi_box(box: Box) -> None:
            hex_col, title, dashed = self.MODE_COLORS["roi"]
            x1, y1, x2, y2 = box
            rect = QRectF(x1 * sx, y1 * sy, (x2 - x1) * sx, (y2 - y1) * sy)
            color = QColor(hex_col)
            fill = QColor(color)
            fill.setAlpha(28)
            pen = QPen(color, 2.5)
            pen.setCosmetic(True)
            if dashed:
                pen.setStyle(Qt.PenStyle.DashLine)
            r_item = self._scene.addRect(rect, pen, QBrush(fill))
            r_item.setZValue(10)
            self._overlay_items.append(r_item)
            add_label(rect.left(), rect.top(), title)

        if subject_poly:
            add_poly(subject_poly, "subject")
        for i, poly in enumerate(sensor_polys):
            add_poly(poly, "sensor", f" #{i+1}" if len(sensor_polys) > 1 else "")
        for i, poly in enumerate(scene_polys):
            add_poly(poly, "scene", f" #{i+1}" if len(scene_polys) > 1 else "")
        if roi_box:
            add_roi_box(roi_box)

    def wheelEvent(self, event) -> None:
        if self._pixmap_item is None:
            return
        factor = 1.18 if event.angleDelta().y() > 0 else 1.0 / 1.18
        self.scale(factor, factor)

    def mouseDoubleClickEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._uses_polygon_mode():
            if len(self._poly_pts) >= 3:
                self.finish_polygon()
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and self._draw_mode == "pan":
            self.fit_to_window()
        super().mouseDoubleClickEvent(event)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.MiddleButton and self._pixmap_item is not None:
            self._mid_panning = True
            self._mid_last_pos = event.pos()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return

        if (
            event.button() == Qt.MouseButton.RightButton
            and self._uses_polygon_mode()
            and self._show_overlays
            and self._poly_pts
        ):
            if len(self._poly_pts) >= 3:
                self.finish_polygon()
            else:
                self.cancel_polygon()
            event.accept()
            return

        if (
            self._uses_polygon_mode()
            and self._show_overlays
            and event.button() == Qt.MouseButton.LeftButton
            and self._pixmap_item is not None
        ):
            self.setFocus()
            pt = self._clamp_scene_pt(event.pos())
            if len(self._poly_pts) >= 3 and self._screen_dist(pt, self._poly_pts[0]) <= 12.0:
                self.finish_polygon()
                event.accept()
                return
            if not self._poly_pts or self._screen_dist(pt, self._poly_pts[-1]) >= 3.0:
                self._poly_pts.append(pt)
                self._poly_hover = pt
                self._snap_close = False
                self._update_temp_polygon()
                self.drawing_status.emit(
                    f"多边形绘制中：已放置 {len(self._poly_pts)} 点（点击首点/双击/右键/Enter 闭合，Backspace 撤点，Esc 取消）"
                )
            event.accept()
            return

        if (
            self._draw_mode != "pan"
            and self._show_overlays
            and event.button() == Qt.MouseButton.LeftButton
            and self._pixmap_item is not None
        ):
            pt = self._clamp_scene_pt(event.pos())
            self._dragging_box = True
            self._box_start = pt
            hex_col, _, dashed = self.MODE_COLORS[self._draw_mode]
            pen = QPen(QColor(hex_col), 2.0)
            pen.setCosmetic(True)
            if dashed:
                pen.setStyle(Qt.PenStyle.DashLine)
            fill = QColor(hex_col)
            fill.setAlpha(45)
            self._temp_rect = self._scene.addRect(QRectF(pt, pt), pen, QBrush(fill))
            self._temp_rect.setZValue(20)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._mid_panning and self._mid_last_pos is not None:
            delta = event.pos() - self._mid_last_pos
            self._mid_last_pos = event.pos()
            hs = self.horizontalScrollBar()
            vs = self.verticalScrollBar()
            hs.setValue(hs.value() - delta.x())
            vs.setValue(vs.value() - delta.y())
            event.accept()
            return

        if self._uses_polygon_mode() and self._poly_pts and self._pixmap_item is not None:
            pt = self._clamp_scene_pt(event.pos())
            self._poly_hover = pt
            self._snap_close = (
                len(self._poly_pts) >= 3
                and self._screen_dist(pt, self._poly_pts[0]) <= 12.0
            )
            self._update_temp_polygon()
            event.accept()
            return

        if self._dragging_box and self._temp_rect is not None and self._box_start is not None:
            pt = self._clamp_scene_pt(event.pos())
            self._temp_rect.setRect(QRectF(self._box_start, pt).normalized())
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.MiddleButton and self._mid_panning:
            self._mid_panning = False
            self._mid_last_pos = None
            self._restore_cursor()
            event.accept()
            return

        if self._dragging_box and self._temp_rect is not None and self._box_start is not None:
            rect = self._temp_rect.rect()
            self._scene.removeItem(self._temp_rect)
            self._temp_rect = None
            self._dragging_box = False
            self._box_start = None
            if self._disp_size[0] > 0 and self._disp_size[1] > 0:
                ix = self._orig_size[0] / self._disp_size[0]
                iy = self._orig_size[1] / self._disp_size[1]
                box = normalize_box(
                    (rect.left() * ix, rect.top() * iy, rect.right() * ix, rect.bottom() * iy),
                    self._orig_size[0],
                    self._orig_size[1],
                )
                if box is not None:
                    self.box_drawn.emit(self._draw_mode, box)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event) -> None:
        if self._poly_pts:
            key = event.key()
            if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                self.finish_polygon()
                event.accept()
                return
            if key == Qt.Key.Key_Backspace:
                self.undo_polygon_vertex()
                event.accept()
                return
            if key == Qt.Key.Key_Escape:
                self.cancel_polygon()
                event.accept()
                return
        super().keyPressEvent(event)


STYLESHEET = """
QMainWindow {
    background: #F4F6F9;
}
QGroupBox {
    font-weight: bold;
    color: #1F2937;
    border: 1px solid #D1D5DB;
    border-radius: 6px;
    margin-top: 8px;
    padding: 6px 8px 5px 8px;
    background: #FFFFFF;
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 10px;
    padding: 0 4px;
    color: #111827;
}
QPushButton {
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-radius: 5px;
    padding: 4px 7px;
    color: #1E293B;
}
QPushButton:hover {
    background: #EFF6FF;
    border-color: #60A5FA;
}
QPushButton:checked {
    background: #DBEAFE;
    border: 1.5px solid #2563EB;
    color: #1D4ED8;
    font-weight: bold;
}
QPushButton:disabled {
    color: #94A3B8;
    background: #F1F5F9;
}
QPushButton#primaryBtn {
    background: #2563EB;
    border: 1px solid #1D4ED8;
    color: #FFFFFF;
    font-weight: bold;
    font-size: 13px;
    padding: 8px 14px;
}
QPushButton#primaryBtn:hover {
    background: #1D4ED8;
}
QPushButton#cancelBtn {
    background: #DC2626;
    border: 1px solid #B91C1C;
    color: #FFFFFF;
    font-weight: bold;
    font-size: 13px;
    padding: 8px 14px;
}
QListWidget {
    border: 1px solid #CBD5E1;
    border-radius: 4px;
    background: #F8FAFC;
}
QListWidget::item:selected {
    background: #DBEAFE;
    color: #1E3A8A;
}
QProgressBar {
    border: 1px solid #CBD5E1;
    border-radius: 4px;
    text-align: center;
    background: #E2E8F0;
    height: 20px;
}
QProgressBar::chunk {
    background: #2563EB;
    border-radius: 3px;
}
QPlainTextEdit#logBox {
    background: #0F172A;
    color: #E2E8F0;
    border-radius: 5px;
    font-family: "Consolas", "Microsoft YaHei UI", monospace;
    font-size: 11px;
    padding: 4px;
}
"""


class AlignMainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("滑坡 DIC 图像机位统一与对齐工具")
        self.resize(1380, 900)
        self.setAcceptDrops(True)
        self.setStyleSheet(STYLESHEET)

        # State
        self.image_paths: List[str] = []
        self.ref_index: int = 0
        self.current_index: int = 0
        self.orig_size: Tuple[int, int] = (0, 0)
        self._raw_cache: Dict[str, QPixmap] = {}
        self._aligned_cache: Dict[int, QPixmap] = {}
        self._anaglyph_cache: Dict[int, QPixmap] = {}
        self.subject_poly: Optional[Polygon] = None
        self.sensor_mask_polys: List[Polygon] = []
        self.scene_mask_polys: List[Polygon] = []
        self._mask_history: List[str] = []
        self.roi_crop_box: Optional[Box] = None
        self.result: Optional[AlignmentResult] = None
        self._quality_current = False
        self.view_mode: str = "raw"  # "raw" | "aligned" | "anaglyph"
        self.worker: Optional[AlignWorker] = None

        self._blink_timer = QTimer(self)
        self._blink_timer.setInterval(850)
        self._blink_timer.timeout.connect(self._on_blink_tick)

        self._build_ui()
        self._bind_shortcuts()
        self.append_log("就绪。请点击「导入图像...」或直接拖拽图像/文件夹到窗口中。")

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        main_layout = QHBoxLayout(root)
        main_layout.setContentsMargins(8, 8, 8, 8)
        main_layout.setSpacing(8)

        # Left control panel in ScrollArea
        left_content = QWidget()
        left_v = QVBoxLayout(left_content)
        left_v.setContentsMargins(4, 2, 6, 4)
        left_v.setSpacing(5)

        left_v.addWidget(self._build_import_group())
        left_v.addWidget(self._build_boxes_group())
        left_v.addWidget(self._build_settings_group())
        left_v.addWidget(self._build_run_group())
        left_v.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(left_content)
        scroll.setMinimumWidth(400)
        scroll.setMaximumWidth(430)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)

        # Right area: Preview toolbar + Canvas + Bottom progress/log
        right_panel = QWidget()
        right_v = QVBoxLayout(right_panel)
        right_v.setContentsMargins(0, 0, 0, 0)
        right_v.setSpacing(6)

        self.canvas = ImageCanvas()
        self.canvas.setMinimumHeight(460)
        self.canvas.box_drawn.connect(self._on_box_drawn)
        self.canvas.polygon_drawn.connect(self._on_polygon_drawn)
        self.canvas.drawing_status.connect(lambda msg: self.status_label.setText(msg))
        right_v.addLayout(self._build_preview_toolbar())

        bottom_box = QWidget()
        bottom_v = QVBoxLayout(bottom_box)
        bottom_v.setContentsMargins(0, 4, 0, 0)
        bottom_v.setSpacing(4)

        prog_row = QHBoxLayout()
        self.status_label = QLabel("等待导入图像")
        self.status_label.setStyleSheet("color: #334155; font-weight: bold;")
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFixedWidth(260)
        prog_row.addWidget(self.status_label, 1)
        prog_row.addWidget(self.progress_bar)
        bottom_v.addLayout(prog_row)

        self.log_box = QPlainTextEdit()
        self.log_box.setObjectName("logBox")
        self.log_box.setReadOnly(True)
        self.log_box.setMinimumHeight(105)
        self.log_box.setMaximumHeight(165)
        bottom_v.addWidget(self.log_box)
        bottom_box.setMaximumHeight(205)

        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.addWidget(self.canvas)
        splitter.addWidget(bottom_box)
        splitter.setCollapsible(0, False)
        splitter.setCollapsible(1, False)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 0)
        splitter.setSizes([640, 160])
        right_v.addWidget(splitter, 1)

        main_layout.addWidget(scroll, 0)
        main_layout.addWidget(right_panel, 1)

    def _build_import_group(self) -> QGroupBox:
        grp = QGroupBox("1. 图像序列导入")
        v = QVBoxLayout(grp)
        v.setSpacing(6)

        row_top = QHBoxLayout()
        btn_files = QPushButton("导入图像...")
        btn_dir = QPushButton("导入文件夹...")
        btn_clear = QPushButton("清空")
        btn_files.clicked.connect(self._choose_files)
        btn_dir.clicked.connect(self._choose_folder)
        btn_clear.clicked.connect(self._clear_images)
        row_top.addWidget(btn_files)
        row_top.addWidget(btn_dir)
        row_top.addWidget(btn_clear)
        v.addLayout(row_top)

        project_row = QHBoxLayout()
        self.open_project_btn = QPushButton("打开项目...")
        self.save_project_btn = QPushButton("保存项目...")
        self.open_project_btn.clicked.connect(self._open_project)
        self.save_project_btn.clicked.connect(self._save_project)
        project_row.addWidget(self.open_project_btn)
        project_row.addWidget(self.save_project_btn)
        v.addLayout(project_row)

        self.file_list = QListWidget()
        self.file_list.setMinimumHeight(115)
        self.file_list.setMaximumHeight(150)
        self.file_list.currentRowChanged.connect(self._on_list_row_changed)
        v.addWidget(self.file_list)

        row_ops = QHBoxLayout()
        btn_ref = QPushButton("设为参考帧")
        btn_up = QPushButton("上移")
        btn_dn = QPushButton("下移")
        btn_rm = QPushButton("移除")
        btn_ref.clicked.connect(self._set_current_as_ref)
        btn_up.clicked.connect(lambda: self._move_item(-1))
        btn_dn.clicked.connect(lambda: self._move_item(1))
        btn_rm.clicked.connect(self._remove_selected)
        row_ops.addWidget(btn_ref)
        row_ops.addWidget(btn_up)
        row_ops.addWidget(btn_dn)
        row_ops.addWidget(btn_rm)
        v.addLayout(row_ops)
        return grp

    def _save_project(self) -> None:
        if not self.image_paths:
            QMessageBox.information(self, "保存项目", "请先导入图像序列。")
            return
        project_path, _ = QFileDialog.getSaveFileName(
            self, "保存对齐项目", str(Path(self.image_paths[0]).parent / "alignment_project.json"),
            "LandslideAligner 项目 (*.json)",
        )
        if not project_path:
            return
        project_file = Path(project_path)
        entries = []
        for image_path in self.image_paths:
            image = Path(image_path).resolve()
            try:
                value = image.relative_to(project_file.parent.resolve()).as_posix()
                relative = True
            except ValueError:
                value, relative = str(image), False
            entries.append({"path": value, "relative": relative})
        payload = {
            "format": "LandslideAlignerProject", "version": 1,
            "images": entries, "ref_index": self.ref_index,
            "subject_polygon": self.subject_poly,
            "sensor_mask_polygons": self.sensor_mask_polys,
            "scene_mask_polygons": self.scene_mask_polys,
            "roi_crop_box": self.roi_crop_box,
            "settings": {
                "mode": self.mode_combo.currentData(), "f_init": self.spin_f.value(),
                "k1_init": self.spin_k1.value(), "k2_init": self.spin_k2.value(),
                "output_dir": self.out_edit.text(), "export_format": self.fmt_combo.currentData(),
                "export_roi": self.chk_roi.isChecked(), "export_full": self.chk_full.isChecked(),
                "export_anaglyph": self.chk_ana.isChecked(), "export_gif": self.chk_gif.isChecked(),
                "export_displacement": self.chk_displacement.isChecked(),
                "displacement_unit": self.displacement_unit.currentText(),
                "calibration_pixel_length": self.calibration_pixels.value(),
                "calibration_physical_length": self.calibration_length.value(),
            },
        }
        try:
            project_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        except OSError as exc:
            QMessageBox.critical(self, "保存失败", str(exc))
            return
        self.append_log(f"项目已保存：{project_file}")

    def _open_project(self) -> None:
        project_path, _ = QFileDialog.getOpenFileName(
            self, "打开对齐项目", str(Path(__file__).resolve().parent),
            "LandslideAligner 项目 (*.json)",
        )
        if not project_path:
            return
        project_file = Path(project_path)
        try:
            payload = json.loads(project_file.read_text(encoding="utf-8"))
            if payload.get("format") != "LandslideAlignerProject" or payload.get("version") != 1:
                raise ValueError("项目格式或版本不受支持。")
            entries = payload["images"]
            if not isinstance(entries, list) or len(entries) < 2:
                raise ValueError("项目至少需要包含两张图像。")
            paths, missing = [], []
            for entry in entries:
                stored = Path(entry["path"])
                resolved = project_file.parent / stored if entry.get("relative") else stored
                if not resolved.is_file() and stored.is_absolute() and stored.is_file():
                    resolved = stored
                if not resolved.is_file():
                    missing.append(str(resolved))
                paths.append(str(resolved.resolve()))
            if missing:
                raise ValueError("以下项目图像不存在：\n" + "\n".join(missing[:8]))
            settings = payload["settings"]
            ref_index = int(payload["ref_index"])
            if not 0 <= ref_index < len(paths):
                raise ValueError("参考帧序号超出图像列表范围。")
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            QMessageBox.critical(self, "项目无法打开", str(exc))
            return

        self.load_paths(paths, append=False)
        self.ref_index = ref_index
        subject = payload.get("subject_polygon")
        self.subject_poly = normalize_polygon(subject, *self.orig_size) if subject else None
        self.sensor_mask_polys = [
            normalized for polygon in payload.get("sensor_mask_polygons", [])
            if (normalized := normalize_polygon(polygon, *self.orig_size)) is not None
        ]
        self.scene_mask_polys = [
            normalized for polygon in payload.get("scene_mask_polygons", [])
            if (normalized := normalize_polygon(polygon, *self.orig_size)) is not None
        ]
        self._mask_history = ["sensor"] * len(self.sensor_mask_polys) + ["scene"] * len(self.scene_mask_polys)
        roi = payload.get("roi_crop_box")
        self.roi_crop_box = normalize_box(roi, *self.orig_size) if roi else None
        mode_index = self.mode_combo.findData(settings.get("mode", "3d_surface"))
        if mode_index >= 0:
            self.mode_combo.setCurrentIndex(mode_index)
        self.spin_f.setValue(float(settings.get("f_init", 0.0)))
        self.spin_k1.setValue(float(settings.get("k1_init", -0.09)))
        self.spin_k2.setValue(float(settings.get("k2_init", 0.005)))
        self.out_edit.setText(str(settings.get("output_dir", "")))
        fmt_index = self.fmt_combo.findData(settings.get("export_format", "png"))
        if fmt_index >= 0:
            self.fmt_combo.setCurrentIndex(fmt_index)
        self.chk_roi.setChecked(bool(settings.get("export_roi", True)))
        self.chk_full.setChecked(bool(settings.get("export_full", True)))
        self.chk_ana.setChecked(bool(settings.get("export_anaglyph", True)))
        self.chk_gif.setChecked(bool(settings.get("export_gif", False)))
        self.chk_displacement.setChecked(bool(settings.get("export_displacement", True)))
        unit = str(settings.get("displacement_unit", "px"))
        self.displacement_unit.setCurrentText(unit if unit in DISPLACEMENT_UNITS else "px")
        self.calibration_pixels.setValue(float(settings.get("calibration_pixel_length", 0.0)))
        self.calibration_length.setValue(float(settings.get("calibration_physical_length", 0.0)))
        self._refresh_list()
        self._refresh_overlays()
        self._update_canvas(fit=True)
        self._invalidate_quality()
        self.append_log(f"项目已打开：{project_file}")

    def _invalidate_quality(self, *_args) -> None:
        self._quality_current = False
        if hasattr(self, "quality_btn"):
            self.quality_btn.setEnabled(False)

    def _show_quality_diagnostics(self) -> None:
        if not self.result or not self._quality_current:
            return
        metrics = self.result.per_frame_metrics
        counts = [row.get("n_static_obs", 0) for row in metrics if not row.get("is_ref")]
        median_count = float(np.median(counts)) if counts else 0.0
        is_2d = self.result.mode_used == "2d_homography"
        headers = ["图像", "静态点/内点", "中位误差 (px)", "RMSE (px)", "粗位移 (dx, dy)", "诊断"]
        dialog = QDialog(self)
        dialog.setWindowTitle("配准质量诊断")
        dialog.resize(900, 440)
        layout = QVBoxLayout(dialog)
        table = QTableWidget(len(metrics), len(headers), dialog)
        table.setHorizontalHeaderLabels(headers)
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        table.horizontalHeader().setSectionResizeMode(5, QHeaderView.ResizeMode.Stretch)
        for row_index, row in enumerate(metrics):
            count = int(row.get("n_static_obs", 0))
            median_error = float(row.get("h_median_px", 0.0) if is_2d else row.get("ba_median_px", 0.0))
            rmse = float(row.get("h_rmse_px", 0.0) if is_2d else row.get("ba_rmse_px", 0.0))
            if is_2d:
                matches = int(row.get("n_static_matches", count))
                ratio = float(row.get("static_inlier_ratio", 1.0 if row.get("is_ref") else 0.0))
                attention = not row.get("is_ref") and (count < 30 or ratio < 0.35 or median_error > 2.5)
                count_text = f"{count} / {matches} ({ratio:.0%})"
                reason = f"规则：内点少于 30、内点比例低于 35% 或中位误差高于 2.5 px。当前 {count}/{matches}，比例 {ratio:.0%}。"
            else:
                attention = not row.get("is_ref") and (
                    median_error > 2.5 or (median_count > 0 and count < median_count * 0.5)
                )
                count_text = str(count)
                reason = f"规则：中位误差高于 2.5 px 或观测数低于非参考帧中位数的一半。当前 BA 观测 {count} 个，中位数 {median_count:.0f} 个。"
            status = "参考帧" if row.get("is_ref") else ("建议检查" if attention else "正常")
            values = [
                row["name"], count_text, f"{median_error:.3f}", f"{rmse:.3f}",
                f"{row.get('coarse_shift_dx', 0.0):+.1f}, {row.get('coarse_shift_dy', 0.0):+.1f}", status,
            ]
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                if column == 5:
                    item.setToolTip(reason if attention else "本帧未触发当前诊断规则。")
                table.setItem(row_index, column, item)
        layout.addWidget(table)
        dialog.exec()

    def _build_boxes_group(self) -> QGroupBox:
        grp = QGroupBox("2. 区域框选（参考帧：矩形拖拽 / 手动多边形）")
        v = QVBoxLayout(grp)
        v.setSpacing(5)

        shape_row = QHBoxLayout()
        shape_row.addWidget(QLabel("绘制形状："))
        self.shape_group = QButtonGroup(self)
        self.shape_group.setExclusive(True)
        self.shape_btns: Dict[str, QPushButton] = {}
        for key, text in (("rect", "矩形拖拽"), ("polygon", "手动多边形")):
            b = QPushButton(text)
            b.setCheckable(True)
            b.clicked.connect(lambda checked=False, k=key: self._select_shape_mode(k))
            self.shape_group.addButton(b)
            self.shape_btns[key] = b
            shape_row.addWidget(b, 1)
        self.shape_btns["rect"].setChecked(True)
        v.addLayout(shape_row)

        self.draw_group = QButtonGroup(self)
        self.draw_group.setExclusive(True)

        defs = [
            ("pan", "浏览 / 平移"),
            ("subject", "主体区 (红·单区)"),
            ("sensor", "水印屏蔽 (橙·多区)"),
            ("scene", "干扰屏蔽 (紫·多区)"),
            ("roi", "导出裁剪 ROI (绿·矩形·可选)"),
        ]
        self.draw_btns: Dict[str, QPushButton] = {}
        r1 = QHBoxLayout()
        for key, text in defs[:2]:
            b = QPushButton(text)
            b.setCheckable(True)
            b.clicked.connect(lambda checked=False, k=key: self._select_draw_mode(k))
            self.draw_group.addButton(b)
            self.draw_btns[key] = b
            r1.addWidget(b)
        v.addLayout(r1)

        r2 = QHBoxLayout()
        for key, text in defs[2:4]:
            b = QPushButton(text)
            b.setCheckable(True)
            b.clicked.connect(lambda checked=False, k=key: self._select_draw_mode(k))
            self.draw_group.addButton(b)
            self.draw_btns[key] = b
            r2.addWidget(b)
        v.addLayout(r2)

        b_roi = QPushButton(defs[4][1])
        b_roi.setCheckable(True)
        b_roi.clicked.connect(lambda checked=False: self._select_draw_mode("roi"))
        self.draw_group.addButton(b_roi)
        self.draw_btns["roi"] = b_roi
        v.addWidget(b_roi)

        self.draw_btns["pan"].setChecked(True)

        hint = QLabel(
            "多边形：左键加点，点击首点/双击/右键/Enter 闭合，Backspace 撤销点，Esc 取消，中键平移。\n"
            "橙色固定（水印）；紫色随场景移动（反光干扰）。"
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #64748B; font-size: 11px;")
        v.addWidget(hint)

        r_act = QHBoxLayout()
        btn_def = QPushButton("恢复默认")
        btn_undo = QPushButton("撤销屏蔽")
        btn_clr_m = QPushButton("清空屏蔽")
        btn_clr_r = QPushButton("自动ROI")
        btn_def.clicked.connect(self._reset_default_boxes)
        btn_undo.clicked.connect(self._undo_last_mask)
        btn_clr_m.clicked.connect(self._clear_masks)
        btn_clr_r.clicked.connect(self._clear_roi_box)
        r_act.addWidget(btn_def)
        r_act.addWidget(btn_undo)
        r_act.addWidget(btn_clr_m)
        r_act.addWidget(btn_clr_r)
        v.addLayout(r_act)
        return grp

    def _build_settings_group(self) -> QGroupBox:
        grp = QGroupBox("3. 配准算法与导出设置")
        v = QVBoxLayout(grp)
        v.setSpacing(6)

        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        self.mode_combo = QComboBox()
        self.mode_combo.addItem("三维曲面补偿配准（推荐）", "3d_surface")
        self.mode_combo.addItem("二维静态背景单应性（快速）", "2d_homography")
        form.addRow("配准模式：", self.mode_combo)

        intr_row = QHBoxLayout()
        intr_row.setSpacing(4)
        self.spin_f = QDoubleSpinBox()
        self.spin_f.setRange(0.0, 20000.0)
        self.spin_f.setDecimals(0)
        self.spin_f.setSpecialValueText("自动")
        self.spin_f.setValue(0.0)
        self.spin_f.setMinimumWidth(68)
        self.spin_f.setToolTip("焦距初值 (px)，设为 0 时自动按 2200×w/3840 估计")

        self.spin_k1 = QDoubleSpinBox()
        self.spin_k1.setRange(-0.5, 0.5)
        self.spin_k1.setDecimals(3)
        self.spin_k1.setSingleStep(0.01)
        self.spin_k1.setValue(-0.09)
        self.spin_k1.setMinimumWidth(72)

        self.spin_k2 = QDoubleSpinBox()
        self.spin_k2.setRange(-0.5, 0.5)
        self.spin_k2.setDecimals(3)
        self.spin_k2.setSingleStep(0.005)
        self.spin_k2.setValue(0.005)
        self.spin_k2.setMinimumWidth(72)

        intr_row.addWidget(QLabel("f:"))
        intr_row.addWidget(self.spin_f)
        intr_row.addWidget(QLabel("k1:"))
        intr_row.addWidget(self.spin_k1)
        intr_row.addWidget(QLabel("k2:"))
        intr_row.addWidget(self.spin_k2)
        intr_row.addStretch(1)
        form.addRow("畸变初值：", intr_row)

        out_row = QHBoxLayout()
        self.out_edit = QLineEdit()
        self.out_edit.setPlaceholderText("默认导出至原图目录/aligned_ui_output")
        btn_out = QPushButton("浏览...")
        btn_out.clicked.connect(self._choose_output_dir)
        out_row.addWidget(self.out_edit, 1)
        out_row.addWidget(btn_out)
        form.addRow("输出目录：", out_row)

        self.fmt_combo = QComboBox()
        self.fmt_combo.addItem("PNG（无损，DIC 推荐）", "png")
        self.fmt_combo.addItem("TIFF（无损）", "tif")
        self.fmt_combo.addItem("JPG（95% 质量）", "jpg")
        form.addRow("导出格式：", self.fmt_combo)
        v.addLayout(form)

        self.chk_roi = QCheckBox("导出零黑边滑坡 ROI 裁剪图（推荐导入 DIC）")
        self.chk_roi.setChecked(True)
        self.chk_full = QCheckBox("导出全幅面对齐图")
        self.chk_full.setChecked(True)
        self.chk_ana = QCheckBox("导出红青叠影验证图 (PNG + 矢量 PDF)")
        self.chk_ana.setChecked(True)
        self.chk_gif = QCheckBox("导出轮播验证动图 (GIF)")
        self.chk_gif.setChecked(False)
        self.chk_displacement = QCheckBox("导出位移测量报告 (HTML / CSV / JSON)")
        self.chk_displacement.setChecked(True)
        for chk in (self.chk_roi, self.chk_full, self.chk_ana, self.chk_gif, self.chk_displacement):
            v.addWidget(chk)
            chk.toggled.connect(self._invalidate_quality)
        calibration = QFormLayout()
        self.displacement_unit = QComboBox()
        self.displacement_unit.addItems(DISPLACEMENT_UNITS)
        self.calibration_pixels = QDoubleSpinBox()
        self.calibration_length = QDoubleSpinBox()
        for spin in (self.calibration_pixels, self.calibration_length):
            spin.setRange(0, 1e12)
            spin.setDecimals(6)
            spin.valueChanged.connect(self._invalidate_quality)
        self.calibration_pixels.setSuffix(" px")
        self.calibration_pixels.setToolTip("标定物体在原始分辨率的对齐参考图像中的像素长度，不是缩放预览长度")
        self.calibration_length.setToolTip("标定物体的已知实际长度；单一比例仅适用于同平面、相近深度区域")
        calibration.addRow("位移单位：", self.displacement_unit)
        pixel_row = QHBoxLayout()
        pixel_row.addWidget(self.calibration_pixels, 1)
        self.pick_calibration_btn = QPushButton()
        self.pick_calibration_btn.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_DialogOpenButton))
        self.pick_calibration_btn.setToolTip("在对齐参考图中选取标定物体的两个端点")
        self.pick_calibration_btn.setEnabled(False)
        self.pick_calibration_btn.clicked.connect(self._pick_calibration)
        pixel_row.addWidget(self.pick_calibration_btn)
        calibration.addRow("物体像素长度：", pixel_row)
        calibration.addRow("物体实际长度：", self.calibration_length)
        v.addLayout(calibration)
        self.displacement_unit.currentTextChanged.connect(self._update_calibration_controls)
        self.chk_displacement.toggled.connect(self._update_calibration_controls)
        self._update_calibration_controls()
        self.mode_combo.currentIndexChanged.connect(self._invalidate_quality)
        self.fmt_combo.currentIndexChanged.connect(self._invalidate_quality)
        self.spin_f.valueChanged.connect(self._invalidate_quality)
        self.spin_k1.valueChanged.connect(self._invalidate_quality)
        self.spin_k2.valueChanged.connect(self._invalidate_quality)
        self.out_edit.textChanged.connect(self._invalidate_quality)
        return grp

    def _update_calibration_controls(self, *_args) -> None:
        enabled = self.chk_displacement.isChecked()
        self.displacement_unit.setEnabled(enabled)
        physical = enabled and self.displacement_unit.currentText() != "px"
        self.calibration_pixels.setEnabled(physical)
        self.calibration_length.setEnabled(physical)
        self.calibration_length.setSuffix(" " + self.displacement_unit.currentText())
        self._invalidate_quality()

    def _reset_calibration(self) -> None:
        self.displacement_unit.setCurrentText("px")
        self.calibration_pixels.setValue(0)
        self.calibration_length.setValue(0)

    def _pick_calibration(self) -> None:
        if not self.result or not self.result.preview_full_rgb:
            return
        result = self.result
        dialog = QDialog(self)
        dialog.setWindowTitle("标定物体端点 · 对齐参考帧")
        layout = QVBoxLayout(dialog)
        view = CalibrationView(result.preview_full_rgb[result.ref_index], result.full_size, dialog)
        layout.addWidget(view)
        length = QLabel("物体长度：0 px")
        layout.addWidget(length)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(False)
        selected = [0.0]
        def update(value: float) -> None:
            selected[0] = value
            length.setText(f"物体长度：{value:.6f} px")
            buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(value > 0)
        view.length_selected.connect(update)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.calibration_pixels.setValue(selected[0])

    def _build_run_group(self) -> QGroupBox:
        grp = QGroupBox("4. 执行与结果")
        v = QVBoxLayout(grp)
        v.setSpacing(6)
        self.run_btn = QPushButton("开始对齐并导出")
        self.run_btn.setObjectName("primaryBtn")
        self.run_btn.clicked.connect(self._on_run_or_cancel)
        v.addWidget(self.run_btn)

        self.open_btn = QPushButton("打开导出目录")
        self.open_btn.setEnabled(False)
        self.open_btn.clicked.connect(self._open_output_dir)
        v.addWidget(self.open_btn)
        self.quality_btn = QPushButton("配准质量诊断")
        self.quality_btn.setEnabled(False)
        self.quality_btn.clicked.connect(self._show_quality_diagnostics)
        v.addWidget(self.quality_btn)
        self.report_btn = QPushButton("打开位移测量报告")
        self.report_btn.setEnabled(False)
        self.pick_calibration_btn.setEnabled(False)
        self.report_btn.clicked.connect(self._open_displacement_report)
        v.addWidget(self.report_btn)
        return grp

    def _build_preview_toolbar(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(6)

        self.view_group = QButtonGroup(self)
        self.view_group.setExclusive(True)
        self.btn_view_raw = QPushButton("原图与框选")
        self.btn_view_aligned = QPushButton("对齐后预览")
        self.btn_view_ana = QPushButton("红青叠影验证")
        for b, mode in (
            (self.btn_view_raw, "raw"),
            (self.btn_view_aligned, "aligned"),
            (self.btn_view_ana, "anaglyph"),
        ):
            b.setCheckable(True)
            b.clicked.connect(lambda checked=False, m=mode: self.set_view_mode(m))
            self.view_group.addButton(b)
            row.addWidget(b)
        self.btn_view_raw.setChecked(True)
        self.btn_view_aligned.setEnabled(False)
        self.btn_view_ana.setEnabled(False)

        row.addSpacing(10)
        self.btn_blink = QPushButton("▶ 闪烁/轮播")
        self.btn_blink.setCheckable(True)
        self.btn_blink.toggled.connect(self._toggle_blink)
        row.addWidget(self.btn_blink)

        row.addSpacing(10)
        self.frame_slider = QSlider(Qt.Orientation.Horizontal)
        self.frame_slider.setMinimum(0)
        self.frame_slider.setMaximum(0)
        self.frame_slider.valueChanged.connect(self._on_slider_changed)
        self.frame_label = QLabel("0 / 0")
        self.frame_label.setMinimumWidth(145)
        row.addWidget(self.frame_slider, 1)
        row.addWidget(self.frame_label)

        btn_fit = QPushButton("适应")
        btn_100 = QPushButton("100%")
        btn_fit.clicked.connect(self.canvas.fit_to_window)
        btn_100.clicked.connect(self.canvas.zoom_actual)
        row.addWidget(btn_fit)
        row.addWidget(btn_100)
        return row

    def _bind_shortcuts(self) -> None:
        QShortcut(QKeySequence("Left"), self, activated=lambda: self._step_frame(-1))
        QShortcut(QKeySequence("Right"), self, activated=lambda: self._step_frame(1))
        QShortcut(QKeySequence("F"), self, activated=self.canvas.fit_to_window)

    # ------------------------------------------------------------------
    # Drag & drop
    # ------------------------------------------------------------------
    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        paths: List[str] = []
        for url in event.mimeData().urls():
            p = Path(url.toLocalFile())
            if p.is_dir():
                for child in sorted(p.iterdir(), key=natural_sort_key):
                    if child.is_file() and child.suffix.lower() in SUPPORTED_EXTS:
                        paths.append(str(child))
            elif p.is_file() and p.suffix.lower() in SUPPORTED_EXTS:
                paths.append(str(p))
        if paths:
            self.load_paths(paths, append=bool(self.image_paths))

    # ------------------------------------------------------------------
    # Import & list management
    # ------------------------------------------------------------------
    def _choose_files(self) -> None:
        start_dir = str(Path(self.image_paths[0]).parent) if self.image_paths else str(Path(__file__).resolve().parent)
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "选择需要对齐的图像序列",
            start_dir,
            "图像文件 (*.jpg *.jpeg *.png *.tif *.tiff *.bmp)",
        )
        if files:
            self.load_paths(sorted(files, key=natural_sort_key), append=False)

    def _choose_folder(self) -> None:
        start_dir = str(Path(self.image_paths[0]).parent) if self.image_paths else str(Path(__file__).resolve().parent)
        folder = QFileDialog.getExistingDirectory(self, "选择包含图像的文件夹", start_dir)
        if not folder:
            return
        files = [
            str(p) for p in Path(folder).iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS
        ]
        files.sort(key=natural_sort_key)
        if not files:
            QMessageBox.information(self, "提示", "所选文件夹中未找到支持的图像文件。")
            return
        self.load_paths(files, append=False)

    def load_paths(self, paths: List[str], append: bool = False) -> None:
        self._invalidate_quality()
        if append:
            existing = set(self.image_paths)
            new_paths = [p for p in paths if p not in existing]
            self.image_paths.extend(new_paths)
        else:
            self.image_paths = list(paths)
            self._reset_calibration()
            self.ref_index = 0
            self.current_index = 0
            self._raw_cache.clear()
            self._clear_result()

        if not self.image_paths:
            self._refresh_list()
            return

        # Probe reference image dimensions & set defaults on fresh load
        if not append or self.orig_size == (0, 0):
            try:
                im0 = cv_imread(self.image_paths[self.ref_index])
                h, w = im0.shape[:2]
                self.orig_size = (w, h)
                self._raw_cache[self.image_paths[self.ref_index]] = rgb_to_qpixmap(
                    make_downscaled_rgb(im0, max_edge=1400)
                )
                self._reset_default_boxes(silent=True)
                if not self.out_edit.text().strip():
                    self.out_edit.setText(str(Path(self.image_paths[0]).parent / "aligned_ui_output"))
            except Exception as exc:
                QMessageBox.critical(self, "读取失败", f"无法读取参考图像：\n{exc}")
                return

        self._refresh_list()
        self.set_view_mode("raw")
        self._update_canvas(fit=True)
        self.status_label.setText(f"已导入 {len(self.image_paths)} 张图像 ({self.orig_size[0]}×{self.orig_size[1]})")
        self.append_log(f"已导入 {len(self.image_paths)} 张图像，分辨率 {self.orig_size[0]}×{self.orig_size[1]}。")

    def _clear_images(self) -> None:
        self._reset_calibration()
        self._blink_timer.stop()
        self.btn_blink.setChecked(False)
        self.canvas.cancel_polygon()
        self.image_paths.clear()
        self._raw_cache.clear()
        self._clear_result()
        self.orig_size = (0, 0)
        self.ref_index = 0
        self.current_index = 0
        self._refresh_list()
        self.canvas.set_image(None, (0, 0))
        self.status_label.setText("已清空列表")

    def _clear_result(self) -> None:
        self._invalidate_quality()
        self.result = None
        self._aligned_cache.clear()
        self._anaglyph_cache.clear()
        self.btn_view_aligned.setEnabled(False)
        self.btn_view_ana.setEnabled(False)
        self.open_btn.setEnabled(False)
        self.report_btn.setEnabled(False)
        self.pick_calibration_btn.setEnabled(False)

    def _refresh_list(self) -> None:
        self.file_list.blockSignals(True)
        self.file_list.clear()
        for i, p in enumerate(self.image_paths):
            tag = " [参考帧]" if i == self.ref_index else ""
            item = QListWidgetItem(f"{i+1}. {Path(p).name}{tag}")
            if i == self.ref_index:
                font = item.font()
                font.setBold(True)
                item.setFont(font)
                item.setForeground(QColor("#1D4ED8"))
            self.file_list.addItem(item)
        if self.image_paths:
            self.current_index = max(0, min(len(self.image_paths) - 1, self.current_index))
            self.file_list.setCurrentRow(self.current_index)
        self.file_list.blockSignals(False)

        self.frame_slider.blockSignals(True)
        self.frame_slider.setMaximum(max(0, len(self.image_paths) - 1))
        self.frame_slider.setValue(self.current_index)
        self.frame_slider.blockSignals(False)
        self._update_frame_label()

    def _set_current_as_ref(self) -> None:
        if not self.image_paths:
            return
        if self.ref_index != self.current_index:
            self._reset_calibration()
        self.ref_index = self.current_index
        self._clear_result()
        self._refresh_list()
        self._update_canvas()
        self.append_log(f"已将参考帧设为: {Path(self.image_paths[self.ref_index]).name}")

    def _move_item(self, delta: int) -> None:
        n = len(self.image_paths)
        idx = self.current_index
        new_idx = idx + delta
        if n < 2 or not (0 <= new_idx < n):
            return
        self.image_paths[idx], self.image_paths[new_idx] = self.image_paths[new_idx], self.image_paths[idx]
        if self.ref_index == idx:
            self.ref_index = new_idx
        elif self.ref_index == new_idx:
            self.ref_index = idx
        self.current_index = new_idx
        self._clear_result()
        self._refresh_list()
        self._update_canvas()

    def _remove_selected(self) -> None:
        if not self.image_paths:
            return
        idx = self.current_index
        if idx == self.ref_index:
            self._reset_calibration()
        removed = self.image_paths.pop(idx)
        self._raw_cache.pop(removed, None)
        if self.ref_index >= len(self.image_paths):
            self.ref_index = max(0, len(self.image_paths) - 1)
        elif idx < self.ref_index:
            self.ref_index -= 1
        self.current_index = max(0, min(len(self.image_paths) - 1, idx))
        self._clear_result()
        self._refresh_list()
        self._update_canvas()

    # ------------------------------------------------------------------
    # Boxes & polygon drawing
    # ------------------------------------------------------------------
    def _select_shape_mode(self, shape: str) -> None:
        self.canvas.set_shape_mode(shape)
        if shape == "polygon":
            cur_draw = next((k for k, b in self.draw_btns.items() if b.isChecked()), "pan")
            if cur_draw in ("pan", "roi"):
                self.status_label.setText("已切换为多边形模式：请选择「主体区」、「水印屏蔽」或「干扰屏蔽」后在参考帧点击加点。")
            else:
                self.status_label.setText("多边形模式：左键逐点点击，点击首点/双击/右键/Enter 闭合，Backspace 撤点，Esc 取消。")
        else:
            self.status_label.setText("已切换为矩形拖拽模式。")

    def _select_draw_mode(self, mode: str) -> None:
        self.canvas.cancel_polygon()
        if mode != "pan" and self.view_mode != "raw":
            self.set_view_mode("raw")
        if mode != "pan" and self.image_paths and self.current_index != self.ref_index:
            self.current_index = self.ref_index
            self._refresh_list()
            self._update_canvas()
        self.canvas.set_draw_mode(mode)
        if mode in ("subject", "sensor", "scene") and self.shape_btns["polygon"].isChecked():
            self.status_label.setText("多边形绘制：左键加点，点击首点/双击/右键/Enter 闭合，Backspace 撤点，Esc 取消。")

    def _on_polygon_drawn(self, mode: str, poly: Polygon) -> None:
        self._invalidate_quality()
        bb = polygon_bbox(poly)
        if mode == "subject":
            self.subject_poly = poly
            msg = f"更新滑坡主体区（{len(poly)} 顶点，外接框 {bb}）"
            self.append_log(msg)
            self.status_label.setText(msg)
        elif mode == "sensor":
            self.sensor_mask_polys.append(poly)
            self._mask_history.append("sensor")
            msg = f"添加固定水印屏蔽区 #{len(self.sensor_mask_polys)}（{len(poly)} 顶点，外接框 {bb}）"
            self.append_log(msg)
            self.status_label.setText(msg)
        elif mode == "scene":
            self.scene_mask_polys.append(poly)
            self._mask_history.append("scene")
            msg = f"添加场景干扰屏蔽区 #{len(self.scene_mask_polys)}（{len(poly)} 顶点，外接框 {bb}）"
            self.append_log(msg)
            self.status_label.setText(msg)
        self._refresh_overlays()

    def _on_box_drawn(self, mode: str, box: Box) -> None:
        self._invalidate_quality()
        if mode == "roi":
            self.roi_crop_box = box
            msg = f"设置自定义导出 ROI: {box}"
            self.append_log(msg)
            self.status_label.setText(msg)
            self._refresh_overlays()
        else:
            self._on_polygon_drawn(mode, box_to_polygon(box))

    def _reset_default_boxes(self, silent: bool = False) -> None:
        self._invalidate_quality()
        self.canvas.cancel_polygon()
        if self.orig_size[0] == 0:
            return
        d = default_boxes_for_size(*self.orig_size)
        self.subject_poly = box_to_polygon(d["subject_box"])
        self.sensor_mask_polys = [box_to_polygon(b) for b in d["sensor_mask_boxes"]]
        self.scene_mask_polys = [box_to_polygon(b) for b in d["scene_mask_boxes"]]
        self._mask_history = (["sensor"] * len(self.sensor_mask_polys)) + (["scene"] * len(self.scene_mask_polys))
        self.roi_crop_box = d["roi_crop_box"]
        self._refresh_overlays()
        if not silent:
            self.append_log("已恢复默认滑坡主体与屏蔽区域。")

    def _undo_last_mask(self) -> None:
        if self.canvas.is_drawing_polygon():
            self.canvas.undo_polygon_vertex()
            return
        if not self._mask_history:
            self.status_label.setText("没有可撤销的屏蔽区。")
            return
        last = self._mask_history.pop()
        self._invalidate_quality()
        if last == "sensor" and self.sensor_mask_polys:
            self.sensor_mask_polys.pop()
            self.append_log("已撤销上一个固定水印屏蔽区。")
        elif last == "scene" and self.scene_mask_polys:
            self.scene_mask_polys.pop()
            self.append_log("已撤销上一个场景干扰屏蔽区。")
        self._refresh_overlays()

    def _clear_masks(self) -> None:
        self._invalidate_quality()
        self.canvas.cancel_polygon()
        self.sensor_mask_polys.clear()
        self.scene_mask_polys.clear()
        self._mask_history.clear()
        self._refresh_overlays()
        self.append_log("已清空水印与场景干扰屏蔽区。")

    def _clear_roi_box(self) -> None:
        self._invalidate_quality()
        self.roi_crop_box = None
        self._refresh_overlays()
        self.append_log("已重置为自动零黑边 ROI 裁剪。")

    def _refresh_overlays(self) -> None:
        show = (self.view_mode == "raw") and (self.current_index == self.ref_index)
        self.canvas.set_overlays(
            self.subject_poly,
            self.sensor_mask_polys,
            self.scene_mask_polys,
            self.roi_crop_box,
            visible=show,
        )

    def keyPressEvent(self, event) -> None:
        if self.canvas.is_drawing_polygon() and event.key() in (
            Qt.Key.Key_Escape,
            Qt.Key.Key_Return,
            Qt.Key.Key_Enter,
            Qt.Key.Key_Backspace,
        ):
            self.canvas.keyPressEvent(event)
            return
        super().keyPressEvent(event)

    # ------------------------------------------------------------------
    # Preview & frame switching
    # ------------------------------------------------------------------
    def _choose_output_dir(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "选择导出目录", self.out_edit.text() or str(Path(__file__).resolve().parent))
        if d:
            self.out_edit.setText(d)

    def _on_list_row_changed(self, row: int) -> None:
        if 0 <= row < len(self.image_paths) and row != self.current_index:
            self.canvas.cancel_polygon()
            self.current_index = row
            self.frame_slider.blockSignals(True)
            self.frame_slider.setValue(row)
            self.frame_slider.blockSignals(False)
            self._update_frame_label()
            self._update_canvas()

    def _on_slider_changed(self, val: int) -> None:
        if 0 <= val < len(self.image_paths) and val != self.current_index:
            self.canvas.cancel_polygon()
            self.current_index = val
            self.file_list.blockSignals(True)
            self.file_list.setCurrentRow(val)
            self.file_list.blockSignals(False)
            self._update_frame_label()
            self._update_canvas()

    def _step_frame(self, step: int) -> None:
        if not self.image_paths:
            return
        nxt = (self.current_index + step) % len(self.image_paths)
        self.frame_slider.setValue(nxt)

    def _toggle_blink(self, checked: bool) -> None:
        if checked and len(self.image_paths) >= 2:
            self._blink_timer.start()
            self.btn_blink.setText("■ 停止轮播")
        else:
            self._blink_timer.stop()
            self.btn_blink.setChecked(False)
            self.btn_blink.setText("▶ 闪烁/轮播")

    def _on_blink_tick(self) -> None:
        self._step_frame(1)

    def _update_frame_label(self) -> None:
        n = len(self.image_paths)
        if n == 0:
            self.frame_label.setText("0 / 0")
            return
        name = Path(self.image_paths[self.current_index]).name
        tag = " [参考]" if self.current_index == self.ref_index else ""
        self.frame_label.setText(f"{self.current_index+1}/{n}  {name}{tag}")

    def set_view_mode(self, mode: str) -> None:
        self.canvas.cancel_polygon()
        self.view_mode = mode
        if mode == "raw":
            self.btn_view_raw.setChecked(True)
        elif mode == "aligned":
            self.btn_view_aligned.setChecked(True)
        elif mode == "anaglyph":
            self.btn_view_ana.setChecked(True)
        if mode != "raw":
            self.draw_btns["pan"].setChecked(True)
            self.canvas.set_draw_mode("pan")
        self._update_canvas(fit=True)

    def _get_raw_pixmap(self, path: str) -> QPixmap:
        if path not in self._raw_cache:
            im = cv_imread(path)
            self._raw_cache[path] = rgb_to_qpixmap(make_downscaled_rgb(im, max_edge=1400))
        return self._raw_cache[path]

    def _update_canvas(self, fit: bool = False) -> None:
        if not self.image_paths:
            self.canvas.set_image(None, (0, 0))
            return
        idx = self.current_index
        if self.view_mode == "raw" or self.result is None:
            pix = self._get_raw_pixmap(self.image_paths[idx])
            self.canvas.set_image(pix, self.orig_size, fit=fit)
            self._refresh_overlays()
        elif self.view_mode == "aligned":
            if idx not in self._aligned_cache:
                rgb = self.result.preview_roi_rgb[idx]
                self._aligned_cache[idx] = rgb_to_qpixmap(rgb)
            self.canvas.set_image(self._aligned_cache[idx], self.result.roi_size, fit=fit)
            self.canvas.set_overlays(None, [], [], None, visible=False)
        elif self.view_mode == "anaglyph":
            if idx not in self._anaglyph_cache:
                ref_rgb = self.result.preview_roi_rgb[self.result.ref_index]
                mov_rgb = self.result.preview_roi_rgb[idx]
                ana = make_anaglyph_rgb(ref_rgb, mov_rgb)
                self._anaglyph_cache[idx] = rgb_to_qpixmap(ana)
            self.canvas.set_image(self._anaglyph_cache[idx], self.result.roi_size, fit=fit)
            self.canvas.set_overlays(None, [], [], None, visible=False)

    # ------------------------------------------------------------------
    # Running alignment
    # ------------------------------------------------------------------
    def _on_run_or_cancel(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            self.worker.request_cancel()
            self.status_label.setText("正在取消...")
            self.run_btn.setEnabled(False)
            return

        if len(self.image_paths) < 2:
            QMessageBox.warning(self, "图像不足", "请至少导入 2 张需要对齐的图像。")
            return
        if not any(chk.isChecked() for chk in (
            self.chk_roi, self.chk_full, self.chk_ana, self.chk_gif, self.chk_displacement,
        )):
            QMessageBox.warning(self, "未选择导出项", "请至少选择一项图像或位移报告导出。")
            return
        if self.chk_displacement.isChecked():
            try:
                displacement_scale(
                    self.displacement_unit.currentText(), self.calibration_pixels.value(),
                    self.calibration_length.value(),
                )
            except ValueError:
                QMessageBox.warning(self, "标定无效", "选择物理单位时，请填写大于零的物体像素长度与实际长度。")
                return

        out_dir = self.out_edit.text().strip()
        if not out_dir:
            out_dir = str(Path(self.image_paths[0]).parent / "aligned_ui_output")
            self.out_edit.setText(out_dir)

        self._invalidate_quality()
        self.canvas.cancel_polygon()
        cfg = AlignConfig(
            image_paths=list(self.image_paths),
            ref_index=self.ref_index,
            mode=str(self.mode_combo.currentData()),
            subject_box=polygon_bbox(self.subject_poly) if self.subject_poly else None,
            subject_polygon=list(self.subject_poly) if self.subject_poly else None,
            sensor_mask_polygons=[list(p) for p in self.sensor_mask_polys],
            scene_mask_polygons=[list(p) for p in self.scene_mask_polys],
            roi_crop_box=self.roi_crop_box,
            f_init=float(self.spin_f.value()),
            k1_init=float(self.spin_k1.value()),
            k2_init=float(self.spin_k2.value()),
            output_dir=out_dir,
            export_format=str(self.fmt_combo.currentData()),
            export_full=self.chk_full.isChecked(),
            export_roi=self.chk_roi.isChecked(),
            export_anaglyph=self.chk_ana.isChecked(),
            export_gif=self.chk_gif.isChecked(),
            export_metadata=True,
            export_displacement=self.chk_displacement.isChecked(),
            displacement_unit=self.displacement_unit.currentText(),
            calibration_pixel_length=self.calibration_pixels.value(),
            calibration_physical_length=self.calibration_length.value(),
        )

        self.progress_bar.setValue(0)
        self.status_label.setText("正在启动对齐任务...")
        self.run_btn.setText("取消任务")
        self.run_btn.setObjectName("cancelBtn")
        self.run_btn.style().unpolish(self.run_btn)
        self.run_btn.style().polish(self.run_btn)
        self.open_btn.setEnabled(False)

        self.worker = AlignWorker(cfg, self)
        self.worker.progress.connect(self._on_worker_progress)
        self.worker.log.connect(self.append_log)
        self.worker.finished_ok.connect(self._on_worker_ok)
        self.worker.failed.connect(self._on_worker_failed)
        self.worker.cancelled.connect(self._on_worker_cancelled)
        self.worker.start()

    def _restore_run_button(self) -> None:
        self.run_btn.setEnabled(True)
        self.run_btn.setText("开始对齐并导出")
        self.run_btn.setObjectName("primaryBtn")
        self.run_btn.style().unpolish(self.run_btn)
        self.run_btn.style().polish(self.run_btn)

    def _on_worker_progress(self, pct: int, msg: str) -> None:
        self.progress_bar.setValue(pct)
        self.status_label.setText(msg)

    def apply_result(self, res: AlignmentResult, switch_to_anaglyph: bool = True) -> None:
        self.result = res
        self._quality_current = True
        self.quality_btn.setEnabled(True)
        self._aligned_cache.clear()
        self._anaglyph_cache.clear()
        self.btn_view_aligned.setEnabled(True)
        self.btn_view_ana.setEnabled(True)
        self.open_btn.setEnabled(True)
        self.report_btn.setEnabled(bool(res.displacement_report_paths.get("html")))
        self.pick_calibration_btn.setEnabled(bool(res.preview_full_rgb))
        self.status_label.setText(res.summary_text)
        self.progress_bar.setValue(100)
        if switch_to_anaglyph:
            # Show a non-reference frame in red-cyan anaglyph for instant visual check
            if self.current_index == self.ref_index and len(self.image_paths) >= 2:
                self.current_index = 1 if self.ref_index == 0 else 0
                self._refresh_list()
            self.set_view_mode("anaglyph")

    def _on_worker_ok(self, res: AlignmentResult) -> None:
        self._restore_run_button()
        self.apply_result(res, switch_to_anaglyph=True)
        QMessageBox.information(
            self,
            "对齐完成",
            f"{res.summary_text}\n\n导出目录：\n{res.output_dir}",
        )

    def _on_worker_failed(self, detail: str) -> None:
        self._restore_run_button()
        self.status_label.setText("对齐失败，请查看日志")
        self.append_log(f"[错误]\n{detail}")
        QMessageBox.critical(self, "对齐失败", detail.splitlines()[0])

    def _on_worker_cancelled(self) -> None:
        self._restore_run_button()
        self.status_label.setText("任务已取消")
        self.append_log("任务已取消。")

    def _open_output_dir(self) -> None:
        target = self.result.output_dir if self.result else self.out_edit.text().strip()
        if target and Path(target).exists():
            os.startfile(target)

    def _open_displacement_report(self) -> None:
        if self.result:
            target = self.result.displacement_report_paths.get("html")
            if target and Path(target).is_file():
                os.startfile(target)
            else:
                QMessageBox.warning(self, "报告不存在", "报告文件不存在，请重新执行导出。")

    def append_log(self, text: str) -> None:
        self.log_box.appendPlainText(text)
        sb = self.log_box.verticalScrollBar()
        sb.setValue(sb.maximum())

    def closeEvent(self, event) -> None:
        self._blink_timer.stop()
        if self.worker is not None and self.worker.isRunning():
            self.worker.request_cancel()
            self.worker.wait(3000)
        super().closeEvent(event)


def main() -> None:
    app = QApplication(sys.argv)
    app.setFont(QFont("Microsoft YaHei UI", 9))
    win = AlignMainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
