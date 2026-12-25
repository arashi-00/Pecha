"""Image viewer with zoom/pan, pixel inspector and ROI overlay (FR-005, FR-008)."""

from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np

from pecha.application.task_coordinator import INTERACTIVE, TaskCoordinator
from pecha.domain.analysis.roi import rect_from_drag
from pecha.domain.entities import ImageAsset, RegionOfInterest
from pecha.domain.value_objects import Rect
from pecha.infrastructure.imaging.cache import ByteLRU
from pecha.infrastructure.imaging.readers import ReaderRegistry
from pecha.presentation.display import to_qimage
from pecha.presentation.qt import (
    QBrush,
    QColor,
    QFont,
    QGraphicsEllipseItem,
    QGraphicsItem,
    QGraphicsLineItem,
    QGraphicsPixmapItem,
    QGraphicsRectItem,
    QGraphicsSimpleTextItem,
    QGraphicsScene,
    QGraphicsView,
    QImage,
    QLabel,
    QPainter,
    QPen,
    QPixmap,
    QPointF,
    QRectF,
    Qt,
    QVBoxLayout,
    QWidget,
    Signal,
)

log = logging.getLogger("pecha.presentation.viewer")


def _label_map_pixmap(mask: Any, image_width: int, image_height: int) -> QGraphicsPixmapItem | None:
    """Colourise a uint8 label map with the facial taxonomy palette."""
    from pecha.domain.facial.taxonomy import DEFAULT_TAXONOMY

    array = np.asarray(mask)
    if array.ndim != 2 or array.size == 0:
        return None
    palette = np.zeros((256, 4), dtype=np.uint8)
    for index, (_label_id, _name, colour) in enumerate(DEFAULT_TAXONOMY.labels):
        if index == 0:
            continue  # background stays transparent
        hexcol = colour.lstrip("#")
        try:
            r, g, b = (int(hexcol[i:i + 2], 16) for i in (0, 2, 4))
        except ValueError:
            continue
        palette[index] = (r, g, b, 255)
    palette[255] = (180, 180, 180, 200)  # "other" / unmapped
    rgba = palette[np.clip(array, 0, 255)]
    rgba = np.ascontiguousarray(rgba)
    height, width = rgba.shape[:2]
    image = QImage(rgba.data, width, height, rgba.strides[0], QImage.Format.Format_RGBA8888).copy()
    pixmap = QPixmap.fromImage(image)
    if (width, height) != (image_width, image_height) and image_width > 0 and image_height > 0:
        pixmap = pixmap.scaled(image_width, image_height, Qt.AspectRatioMode.IgnoreAspectRatio)
    item = QGraphicsPixmapItem(pixmap)
    item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
    return item


class RoiGraphicsItem(QGraphicsRectItem):
    """A movable, resizable ROI rectangle in stored pixel coordinates."""

    def __init__(
        self,
        roi_id: str,
        name: str,
        rect: Rect,
        bounds: tuple[int, int],
        changed: Any,
        selected_callback: Any,
    ) -> None:
        super().__init__(0, 0, rect.width, rect.height)
        self.roi_id = roi_id
        self.roi_name = name
        self.bounds = bounds
        self._changed = changed
        self._selected_callback = selected_callback
        self._resizing = False
        self._resize_edge = ""
        self._start_rect = QRectF()
        self.setPos(rect.x, rect.y)
        self.setFlags(
            QGraphicsItem.GraphicsItemFlag.ItemIsMovable
            | QGraphicsItem.GraphicsItemFlag.ItemIsSelectable
            | QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges
        )
        self.setPen(QPen(QColor("#e0a94a"), 0, Qt.PenStyle.DashLine))
        self.setBrush(QBrush(QColor(224, 169, 74, 24)))
        self.setZValue(10)
        self.setToolTip(name)
        self._handles: list[QGraphicsRectItem] = []
        self._build_handles()
        self._updating_handles = False

    def _build_handles(self) -> None:
        size = 8.0
        positions = {
            "tl": (0, 0),
            "tr": (1, 0),
            "bl": (0, 1),
            "br": (1, 1),
        }
        for edge, (fx, fy) in positions.items():
            handle = QGraphicsRectItem(-size / 2, -size / 2, size, size, self)
            handle.setBrush(QBrush(QColor("#f5e9d2")))
            handle.setPen(QPen(QColor("#8a5a12"), 1))
            handle.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations, False)
            handle.setData(0, edge)
            handle.setZValue(2)
            self._handles.append(handle)
        self._layout_handles()

    def _layout_handles(self) -> None:
        width = self.rect().width()
        height = self.rect().height()
        for handle in self._handles:
            edge = str(handle.data(0))
            fx = 0 if "l" in edge else width
            fy = 0 if "t" in edge else height
            handle.setPos(fx, fy)

    def itemChange(self, change: QGraphicsItem.GraphicsItemChange, value: Any) -> Any:
        if change == QGraphicsItem.GraphicsItemChange.ItemPositionChange and not self._resizing:
            x = float(value.x())
            y = float(value.y())
            x = max(0.0, min(x, self.bounds[0] - self.rect().width()))
            y = max(0.0, min(y, self.bounds[1] - self.rect().height()))
            from pecha.presentation.qt import QPointF

            return QPointF(round(x), round(y))
        return super().itemChange(change, value)

    def mousePressEvent(self, event: Any) -> None:
        child = self.scene().mouseGrabberItem() if self.scene() else None
        if isinstance(child, QGraphicsRectItem):
            edge = child.data(0)
            if edge:
                self._resizing = True
                self._resize_edge = str(edge)
                self._start_rect = QRectF(self.rect())
                self._press_scene = event.scenePos()
                event.accept()
                return
        self._selected_callback(self.roi_id)
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: Any) -> None:
        if self._resizing:
            delta = event.scenePos() - self._press_scene
            rect = QRectF(self._start_rect)
            x = self.pos().x()
            y = self.pos().y()
            if "l" in self._resize_edge:
                new_x = max(0.0, min(x + delta.x(), x + rect.width() - 1))
                width = rect.width() - (new_x - x)
                x = new_x
                rect.setX(0)
                rect.setWidth(width)
            if "r" in self._resize_edge:
                rect.setWidth(max(1.0, rect.width() + delta.x()))
            if "t" in self._resize_edge:
                new_y = max(0.0, min(y + delta.y(), y + rect.height() - 1))
                height = rect.height() - (new_y - y)
                y = new_y
                rect.setY(0)
                rect.setHeight(height)
            if "b" in self._resize_edge:
                rect.setHeight(max(1.0, rect.height() + delta.y()))
            if x + rect.width() > self.bounds[0]:
                rect.setWidth(self.bounds[0] - x)
            if y + rect.height() > self.bounds[1]:
                rect.setHeight(self.bounds[1] - y)
            self.setPos(x, y)
            self.setRect(0, 0, max(1.0, rect.width()), max(1.0, rect.height()))
            self._layout_handles()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: Any) -> None:
        if self._resizing:
            self._resizing = False
            self._resize_edge = ""
            self._notify_changed()
            event.accept()
            return
        super().mouseReleaseEvent(event)
        self._notify_changed()

    def _notify_changed(self) -> None:
        rect = self.scene_rect()
        self._changed(self.roi_id, rect)

    def scene_rect(self) -> Rect:
        return Rect(
            int(round(self.pos().x())),
            int(round(self.pos().y())),
            max(1, int(round(self.rect().width()))),
            max(1, int(round(self.rect().height()))),
        )

    def set_bounds(self, width: int, height: int) -> None:
        if width < 1 or height < 1:
            return
        self.bounds = (int(width), int(height))
        # Clamp into the new bounds (itemChange enforces them during setPos).
        rect = self.rect()
        x = max(0.0, min(float(self.pos().x()), max(0.0, width - rect.width())))
        y = max(0.0, min(float(self.pos().y()), max(0.0, height - rect.height())))
        self.setPos(x, y)

    def refresh(self, roi: RegionOfInterest) -> None:
        self.roi_name = roi.name
        self.setToolTip(roi.name)
        self.setPos(roi.x, roi.y)
        self.setRect(0, 0, roi.width, roi.height)
        self._layout_handles()


class ImageCanvas(QGraphicsView):
    pointer_moved = Signal(int, int, object, object)  # x, y, values, intensity
    pixel_pinned = Signal(int, int, object)
    zoom_changed = Signal(float)
    roi_created = Signal(object)  # Rect
    roi_selected = Signal(str)
    roi_changed = Signal(str, object)  # roi_id, Rect
    roi_delete_requested = Signal(str)
    roi_mode_exit_requested = Signal()
    face_selected = Signal(str)
    message = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.setRenderHints(
            QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform
        )
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setFrameShape(QGraphicsView.Shape.NoFrame)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._pixmap_item: QGraphicsPixmapItem | None = None
        self._source: np.ndarray | None = None
        self._color_model = "RGB"
        self._image_width = 0
        self._image_height = 0
        self._roi_mode = False
        self._roi_items: dict[str, RoiGraphicsItem] = {}
        self._overlay_items: list[Any] = []
        self._rubber: QGraphicsRectItem | None = None
        self._drag_start: QPointF | None = None
        self._pinned: tuple[int, int] | None = None
        self._has_alpha = False
        self._setup_checker()

    # ------------------------------------------------------------------ setup
    def _setup_checker(self) -> None:
        pixmap = QPixmap(16, 16)
        pixmap.fill(QColor("#222831"))
        painter = QPainter(pixmap)
        painter.fillRect(0, 0, 8, 8, QColor("#2b323d"))
        painter.fillRect(8, 8, 8, 8, QColor("#2b323d"))
        painter.end()
        self.setBackgroundBrush(QBrush(pixmap))

    # ------------------------------------------------------------------ image
    def set_image(
        self,
        image: QImage,
        source: np.ndarray,
        *,
        color_model: str,
        has_alpha: bool,
        keep_view: bool = False,
    ) -> None:
        transform = self.transform() if keep_view else None
        self._clear_overlays()
        if self._pixmap_item is not None:
            self.scene().removeItem(self._pixmap_item)
        self._pixmap_item = QGraphicsPixmapItem(QPixmap.fromImage(image))
        self._pixmap_item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        self._pixmap_item.setZValue(0)
        self.scene().addItem(self._pixmap_item)
        self._source = source
        self._color_model = color_model
        self._image_width = int(source.shape[1])
        self._image_height = int(source.shape[0])
        # ROIs created before this image finished loading may carry stale or
        # (0, 0) bounds; re-clamp every existing item to the real size.
        for item in list(self._roi_items.values()):
            item.set_bounds(self._image_width, self._image_height)
        self._has_alpha = has_alpha
        self.scene().setSceneRect(0, 0, self._image_width, self._image_height)
        if keep_view and transform is not None:
            self.setTransform(transform)
            self._update_transform_mode()
        else:
            self.fit()
        self.viewport().update()

    def set_expected_size(self, width: int, height: int) -> None:
        """Record the incoming image size so ROI bounds are correct pre-load."""
        if width > 0 and height > 0:
            self._image_width = int(width)
            self._image_height = int(height)
            for item in list(self._roi_items.values()):
                item.set_bounds(self._image_width, self._image_height)

    def clear_image(self) -> None:
        if self._pixmap_item is not None:
            self.scene().removeItem(self._pixmap_item)
            self._pixmap_item = None
        self._source = None
        self._image_width = self._image_height = 0
        self._roi_items.clear()
        self._overlay_items.clear()
        self.scene().clear()
        self.viewport().update()

    # ---------------------------------------------------------- facial overlays
    def _clear_overlays(self) -> None:
        scene = self.scene()
        for item in self._overlay_items:
            try:
                if item.scene() is scene:
                    scene.removeItem(item)
            except RuntimeError:
                pass
        self._overlay_items.clear()

    def set_face_overlays(self, payload: dict[str, Any]) -> None:
        """Draw face boxes, landmarks and a label mask over the current image.

        Payload keys: ``boxes`` (dicts with box/source/selected/label),
        ``landmarks`` (dicts with points/connectivity), ``mask`` (uint8 label
        array), ``mask_opacity`` (0..1). Model boxes are solid green;
        manual/reviewed boxes are dashed amber so predictions are never
        confused with corrections. Empty payload clears the overlays.
        """
        self._clear_overlays()
        if not payload or self._pixmap_item is None:
            return
        scene = self.scene()
        mask = payload.get("mask")
        if mask is not None:
            pixmap_items = _label_map_pixmap(mask, self._image_width, self._image_height)
            if pixmap_items is not None:
                pixmap_items.setOpacity(float(payload.get("mask_opacity", 0.55)))
                pixmap_items.setZValue(2)
                scene.addItem(pixmap_items)
                self._overlay_items.append(pixmap_items)
        for entry in payload.get("boxes", []) or []:
            box = entry.get("box")
            if not box or len(box) < 4:
                continue
            x, y, w, h = (float(v) for v in box[:4])
            manual = entry.get("source") in {"manual", "reviewed"}
            colour = QColor("#e0a94a") if manual else QColor("#3fb950")
            pen = QPen(colour, 3 if entry.get("selected") else 2)
            if manual:
                pen.setStyle(Qt.PenStyle.DashLine)
            rect = QGraphicsRectItem(x, y, w, h)
            rect.setData(0, str(entry.get("face_id") or ""))
            rect.setPen(pen)
            rect.setZValue(5)
            scene.addItem(rect)
            self._overlay_items.append(rect)
            label = str(entry.get("label") or "")
            if label:
                text = QGraphicsSimpleTextItem(label)
                font = QFont("Noto Sans", 11)
                font.setBold(True)
                text.setFont(font)
                text.setBrush(colour)
                text.setPos(x + 2, max(0.0, y - 20))
                text.setZValue(8)
                scene.addItem(text)
                self._overlay_items.append(text)
        for entry in payload.get("landmarks", []) or []:
            points = entry.get("points") or []
            # Region-aware rendering: structures (eyes/brows/nose/lips/jaw)
            # get distinct colours and optional labels; dot size adapts to
            # the face size and point density so a 468-point mesh stays
            # readable instead of becoming a blue blob.
            region_colours = {
                "eye_left": "#4c9aff", "eye_right": "#3fb950",
                "brow_left": "#8b6cff", "brow_right": "#c084fc",
                "nose_bridge": "#e0a94a", "nose_bottom": "#e0a94a",
                "nostrils": "#e0a94a",
                "lips_outer": "#ff6b5e", "lips_inner": "#ff8a5e",
                "jawline": "#22d3ee",
            }
            index_region: dict[int, str] = {}
            for region_name, idxs in (entry.get("regions") or {}).items():
                for idx in idxs or []:
                    index_region.setdefault(int(idx), region_name)
            valid_points = []
            for point in points:
                try:
                    valid_points.append((float(point[0]), float(point[1])))
                except (IndexError, TypeError, ValueError):
                    valid_points.append(None)
            finite = [p for p in valid_points if p is not None]
            diag = 0.0
            if finite:
                diag = math.hypot(
                    max(p[0] for p in finite) - min(p[0] for p in finite),
                    max(p[1] for p in finite) - min(p[1] for p in finite),
                )
            dense = len(finite) > 100
            radius = min(6.0, max(1.5, diag * 0.004)) if dense else min(14.0, max(2.5, diag * 0.008))
            default_colour = QColor("#8a939d")
            for pair in entry.get("connectivity") or []:
                try:
                    a, b = int(pair[0]), int(pair[1])
                    pa, pb = valid_points[a], valid_points[b]
                except (IndexError, TypeError, ValueError):
                    continue
                if pa is None or pb is None:
                    continue
                region_name = index_region.get(a) if index_region.get(a) == index_region.get(b) else None
                colour = QColor(region_colours.get(region_name or "", "#4c9aff"))
                line_pen = QPen(colour, 1.5)
                line_pen.setCosmetic(True)
                line = QGraphicsLineItem(pa[0], pa[1], pb[0], pb[1])
                line.setPen(line_pen)
                line.setOpacity(0.9)
                line.setZValue(6)
                scene.addItem(line)
                self._overlay_items.append(line)
            # Region polylines (for schemas whose connectivity is sparse,
            # e.g. dense468): draw each region's consecutive points.
            drawn_segments: set[tuple[int, int]] = set()
            for pair in entry.get("connectivity") or []:
                try:
                    drawn_segments.add((int(pair[0]), int(pair[1])))
                    drawn_segments.add((int(pair[1]), int(pair[0])))
                except (TypeError, ValueError):
                    pass
            for region_name, idxs in (entry.get("regions") or {}).items():
                idx_list = [int(i) for i in (idxs or [])]
                colour = QColor(region_colours.get(region_name, "#4c9aff"))
                line_pen = QPen(colour, 2)
                line_pen.setCosmetic(True)
                for a, b in zip(idx_list, idx_list[1:]):
                    if (a, b) in drawn_segments:
                        continue
                    if not (0 <= a < len(valid_points) and 0 <= b < len(valid_points)):
                        continue
                    pa, pb = valid_points[a], valid_points[b]
                    if pa is None or pb is None:
                        continue
                    line = QGraphicsLineItem(pa[0], pa[1], pb[0], pb[1])
                    line.setPen(line_pen)
                    line.setOpacity(0.95)
                    line.setZValue(6)
                    scene.addItem(line)
                    self._overlay_items.append(line)
            for idx, point in enumerate(valid_points):
                if point is None:
                    continue
                px, py = point
                colour = QColor(region_colours.get(index_region.get(idx, ""), "#4c9aff"))
                dot = QGraphicsEllipseItem(px - radius, py - radius, radius * 2, radius * 2)
                dot.setBrush(QBrush(colour))
                dot.setPen(QPen(QColor("#ffffff"), 1))
                dot.setZValue(7)
                scene.addItem(dot)
                self._overlay_items.append(dot)
            if entry.get("show_region_labels"):
                font_size = int(min(42.0, max(9.0, diag * 0.028)))
                for region_name, idxs in (entry.get("regions") or {}).items():
                    region_pts = [valid_points[int(i)] for i in (idxs or [])
                                  if 0 <= int(i) < len(valid_points) and valid_points[int(i)] is not None]
                    if not region_pts:
                        continue
                    cx = sum(p[0] for p in region_pts) / len(region_pts)
                    cy = min(p[1] for p in region_pts)
                    text = QGraphicsSimpleTextItem(region_name.replace("_", " ").title())
                    font = QFont("Noto Sans", font_size)
                    font.setBold(True)
                    font.setPixelSize(font_size)
                    text.setFont(font)
                    text.setBrush(QColor(region_colours.get(region_name, "#4c9aff")))
                    text.setPos(cx, cy - font_size * 1.6)
                    text.setZValue(8)
                    scene.addItem(text)
                    self._overlay_items.append(text)
        self.viewport().update()

    def has_image(self) -> bool:
        return self._pixmap_item is not None

    @property
    def source(self) -> np.ndarray | None:
        return self._source

    # ------------------------------------------------------------------ view
    def fit(self) -> None:
        if self._pixmap_item is None:
            return
        self.fitInView(self._pixmap_item, Qt.AspectRatioMode.KeepAspectRatio)
        self._update_transform_mode()
        self._emit_zoom()

    def actual_size(self) -> None:
        if self._pixmap_item is None:
            return
        self.resetTransform()
        self._update_transform_mode()
        self._emit_zoom()

    def zoom_by(self, factor: float) -> None:
        if self._pixmap_item is None:
            return
        current = self.transform().m11()
        target = current * factor
        if target < 0.01 or target > 64.0:
            return
        self.scale(factor, factor)
        self._update_transform_mode()
        self._emit_zoom()

    def zoom_percent(self) -> float:
        return self.transform().m11() * 100.0

    def _emit_zoom(self) -> None:
        self.zoom_changed.emit(self.zoom_percent())

    def _update_transform_mode(self) -> None:
        if self._pixmap_item is None:
            return
        mode = (
            Qt.TransformationMode.FastTransformation
            if self.zoom_percent() > 200
            else Qt.TransformationMode.SmoothTransformation
        )
        self._pixmap_item.setTransformationMode(mode)

    def wheelEvent(self, event: Any) -> None:
        if self._pixmap_item is None:
            return
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = 1.25 if delta > 0 else 0.8
        self.zoom_by(factor)
        event.accept()

    def keyPressEvent(self, event: Any) -> None:
        key = event.key()
        if key in (Qt.Key.Key_Plus, Qt.Key.Key_Equal):
            self.zoom_by(1.25)
        elif key == Qt.Key.Key_Minus:
            self.zoom_by(0.8)
        elif key == Qt.Key.Key_0:
            self.fit()
        elif key == Qt.Key.Key_1:
            self.actual_size()
        elif key == Qt.Key.Key_Home:
            self.centerOn(self.sceneRect().center())
        elif key == Qt.Key.Key_Left:
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - 40)
        elif key == Qt.Key.Key_Right:
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() + 40)
        elif key == Qt.Key.Key_Up:
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - 40)
        elif key == Qt.Key.Key_Down:
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() + 40)
        elif key in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace) and self._roi_mode:
            for item in self.scene().selectedItems():
                if isinstance(item, RoiGraphicsItem):
                    self.roi_delete_requested.emit(item.roi_id)
        elif key == Qt.Key.Key_Escape and self._roi_mode:
            self.roi_mode_exit_requested.emit()
        else:
            super().keyPressEvent(event)

    # ------------------------------------------------------------------ mouse
    def _scene_point(self, event: Any) -> QPointF:
        return self.mapToScene(event.position().toPoint())

    def mouseMoveEvent(self, event: Any) -> None:
        point = self._scene_point(event)
        x, y = int(np.floor(point.x())), int(np.floor(point.y()))
        if self._source is not None and 0 <= x < self._image_width and 0 <= y < self._image_height:
            values = self._values_at(x, y)
            intensity = self._intensity(values)
            self.pointer_moved.emit(x, y, values, intensity)
        else:
            self.pointer_moved.emit(-1, -1, None, None)
        if self._rubber is not None and self._drag_start is not None:
            self._update_rubber(point)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mousePressEvent(self, event: Any) -> None:
        point = self._scene_point(event)
        x, y = int(np.floor(point.x())), int(np.floor(point.y()))
        if event.button() == Qt.MouseButton.LeftButton:
            item = self.itemAt(event.position().toPoint())
            if item is not None and item in self._overlay_items and item.data(0):
                # Clicking a face box on the image selects that face in the
                # Facial panel (pan/pin behaviour below is unchanged).
                self.face_selected.emit(str(item.data(0)))
            if self._roi_mode and not isinstance(item, (RoiGraphicsItem, QGraphicsRectItem)):
                if 0 <= x < self._image_width and 0 <= y < self._image_height:
                    self._drag_start = point
                    self._rubber = QGraphicsRectItem(QRectF(point, point))
                    self._rubber.setPen(QPen(QColor("#f2c86b"), 1, Qt.PenStyle.DashLine))
                    self._rubber.setBrush(QBrush(QColor(242, 200, 107, 30)))
                    self._rubber.setZValue(20)
                    self.scene().addItem(self._rubber)
                    event.accept()
                    return
            if (
                self._source is not None
                and 0 <= x < self._image_width
                and 0 <= y < self._image_height
            ):
                self._pinned = (x, y)
                self.pixel_pinned.emit(x, y, self._values_at(x, y))
        super().mousePressEvent(event)

    def _update_rubber(self, point: QPointF) -> None:
        if self._rubber is None or self._drag_start is None:
            return
        x0, y0 = self._drag_start.x(), self._drag_start.y()
        x1, y1 = point.x(), point.y()
        self._rubber.setRect(QRectF(QPointF(min(x0, x1), min(y0, y1)), QPointF(max(x0, x1), max(y0, y1))))

    def mouseReleaseEvent(self, event: Any) -> None:
        if self._rubber is not None:
            point = self._scene_point(event)
            if self._drag_start is not None:
                rect = rect_from_drag(
                    int(self._drag_start.x()),
                    int(self._drag_start.y()),
                    int(point.x()),
                    int(point.y()),
                    self._image_width,
                    self._image_height,
                )
                self.scene().removeItem(self._rubber)
                self._rubber = None
                self._drag_start = None
                self.roi_created.emit(rect)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    # ------------------------------------------------------------------- rois
    def set_roi_mode(self, enabled: bool) -> None:
        self._roi_mode = enabled
        if enabled:
            self.setDragMode(QGraphicsView.DragMode.NoDrag)
            self.viewport().setCursor(Qt.CursorShape.CrossCursor)
        else:
            self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
            self.viewport().unsetCursor()

    def add_roi(self, roi: RegionOfInterest) -> None:
        item = RoiGraphicsItem(
            roi.roi_id,
            roi.name,
            roi.rect,
            (self._image_width, self._image_height),
            self._on_item_changed,
            lambda roi_id: self.roi_selected.emit(roi_id),
        )
        self.scene().addItem(item)
        self._roi_items[roi.roi_id] = item

    def update_roi(self, roi: RegionOfInterest) -> None:
        item = self._roi_items.get(roi.roi_id)
        if item is not None:
            item.refresh(roi)

    def remove_roi(self, roi_id: str) -> None:
        item = self._roi_items.pop(roi_id, None)
        if item is not None:
            self.scene().removeItem(item)

    def set_rois(self, rois: list[RegionOfInterest]) -> None:
        for roi_id in list(self._roi_items):
            self.remove_roi(roi_id)
        for roi in rois:
            self.add_roi(roi)
        if self._pixmap_item is not None:
            self.fit()

    def _on_item_changed(self, roi_id: str, rect: Rect) -> None:
        self.roi_changed.emit(roi_id, rect)

    def select_roi(self, roi_id: str) -> None:
        item = self._roi_items.get(roi_id)
        if item is not None:
            self.scene().clearSelection()
            item.setSelected(True)
            self.centerOn(item)

    # ------------------------------------------------------------------ pixels
    def _values_at(self, x: int, y: int) -> tuple[Any, ...]:
        if self._source is None:
            return ()
        pixel = self._source[y, x]
        if np.isscalar(pixel):
            value = pixel.item()
            return (int(value) if isinstance(value, (np.integer,)) else float(value),)
        result = []
        for value in np.asarray(pixel).reshape(-1):
            if isinstance(value, np.integer):
                result.append(int(value))
            else:
                result.append(float(value))
        return tuple(result)

    def _intensity(self, values: tuple[Any, ...]) -> float | None:
        if not values:
            return None
        if len(values) >= 3:
            return float(values[0] * 0.2126 + values[1] * 0.7152 + values[2] * 0.0722)
        return float(values[0])

    def drawForeground(self, painter: QPainter, rect: QRectF) -> None:
        super().drawForeground(painter, rect)
        if self._source is None:
            return
        if self.zoom_percent() >= 800:
            left = max(0, int(np.floor(rect.left())))
            top = max(0, int(np.floor(rect.top())))
            right = min(self._image_width, int(np.ceil(rect.right())))
            bottom = min(self._image_height, int(np.ceil(rect.bottom())))
            if (right - left) * (bottom - top) <= 200_000:
                painter.setPen(QPen(QColor(255, 255, 255, 40), 0))
                for x in range(left, right + 1):
                    painter.drawLine(QPointF(x, top), QPointF(x, bottom))
                for y in range(top, bottom + 1):
                    painter.drawLine(QPointF(left, y), QPointF(right, y))
        if self._pinned is not None:
            x, y = self._pinned
            painter.setPen(QPen(QColor("#ffffff"), 0))
            painter.drawRect(QRectF(x - 2, y - 2, 5, 5))

    def drawBackground(self, painter: QPainter, rect: QRectF) -> None:
        painter.fillRect(rect, QColor("#171b21"))
        if self._pixmap_item is None:
            painter.setPen(QColor("#7d8792"))
            font = QFont("Noto Sans", 13)
            painter.setFont(font)
            painter.drawText(
                self.viewport().rect(),
                Qt.AlignmentFlag.AlignCenter,
                "Select an image to begin",
            )


class ViewerPanel(QWidget):
    pixel_info = Signal(int, int, object, object)
    zoom_changed = Signal(float)
    state_changed = Signal(str)
    roi_created = Signal(object)
    roi_selected = Signal(str)
    roi_changed = Signal(str, object)
    roi_delete_requested = Signal(str)
    roi_mode_exit_requested = Signal()
    face_selected = Signal(str)
    asset_loaded = Signal(str)

    def __init__(
        self,
        registry: ReaderRegistry,
        coordinator: TaskCoordinator,
        parent: QWidget | None = None,
        cache_bytes: int = 1024**3,
    ) -> None:
        super().__init__(parent)
        self.registry = registry
        self.coordinator = coordinator
        self.cache: ByteLRU[Any] = ByteLRU(cache_bytes)
        self._tasks: dict[str, str] = {}
        self._current_asset: ImageAsset | None = None
        self._state = "idle"
        self._window: tuple[float | None, float | None] = (None, None)
        # Panel title bar (matches the dock titles around the central area).
        self.title_label = QLabel("Image Viewer")
        self.title_label.setObjectName("viewer.title")
        self.title_label.setToolTip("Image Viewer — the source image is shown here; ROIs, processing previews and facial overlays are drawn on it")
        self.title_label.setStyleSheet(
            "background-color: palette(alternate-base); color: palette(window-text);"
            "padding: 5px 8px; font-weight: 600; border-bottom: 1px solid palette(mid);"
        )
        self.setObjectName("panel.image_viewer")
        self.setAccessibleName("Image Viewer")
        self.header = QLabel("No image selected")
        self.header.setWordWrap(True)  # long filenames wrap instead of forcing dock widths
        self.header.setStyleSheet("padding: 6px 10px; font-weight: 600;")
        self.canvas = ImageCanvas(self)
        from pecha.presentation.panels import PixelInspector

        self.panel_inspector = PixelInspector()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.title_label)
        layout.addWidget(self.header)
        layout.addWidget(self.canvas, 1)
        layout.addWidget(self.panel_inspector)
        self.canvas.pointer_moved.connect(self.pixel_info)
        self.canvas.pointer_moved.connect(self.panel_inspector.update_position)
        self.canvas.pixel_pinned.connect(self.panel_inspector.pin)
        self.canvas.pixel_pinned.connect(self._on_pin)
        self.canvas.zoom_changed.connect(self._on_zoom)
        self.canvas.roi_created.connect(self.roi_created)
        self.canvas.roi_selected.connect(self.roi_selected)
        self.canvas.roi_changed.connect(self.roi_changed)
        self.canvas.roi_delete_requested.connect(self.roi_delete_requested)
        self.canvas.roi_mode_exit_requested.connect(self.roi_mode_exit_requested)
        self.canvas.face_selected.connect(self.face_selected)
        self.coordinator.task_finished.connect(self._on_task_finished)
        self.coordinator.task_failed.connect(self._on_task_failed)
        self.coordinator.task_cancelled.connect(self._on_task_cancelled)

    # ------------------------------------------------------------------ loading
    def show_asset(self, asset: ImageAsset, path: Any) -> None:
        # Cancel any in-flight display load for the previous asset; its
        # completion (success or failure) must not clobber the new image.
        for stale_task_id in list(self._tasks):
            self.coordinator.cancel(stale_task_id)
        if asset.width and asset.height:
            self.canvas.set_expected_size(asset.width, asset.height)
        self._current_asset = asset
        self._state = "loading"
        self.state_changed.emit("loading")
        self.header.setText(
            f"{asset.filename}  ·  {asset.width} × {asset.height}  ·  {asset.dtype}  ·  Loading…"
        )
        cache_key = asset.checksum or str(path)
        cached = self.cache.get(cache_key)
        if cached is not None:
            source, color_model, has_alpha = cached
            qimage, windowed = to_qimage(source, color_model=color_model)
            self.canvas.set_image(
                qimage, source, color_model=color_model, has_alpha=has_alpha
            )
            self._set_ready(asset, windowed)
            return
        registry = self.registry
        color_model = asset.color_mode or "RGB"

        def job(token: Any, progress: Any) -> dict[str, Any]:
            progress(0.1, "Reading image")
            data = registry.read(path, cancel=token)
            token.raise_if_cancelled()
            progress(0.7, "Preparing display")
            qimage, windowed = to_qimage(data.array, color_model=data.color_model or color_model)
            return {
                "asset_id": asset.asset_id,
                "qimage": qimage,
                "array": data.array,
                "color_model": data.color_model or color_model,
                "has_alpha": data.has_alpha,
                "windowed": windowed,
                "warnings": data.warnings,
            }

        task_id = self.coordinator.submit(
            f"display.{asset.asset_id}",
            job,
            priority=INTERACTIVE,
            estimate_bytes=max(64 * 1024 * 1024, asset.width * asset.height * 12),
        )
        self._tasks[task_id] = asset.asset_id
        self._pending_key = cache_key

    def set_face_overlays(self, payload: dict[str, Any]) -> None:
        """Draw facial-analysis overlays (boxes/landmarks/mask) on the image."""
        self.canvas.set_face_overlays(payload or {})

    def show_array(self, array: np.ndarray, title: str = "Derived result") -> None:
        """Display a derived/preview array without changing the current asset (Phase 2)."""
        if array is None or getattr(array, "size", 0) == 0:
            return
        qimage, windowed = to_qimage(array)
        self.canvas.set_image(
            qimage, array,
            color_model="RGB", has_alpha=array.ndim == 3 and array.shape[2] >= 4,
        )
        self.header.setText(
            f"{title} · {array.shape[1]} × {array.shape[0]} · {array.dtype}"
            + (" · display window applied" if windowed else "")
        )
        self.state_changed.emit("ready")

    def clear(self) -> None:
        self._current_asset = None
        self._state = "idle"
        self.canvas.clear_image()
        self.header.setText("No image selected")
        self.state_changed.emit("idle")

    def current_asset_id(self) -> str | None:
        return self._current_asset.asset_id if self._current_asset else None

    def _on_task_finished(self, task_id: str, result: Any) -> None:
        asset_id = self._tasks.pop(task_id, None)
        if asset_id is None or not isinstance(result, dict):
            return
        if self._current_asset is None or self._current_asset.asset_id != asset_id:
            return
        key = getattr(self, "_pending_key", asset_id)
        self.cache.put(key, (result["array"], result["color_model"], result["has_alpha"]), result["array"].nbytes)
        self.canvas.set_image(
            result["qimage"],
            result["array"],
            color_model=result["color_model"],
            has_alpha=result["has_alpha"],
        )
        if self._current_asset is not None:
            self._set_ready(self._current_asset, bool(result.get("windowed")))

    def _on_task_cancelled(self, task_id: str) -> None:
        asset_id = self._tasks.pop(task_id, None)
        if asset_id is None:
            return
        if self._current_asset is not None and self._current_asset.asset_id == asset_id:
            self._state = "idle"
            self.state_changed.emit("idle")
            self.header.setText(f"{self._current_asset.filename}  ·  Cancelled")

    def _on_task_failed(self, task_id: str, detail: str) -> None:
        asset_id = self._tasks.pop(task_id, None)
        if asset_id is None:
            return
        # A stale load for a previous asset must not overwrite the current image.
        if self._current_asset is None or self._current_asset.asset_id != asset_id:
            log.warning("Stale display load failed for %s: %s", asset_id, detail.strip().splitlines()[-1] if detail.strip() else "")
            return
        self._state = "failed"
        self.state_changed.emit("failed")
        message = detail.strip().splitlines()[-1] if detail.strip() else "Failed to load image"
        self.header.setText(f"{self._current_asset.filename if self._current_asset else ''}  ·  Failed: {message}")
        log.error("Display load failed: %s", detail)

    def _set_ready(self, asset: ImageAsset, windowed: bool) -> None:
        self._state = "ready"
        self.state_changed.emit("ready")
        suffix = " · display window applied" if windowed else ""
        self.header.setText(
            f"{asset.filename}  ·  {asset.width} × {asset.height}  ·  "
            f"{asset.dtype}  ·  {asset.color_mode}{suffix}"
        )
        self.asset_loaded.emit(asset.asset_id)

    def _on_zoom(self, percent: float) -> None:
        if self._current_asset is not None:
            self.header.setText(
                f"{self._current_asset.filename}  ·  {self._current_asset.width} × "
                f"{self._current_asset.height}  ·  {percent:.0f}%"
            )
        self.zoom_changed.emit(percent)

    def _on_pin(self, x: int, y: int, values: Any) -> None:
        self.panel_inspector.pin(x, y, values)

    # -------------------------------------------------------------------- rois
    def set_roi_mode(self, enabled: bool) -> None:
        self.canvas.set_roi_mode(enabled)

    def set_rois(self, rois: list[RegionOfInterest]) -> None:
        self.canvas.set_rois(rois)

    def update_roi(self, roi: RegionOfInterest) -> None:
        self.canvas.update_roi(roi)

    def remove_roi(self, roi_id: str) -> None:
        self.canvas.remove_roi(roi_id)

    def select_roi(self, roi_id: str) -> None:
        self.canvas.select_roi(roi_id)

    def fit(self) -> None:
        self.canvas.fit()

    def actual_size(self) -> None:
        self.canvas.actual_size()

    def zoom_percent(self) -> float:
        return self.canvas.zoom_percent()
