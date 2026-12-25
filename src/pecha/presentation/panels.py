"""Information panels: overview, metadata, statistics, histograms and ROIs."""

from __future__ import annotations

import html
from typing import Any

import numpy as np

from pecha.domain.entities import ImageAsset, RegionOfInterest
from pecha.domain.value_objects import (
    ChannelStatistics,
    Histogram,
    HistogramResult,
    ImageMetadata,
    StatisticsResult,
)
from pecha.presentation.qt import (
    QAbstractItemView,
    QBrush,
    QCheckBox,
    QColor,
    QComboBox,
    QFont,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPainter,
    QPainterPath,
    QPen,
    QPointF,
    QPushButton,
    QRectF,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    Qt,
    QVBoxLayout,
    QWidget,
    Signal,
)

CHANNEL_COLORS = {
    "R": "#ff6b5e",
    "G": "#3fb950",
    "B": "#4c9aff",
    "Alpha": "#a371f7",
    "Gray": "#d7d0c3",
    "Luminance": "#e0a94a",
    "C": "#4cd0d0",
    "M": "#d05cc8",
    "Y": "#d0c04c",
    "K": "#9aa3ad",
}


def _fmt(value: Any, digits: int = 6) -> str:
    if value is None:
        return "Not available"
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        if not np.isfinite(value):
            return "NaN" if np.isnan(value) else ("Inf" if value > 0 else "-Inf")
        if value == int(value) and abs(value) < 1e15:
            return f"{value:,.0f}" if abs(value) < 1e6 else repr(value)
        return f"{value:.{digits}g}"
    text = str(value)
    return text if text else "Not available"


def _readonly_table() -> QTableWidget:
    table = QTableWidget()
    # Compact default sections keep the panel minimum width near the
    # Information dock's 300px floor instead of ~380px of empty columns.
    table.horizontalHeader().setDefaultSectionSize(84)
    table.verticalHeader().setDefaultSectionSize(24)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    table.setAlternatingRowColors(True)
    table.verticalHeader().setVisible(False)
    table.setShowGrid(False)
    table.horizontalHeader().setStretchLastSection(True)
    return table


class OverviewPanel(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.title = QLabel("No image selected")
        self.title.setStyleSheet("font-size: 16px; font-weight: 600;")
        self.title.setWordWrap(True)
        self.body = QLabel("")
        self.body.setWordWrap(True)
        self.body.setTextFormat(Qt.TextFormat.RichText)
        self.body.setMinimumWidth(0)
        self.body.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.warnings = QLabel("")
        self.warnings.setWordWrap(True)
        self.warnings.setStyleSheet("color: #e0a94a;")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        # Long overviews (SHA-256 wraps to multiple lines) scroll instead of
        # being clipped when the Information dock is short.
        from pecha.presentation.qt import QScrollArea

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.body)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        layout.addWidget(self.title)
        layout.addWidget(scroll, 1)
        layout.addWidget(self.warnings)

    def set_asset(self, asset: ImageAsset | None) -> None:
        if asset is None:
            self.title.setText("No image selected")
            self.body.setText("Import or select an image in the browser.")
            self.warnings.setText("")
            return
        self.title.setText(asset.filename)
        rows = [
            ("Image ID", asset.asset_id),
            ("Format", asset.format),
            ("Dimensions", f"{asset.width} × {asset.height} px"),
            ("Megapixels", f"{(asset.width * asset.height) / 1_000_000:.2f} MP"),
            ("Color mode", asset.color_mode),
            ("Bit depth", f"{asset.source_bit_depth}-bit"),
            ("Channels", str(asset.channels)),
            ("Transparency", "Yes" if asset.has_alpha else "No"),
            ("ICC profile", "Present (not applied)" if asset.icc_present else "Not available"),
            ("Storage", "Copy in project" if asset.storage_mode == "copy" else "Linked source"),
            ("Size", _human_size(asset.file_size)),
            ("SHA-256", asset.checksum or "—"),
            ("Imported", asset.imported_at),
            ("Status", asset.status.replace("_", " ").title()),
        ]
        def _value_html(value: object) -> str:
            text = html.escape(str(value))
            if len(text) > 40:
                # Group long unbroken values (SHA-256: ...) with spaces so the
                # label wraps inside the dock instead of overflowing its edge.
                head, _, tail = text.partition(":")
                prefix = head + ": " if tail else ""
                text = prefix + " ".join(tail[i:i + 8] for i in range(0, len(tail), 8))
            return text

        html_rows = "".join(
            f"<tr><td style='color:#8a939d;padding:2px 12px 2px 0'>{html.escape(label)}</td>"
            f"<td style='padding:2px 0'>{_value_html(value)}</td></tr>"
            for label, value in rows
        )
        self.body.setText(f"<table cellspacing='0'>{html_rows}</table>")
        if asset.warnings:
            self.warnings.setText("Warnings: " + "; ".join(asset.warnings))
        else:
            self.warnings.setText("")


class MetadataPanel(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.summary = QLabel("No metadata loaded")
        self.summary.setWordWrap(True)
        self.summary.setStyleSheet("padding: 4px; color: #8a939d;")
        self.table = _readonly_table()
        self.table.setColumnCount(3)
        self.table.setHorizontalHeaderLabels(["Group", "Field", "Value"])
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.copy_button = QPushButton("Copy metadata")
        self.copy_button.clicked.connect(self.copy_to_clipboard)
        self.copy_button.setEnabled(False)
        top = QHBoxLayout()
        top.setContentsMargins(6, 6, 6, 6)
        top.setSpacing(6)
        top.addWidget(self.summary, 1)
        top.addWidget(self.copy_button)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)
        layout.addLayout(top)
        layout.addWidget(self.table, 1)
        self._metadata: ImageMetadata | None = None

    def set_metadata(self, metadata: ImageMetadata | None) -> None:
        self._metadata = metadata
        self.table.setRowCount(0)
        self.copy_button.setEnabled(metadata is not None)
        if metadata is None:
            self.summary.setText("No metadata loaded")
            return
        self.summary.setText(
            f"{metadata.format} · {_human_size(metadata.file_size)} · "
            f"{metadata.bit_depth}-bit {metadata.color_mode}"
        )
        rows: list[tuple[str, str, str]] = [
            ("File", "Format", metadata.format or "Not available"),
            ("File", "Size", _human_size(metadata.file_size)),
            ("Image", "Dimensions", f"{metadata.width} × {metadata.height}"),
            ("Image", "Color mode", metadata.color_mode),
            ("Image", "Bit depth", str(metadata.bit_depth)),
            ("Image", "Channels", str(metadata.channels)),
            ("Image", "Transparency", "Yes" if metadata.has_alpha else "No"),
            (
                "ICC",
                "Profile",
                (metadata.icc_description or "Present") + " (not applied)"
                if metadata.icc_present
                else "Not available",
            ),
        ]
        for group, tags in metadata.exif.items():
            for key, value in tags.items():
                rows.append((group, key, value))
        for key, value in metadata.raw.items():
            rows.append(("Raw", key, value))
        for warning in metadata.warnings:
            rows.append(("Warning", "Metadata", warning))
        self.table.setRowCount(len(rows))
        for row, (group, key, value) in enumerate(rows):
            for column, text in enumerate((group, key, value)):
                item = QTableWidgetItem(text)
                item.setToolTip(text)
                if column == 0:
                    item.setForeground(QColor("#8a939d"))
                self.table.setItem(row, column, item)
        self.table.resizeRowsToContents()

    def copy_to_clipboard(self) -> None:
        if self._metadata is None:
            return
        from pecha.presentation.qt import QApplication

        lines = []
        for group, tags in self._metadata.exif.items():
            for key, value in tags.items():
                lines.append(f"{group}.{key}: {value}")
        for key, value in self._metadata.raw.items():
            lines.append(f"Raw.{key}: {value}")
        lines.append(f"Format: {self._metadata.format}")
        lines.append(f"Dimensions: {self._metadata.width}x{self._metadata.height}")
        QApplication.clipboard().setText("\n".join(lines))


class StatisticsPanel(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.header = QLabel("No statistics computed")
        self.header.setWordWrap(True)
        self.header.setStyleSheet("padding: 4px; color: #8a939d;")
        self._result: StatisticsResult | None = None
        self._stale = False
        self.table = _readonly_table()
        self.conventions = QLabel(
            "Standard deviation is the population value (ddof = 0). "
            "NaN and Inf are excluded and counted separately."
        )
        self.conventions.setWordWrap(True)
        self.conventions.setStyleSheet("color: #8a939d; padding: 4px;")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)
        layout.addWidget(self.header)
        layout.addWidget(self.table, 1)
        layout.addWidget(self.conventions)

    def set_statistics(self, stats: StatisticsResult | None, stale: bool = False) -> None:
        self._result = stats
        self._stale = stale
        self.table.setRowCount(0)
        if stats is None:
            self.header.setText("No statistics computed for this image")
            return
        channels: list[ChannelStatistics] = list(stats.channels)
        if stats.luminance is not None:
            channels.append(stats.luminance)
        metrics = [
            ("Minimum", "minimum", True),
            ("Maximum", "maximum", True),
            ("Mean", "mean", False),
            ("Median", "median", False),
            ("Std. deviation", "stddev", False),
            ("Count", "count", True),
            ("NaN count", "nan_count", True),
            ("Inf count", "inf_count", True),
        ]
        self.table.setColumnCount(1 + len(channels))
        self.table.setHorizontalHeaderLabels(
            ["Metric"] + [channel.name for channel in channels]
        )
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        for index in range(1, len(channels) + 1):
            header.setSectionResizeMode(index, QHeaderView.ResizeMode.Stretch)
        self.table.setRowCount(len(metrics))
        for row, (label, attribute, integer) in enumerate(metrics):
            name_item = QTableWidgetItem(label)
            name_item.setForeground(QColor("#8a939d"))
            self.table.setItem(row, 0, name_item)
            for column, channel in enumerate(channels, start=1):
                value = getattr(channel, attribute, None)
                if attribute in {"minimum", "maximum", "median"} and isinstance(value, float):
                    integer = integer and bool(getattr(channel, "approximate_median", False))
                text = _fmt(value) if value is not None else "—"
                item = QTableWidgetItem(text)
                item.setTextAlignment(
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                )
                if isinstance(value, float) and not np.isfinite(value):
                    item.setForeground(QColor("#ff6b5e"))
                self.table.setItem(row, column, item)
        note = f"{stats.width} × {stats.height} px · {stats.pixel_count:,} samples"
        if stale:
            note += " · STALE (source changed)"
        self.header.setText(note)
        self.header.setStyleSheet(
            "padding: 4px; color: %s;" % ("#e0a94a" if stale else "#8a939d")
        )
        self.table.resizeRowsToContents()


class HistogramView(QWidget):
    """QPainter histogram with log axis and optional cursor readout."""

    cursor_info = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(120)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.histograms: list[Histogram] = []
        self.visible: list[bool] = []
        self.log_scale = False
        self.selected_channel = 0
        self._cursor_x: float | None = None
        self.setMouseTracking(True)

    def set_histograms(self, result: HistogramResult | None) -> None:
        self.histograms = []
        if result is not None:
            self.histograms = list(result.channels)
            if result.luminance is not None:
                self.histograms.append(result.luminance)
        self.visible = [True] * len(self.histograms)
        self.selected_channel = 0
        self.update()

    def set_channel_visible(self, index: int, visible: bool) -> None:
        if 0 <= index < len(self.visible):
            self.visible[index] = visible
            self.update()

    def set_log_scale(self, enabled: bool) -> None:
        self.log_scale = enabled
        self.update()

    def mouseMoveEvent(self, event: Any) -> None:
        self._cursor_x = event.position().x()
        self._emit_cursor()
        self.update()

    def leaveEvent(self, event: Any) -> None:
        self._cursor_x = None
        self.cursor_info.emit("")
        self.update()

    def _emit_cursor(self) -> None:
        if self._cursor_x is None or not self.histograms:
            return
        margin = 12.0
        width = max(1.0, self.width() - 2 * margin)
        fraction = min(1.0, max(0.0, (self._cursor_x - margin) / width))
        histogram = self.histograms[self.selected_channel]
        bins = histogram.bins
        index = min(bins - 1, int(fraction * bins))
        start = histogram.bin_min + index * histogram.bin_width
        end = start + histogram.bin_width
        count = int(histogram.counts[index])
        total = int(histogram.counts.sum()) or 1
        cumulative = float(histogram.counts[: index + 1].sum()) / total * 100.0
        self.cursor_info.emit(
            f"{histogram.name} bin [{_fmt(start)} – {_fmt(end)}): "
            f"{count:,} px · cumulative {cumulative:.2f}%"
        )

    def paintEvent(self, event: Any) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor("#1b2027"))
        margin_left, margin_right, margin_top, margin_bottom = 12, 12, 12, 24
        width = max(1, self.width() - margin_left - margin_right)
        height = max(1, self.height() - margin_top - margin_bottom)
        plot = QRectF(margin_left, margin_top, width, height)
        painter.setPen(QPen(QColor("#2d343d"), 1))
        for fraction in (0.0, 0.25, 0.5, 0.75, 1.0):
            y = plot.bottom() - fraction * plot.height()
            painter.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
        if not self.histograms:
            painter.setPen(QColor("#7d8792"))
            painter.drawText(plot, Qt.AlignmentFlag.AlignCenter, "No histogram computed")
            painter.end()
            return
        peak = 1
        for histogram in self.histograms:
            counts = histogram.counts
            peak = max(peak, int(counts.max()) if counts.size else 0)
        for index, histogram in enumerate(self.histograms):
            if not self.visible[index] and index != self.selected_channel:
                continue
            color = QColor(CHANNEL_COLORS.get(histogram.name, "#9aa3ad"))
            alpha = 230 if index == self.selected_channel or len(self.histograms) == 1 else 90
            color.setAlpha(alpha)
            counts = histogram.counts.astype(np.float64)
            if counts.size == 0:
                continue
            if self.log_scale:
                values = np.log1p(counts) / np.log1p(peak)
            else:
                values = counts / peak
            path = QPainterPath()
            path.moveTo(plot.left(), plot.bottom())
            for bin_index, value in enumerate(values):
                x = plot.left() + (bin_index / max(1, counts.size - 1)) * plot.width()
                y = plot.bottom() - float(value) * plot.height()
                path.lineTo(x, y)
            path.lineTo(plot.right(), plot.bottom())
            path.closeSubpath()
            painter.setPen(QPen(color, 1.2))
            fill = QColor(color)
            fill.setAlpha(40 if index != self.selected_channel else 70)
            painter.setBrush(QBrush(fill))
            painter.drawPath(path)
        painter.setPen(QColor("#7d8792"))
        font = QFont("Noto Sans", 8)
        painter.setFont(font)
        histogram = self.histograms[self.selected_channel]
        painter.drawText(
            QRectF(plot.left(), plot.bottom() + 4, plot.width(), 18),
            Qt.AlignmentFlag.AlignLeft,
            _fmt(histogram.bin_min),
        )
        painter.drawText(
            QRectF(plot.left(), plot.bottom() + 4, plot.width(), 18),
            Qt.AlignmentFlag.AlignRight,
            _fmt(histogram.bin_min + histogram.bins * histogram.bin_width),
        )
        if self._cursor_x is not None:
            painter.setPen(QPen(QColor("#ffffff77"), 1, Qt.PenStyle.DashLine))
            painter.drawLine(
                QPointF(self._cursor_x, plot.top()),
                QPointF(self._cursor_x, plot.bottom()),
            )
        painter.end()


class HistogramPanel(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.view = HistogramView()
        self.info = QLabel("")
        self.info.setStyleSheet("color: #8a939d; padding: 2px 6px;")
        self.log_check = QCheckBox("Log scale")
        self.log_check.toggled.connect(self.view.set_log_scale)
        self.controls = QHBoxLayout()
        self.controls.addWidget(self.log_check)
        self.controls.addStretch(1)
        self.channel_box = QComboBox()
        self.channel_box.setMinimumWidth(130)
        self.channel_box.currentIndexChanged.connect(self._on_channel)
        self.controls.addWidget(self.channel_box)
        self._result: HistogramResult | None = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)
        layout.addLayout(self.controls)
        layout.addWidget(self.view, 1)
        layout.addWidget(self.info)
        self.view.cursor_info.connect(self.info.setText)

    def set_histograms(self, result: HistogramResult | None) -> None:
        self._result = result
        self.channel_box.blockSignals(True)
        self.channel_box.clear()
        if result is not None:
            for histogram in result.channels:
                self.channel_box.addItem(histogram.name)
            if result.luminance is not None:
                self.channel_box.addItem("Luminance")
        self.channel_box.blockSignals(False)
        self.view.set_histograms(result)
        self.info.setText("" if result is not None else "No histogram computed")

    def _on_channel(self, index: int) -> None:
        if index < 0:
            return
        self.view.selected_channel = index
        self.view.update()


class RoiPanel(QWidget):
    roi_selected = Signal(str)
    roi_delete_requested = Signal(str)
    roi_rename_requested = Signal(str, str)
    roi_new_requested = Signal()
    roi_measure_requested = Signal(str)
    roi_geometry_changed = Signal(str, int, int, int, int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.list = QTableWidget(0, 5)
        self.list.setHorizontalHeaderLabels(["Name", "X", "Y", "W", "H"])
        self.list.setEditTriggers(QAbstractItemView.EditTrigger.DoubleClicked)
        self.list.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.list.horizontalHeader().setDefaultSectionSize(52)
        self.list.verticalHeader().setDefaultSectionSize(24)
        self.list.verticalHeader().setVisible(False)
        header = self.list.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for index in range(1, 5):
            header.setSectionResizeMode(index, QHeaderView.ResizeMode.ResizeToContents)
        self.list.itemSelectionChanged.connect(self._on_selection)
        self.list.itemSelectionChanged.connect(lambda: self._update_buttons())
        self.list.itemChanged.connect(self._on_item_changed)
        self.measure_table = _readonly_table()
        self.new_button = QPushButton("New")
        self.measure_button = QPushButton("Measure")
        self.rename_button = QPushButton("Rename…")
        self.delete_button = QPushButton("Delete")
        self.new_button.clicked.connect(self.roi_new_requested.emit)
        self.measure_button.clicked.connect(self._measure)
        self.rename_button.clicked.connect(self._rename)
        self.delete_button.clicked.connect(self._delete)
        self.measure_button.setEnabled(False)
        self.rename_button.setEnabled(False)
        self.delete_button.setEnabled(False)
        buttons = QHBoxLayout()
        for button in (self.new_button, self.measure_button, self.rename_button, self.delete_button):
            buttons.addWidget(button)
        self.new_button.setToolTip("New ROI (draw a rectangle on the image)")
        self.measure_button.setToolTip("Measure the selected ROI")
        self.rename_button.setToolTip("Rename the selected ROI")
        self.delete_button.setToolTip("Delete the selected ROI")
        buttons.setContentsMargins(0, 0, 0, 0)
        buttons.setSpacing(6)
        for _b in (self.new_button, self.measure_button, self.rename_button, self.delete_button):
            _b.setStyleSheet("padding: 4px 6px;")  # compact: four buttons share 300px
        top = QVBoxLayout()
        top.setContentsMargins(6, 6, 6, 6)
        top.setSpacing(6)
        top.addWidget(self.list, 1)
        top.addLayout(buttons)
        self.container = QWidget()
        self.container.setLayout(top)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)
        layout.addWidget(self.container, 1)
        layout.addWidget(QLabel("ROI measurements"))
        layout.addWidget(self.measure_table, 1)
        self._rois: list[RegionOfInterest] = []
        self._updating = False

    def set_rois(self, rois: list[RegionOfInterest]) -> None:
        self._rois = rois
        self._updating = True
        self.list.setRowCount(len(rois))
        for row, roi in enumerate(rois):
            values = [roi.name, str(roi.x), str(roi.y), str(roi.width), str(roi.height)]
            for column, text in enumerate(values):
                item = QTableWidgetItem(text)
                item.setData(Qt.ItemDataRole.UserRole, roi.roi_id)
                if column >= 1:
                    item.setTextAlignment(
                        Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                    )
                self.list.setItem(row, column, item)
        self._updating = False
        self._update_buttons()
        self.new_button.setEnabled(True)

    def _update_buttons(self) -> None:
        # Measure/Rename/Delete act on the selection; keep them disabled until
        # an ROI row is actually selected (no silent no-ops).
        has_selection = self.selected_roi_id() is not None
        self.measure_button.setEnabled(has_selection)
        self.rename_button.setEnabled(has_selection)
        self.delete_button.setEnabled(has_selection)

    def _on_item_changed(self, item: QTableWidgetItem) -> None:
        if self._updating or item.column() == 0:
            return
        roi_id = item.data(Qt.ItemDataRole.UserRole)
        row = item.row()
        try:
            values = [int(self.list.item(row, column).text()) for column in range(1, 5)]
        except (AttributeError, ValueError):
            self.set_rois(self._rois)
            return
        x, y, width, height = values
        if width < 1 or height < 1 or x < 0 or y < 0:
            self.set_rois(self._rois)
            return
        self.roi_geometry_changed.emit(str(roi_id), x, y, width, height)

    def selected_roi_id(self) -> str | None:
        items = self.list.selectedItems()
        if not items:
            return None
        return items[0].data(Qt.ItemDataRole.UserRole)

    def select_roi(self, roi_id: str) -> None:
        for row in range(self.list.rowCount()):
            item = self.list.item(row, 0)
            if item is not None and item.data(Qt.ItemDataRole.UserRole) == roi_id:
                self.list.selectRow(row)
                return

    def set_measurement(self, stats: StatisticsResult | None) -> None:
        self.measure_table.setRowCount(0)
        if stats is None:
            return
        channels = list(stats.channels)
        if stats.luminance is not None:
            channels.append(stats.luminance)
        rows = [
            ("Pixel count", lambda c: _fmt(c.count)),
            ("Minimum", lambda c: _fmt(c.minimum)),
            ("Maximum", lambda c: _fmt(c.maximum)),
            ("Mean", lambda c: _fmt(c.mean)),
            ("Median", lambda c: _fmt(c.median)),
            ("Std. deviation", lambda c: _fmt(c.stddev)),
        ]
        self.measure_table.setColumnCount(1 + len(channels))
        self.measure_table.setHorizontalHeaderLabels(["Metric"] + [c.name for c in channels])
        self.measure_table.setRowCount(len(rows))
        for row, (label, getter) in enumerate(rows):
            name_item = QTableWidgetItem(label)
            name_item.setForeground(QColor("#8a939d"))
            self.measure_table.setItem(row, 0, name_item)
            for column, channel in enumerate(channels, start=1):
                self.measure_table.setItem(row, column, QTableWidgetItem(getter(channel)))
        self.measure_table.resizeRowsToContents()

    def _on_selection(self) -> None:
        roi_id = self.selected_roi_id()
        if roi_id:
            self.roi_selected.emit(roi_id)

    def _measure(self) -> None:
        roi_id = self.selected_roi_id()
        if roi_id:
            self.roi_measure_requested.emit(roi_id)

    def _rename(self) -> None:
        roi_id = self.selected_roi_id()
        if not roi_id:
            return
        from pecha.presentation.qt import QInputDialog

        name, ok = QInputDialog.getText(self, "Rename ROI", "Name:")
        if ok and name.strip():
            self.roi_rename_requested.emit(roi_id, name.strip()[:128])

    def _delete(self) -> None:
        roi_id = self.selected_roi_id()
        if roi_id:
            self.roi_delete_requested.emit(roi_id)


class PixelInspector(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.position = QLabel("X: —   Y: —")
        self.values = QLabel("—")
        self.intensity = QLabel("Intensity: —")
        self.pinned = QLabel("")
        for label in (self.position, self.values, self.intensity, self.pinned):
            label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            label.setWordWrap(True)
        self.pinned.setStyleSheet("color: #e0a94a;")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.addWidget(self.position)
        layout.addWidget(self.values)
        layout.addWidget(self.intensity)
        layout.addWidget(self.pinned)
        self._pin: tuple[int, int, Any] | None = None

    def update_position(self, x: int, y: int, values: Any, intensity: Any) -> None:
        if self._pin is not None:
            return
        self._render(x, y, values, intensity)

    def pin(self, x: int, y: int, values: Any) -> None:
        self._pin = (x, y, values)
        self.pinned.setText(f"Pinned at ({x}, {y}) — click to move")
        self._render(x, y, values, None)

    def unpin(self) -> None:
        self._pin = None
        self.pinned.setText("")

    def _render(self, x: int, y: int, values: Any, intensity: Any) -> None:
        if x < 0 or values is None:
            self.position.setText("X: —   Y: — outside image")
            self.values.setText("—")
            self.intensity.setText("Intensity: —")
            return
        self.position.setText(f"X: {x}   Y: {y}")
        if isinstance(values, (tuple, list)):
            names = ["R", "G", "B", "A"] if len(values) == 4 else ["Gray", "Alpha"]
            if len(values) == 1:
                names = ["Gray"]
            elif len(values) == 3:
                names = ["R", "G", "B"]
            text = "   ".join(f"{name}: {value}" for name, value in zip(names, values))
        else:
            text = str(values)
        self.values.setText(text)
        self.intensity.setText(
            "Intensity: —" if intensity is None else f"Intensity: {_fmt(intensity)}"
        )


class InfoTabs(QTabWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.overview = OverviewPanel()
        self.metadata = MetadataPanel()
        self.statistics = StatisticsPanel()
        self.histograms = HistogramPanel()
        self.rois = RoiPanel()
        self.addTab(self.overview, "Overview")
        self.addTab(self.metadata, "Meta")
        self.addTab(self.statistics, "Stats")
        self.addTab(self.histograms, "Histogram")
        self.addTab(self.rois, "ROI")
        for _i, _tip in enumerate(("Overview", "Metadata", "Statistics", "Histograms", "ROI measurements")):  # full names in tooltips
            self.setTabToolTip(_i, _tip)

    def reset(self) -> None:
        self.overview.set_asset(None)
        self.metadata.set_metadata(None)
        self.statistics.set_statistics(None)
        self.histograms.set_histograms(None)
        self.rois.set_rois([])


def _human_size(value: int) -> str:
    size = float(value or 0)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if size < 1024 or unit == "GiB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GiB"
