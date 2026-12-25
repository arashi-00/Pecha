"""Image browser: lazy thumbnails, filter, status and multi-selection (FR-004)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from pecha.application.import_service import ImportService
from pecha.domain.entities import ImageAsset
from pecha.presentation.qt import (
    QAbstractItemView,
    QColor,
    QComboBox,
    QHBoxLayout,
    QIcon,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPainter,
    QPixmap,
    QSize,
    Qt,
    QVBoxLayout,
    QWidget,
    Signal,
)

log = logging.getLogger("pecha.presentation.browser")

STATUS_COLORS = {
    "pending": "#8a939d",
    "importing": "#4c9aff",
    "ready": "#3fb950",
    "failed": "#ff6b5e",
    "missing": "#b45309",
    "modified": "#e0a94a",
    "analysis_stale": "#a371f7",
}

STATUS_LABELS = {
    "pending": "Pending",
    "importing": "Importing",
    "ready": "Ready",
    "failed": "Failed",
    "missing": "Missing",
    "modified": "Modified externally",
    "analysis_stale": "Analysis stale",
}


def _dot(color: str, size: int = 10) -> QIcon:
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setBrush(QColor(color))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.drawEllipse(1, 1, size - 2, size - 2)
    painter.end()
    return QIcon(pixmap)


def _placeholder(size: int) -> QIcon:
    pixmap = QPixmap(size, size)
    pixmap.fill(QColor("#252b33"))
    painter = QPainter(pixmap)
    painter.setPen(QColor("#59636e"))
    painter.drawRect(0, 0, size - 1, size - 1)
    painter.drawText(pixmap.rect(), Qt.AlignmentFlag.AlignCenter, "…")
    painter.end()
    return QIcon(pixmap)


class AssetBrowser(QWidget):
    asset_selected = Signal(object)  # ImageAsset
    asset_activated = Signal(object)  # double-clicked ImageAsset (§13.1)
    selection_changed = Signal(list)  # list[ImageAsset]
    remove_requested = Signal(list)
    import_requested = Signal()
    clear_requested = Signal()
    status_message = Signal(str)

    def __init__(
        self,
        import_service: ImportService,
        parent: QWidget | None = None,
        thumbnail_size: int = 128,
    ) -> None:
        super().__init__(parent)
        self.import_service = import_service
        self._items: dict[str, QListWidgetItem] = {}
        self._assets: dict[str, ImageAsset] = {}
        self._thumbnail_size = thumbnail_size
        self._pending: set[str] = set()

        self.filter_edit = QLineEdit()
        self.filter_edit.setPlaceholderText("Filter by filename…")
        self.filter_edit.setToolTip("Filter the image list by filename")
        self.filter_edit.setClearButtonEnabled(True)
        self.status_combo = QComboBox()
        self.status_combo.addItem("All statuses", "")
        for key, label in STATUS_LABELS.items():
            self.status_combo.addItem(label, key)
        self.format_combo = QComboBox()
        self.format_combo.addItem("All formats", "")
        self.sort_combo = QComboBox()
        self.sort_combo.addItems(["Sort: Name", "Sort: Imported", "Sort: Size"])
        for combo in (self.status_combo, self.format_combo, self.sort_combo):
            combo.setMaximumWidth(150)
        self.status_combo.setToolTip("Filter by asset status")
        self.format_combo.setToolTip("Filter by image format")
        self.sort_combo.setToolTip("Sort the image list")

        top = QHBoxLayout()
        top.setContentsMargins(6, 6, 6, 3)
        top.addWidget(self.filter_edit, 1)
        top.addWidget(self.status_combo)
        filters = QHBoxLayout()
        filters.setContentsMargins(6, 0, 6, 3)
        filters.addWidget(self.format_combo, 1)
        filters.addWidget(self.sort_combo, 1)

        self.list = QListWidget()
        self.list.setViewMode(QListWidget.ViewMode.IconMode)
        self.list.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.list.setMovement(QListWidget.Movement.Static)
        self.list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.list.setUniformItemSizes(True)
        self.list.setWordWrap(True)
        self.list.setSpacing(4)
        # Icon-mode size hint (one thumbnail row ≈ 174px) must not force the
        # Library dock taller than the space above the bottom docks on small
        # windows; the list scrolls instead.
        self.list.setMinimumHeight(40)
        self.list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.apply_thumbnail_size(thumbnail_size)

        self.summary = QLabel("No images")
        self.summary.setStyleSheet("padding: 3px 8px; color: #8a939d;")
        self.summary.setWordWrap(True)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addLayout(top)
        layout.addLayout(filters)
        layout.addWidget(self.list, 1)
        layout.addWidget(self.summary)

        self.filter_edit.textChanged.connect(self._apply_filter)
        self.status_combo.currentIndexChanged.connect(self._apply_filter)
        self.format_combo.currentIndexChanged.connect(self._apply_filter)
        self.sort_combo.currentIndexChanged.connect(self._resort)
        self.list.itemSelectionChanged.connect(self._on_selection_changed)
        self.list.currentItemChanged.connect(self._on_current_changed)
        self.list.itemDoubleClicked.connect(self._on_item_double_clicked)
        self.list.customContextMenuRequested.connect(self._context_menu)
        self.list.verticalScrollBar().valueChanged.connect(self._request_visible_thumbnails)
        import_service.thumbnail_ready.connect(self._on_thumbnail_ready)

    # ------------------------------------------------------------------ content
    def set_thumbnail_size(self, size: int) -> None:
        self.apply_thumbnail_size(size)
        for item in self._items.values():
            item.setSizeHint(QSize(size + 18, size + 42))

    def apply_thumbnail_size(self, size: int) -> None:
        self._thumbnail_size = max(64, min(256, size))
        self.list.setIconSize(QSize(self._thumbnail_size, self._thumbnail_size))
        self.list.setGridSize(
            QSize(self._thumbnail_size + 24, self._thumbnail_size + 46)
        )

    def add_asset(self, asset: ImageAsset) -> None:
        if asset.asset_id in self._items:
            self.update_asset(asset)
            return
        self._assets[asset.asset_id] = asset
        item = QListWidgetItem()
        item.setData(Qt.ItemDataRole.UserRole, asset.asset_id)
        item.setText(asset.filename)
        item.setIcon(_placeholder(self._thumbnail_size))
        item.setToolTip(self._tooltip(asset))
        item.setTextAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop)
        item.setSizeHint(QSize(self._thumbnail_size + 18, self._thumbnail_size + 42))
        self._items[asset.asset_id] = item
        self.list.addItem(item)
        self._add_format(asset.format)
        self._update_item_decorations(item, asset)
        self._update_summary()
        self._request_thumbnail(asset.asset_id)
        self._apply_filter()

    def remove_asset(self, asset_id: str) -> None:
        item = self._items.pop(asset_id, None)
        self._assets.pop(asset_id, None)
        self._pending.discard(asset_id)
        if item is not None:
            row = self.list.row(item)
            self.list.takeItem(row)
        self._update_summary()

    def clear(self) -> None:
        self.list.clear()
        self._items.clear()
        self._assets.clear()
        self._pending.clear()
        self._update_summary()

    def set_assets(self, assets: list[ImageAsset]) -> None:
        self.clear()
        for asset in assets:
            self.add_asset(asset)
        self._resort()

    def update_asset(self, asset: ImageAsset) -> None:
        self._assets[asset.asset_id] = asset
        item = self._items.get(asset.asset_id)
        if item is None:
            self.add_asset(asset)
            return
        item.setText(asset.filename)
        item.setToolTip(self._tooltip(asset))
        self._update_item_decorations(item, asset)
        self._apply_filter()

    def selected_assets(self) -> list[ImageAsset]:
        return [
            self._assets[item.data(Qt.ItemDataRole.UserRole)]
            for item in self.list.selectedItems()
            if item.data(Qt.ItemDataRole.UserRole) in self._assets
        ]

    def current_asset(self) -> ImageAsset | None:
        item = self.list.currentItem()
        if item is None:
            return None
        return self._assets.get(item.data(Qt.ItemDataRole.UserRole))

    def select_asset(self, asset_id: str) -> None:
        item = self._items.get(asset_id)
        if item is not None:
            self.list.setCurrentItem(item)

    def count(self) -> int:
        return len(self._items)

    # ------------------------------------------------------------------- filter
    def _add_format(self, fmt: str) -> None:
        if fmt and self.format_combo.findText(fmt) < 0:
            self.format_combo.addItem(fmt)

    def _update_item_decorations(self, item: QListWidgetItem, asset: ImageAsset) -> None:
        status = asset.status or "pending"
        color = STATUS_COLORS.get(status, "#8a939d")
        item.setForeground(QColor(color))
        if status != "ready":
            item.setData(Qt.ItemDataRole.UserRole + 1, color)

    def _tooltip(self, asset: ImageAsset) -> str:
        parts = [
            asset.filename,
            f"{asset.width} × {asset.height} · {asset.dtype} · {asset.color_mode}",
            f"{asset.format or 'Unknown'} · {_human_size(asset.file_size)}",
            f"Status: {STATUS_LABELS.get(asset.status, asset.status)}",
        ]
        if asset.warnings:
            parts.append("Warnings: " + "; ".join(asset.warnings[:4]))
        return "\n".join(parts)

    def _apply_filter(self, *_: Any) -> None:
        text = self.filter_edit.text().strip().casefold()
        status = self.status_combo.currentData() or ""
        fmt = self.format_combo.currentData() or self.format_combo.currentText()
        if self.format_combo.currentIndex() == 0:
            fmt = ""
        visible = 0
        for asset_id, item in self._items.items():
            asset = self._assets[asset_id]
            match = True
            if text and text not in asset.filename.casefold():
                match = False
            if status and asset.status != status:
                match = False
            if fmt and fmt != "All formats" and asset.format.upper() != str(fmt).upper():
                match = False
            item.setHidden(not match)
            if match:
                visible += 1
        if visible == 0:
            self.summary.setText("No images match the filter")
        else:
            self.summary.setText(
                f"{visible} of {len(self._items)} image(s)"
                + ("" if visible == len(self._items) else " shown")
            )
        self._request_visible_thumbnails()

    def _resort(self) -> None:
        mode = self.sort_combo.currentIndex()
        items = list(self._items.values())

        def key(item: QListWidgetItem) -> Any:
            asset = self._assets.get(item.data(Qt.ItemDataRole.UserRole))
            if asset is None:
                return ("", 0)
            if mode == 1:
                return (asset.imported_at, asset.filename.casefold())
            if mode == 2:
                return (asset.file_size, asset.filename.casefold())
            return (asset.filename.casefold(), asset.asset_id)

        items.sort(key=key)
        self.list.setSortingEnabled(False)
        for item in items:
            self.list.takeItem(self.list.row(item))
        for item in items:
            self.list.addItem(item)
        self._apply_filter()

    # --------------------------------------------------------------- selection
    def _on_selection_changed(self) -> None:
        self.selection_changed.emit(self.selected_assets())

    def _on_current_changed(
        self, current: QListWidgetItem | None, previous: QListWidgetItem | None
    ) -> None:
        if current is None:
            return
        asset = self._assets.get(current.data(Qt.ItemDataRole.UserRole))
        if asset is not None:
            self.asset_selected.emit(asset)
            self._request_thumbnail(asset.asset_id)

    def _on_item_double_clicked(self, item: QListWidgetItem) -> None:
        asset = self._assets.get(item.data(Qt.ItemDataRole.UserRole))
        if asset is not None:
            self.asset_activated.emit(asset)

    # -------------------------------------------------------------- thumbnails
    def _request_thumbnail(self, asset_id: str) -> None:
        asset = self._assets.get(asset_id)
        if asset is None or asset_id in self._pending:
            return
        self._pending.add(asset_id)
        self.import_service.request_thumbnail(asset)

    def _request_visible_thumbnails(self, *_: Any) -> None:
        viewport = self.list.viewport().rect()
        for item in self._items.values():
            if item.isHidden():
                continue
            rect = self.list.visualItemRect(item)
            if viewport.intersects(rect):
                self._request_thumbnail(item.data(Qt.ItemDataRole.UserRole))

    def _on_thumbnail_ready(self, asset_id: str, path: str) -> None:
        self._pending.discard(asset_id)
        item = self._items.get(asset_id)
        if item is None or not Path(path).is_file():
            return
        pixmap = QPixmap(path)
        if pixmap.isNull():
            return
        scaled = pixmap.scaled(
            self._thumbnail_size,
            self._thumbnail_size,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        item.setIcon(QIcon(scaled))

    def _update_summary(self) -> None:
        total = len(self._items)
        if total == 0:
            self.summary.setText("No images — import to begin")
            return
        ready = sum(1 for asset in self._assets.values() if asset.status == "ready")
        failed = sum(1 for asset in self._assets.values() if asset.status == "failed")
        text = f"{total} image(s) · {ready} ready"
        if failed:
            text += f" · {failed} failed"
        self.summary.setText(text)

    # ---------------------------------------------------------------- context
    def _context_menu(self, position: Any) -> None:
        from pecha.presentation.qt import QMenu

        menu = QMenu(self)
        menu.addAction("Import images…", self.import_requested.emit)
        menu.addSeparator()
        remove = menu.addAction("Remove selected", lambda: self.remove_requested.emit(self.selected_assets()))
        remove.setEnabled(bool(self.selected_assets()))
        menu.addAction("Clear collection…", self.clear_requested.emit)
        menu.exec(self.list.viewport().mapToGlobal(position))

    def request_current_thumbnail(self) -> None:
        asset = self.current_asset()
        if asset is not None:
            self._pending.discard(asset.asset_id)
            self._request_thumbnail(asset.asset_id)


def _human_size(value: int) -> str:
    size = float(value or 0)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if size < 1024 or unit == "GiB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GiB"
