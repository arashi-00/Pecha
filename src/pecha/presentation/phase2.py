"""Phase 2 presentation: Tools, Matrix Inspector, Facial, Studio, Workflows.

All panels are thin views over the application services (PCH-SRS-002 §5.12).
They never import OpenCV/ONNX directly and never mutate project state except
through the services on the GUI thread (ADR-021).
"""

from __future__ import annotations

import csv
import json
import logging
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np

from pecha.domain.errors import PechaError
from pecha.domain.operations.spec import ParamKind
from pecha.presentation.display import to_qimage
from pecha.presentation.qt import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGraphicsSimpleTextItem,
    QGraphicsView,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPainter,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QTimer,
    Signal,
    QVBoxLayout,
    QWidget,
    Qt,
)

log = logging.getLogger("pecha.presentation.phase2")

INTENDED_USE = (
    "Intended use: local facial geometry and — only when you explicitly "
    "enrol faces — biometric recognition (1:1 verification / 1:N "
    "identification) inside this project, on images you own or are "
    "authorised to process. Templates are stored only in the project's "
    "encrypted gallery (your passphrase); no network, no external database."
)
PROHIBITED_USE = (
    "Prohibited: inference of age, sex, ethnicity, emotion or health; "
    "tracking people across scenes/video; matching against galleries you "
    "are not authorised to use. Recognition scores are cosine similarities, "
    "not proof of identity — a human decides."
)


def _err(parent: QWidget, title: str, exc: BaseException) -> None:
    QMessageBox.critical(parent, title, str(exc))


class FacialConsentDialog(QDialog):
    """First-use opt-in notice (PR-01, PR-02, FR-031-01)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Enable facial analysis")
        self.setMinimumWidth(520)
        layout = QVBoxLayout(self)
        body = QLabel(
            "<b>Facial analysis is opt-in and local-only.</b><br><br>"
            f"{INTENDED_USE}<br><br>{PROHIBITED_USE}<br><br>"
            "Results are shown as model predictions with uncertainty, never as "
            "verified facts. They stay in this project on this device; you can "
            "delete all facial data at any time. Geometry face ids are scoped "
            "to one image; a persistent identity is created only when you "
            "explicitly enrol a face into the encrypted biometric gallery."
        )
        body.setWordWrap(True)
        self.accept_box = QCheckBox("I understand and accept this intended use")
        self.accept_box.toggled.connect(lambda _v: self.ok_button.setEnabled(self.accept_box.isChecked()))
        self.ok_button = QPushButton("Enable facial analysis")
        self.ok_button.setEnabled(False)
        self.ok_button.clicked.connect(self.accept)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(cancel)
        row.addWidget(self.ok_button)
        layout.addWidget(body)
        layout.addWidget(self.accept_box)
        layout.addLayout(row)


# --------------------------------------------------------------------- tools
class ToolsPanel(QWidget):
    """FR-016/F-017: catalogue, schema-generated forms, preview and apply."""

    def __init__(
        self,
        service: Any,
        get_asset: Callable[[], Any],
        status: Callable[[str], None],
        on_preview: Callable[[np.ndarray, str], None] | None = None,
        parent: QWidget | None = None,
        settings: Any | None = None,
    ) -> None:
        super().__init__(parent)
        self.service = service
        self.get_asset = get_asset
        self.status = status
        self.on_preview = on_preview
        self.settings = settings
        self._widgets: dict[str, Any] = {}
        self._spec: Any = None
        self._syncing = False
        self._favorites: list[str] = self._load_pref_list("tools/favorites")
        self._recents: list[str] = self._load_pref_list("tools/recents")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        # Pinned search (always visible, like Blender's tool search / Unity's
        # inspector search) — never scrolls away.
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search operations…")
        self.search.setClearButtonEnabled(True)
        self.search.setToolTip("Search operations by name, category or keyword")
        self.search.textChanged.connect(lambda _t: self._rebuild_tree())
        layout.addWidget(self.search)

        # ---- top pane: categorized tool tree (Blender shelf / Unity style)
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setMinimumHeight(90)
        self.tree.setToolTip("Operations grouped by category — expand a category, click a tool to inspect it below")
        self.tree.currentItemChanged.connect(lambda cur, _p: self._on_tree_current(cur))
        self.tree.itemDoubleClicked.connect(lambda _i, _c: self._apply())
        # alias kept for compatibility with older callers/tests
        self.op_list = self.tree

        # ---- bottom pane: inspector for the selected operation
        inspector = QWidget()
        ins = QVBoxLayout(inspector)
        ins.setContentsMargins(0, 0, 0, 0)
        ins.setSpacing(6)

        header_row = QHBoxLayout()
        header_row.setSpacing(6)
        self.op_title = QLabel("Select an operation")
        self.op_title.setStyleSheet("font-weight: 600; font-size: 13px;")
        self.op_title.setToolTip("Selected operation")
        self.fav_btn = QPushButton("☆")
        self.fav_btn.setCheckable(True)
        self.fav_btn.setFixedWidth(34)
        self.fav_btn.setToolTip("Favourite — pin this operation at the top of the tree")
        self.fav_btn.toggled.connect(self._toggle_favorite)
        header_row.addWidget(self.op_title, 1)
        header_row.addWidget(self.fav_btn)
        ins.addLayout(header_row)

        self.info = QLabel("Select an operation.")
        self.info.setWordWrap(True)
        self.info.setMaximumHeight(38)
        self.info.setStyleSheet("color: #8a939d;")
        ins.addWidget(self.info)

        preset_row = QHBoxLayout()
        preset_row.setSpacing(6)
        _preset_lbl = QLabel("Preset")
        _preset_lbl.setToolTip("Saved parameter presets for this operation")
        self.preset_combo = QComboBox()
        self.preset_combo.setToolTip("Load a saved parameter preset for this operation")
        self.preset_combo.activated.connect(self._load_preset)  # fires even when re-selecting the active preset
        self.preset_save_btn = QPushButton("Save…")
        self.preset_save_btn.setToolTip("Save current parameters as a named preset for this operation")
        self.preset_save_btn.clicked.connect(self._save_preset)
        preset_row.addWidget(_preset_lbl)
        preset_row.addWidget(self.preset_combo, 1)
        preset_row.addWidget(self.preset_save_btn)
        ins.addLayout(preset_row)

        self.form_host = QWidget()
        self.form = QFormLayout(self.form_host)
        self.form.setContentsMargins(0, 0, 0, 0)
        self.form.setSpacing(6)
        form_scroll = QScrollArea()
        form_scroll.setWidgetResizable(True)
        form_scroll.setWidget(self.form_host)
        form_scroll.setMinimumHeight(48)
        form_scroll.setToolTip("Operation parameters (Blender-style sliders + exact value fields)")
        ins.addWidget(form_scroll, 1)

        self.error_label = QLabel("")
        self.error_label.setWordWrap(True)
        self.error_label.setStyleSheet("color: #e5534b;")
        ins.addWidget(self.error_label)

        self.preview_label = QLabel("Preview appears here")
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_label.setMinimumHeight(40)
        self.preview_label.setMaximumHeight(96)
        self.preview_label.setStyleSheet("background: #161b22;")
        ins.addWidget(self.preview_label)

        self.backend_label = QLabel("")
        self.backend_label.setStyleSheet("color: #8a939d;")
        ins.addWidget(self.backend_label)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)
        self.preview_btn = QPushButton("Preview")
        self.apply_btn = QPushButton("Apply")
        self.apply_btn.setDefault(True)
        self.reset_btn = QPushButton("Reset")
        for b in (self.preview_btn, self.apply_btn, self.reset_btn):
            btn_row.addWidget(b, 1)
        self.preview_btn.setToolTip("Preview operation on a 1:1 region, edits debounce 150 ms (Ctrl+Alt+P)")
        self.apply_btn.setToolTip("Apply operation and create a derived artifact (Ctrl+Enter)")
        self.reset_btn.setToolTip("Reset parameters to defaults (Ctrl+Alt+Shift+R)")
        self.preview_btn.clicked.connect(self._do_preview)
        self.apply_btn.clicked.connect(self._apply)
        self.reset_btn.clicked.connect(self._reset)
        ins.addLayout(btn_row)

        # Side-by-side split: the operation catalogue on the left, the full
        # inspector on the right. A vertical split starved both panes of
        # height inside a normal dock, so each column now gets the whole
        # dock height and only their widths need sharing.
        self.tree.setMinimumWidth(150)
        inspector.setMinimumWidth(240)
        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.setHandleWidth(6)
        self.splitter.setToolTip("Drag to resize the operation catalogue and inspector columns")
        self.splitter.addWidget(self.tree)
        self.splitter.addWidget(inspector)
        self.splitter.setCollapsible(0, False)
        self.splitter.setCollapsible(1, False)
        self.splitter.setStretchFactor(0, 0)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setSizes([220, 400])
        layout.addWidget(self.splitter, 1)

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(150)
        self._timer.timeout.connect(self._do_preview)

        self._rebuild_tree()
        first = self._first_operation_id()
        if first:
            self.select_operation(first)

    # ------------------------------------------------------------------ prefs
    def _load_pref_list(self, key: str) -> list[str]:
        if self.settings is None:
            return []
        try:
            raw = self.settings.get(key)
        except Exception:
            return []
        if isinstance(raw, list):
            return [str(v) for v in raw]
        if isinstance(raw, str) and raw.strip():
            try:
                parsed = json.loads(raw)
            except (ValueError, TypeError):
                return [v.strip() for v in raw.split(",") if v.strip()]
            return [str(v) for v in parsed] if isinstance(parsed, list) else []
        return []

    def _save_pref(self, key: str, value: Any) -> None:
        if self.settings is None:
            return
        try:
            self.settings.set(key, json.dumps(value) if isinstance(value, (list, dict)) else value)
        except Exception:
            pass

    def _load_presets(self) -> dict[str, dict[str, Any]]:
        if self.settings is None:
            return {}
        try:
            raw = self.settings.get("tools/presets")
            parsed = json.loads(raw) if isinstance(raw, str) and raw.strip() else raw
            return parsed if isinstance(parsed, dict) else {}
        except Exception:
            return {}

    # ------------------------------------------------------------------ tree
    def _rebuild_tree(self) -> None:
        """Rebuild the categorized tool tree (favourites/recents pinned on top)."""
        current_id = self._current_id()
        query = self.search.text().strip() if hasattr(self, "search") else ""
        self._syncing = True
        try:
            self.tree.clear()
            searching = bool(query)
            specs = self.service.operations.search(query) if searching else self.service.operations.all()
            by_id = {s.operation_id: s for s in self.service.operations.all()}

            def add_group(title: str, op_ids: list[str]) -> None:
                present = [by_id[oid] for oid in op_ids if oid in by_id and (not searching or by_id[oid] in specs)]
                if not present:
                    return
                group = QTreeWidgetItem([title])
                group.setToolTip(0, title)
                self.tree.addTopLevelItem(group)
                for spec in present:
                    item = QTreeWidgetItem([spec.display_name])
                    item.setData(0, Qt.ItemDataRole.UserRole, spec.operation_id)
                    item.setToolTip(0, spec.description or spec.operation_id)
                    group.addChild(item)
                group.setExpanded(True)

            if not searching:
                add_group("★ Favourites", list(self._favorites))
                add_group("Recent", list(self._recents))
            categories: dict[str, list[Any]] = {}
            for spec in specs:
                categories.setdefault(spec.category, []).append(spec)
            for category in sorted(categories):
                group = QTreeWidgetItem([category.replace("_", " ").title()])
                group.setToolTip(0, f"Category: {category}")
                self.tree.addTopLevelItem(group)
                for spec in categories[category]:
                    item = QTreeWidgetItem([spec.display_name])
                    item.setData(0, Qt.ItemDataRole.UserRole, spec.operation_id)
                    item.setToolTip(0, spec.description or spec.operation_id)
                    group.addChild(item)
                group.setExpanded(True)
            if current_id:
                self._restore_selection(current_id)
        finally:
            self._syncing = False

    # backwards-compatible alias
    _rebuild_list = _rebuild_tree

    def _restore_selection(self, op_id: str) -> bool:
        stack = [self.tree.topLevelItem(i) for i in range(self.tree.topLevelItemCount())]
        while stack:
            item = stack.pop()
            if str(item.data(0, Qt.ItemDataRole.UserRole) or "") == op_id:
                self.tree.setCurrentItem(item)
                return True
            stack.extend(item.child(i) for i in range(item.childCount()))
        return False

    def _first_operation_id(self) -> str | None:
        stack = [self.tree.topLevelItem(i) for i in range(self.tree.topLevelItemCount())]
        while stack:
            item = stack.pop(0)
            op_id = item.data(0, Qt.ItemDataRole.UserRole)
            if op_id:
                return str(op_id)
            stack = [item.child(i) for i in range(item.childCount())] + stack
        return None

    def visible_operation_count(self) -> int:
        """Number of operation entries currently shown in the tree."""
        count = 0
        stack = [self.tree.topLevelItem(i) for i in range(self.tree.topLevelItemCount())]
        while stack:
            item = stack.pop()
            if item.data(0, Qt.ItemDataRole.UserRole):
                count += 1
                continue
            stack.extend(item.child(i) for i in range(item.childCount()))
        return count

    def select_operation(self, operation_id: str) -> bool:
        """Select an operation by id (expanding its category); True if found."""
        if self._restore_selection(operation_id):
            self._select_spec(operation_id, record=False)
            return True
        return False

    def _current_id(self) -> str | None:
        item = self.tree.currentItem() if hasattr(self, "tree") else None
        if item is None:
            return self._spec.operation_id if self._spec else None
        op_id = item.data(0, Qt.ItemDataRole.UserRole)
        return str(op_id) if op_id else None

    def _on_tree_current(self, item: Any) -> None:
        if item is None or self._syncing:
            return
        op_id = item.data(0, Qt.ItemDataRole.UserRole)
        if op_id:
            self._select_spec(str(op_id), record=not self._syncing)

    def _select_spec(self, op_id: str, *, record: bool = True) -> None:
        self._spec = self.service.operations.require(op_id)
        spec = self._spec
        self.op_title.setText(spec.display_name)
        self.op_title.setToolTip(f"{spec.operation_id} v{spec.version}")
        self.fav_btn.setChecked(spec.operation_id in self._favorites)
        self.fav_btn.setText("★" if self.fav_btn.isChecked() else "☆")
        try:
            backend = self.service.resolver.resolve(spec)
            backend_text = f"{backend.backend_id} {backend.version}"
        except Exception as exc:  # noqa: BLE001
            backend_text = f"unavailable: {exc}"
        self.backend_label.setText(f"Backend: {backend_text} · {spec.exec_class.value}")
        _full = (
            f"{spec.display_name} ({spec.operation_id} v{spec.version}) — "
            f"{spec.description} Dtype policy: {spec.dtype_policy.value}. "
            f"Max {spec.max_megapixels} MP." if spec.max_megapixels else
            f"{spec.display_name} ({spec.operation_id} v{spec.version}) — {spec.description}"
        )
        _needs = (
            f" · needs {spec.inputs[0].value} input"
            if spec.inputs and spec.inputs[0].value != "image" else ""
        )
        self.info.setText(f"{spec.display_name} · {spec.dtype_policy.value}{_needs}")
        self.info.setToolTip(_full)
        self._refresh_preset_combo()
        self._build_form(spec.params.defaults())
        self.error_label.setText("")
        if record:
            self._record_recent(spec.operation_id)

    def _record_recent(self, op_id: str) -> None:
        if self._recents[:1] == [op_id]:
            return
        self._recents = [op_id] + [r for r in self._recents if r != op_id]
        self._recents = self._recents[:6]
        self._save_pref("tools/recents", self._recents)
        self._rebuild_tree()

    def _toggle_favorite(self, checked: bool) -> None:
        if self._spec is None:
            return
        op_id = self._spec.operation_id
        if checked and op_id not in self._favorites:
            self._favorites.append(op_id)
        elif not checked and op_id in self._favorites:
            self._favorites.remove(op_id)
        self.fav_btn.setText("★" if checked else "☆")
        self._save_pref("tools/favorites", self._favorites)
        self._rebuild_tree()

    # ---------------------------------------------------------------- presets
    def _refresh_preset_combo(self) -> None:
        self.preset_combo.blockSignals(True)
        try:
            self.preset_combo.clear()
            self.preset_combo.addItem("Default")
            if self._spec is not None:
                for name in sorted(self._load_presets().get(self._spec.operation_id, {})):
                    self.preset_combo.addItem(name)
            self.preset_combo.setCurrentIndex(0)
        finally:
            self.preset_combo.blockSignals(False)

    def _load_preset(self, index: Any) -> None:
        # activated() may deliver an int index or the item text (PyQt6).
        if self._spec is None:
            return
        if isinstance(index, str):
            name = index
        elif isinstance(index, int) and index > 0:
            name = self.preset_combo.itemText(index)
        else:
            return
        saved = self._load_presets().get(self._spec.operation_id, {}).get(name)
        if isinstance(saved, dict):
            values = {**self._spec.params.defaults(), **saved}
            self._build_form(values)
            self._timer.start()

    def _save_preset(self) -> None:
        values = self.collect()
        if values is None or self._spec is None:
            return
        name, ok = QInputDialog.getText(self, "Save preset", "Preset name:")
        if not ok or not name.strip():
            return
        presets = self._load_presets()
        presets.setdefault(self._spec.operation_id, {})[name.strip()] = values
        self._save_pref("tools/presets", presets)
        self._refresh_preset_combo()
        idx = self.preset_combo.findText(name.strip())
        if idx >= 0:
            self.preset_combo.setCurrentIndex(idx)
        self.status(f"Saved preset {name.strip()!r} for {self._spec.display_name}")

    def _build_form(self, values: dict[str, Any]) -> None:
        while self.form.rowCount():
            self.form.removeRow(0)
        self._widgets.clear()
        spec = self._spec
        for param in spec.params:
            value = values.get(param.name, param.default)
            label = param.label or param.name.replace("_", " ").title()
            tip = param.description
            _lbl = QLabel(label); _lbl.setMinimumWidth(84); _lbl.setToolTip(tip)
            if param.kind is ParamKind.BOOL:
                w = QCheckBox(label)
                w.setChecked(bool(value))
                w.setToolTip(tip)
                w.toggled.connect(lambda _v: self._timer.start())
                self.form.addRow(w)
                self._widgets[param.name] = w
            elif param.kind is ParamKind.CHOICE:
                w = QComboBox()
                w.addItems([str(c) for c in param.choices])
                idx = w.findText(str(value))
                if idx >= 0:
                    w.setCurrentIndex(idx)
                w.setToolTip(tip)
                w.currentTextChanged.connect(lambda _t: self._timer.start())
                self.form.addRow(_lbl, w)
                self._widgets[param.name] = w
            elif param.kind in (ParamKind.INT, ParamKind.FLOAT):
                row_widget = QWidget()
                row_layout = QHBoxLayout(row_widget)
                row_layout.setContentsMargins(0, 0, 0, 0)
                row_layout.setSpacing(6)
                is_int = param.kind is ParamKind.INT
                lo_f = float(param.minimum) if param.minimum is not None else None
                hi_f = float(param.maximum) if param.maximum is not None else None
                if is_int:
                    w = QSpinBox()
                    w.setRange(int(lo_f) if lo_f is not None else -10**9,
                               int(hi_f) if hi_f is not None else 10**9)
                    w.setValue(int(value))
                else:
                    w = QDoubleSpinBox()
                    w.setDecimals(6)
                    w.setRange(lo_f if lo_f is not None else -1e9,
                               hi_f if hi_f is not None else 1e9)
                    w.setValue(float(value))
                w.setFixedWidth(96)
                w.setToolTip(tip)
                if param.unit:
                    w.setSuffix(f" {param.unit}")
                row_layout.addWidget(w)
                # Blender-style slider next to the exact-value field.
                if lo_f is not None and hi_f is not None and hi_f > lo_f and (hi_f - lo_f) <= 1_000_000:
                    slider = QSlider(Qt.Orientation.Horizontal)
                    slider.setToolTip(tip)
                    slider.setMinimumWidth(60)
                    if is_int:
                        slider.setRange(int(lo_f), int(hi_f))
                        slider.setValue(int(value))
                        slider.valueChanged.connect(lambda v: (w.blockSignals(True), w.setValue(v), w.blockSignals(False), self._timer.start()))
                        w.valueChanged.connect(lambda v: (slider.blockSignals(True), slider.setValue(int(v)), slider.blockSignals(False), self._timer.start()))
                    else:
                        slider.setRange(0, 1000)
                        slider.setValue(int(round((float(value) - lo_f) / (hi_f - lo_f) * 1000)) if hi_f > lo_f else 0)
                        def _from_slider(v: int, _lo=lo_f, _hi=hi_f, _w=w) -> None:
                            _w.blockSignals(True); _w.setValue(_lo + (_hi - _lo) * v / 1000.0); _w.blockSignals(False); self._timer.start()
                        def _to_slider(v: float, _lo=lo_f, _hi=hi_f, _s=slider) -> None:
                            _s.blockSignals(True); _s.setValue(int(round((v - _lo) / (_hi - _lo) * 1000)) if _hi > _lo else 0); _s.blockSignals(False); self._timer.start()
                        slider.valueChanged.connect(_from_slider)
                        w.valueChanged.connect(_to_slider)
                    row_layout.addWidget(slider, 1)
                else:
                    w.valueChanged.connect(lambda _v: self._timer.start())
                self.form.addRow(_lbl, row_widget)
                self._widgets[param.name] = w
            else:
                w = QLineEdit(str(value))
                w.setToolTip(tip)
                w.textChanged.connect(lambda _t: self._timer.start())
                self.form.addRow(_lbl, w)
                self._widgets[param.name] = w


    def collect(self) -> dict[str, Any] | None:
        if self._spec is None:
            return None
        values: dict[str, Any] = {}
        for name, w in self._widgets.items():
            if isinstance(w, QCheckBox):
                values[name] = w.isChecked()
            elif isinstance(w, QComboBox):
                values[name] = w.currentText()
            elif isinstance(w, (QSpinBox, QDoubleSpinBox)):
                values[name] = w.value()
            else:
                values[name] = w.text()
        errors = self._spec.params.validate(values)
        if errors:
            self.error_label.setText("; ".join(f"{k}: {v}" for k, v in errors.items()))
            return None
        self.error_label.setText("")
        return {k: (float(v) if self._spec.params.get(k) and self._spec.params.get(k).kind is ParamKind.FLOAT else v)
                for k, v in values.items()}

    # ---------------------------------------------------------------- actions
    def _debounced_preview(self) -> None:
        self._timer.start()

    def _input_problem(self) -> str | None:
        """Inline refusal for operations whose input is not the source image."""
        if self._spec is None or not self._spec.inputs:
            return None
        needed = self._spec.inputs[0].value
        if needed == "image":
            return None
        return (
            f"{self._spec.display_name} needs a {needed} source artifact, not the "
            f"source image. Produce it first (e.g. Facial panel), then apply from "
            f"Results or use a workflow."
        )

    def _do_preview(self) -> None:
        problem = self._input_problem()
        if problem is not None:
            self.error_label.setText(problem)
            return
        asset, params = self.get_asset(), self.collect()
        if asset is None:
            self.error_label.setText("Select an image first, then preview.")
            return
        if params is None or self._spec is None:
            return
        # Only image-producing operations preview as pictures.
        if self._spec.outputs and self._spec.outputs[0].value != "image":
            self.preview_label.setText(f"{self._spec.display_name}: produces {self._spec.outputs[0].value} — Apply to create it.")
            return
        try:
            prev = self.service.preview(asset, self._spec.operation_id, params)
        except PechaError as exc:
            self.error_label.setText(str(exc))
            return
        except Exception as exc:  # noqa: BLE001
            self.error_label.setText(str(exc))
            return
        qimage, _ = to_qimage(prev.array)
        from pecha.presentation.qt import QPixmap

        pix = QPixmap.fromImage(qimage).scaled(
            self.preview_label.width() or 320, 180,
            Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation,
        )
        self.preview_label.setPixmap(pix)
        suffix = f" · {prev.saturated_pixels} saturated" if prev.saturated_pixels else ""
        self.status(f"Preview: {self._spec.display_name} ({prev.artifact_type}, {prev.dtype}){suffix}")
        if self.on_preview is not None:
            self.on_preview(prev.array, f"Preview · {self._spec.display_name}")

    def _apply(self) -> None:
        from pecha.application.image_tools.service import ProcessingRequest

        problem = self._input_problem()
        if problem is not None:
            self.error_label.setText(problem)
            self.status(problem)
            return
        asset, params = self.get_asset(), self.collect()
        if asset is None:
            self.error_label.setText("Select an image first.")
            return
        if params is None or self._spec is None:
            return
        task_id = self.service.run(
            ProcessingRequest(asset_id=asset.asset_id, operation_id=self._spec.operation_id, params=params)
        )
        if task_id is None:
            self.status(f"{self._spec.display_name}: reused cached result or rejected — see messages.")
        else:
            self.status(f"Applying {self._spec.display_name}…")

    def _reset(self) -> None:
        if self._spec is not None:
            self._build_form(self._spec.params.defaults())
            self.error_label.setText("")


# ------------------------------------------------------------------- history
def _format_result_payload(payload: Any) -> str:
    """Human-readable rendering of a non-image result payload (no raw JSON dump)."""
    if isinstance(payload, dict):
        lines: list[str] = []
        if "embedding_dim" in payload:
            lines.append(
                f"Face embedding: {payload.get('embedding_dim')}-d "
                "(vector stored only in the encrypted gallery)"
            )
            preview = payload.get("embedding_preview") or []
            if preview:
                lines.append("First values:")
                lines.append("  " + ", ".join(f"{float(v):.6f}" for v in preview))
            stats = payload.get("embedding_stats") or {}
            if isinstance(stats, dict):
                for key in ("min", "max", "mean", "norm"):
                    if key in stats:
                        lines.append(f"  {key}: {float(stats[key]):.6f}")
            points = payload.get("points")
            if isinstance(points, list):
                lines.append(f"Alignment landmarks: {len(points)} point(s) (drawn in composite preview)")
            return "\n".join(lines)
        faces = payload.get("faces")
        if isinstance(faces, list):
            lines.append(f"{len(faces)} face(s):")
            for i, face in enumerate(faces, start=1):
                if isinstance(face, dict):
                    box = face.get("box")
                    score = face.get("score")
                    suffix = f" · score {float(score):.3f}" if score is not None else ""
                    lines.append(f"  Face {i}: box {[round(float(v), 1) for v in box] if box else '—'}{suffix}")
                else:
                    lines.append(f"  Face {i}: {face!r}")
            return "\n".join(lines)
        points = payload.get("points")
        if isinstance(points, list):
            schema = payload.get("schema_id", "points")
            lines.append(f"Landmarks ({schema}): {len(points)} point(s)")
            for i, pt in enumerate(points[:200]):
                try:
                    lines.append(f"  {i}: ({float(pt[0]):.2f}, {float(pt[1]):.2f})")
                except (TypeError, ValueError, IndexError):
                    lines.append(f"  {i}: {pt!r}")
            if len(points) > 200:
                lines.append(f"  … and {len(points) - 200} more")
            return "\n".join(lines)
    if isinstance(payload, dict):
        lines = []
        for key, value in payload.items():
            if isinstance(value, dict):
                lines.append(f"{key}:")
                lines.extend(f"    {k}: {v}" for k, v in list(value.items())[:50])
            elif isinstance(value, list):
                lines.append(f"{key}: {len(value)} item(s)")
                for entry in value[:50]:
                    lines.append(f"    {entry!r}")
            else:
                lines.append(f"{key}: {value}")
        return "\n".join(lines)[:20000]
    return json.dumps(payload, indent=2, ensure_ascii=False, default=str)[:20000]


def _format_provenance(art: Any, lineage: list[dict[str, Any]]) -> str:
    """Readable provenance summary (replaces the raw JSON dump)."""
    meta = getattr(art, "metadata", {}) or {}
    lines = [
        f"Artifact: {art.artifact_id}",
        f"Type: {art.artifact_type} · Produced by: {art.produced_by or '—'}",
    ]
    op = meta.get("operation_id")
    if op:
        backend = meta.get("backend") or {}
        backend_text = (
            f"{backend.get('id')} {backend.get('version')}".strip() if isinstance(backend, dict) else str(backend)
        )
        lines.append(f"Operation: {op} v{meta.get('operation_version', '—')} ({backend_text or '—'})")
    params = meta.get("params")
    if isinstance(params, dict) and params:
        lines.append("Params: " + ", ".join(f"{k}={v!r}" for k, v in params.items()))
    lines.append(f"Status: {art.status} · Created: {art.created_at}")
    if art.content_hash:
        lines.append(f"Hash: {art.content_hash[:24]}…")
    for key in ("source_asset_id", "duration_ms", "saturated_pixels"):
        if meta.get(key) not in (None, ""):
            lines.append(f"{key.replace('_', ' ').title()}: {meta[key]}")
    warnings = meta.get("warnings") or []
    if warnings:
        lines.append("Warnings: " + "; ".join(str(w) for w in warnings))
    if lineage:
        lines.append("")
        lines.append("Lineage (newest last):")
        for node in lineage:
            lines.append(
                f"  • {node.get('operation_id')} v{node.get('operation_version', '—')} "
                f"[{node.get('status', '—')}] {node.get('duration_ms', 0)} ms"
            )
    else:
        lines.append("Lineage: source asset (no producing operation)")
    return "\n".join(lines)


def _overlay_payload_from_result(payload: Any) -> dict[str, Any] | None:
    """Build a viewer overlay payload from a geometry result dict (faces/points)."""
    if not isinstance(payload, dict):
        return None
    boxes: list[dict[str, Any]] = []
    faces = payload.get("faces")
    if isinstance(faces, list):
        for i, face in enumerate(faces, start=1):
            if not isinstance(face, dict) or not face.get("box"):
                continue
            score = face.get("score")
            boxes.append({
                "box": [float(v) for v in face["box"][:4]],
                "source": "model",
                "selected": False,
                "label": f"Face {i}" + (f" · {float(score):.2f}" if score is not None else ""),
            })
    landmarks: list[dict[str, Any]] = []
    points = payload.get("points")
    if isinstance(points, list) and points:
        from pecha.domain.facial.schemas import DEFAULT_LANDMARK_SCHEMAS

        schema = DEFAULT_LANDMARK_SCHEMAS.get(str(payload.get("schema_id", "")))
        from pecha.domain.facial.measurements import region_recipes

        _schema_id = str(payload.get("schema_id", ""))
        landmarks.append({
            "points": points,
            "connectivity": [list(e) for e in schema.connectivity] if schema else [],
            "schema_id": _schema_id,
            "regions": region_recipes(_schema_id),
            "show_region_labels": _schema_id not in ("", "pecha.lm5"),
        })
    if not boxes and not landmarks:
        return None
    return {"boxes": boxes, "landmarks": landmarks, "mask": None, "mask_opacity": 0.55}


class CompositePreviewView(QGraphicsView):
    """Zoomable/pannable canvas for the Results composite preview.

    Mirrors the main Viewer's interaction contract (wheel zoom anchored
    under the mouse, ScrollHandDrag panning, +/-/0/1/Home keys, arrow-key
    pan) but is fully self-contained in the Results page: it holds only the
    composited pixmap and never touches the Viewer tab's canvas.
    """

    zoom_changed = Signal(float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.setRenderHints(
            QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform
        )
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setMinimumSize(200, 140)
        self._pixmap_item: Any = None
        self._text_item: Any = None

    # ------------------------------------------------------------- content
    def set_pixmap(self, pixmap: Any, *, reset_view: bool = True) -> None:
        self._clear_text()
        if self._pixmap_item is None:
            self._pixmap_item = QGraphicsPixmapItem(pixmap)
            self.scene().addItem(self._pixmap_item)
        else:
            self._pixmap_item.setPixmap(pixmap)
        self._pixmap_item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        self.scene().setSceneRect(self._pixmap_item.boundingRect())
        if reset_view:
            self.resetTransform()
            self.fit()
            # Deferred refit: on first show the viewport may still have its
            # minimum size; fitting now would freeze a wrong zoom.
            from pecha.qtcore import QTimer

            QTimer.singleShot(0, self.fit)
        else:
            # Selection changed but the user is zoomed/panned: keep their
            # transform (scene rect updated above), just refresh the readout.
            self.zoom_changed.emit(self.zoom_percent())

    def show_message(self, text: str) -> None:
        if self._pixmap_item is not None:
            self.scene().removeItem(self._pixmap_item)
            self._pixmap_item = None
        self._clear_text()
        self.resetTransform()
        if len(text) > 110:
            text = text[:107] + "…"
        self._text_item = QGraphicsSimpleTextItem(text)
        self._text_item.setBrush(Qt.GlobalColor.white)
        self.scene().addItem(self._text_item)
        self.scene().setSceneRect(self._text_item.boundingRect())
        self.zoom_changed.emit(100.0)

    def clear_image(self) -> None:
        if self._pixmap_item is not None:
            self.scene().removeItem(self._pixmap_item)
            self._pixmap_item = None
        self._clear_text()
        self.scene().setSceneRect(0.0, 0.0, 1.0, 1.0)
        self.resetTransform()
        self.zoom_changed.emit(100.0)

    def _clear_text(self) -> None:
        if self._text_item is not None:
            self.scene().removeItem(self._text_item)
            self._text_item = None

    def has_pixmap(self) -> bool:
        return self._pixmap_item is not None

    # ----------------------------------------------------------------- zoom
    def fit(self) -> None:
        if self._pixmap_item is None:
            return
        self.fitInView(self._pixmap_item, Qt.AspectRatioMode.KeepAspectRatio)
        self._update_transform_mode()
        self.zoom_changed.emit(self.zoom_percent())

    def actual_size(self) -> None:
        if self._pixmap_item is None:
            return
        self.resetTransform()
        self._update_transform_mode()
        self.zoom_changed.emit(self.zoom_percent())

    def zoom_by(self, factor: float) -> None:
        if self._pixmap_item is None:
            return
        current = self.transform().m11()
        if current <= 0:
            return
        # Clamp the *target* instead of rejecting near the limits.
        target = min(64.0, max(0.01, current * factor))
        effective = target / current
        if effective == 1.0:
            return
        self.scale(effective, effective)  # AnchorUnderMouse keeps cursor point fixed
        self._update_transform_mode()
        self.zoom_changed.emit(self.zoom_percent())

    def zoom_percent(self) -> float:
        return self.transform().m11() * 100.0

    def _update_transform_mode(self) -> None:
        if self._pixmap_item is None:
            return
        mode = (
            Qt.TransformationMode.FastTransformation
            if self.zoom_percent() > 200
            else Qt.TransformationMode.SmoothTransformation
        )
        self._pixmap_item.setTransformationMode(mode)

    def wheelEvent(self, event: Any) -> None:  # noqa: N802 (Qt naming)
        if self._pixmap_item is None:
            # Still consume the wheel so the page doesn't scroll away.
            event.accept()
            return
        delta = event.angleDelta().y()
        if delta == 0:
            delta = event.pixelDelta().y()  # trackpads report pixel deltas
        if delta == 0:
            return
        self.zoom_by(1.25 if delta > 0 else 0.8)
        event.accept()

    def keyPressEvent(self, event: Any) -> None:  # noqa: N802 (Qt naming)
        key = event.key()
        if key in (Qt.Key.Key_Plus, Qt.Key.Key_Equal):
            self.zoom_by(1.25); event.accept()
        elif key == Qt.Key.Key_Minus:
            self.zoom_by(0.8); event.accept()
        elif key == Qt.Key.Key_0:
            self.fit(); event.accept()
        elif key == Qt.Key.Key_1:
            self.actual_size(); event.accept()
        elif key == Qt.Key.Key_Home:
            self.fit(); event.accept()
        elif key == Qt.Key.Key_Left:
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - 40); event.accept()
        elif key == Qt.Key.Key_Right:
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() + 40); event.accept()
        elif key == Qt.Key.Key_Up:
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - 40); event.accept()
        elif key == Qt.Key.Key_Down:
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() + 40); event.accept()
        else:
            super().keyPressEvent(event)


class HistoryPanel(QWidget):
    """FR-017-06 / FR-032: derived artifacts, lineage, export and delete."""

    def __init__(
        self,
        results: Any,
        get_asset: Callable[[], Any],
        status: Callable[[str], None],
        on_view: Callable[[Any], None] | None = None,
        processing: Any | None = None,
        load_asset_array: Callable[[Any], Any] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.results = results
        self.get_asset = get_asset
        self.status = status
        # ``on_view`` is retained for API compatibility but intentionally
        # unused: Results visualizations live in this panel's own composite
        # preview window and never touch the Viewer tab.
        self.on_view = on_view
        self.processing = processing
        self.load_asset_array = load_asset_array
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        # Master (left): the result list for the current asset.
        left = QWidget()
        left.setMinimumWidth(170)
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(6)
        self.list = QListWidget()
        self.list.setMinimumHeight(32)
        # Multi-selection drives the composite preview window: every selected
        # result is composited over the original image, in list order.
        self.list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self.list.setToolTip("Derived artifacts for the selected image — select one or more to inspect and composite them in the preview below")
        self.list.itemDoubleClicked.connect(lambda _i: self._view())
        self.list.itemSelectionChanged.connect(self._update_composite_preview)
        left_layout.addWidget(self.list, 1)
        _tips = {"Refresh": "Refresh artifact list", "View": "Toggle this result in the composite preview (stays in Results; the Viewer tab is not used)",
                 "Apply…": "Apply an operation that accepts this artifact type as input (e.g. face.measure on landmarks)",
                 "Export…": "Export artifact to a file (facial exports ask first, PR-12)",
                 "Delete…": "Delete artifact (dependants become stale)"}
        _btn_col = QVBoxLayout()
        _btn_col.setSpacing(6)
        for _pair in ((("Refresh", self.refresh), ("View", self._view), ("Apply…", self._apply_operation)),
                      (("Export…", self._export), ("Delete…", self._delete))):
            _row = QHBoxLayout()
            _row.setSpacing(6)
            for _text, _slot in _pair:
                _b = QPushButton(_text)
                _b.setToolTip(_tips[_text])
                _b.clicked.connect(_slot)
                _row.addWidget(_b, 1)
            _btn_col.addLayout(_row)
        left_layout.addLayout(_btn_col)

        # Detail pane (result rendering + provenance). It occupies the
        # bottom slot of the page (below the splitter) — the composite
        # preview window takes the right-hand slot instead (§12.3).
        right = QWidget()
        self.detail_pane = right
        right.setMinimumWidth(220)
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(6)
        self.caption = QLabel("Select a result to inspect it")
        self.caption.setWordWrap(True)
        self.caption.setStyleSheet("font-weight: 600;")
        right_layout.addWidget(self.caption)
        self.preview_label = QLabel("No result selected")
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_label.setStyleSheet("background: #161b22;")
        self.preview_label.setMinimumSize(200, 80)
        self.table_view = QTableWidget()
        self.table_view.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table_view.setMinimumSize(200, 80)
        self.text_view = QPlainTextEdit()
        self.text_view.setReadOnly(True)
        self.text_view.setMinimumSize(200, 80)
        self.stacked = QStackedWidget()
        self.stacked.addWidget(self.preview_label)
        self.stacked.addWidget(self.table_view)
        self.stacked.addWidget(self.text_view)
        right_layout.addWidget(self.stacked, 1)
        self.detail = QPlainTextEdit()
        self.detail.setReadOnly(True)
        self.detail.setMaximumHeight(64)
        self.detail.setMinimumHeight(32)
        self.detail.setToolTip("Artifact provenance and lineage (JSON)")
        right_layout.addWidget(self.detail)

        # Resizable master/detail split (drag the handle between the panes).
        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.setHandleWidth(8)
        self.splitter.setToolTip("Drag to resize the result list and preview panes")
        self.splitter.addWidget(left)
        # (The detail pane ``right`` is added to the page layout below, after
        # the preview window is built; the preview takes splitter slot 1.)
        self.splitter.setCollapsible(0, False)
        # Slot 1 (preview) collapsibility is set once it is added below.
        self.splitter.setSizes([280, 560])
        layout.addWidget(self.splitter, 1)

        # Composite preview window: hidden until the user selects at least
        # one result; then every selected result is composited, in list
        # order, over a preview of the original image. Lives entirely in
        # the Results page — the Viewer tab is never involved.
        self.preview_window = QWidget()
        _pv_layout = QVBoxLayout(self.preview_window)
        _pv_layout.setContentsMargins(0, 0, 0, 0)
        _pv_layout.setSpacing(4)
        _pv_header = QHBoxLayout()
        self.preview_title = QLabel("Preview")
        self.preview_title.setStyleSheet("font-weight: 600;")
        self.preview_refresh_btn = QPushButton("Refresh")
        self.preview_refresh_btn.setToolTip(
            "Clear all result visualizations (deselects every result)"
        )
        self.preview_refresh_btn.clicked.connect(self._clear_preview)
        self.preview_fit_btn = QPushButton("Fit")
        self.preview_fit_btn.setToolTip("Fit composite preview to the window (0 / Home)")
        self.preview_fit_btn.clicked.connect(lambda: self.composite_view.fit())
        self.preview_actual_btn = QPushButton("100%")
        self.preview_actual_btn.setToolTip("Show composite preview at actual size (1 pixel = 1 screen pixel)")
        self.preview_actual_btn.clicked.connect(lambda: self.composite_view.actual_size())
        self.preview_zoom_label = QLabel("100%")
        self.preview_zoom_label.setMinimumWidth(44)
        _pv_header.addWidget(self.preview_title, 1)
        _pv_header.addWidget(self.preview_zoom_label)
        _pv_header.addWidget(self.preview_fit_btn)
        _pv_header.addWidget(self.preview_actual_btn)
        _pv_header.addWidget(self.preview_refresh_btn)
        _pv_layout.addLayout(_pv_header)
        self.composite_view = CompositePreviewView()
        self.composite_view.setStyleSheet("background: #161b22;")
        self.composite_view.setToolTip(
            "Composite of selected results over the original image — "
            "mouse wheel zooms at the cursor, drag pans, +/− zoom, 0/Home fit, 1 actual size"
        )
        self.composite_view.zoom_changed.connect(
            lambda v: self.preview_zoom_label.setText(f"{v:.0f}%")
        )
        _pv_layout.addWidget(self.composite_view, 1)
        self.preview_window.setVisible(False)
        # Swapped placement: the composite preview occupies the second
        # (right-hand) splitter slot, and the detail pane goes to the
        # bottom slot of the page layout.
        self.splitter.addWidget(self.preview_window)
        self.splitter.setCollapsible(1, True)  # hidden preview collapses away
        self.splitter.setSizes([280, 560])  # re-apply now that both panes exist
        layout.addWidget(right)
        self.list.currentItemChanged.connect(lambda _c, _p: self._show_detail())

    def _selected_id(self) -> str | None:
        item = self.list.currentItem()
        return str(item.data(Qt.ItemDataRole.UserRole)) if item else None

    def _selected_ids(self) -> list[str]:
        """Selected artifact ids in list (row) order — the composite order."""
        rows = sorted(
            (self.list.row(item), str(item.data(Qt.ItemDataRole.UserRole)))
            for item in self.list.selectedItems()
        )
        return [aid for _row, aid in rows if aid]

    def _reset_detail(self) -> None:
        """Clear every detail-pane surface (no stale table/image/text)."""
        self.caption.setText("Select a result to inspect it")
        self.detail.clear()
        self.text_view.clear()
        self.preview_label.clear()
        self.stacked.setCurrentWidget(self.text_view)

    def _clear_preview(self) -> None:
        """Refresh button: drop every visualization at once."""
        self.list.blockSignals(True)
        try:
            self.list.clearSelection()
            self.list.setCurrentRow(-1)
        finally:
            self.list.blockSignals(False)
        self.preview_window.setVisible(False)
        self.composite_view.clear_image()
        self._reset_detail()
        self.status("Preview cleared — all results deselected")

    @staticmethod
    def _rgba_of(array: np.ndarray) -> np.ndarray:
        from pecha.presentation.display import to_display_rgb

        rgb, _windowed = to_display_rgb(np.asarray(array))
        rgb = np.ascontiguousarray(rgb)
        if rgb.ndim == 2:
            rgb = np.stack([rgb] * 3, axis=-1)
        if rgb.shape[2] == 3:
            alpha = np.full(rgb.shape[:2] + (1,), 255, dtype=np.uint8)
            return np.concatenate([rgb, alpha], axis=-1)
        return rgb[:, :, :4]

    @staticmethod
    def _mask_rgba_of(array: np.ndarray) -> np.ndarray:
        from pecha.domain.facial.taxonomy import DEFAULT_TAXONOMY

        data = np.asarray(array)
        palette = np.zeros((256, 4), dtype=np.uint8)
        for index, (_label_id, _name, colour) in enumerate(DEFAULT_TAXONOMY.labels):
            if index == 0:
                continue  # background stays transparent
            hexcol = colour.lstrip("#")
            try:
                r, g, b = (int(hexcol[i:i + 2], 16) for i in (0, 2, 4))
            except ValueError:
                continue
            palette[index] = (r, g, b, 200)
        palette[255] = (180, 180, 180, 200)  # "other" / unmapped
        return palette[np.clip(np.rint(np.nan_to_num(data).astype(float)).astype(int), 0, 255)]

    @staticmethod
    def _resize_rgba(src: np.ndarray, height: int, width: int) -> np.ndarray:
        if src.shape[:2] == (height, width):
            return src
        rows = (np.arange(height) * src.shape[0] / max(height, 1)).astype(np.intp)
        cols = (np.arange(width) * src.shape[1] / max(width, 1)).astype(np.intp)
        return src[rows[:, None], cols[None, :]]

    @staticmethod
    def _geometry_extent(overlay: dict[str, Any]) -> tuple[int, int]:
        """Canvas size covering every box/point in an overlay (no-base case)."""
        max_x = max_y = 2.0
        for entry in overlay.get("boxes", []) or []:
            box = entry.get("box") or []
            if len(box) >= 4:
                max_x = max(max_x, float(box[0]) + float(box[2]))
                max_y = max(max_y, float(box[1]) + float(box[3]))
        for entry in overlay.get("landmarks", []) or []:
            for point in entry.get("points") or []:
                try:
                    max_x = max(max_x, float(point[0]) + 1)
                    max_y = max(max_y, float(point[1]) + 1)
                except (IndexError, TypeError, ValueError):
                    continue
        return max(2, int(max_x + 1)), max(2, int(max_y + 1))

    @staticmethod
    def _paint_geometry_raster(
        composite: np.ndarray, overlay: dict[str, Any], sx: float, sy: float
    ) -> np.ndarray:
        """Rasterize boxes/landmarks *at this layer's turn* (list order)."""
        height, width = composite.shape[:2]
        green = np.array([63.0, 185.0, 80.0], dtype=np.float32)
        blue = np.array([76.0, 154.0, 255.0], dtype=np.float32)
        thickness = max(1, int(round(width / 800.0)))
        radius = max(1, int(round(width / 400.0)))

        def _set(px: int, py: int, colour: np.ndarray) -> None:
            if 0 <= px < width and 0 <= py < height:
                composite[py, px] = colour

        for entry in overlay.get("boxes", []) or []:
            box = entry.get("box") or []
            if len(box) < 4:
                continue
            x0, y0 = int(float(box[0]) * sx), int(float(box[1]) * sy)
            x1 = int((float(box[0]) + float(box[2])) * sx)
            y1 = int((float(box[1]) + float(box[3])) * sy)
            for t in range(thickness):
                for xx in range(max(0, x0), min(width, x1 + 1)):
                    _set(xx, y0 + t, green); _set(xx, y1 - t, green)
                for yy in range(max(0, y0), min(height, y1 + 1)):
                    _set(x0 + t, yy, green); _set(x1 - t, yy, green)
        for entry in overlay.get("landmarks", []) or []:
            pts = entry.get("points") or []
            for pair in entry.get("connectivity") or []:
                try:
                    a = pts[int(pair[0])]; b = pts[int(pair[1])]
                    ax, ay = float(a[0]) * sx, float(a[1]) * sy
                    bx, by = float(b[0]) * sx, float(b[1]) * sy
                except (IndexError, TypeError, ValueError):
                    continue
                steps = max(1, int(max(abs(bx - ax), abs(by - ay)) * 2))
                for s in range(steps + 1):
                    f = s / steps
                    _set(int(ax + (bx - ax) * f), int(ay + (by - ay) * f), blue)
            for point in pts:
                try:
                    px, py = int(float(point[0]) * sx), int(float(point[1]) * sy)
                except (IndexError, TypeError, ValueError):
                    continue
                for dy in range(-radius, radius + 1):
                    for dx in range(-radius, radius + 1):
                        if dx * dx + dy * dy <= radius * radius:
                            _set(px + dx, py + dy, blue)
        return composite

    def _update_composite_preview(self) -> None:
        """Slot entry point: never let a rendering error abort the app."""
        try:
            self._update_composite_preview_inner()
        except Exception as exc:  # noqa: BLE001
            log.exception("Composite preview failed")
            self.preview_window.setVisible(True)
            self.preview_title.setText("Preview — rendering failed")
            self.composite_view.show_message(f"Could not render preview: {exc}")
            self.status(f"Could not render composite preview: {exc}")

    def _update_composite_preview_inner(self) -> None:
        """Composite every selected result over the original image.

        Order is list order: the first selected result sits directly over
        the original, each subsequent one on top of the previous composite.
        Masks blend with their label alpha; images/fields blend at 55%;
        geometry (boxes/landmarks) is drawn on top; tables have no image
        representation and are named in the preview title. The Viewer tab
        is never touched.
        """
        ids = self._selected_ids()
        if not ids or self.results is None:
            self.preview_window.setVisible(False)
            return
        self.preview_window.setVisible(True)
        composite: np.ndarray | None = None
        base_array = None
        if self.load_asset_array is not None:
            try:
                base_array = self.load_asset_array(self.get_asset())
            except Exception:  # noqa: BLE001
                base_array = None
        if base_array is not None:
            composite = self._rgba_of(np.asarray(base_array))[:, :, :3].astype(np.float32)
        base_w = int(np.asarray(base_array).shape[1]) if base_array is not None else 0
        base_h = int(np.asarray(base_array).shape[0]) if base_array is not None else 0
        had_image = self.composite_view.has_pixmap()
        skipped: list[str] = []
        drawn = 0
        for aid in ids:
            try:
                art = self.results.get(aid)
                payload = self.results.load(aid)
            except Exception:  # noqa: BLE001
                skipped.append(aid[:12])
                continue
            label = str(art.metadata.get("label", art.produced_by or art.artifact_type))
            try:
                if isinstance(payload, np.ndarray):
                    if art.artifact_type == "mask":
                        layer = self._mask_rgba_of(payload)
                        factor = 0.7  # ~55% effective (palette alpha 200)
                    else:
                        layer = self._rgba_of(payload)
                        factor = 0.55
                    if composite is None and art.artifact_type != "mask":
                        composite = layer[:, :, :3].astype(np.float32)
                    else:
                        if composite is None:
                            # First layer is a mask: blend onto transparency
                            # instead of making the palette image opaque.
                            composite = np.zeros(layer.shape[:2] + (3,), dtype=np.float32)
                        layer = self._resize_rgba(layer, composite.shape[0], composite.shape[1])
                        alpha = (layer[:, :, 3:4].astype(np.float32) / 255.0) * factor
                        composite = layer[:, :, :3].astype(np.float32) * alpha + composite * (1.0 - alpha)
                    if base_w == 0:
                        base_w, base_h = composite.shape[1], composite.shape[0]
                    drawn += 1
                else:
                    overlay = _overlay_payload_from_result(payload)
                    if overlay is None:
                        skipped.append(label)
                        continue
                    if composite is None:
                        gw, gh = self._geometry_extent(overlay)
                        composite = np.zeros((gh, gw, 3), dtype=np.float32)
                        base_w, base_h = gw, gh
                    sx = composite.shape[1] / base_w if base_w else 1.0
                    sy = composite.shape[0] / base_h if base_h else 1.0
                    composite = self._paint_geometry_raster(composite, overlay, sx, sy)
                    drawn += 1
            except Exception as exc:  # noqa: BLE001 - one bad layer must not kill the rest
                log.warning("Composite layer %s failed: %s", aid, exc)
                skipped.append(label)
        title = f"Preview — {len(ids)} selected result(s) over original"
        if skipped:
            title += f" · no image preview: {', '.join(skipped)}"
        self.preview_title.setText(title)
        if drawn == 0 or composite is None:
            self.composite_view.show_message(
                "No drawable result selected — see detail pane below."
            )
            return
        image_array = np.clip(np.rint(composite), 0, 255).astype(np.uint8)
        from pecha.presentation.qt import QImage, QPixmap

        height, width = image_array.shape[:2]
        image = QImage(
            np.ascontiguousarray(image_array).data, width, height,
            image_array.strides[0], QImage.Format.Format_RGB888,
        ).copy()
        pixmap = QPixmap.fromImage(image)
        # Unscaled pixmap: the view handles fitting (and user zoom/pan).
        # Preserve the user's zoom/pan across selection changes.
        self.composite_view.set_pixmap(pixmap, reset_view=not had_image)


    def refresh(self) -> None:
        asset = self.get_asset()
        # Preserve the user's selection across rebuilds (asset switches and
        # unrelated phase-2 refresh events must not silently drop layers).
        previous_selected = self._selected_ids()
        previous_current = self._selected_id()
        self.list.clear()
        # A rebuild drops the old selection: hide the composite preview.
        self.preview_window.setVisible(False)
        self.composite_view.clear_image()
        self._reset_detail()
        if asset is None or self.results is None:
            return
        try:
            items = self.results.artifacts_for(asset.asset_id)
        except Exception:  # noqa: BLE001
            return
        restore_ids = set(previous_selected)
        for art in items:
            label = art.metadata.get("label", art.produced_by or art.artifact_type)
            text = f"{label} · {art.artifact_type} · {art.artifact_id[:20]}…"
            item = QListWidgetItem(text)
            item.setData(Qt.ItemDataRole.UserRole, art.artifact_id)
            self.list.addItem(item)
        if restore_ids:
            self.list.blockSignals(True)
            try:
                for row in range(self.list.count()):
                    item = self.list.item(row)
                    aid = str(item.data(Qt.ItemDataRole.UserRole))
                    if aid in restore_ids:
                        item.setSelected(True)
                    if aid == previous_current:
                        self.list.setCurrentRow(row)
            finally:
                self.list.blockSignals(False)
            self._update_composite_preview()

    def _show_detail(self) -> None:
        aid = self._selected_id()
        if not aid or self.results is None:
            self._reset_detail()
            return
        try:
            art = self.results.get(aid)
            lineage = self.results.lineage(aid)
        except Exception as exc:  # noqa: BLE001
            self._reset_detail()
            self.detail.setPlainText(str(exc))
            return
        label = str(art.metadata.get("label", art.produced_by or art.artifact_type))
        shape = "×".join(str(v) for v in art.shape) if art.shape else "—"
        self.caption.setText(f"{label} · {art.artifact_type} · {art.dtype or '—'} · {shape}")
        self.caption.setToolTip(art.artifact_id)
        self.detail.setPlainText(_format_provenance(art, lineage))
        try:
            payload = self.results.load(aid)
        except Exception as exc:  # noqa: BLE001
            self.text_view.setPlainText(f"Could not load result: {exc}")
            self.stacked.setCurrentWidget(self.text_view)
            return
        if isinstance(payload, np.ndarray):
            self._show_preview(payload, art)
        elif isinstance(payload, list) and payload and isinstance(payload[0], dict):
            self._show_table(payload)
        else:
            self.text_view.setPlainText(_format_result_payload(payload))
            self.stacked.setCurrentWidget(self.text_view)

    def _show_preview(self, array: np.ndarray, art: Any) -> None:
        from pecha.presentation.qt import QPixmap

        pixmap = None
        if art.artifact_type == "mask":
            from pecha.presentation.viewer import _label_map_pixmap

            item = _label_map_pixmap(array, int(array.shape[1]), int(array.shape[0]))
            if item is not None:
                pixmap = item.pixmap()
        if pixmap is None:
            qimage, _windowed = to_qimage(array)
            pixmap = QPixmap.fromImage(qimage)
        target_w = max(200, self.preview_label.width())
        target_h = max(120, self.preview_label.height())
        self.preview_label.setPixmap(pixmap.scaled(
            target_w, target_h, Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        ))
        self.preview_label.setToolTip(
            f"{art.artifact_type} preview — select result(s) to composite them over the original in the preview window below"
        )
        self.stacked.setCurrentWidget(self.preview_label)

    def _show_table(self, rows: list[dict[str, Any]]) -> None:
        columns: list[str] = []
        for row in rows:
            for key in row:
                if key not in columns:
                    columns.append(str(key))
        self.table_view.setColumnCount(len(columns))
        self.table_view.setHorizontalHeaderLabels(columns)
        self.table_view.setRowCount(len(rows))
        for r, row in enumerate(rows):
            for c, col in enumerate(columns):
                value = row.get(col, "")
                self.table_view.setItem(r, c, QTableWidgetItem(
                    f"{value:.6g}" if isinstance(value, float) else str(value)
                ))
        header = self.table_view.horizontalHeader()
        header.setStretchLastSection(True)
        self.stacked.setCurrentWidget(self.table_view)

    def _apply_operation(self) -> None:
        """Apply an operation whose input type matches the selected artifact.

        This is the manual path for non-image operations such as
        ``face.measure`` (Geometry input), which the Tools panel cannot run
        against the source image.
        """
        from pecha.application.image_tools.service import ProcessingRequest

        aid = self._selected_id()
        if not aid:
            self.status("Select an artifact first.")
            return
        if self.processing is None:
            self.status("Processing service unavailable.")
            return
        try:
            artifact = self.results.get(aid)
        except Exception as exc:  # noqa: BLE001
            _err(self, "Apply operation", exc)
            return
        compatible = [
            spec for spec in self.processing.operations.all()
            if spec.inputs and spec.inputs[0].value == artifact.artifact_type
        ]
        if not compatible:
            self.status(f"No operation accepts {artifact.artifact_type} input.")
            return
        labels = [f"{spec.display_name} ({spec.operation_id})" for spec in compatible]
        choice, ok = QInputDialog.getItem(
            self, "Apply operation", f"Operation for {artifact.artifact_type} input:",
            labels, editable=False,
        )
        if not ok:
            return
        spec = compatible[labels.index(choice)]
        task_id = self.processing.run(ProcessingRequest(
            asset_id=artifact.source_asset_id,
            operation_id=spec.operation_id,
            params=spec.params.defaults(),
            source_artifact_id=artifact.artifact_id,
        ))
        if task_id is not None:
            self.status(f"Applying {spec.display_name}…")

    def _view(self) -> None:
        """Toggle the current result in the composite preview.

        Deliberately stays inside the Results page: the Viewer tab is never
        switched to and receives no overlays from here.
        """
        item = self.list.currentItem()
        if item is None:
            self.status("Select an artifact first.")
            return
        self.list.blockSignals(True)
        try:
            if item.isSelected():
                item.setSelected(False)
            else:
                item.setSelected(True)
        finally:
            self.list.blockSignals(False)
        self._update_composite_preview()
        self._show_detail()  # keep detail pane in sync with the toggle

    def select_artifact(self, artifact_id: str) -> None:
        """Select (and preview) an artifact by id without touching the Viewer."""
        for row in range(self.list.count()):
            item = self.list.item(row)
            if str(item.data(Qt.ItemDataRole.UserRole)) == artifact_id:
                self.list.setCurrentRow(row)
                item.setSelected(True)
                return

    def _export(self) -> None:
        aid = self._selected_id()
        if not aid:
            self.status("Select an artifact first.")
            return
        try:
            art = self.results.get(aid)
            facial = bool(art.metadata.get("face_id"))
            if facial:
                answer = QMessageBox.question(
                    self, "Export facial data (PR-12)",
                    "This export contains facial-analysis data. The export will be "
                    "recorded in the project index with a notice.\n\nContinue?",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                    QMessageBox.StandardButton.Cancel,
                )
                if answer != QMessageBox.StandardButton.Yes:
                    return
            path, _ = QFileDialog.getSaveFileName(self, "Export artifact", self.results.default_filename(art))
            if not path:
                return
            dest = self.results.export(aid, Path(path), overwrite=True, facial=facial)
            if facial:
                Path(str(dest) + ".NOTICE.txt").write_text(
                    "Pecha facial-data export notice (PR-12)\n"
                    f"Artifact: {aid}\nExported with user confirmation.\n" + PROHIBITED_USE + "\n",
                    encoding="utf-8",
                )
            self.status(f"Exported {dest}")
        except Exception as exc:  # noqa: BLE001
            _err(self, "Export", exc)

    def _delete(self) -> None:
        aid = self._selected_id()
        if not aid:
            self.status("Select an artifact first.")
            return
        answer = QMessageBox.question(
            self, "Delete artifact",
            "Delete this derived artifact? Dependants become stale.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            self.results.delete(aid)
            self.refresh()
            self.status("Artifact deleted")
        except Exception as exc:  # noqa: BLE001
            _err(self, "Delete", exc)


# -------------------------------------------------------------- matrix inspector
def _cell_text(value: Any) -> str:
    """Exact stored-value text (no NumPy repr wrappers like ``np.uint8(3)``)."""
    if isinstance(value, np.ndarray):
        return ",".join(_cell_text(v) for v in value)
    item = value.item() if hasattr(value, "item") else value
    if isinstance(item, float):
        return repr(item)
    return str(item)


class MatrixInspector(QWidget):
    """FR-018: virtualised page view of exact stored values."""

    PAGE_W, PAGE_H = 50, 25

    def __init__(
        self,
        load_array: Callable[[Any], np.ndarray | None],
        get_asset: Callable[[], Any],
        status: Callable[[str], None],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.load_array = load_array
        self.get_asset = get_asset
        self.status = status
        self._array: np.ndarray | None = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)
        self.info_label = QLabel("Select an image.")
        self.info_label.setWordWrap(True)
        # Two compact rows instead of one long row: a single row forced a
        # ~640 px minimum width on the whole central area, which prevented
        # the side docks from ever widening (e.g. the Tools panel).
        controls = QVBoxLayout()
        controls.setSpacing(6)
        coord_row = QHBoxLayout()
        coord_row.setSpacing(6)
        self.x_spin = QSpinBox(); self.x_spin.setRange(0, 10**9); self.x_spin.setValue(0)
        self.x_spin.setFixedWidth(110)
        self.y_spin = QSpinBox(); self.y_spin.setRange(0, 10**9); self.y_spin.setValue(0)
        self.y_spin.setFixedWidth(110)
        self.chan_combo = QComboBox(); self.chan_combo.addItem("All channels")
        self.chan_combo.setMinimumWidth(90)
        self.chan_combo.setMaximumWidth(150)
        for name, w in (("X", self.x_spin), ("Y", self.y_spin)):
            _lbl = QLabel(name); _lbl.setFixedWidth(14); _lbl.setToolTip(f"Page origin {name.lower()} coordinate")
            coord_row.addWidget(_lbl); coord_row.addWidget(w)
        coord_row.addWidget(self.chan_combo)
        coord_row.addStretch(1)
        action_row = QHBoxLayout()
        action_row.setSpacing(6)
        go = QPushButton("Go"); go.setToolTip("Show the page at the X/Y origin"); go.clicked.connect(self._render)
        exp = QPushButton("Export page CSV…"); exp.setToolTip("Export the visible page as CSV + metadata sidecar"); exp.clicked.connect(self._export)
        action_row.addWidget(go); action_row.addWidget(exp)
        action_row.addStretch(1)
        controls.addLayout(coord_row)
        controls.addLayout(action_row)
        self.table = QTableWidget()
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        header = self.table.horizontalHeader()
        header.setDefaultSectionSize(105)
        self.table.verticalHeader().setDefaultSectionSize(24)
        self.table.setMinimumHeight(48)
        self.table.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        layout.addWidget(self.info_label)
        layout.addLayout(controls)
        layout.addWidget(self.table, 1)

    def set_asset(self, asset: Any) -> None:
        self._array = None
        if asset is None:
            self.info_label.setText("Select an image.")
            self.table.setRowCount(0); self.table.setColumnCount(0)
            return
        try:
            self._array = self.load_array(asset)
        except Exception as exc:  # noqa: BLE001
            self.info_label.setText(f"Could not read image: {exc}")
            return
        if self._array is None:
            return
        self.chan_combo.clear(); self.chan_combo.addItem("All channels")
        if self._array.ndim == 3:
            for c in range(self._array.shape[2]):
                self.chan_combo.addItem(f"Channel {c}")
        self.info_label.setText(
            f"Shape {self._array.shape} · dtype {self._array.dtype} · "
            f"page {self.PAGE_W}×{self.PAGE_H} (visible slice only)"
        )
        self._render()

    def _page(self) -> tuple[np.ndarray, int, int] | None:
        """Return (page, actual_x0, actual_y0) — clamped origin actually shown."""
        if self._array is None:
            return None
        h, w = self._array.shape[:2]
        x = min(self.x_spin.value(), max(0, w - 1))
        y = min(self.y_spin.value(), max(0, h - 1))
        page = self._array[y:y + self.PAGE_H, x:x + self.PAGE_W]
        idx = self.chan_combo.currentIndex()
        if page.ndim == 3 and idx > 0 and idx - 1 < page.shape[2]:
            page = page[..., idx - 1]
        return page, x, y

    def _render(self) -> None:
        got = self._page()
        if got is None:
            return
        page, x0, y0 = got
        rows, cols = page.shape[:2]
        self.table.setRowCount(rows); self.table.setColumnCount(cols)
        self.table.setVerticalHeaderLabels([str(y0 + r) for r in range(rows)])
        self.table.setHorizontalHeaderLabels(
            [str(x0 + c) for c in range(cols)])
        for r in range(rows):
            for c in range(cols):
                self.table.setItem(r, c, QTableWidgetItem(_cell_text(page[r, c])))

    def _export(self) -> None:
        got = self._page()
        if got is None:
            self.status("Select an image first, then export a matrix page.")
            return
        page, x0, y0 = got
        path, _ = QFileDialog.getSaveFileName(self, "Export matrix page", "matrix_page.csv")
        if not path:
            return
        try:
            with open(path, "w", encoding="utf-8", newline="") as fh:
                writer = csv.writer(fh)
                writer.writerow(["y \\ x"] + [str(x0 + c) for c in range(page.shape[1])])
                for r in range(page.shape[0]):
                    row = [_cell_text(page[r, c]) for c in range(page.shape[1])]
                    writer.writerow([str(y0 + r)] + row)
            Path(path + ".meta.json").write_text(json.dumps({
                "shape": list(self._array.shape), "dtype": str(self._array.dtype),
                "origin": [x0, y0],
                "channel": self.chan_combo.currentText(), "convention": "pecha.corner.v1",
            }, indent=2), encoding="utf-8")
        except OSError as exc:
            self.status(f"Matrix export failed: {exc}")
            return
        self.status(f"Matrix page exported to {path}")


# ------------------------------------------------------------------- facial
class FacialPanel(QWidget):
    """FR-023..FR-026, FR-031, PR-01..PR-13."""

    def __init__(
        self,
        service: Any,
        get_asset: Callable[[], Any],
        results: Any,
        status: Callable[[str], None],
        project_service: Any | None = None,
        on_overlays: Callable[[dict[str, Any]], None] | None = None,
        processing: Any | None = None,
        biometrics: Any | None = None,
        coordinator: Any | None = None,
        on_open_image: Callable[[Any], None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.service = service
        self.get_asset = get_asset
        self.results = results
        self.status = status
        self.projects = project_service
        self.on_overlays = on_overlays
        self.processing = processing
        self.biometrics = biometrics
        self.coordinator = coordinator
        self.on_open_image = on_open_image
        self._bio_pending: dict[str, Any] = {}
        if self.coordinator is not None:
            try:
                self.coordinator.task_finished.connect(self._bio_task_finished)
                self.coordinator.task_failed.connect(self._bio_task_failed)
            except Exception:  # noqa: BLE001 - test doubles may lack signals
                pass
        self._records: dict[str, Any] = {"faces": [], "landmarks": [], "measurements": []}

        content = QWidget()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(content)
        scroll.setMinimumWidth(280)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(6, 6, 6, 6)
        outer.setSpacing(6)
        outer.addWidget(scroll)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)
        self.consent_label = QLabel("Facial analysis is disabled for this project (opt-in).")
        self.consent_label.setWordWrap(True)
        enable = QPushButton("Enable…")
        enable.setToolTip("Enable facial analysis for this project (opt-in consent)")
        enable.clicked.connect(self._enable)
        disable = QPushButton("Disable")
        disable.setToolTip("Disable facial analysis (existing records are kept)")
        disable.clicked.connect(self._disable)
        row = QHBoxLayout(); row.addWidget(enable); row.addWidget(disable); row.addStretch(1)
        layout.addWidget(self.consent_label); layout.addLayout(row)

        self.threshold = QSlider(Qt.Orientation.Horizontal)
        self.threshold.setRange(0, 100); self.threshold.setValue(0)
        self.threshold.setToolTip("Confidence threshold filtering (re-filters without re-running inference)")
        self._thr_value = QLabel("0%")
        self._thr_value.setFixedWidth(36)
        self._thr_value.setAlignment(Qt.AlignmentFlag.AlignRight)
        self._thr_value.setToolTip("Minimum confidence shown in the face list")
        self.threshold.valueChanged.connect(self._on_threshold)
        detect = QPushButton("Detect faces")
        detect.setToolTip("Detect faces and derive landmarks, masks and measurements (model predictions)")
        detect.clicked.connect(self._analyse)
        refresh_btn = QPushButton("Refresh")
        refresh_btn.setToolTip("Reload facial records for the selected image")
        refresh_btn.clicked.connect(lambda _checked=False: self.refresh())
        _thr_row = QHBoxLayout()
        _thr_lbl = QLabel("Confidence")
        _thr_lbl.setFixedWidth(84)
        _thr_lbl.setToolTip("Minimum confidence shown in the face list (re-filters without re-running inference)")
        _thr_row.addWidget(_thr_lbl)
        _thr_row.addStretch(1)
        _thr_row.addWidget(self._thr_value)
        layout.addLayout(_thr_row)
        layout.addWidget(self.threshold)
        self.threshold_note = QLabel("")
        self.threshold_note.setWordWrap(True)
        self.threshold_note.setStyleSheet("color: #8a939d;")
        layout.addWidget(self.threshold_note)
        _detect_row = QHBoxLayout()
        _detect_row.setSpacing(6)
        _detect_row.addWidget(detect, 1)
        _detect_row.addWidget(refresh_btn)
        layout.addLayout(_detect_row)
        # Detector availability is shown proactively: previously a missing
        # [opencv] extra silently produced "0 faces" on every image.
        self.detector_note = QLabel("")
        self.detector_note.setWordWrap(True)
        self.detector_note.setStyleSheet("color: #e0a94a;")
        layout.addWidget(self.detector_note)

        # Viewer overlay controls (boxes / landmarks / mask drawn on the image)
        self.show_boxes = QCheckBox("Boxes")
        self.show_boxes.setChecked(True)
        self.show_boxes.setToolTip("Draw face boxes on the image (green = model, dashed amber = manual/reviewed)")
        self.show_landmarks = QCheckBox("Landmarks")
        self.show_landmarks.setChecked(True)
        self.show_landmarks.setToolTip("Draw landmark points and connections for the selected face")
        self.show_mask = QCheckBox("Mask")
        self.show_mask.setChecked(True)
        self.show_mask.setToolTip("Draw the facial component mask for the selected face")
        for _cb in (self.show_boxes, self.show_landmarks, self.show_mask):
            _cb.toggled.connect(lambda _v: self._push_overlays())
        _ov_row = QHBoxLayout()
        _ov_row.setSpacing(10)
        for _cb in (self.show_boxes, self.show_landmarks, self.show_mask):
            _ov_row.addWidget(_cb)
        _ov_row.addStretch(1)
        layout.addLayout(_ov_row)
        self.mask_opacity = QSlider(Qt.Orientation.Horizontal)
        self.mask_opacity.setRange(10, 100)
        self.mask_opacity.setValue(55)
        self.mask_opacity.setToolTip("Mask overlay opacity")
        self.mask_opacity.valueChanged.connect(lambda _v: self._push_overlays())
        _op_row = QHBoxLayout()
        _op_lbl = QLabel("Mask opacity")
        _op_lbl.setFixedWidth(84)
        _op_lbl.setToolTip("Opacity of the facial component mask overlay")
        _op_row.addWidget(_op_lbl)
        _op_row.addWidget(self.mask_opacity, 1)
        layout.addLayout(_op_row)

        self.faces = QListWidget()
        self.faces.setMinimumHeight(70)
        self.faces.currentItemChanged.connect(lambda _c, _p: self._render_detail())
        layout.addWidget(self.faces, 1)
        self.lm_table = QTableWidget(); self.lm_table.setColumnCount(4)
        self.lm_table.setMinimumHeight(90)
        self.lm_table.setHorizontalHeaderLabels(["#", "x", "y", "confidence"])
        layout.addWidget(self.lm_table, 1)
        self.meas_table = QTableWidget(); self.meas_table.setColumnCount(3)
        self.meas_table.setMinimumHeight(70)
        self.meas_table.setHorizontalHeaderLabels(["Measurement", "Value", "Unit"])
        layout.addWidget(self.meas_table)

        btns = QVBoxLayout()
        for pair in ((("Delete face…", self._delete_face, "Delete this face, its landmarks, masks and measurements"), ("Delete image…", self._delete_image, "Delete all facial data for this image")),
                     (("Delete all…", self._delete_project, "Delete ALL facial data in this project"), ("Export landmarks…", self._export_landmarks, "Export landmark coordinates (PR-12: confirmation + notice)"))):
            row = QHBoxLayout()
            for text, slot, tip in pair:
                b = QPushButton(text); b.setToolTip(tip); b.clicked.connect(slot); row.addWidget(b, 1)
            btns.addLayout(row)
        extract_btn = QPushButton("Extract selected face")
        extract_btn.setToolTip("Crop the selected face (10% margin) into a derived image with a coordinate transform to the source")
        extract_btn.clicked.connect(self._extract_face)
        btns.addWidget(extract_btn)
        layout.addLayout(btns)

        # ------------------------------------------------ biometric recognition
        bio_title = QLabel("<b>Biometric recognition</b> (encrypted gallery)")
        bio_title.setToolTip(
            "Enrol faces into this project's passphrase-encrypted gallery, then "
            "verify (1:1) or identify (1:N) a selected face. Scores are cosine "
            "similarities — model predictions, not proof of identity."
        )
        layout.addWidget(bio_title)
        self.bio_persons = QLabel("No enrolled persons.")
        self.bio_persons.setWordWrap(True)
        self.bio_persons.setStyleSheet("color: #8a939d;")
        layout.addWidget(self.bio_persons)
        _bio_thr = QHBoxLayout()
        _bio_thr.addWidget(QLabel("Match threshold"))
        self.bio_threshold = QDoubleSpinBox()
        self.bio_threshold.setRange(-1.0, 1.0)
        self.bio_threshold.setSingleStep(0.05)
        self.bio_threshold.setValue(0.40)
        self.bio_threshold.setDecimals(2)
        self.bio_threshold.setToolTip(
            "Cosine-similarity threshold (default 0.40 for ArcFace-style models; "
            "calibrate on your own authorised data)"
        )
        _bio_thr.addWidget(self.bio_threshold)
        _bio_thr.addStretch(1)
        layout.addLayout(_bio_thr)
        for _texts, _slot, _tip in (
            (("Unlock gallery…",), self._bio_unlock, "Unlock the encrypted biometric gallery with its passphrase"),
            (("Enrol selected face…",), self._bio_enrol, "Create a person entry / add this face as a template"),
            (("Verify selected…",), self._bio_verify, "1:1 check of the selected face against one enrolled person"),
            (("Identify selected",), self._bio_identify, "1:N search of the selected face in the gallery"),
            (("Delete person…",), self._bio_delete_person, "Delete a person and all their templates (vectors purged at next unlock if locked)"),
        ):
            _b = QPushButton(_texts[0])
            _b.setToolTip(_tip)
            _b.clicked.connect(_slot)
            layout.addWidget(_b)
        self.bio_result = QLabel("")
        self.bio_result.setWordWrap(True)
        layout.addWidget(self.bio_result)
        _ts_title = QLabel("<b>Matching test set</b> (separate from Library)")
        _ts_title.setToolTip(
            "Import local images as a test set, then match every image against "
            "one reference (enrolled person or a single library face). "
            "Best-scoring face per image wins; results are saved per run."
        )
        layout.addWidget(_ts_title)
        self.bio_testset_combo = QComboBox()
        self.bio_testset_combo.setToolTip("Imported matching test sets")
        layout.addWidget(self.bio_testset_combo)
        for _text, _slot, _tip in (
            (("Import test set…",), self._bio_import_testset, "Import image files or a folder as a new matching test set (copied into the project, kept out of the Library)"),
            (("Run matching test…",), self._bio_run_matching, "Match every test-set image against an enrolled person or the selected library face"),
            (("Delete test set…",), self._bio_delete_testset, "Delete the selected test set, its image copies and its runs"),
        ):
            _b = QPushButton(_text[0])
            _b.setToolTip(_tip)
            _b.clicked.connect(_slot)
            layout.addWidget(_b)
        # Matching-test outcome: summary header + ranked, colour-coded table
        # (replaces the old squeezed plain-text list in ``bio_result``).
        self.bio_match_summary = QLabel("")
        self.bio_match_summary.setWordWrap(True)
        self.bio_match_summary.setStyleSheet("font-weight: 700; font-size: 13px;")
        self.bio_match_summary.setVisible(False)
        layout.addWidget(self.bio_match_summary)
        self.bio_match_table = QTableWidget(0, 5)
        self.bio_match_table.setHorizontalHeaderLabels(["#", "Image", "Score", "Verdict", "Faces"])
        self.bio_match_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.bio_match_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.bio_match_table.verticalHeader().setVisible(False)
        self.bio_match_table.setMinimumHeight(150)
        self.bio_match_table.setToolTip(
            "Matching-test results ranked by score (descending). "
            "Double-click a row to open that test image in the Viewer."
        )
        _mhh = self.bio_match_table.horizontalHeader()
        _mhh.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        _mhh.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        _mhh.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        _mhh.setSectionResizeMode(3, QHeaderView.ResizeMode.Fixed)
        _mhh.setSectionResizeMode(4, QHeaderView.ResizeMode.Fixed)
        self.bio_match_table.setColumnWidth(0, 34)
        self.bio_match_table.setColumnWidth(2, 72)
        self.bio_match_table.setColumnWidth(3, 118)
        self.bio_match_table.setColumnWidth(4, 56)
        self.bio_match_table.itemDoubleClicked.connect(self._bio_open_match_row)
        self.bio_match_table.setVisible(False)
        layout.addWidget(self.bio_match_table)
        note = QLabel(
            "Measurements are 2D image-plane quantities affected by pose and "
            "perspective; they are not attributes or identity. Model output is "
            "shown as prediction, never verified fact."
        )
        note.setWordWrap(True); note.setStyleSheet("color: #8a939d;")
        layout.addWidget(note)

    # ---------------------------------------------------------------- consent
    def _enabled(self) -> bool:
        try:
            return bool(self.service.enabled)
        except Exception:  # noqa: BLE001
            return False

    def refresh(self) -> None:
        self.consent_label.setText(
            "Facial analysis: enabled (local only)"
            if self._enabled() else
            "Facial analysis: disabled (opt-in required)"
        )
        self.consent_label.setToolTip(INTENDED_USE + " " + PROHIBITED_USE)
        try:
            _entries = self._bio_person_entries()
            _lock = "" if (self.biometrics is not None and self.biometrics.unlocked) else " (gallery locked)"
            self.bio_persons.setText(
                ("Persons: " + ", ".join(
                    f"{e.get('display_name', e['person_id'])} ({e.get('templates', 0)}t)"
                    for e in _entries
                ) + _lock) if _entries else "No enrolled persons."
            )
        except Exception:  # noqa: BLE001
            pass
        try:
            _dets = {d.get("detector_id"): d for d in self.service.detectors()}
            _haar = _dets.get("pecha.haar.cascade") or {}
            self.detector_note.setText(
                "" if _haar.get("available") else
                "Automatic detection unavailable: OpenCV ([opencv] extra) is not "
                "installed — run ./setup-env.sh or pip install -e '.[opencv]'. "
                "Alternatively run an admitted ONNX detector in ML/DL Studio."
            )
        except Exception:  # noqa: BLE001
            self.detector_note.setText("")
        asset = self.get_asset()
        project_open = self.projects is not None and self.projects.project is not None
        if asset is None or not project_open:
            self._records = {"faces": [], "landmarks": [], "measurements": [], "segmentations": []}
        elif self._enabled():
            try:
                self._records = self.service.records_for(asset.asset_id)
            except Exception:  # noqa: BLE001
                self._records = {"faces": [], "landmarks": [], "measurements": []}
        self._render_faces()
        self._render_detail()
        try:
            self._bio_refresh_test_sets()
        except Exception:  # noqa: BLE001 - panel may be partially built in tests
            pass

    def _enable(self) -> None:
        if FacialConsentDialog(self).exec() != QDialog.DialogCode.Accepted:
            return
        try:
            self.service.enable()
            self.refresh()
            self.status("Facial analysis enabled")
        except Exception as exc:  # noqa: BLE001
            _err(self, "Enable facial analysis", exc)

    def _disable(self) -> None:
        try:
            self.service.disable()
            if self.biometrics is not None:
                self.biometrics.lock()
            self.refresh()
        except Exception as exc:  # noqa: BLE001
            _err(self, "Disable", exc)

    def _analyse(self) -> None:
        asset = self.get_asset()
        if asset is None:
            QMessageBox.information(self, "Facial analysis", "Select an image first.")
            return
        if not self._enabled():
            # Opt-in flow (PR-01/PR-02): offer consent instead of failing.
            if FacialConsentDialog(self).exec() != QDialog.DialogCode.Accepted:
                self.status("Facial analysis remains disabled (opt-in not accepted).")
                return
            try:
                self.service.enable()
            except Exception as exc:  # noqa: BLE001
                _err(self, "Enable facial analysis", exc)
                return
            self.refresh()
        try:
            faces = self.service.analyse(asset)
            self.refresh()
            if faces:
                self.status(f"Facial analysis complete: {len(faces)} face(s) (model predictions)")
            else:
                self.status(
                    "Facial analysis complete: 0 face(s) — the Haar frontal/profile "
                    "detector only finds upright faces at sufficient size; try "
                    "ML/DL Studio with a detected/landmark ONNX model on this image."
                )
        except Exception as exc:  # noqa: BLE001
            _err(self, "Facial analysis", exc)

    def _on_threshold(self, value: int) -> None:
        self._thr_value.setText(f"{value}%")
        self._render_faces()

    def _filtered_faces(self) -> list[dict[str, Any]]:
        thr = self.threshold.value() / 100.0
        # Unscored faces (Haar/manual detectors return no confidence) are
        # always shown: hiding every default-detector face above 0% would
        # leave nothing selectable to enrol/verify. The note under the
        # slider explains this; scored (ONNX) faces are filtered normally.
        return [f for f in self._records.get("faces", [])
                if f.get("score") is None or float(f["score"]) >= thr]

    def select_face_by_id(self, face_id: str) -> bool:
        """Select a face in the list (e.g. from clicking its viewer overlay)."""
        for row in range(self.faces.count()):
            item = self.faces.item(row)
            if str(item.data(Qt.ItemDataRole.UserRole)) == face_id:
                self.faces.setCurrentRow(row)
                return True
        return False

    def _render_faces(self) -> None:
        current = self._selected_face_id()
        self.faces.clear()
        _unscored = any(f.get("score") is None for f in self._records.get("faces", []))
        self.threshold_note.setText(
            "Haar/manual faces carry no confidence score and are always shown; "
            "the slider filters scored (ONNX) faces only."
            if _unscored else ""
        )
        for face in self._filtered_faces():
            box = face.get("box_reviewed") or face.get("box_model") or [0, 0, 0, 0]
            score = face.get("score")
            item = QListWidgetItem(
                f"{face['face_id'][:18]}… · box {[round(float(v), 1) for v in box]}"
                f" · {face.get('review_status','unreviewed')}"
                + (f" · score {float(score):.2f}" if score is not None else "")
            )
            item.setData(Qt.ItemDataRole.UserRole, face["face_id"])
            self.faces.addItem(item)
            if face["face_id"] == current:
                self.faces.setCurrentItem(item)
        if self.faces.count() and self.faces.currentItem() is None:
            self.faces.setCurrentRow(0)
        self._render_detail()

    def _selected_face_id(self) -> str | None:
        item = self.faces.currentItem()
        return str(item.data(Qt.ItemDataRole.UserRole)) if item else None

    def _render_detail(self) -> None:
        fid = self._selected_face_id()
        self.lm_table.setRowCount(0); self.meas_table.setRowCount(0)
        if not fid:
            self._push_overlays()  # clear stale overlays from the previous asset
            return
        for rec in self._records.get("landmarks", []):
            if rec.get("face_id") != fid:
                continue
            pts = rec.get("points", []); conf = rec.get("confidence", [])
            self.lm_table.setRowCount(len(pts))
            for i, p in enumerate(pts):
                self.lm_table.setItem(i, 0, QTableWidgetItem(str(i)))
                self.lm_table.setItem(i, 1, QTableWidgetItem(f"{float(p[0]):.2f}"))
                self.lm_table.setItem(i, 2, QTableWidgetItem(f"{float(p[1]):.2f}"))
                self.lm_table.setItem(i, 3, QTableWidgetItem(f"{float(conf[i]):.3f}" if i < len(conf) else ""))
        self._push_overlays()
        for rec in self._records.get("measurements", []):
            if rec.get("face_id") != fid:
                continue
            values = rec.get("measurements", {}); units = rec.get("units", {})
            self.meas_table.setRowCount(len(values))
            for r, (name, value) in enumerate(sorted(values.items())):
                self.meas_table.setItem(r, 0, QTableWidgetItem(name))
                self.meas_table.setItem(r, 1, QTableWidgetItem(f"{float(value):.6g}"))
                self.meas_table.setItem(r, 2, QTableWidgetItem(str(units.get(name, ""))))

    # ---------------------------------------------------------------- overlays
    def _push_overlays(self) -> None:
        """Send the current faces/landmarks/mask to the viewer overlay layer."""
        if self.on_overlays is None:
            return
        selected = None
        try:
            selected = self._selected_face_id()
        except Exception:
            selected = None
        boxes = []
        if self.show_boxes.isChecked():
            for face in self._filtered_faces():
                box = face.get("box_reviewed") or face.get("box_model")
                if not box:
                    continue
                score = face.get("score")
                label = f"Face {len(boxes) + 1}"
                if score is not None:
                    label += f" · {float(score):.2f}"
                boxes.append({
                    "box": [float(v) for v in box[:4]],
                    "face_id": face.get("face_id", ""),
                    "source": "manual" if face.get("box_reviewed") else "model",
                    "selected": face.get("face_id") == selected,
                    "label": label,
                })
        landmarks = []
        if self.show_landmarks.isChecked() and selected:
            from pecha.domain.facial.schemas import DEFAULT_LANDMARK_SCHEMAS

            for rec in self._records.get("landmarks", []):
                if rec.get("face_id") != selected:
                    continue
                schema = DEFAULT_LANDMARK_SCHEMAS.get(str(rec.get("schema_id", "")))
                from pecha.domain.facial.measurements import region_recipes

                _schema_id = str(rec.get("schema_id", ""))
                landmarks.append({
                    "points": rec.get("points", []),
                    "connectivity": [list(edge) for edge in schema.connectivity] if schema else [],
                    "schema_id": _schema_id,
                    "regions": region_recipes(_schema_id),
                    "show_region_labels": _schema_id not in ("", "pecha.lm5"),
                })
        mask = None
        if self.show_mask.isChecked() and selected and self.results is not None:
            for seg in self._records.get("segmentations", []):
                if seg.get("face_id") != selected:
                    continue
                try:
                    mask = self.results.load(seg["label_map_artifact_id"])
                except Exception:
                    mask = None
                break
        try:
            self.on_overlays({
                "boxes": boxes,
                "landmarks": landmarks,
                "mask": mask,
                "mask_opacity": self.mask_opacity.value() / 100.0,
            })
        except Exception:
            pass

    def _extract_face(self) -> None:
        """Crop the selected face into a derived image (face.extract)."""
        from pecha.application.image_tools.service import ProcessingRequest

        fid = self._selected_face_id()
        face = next((f for f in self._records.get("faces", []) if f.get("face_id") == fid), None)
        asset = self.get_asset()
        if face is None or asset is None:
            QMessageBox.information(self, "Extract face", "Select a face first.")
            return
        if self.processing is None:
            self.status("Processing service unavailable.")
            return
        box = face.get("box_reviewed") or face.get("box_model")
        if not box:
            QMessageBox.information(self, "Extract face", "The selected face has no box.")
            return
        x, y, w, h = (float(v) for v in box[:4])
        task_id = self.processing.run(ProcessingRequest(
            asset_id=asset.asset_id,
            operation_id="face.extract",
            params={"x": int(x), "y": int(y), "width": int(w), "height": int(h),
                    "margin": 0.1, "square": False},
            label=f"Face crop {fid[:8]}",
        ))
        if task_id is not None:
            self.status("Extracting face region…")

    # ------------------------------------------------------- biometric recognition
    def _bio_threshold_value(self) -> float:
        return float(self.bio_threshold.value())

    def _bio_task_finished(self, task_id: str, result: Any) -> None:
        callback = self._bio_pending.pop(task_id, None)
        if callback is not None:
            callback(result)

    def _bio_task_failed(self, task_id: str, message: str) -> None:
        callback = self._bio_pending.pop(task_id, None)
        if callback is not None:
            self.status(f"Biometric operation failed: {message}")
            _err(self, "Biometric operation", RuntimeError(message))

    def _bio_submit(self, kind: str, fn: Any, on_done: Any) -> None:
        """Run a biometric operation on the coordinator (never the GUI thread)."""
        if self.coordinator is None:
            try:
                on_done(fn())
            except Exception as exc:  # noqa: BLE001
                _err(self, "Biometric operation", exc)
            return

        def _job(_token: Any, progress: Any = None) -> Any:
            try:
                return fn(progress)
            except TypeError:
                return fn()

        task_id = self.coordinator.submit(kind, _job, priority=0)
        self._bio_pending[task_id] = on_done
        self.status("Biometric operation queued — see Tasks")

    def _bio_person_entries(self) -> list[dict[str, Any]]:
        if self.biometrics is None:
            return []
        try:
            return self.biometrics.list_persons()
        except Exception:  # noqa: BLE001 - no project open etc.
            return []

    @staticmethod
    def _bio_person_label(entry: dict[str, Any]) -> str:
        """Unique chooser label: display names may collide, ids cannot."""
        name = entry.get('display_name', entry.get('person_id', ''))
        stale = ""
        if entry.get('templates', 0) and not entry.get('current_model_templates', 0):
            stale = ", stale model — re-enrol"
        return f"{name} ({entry.get('templates', 0)} templates{stale}) [{str(entry.get('person_id', ''))[:8]}]"

    def _bio_selected_face(self) -> str | None:
        fid = self._selected_face_id()
        if not fid:
            QMessageBox.information(self, "Biometric recognition", "Select a face first (run Detect faces).")
            self.status("No face selected — select a face first.")
        return fid

    def _bio_unlock(self) -> None:
        if self.biometrics is None:
            self.status("Biometric service unavailable.")
            return
        if self.biometrics.unlocked:
            self.biometrics.lock()
            self.refresh()
            self.status("Biometric gallery locked")
            return
        text, ok = QInputDialog.getText(
            self, "Unlock biometric gallery", "Gallery passphrase:",
            QLineEdit.EchoMode.Password,
        )
        if not ok or not text:
            return
        try:
            self.biometrics.unlock(text)
            self.refresh()
            self.status("Biometric gallery unlocked")
        except Exception as exc:  # noqa: BLE001
            _err(self, "Unlock gallery", exc)

    def _bio_enrol(self) -> None:
        if self.biometrics is None:
            self.status("Biometric service unavailable.")
            return
        fid = self._bio_selected_face()
        if not fid:
            return
        entries = self._bio_person_entries()
        names = ["＋ New person…"] + [self._bio_person_label(e) for e in entries]
        choice, ok = QInputDialog.getItem(
            self, "Enrol selected face", "Person:", names, 0, False
        )
        if not ok:
            return
        try:
            if choice.startswith("＋"):
                name, ok_name = QInputDialog.getText(self, "New person", "Display name:")
                if not ok_name or not name.strip():
                    return
                template = self.biometrics.enroll_person(name.strip(), fid)
            else:
                index = names.index(choice) - 1
                template = self.biometrics.enroll_face(entries[index]["person_id"], fid)
            self.bio_result.setText(
                f"Enrolled template {template.template_id} "
                f"({template.embedding_dim}-dim, {template.model_id})"
            )
            self.refresh()
        except Exception as exc:  # noqa: BLE001
            _err(self, "Enrol face", exc)

    def _bio_choose_person(self, title: str) -> dict[str, Any] | None:
        entries = self._bio_person_entries()
        if not entries:
            QMessageBox.information(self, title, "No persons enrolled yet — enrol a face first.")
            return None
        names = [self._bio_person_label(e) for e in entries]
        choice, ok = QInputDialog.getItem(self, title, "Person:", names, 0, False)
        if not ok:
            return None
        return entries[names.index(choice)]

    def _bio_verify(self) -> None:
        if self.biometrics is None:
            self.status("Biometric service unavailable.")
            return
        fid = self._bio_selected_face()
        if not fid:
            return
        entry = self._bio_choose_person("Verify selected face")
        if entry is None:
            return
        try:
            result = self.biometrics.verify_face_against_person(
                fid, entry["person_id"], threshold=self._bio_threshold_value()
            )
            text = (
                f"Verify vs {entry.get('display_name', entry['person_id'])}: "
                f"{result.decision} — cosine {result.score:.3f} (threshold {result.threshold:.2f})"
            )
            self.bio_result.setText(text)
            self.status(text)
        except Exception as exc:  # noqa: BLE001
            _err(self, "Verify face", exc)

    def _bio_identify(self) -> None:
        if self.biometrics is None:
            self.status("Biometric service unavailable.")
            return
        fid = self._bio_selected_face()
        if not fid:
            return
        try:
            candidates = self.biometrics.identify_face(
                fid, threshold=self._bio_threshold_value(), top_k=5
            )
            text = (
                "Identification candidates:\n"
                + "\n".join(f"• {c.display_name} — {c.score:.3f}" for c in candidates)
                if candidates
                else "Identification: no candidate at/above threshold."
            )
            self.bio_result.setText(text)
            self.status(text.splitlines()[0])
        except Exception as exc:  # noqa: BLE001
            _err(self, "Identify face", exc)

    def _bio_delete_person(self) -> None:
        if self.biometrics is None:
            self.status("Biometric service unavailable.")
            return
        entry = self._bio_choose_person("Delete person")
        if entry is None:
            return
        name = entry.get("display_name", entry["person_id"])
        if not self._confirm_delete(
            f"Delete person '{name}' and all {entry.get('templates', 0)} template(s)? "
            "This cannot be undone."
        ):
            return
        try:
            self.biometrics.delete_person(entry["person_id"])
            self.bio_result.setText(f"Deleted person {name}.")
            self.refresh()
        except Exception as exc:  # noqa: BLE001
            _err(self, "Delete person", exc)

    # ------------------------------------------------------- matching test sets
    def _bio_refresh_test_sets(self) -> None:
        if self.biometrics is None:
            return
        current = self.bio_testset_combo.currentData()
        entries = []
        try:
            entries = self.biometrics.list_test_sets()
        except Exception:  # noqa: BLE001 - no project open
            entries = []
        self.bio_testset_combo.blockSignals(True)
        self.bio_testset_combo.clear()
        for entry in entries:
            self.bio_testset_combo.addItem(
                f"{entry.get('name', entry['test_set_id'])} ({entry.get('image_count', 0)} images)",
                entry["test_set_id"],
            )
        for index in range(self.bio_testset_combo.count()):
            if self.bio_testset_combo.itemData(index) == current:
                self.bio_testset_combo.setCurrentIndex(index)
                break
        self.bio_testset_combo.blockSignals(False)

    def _bio_current_test_set_id(self) -> str | None:
        data = self.bio_testset_combo.currentData()
        return str(data) if data else None

    def _bio_import_testset(self) -> None:
        if self.biometrics is None:
            self.status("Biometric service unavailable.")
            return
        choice, ok = QInputDialog.getItem(
            self, "Import test set", "Import from:", ["Image files…", "Folder…"], 0, False
        )
        if not ok:
            return
        if choice.startswith("Folder"):
            folder = QFileDialog.getExistingDirectory(self, "Select test-set folder")
            if not folder:
                return
            sources = [Path(folder)]
        else:
            files, _chosen = QFileDialog.getOpenFileNames(
                self, "Select test images", "",
                "Images (*.png *.jpg *.jpeg *.tif *.tiff *.bmp *.webp);;All files (*)",
            )
            if not files:
                return
            sources = [Path(f) for f in files]
        name, ok_name = QInputDialog.getText(
            self, "Test set name", "Name:", QLineEdit.EchoMode.Normal,
            f"Test set {self.bio_testset_combo.count() + 1}",
        )
        if not ok_name:
            return
        def _done(test_set: Any) -> None:
            lines = [f"Imported test set '{test_set.name}': {len(test_set.images)} image(s)."]
            lines += [f"• {w}" for w in (test_set.warnings or [])[:10]]
            self.bio_result.setText("\n".join(lines))
            self._bio_refresh_test_sets()
            self.status(lines[0])

        self._bio_submit(
            "biometric.import_test_set",
            lambda progress=None: self.biometrics.import_test_set(name.strip(), sources),
            _done,
        )

    def _bio_populate_match_results(self, run: Any, reference: str) -> None:
        """Render a matching run as a ranked, colour-coded table."""
        from pecha.presentation.qt import QBrush, QColor, QFont

        summary = run.summary
        self.bio_match_summary.setText(
            f"Matching vs {reference}: {summary['matched']}/{summary['total']} matched"
            f" · {summary['no_match']} no match · {summary['no_face']} no face"
            f" · {summary['failed']} failed"
            f"  (threshold {run.threshold:.2f}, model {run.model_id})"
        )
        self.bio_match_summary.setVisible(True)
        # Map result -> stored test-image path for double-click opening.
        path_by_id: dict[str, Any] = {}
        try:
            project = self.projects.project if self.projects is not None else None
            root = self.projects.store.root if self.projects is not None else None
            test_set = project.find_test_set(run.test_set_id) if project is not None else None
            if test_set is not None and root is not None:
                path_by_id = {
                    im.test_image_id: Path(root) / im.project_path for im in test_set.images
                }
        except Exception:  # noqa: BLE001
            path_by_id = {}
        verdict_style = {
            "matched": ("MATCH", "#1d3b26", "#3fb950"),
            "no_match": ("no match", "#2b2f36", "#c9d1d9"),
            "no_face": ("no face detected", "#3a2f16", "#e0a94a"),
            "failed": ("failed", "#3b1d1d", "#ff6b5e"),
        }
        ranked = sorted(
            run.results,
            key=lambda r: (r.score is None, -(r.score or 0.0), r.filename),
        )
        self.bio_match_table.setRowCount(len(ranked))
        for row_index, r in enumerate(ranked):
            label, bg, fg = verdict_style.get(r.status, (r.status, "", ""))
            rank_item = QTableWidgetItem(str(row_index + 1))
            name_item = QTableWidgetItem(r.filename)
            name_item.setData(Qt.ItemDataRole.UserRole, str(path_by_id.get(r.test_image_id, "")))
            if r.status == "failed" and r.error:
                name_item.setToolTip(r.error)
            score_item = QTableWidgetItem(
                f"{r.score:.3f}" if r.score is not None else "—"
            )
            verdict_item = QTableWidgetItem(label)
            if bg:
                verdict_item.setBackground(QBrush(QColor(bg)))
                verdict_item.setForeground(QBrush(QColor(fg)))
                font = QFont()
                font.setBold(True)
                verdict_item.setFont(font)
            if r.status == "matched":
                score_font = QFont()
                score_font.setBold(True)
                score_item.setFont(score_font)
            faces_item = QTableWidgetItem(str(r.face_count))
            for col, item in enumerate((rank_item, name_item, score_item, verdict_item, faces_item)):
                self.bio_match_table.setItem(row_index, col, item)
        self.bio_match_table.setVisible(True)
        self.bio_result.setText(self.bio_match_summary.text())

    def _bio_open_match_row(self, item: Any) -> None:
        if item is None:
            return
        name_item = self.bio_match_table.item(item.row(), 1)
        path_text = str(name_item.data(Qt.ItemDataRole.UserRole)) if name_item else ""
        if not path_text:
            self.status("Test image path unavailable for this row.")
            return
        if self.on_open_image is not None:
            self.on_open_image(Path(path_text))
        else:
            self.status(f"Test image: {path_text}")

    def _bio_run_matching(self) -> None:
        if self.biometrics is None:
            self.status("Biometric service unavailable.")
            return
        test_set_id = self._bio_current_test_set_id()
        if not test_set_id:
            QMessageBox.information(self, "Matching test", "Import a test set first.")
            self.status("No test set selected — import one first.")
            return
        entries = self._bio_person_entries()
        labels = [f"Person: {self._bio_person_label(e)}" for e in entries]
        labels.append("Selected library face")
        choice, ok = QInputDialog.getItem(self, "Matching reference", "Match against:", labels, 0, False)
        if not ok:
            return
        threshold = self._bio_threshold_value()

        def _done(pair: Any) -> None:
            run, reference = pair
            self._bio_populate_match_results(run, reference)
            self.status(self.bio_match_summary.text())
            self.refresh()

        if choice == "Selected library face":
            fid = self._bio_selected_face()
            if not fid:
                return
            self._bio_submit(
                "biometric.matching",
                lambda progress=None: (
                    self.biometrics.run_matching(
                        test_set_id, face_id=fid, threshold=threshold,
                        progress_callback=progress,
                    ),
                    "selected library face",
                ),
                _done,
            )
        else:
            entry = entries[labels.index(choice)]
            self._bio_submit(
                "biometric.matching",
                lambda progress=None: (
                    self.biometrics.run_matching(
                        test_set_id, person_id=entry["person_id"],
                        threshold=threshold, progress_callback=progress,
                    ),
                    entry.get("display_name", entry["person_id"]),
                ),
                _done,
            )

    def _bio_delete_testset(self) -> None:
        if self.biometrics is None:
            self.status("Biometric service unavailable.")
            return
        test_set_id = self._bio_current_test_set_id()
        if not test_set_id:
            QMessageBox.information(self, "Delete test set", "Select a test set first.")
            return
        name = self.bio_testset_combo.currentText()
        if not self._confirm_delete(
            f"Delete test set {name}, its image copies and all its matching runs?"
        ):
            return
        try:
            self.biometrics.delete_test_set(test_set_id)
            self._bio_refresh_test_sets()
            self.bio_result.setText(f"Deleted test set {name}.")
            self.refresh()
        except Exception as exc:  # noqa: BLE001
            _err(self, "Delete test set", exc)

    # ---------------------------------------------------------------- deletion
    def _confirm_delete(self, text: str) -> bool:
        return QMessageBox.question(
            self, "Delete facial data (PR-08)", text,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        ) == QMessageBox.StandardButton.Yes

    def _report(self, face_ids: list[str]) -> None:
        if self.results is not None and face_ids:
            try:
                report = self.results.verify_deletion(face_ids)
                state = "clean ✓" if report.get("clean") else f"RESIDUE: {report.get('residue')}"
                QMessageBox.information(self, "Deletion report (§8.3)", f"Verification: {state}")
            except Exception:  # noqa: BLE001
                pass

    def _purge_gallery_orphans(self) -> None:
        if self.biometrics is not None:
            try:
                self.biometrics.purge_orphan_vectors()
            except Exception:  # noqa: BLE001
                pass

    def _delete_face(self) -> None:
        fid = self._selected_face_id()
        if not fid:
            QMessageBox.information(self, "Delete face", "Select a face in the list first.")
            self.status("No face selected — nothing deleted.")
            return
        if self._confirm_delete("Delete this face, its landmarks, masks and measurements?"):
            try:
                self.service.delete_face(fid)
                self._purge_gallery_orphans()
                self._report([fid]); self.refresh()
            except Exception as exc:  # noqa: BLE001
                _err(self, "Delete face", exc)

    def _delete_image(self) -> None:
        asset = self.get_asset()
        if asset is None:
            return
        ids = [f["face_id"] for f in self._records.get("faces", [])]
        if not ids:
            QMessageBox.information(self, "Delete image faces", "No facial data found for this image.")
            return
        if self._confirm_delete(f"Delete facial data for all {len(ids)} face(s) in this image?"):
            try:
                self.service.delete_asset_faces(asset.asset_id)
                self._purge_gallery_orphans()
                self._report(ids); self.refresh()
            except Exception as exc:  # noqa: BLE001
                _err(self, "Delete image faces", exc)

    def _delete_project(self) -> None:
        if self.projects is None or self.projects.project is None:
            return
        ids = [f.face_id for f in self.projects.project.faces]
        if not ids:
            QMessageBox.information(self, "Delete project facial data", "This project contains no facial data.")
            return
        if self._confirm_delete(f"Delete ALL facial data in this project ({len(ids)} face(s))?"):
            try:
                for fid in list(ids):
                    self.service.delete_face(fid)
                self._purge_gallery_orphans()
                self._report(ids); self.refresh()
                self.status("All facial data deleted from project")
            except Exception as exc:  # noqa: BLE001
                _err(self, "Delete project facial data", exc)

    def _export_landmarks(self) -> None:
        fid = self._selected_face_id()
        rec = next((r for r in self._records.get("landmarks", []) if r.get("face_id") == fid), None)
        if rec is None:
            QMessageBox.information(self, "Export", "Analyse a face first.")
            return
        answer = QMessageBox.question(
            self, "Export facial data (PR-12)",
            "Exporting landmark coordinates requires confirmation and writes a "
            "notice into the export sidecar." ,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export landmarks", "landmarks.json")
        if not path:
            return
        payload = {**rec, "coordinate_convention": "pecha.corner.v1",
                   "notice": "Pecha facial-data export (PR-12). " + PROHIBITED_USE}
        Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        self.status(f"Landmarks exported to {path} (with PR-12 notice)")


# -------------------------------------------------------------------- studio
def _suggest_model_id(filename: str) -> str:
    """Filesystem-safe model id suggested from an .onnx filename."""
    import re

    stem = Path(filename).stem.lower()
    stem = re.sub(r"[^a-z0-9]+", "-", stem).strip("-._")
    return stem or "model"


def default_import_values(
    source: Path, existing_ids: set[str], last_licence: str = ""
) -> dict[str, str]:
    """Sensible one-click defaults for the import dialog (FR-027-02)."""
    model_id = _suggest_model_id(source.name)
    base = model_id
    counter = 2
    while model_id in existing_ids:
        model_id = f"{base}-{counter}"
        counter += 1
    return {
        "model_id": model_id,
        "name": source.stem,
        "task": "face_detection",
        "licence": last_licence or "",
        "licence_record": f"local-{model_id}",
    }


class StudioPanel(QWidget):
    """FR-027/FR-028: model registry, cards, typed inference."""

    def __init__(
        self,
        service: Any,
        get_asset: Callable[[], Any],
        status: Callable[[str], None],
        parent: QWidget | None = None,
        results: Any | None = None,
        on_overlays: Callable[[dict[str, Any]], None] | None = None,
        settings: Any | None = None,
        coordinator: Any | None = None,
    ) -> None:
        super().__init__(parent)
        self.service = service
        self.get_asset = get_asset
        self.status = status
        self.results = results
        self.on_overlays = on_overlays
        self.settings = settings
        self.coordinator = coordinator
        content = QWidget()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(content)
        scroll.setMinimumWidth(280)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(6, 6, 6, 6)
        outer.setSpacing(6)
        outer.addWidget(scroll)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)
        self.runtime_label = QLabel("ONNX Runtime: …")
        self.runtime_label.setWordWrap(True)
        self.install_runtime_btn = QPushButton("Install ONNX Runtime…")
        self.install_runtime_btn.setToolTip(
            "Download and install the onnxruntime package into Pecha's environment (network required, one time)"
        )
        self.install_runtime_btn.clicked.connect(self._install_runtime)
        _runtime_row = QHBoxLayout()
        _runtime_row.setSpacing(6)
        _runtime_row.addWidget(self.runtime_label, 1)
        _runtime_row.addWidget(self.install_runtime_btn)
        layout.addLayout(_runtime_row)
        self._install_task_id: str | None = None
        if self.coordinator is not None:
            self.coordinator.task_finished.connect(self._on_install_finished)
            self.coordinator.task_failed.connect(self._on_install_failed)
            self.coordinator.task_cancelled.connect(self._on_install_cancelled)
        self._refresh_runtime_label()
        self.models = QListWidget()
        self.models.setMinimumHeight(80)
        self.models.currentItemChanged.connect(lambda _c, _p: self._show_card())
        layout.addWidget(self.models, 1)
        self.card_problems = QLabel("")
        self.card_problems.setWordWrap(True)
        self.card_problems.setStyleSheet("color: #ff6b5e;")
        self.card_problems.setVisible(False)
        layout.addWidget(self.card_problems)
        self.card_table = QTableWidget(0, 2)
        self.card_table.setHorizontalHeaderLabels(["Field", "Value"])
        self.card_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.card_table.verticalHeader().setVisible(False)
        self.card_table.verticalHeader().setDefaultSectionSize(24)
        _ch = self.card_table.horizontalHeader()
        _ch.setStretchLastSection(True)
        _ch.resizeSection(0, 130)
        self.card_table.setMinimumHeight(100)
        self.card_table.setToolTip("Model card fields (licence, checksum, inputs, evaluation)")
        layout.addWidget(self.card_table, 1)
        btn_col = QVBoxLayout()
        for pair in ((("Import model…", self._import, "Import an ONNX model from a local file (licence + checksum verified)"), ("Admit", self._admit, "Admit model (requires approved licence record)")),
                     (("Run inference", self._run, "Run the selected model on the current image"), ("Refresh", self.refresh, "Refresh model and run lists"))):
            row = QHBoxLayout()
            for text, slot, tip in pair:
                b = QPushButton(text); b.setToolTip(tip); b.clicked.connect(slot); row.addWidget(b, 1)
            btn_col.addLayout(row)
        layout.addLayout(btn_col)
        self.runs = QListWidget()
        layout.addWidget(QLabel("Inference runs (this image)"))
        layout.addWidget(self.runs)
        warn = QLabel("Admitted models have approved licence records (SC-14). "
                     "User-imported models are unverified and excluded from automatic workflows.")
        warn.setWordWrap(True); warn.setStyleSheet("color: #e0a94a;")
        layout.addWidget(warn)
        self.refresh()

    def _refresh_runtime_label(self) -> None:
        try:
            st = self.service.runtime_status()
        except Exception:
            st = {"available": False, "onnxruntime": "unknown", "tasks": []}
        available = bool(st.get("available"))
        self.runtime_label.setText(
            f"ONNX Runtime {st.get('onnxruntime')}" if available else "ONNX Runtime: not installed"
        )
        self.runtime_label.setToolTip(
            f"ONNX Runtime: {st.get('onnxruntime')} · available: {available} · "
            f"tasks: {', '.join(st.get('tasks', []))}"
        )
        self.install_runtime_btn.setVisible(not available)

    def _install_runtime(self) -> None:
        """Install onnxruntime into the running interpreter's environment."""
        if self._install_task_id is not None:
            return
        self.install_runtime_btn.setEnabled(False)
        self.status("Installing ONNX Runtime (one time, downloads ~20 MB)…")

        def job(token: Any, progress: Any) -> dict[str, Any]:
            progress(0.1, "Downloading onnxruntime")
            import time as _time

            from pecha.domain.errors import TaskCancelled

            proc = subprocess.Popen(
                [sys.executable, "-m", "pip", "install", "onnxruntime>=1.16"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            deadline = _time.monotonic() + 900
            while proc.poll() is None:
                if token is not None and token.is_cancelled():
                    proc.terminate()
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                    raise TaskCancelled("onnxruntime install cancelled")
                if _time.monotonic() > deadline:
                    proc.kill()
                    raise TimeoutError("onnxruntime install timed out after 900s")
                _time.sleep(0.25)
            stdout, stderr = proc.communicate()
            tail = (stdout or "")[-400:] + (stderr or "")[-400:]
            return {"returncode": proc.returncode, "tail": tail.strip()}

        if self.coordinator is None:  # synchronous fallback (no coordinator wired)
            outcome = job(None, lambda *_a: None)
            self._finish_install(outcome.get("returncode", 1), str(outcome.get("tail", "")))
            return
        self._install_task_id = self.coordinator.submit("install.onnxruntime", job, priority=0)

    def _finish_install(self, returncode: int, tail: str) -> None:
        self._install_task_id = None
        self.install_runtime_btn.setEnabled(True)
        import importlib

        importlib.invalidate_caches()
        self._refresh_runtime_label()
        if returncode == 0:
            try:
                available = bool(self.service.runtime_status().get("available"))
            except Exception:
                available = False
            self.status(
                "ONNX Runtime installed — models can run now." if available
                else "ONNX Runtime installed but not importable in this session; restart Pecha."
            )
        else:
            self.status("ONNX Runtime install failed — see Activity Console for pip output.")
            log.warning("onnxruntime install failed (rc=%s): %s", returncode, tail[-500:])

    def _on_install_finished(self, task_id: str, payload: Any) -> None:
        if task_id != self._install_task_id or not isinstance(payload, dict):
            return
        self._finish_install(int(payload.get("returncode", 1)), str(payload.get("tail", "")))

    def _on_install_failed(self, task_id: str, detail: str) -> None:
        if task_id != self._install_task_id:
            return
        self._finish_install(1, detail)

    def _on_install_cancelled(self, task_id: str) -> None:
        # Without this, cancelling wedged the button disabled forever.
        if task_id != self._install_task_id:
            return
        self._finish_install(1, "cancelled")

    def _selected_model(self) -> str | None:
        item = self.models.currentItem()
        return str(item.data(Qt.ItemDataRole.UserRole)) if item else None

    def refresh(self) -> None:
        current = self._selected_model()
        self.models.clear()
        try:
            for card in self.service.cards():
                item = QListWidgetItem(f"{card.name} · {card.task} · {card.status}")
                item.setData(Qt.ItemDataRole.UserRole, card.model_id)
                self.models.addItem(item)
                if card.model_id == current:
                    self.models.setCurrentItem(item)
        except Exception:  # noqa: BLE001
            pass
        if self.models.count() and self.models.currentItem() is None:
            self.models.setCurrentRow(0)  # show a card without an extra click
        self._show_card()
        self._refresh_runs()

    def _show_card(self) -> None:
        mid = self._selected_model()
        self.card_table.setRowCount(0)
        self.card_problems.setVisible(False)
        self.card_problems.setText("")
        if not mid:
            self.card_problems.setText("No models registered. Import an ONNX model to begin.")
            self.card_problems.setVisible(True)
            return
        try:
            card = self.service.card(mid)
            problems = self.service.problems(mid)
        except Exception as exc:  # noqa: BLE001
            self.card_problems.setText(str(exc))
            self.card_problems.setVisible(True)
            return
        rows = []
        for key, value in card.to_dict().items():
            if value in (None, "", [], {}):
                continue
            if isinstance(value, (list, tuple)):
                text = ", ".join(str(v) for v in value)
            elif isinstance(value, bool):
                text = "Yes" if value else "No"
            else:
                text = str(value)
            rows.append((str(key).replace("_", " ").title(), text))
        self.card_table.setRowCount(len(rows))
        for r, (field, value) in enumerate(rows):
            self.card_table.setItem(r, 0, QTableWidgetItem(field))
            item = QTableWidgetItem(value)
            item.setToolTip(value)
            self.card_table.setItem(r, 1, item)
        if problems:
            self.card_problems.setText("Problems: " + "; ".join(problems))
            self.card_problems.setVisible(True)
        if getattr(card, "status", "") == "admitted":
            self._preload(mid)

    def _preload(self, model_id: str) -> None:
        """Warm the ONNX session in the background so Run starts instantly."""
        if self.coordinator is None:
            return
        runtime = getattr(self.service, "runtime", None)
        if runtime is None or not getattr(runtime, "available", False):
            return
        try:
            _card, weight_path = self.service.models.require_usable(model_id)
        except Exception:
            return

        def job(_token: Any, _progress: Any) -> None:
            runtime.warm(weight_path)

        try:
            self.coordinator.submit(f"model.load.{model_id}", job, priority=0)
        except Exception:
            pass

    def _refresh_runs(self) -> None:
        self.runs.clear()
        asset = self.get_asset()
        try:
            for run in self.service.runs_for(asset.asset_id if asset else None):
                item = QListWidgetItem(
                    f"{run.get('run_id','')[:22]} · {run.get('task','')} · {run.get('status','')}")
                item.setData(Qt.ItemDataRole.UserRole, run.get("run_id", ""))
                self.runs.addItem(item)
        except Exception:  # noqa: BLE001
            pass

    def _ask_import_values(self, src: Path, checksum: str) -> dict[str, str] | None:
        """Single-dialog import form with fast defaults (one click to import)."""
        existing = {c.model_id for c in self.service.cards()}
        last_licence = ""
        if self.settings is not None:
            try:
                last_licence = str(self.settings.get("studio/last_licence") or "")
            except Exception:
                last_licence = ""
        defaults = default_import_values(src, existing, last_licence)
        schema_map = {"face_detection": "pecha.faces.boxes.v1",
                      "face_landmarks": "pecha.lm5.v1",
                      "face_parsing": "pecha.mask.labels.v1",
                      "face_embedding": "pecha.face.embedding.v1",
                      "image_embedding": "pecha.image.embedding.v1",
                      "text_embedding": "pecha.text.embedding.v1"}

        dialog = QDialog(self)
        dialog.setWindowTitle("Import ONNX model")
        dialog.setMinimumWidth(460)
        form = QFormLayout(dialog)
        id_edit = QLineEdit(defaults["model_id"])
        id_edit.setToolTip("Unique model ID (used for the card and weight file names)")
        name_edit = QLineEdit(defaults["name"])
        task_combo = QComboBox()
        task_combo.addItems(["face_detection", "face_landmarks", "face_parsing", "face_embedding", "image_embedding", "text_embedding"])
        task_combo.setToolTip("Closed facial task taxonomy — attribute inference is refused; embeddings feed the encrypted biometric gallery")
        licence_edit = QLineEdit(defaults["licence"])
        licence_edit.setPlaceholderText("e.g. MIT, Apache-2.0")
        licence_edit.setToolTip("SPDX licence identifier for code + weights + training data")
        record_edit = QLineEdit(defaults["licence_record"])
        record_edit.setToolTip("Licence record ID (auto-generated; keep for your licence register)")
        schema_label = QLabel(schema_map["face_detection"])
        task_combo.currentTextChanged.connect(lambda txt: schema_label.setText(schema_map.get(txt, "")))
        checksum_label = QLabel(f"SHA-256 {checksum[:24]}… (verified at import)")
        checksum_label.setStyleSheet("color: #8a939d;")
        error_label = QLabel("")
        error_label.setWordWrap(True)
        error_label.setStyleSheet("color: #ff6b5e;")
        form.addRow("Model ID", id_edit)
        form.addRow("Name", name_edit)
        form.addRow("Task", task_combo)
        form.addRow("Output schema", schema_label)
        form.addRow("Licence (SPDX)", licence_edit)
        form.addRow("Licence record", record_edit)
        form.addRow(checksum_label)
        form.addRow(error_label)
        buttons = QDialogButtonBox()
        import_button = buttons.addButton("Import", QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.addButton("Cancel", QDialogButtonBox.ButtonRole.RejectRole)

        def _accept() -> None:
            if not id_edit.text().strip():
                error_label.setText("Model ID is required.")
                return
            if id_edit.text().strip() in existing:
                error_label.setText("That model ID is already registered — pick another.")
                return
            if not licence_edit.text().strip():
                error_label.setText("Licence (SPDX) is required — e.g. MIT or Apache-2.0.")
                return
            dialog.accept()

        import_button.clicked.connect(_accept)
        buttons.rejected.connect(dialog.reject)
        layout = dialog.layout()
        if layout is None:
            layout = QVBoxLayout(dialog)
        layout.addWidget(buttons)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return None
        return {
            "model_id": id_edit.text().strip(),
            "name": name_edit.text().strip() or id_edit.text().strip(),
            "task": task_combo.currentText(),
            "licence": licence_edit.text().strip(),
            "licence_record": record_edit.text().strip() or f"local-{id_edit.text().strip()}",
        }

    def _import(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Import ONNX model", "", "ONNX models (*.onnx)")
        if not path:
            return
        src = Path(path)
        if src.suffix.casefold() in {".pt", ".pth", ".pkl", ".ckpt"}:
            QMessageBox.critical(self, "Import", "Pickle checkpoints are refused (ADR-032). Export to ONNX.")
            return
        try:
            from pecha.domain.models import file_checksum
            checksum = file_checksum(src)
        except Exception as exc:  # noqa: BLE001
            _err(self, "Import", exc); return
        values = self._ask_import_values(src, checksum)
        if values is None:
            return
        schema_map = {"face_detection": "pecha.faces.boxes.v1",
                      "face_landmarks": "pecha.lm5.v1",
                      "face_parsing": "pecha.mask.labels.v1",
                      "face_embedding": "pecha.face.embedding.v1",
                      "image_embedding": "pecha.image.embedding.v1",
                      "text_embedding": "pecha.text.embedding.v1"}
        try:
            self.service.approve_licence(values["licence_record"], licence=values["licence"])
            self.service.import_model(src, {
                "model_id": values["model_id"], "name": values["name"],
                "version": "1.0.0", "task": values["task"], "runtime": "onnxruntime",
                "output_schema": schema_map[values["task"]], "checksum": checksum,
                "licence": values["licence"], "licence_record": values["licence_record"],
                "source": str(src),
            })
            if self.settings is not None:
                try:
                    self.settings.set("studio/last_licence", values["licence"])
                except Exception:
                    pass
            self.refresh()
            self.status(f"Imported {values['model_id']} (candidate — Admit after review)")
        except Exception as exc:  # noqa: BLE001
            _err(self, "Import model", exc)

    def _admit(self) -> None:
        mid = self._selected_model()
        if not mid:
            self.status("Select a model to admit.")
            return
        try:
            self.service.admit(mid)
            self.refresh(); self.status(f"Model {mid} admitted")
        except Exception as exc:  # noqa: BLE001
            _err(self, "Admit model", exc)

    def _run(self) -> None:
        mid, asset = self._selected_model(), self.get_asset()
        if not mid or asset is None:
            QMessageBox.information(self, "Studio", "Select a model and an image first.")
            return
        try:
            run_id, artifact = self.service.infer(asset, mid)
            self._refresh_runs()
            self.status(f"Inference {run_id} → {artifact.artifact_id} ({artifact.artifact_type})")
            self._push_result_overlays(artifact)
        except Exception as exc:  # noqa: BLE001
            _err(self, "Inference", exc)
            self._refresh_runs()

    def _push_result_overlays(self, artifact: Any) -> None:
        """Draw detection/landmark geometry on the Image Viewer (plus text)."""
        if self.on_overlays is None or self.results is None:
            return
        if getattr(artifact, "artifact_type", "") != "geometry":
            return
        try:
            payload = self.results.load(artifact.artifact_id)
        except Exception:
            return
        overlay = _overlay_payload_from_result(payload)
        if overlay:
            self.on_overlays(overlay)


# ----------------------------------------------------------------- workflows
class WorkflowPanel(QWidget):
    """FR-029..FR-035: definitions, validation, execution, review, decisions."""

    def __init__(
        self,
        service: Any,
        get_asset: Callable[[], Any],
        status: Callable[[str], None],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.service = service
        self.get_asset = get_asset
        self.status = status
        self._definitions: list[Any] = []
        content = QWidget()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(content)
        scroll.setMinimumWidth(280)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(6, 6, 6, 6)
        outer.setSpacing(6)
        outer.addWidget(scroll)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)
        self.defs = QListWidget()
        self.defs.setMinimumHeight(70)
        self.defs.currentItemChanged.connect(lambda _c, _p: self._validate())
        layout.addWidget(QLabel("Workflow definitions (templates + saved)"))
        layout.addWidget(self.defs)
        self.info = QPlainTextEdit(); self.info.setReadOnly(True); self.info.setMaximumHeight(90); self.info.setMinimumHeight(44)
        layout.addWidget(self.info)
        self.decisions_table = QTableWidget(0, 6)
        self.decisions_table.setHorizontalHeaderLabels(["Step", "Outcome", "Metric", "Value", "Rule", "Automation"])
        self.decisions_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.decisions_table.verticalHeader().setVisible(False)
        self.decisions_table.verticalHeader().setDefaultSectionSize(24)
        self.decisions_table.horizontalHeader().setStretchLastSection(True)
        self.decisions_table.setMinimumHeight(70)
        self.decisions_table.setToolTip("Decision log for the selected run — why each step was applied, skipped or recommended")
        layout.addWidget(self.decisions_table)
        btn_col = QVBoxLayout()
        for pair in ((("Validate", self._validate, "Validate workflow definition (DAG, types, models)"), ("Run", self._run, "Run workflow on the current image"), ("Save", self._save, "Save workflow definition to this project")),
                     (("Approve review", self._approve, "Approve the highlighted review checkpoint and resume"), ("Refresh", self.refresh, "Refresh definitions and runs"))):
            row = QHBoxLayout()
            for text, slot, tip in pair:
                b = QPushButton(text); b.setToolTip(tip); b.clicked.connect(slot); row.addWidget(b, 1)
            btn_col.addLayout(row)
        layout.addLayout(btn_col)
        layout.addWidget(QLabel("Runs — decisions are inspectable (‘Why?’) per run"))
        self.runs = QListWidget()
        self.runs.setMinimumHeight(80)
        self.runs.itemClicked.connect(lambda i: self._show_run(i))
        layout.addWidget(self.runs, 1)
        self.refresh()

    def _selected_def(self) -> Any | None:
        idx = self.defs.currentRow()
        return self._definitions[idx] if 0 <= idx < len(self._definitions) else None

    def refresh(self) -> None:
        self._definitions = []
        try:
            self._definitions.extend(self.service.templates())
            self._definitions.extend(self.service.definitions())
        except Exception:  # noqa: BLE001
            pass
        self.defs.clear()
        for d in self._definitions:
            item = QListWidgetItem(f"{d.name} · v{d.version} · {len(d.nodes)} node(s)")
            item.setToolTip(d.workflow_id)
            self.defs.addItem(item)
        if self.defs.count():
            self.defs.setCurrentRow(0)
        self._refresh_runs()
        self._validate()

    def _validate(self) -> None:
        d = self._selected_def()
        if d is None:
            return
        try:
            problems = self.service.validate(d)
        except Exception as exc:  # noqa: BLE001
            problems = [str(exc)]
        flow = " → ".join(n.node_id for n in d.topological_order()) if not problems else ""
        text = f"{d.workflow_id} v{d.version}\n{flow}\n"
        text += "Valid ✓" if not problems else "Problems:\n" + "\n".join("• " + p for p in problems)
        self.info.setPlainText(text)
        self.decisions_table.setRowCount(0)

    def _run(self) -> None:
        d, asset = self._selected_def(), self.get_asset()
        if d is None or asset is None:
            QMessageBox.information(self, "Workflows", "Select a definition and an image first.")
            return
        try:
            run = self.service.start(d, asset)
            self._refresh_runs()
            self._show_run_by_id(run.run_id)
            self.status(f"Workflow {run.status}: {len(run.outputs)} output(s)")
        except Exception as exc:  # noqa: BLE001
            _err(self, "Run workflow", exc)

    def _save(self) -> None:
        d = self._selected_def()
        if d is None:
            self.status("Select a workflow definition first.")
            return
        try:
            path = self.service.save(d)
            self.status(f"Saved workflow to {path}")
            self.refresh()
        except Exception as exc:  # noqa: BLE001
            _err(self, "Save workflow", exc)

    def _approve(self) -> None:
        item = self.runs.currentItem()
        run_id = str(item.data(Qt.ItemDataRole.UserRole)) if item else ""
        if not run_id:
            self.status("Select a workflow run first.")
            return
        try:
            run = self.service.resume(run_id, approve=True)
            self._refresh_runs()
            self.status(f"Review approved — run {run.status}")
        except Exception as exc:  # noqa: BLE001
            _err(self, "Approve review", exc)

    def _refresh_runs(self) -> None:
        self.runs.clear()
        try:
            for run in self.service.runs():
                item = QListWidgetItem(f"{run.get('run_id','')[:24]} · {run.get('status','')} · {run.get('workflow_id','')}")
                item.setData(Qt.ItemDataRole.UserRole, run.get("run_id", ""))
                self.runs.addItem(item)
        except Exception:  # noqa: BLE001
            pass

    def _show_run(self, item: QListWidgetItem) -> None:
        self._show_run_by_id(str(item.data(Qt.ItemDataRole.UserRole)))

    def _show_run_by_id(self, run_id: str) -> None:
        try:
            run, decisions, reviews = self.service.store.workflow_store().load_run(run_id)
        except Exception as exc:  # noqa: BLE001
            self.info.setPlainText(str(exc))
            self.decisions_table.setRowCount(0)
            return
        header = f"Run {run.run_id} · {run.status} · {run.workflow_id} v{run.workflow_version}"
        if reviews:
            header += f" · Reviews: {len(reviews)}"
        self.info.setPlainText(header)
        self.decisions_table.setRowCount(len(decisions))
        for r, d in enumerate(decisions):
            value = d.get("value")
            cells = [
                str(d.get("step_id") or ""),
                str(d.get("outcome") or ""),
                str(d.get("metric") or ""),
                f"{float(value):.6g}" if isinstance(value, (int, float)) else str(value or ""),
                " ".join(x for x in (str(d.get("rule_id") or ""), str(d.get("rule_version") or "")) if x),
                str(d.get("automation") or ""),
            ]
            for c, text in enumerate(cells):
                item = QTableWidgetItem(text)
                reason = str(d.get("reason") or "")
                if reason:
                    item.setToolTip(reason)
                self.decisions_table.setItem(r, c, item)
