"""Application dialogs: project, import, analysis, export, preferences, about."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pecha import APP_NAME_BANGLA, APP_NAME_EN, __version__
from pecha.application.settings_service import DEFAULTS, SettingsService
from pecha.presentation.qt import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QSpinBox,
    Qt,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)
from pecha.presentation.shortcuts import all_shortcuts


class NewProjectDialog(QDialog):
    def __init__(self, settings: SettingsService, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("New Project")
        self.setMinimumWidth(520)
        self.settings = settings
        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("Project name")
        self.parent_edit = QLineEdit(settings.last_directory() or str(Path.home()))
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse)
        parent_row = QHBoxLayout()
        parent_row.addWidget(self.parent_edit, 1)
        parent_row.addWidget(browse)
        self.storage_combo = QComboBox()
        self.storage_combo.addItem("Copy images into project (recommended)", "copy")
        self.storage_combo.addItem("Link to source files (no copy)", "link")
        self.storage_combo.setCurrentIndex(
            0 if settings.default_storage_mode() == "copy" else 1
        )
        self.thumbnail_spin = QSpinBox()
        self.thumbnail_spin.setRange(64, 256)
        self.thumbnail_spin.setValue(settings.thumbnail_size())
        self.thumbnail_spin.setSuffix(" px")
        form = QFormLayout()
        form.addRow("Name", self.name_edit)
        form.addRow("Parent folder", parent_row)
        form.addRow("Storage", self.storage_combo)
        form.addRow("Thumbnail size", self.thumbnail_spin)
        hint = QLabel(
            "The project folder will contain the manifest, copied assets, "
            "thumbnails and analysis results. Source files are never modified."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #8a939d;")
        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        self.buttons.accepted.connect(self._accept)
        self.buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(hint)
        layout.addStretch(1)
        layout.addWidget(self.buttons)
        self.name_edit.setFocus()

    def _browse(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self, "Choose parent folder", self.parent_edit.text()
        )
        if folder:
            self.parent_edit.setText(folder)

    def _accept(self) -> None:
        if not self.name_edit.text().strip():
            QMessageBox.warning(self, "New Project", "Please enter a project name.")
            return
        if not Path(self.parent_edit.text()).is_dir():
            QMessageBox.warning(self, "New Project", "The parent folder does not exist.")
            return
        self.accept()

    def values(self) -> dict[str, Any]:
        return {
            "parent": Path(self.parent_edit.text().strip()),
            "name": self.name_edit.text().strip(),
            "storage_mode": self.storage_combo.currentData(),
            "thumbnail_size": self.thumbnail_spin.value(),
        }


class ImportOptionsDialog(QDialog):
    def __init__(self, settings: SettingsService, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Import Images")
        self.setMinimumWidth(480)
        self.copy_radio = QRadioButton("Copy images into the project (recommended)")
        self.link_radio = QRadioButton("Link to source files (source is never modified)")
        self.copy_radio.setChecked(settings.default_storage_mode() == "copy")
        self.link_radio.setChecked(settings.default_storage_mode() != "copy")
        group = QButtonGroup(self)
        group.addButton(self.copy_radio)
        group.addButton(self.link_radio)
        self.recursive_check = QCheckBox("Include subfolders")
        self.recursive_check.setChecked(settings.recursive_import())
        self.duplicate_combo = QComboBox()
        self.duplicate_combo.addItem("Skip duplicates", "skip")
        self.duplicate_combo.addItem("Import anyway", "keep")
        files_button = QPushButton("Choose files…")
        folder_button = QPushButton("Choose folder…")
        files_button.clicked.connect(self._choose_files)
        folder_button.clicked.connect(self._choose_folder)
        self.paths: list[Path] = []
        self.paths_label = QLabel("No files or folders selected")
        self.paths_label.setWordWrap(True)
        self.paths_label.setStyleSheet("color: #8a939d;")
        form = QFormLayout()
        form.addRow("Storage", self.copy_radio)
        form.addRow("", self.link_radio)
        form.addRow("Duplicates", self.duplicate_combo)
        form.addRow("", self.recursive_check)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        row = QHBoxLayout()
        row.addWidget(files_button)
        row.addWidget(folder_button)
        row.addStretch(1)
        layout.addLayout(row)
        layout.addWidget(self.paths_label)
        layout.addWidget(buttons)

    def _choose_files(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Choose images",
            self.paths[0].parent if self.paths else str(Path.home()),
            "Images (*.png *.jpg *.jpeg *.tif *.tiff *.bmp *.webp);;All files (*)",
        )
        if paths:
            self.paths.extend(Path(path) for path in paths)
            self.paths_label.setText(f"{len(self.paths)} file(s) selected")

    def _choose_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Choose folder")
        if folder:
            self.paths.append(Path(folder))
            self.paths_label.setText(f"{len(self.paths)} item(s) selected")

    def _accept(self) -> None:
        if not self.paths:
            QMessageBox.warning(self, "Import", "Choose at least one file or folder.")
            return
        self.accept()

    def values(self) -> dict[str, Any]:
        return {
            "paths": list(self.paths),
            "storage_mode": "copy" if self.copy_radio.isChecked() else "link",
            "recursive": self.recursive_check.isChecked(),
            "duplicate_policy": self.duplicate_combo.currentData(),
        }


class RunAnalysisDialog(QDialog):
    def __init__(self, has_selection: bool, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Run Analysis")
        self.current_radio = QRadioButton("Current image")
        self.selection_radio = QRadioButton("Selected images")
        self.all_radio = QRadioButton("All images")
        group = QButtonGroup(self)
        for radio in (self.current_radio, self.selection_radio, self.all_radio):
            group.addButton(radio)
        self.current_radio.setChecked(True)
        self.selection_radio.setEnabled(has_selection)
        self.histogram_check = QCheckBox("Compute histograms")
        self.histogram_check.setChecked(True)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Scope"))
        layout.addWidget(self.current_radio)
        layout.addWidget(self.selection_radio)
        layout.addWidget(self.all_radio)
        layout.addWidget(self.histogram_check)
        layout.addWidget(buttons)

    def scope(self) -> str:
        if self.selection_radio.isChecked():
            return "selection"
        if self.all_radio.isChecked():
            return "all"
        return "current"

    def include_histogram(self) -> bool:
        return self.histogram_check.isChecked()


class ExportDialog(QDialog):
    def __init__(
        self,
        default_directory: Path,
        has_selection: bool,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Export Analysis")
        self.setMinimumWidth(540)
        self.default_directory = default_directory
        self.scope_combo = QComboBox()
        self.scope_combo.addItem("Current image", "current")
        if has_selection:
            self.scope_combo.addItem("Selected images", "selection")
        self.scope_combo.addItem("All images in project", "all")
        self.stats_check = QCheckBox("Statistics")
        self.stats_check.setChecked(True)
        self.hist_check = QCheckBox("Histograms")
        self.roi_check = QCheckBox("ROI measurements")
        self.roi_check.setChecked(True)
        self.meta_check = QCheckBox("Metadata")
        self.counts_check = QCheckBox("Include raw histogram bin counts")
        self.format_combo = QComboBox()
        self.format_combo.addItem("CSV (RFC 4180)", "csv")
        self.format_combo.addItem("JSON (pecha.export/1)", "json")
        self.path_edit = QLineEdit(str(default_directory / "pecha-export.csv"))
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse)
        path_row = QHBoxLayout()
        path_row.addWidget(self.path_edit, 1)
        path_row.addWidget(browse)
        form = QFormLayout()
        form.addRow("Scope", self.scope_combo)
        form.addRow("Content", self.stats_check)
        form.addRow("", self.hist_check)
        form.addRow("", self.roi_check)
        form.addRow("", self.meta_check)
        form.addRow("", self.counts_check)
        form.addRow("Format", self.format_combo)
        form.addRow("Destination", path_row)
        self.format_combo.currentIndexChanged.connect(self._update_suffix)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(buttons)

    def _update_suffix(self) -> None:
        suffix = ".json" if self.format_combo.currentData() == "json" else ".csv"
        text = self.path_edit.text().strip()
        if not text:
            self.path_edit.setText(str(self.default_directory / f"pecha-export{suffix}"))
            return
        current = Path(text)
        if current.name in ("", "."):
            self.path_edit.setText(str(self.default_directory / f"pecha-export{suffix}"))
            return
        self.path_edit.setText(str(current.with_suffix(suffix)))

    def _browse(self) -> None:
        if self.format_combo.currentData() == "json":
            path, _ = QFileDialog.getSaveFileName(
                self, "Export JSON", self.path_edit.text(), "JSON (*.json)"
            )
        else:
            path, _ = QFileDialog.getSaveFileName(
                self, "Export CSV", self.path_edit.text(), "CSV (*.csv)"
            )
        if path:
            self.path_edit.setText(path)

    def _accept(self) -> None:
        if not self.path_edit.text().strip():
            QMessageBox.warning(self, "Export", "Choose a destination file.")
            return
        if not any(
            check.isChecked()
            for check in (self.stats_check, self.hist_check, self.roi_check, self.meta_check)
        ):
            QMessageBox.warning(self, "Export", "Choose at least one content type.")
            return
        self.accept()

    def values(self) -> dict[str, Any]:
        return {
            "scope": self.scope_combo.currentData(),
            "statistics": self.stats_check.isChecked(),
            "histograms": self.hist_check.isChecked(),
            "rois": self.roi_check.isChecked(),
            "metadata": self.meta_check.isChecked(),
            "histogram_counts": self.counts_check.isChecked(),
            "path": Path(self.path_edit.text().strip()),
        }


class PreferencesDialog(QDialog):
    def __init__(self, settings: SettingsService, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Preferences")
        self.setMinimumWidth(520)
        self.settings = settings
        self.theme_combo = QComboBox()
        for label, value in (("Follow system", "system"), ("Light", "light"), ("Dark", "dark")):
            self.theme_combo.addItem(label, value)
        self.theme_combo.setCurrentIndex(
            max(0, self.theme_combo.findData(settings.theme()))
        )
        self.thumbnail_spin = QSpinBox()
        self.thumbnail_spin.setRange(64, 256)
        self.thumbnail_spin.setValue(settings.thumbnail_size())
        self.thumbnail_spin.setSuffix(" px")
        self.autosave_spin = QSpinBox()
        self.autosave_spin.setRange(30, 600)
        self.autosave_spin.setValue(settings.autosave_interval())
        self.autosave_spin.setSuffix(" s")
        self.storage_combo = QComboBox()
        self.storage_combo.addItem("Copy into project", "copy")
        self.storage_combo.addItem("Link to source", "link")
        self.storage_combo.setCurrentIndex(
            max(0, self.storage_combo.findData(settings.default_storage_mode()))
        )
        self.motion_check = QCheckBox("Reduce motion")
        self.motion_check.setChecked(settings.reduced_motion())
        self.recursive_check = QCheckBox("Include subfolders when importing")
        self.recursive_check.setChecked(settings.recursive_import())
        self.websearch_check = QCheckBox(
            "Enable web search (queries go to public search engines)"
        )
        self.websearch_check.setChecked(settings.websearch_enabled())
        self.websearch_binary_edit = QLineEdit(settings.websearch_binary_path())
        self.websearch_binary_edit.setPlaceholderText("Auto-detect (or path to pecha-webengine)")
        self.websearch_binary_browse = QPushButton("Browse…")
        self.websearch_binary_browse.clicked.connect(self._browse_websearch_binary)
        self.websearch_binary_row = QHBoxLayout()
        self.websearch_binary_row.addWidget(self.websearch_binary_edit, 1)
        self.websearch_binary_row.addWidget(self.websearch_binary_browse)
        self.websearch_port_spin = QSpinBox()
        self.websearch_port_spin.setRange(0, 65535)
        self.websearch_port_spin.setValue(settings.websearch_port())
        self.websearch_port_spin.setSpecialValueText("Auto")
        self.console_combo = QComboBox()
        for level in ("DEBUG", "INFO", "WARNING", "ERROR"):
            self.console_combo.addItem(level, level)
        self.console_combo.setCurrentIndex(
            max(0, self.console_combo.findData(settings.console_min_level()))
        )
        self.reset_button = QPushButton("Reset to Defaults")
        self.reset_button.clicked.connect(self._reset)
        form = QFormLayout()
        form.addRow("Theme", self.theme_combo)
        form.addRow("Thumbnail size", self.thumbnail_spin)
        form.addRow("Autosave interval", self.autosave_spin)
        form.addRow("Default storage", self.storage_combo)
        form.addRow("Console minimum level", self.console_combo)
        form.addRow("", self.motion_check)
        form.addRow("", self.recursive_check)
        form.addRow("Web search", self.websearch_check)
        form.addRow("Engine binary", self.websearch_binary_row)
        form.addRow("Engine port", self.websearch_port_spin)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        buttons.addButton(self.reset_button, QDialogButtonBox.ButtonRole.ResetRole)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addStretch(1)
        layout.addWidget(buttons)

    def _browse_websearch_binary(self) -> None:
        path, _filter = QFileDialog.getOpenFileName(
            self, "Web-search engine binary", self.websearch_binary_edit.text()
        )
        if path:
            self.websearch_binary_edit.setText(path)

    def _reset(self) -> None:
        self.theme_combo.setCurrentIndex(max(0, self.theme_combo.findData(DEFAULTS["ui/theme"])))
        self.thumbnail_spin.setValue(int(DEFAULTS["ui/thumbnail_size"]))
        self.autosave_spin.setValue(int(DEFAULTS["ui/autosave_interval"]))
        self.storage_combo.setCurrentIndex(
            max(0, self.storage_combo.findData(DEFAULTS["project/default_storage_mode"]))
        )
        self.console_combo.setCurrentIndex(
            max(0, self.console_combo.findData(DEFAULTS["ui/console_min_level"]))
        )
        self.motion_check.setChecked(bool(DEFAULTS["ui/reduced_motion"]))
        self.recursive_check.setChecked(bool(DEFAULTS["import/recursive"]))
        self.websearch_check.setChecked(bool(DEFAULTS["websearch/enabled"]))
        self.websearch_binary_edit.setText(str(DEFAULTS["websearch/binary_path"]))
        self.websearch_port_spin.setValue(int(DEFAULTS["websearch/port"]))

    def _accept(self) -> None:
        self.settings.set_theme(self.theme_combo.currentData())
        self.settings.set("ui/thumbnail_size", self.thumbnail_spin.value())
        self.settings.set("ui/autosave_interval", self.autosave_spin.value())
        self.settings.set("project/default_storage_mode", self.storage_combo.currentData())
        self.settings.set("ui/console_min_level", self.console_combo.currentData())
        self.settings.set("ui/reduced_motion", self.motion_check.isChecked())
        self.settings.set("import/recursive", self.recursive_check.isChecked())
        self.settings.set("websearch/enabled", self.websearch_check.isChecked())
        self.settings.set("websearch/binary_path", self.websearch_binary_edit.text().strip())
        self.settings.set("websearch/port", self.websearch_port_spin.value())
        self.accept()


class AboutDialog(QDialog):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("About পেঁচা")
        self.setMinimumWidth(480)
        title = QLabel(f"<h1>{APP_NAME_BANGLA}</h1><h3>{APP_NAME_EN}</h3>")
        title.setTextFormat(Qt.TextFormat.RichText)
        body = QLabel(
            f"<p>Version {__version__}</p>"
            "<p>A non-destructive, project-based image inspection tool for "
            "OSINT and scientific workflows. Source images are never modified; "
            "pixel coordinates use the stored grid with origin at the top-left.</p>"
            "<p><b>Numerical conventions:</b> integer statistics are exact; "
            "floating point uses float64 accumulation; the standard deviation is "
            "the population value (ddof = 0); NaN/Inf are excluded and counted.</p>"
            "<p>No network access, no telemetry. Logs live in the XDG state directory.</p>"
            "<p>Built with Qt, NumPy, Pillow, tifffile and pypng. "
            "Qt binding: " + _qt_binding() + ".</p>"
        )
        body.setWordWrap(True)
        body.setTextFormat(Qt.TextFormat.RichText)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        buttons.accepted.connect(self.accept)
        layout = QVBoxLayout(self)
        layout.addWidget(title)
        layout.addWidget(body)
        layout.addWidget(buttons)


class RecoveryDialog(QDialog):
    def __init__(
        self,
        project_name: str,
        journal_name: str,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Recover Previous Session")
        self.setMinimumWidth(520)
        label = QLabel(
            f"<p>An autosave journal newer than the saved project was found for "
            f"<b>{project_name}</b>.</p>"
            f"<p>Journal: {journal_name}</p>"
            "<p>You can recover the unsaved state, discard it, or save the recovered "
            "state as a new copy of the project.</p>"
        )
        label.setWordWrap(True)
        label.setTextFormat(Qt.TextFormat.RichText)
        self.recover_button = QPushButton("Recover")
        self.discard_button = QPushButton("Discard")
        self.copy_button = QPushButton("Save Recovered As Copy…")
        self.cancel_button = QPushButton("Cancel")
        self.choice = "cancel"
        self.recover_button.clicked.connect(lambda: self._choose("recover"))
        self.discard_button.clicked.connect(lambda: self._choose("discard"))
        self.copy_button.clicked.connect(lambda: self._choose("copy"))
        self.cancel_button.clicked.connect(lambda: self._choose("cancel"))
        buttons = QHBoxLayout()
        for button in (
            self.discard_button,
            self.cancel_button,
            self.copy_button,
            self.recover_button,
        ):
            buttons.addWidget(button)
        layout = QVBoxLayout(self)
        layout.addWidget(label)
        layout.addStretch(1)
        layout.addLayout(buttons)

    def _choose(self, choice: str) -> None:
        self.choice = choice
        self.accept()


class HelpDialog(QDialog):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Help — Numerical Conventions and Shortcuts")
        self.setMinimumSize(680, 540)
        view = QTextEdit()
        view.setReadOnly(True)
        view.setHtml(
            "<h2>Coordinates</h2>"
            "<p>All pixel coordinates refer to the <b>stored pixel grid</b> with the "
            "origin at the top-left: <i>x</i> increases to the right and <i>y</i> "
            "increases downwards. EXIF orientation is metadata only and is never "
            "applied to the stored grid. Regions of interest are half-open "
            "rectangles <code>[x, x+w) × [y, y+h)</code>, so a 1×1 ROI at (0, 0) "
            "covers exactly pixel (0, 0).</p>"
            "<h2>Statistics</h2>"
            "<ul>"
            "<li>Integer images (8-bit, 16-bit) use exact integer accumulation: "
            "minimum, maximum, median, count and moments are exact, and the mean "
            "is reported as a rational value rendered in decimal.</li>"
            "<li>Floating-point images are accumulated in float64.</li>"
            "<li>The standard deviation is the <b>population</b> value "
            "(<code>ddof = 0</code>); exports expose the same convention.</li>"
            "<li>NaN and ±Inf samples are excluded from moments and counted "
            "separately. They are never silently converted to zero.</li>"
            "<li>Luminance uses Rec.&nbsp;709 coefficients "
            "(0.2126 R + 0.7152 G + 0.0722 B), computed at source precision.</li>"
            "</ul>"
            "<h2>Histograms</h2>"
            "<p>Integer images use native bins (256 for 8-bit, 65,536 for 16-bit). "
            "Float images use 1,024 bins spanning the finite minimum and maximum. "
            "Bin <i>i</i> covers <code>[min + i·width, min + (i+1)·width)</code>; "
            "the last bin includes the maximum. Counts always sum to the number "
            "of finite samples.</p>"
            "<h2>Regions of interest</h2>"
            "<p>ROIs are measured by slicing the source array, never the displayed "
            "preview. Measurements are recomputed after a geometry change and are "
            "recorded with the source checksum in the analysis index, so stale "
            "results can be identified.</p>"
            "<h2>Data safety</h2>"
            "<p>Source images are never modified. Copied assets live inside the "
            "project; linked assets are read in place. Project manifests are "
            "replaced atomically, a backup of the previous manifest is kept, and "
            "autosave journals allow recovery after a crash.</p>"
            "<h2>Keyboard shortcuts</h2>"
            + _shortcuts_html()
        )
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        buttons.accepted.connect(self.accept)
        layout = QVBoxLayout(self)
        layout.addWidget(view)
        layout.addWidget(buttons)


def _shortcuts_html() -> str:
    """Full shortcut table for Help, generated from the shared registry so
    it always matches the keys MainWindow actually assigns."""
    rows = "".join(
        f"<tr><td><code>{shortcut}</code></td><td>{action}</td><td>{scope}</td></tr>"
        for _category, shortcut, action, scope in all_shortcuts()
    )
    return (
        "<table cellspacing='0' cellpadding='4'>"
        "<tr><th>Shortcut</th><th>Action</th><th>Scope</th></tr>" + rows + "</table>"
        "<p>Open the searchable list with <code>Ctrl+Alt+H</code> "
        "(Help → Keyboard Shortcuts…).</p>"
    )


class ShortcutsDialog(QDialog):
    """Searchable list of every keyboard shortcut (Help → Keyboard Shortcuts…)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Keyboard Shortcuts")
        self.setMinimumSize(720, 520)
        self.setAccessibleName("Keyboard Shortcuts")

        self.search = QLineEdit()
        self.search.setPlaceholderText("Filter shortcuts by action, key or category…")
        self.search.setClearButtonEnabled(True)
        self.search.setToolTip("Filter the shortcut list")
        self.search.setAccessibleName("Filter shortcuts")
        self.search.textChanged.connect(self._apply_filter)

        self.table = QTableWidget()
        self.table.setAccessibleName("Keyboard shortcuts")
        self.table.setColumnCount(4)
        self.table.setHorizontalHeaderLabels(["Category", "Shortcut", "Action", "Scope"])
        rows = all_shortcuts()
        self.table.setRowCount(len(rows))
        for r, (category, shortcut, action, scope) in enumerate(rows):
            for c, value in enumerate((category, shortcut, action, scope)):
                item = QTableWidgetItem(value)
                item.setToolTip(value)
                self.table.setItem(r, c, item)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)

        hint = QLabel(
            f"{len(rows)} shortcuts. “Window” keys work anywhere in the main "
            "window; “Canvas” keys need the image canvas to have focus."
        )
        hint.setWordWrap(True)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        buttons.accepted.connect(self.accept)

        layout = QVBoxLayout(self)
        layout.addWidget(self.search)
        layout.addWidget(self.table, 1)
        layout.addWidget(hint)
        layout.addWidget(buttons)
        self.search.setFocus()

    def _apply_filter(self, text: str) -> None:
        needle = text.casefold().strip()
        for r in range(self.table.rowCount()):
            haystack = " ".join(
                (item.text() if (item := self.table.item(r, c)) is not None else "")
                for c in range(self.table.columnCount())
            ).casefold()
            self.table.setRowHidden(r, bool(needle) and needle not in haystack)

    def visible_row_count(self) -> int:
        return sum(1 for r in range(self.table.rowCount()) if not self.table.isRowHidden(r))


def _qt_binding() -> str:
    from pecha.qtcore import QT_API

    return QT_API
