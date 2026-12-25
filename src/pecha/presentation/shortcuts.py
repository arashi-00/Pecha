"""Keyboard-shortcut registry — the single source of truth (PCH-UI-001 §10/§15).

``MainWindow`` assigns shortcuts from the ``SC_*`` constants below and the
Shortcuts dialog (/Help) renders ``SHORTCUT_GROUPS``, so the in-app list can
never drift from the keys that actually work. Canvas-local keys handled by
``ImageCanvas.keyPressEvent`` are listed with scope ``"Canvas"``.

Scheme (collision-free with the pre-existing file-operation bindings):
- ``Ctrl+<letter>``        classic file/edit actions (pre-existing)
- ``Alt+1`` .. ``Alt+7``   workspace layout presets (pre-existing)
- ``Ctrl+Alt+1`` .. ``4``  central workspace pages (Viewer/Matrix/Results/Workflows)
- ``Ctrl+Alt+<letter>``    panels, inspector tabs, dock toggles, focus targets
- ``Ctrl+Tab``/``Ctrl+Shift+Tab``  cycle workspace pages
- ``Ctrl+←``/``Ctrl+→``    previous/next image in the library
"""

from __future__ import annotations

# --- action shortcut constants (assigned in MainWindow / ToolsPanel) ---
SC_CANCEL_TASK = "Shift+F5"
SC_CLEAR_COLLECTION = "Ctrl+Shift+Delete"
SC_CYCLE_PAGE = "Ctrl+Tab"
SC_CYCLE_PAGE_PREV = "Ctrl+Shift+Tab"
SC_DOCK_LIBRARY = "Ctrl+Alt+L"
SC_DOCK_TOOLS = "Ctrl+Alt+T"
SC_DOCK_ACTIVITY = "Ctrl+Alt+A"
SC_DOCK_TASKS = "Ctrl+Alt+K"
SC_FOCUS_FILTER = "Ctrl+F"
SC_FOCUS_TOOL_SEARCH = "Ctrl+Shift+F"
SC_FOCUS_VIEWER = "Ctrl+Alt+V"
SC_FOCUS_MATRIX_X = "Ctrl+Alt+X"
SC_INSPECTOR_INFORMATION = "Ctrl+Alt+I"
SC_INSPECTOR_FACIAL = "Ctrl+Alt+F"
SC_INSPECTOR_ML = "Ctrl+Alt+M"
SC_NEXT_ASSET = "Ctrl+Right"
SC_PREV_ASSET = "Ctrl+Left"
SC_PAGE_VIEWER = "Ctrl+Alt+1"
SC_PAGE_MATRIX = "Ctrl+Alt+2"
SC_PAGE_RESULTS = "Ctrl+Alt+3"
SC_PAGE_WORKFLOWS = "Ctrl+Alt+4"
SC_RESET_LAYOUT = "Ctrl+Alt+0"
SC_SHORTCUTS_DIALOG = "Ctrl+Alt+H"
SC_TOOL_PREVIEW = "Ctrl+Alt+P"
SC_TOOL_APPLY = "Ctrl+Return"
SC_TOOL_RESET = "Ctrl+Alt+Shift+R"
SC_ZOOM_IN = "Ctrl++"
SC_ZOOM_OUT = "Ctrl+-"

PAGE_SHORTCUTS: dict[str, str] = {
    "viewer": SC_PAGE_VIEWER,
    "matrix": SC_PAGE_MATRIX,
    "results": SC_PAGE_RESULTS,
    "workflows": SC_PAGE_WORKFLOWS,
}

#: (category, ((shortcut, action, scope), ...)) — rendered verbatim by the
#: Shortcuts dialog and the Help dialog shortcut table.
SHORTCUT_GROUPS: tuple[tuple[str, tuple[tuple[str, str, str], ...]], ...] = (
    ("Projects & Files", (
        ("Ctrl+N", "New project", "Window"),
        ("Ctrl+O", "Open project", "Window"),
        ("Ctrl+S", "Save project", "Window"),
        ("Ctrl+Shift+S", "Save project as", "Window"),
        ("Ctrl+W", "Close project", "Window"),
        ("Ctrl+I", "Import images", "Window"),
        ("Ctrl+E", "Export analysis", "Window"),
        ("Ctrl+Q", "Quit", "Window"),
    )),
    ("Editing & Analysis", (
        ("Ctrl+Z", "Undo", "Window"),
        ("Ctrl+Shift+Z", "Redo", "Window"),
        ("R", "Toggle ROI selection mode", "Window"),
        ("Delete", "Remove selected images / delete selected ROI", "Window / Canvas"),
        ("Ctrl+Shift+Delete", "Clear collection", "Window"),
        ("F5", "Run analysis", "Window"),
        ("Shift+F5", "Cancel selected / latest task", "Window"),
        ("Ctrl+,", "Preferences", "Window"),
    )),
    ("Workspace Pages", (
        (SC_PAGE_VIEWER, "Viewer page", "Window"),
        (SC_PAGE_MATRIX, "Matrix page", "Window"),
        (SC_PAGE_RESULTS, "Results page", "Window"),
        (SC_PAGE_WORKFLOWS, "Workflows page", "Window"),
        (SC_CYCLE_PAGE, "Next workspace page", "Window"),
        (SC_CYCLE_PAGE_PREV, "Previous workspace page", "Window"),
    )),
    ("Panels & Docks", (
        (SC_DOCK_LIBRARY, "Toggle Library dock", "Window"),
        (SC_DOCK_TOOLS, "Toggle Tools dock", "Window"),
        (SC_DOCK_ACTIVITY, "Toggle Activity Console dock", "Window"),
        (SC_DOCK_TASKS, "Toggle Tasks dock", "Window"),
        (SC_RESET_LAYOUT, "Reset layout", "Window"),
    )),
    ("Inspector Tabs", (
        (SC_INSPECTOR_INFORMATION, "Inspector: Information", "Window"),
        (SC_INSPECTOR_FACIAL, "Inspector: Facial", "Window"),
        (SC_INSPECTOR_ML, "Inspector: ML/DL Studio", "Window"),
    )),
    ("Layout Presets", tuple(
        (f"Alt+{i + 1}", f"Layout preset: {name}", "Window")
        for i, name in enumerate((
            "General Analysis", "Image Processing", "Facial Analysis",
            "ML/DL Studio", "Matrix Inspection", "Workflow Management",
            "Results Review",
        ))
    )),
    ("Library & Focus", (
        (SC_FOCUS_FILTER, "Focus the filename filter", "Window"),
        (SC_FOCUS_TOOL_SEARCH, "Open Tools and focus operation search", "Window"),
        (SC_FOCUS_VIEWER, "Show Viewer page and focus the canvas", "Window"),
        (SC_FOCUS_MATRIX_X, "Show Matrix page and focus the X origin", "Window"),
        (SC_NEXT_ASSET, "Next image in library", "Window"),
        (SC_PREV_ASSET, "Previous image in library", "Window"),
    )),
    ("Viewer (canvas focused)", (
        ("Ctrl+0", "Fit image to window", "Window / Canvas"),
        ("Ctrl+1", "Actual size (100%)", "Window / Canvas"),
        (SC_ZOOM_IN, "Zoom in", "Window / Canvas (+ / = on canvas)"),
        (SC_ZOOM_OUT, "Zoom out", "Window / Canvas (− on canvas)"),
        ("+", "Zoom in", "Canvas"),
        ("−", "Zoom out", "Canvas"),
        ("0", "Fit to window", "Canvas"),
        ("1", "Actual size", "Canvas"),
        ("Home", "Centre image", "Canvas"),
        ("← ↑ ↓ →", "Pan image", "Canvas"),
        ("Del / Backspace", "Delete selected ROI", "Canvas (ROI mode)"),
        ("Esc", "Exit ROI mode", "Canvas (ROI mode)"),
        ("Mouse wheel", "Zoom at pointer", "Canvas"),
    )),
    ("Image Tools", (
        (SC_TOOL_PREVIEW, "Preview selected operation", "Window"),
        (SC_TOOL_APPLY, "Apply operation (creates derived image)", "Window"),
        (SC_TOOL_RESET, "Reset operation parameters to defaults", "Window"),
    )),
    ("Help", (
        ("F1", "Conventions & Shortcuts help", "Window"),
        (SC_SHORTCUTS_DIALOG, "Keyboard shortcuts list (this dialog)", "Window"),
    )),
)


def all_shortcuts() -> list[tuple[str, str, str, str]]:
    """Flatten to (category, shortcut, action, scope) rows."""
    return [
        (category, shortcut, action, scope)
        for category, rows in SHORTCUT_GROUPS
        for shortcut, action, scope in rows
    ]


def shortcuts_for(category: str) -> list[tuple[str, str, str]]:
    for name, rows in SHORTCUT_GROUPS:
        if name == category:
            return list(rows)
    return []
