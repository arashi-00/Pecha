"""Blender-style workspace layout presets (PCH-UI-001 §11).

Each preset is a complete workspace configuration: which left dock tab is
raised, which central workspace page is active (viewer / matrix / results /
workflows), which unified-Inspector tab is active (0 Information,
1 Facial, 2 ML/DL Studio), which bottom tab is raised (activity console /
tasks), and the initial dock sizes. Changing a preset changes presentation
state only — never project data or running operations.
"""

from __future__ import annotations

from dataclasses import dataclass

# Central workspace page identifiers (PCH-UI-001 §6).
CENTRAL_PAGES: tuple[str, ...] = ("viewer", "matrix", "results", "workflows")
CENTRAL_PAGE_TITLES: dict[str, str] = {
    "viewer": "Viewer",
    "matrix": "Matrix",
    "results": "Results",
    "workflows": "Workflows",
}

# Unified Inspector tab indices (PCH-UI-001 §7.1).
INSPECTOR_INFORMATION = 0
INSPECTOR_FACIAL = 1
INSPECTOR_ML_STUDIO = 2
INSPECTOR_TABS: tuple[str, ...] = ("Information", "Facial", "ML/DL Studio")


@dataclass(frozen=True)
class LayoutPreset:
    name: str
    left_tab: str | None = "library"  # library | tools | nav | None
    left_width: int = 300
    info: bool = True
    info_tab: int = 0  # Information sub-tab: 0 Overview, 1 Meta, 2 Stats, 3 Histogram, 4 ROI
    right_width: int = 360
    right_bottom: str | None = None  # legacy alias: facial | studio | None
    bottom_tab: str | None = "console"  # console | tasks | None (bottom group, §8)
    bottom_height: int = 190
    center_page: str = "viewer"  # viewer | matrix | results | workflows (§6)
    inspector_tab: int = INSPECTOR_INFORMATION  # 0 Information, 1 Facial, 2 ML/DL Studio (§7)
    description: str = ""


PRESETS: tuple[LayoutPreset, ...] = (
    LayoutPreset(
        name="General Analysis",
        left_tab="library", left_width=280,
        info=True, right_width=370,
        bottom_tab="console", bottom_height=190,
        center_page="viewer", inspector_tab=INSPECTOR_INFORMATION,
        description="Default arrangement: library, viewer, information and activity console.",
    ),
    LayoutPreset(
        name="Image Processing",
        left_tab="tools", left_width=480,
        info=True, right_width=370,
        bottom_tab="tasks", bottom_height=190,
        center_page="viewer", inspector_tab=INSPECTOR_INFORMATION,
        description="Tools dock selected: parameter configuration, preview and comparison.",
    ),
    LayoutPreset(
        name="Facial Analysis",
        left_tab="library", left_width=280,
        info=True, right_width=370,
        right_bottom="facial",
        bottom_tab="tasks", bottom_height=190,
        center_page="viewer", inspector_tab=INSPECTOR_FACIAL,
        description="Facial Analysis inspector with viewer overlays and task monitoring.",
    ),
    LayoutPreset(
        name="ML/DL Studio",
        left_tab="library", left_width=280,
        info=True, right_width=370,
        right_bottom="studio",
        bottom_tab="tasks", bottom_height=190,
        center_page="viewer", inspector_tab=INSPECTOR_ML_STUDIO,
        description="ML/DL Studio inspector: model selection, inference and execution monitoring.",
    ),
    LayoutPreset(
        name="Matrix Inspection",
        left_tab="library", left_width=280,
        info=True, right_width=370,
        bottom_tab="console", bottom_height=190,
        center_page="matrix", inspector_tab=INSPECTOR_INFORMATION,
        description="Matrix Inspector central page for pixel-value inspection.",
    ),
    LayoutPreset(
        name="Workflow Management",
        left_tab="tools", left_width=480,
        info=True, right_width=370,
        bottom_tab="tasks", bottom_height=190,
        center_page="workflows", inspector_tab=INSPECTOR_INFORMATION,
        description="Workflows central page: configuration, validation, decisions and execution.",
    ),
    LayoutPreset(
        name="Results Review",
        left_tab="library", left_width=280,
        info=True, right_width=370,
        bottom_tab="console", bottom_height=190,
        center_page="results", inspector_tab=INSPECTOR_INFORMATION,
        description="Results central page: artifact review with provenance.",
    ),
)

PRESET_NAMES: tuple[str, ...] = tuple(p.name for p in PRESETS)
DEFAULT_PRESET = PRESETS[0].name

# Pre-PCH-UI-001 preset names mapped onto their closest successor so saved
# settings / scripts referencing the old names keep working.
LEGACY_PRESET_ALIASES: dict[str, str] = {
    "Layout": "General Analysis",
    "Analysis": "Matrix Inspection",
    "Facial": "Facial Analysis",
    "ML Studio": "ML/DL Studio",
    "Workflows": "Workflow Management",
    "Focus Viewer": "General Analysis",
}


def get_preset(name: str | None) -> LayoutPreset:
    for preset in PRESETS:
        if preset.name == name:
            return preset
    alias = LEGACY_PRESET_ALIASES.get(str(name or ""))
    if alias is not None:
        return next(p for p in PRESETS if p.name == alias)
    return PRESETS[0]
