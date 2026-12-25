# PCH-UI-001 — Pecha User Interface and Interaction Specification

**Revision:** 1.0  
**Status:** Approved UI architecture; detailed specification prepared for implementation  
**Parent specification:** PCH-SRS-001  
**Product:** পেঁচা (Pecha)  
**Platform:** Linux desktop  
**GUI framework:** Qt Widgets  
**Implementation binding:** Existing Qt compatibility shim

---

# 1. Purpose

This document defines the finalized user-interface architecture of Pecha.

It establishes the organization, visual hierarchy, interaction behavior, panel responsibilities, workspace navigation, layout presets, responsive behavior, implementation requirements, and testing requirements for the complete application interface.

The document covers both the existing Pecha 1.0 functionality and the planned image-processing, facial-analysis, and ML/DL expansion.

The purpose is not to reduce functionality. It is to organize the functionality into a more efficient workspace.

## 1.1 Design objectives

1. Maintain a large central image workspace.
2. Keep tools accessible without permanently consuming central space.
3. Separate resource management from analysis configuration.
4. Keep image information and analysis controls contextually accessible.
5. Provide dedicated working space for matrix inspection, results, and workflows.
6. Keep background operations visible without obstructing image analysis.
7. Allow users to rearrange and customize the interface.
8. Support seven predefined workspace layouts.
9. Preserve the complete existing panel inventory.
10. Maintain a consistent interaction model throughout the application.

## 1.2 Architectural decisions

| ID | Decision | Status |
|---|---|---|
| UI-D01 | Central workspace uses four switchable pages | Approved |
| UI-D02 | Right side uses one unified Inspector dock | Approved |
| UI-D03 | Bottom area contains Activity Console and Tasks only | Approved |
| UI-D04 | Left dock contains Library, Tools and Navigate | Approved |
| UI-D05 | All dock groups remain movable, floatable and closable | Retained |
| UI-D06 | Seven predefined layout presets are retained | Retained |
| UI-D07 | Workspace state is persistent | Mandatory |
| UI-D08 | Original image and project assets remain non-destructive | Mandatory |

# 2. Overall Window Architecture

## 2.1 Main window hierarchy

Pecha shall use a single primary `QMainWindow`.

```text
PechaMainWindow
│
├── MenuBar
│
├── PrimaryToolBar
│
├── LeftDockArea
│   │
│   ├── LibraryDock
│   ├── ToolsDock
│   └── NavigateDock
│       (Tabified)
│
├── CentralWorkspace
│   │
│   ├── ViewerPage
│   ├── MatrixPage
│   ├── ResultsPage
│   └── WorkflowsPage
│
├── RightInspectorDock
│   │
│   ├── InformationTab
│   ├── FacialAnalysisTab
│   └── MLStudioTab
│
├── BottomDockArea
│   │
│   ├── ActivityConsoleDock
│   └── TasksDock
│       (Tabified)
│
└── StatusBar
```

The dock groups shall be implemented using Qt docking and tabification facilities.

The central workspace shall be implemented using `QStackedWidget` or an equivalent page-management component.

The right-side Inspector shall use a single `QTabWidget` containing its three primary sections.

The architecture must not create a separate top-level window for each application section.

## 2.2 Visual hierarchy

The interface shall have four visual priorities:

**Priority 1 — Central working surface**

The currently selected image, matrix, result, or workflow.

**Priority 2 — Contextual controls**

The selected dock and Inspector tab.

**Priority 3 — Resource navigation**

Projects, image collections, tools and navigation.

**Priority 4 — Operational monitoring**

Tasks, logs, processing progress and system state.

This hierarchy must be reflected in panel dimensions, contrast, visual density, and typography.

# 3. Window Regions and Dimensions

## 3.1 Reference display

Primary design reference:

- Resolution: 1920 × 1080.
- Scale: 100%.
- Operating system: Linux.
- Window state: Maximized.

Recommended layout:

| Region | Initial target |
|---|---:|
| Menu bar | 28 px |
| Primary toolbar | 44 px |
| Left dock | 280 px |
| Central workspace | Flexible, approximately 1,180 px |
| Right Inspector | 370 px |
| Bottom dock | 190 px |
| Status bar | 24 px |

These are initial design dimensions, not rigid widget constraints.

Use splitter ratios, minimum dimensions, and Qt layout management rather than fixed pixel positioning.

## 3.2 Minimum-size behavior

The interface shall support adaptive panel visibility.

At approximately 1366 × 768:

- Left and right docks may use reduced widths.
- Bottom monitoring should use a compact height.
- Central workspace must remain usable.

At approximately 1280 × 720:

- Only one side dock should be expanded when necessary.
- Bottom monitoring should be collapsed by default.
- The Inspector and navigation docks must be switchable without opening separate windows.

The application shall not permanently shrink the central workspace to accommodate every visible panel.

## 3.3 Dock dimensions and constraints

| Dock | Suggested minimum width | Suggested default |
|---|---:|---:|
| Library | 220 px | 280 px |
| Tools | 260 px | 310 px |
| Navigate | 200 px | 250 px |
| Inspector | 300 px | 370 px |
| Activity Console | 250 px wide when floating | 190 px high |
| Tasks | 250 px wide when floating | 190 px high |

The Tools dock needs greater width than Navigate because its parameter inspector contains controls, descriptions, and previews.

# 4. Top Interface

## 4.1 Menu bar

The existing menu structure is retained without removing any actions.

### File

- New
- Open
- Recent
- Save
- Save As
- Close
- Import
- Export
- Quit

**Behavior:**

Recent projects shall provide a submenu containing the configured recent-project history.

File operations shall reflect the current project state.

Save shall be disabled when no project is open or when saving is otherwise unavailable.

### Edit

- Undo
- Redo
- ROI Mode
- Remove
- Clear
- Preferences

Undo/Redo availability shall be controlled by the application's undo manager.

Remove and Clear shall be context-sensitive.

### View

- Docks
- Layouts
- Fit
- Actual
- Reset Layout
- Theme

**Docks submenu**

Provide visibility actions for:

- Library
- Tools
- Navigate
- Information / Facial / ML/DL Inspector
- Activity Console
- Tasks

The submenu shall also provide a command to restore the primary dock arrangement.

**Layouts submenu**

Contains all seven predefined layout presets.

**Theme submenu**

- Dark
- Light
- Follow System

### Analysis

- Run Analysis
- Cancel Task
- Export

Run Analysis shall open the existing analysis-scope dialog.

Cancel Task shall act on the selected or most recent cancellable task.

Export shall provide the appropriate analysis-result export options.

### Help

- Conventions & Shortcuts
- Log Folder
- Recovery
- About

These existing actions remain available.

## 4.2 Primary toolbar

The toolbar shall remain compact and organized into four command groups.

| Group | Actions |
|---|---|
| Project | New, Open, Save, Import |
| Analysis | Run Analysis, ROI Mode |
| Viewer | Fit, Actual |
| Layout | Layout preset dropdown |

The toolbar shall not contain buttons for individual image-processing algorithms.

Those belong in the Tools panel.

Each toolbar action must have:

- Icon.
- Tooltip.
- Keyboard shortcut where appropriate.
- Enabled/disabled state.
- Accessible name.
- Standard Qt action integration.

## 4.3 Toolbar behavior

The Layout preset dropdown shall change the dock arrangement and active workspace configuration.

It must not reset:

- Current project.
- Selected image.
- Analysis history.
- Processing results.
- Active background operations.

Changing layouts changes presentation state, not project data.

# 5. Left Dock Group

## 5.1 General design

The left dock group contains three mutually accessible sections:

1. Library.
2. Tools.
3. Navigate.

These shall be tabified QDockWidgets.

The currently active dock shall occupy the left dock area.

All three docks shall maintain independent internal state.

## 5.2 Library Dock

The Library dock shall contain an internal two-page tab interface:

- Image Library.
- Project.

The active internal page shall persist between application sessions.

### 5.2.1 Image Library page

Component: `AssetBrowser`.

Hierarchy:

```text
AssetBrowser
│
├── FilterRow
│   ├── FilenameFilter
│   └── StatusDropdown
│
├── FormatSortRow
│   ├── FormatFilter
│   └── SortSelector
│
├── ThumbnailGrid
│
└── SummaryLabel
```

**Filter row**

Filename filter:

- Case-insensitive.
- Unicode-aware.
- Updates while typing.
- Clear-filter control.

Status dropdown:

- All.
- Pending.
- Importing.
- Ready.
- Failed.
- Missing.
- Modified externally.
- Analysis stale.

Only statuses already supported by the underlying domain and asset model shall be displayed as actionable states.

**Format and sort row**

Format filter shall allow filtering by supported image format.

Sort options:

- Name.
- Date.
- Size.

**Thumbnail grid**

Each item shall show:

- Image thumbnail.
- Filename.
- Status indicator.
- Selection state.

The grid shall use lazy thumbnail loading.

Single-click selects an image.

Ctrl-click and Shift-click provide multiple selection.

The viewer shall use the last-selected asset as its primary image.

Double-click may switch to the Viewer workspace.

**Summary label**

Retain the exact summary concept:

`1 of 1 image(s)`

The label shall update according to the filtered and selected collection. Its text must distinguish visible count from total project count where filtering is active.

### 5.2.2 Project page

Hierarchy:

```text
ProjectPage
│
├── ProjectTitle
├── ProjectSummary
├── RecentProjectsLabel
└── RecentProjectsList
```

The project title shall show the active project name.

Project summary shall display relevant information:

- Total assets.
- Number of derived assets.
- Analysis runs.
- Unsaved changes.
- Project status.

The recent-project list shall be scrollable.

Missing recent projects must be visually distinguished and must not crash the application when selected.

Double-clicking an available recent project shall open the project through the existing Project Service.

## 5.3 Tools Dock

Component: `ToolsPanel`.

The dock shall contain a vertically split interface.

```text
ToolsPanel
│
├── SearchField
│
├── VerticalSplitter
│   │
│   ├── ToolCatalog
│   │   ├── Favourites
│   │   ├── Recent
│   │   ├── Color
│   │   ├── Denoise
│   │   ├── Edge
│   │   ├── Enhance
│   │   ├── Geometry
│   │   ├── Normalize
│   │   ├── Quality
│   │   └── Facial
│   │
│   └── OperationInspector
│       ├── OperationHeader
│       ├── InformationLine
│       ├── PresetControls
│       ├── ParameterForm
│       ├── ErrorLine
│       ├── PreviewThumbnail
│       ├── BackendInformation
│       └── ActionBar
```

### 5.3.1 Search field

The search field shall remain at the top of the dock.

Requirements:

- Search by operation name.
- Search by category.
- Search by relevant keywords.
- Clear search.
- Keyboard focus shortcut.
- Display empty-search results clearly.

Search results shall not duplicate operation registrations.

### 5.3.2 Tool catalog

The following groups are retained:

- Favourites.
- Recent.
- Color.
- Denoise.
- Edge.
- Enhance.
- Geometry.
- Normalize.
- Quality.
- Facial.

Each group shall be expandable.

The operation hierarchy shall be populated through the existing/future Tool Registry rather than hardcoded separately in the presentation layer.

Favourites shall persist between sessions.

Recent operations shall update following successful operation execution or an explicitly defined operation-selection event.

Failed attempts should not incorrectly become successful-use history.

### 5.3.3 Operation Inspector

The lower pane displays the configuration for the selected operation.

**Operation header**

Displays operation name and favourite star.

The star toggles the favourite state.

**Information line**

Provides a short explanation of the operation.

**Preset row**

Contains:

- Preset dropdown.
- Save button.

Presets shall store validated operation parameters, not executable code.

**Parameter form**

The form shall support:

- Slider plus spin box.
- Dropdown selection.
- Checkboxes.
- Numeric input.
- Text input where required.

Each field must have a label, valid range, unit where applicable, default value, and error state.

The form shall be scrollable.

Parameters should update previews according to the operation's preview policy, with debouncing where continuous updates are expensive.

**Error line**

Displays validation and processing errors.

Errors must not be communicated through color alone.

**Preview thumbnail**

Displays a preview of the current operation.

The preview must be clearly differentiated from the original image.

**Backend line**

Displays the selected processing backend or execution implementation.

Example:

`Backend: OpenCV`

This field shall reflect the backend actually used.

**Action bar**

Retain:

- Preview.
- Apply.
- Reset.

The action bar shall remain fixed at the bottom of the parameter inspector while the form scrolls.

Behavior:

- Preview: creates or refreshes a temporary preview.
- Apply: creates a derived artifact and records the operation.
- Reset: restores the operation's default parameters.

The original asset must remain immutable.

### 5.3.4 Splitter behavior

Default pane allocation:

- Tool catalog: 35%.
- Operation inspector: 65%.

The splitter shall support interactive resizing.

The selected splitter position shall persist.

The minimum pane height shall prevent the catalog or action bar from becoming unusable.

## 5.4 Navigate Dock

Component: `NavigationPanel`.

Retain the six navigation entries:

- Projects.
- Image Library.
- Analysis.
- Tasks.
- Settings.
- About.

Each entry shall navigate to its corresponding destination.

Navigation must not create duplicate instances of project or image state.

Where a destination already exists in a dock or central workspace, navigation shall activate that existing component.

# 6. Central Workspace

## 6.1 General architecture

The central workspace shall use four switchable pages.

```text
CentralWorkspace
│
├── WorkspaceHeader
│   ├── ViewerSelector
│   ├── MatrixSelector
│   ├── ResultsSelector
│   └── WorkflowsSelector
│
└── WorkspaceStack
    ├── ViewerPage
    ├── MatrixInspectorPage
    ├── ResultsPage
    └── WorkflowPage
```

The workspace selector shall be compact and located at the top of the central content region.

It shall use persistent selected-state styling.

The page switcher shall not cause the underlying project or active image to change.

## 6.2 Viewer Page

Component: `ImageViewerPanel`.

This is the default central page.

Hierarchy:

```text
ViewerPage
│
├── ViewerTitleBar
├── FileHeader
├── ImageCanvas
│   ├── Image
│   ├── ROILayer
│   ├── DetectionOverlayLayer
│   ├── LandmarkOverlayLayer
│   ├── SegmentationMaskLayer
│   └── SelectionLayer
│
└── PixelInspectorStrip
```

### 6.2.1 Title bar

Displays:

`Image Viewer`

May additionally display a non-invasive processing-preview indicator when a derived image is being previewed.

### 6.2.2 File header

Display:

- Filename.
- Image dimensions.
- Data type.
- Color mode.

Information updates with the currently selected image.

### 6.2.3 Image canvas

The canvas must support:

- Original image rendering.
- Derived-image preview.
- ROI rectangles.
- Facial analysis overlays.
- Landmark connections.
- Segmentation overlays.
- Rubber-band selection.
- Zoom and pan.
- Fit and actual-size operations.

Overlay layers must be independently controlled.

The source image's underlying pixel data must remain unchanged.

### 6.2.4 Pixel inspector strip

Retain:

- Position.
- Channel values.
- Intensity.
- Pinned readout.

The displayed coordinates must follow the canonical stored-pixel coordinate system documented in PCH-SRS-001.

The pinned reading must remain visible when the pointer moves away from the selected pixel.

## 6.3 Matrix Inspector Page

The Matrix Inspector is moved out of the bottom dock and into the central workspace.

It shall retain every existing control.

Hierarchy:

```text
MatrixInspectorPage
│
├── MatrixHeader
│   ├── ShapeInformation
│   └── DtypeInformation
│
├── MatrixControls
│   ├── XOrigin
│   ├── YOrigin
│   ├── ChannelSelector
│   ├── GoButton
│   └── ExportPageCSV
│
└── PixelValueTable
```

### Shape and dtype information

Display:

- Image shape.
- Data type.
- Number of channels.
- Current channel.
- Displayed matrix region.

### Navigation controls

- X origin.
- Y origin.
- Channel selector.
- Go.

`Go` shall navigate to the requested matrix region.

Input coordinates must be validated.

### Matrix table

The pixel-value table shall use a virtualized Qt model.

It must not instantiate one QWidget per pixel.

Requirements:

- Read-only data view.
- Row and column headers.
- Visible-page rendering.
- Channel-aware values.
- Native dtype display.
- Scrollable viewport.
- Coordinate-aware navigation.

### Export page CSV

Exports the currently selected matrix region/page.

It must include coordinates and appropriate channel information so the exported data can be interpreted independently.

The Matrix Inspector shall retain the selected source asset when switching to another central workspace page.

## 6.4 Results Page

The Results panel is moved into the central workspace.

It shall use a horizontal splitter.

```text
ResultsPage
│
├── ArtifactListPane
│   ├── ArtifactList
│   └── ArtifactActions
│
├── ResizableSplitter
│   │
│   ├── ArtifactPreviewPane
│   │   ├── Caption
│   │   └── Preview/Table/ReadableText
│   │
│   └── ProvenancePane
│       └── ProvenanceStrip
```

### Artifact list

Retain:

- Artifact list.
- Refresh.
- View.
- Apply.
- Export.
- Delete.

The list shall distinguish:

- Original assets.
- Derived images.
- Analysis records.
- Model inference outputs.
- Workflow outputs.

### Artifact preview

The right-side preview component shall adapt to artifact type.

Image artifact:

- Image preview.
- Dimensions.
- Dtype.
- Color representation.

Tabular artifact:

- Structured table.

Text artifact:

- Readable text viewer.

Other supported result formats shall have a clearly stated presentation mode.

### Provenance

Display:

- Artifact ID.
- Source asset.
- Processing operation or analysis method.
- Parameters.
- Creation timestamp.
- Software and algorithm versions.
- Parent artifact references.

The provenance panel shall be independently resizable.

Applying a derived artifact must create a new selected working asset or view; it must not overwrite the original.

Deleting an artifact requires confirmation and must respect dependency relationships in the processing graph.

## 6.5 Workflows Page

The Workflows panel is moved into the central workspace.

Hierarchy:

```text
WorkflowPage
│
├── DefinitionsPane
│
├── WorkflowDetailsPane
│   ├── Summary
│   ├── ValidationText
│   └── DecisionsTable
│
├── WorkflowActions
│   ├── Validate
│   ├── Run
│   ├── Save
│   ├── ApproveReview
│   └── Refresh
│
└── WorkflowRunsList
```

### Definitions list

Displays saved workflow definitions.

Selecting a definition updates the summary and validation information.

### Summary and validation

Display:

- Workflow name.
- Version.
- Description.
- Required operations.
- Validation status.
- Missing dependencies.
- Parameter validity.
- Compatibility warnings.

### Decisions table

Displays workflow decisions, including:

- Selected operation.
- Selection condition.
- Evaluation result.
- Parameters.
- Execution order.
- Manual-review status.

### Actions

Retain:

- Validate.
- Run.
- Save.
- Approve review.
- Refresh.

The Run action must be disabled when validation fails.

Approve review shall require an identifiable pending review item and record the review decision.

### Runs list

Displays past execution records and current execution status.

Selecting a run shall allow inspection of:

- Input assets.
- Operations executed.
- Decisions.
- Outputs.
- Errors.
- Timing.
- Provenance.

# 7. Unified Right-Side Inspector

## 7.1 General architecture

One QDockWidget shall contain the complete right-side Inspector.

```text
InspectorDock
│
└── InspectorTabs
    │
    ├── InformationTab
    ├── FacialAnalysisTab
    └── MLStudioTab
```

The tab order is fixed:

1. Information.
2. Facial.
3. ML/DL Studio.

The currently active Inspector tab shall persist.

The Inspector shall not recreate its contents when the user switches central workspace pages.

## 7.2 Information Tab

The Information tab shall retain five internal tabs:

- Overview.
- Meta.
- Stats.
- Histogram.
- ROI.

### Overview

Hierarchy:

```text
Overview
├── FileTitle
├── FactTable
└── WarningsLine
```

Fact table fields shall include the existing information:

- Asset ID.
- Format.
- Dimensions.
- SHA-256.
- Status.
- Other available image properties.

The fact table shall have a scrollable viewport.

### Meta

Hierarchy:

```text
Metadata
├── Summary
├── CopyMetadataButton
└── MetadataTable
    ├── Group
    ├── Field
    └── Value
```

Copy metadata shall copy the selected or complete metadata record according to the defined action.

### Stats

Retain:

- Section header.
- Statistics table.
- Per-channel metrics.
- Numerical conventions note.

The statistics shall always be associated with the currently selected source or result asset.

### Histogram

Retain:

- Log-scale checkbox.
- Channel dropdown.
- Histogram canvas.
- Cursor information line.

The histogram shall use the selected asset and documented numerical conventions.

Changing the channel or log-scale option shall update the current histogram without requiring a complete panel rebuild.

### ROI

Retain:

**ROI table**

- Name.
- X.
- Y.
- Width.
- Height.

**Controls**

- New.
- Measure.
- Rename.
- Delete.

**Measurements table**

Displays recorded ROI measurements.

All ROI coordinates shall use the existing stored-pixel coordinate convention.

ROI operations shall remain integrated with the existing undo and redo behavior where available.

## 7.3 Facial Analysis Tab

The Facial Analysis tab shall retain its existing functionality and organize it into logical groups.

Hierarchy:

```text
FacialAnalysisTab
│
├── ConsentSection
│   ├── ConsentNotice
│   └── EnableDisable
│
├── DetectionSettings
│   └── ConfidenceThreshold
│
├── DetectionActions
│   ├── DetectFaces
│   └── Refresh
│
├── OverlaySettings
│   ├── Boxes
│   ├── Landmarks
│   ├── Mask
│   └── MaskOpacity
│
├── FacesList
├── LandmarksTable
├── MeasurementsTable
│
└── FacialActions
    ├── DeleteFace
    ├── DeleteImage
    ├── DeleteAll
    ├── ExportLandmarks
    └── ExtractSelectedFace
```

### Consent section

Retain the consent notice and Enable/Disable control.

The notice must explain the applicable processing purpose and local data handling.

Disabling facial analysis shall stop new facial-analysis tasks from being submitted.

A clear status indicator shall show whether facial analysis is enabled for the current workspace.

### Confidence threshold

Retain the slider and percentage readout.

Changing the threshold shall update the pending configuration.

It must not silently alter already saved results.

A new analysis run should be required to regenerate results under different settings.

### Detection actions

Retain:

- Detect faces.
- Refresh.

Refresh updates the displayed results from the selected asset's recorded analysis runs.

### Overlay controls

Retain independent toggles for:

- Boxes.
- Landmarks.
- Mask.

Retain mask-opacity control.

Overlays shall be composited in a predictable order and shall not modify the source image or its derived artifact.

### Faces list

Selecting an entry shall:

- Highlight the corresponding detection overlay.
- Update the landmarks table.
- Update the measurements table.
- Update the available extraction action.

### Landmarks table

Display available landmarks and coordinates.

### Measurements table

Display available per-image measurements and associated units.

### Deletion actions

Retain:

- Delete face.
- Delete image.
- Delete all.

The UI shall distinguish deleting facial-analysis records from deleting original project assets.

The original image shall never be deleted by a facial-analysis action.

Every destructive action requires a confirmation dialog that clearly states its scope.

### Export landmarks

Exports the selected analysis data using a documented format.

### Extract selected face

Creates an extracted derived image, retaining source-asset references and source coordinates.

## 7.4 ML/DL Studio Tab

Retain all existing sections and actions.

Hierarchy:

```text
MLStudioTab
│
├── RuntimeStatus
├── ModelsList
├── ProblemsLine
├── ModelCard
│
├── ModelActions
│   ├── ImportAdmit
│   └── RunInferenceRefresh
│
├── InferenceRunsList
└── LicenceWarning
```

### ONNX Runtime status

Displays:

- Runtime availability.
- Version.
- Available execution provider.
- Current runtime health.

### Models list

Displays locally registered models.

The selected model updates the model card.

### Problems line

Displays missing files, incompatible metadata, unsupported model formats, and relevant runtime problems.

### Model card

Displays:

- Model name.
- Architecture.
- Model version.
- Task type.
- Input requirements.
- Output specification.
- Model checksum.
- License.
- Source.
- Limitations.

### Model actions

Retain:

- Import / Admit.
- Run Inference / Refresh.

Model admission must complete integrity and licensing checks.

Run Inference shall validate model availability and input compatibility before creating a task.

### Inference runs list

Displays execution history.

Selecting a run shall synchronize the central workspace with the corresponding result or visualization.

### License warning

Must remain visible when a model's licensing information is missing, incomplete, or restricted.

Models that have not passed the commercial-admission requirements shall not be available for official production use.

# 8. Bottom Dock Group

## 8.1 General architecture

The bottom dock group contains exactly two tabs:

1. Activity Console.
2. Tasks.

Results, Matrix Inspector and Workflows are central workspace pages, not bottom dock tabs.

## 8.2 Activity Console

Retain both existing visualization modes:

- Table.
- Text.

Hierarchy:

```text
ActivityConsoleDock
│
├── FilterToolbar
│   ├── MinimumLevel
│   ├── SourceFilter
│   ├── Search
│   └── PauseAutoScroll
│
├── ConsoleDisplayTabs
│   ├── TableView
│   │   ├── Time
│   │   ├── Level
│   │   ├── Source
│   │   └── Message
│   │
│   └── TextView
│
└── ConsoleFooter
    ├── Status
    ├── Copy
    ├── Export
    └── ClearVisible
```

### Filter toolbar

Minimum level:

- DEBUG.
- INFO.
- WARNING.
- ERROR.
- CRITICAL.

The source filter shall provide logger-source filtering.

Search shall support case-insensitive text matching and highlight matches.

Pause auto-scroll shall stop following new output while retaining incoming messages.

### Table tab

Columns:

- Time.
- Level.
- Source.
- Message.

The table shall support sorting and readable column sizing.

### Text tab

A read-only scrolling text presentation of the filtered logs.

### Footer

Retain:

- Status.
- Copy.
- Export.
- Clear visible.

Clear visible must not delete or modify persistent log files.

The existing 50,000-record in-memory ring-buffer policy and batched logging behavior shall remain applicable.

## 8.3 Tasks

Retain:

```text
TasksDock
│
├── TaskTable
│   ├── Task
│   ├── State
│   ├── Progress
│   ├── Message
│   └── Cancel
│
└── TaskActions
    ├── CancelTask
    └── ClearFinished
```

Requirements:

- Display queued, running and completed tasks.
- Show current progress.
- Display task errors.
- Cancel eligible operations.
- Distinguish successful, failed and cancelled operations.
- Clear finished task records without deleting the corresponding project artifacts.

Selecting a task shall support navigation to the associated result where one exists.

# 9. Status Bar

The status bar remains visible at the bottom edge of the main window, above the operating-system window boundary.

Required fields:

| Field | Responsibility |
|---|---|
| Message area | Contextual application feedback |
| Pixel coordinates | Pointer position in image |
| Zoom | Current viewer zoom |
| Task count | Active processing tasks |
| Project state | Saved / Unsaved changes |

The status bar shall adapt when the active central page changes.

For example, pixel coordinates are relevant in Viewer and Matrix pages but may be unavailable in Workflow or Results pages.

Unavailable information shall be hidden or represented neutrally rather than showing stale values from the previous page.

# 10. Dialogs and Transient Interfaces

The following dialogs shall remain available.

| Dialog | Responsibility |
|---|---|
| New Project | Create project |
| Import Images | Select and import image assets |
| Run Analysis | Configure analysis scope |
| Export Analysis | Export analysis results |
| Preferences | Application settings |
| Recovery | Recover interrupted project work |
| About | Application details |
| Help / Conventions | User documentation |
| Facial Consent | Explicit facial-analysis opt-in |

Dialogs must:

- Have descriptive titles.
- Provide clear confirmation and cancellation.
- Preserve validated input where appropriate.
- Present errors close to the relevant control.
- Avoid unnecessary modal interruptions.

The Facial Consent dialog shall be explicit and independent of ordinary image-import operations.

# 11. Seven Workspace Layout Presets

All seven existing preset slots are retained.

Each preset is a complete workspace configuration.

## 11.1 General Analysis — Default

Arrangement:

- Left: Library.
- Center: Viewer.
- Right: Information.
- Bottom: Activity Console.

Purpose: General image inspection and statistical analysis.

## 11.2 Image Processing

Arrangement:

- Left: Tools.
- Center: Viewer.
- Right: Information.
- Bottom: Tasks.

Purpose: Parameter configuration, preview, and transformation comparison.

Expected active state: Tools dock selected.

## 11.3 Facial Analysis

Arrangement:

- Left: Library.
- Center: Viewer.
- Right: Facial Analysis.
- Bottom: Tasks.

Purpose: Per-image face detection, overlays, landmarks and component inspection.

Expected active state: Facial Analysis tab selected.

## 11.4 ML/DL Studio

Arrangement:

- Left: Library.
- Center: Viewer.
- Right: ML/DL Studio.
- Bottom: Tasks.

Purpose: Model selection, inference, visualization and execution monitoring.

## 11.5 Matrix Inspection

Arrangement:

- Left: Library.
- Center: Matrix.
- Right: Information.
- Bottom: Activity Console.

Purpose: Pixel-value inspection and numerical exploration.

## 11.6 Workflow Management

Arrangement:

- Left: Tools.
- Center: Workflows.
- Right: Information.
- Bottom: Tasks.

Purpose: Workflow configuration, validation, decisions and execution.

## 11.7 Results Review

Arrangement:

- Left: Library.
- Center: Results.
- Right: Information.
- Bottom: Activity Console.

Purpose: Review generated artifacts and their provenance.

## 11.8 Layout preset behavior

Changing a preset shall:

1. Activate the corresponding central page.
2. Show the prescribed left dock.
3. Select the appropriate Inspector tab.
4. Activate the appropriate bottom dock tab.
5. Apply the dock arrangement.
6. Preserve all project data and running operations.

It shall not reset the selected project, image, processing results or analysis history.

The application shall also provide Reset Layout.

# 12. Cross-Panel State Synchronization

This is a critical implementation requirement.

The same selected project, source image, derived artifact, analysis run and task must not have independent conflicting representations in different widgets.

## 12.1 Shared workspace context

Introduce a centralized workspace context.

Conceptual structure:

```python
WorkspaceContext:
    project_id
    selected_asset_id
    selected_derived_asset_id
    active_analysis_id
    active_workflow_run_id
    active_task_id
    current_workspace_page
    current_inspector_tab
    current_layout_id
```

The implementation should use typed state and appropriate Qt signals or existing application events.

## 12.2 Synchronization rules

| User action | Expected effect |
|---|---|
| Select image in Library | Viewer, header and Information update |
| Select face in Facial Analysis | Viewer highlights detection and tables update |
| Select model in ML/DL | Model card updates |
| Select inference run | Results and Viewer can inspect the output |
| Select artifact | Results preview and provenance update |
| Select ROI | Viewer overlay and ROI Inspector synchronize |
| Select matrix page | Matrix uses currently selected source asset |
| Switch workspace page | Current project and asset selection remain unchanged |
| Change layout | Dock visibility and central page change without deleting data |
| Select task | Task details and linked results become accessible |

## 12.3 Stale-context protection

Asynchronous operations may finish after the user has changed images.

Therefore, worker results must carry source asset identifiers, generation identifiers, and relevant context.

A late result must not accidentally update the currently displayed image if it belongs to another asset.

Results should be routed to the correct model and artifact record.

# 13. Interaction Design Rules

## 13.1 Selection

Single-click selects.

Double-click opens or activates the relevant working view when appropriate.

Multi-selection shall not unintentionally change the primary asset association for unrelated operations.

## 13.2 Processing preview

Preview operations shall be isolated from saved project artifacts until Apply is selected.

When a preview is invalidated by a parameter change, it shall be marked stale and regenerated as required.

## 13.3 Destructive actions

All destructive project actions must identify their actual scope.

Removing an asset from a project, deleting a derived artifact, and deleting facial-analysis records are different operations.

The UI shall not treat them as interchangeable.

## 13.4 Busy states

While operations execute:

- Controls that cannot safely change shall be disabled.
- Progress shall be visible in Tasks.
- Cancellation shall be available when supported.
- The Viewer shall remain usable where possible.
- Errors shall be visible in the relevant panel and Activity Console.

## 13.5 Empty states

Every major workspace page shall provide a useful empty state.

Examples:

- No image selected.
- No imported assets.
- No operation selected.
- No analysis results.
- No registered models.
- No workflow definitions.
- No tasks running.

Do not leave users with blank panels that provide no explanation.

# 14. Visual Design System

## 14.1 Design direction

Pecha shall retain its dark technical visual identity while supporting light and system themes.

### Design characteristics

- Minimal visual noise.
- Clear panel separation.
- Restrained accent colors.
- Readable data tables.
- Consistent spacing.
- Subtle hover and selection states.
- Consistent iconography.
- Limited decorative gradients.
- No excessive animations.

## 14.2 Color semantics

| Semantic purpose | Treatment |
|---|---|
| Normal information | Neutral text |
| Active selection | Primary accent |
| Successful operation | Success color and text |
| Warning | Warning color and label |
| Failure | Error color and label |
| Disabled action | Reduced-contrast state |
| Running task | Progress indicator |

Color shall never be the only indicator of state.

## 14.3 Typography

Use the existing font strategy from PCH-SRS-001:

- Bundled Bangla-capable font for the product name and Bangla strings.
- Suitable UI sans-serif for application text.
- Noto Sans Mono or equivalent for the activity console and numerical data.

The UI shall maintain readable sizing and correct Bengali text shaping.

## 14.4 Density

Three levels of information density shall be distinguished:

- Primary content: central viewer and result previews.
- Secondary content: parameter forms and inspector tables.
- Tertiary content: metadata labels and status indicators.

The system must avoid displaying every available metadata field simultaneously.

# 15. Accessibility and Responsiveness

The UI shall preserve the accessibility requirements established by PCH-SRS-001.

Requirements:

- Keyboard operation for all primary functions.
- Logical focus order.
- Visible focus indicators.
- Accessible widget names.
- Tooltips.
- Appropriate contrast.
- High-DPI scaling.
- X11 and Wayland compatibility.
- Reduced-motion support.

The layout shall be tested at 100%, 150% and 200% display scaling.

The status bar, dock arrangement and parameter forms must remain functional at fractional scaling.

# 16. Persistence and Layout Restoration

The application shall persist presentation state independently from project data.

## 16.1 State to persist

- Window geometry.
- Window maximized state.
- Dock arrangement.
- Dock visibility.
- Active dock tabs.
- Central workspace page.
- Right Inspector tab.
- Information subtab.
- Library internal tab.
- Tools splitter position.
- Results splitter position.
- Active layout preset.
- User-defined layout settings if supported.

## 16.2 Persistence technology

Use the existing Settings Service and QSettings adapter.

Qt's `QMainWindow.saveState()` and `restoreState()` should handle dock arrangements.

Stable dock `objectName` values are mandatory.

Proposed names:

```text
dock.library
dock.tools
dock.navigate
dock.inspector
dock.activity_console
dock.tasks
```

The central workspace state should use versioned settings.

## 16.3 Restoration order

1. Construct the main window.
2. Construct dock containers with stable object names.
3. Restore registered panel content.
4. Restore geometry.
5. Restore dock state.
6. Restore central page.
7. Restore internal tabs.
8. Restore splitter positions.
9. Validate screen availability.
10. Apply fallback layout if restoration fails.

All required dock containers should exist before `restoreState()` is invoked, even when their expensive inner content is initialized lazily.

## 16.4 Layout versioning

Every saved layout must have a version.

If the interface architecture changes incompatibly, an older saved layout shall fall back to the default arrangement rather than leaving docks missing or unusable.

The user's projects and analysis data must remain unaffected.

# 17. Qt Component Specification

| Component | Qt technology |
|---|---|
| Main application | QMainWindow |
| Dock containers | QDockWidget |
| Dock tabs | Native QMainWindow tabification |
| Central page management | QStackedWidget |
| Inspector internal tabs | QTabWidget |
| Library internal tabs | QTabWidget |
| Tools splitter | QSplitter |
| Results splitter | QSplitter |
| Matrix table | QTableView + custom model |
| Task table | QTableView + custom model |
| Console table | QTableView + proxy model |
| Asset grid | QListView or custom model/view |
| Tools tree | QTreeView + model |
| Parameter forms | Standard Qt input widgets |
| Status bar | QStatusBar |
| Settings | Existing QSettings adapter |
| Layout persistence | saveState / restoreState |

Avoid creating a large number of independent widgets when a Qt model/view component can provide the same functionality more efficiently.

# 18. Proposed UI Package Structure

Extend the actual implementation structure after inspecting its current layout.

Target logical organization:

```text
src/pecha/presentation/
│
├── main_window/
│   ├── main_window.py
│   ├── dock_manager.py
│   ├── layout_manager.py
│   ├── action_registry.py
│   └── workspace_context.py
│
├── docks/
│   ├── library_dock.py
│   ├── tools_dock.py
│   ├── navigate_dock.py
│   ├── inspector_dock.py
│   ├── activity_console_dock.py
│   └── tasks_dock.py
│
├── workspace/
│   ├── workspace_stack.py
│   ├── workspace_switcher.py
│   ├── viewer_page.py
│   ├── matrix_page.py
│   ├── results_page.py
│   └── workflows_page.py
│
├── library/
│   ├── asset_browser.py
│   ├── thumbnail_view.py
│   ├── project_page.py
│   └── recent_projects_view.py
│
├── tools/
│   ├── tools_panel.py
│   ├── tool_catalog.py
│   ├── operation_inspector.py
│   ├── parameter_form.py
│   └── preset_controls.py
│
├── inspector/
│   ├── inspector_widget.py
│   ├── information/
│   │   ├── overview.py
│   │   ├── metadata.py
│   │   ├── statistics.py
│   │   ├── histogram.py
│   │   └── roi.py
│   │
│   ├── facial/
│   │   └── facial_analysis_panel.py
│   │
│   └── ml_studio/
│       └── ml_studio_panel.py
│
├── viewer/
│   ├── viewer_widget.py
│   ├── overlay_manager.py
│   ├── pixel_inspector.py
│   └── selection_manager.py
│
├── matrix/
│   └── matrix_inspector.py
│
├── results/
│   └── results_browser.py
│
├── workflows/
│   └── workflow_workspace.py
│
├── console/
│   └── activity_console.py
│
└── tasks/
    └── tasks_panel.py
```

This is a target package map, not a requirement to reproduce files that already exist under different names.

Existing classes, services and adapters should be reused wherever their responsibilities already match.

# 19. UI Implementation Constraints

The following constraints are mandatory.

1. No duplicate project or asset state inside individual panels.
2. No direct infrastructure access from presentation widgets.
3. No processing operations inside button click handlers.
4. No long-running work on the GUI thread.
5. No layout preset may discard project data.
6. No dock may be silently removed from the View → Docks menu.
7. No central workspace page may create a duplicate analysis service.
8. No image preview may overwrite the original asset.
9. No asynchronous result may update the wrong image context.
10. No restored layout may leave the interface inaccessible.
11. No dock visibility operation may cancel an unrelated processing task.
12. No panel migration may break existing project formats.

# 20. Interface Acceptance Criteria

The redesigned interface shall pass the following tests.

### A. Structural tests

- All six dock containers exist.
- All three left docks are tabified.
- Right Inspector contains exactly the three main sections.
- Bottom group contains exactly Activity Console and Tasks.
- Central workspace has all four pages.
- All original panel actions remain reachable.

### B. Functional tests

- Library filters and thumbnail selection work.
- Recent projects open correctly.
- Tools search, categories and inspector work.
- Operation parameter controls validate input.
- Viewer overlays remain synchronized.
- Information tabs update with asset selection.
- Facial-analysis controls preserve their existing actions.
- ML/DL model controls remain functional.
- Matrix navigation and CSV export work.
- Results actions work.
- Workflow validation and execution work.
- Console filters and export work.
- Task cancellation works.

### C. Layout tests

- Seven presets work.
- Docks can be resized.
- Docks can be floated.
- Docks can be hidden.
- Hidden docks can be restored.
- Reset Layout works.
- Layouts survive restart.
- Screen geometry recovery works after monitor changes.

### D. State synchronization tests

- Selecting an asset updates Viewer and Inspector.
- Selecting a face updates overlays and measurements.
- Selecting a result updates provenance.
- Selecting a task can locate its result.
- Switching pages preserves project context.
- Late worker responses do not overwrite current UI context.

### E. Regression tests

- Existing Pecha 1.0 tests remain green.
- Project save and reopen remain functional.
- Journal recovery remains functional.
- Image analysis results remain numerically correct.
- Existing 8-bit and 16-bit image handling remains intact.
- The pre-existing `pecha.py` OSINT CLI and `report.json` remain untouched.

---

# 21. Final UI Architecture Decision

The approved architecture is:

```text
                         PECHA MAIN WINDOW
                               |
                 +-------------+-------------+
                 |                           |
              TOP AREA                  MAIN BODY
                 |                           |
          Menu + Toolbar                    |
                                             |
                   +-------------------------+-------------------------+
                   |                         |                         |
                LEFT DOCK                CENTRAL                   RIGHT DOCK
                   |                    WORKSPACE                     |
             +-----+-----+          +-----+-----+                +-----+-----+
             |     |     |          |     |     | |              |     |     |
             |Library    |          |Viewer    | |              |Information
             |Tools      |          |Matrix    | |              |Facial
             |Navigate   |          |Results   | |              |ML/DL
             |           |          |Workflows | |              |
             +-----------+          +-----------+                +-----------+

                          BOTTOM DOCK
                               |
                       +-------+-------+
                       |               |
                 Activity Console     Tasks

                          STATUS BAR
```

The illustration shows ownership and grouping. The central pages are mutually exclusive workspace views rather than four simultaneous panes.

The finalized architecture has five practical advantages:

1. The central working area stays large.
2. All functions remain available.
3. Users do not need to manage many floating windows.
4. Analytical interfaces receive the space they actually require.
5. The interface remains extensible as Pecha gains additional processing and analysis capabilities.

---

# 22. Document Control

| Field | Value |
|---|---|
| Document ID | PCH-UI-001 |
| Revision | 1.0 |
| Parent | PCH-SRS-001 |
| Product | পেঁচা (Pecha) |
| Architecture approval | Product Owner decisions confirmed |
| UI specification | Prepared |
| Implementation | Not yet started under this specification |
| Quality approval | Pending |
| Final design review | Pending |

**End of PCH-UI-001**