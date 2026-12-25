# পেঁচা — Complete Guide

<div align="center">

# পেঁচা · PECHA

### Image Inspection, Processing, Facial Geometry & ONNX Studio

**User Manual — Version 2.0**

*Exact numbers. Immutable provenance. Repeatable results.*

Local, non-destructive desktop application · Linux · Python ≥ 3.11

</div>

> **Scope note.** The legacy `pecha.py` OSINT CLI and its `report.json` are a
> separate product surface and are not part of this application. Facial data is
> never routed to that CLI or its reports. Pecha itself does not use the network
> at runtime and collects no telemetry.

---

## About this manual

This manual is the authoritative operator reference for পেঁচা 2.0. It explains every panel, tool, parameter, artifact, export path and orchestration mechanism in the desktop application, and — unlike a feature list — it shows you **how to complete real work** with the product: step-by-step procedures, concrete parameter values, worked numeric examples, expected results, and what to do when
something looks wrong.

### Who should read what

| You are…                      | Start here                                                     | Then read                                          |
| ----------------------------- | -------------------------------------------------------------- | -------------------------------------------------- |
| **First-time user**           | §1.2 First run, §1.4 Guided tutorial (15 minutes)              | §6 Viewer, §7 Inspector, §9.3 Preview vs Apply     |
| **Analyst / researcher**      | §2 Core concepts, §7–§8 Analysis & export                      | §10 Orchestration recipes, §11 Matrix, §17 Exports |
| **Image-processing operator** | §9 Tools & the 27 operations                                   | §10 Recipes, §15 Workflows                         |
| **ML practitioner**           | §14 ML/DL Studio (ONNX)                                        | §13 Facial Analysis, §15.6 Decision rules          |
| **Auditor / reviewer**        | §2.5–§2.6 Exact numbers & task systems, §12 Results provenance | §18 Data safety, Appendix D–E                      |

### How this manual is organised

- **Chapters 1–5** — install, concepts, the window, layouts, projects and import.
  Read these once; return to them when a term is unfamiliar.
- **Chapters 6–8** — inspection and analysis: viewer, Inspector sub-tabs, export.
- **Chapters 9–10** — the 27 operations and how to chain them. This is the working
  heart of the manual; every operation has parameters, a use case, a worked
  example and its downstream consumers.
- **Chapters 11–16** — Matrix, Results, Facial Analysis, ONNX Studio, Workflows,
  Console & Tasks.
- **Chapters 17–20 + Appendices** — export formats, safety, troubleshooting,
  glossary, and appendices with sample files you can compare against your own.

### Conventions used in this manual

| Convention                  | Meaning                                                                                                  |
| --------------------------- | -------------------------------------------------------------------------------------------------------- |
| **Bold UI text**            | A button, menu, field or tab exactly as labelled on screen, e.g. **Apply**, **Results → Apply…**         |
| `monospace`                 | A file name, path, operation id, parameter name or literal value, e.g. `denoise.gaussian`, `sigma_x=1.2` |
| `Ctrl+E`                    | A keyboard shortcut. `+` means press together; a literal key is shown as `R`, `F5`, `Esc`                |
| `→`                         | Menu / navigation path, e.g. **View → Layouts → ML/DL Studio**                                           |
| `[Image]`, `[Table]`        | Artifact/output type. Image, Field, Mask, Geometry, Table and Model output are the only output kinds     |
| **Result:** / **Expected:** | The observable outcome if you follow the procedure exactly                                               |
| **Why:**                    | The reasoning a professional needs before trusting a step — not just how to click                        |

> **NOTE** — a fact that prevents a common misunderstanding.
> 
> **TIP** — a faster or safer way to do something you can already do.
> 
> **WARNING** — an action whose consequence is destructive, privacy-relevant or
> easy to misread. Read these before proceeding.
> 
> **EXAMPLE** — concrete numbers and an expected result you can reproduce.

### A note on screenshots and figures

Figures in this manual are schematic diagrams of panel layout and data flow;
your window will match them in structure, and may differ in pixel values,
colours (theme-dependent) and the size you have dragged each dock to. Where a
procedure says “the Results detail pane shows…”, trust the **text labels** in
your build — they are the contract, the diagram is the map.

---

## Contents

1. [Getting started](#1-getting-started)
2. [Core concepts](#2-core-concepts)
3. [The window at a glance](#3-the-window-at-a-glance)
4. [Workspace layouts](#4-workspace-layouts)
5. [Projects and image import](#5-projects-and-image-import)
6. [The Image Viewer](#6-the-image-viewer)
7. [The Information Inspector](#7-the-information-inspector)
8. [Analysis and analysis export](#8-analysis-and-analysis-export)
9. [The Tools panel and the 27 operations](#9-the-tools-panel-and-the-27-operations)
10. [Orchestrating tools](#10-orchestrating-tools)
11. [Matrix Inspector](#11-matrix-inspector)
12. [Results page](#12-results-page)
13. [Facial Analysis](#13-facial-analysis)
14. [ML/DL Studio (ONNX)](#14-mldl-studio-onnx)
15. [Workflows](#15-workflows)
16. [Activity Console and Tasks](#16-activity-console-and-tasks)
17. [Export formats](#17-export-formats)
18. [Data safety and privacy](#18-data-safety-and-privacy)
19. [Troubleshooting](#19-troubleshooting)
20. [Glossary](#20-glossary)
21. [Appendix A — Operation quick reference](#appendix-a--operation-quick-reference)
22. [Appendix B — Facial measurements](#appendix-b--facial-measurements)
23. [Appendix C — Artifact file formats](#appendix-c--artifact-file-formats)
24. [Appendix D — Worked sample outputs](#appendix-d--worked-sample-outputs)
25. [Appendix E — Operator checklists](#appendix-e--operator-checklists)
26. [Appendix F — Frequently asked questions](#appendix-f--frequently-asked-questions)

---

## 1. Getting started

### 1.1 Install and launch

The supported installation path is Linux with Python ≥ 3.11:

```bash
./install-launcher.sh     # one-time: environment, launchers, desktop entry
pecha                     # later launches
```

or run without installing:

```bash
./launch-pecha.sh
```

ONNX Runtime is installed by `setup-env.sh` through the `[ml]` extra. If it is
missing later, the Studio can install it in-app (section 14.2). OpenCV
(`.[opencv]`, installed by default) is also what enables automatic Haar face
detection in the Facial panel (section 13.3).

### 1.2 First run, in order

1. **Create a project** — `Ctrl+N`. Choose a parent folder, a project name, a
   default storage mode and a thumbnail size.
2. **Import images** — `Ctrl+I`, or drop files/folders onto the window.
3. **Select an image** in the Image Library. Viewer, Overview, Metadata,
   Statistics, Histogram and ROI panels update together.
4. **Inspect** pixels and ROIs, or run **Analysis** (`F5`).
5. **Process** with the Tools panel, **analyse faces** in the Facial tab, or
   run an **ONNX model** in ML/DL Studio.
6. **Review results** on the Results page, then **export** CSV, JSON, TIFF,
   PNG or the analysis report (`Ctrl+E`).

Nothing in this sequence modifies a source image.

### 1.3 System requirements and installation verification

| Requirement      | Minimum                                            | Notes                                                                      |
| ---------------- | -------------------------------------------------- | -------------------------------------------------------------------------- |
| Operating system | Mainstream glibc Linux                             | `install-launcher.sh` creates the environment, launchers and desktop entry |
| Python           | ≥ 3.11                                             | The installer repairs/provisions `.venv`; see §1.1                         |
| Disk (project)   | One copy of each imported image in *Copy* mode     | *Link* mode stores only a reference; budget accordingly                    |
| Memory           | Enough for the largest image × working copies      | Whole-image operations (Canny, CLAHE) have megapixel guards; see §9.4      |
| Network          | **Only** to download packages (incl. ONNX Runtime) | No runtime network use; no telemetry                                       |

**EXAMPLE — verify a fresh install (2 minutes).**

1. Run `./install-launcher.sh`, then launch `pecha`.
2. Open **Help → About**. Confirm the version reads `1.0.x` and the Qt binding
   line is present.
3. Press `F1` (**Help → Numerical Conventions & Shortcuts**). If this opens,
   your build is healthy.
4. If you plan to use models, open **ML/DL Studio** and read the header:
   **Expected:** either an ONNX Runtime version number, or `not installed` with
   an **Install ONNX Runtime…** button. “Not installed” on a fresh machine is
   recoverable in one click (§14.2), not a failure.

> **NOTE** — A missing ONNX Runtime never blocks inspection, analysis, tools or
> workflows. It blocks only learned-model inference (§14). A missing OpenCV
> extra blocks only *automatic* Haar detection in the Facial panel (§13.3).

### 1.4 Guided tutorial — your first 15 minutes

This tutorial takes one ordinary photograph from import to an exported,
auditable result. Keep the defaults unless a step says otherwise.

**Step 1 — Create the project (2 min).** Press `Ctrl+N`. Name it `Fieldwork`,
choose a parent folder you can find again, keep **Copy images into project**
and 128 px thumbnails. Click **OK**.
**Expected:** an empty Library, the Project tab shows `Fieldwork`, and the
status bar shows no unsaved-changes dot after the first autosave.

**Step 2 — Import (1 min).** Press `Ctrl+I`, choose **Copy**, *Skip duplicates*,
tick **Include subfolders** if your photos are nested, then **Choose files…**
and pick one JPEG. Dropping a folder onto the window works too.
**Expected:** a thumbnail appears; the status bar reports
`Imported 1 · skipped 0 · failed 0 · cancelled 0`. A second import of the same
file reports it as skipped — that is duplicate protection, not an error.

**Step 3 — Inspect before you touch anything (3 min).** Select the thumbnail.
Read the **Overview** sub-tab (dimensions, format, SHA-256), then **Stats**
(mean/median per channel), then hover the **Histogram**.
**EXAMPLE — reading Stats like a professional.** Suppose the luminance row
reads `mean 118.4 · median 126 · std 41.2 · min 0 · max 243`. The mean sitting
*below* the median tells you the tonal mass is in the shadows with a bright
tail; `max 243` (not 255) tells you highlights are not clipped at the ceiling.
You have already learned something true about the exposure without editing.

**Step 4 — Pin a pixel and draw an ROI (3 min).** Click a bright pixel in the
Viewer; the inspector strip confirms its channel values. Press `R`, drag a
rectangle around the subject, press `Esc`. The **ROI** sub-tab lists it and
measures it automatically.
**Expected:** ROI measurements equal a hand-check on the Matrix page (§11) for
the same rectangle — half-open `[x,x+w) × [y,y+h)`, so a 10×10 ROI contains
exactly 100 pixels per channel.

**Step 5 — Run analysis for the record (1 min).** Press `F5`, choose
**Current image**, keep histograms on.
**Expected:** Stats/Histogram are now *stored records* tied to the source
checksum — not just on-screen numbers. If you later overwrite the source file,
they are labelled **STALE** instead of silently wrong (§8).

**Step 6 — Process one thing, non-destructively (3 min).** Switch the left dock
to **Tools** (`Alt+2` Image Processing layout). Select **Contrast stretch**,
leave `mode=percentile` (1 / 99), click **Preview**, then **Apply**.
**Expected:** the preview thumbnail updates within ~150 ms of a parameter edit;
**Apply** creates a *new* artifact on the Results page and shows it in the
Viewer. The source image is byte-identical to import (same SHA-256 in
Overview).

**Step 7 — Review provenance, then export (2 min).** Open **Results**, select
the stretch artifact. Read the provenance block: operation, version, backend,
parameters, duration, saturation. Then **Export…** and save the TIFF.
**Result:** you now own (a) an untouched source, (b) a reproducible derived
image, and (c) a record that proves exactly how (b) was made. That trio — not
any single edit — is the product's value proposition.

> **TIP** — Repeat Steps 3–7 on a second image. Notice that Stats, the ROI
> workflow and the stretch parameters carry over unchanged; only the selected
> asset changes. Everything in Pecha is selection-driven.

---

## 2. Core concepts

### 2.1 Project

A project is a self-contained folder with an atomic, schema-validated manifest.
It owns imported copies (or links), thumbnails, analysis records, processing
graphs, derived artifacts, workflows, runs and exports. A lock file prevents two
writers. Source files are opened read-only.

### 2.2 Source asset vs derived artifact

| Kind                 | Meaning                                                                      | Stored as                                 |
| -------------------- | ---------------------------------------------------------------------------- | ----------------------------------------- |
| **Source asset**     | An image imported into the project, identified by SHA-256.                   | Original file (copied or linked)          |
| **Analysis result**  | Statistics, histogram, ROI or metadata record for a source asset.            | Project analysis index                    |
| **Derived artifact** | Output of a processing operation or model inference, with lineage.           | Content-addressed file under `artifacts/` |
| **Workflow run**     | A persisted execution of a declarative DAG, including decisions and reviews. | `workflows/runs/<run_id>/`                |

Derived artifacts are immutable and content-addressed. Repeating the same
operation, parameters, backend and input reuses the cached artifact instead of
recomputing it.

### 2.3 Operations, backends and graphs

An **operation** is a declarative spec: typed inputs, typed outputs, parameters
and numeric conventions. A **backend** executes it. The default backend is the
NumPy reference backend; OpenCV is an optional accelerator. Each application of
an operation is recorded in a processing graph with:

- operation id and version,
- backend id and version,
- canonical parameters,
- input content hash,
- output artifact,
- duration, saturation count and warnings,
- a coordinate transform back to the source.

### 2.4 Coordinate convention

All coordinates address the **stored pixel grid**, origin top-left, `x` right,
`y` down. EXIF orientation is metadata only and is never applied. The pixel
corner convention is `pecha.corner.v1`: pixel `(i, j)` spans
`[i, i+1) × [j, j+1)` and its centre is `(i+0.5, j+0.5)`. ROIs are **half-open**:
`[x, x+w) × [y, y+h)`.

### 2.5 Exact numbers

- Integer images use exact integer accumulation.
- Float images accumulate in float64.
- Standard deviation is the **population** value (`ddof = 0`).
- NaN and ±Inf are excluded from moments and counted separately.
- Luminance is Rec. 709 (`0.2126 R + 0.7152 G + 0.0722 B`) at source precision.
- Integer histograms use native bins (256 for 8-bit, 65,536 for 16-bit); float
  histograms use 1,024 bins over the finite range.

**EXAMPLE 2.1 — Coordinates you can verify by hand.** A 4×3 image (width 4,
height 3) has pixels addressed `(x,y)` with `x ∈ 0..3`, `y ∈ 0..2`. An ROI at
`X=1, Y=0, W=2, H=2` covers columns 1–2 and rows 0–1: **four** pixels —
`(1,0) (2,0) (1,1) (2,1)` — never eight, never including column 3. Its pixel
count in Stats is 4. If your mental model ever disagrees with the count, the
half-open rule wins; it is what makes adjacent ROIs tile without overlap or
gaps.

**EXAMPLE 2.2 — Why the mean is printed as a rational, not a guess.** An 8-bit
channel with samples `[0, 255, 255]` has mean `510/3 = 170` *exactly*. Pecha
accumulates in integers and only renders decimal at display time, so summing a
50 MP 16-bit image cannot drift the way a float32 running total would. The
exported CSV carries the same value, so a spreadsheet recomputation matches.

**EXAMPLE 2.3 — Population vs sample standard deviation.** For samples
`[10, 20, 30]` the population std (`ddof=0`, Pecha's convention) is
`sqrt(((10-20)² + 0 + (30-20)²)/3) = sqrt(200/3) ≈ 8.165`, whereas the sample
std (`ddof=1`) is `10.0`. If a colleague's tool reports 10.0 for the same
pixels, neither tool is “wrong” — they answer different questions. Pecha's
choice is documented here and in **Help → Numerical Conventions** so your
numbers are reproducible and comparable across projects.

**EXAMPLE 2.4 — NaN is data, not zero.** A float TIFF containing three NaNs
reports `nan_count = 3` and excludes them from mean/std. Silently treating NaN
as 0 would bias every statistic; counting them separately preserves both the
number and the evidence that the source was imperfect.

### 2.6 Three independent task systems

| System             | Runs                                       | Produces                                          | Where                          |
| ------------------ | ------------------------------------------ | ------------------------------------------------- | ------------------------------ |
| **Analysis**       | Statistics/histograms/ROI measurements     | Analysis records                                  | Information Inspector, `F5`    |
| **Image tools**    | Deterministic catalogue operations         | Derived image/field/mask/geometry/table artifacts | Tools panel or Results → Apply |
| **Learned models** | ONNX inference with typed adapters         | Geometry or mask artifacts                        | ML/DL Studio                   |
| **Workflows**      | Declarative chains of catalogue operations | Artifacts, decisions, reviews                     | Workflows page                 |

These systems share the same project and selection, but they do not silently
trigger one another. A tools result does not overwrite analysis; a model result
does not overwrite the source.

---

## 3. The window at a glance

### 3.1 Panels

| Region       | Panel                        | What it shows                                                                    |
| ------------ | ---------------------------- | -------------------------------------------------------------------------------- |
| Top          | **Menu bar**                 | File, Edit, View, Analysis, Help commands                                        |
| Top          | **Toolbar**                  | New/Open/Save/Import, Run Analysis, ROI Mode, Fit/Actual, layout preset dropdown, navigation (Projects/Image Library/Analysis/Tasks/Preferences/About) |
| Central      | **Viewer**                   | Source image, previews, ROI rectangles, facial overlays, pixel inspector         |
| Central      | **Matrix**                   | Exact stored values in 50 × 25 pages                                             |
| Central      | **Results**                  | Derived artifacts, typed detail and provenance                                   |
| Central      | **Workflows**                | Definitions, validation, runs, decisions, reviews                                |
| Left group   | **Library**                  | Image Library and Project tabs                                                   |
| Left group   | **Tools**                    | Operation catalogue and parameter inspector                                      |
| Right        | **Inspector → Information**  | Overview, Meta, Stats, Histogram, ROI                                            |
| Right        | **Inspector → Facial**       | Consent, detection, face list, landmarks, measurements                           |
| Right        | **Inspector → ML/DL Studio** | Runtime, model cards, import/admit/infer, run list                               |
| Bottom group | **Activity Console**         | Live filterable log records, Table/Text views                                    |
| Bottom group | **Tasks**                    | Background jobs with progress and cancellation                                   |
| Bottom       | **Status bar**               | Pointer, zoom, active task count, unsaved-change indicator                       |

All docks can be dragged, tabified, floated and resized. Central split panes
(Tools catalogue/inspector, Results master/detail) have their own drag handles.
Panels scroll rather than clipping content.

### 3.2 Menus

| Menu         | Commands                                                                                                                                                         |
| ------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **File**     | New (`Ctrl+N`), Open (`Ctrl+O`), Open Recent, Save (`Ctrl+S`), Save As (`Ctrl+Shift+S`), Close (`Ctrl+W`), Import (`Ctrl+I`), Export (`Ctrl+E`), Quit (`Ctrl+Q`) |
| **Edit**     | Undo (`Ctrl+Z`), Redo (`Ctrl+Shift+Z`), ROI Mode (`R`), Remove (`Delete`), Clear collection, Preferences (`Ctrl+,`)                                              |
| **View**     | Docks submenu, Workspace pages, Fit (`Ctrl+0`), Actual (`Ctrl+1`), Layouts, Reset Layout, Theme                                                                  |
| **Analysis** | Run Analysis (`F5`), Cancel Task, Export                                                                                                                         |
| **Help**     | Conventions & Shortcuts (`F1`), Open Log Folder, Recover Session, About                                                                                          |

### 3.3 Workspace pages

The central area has four switchable pages, also available from
`View → Workspace`:

- **Viewer** — image inspection and overlays.
- **Matrix** — exact numeric page inspection.
- **Results** — artifact review, provenance, export, apply and delete.
- **Workflows** — workflow validation, runs, decisions and review.

The page switcher is the row of buttons at the top of the central area. Switching
pages never changes the selected image or any data.

### 3.4 Keyboard shortcuts

| Shortcut                                                   | Action                                      |
| ---------------------------------------------------------- | ------------------------------------------- |
| `Ctrl+N` / `Ctrl+O` / `Ctrl+S` / `Ctrl+Shift+S` / `Ctrl+W` | New / Open / Save / Save As / Close project |
| `Ctrl+I` / `Ctrl+E`                                        | Import images / Export analysis             |
| `F5`                                                       | Run Analysis                                |
| `R`                                                        | Toggle ROI selection mode                   |
| `Ctrl+0` / `Ctrl+1`                                        | Fit to window / Actual size                 |
| Mouse wheel                                                | Zoom at cursor                              |
| Drag in ROI mode                                           | Draw a rectangle                            |
| `Delete` / `Backspace` in ROI mode                         | Delete the selected ROI                     |
| Arrow keys in the viewer                                   | Pan                                         |
| `+` / `-` / `0` / `1` / `Home`                             | Zoom in / out / fit / actual / fit          |
| `Ctrl+Z` / `Ctrl+Shift+Z`                                  | Undo / redo ROI and asset changes           |
| `Ctrl+,`                                                   | Preferences                                 |
| `F1`                                                       | Conventions & shortcuts                     |
| `Alt+1` … `Alt+7`                                          | Layout presets                              |
| Click in the viewer                                        | Pin a pixel readout; click again to move    |

### 3.5 Top-bar navigation and dialogs

The former Navigate dock is gone: its six destinations are now actions on
the **top toolbar** (right-hand group, after the Layout preset). They change
nothing except which panel is brought forward:

| Entry             | Effect                                                 |
| ----------------- | ------------------------------------------------------ |
| **Projects**      | Shows the Project tab of the Library dock              |
| **Image Library** | Shows the Image Library tab of the Library dock        |
| **Analysis**      | Raises the Inspector and selects the **Stats** sub-tab |
| **Tasks**         | Raises the Tasks dock                                  |
| **Settings**      | Opens **Preferences** (see below)                      |
| **About**         | Opens the About dialog                                 |

**Preferences** (`Ctrl+,`) controls theme (Follow system / Light / Dark),
thumbnail size (64–256 px), autosave interval (30–600 s), default storage mode,
console minimum level, reduced motion and recursive import. **Reset to
Defaults** restores the shipped values.

**Help → Numerical Conventions & Shortcuts** (`F1`) is the in-app reference for
coordinate rules, statistics rules, formats, shortcuts and the privacy boundary.
**Help → About** shows the version, numerical conventions, libraries and the
no-network/no-telemetry statement. **Help → Recover Session…** reopens the
recovery dialog for the current project.

---

## 4. Workspace layouts

Layout presets rearrange presentation only. They never change project data,
selection or running tasks. Use the toolbar dropdown, `View → Layouts`, or
`Alt+1`…`Alt+7`.

| #   | Preset                  | Left dock    | Central page | Inspector tab | Bottom  | Best for                     |
| --- | ----------------------- | ------------ | ------------ | ------------- | ------- | ---------------------------- |
| 1   | **General Analysis**    | Library      | Viewer       | Information   | Console | Default inspection           |
| 2   | **Image Processing**    | Tools (wide) | Viewer       | Information   | Tasks   | Parameter tuning and preview |
| 3   | **Facial Analysis**     | Library      | Viewer       | Facial        | Tasks   | Face review with overlays    |
| 4   | **ML/DL Studio**        | Library      | Viewer       | ML/DL Studio  | Tasks   | Model import and inference   |
| 5   | **Matrix Inspection**   | Library      | Matrix       | Information   | Console | Exact pixel values           |
| 6   | **Workflow Management** | Tools        | Workflows    | Information   | Tasks   | Workflow validation and runs |
| 7   | **Results Review**      | Library      | Results      | Information   | Console | Artifact review and export   |

`View → Reset Layout` restores the default dock arrangement. The last used
preset is remembered between sessions. Every preset leaves all docks available;
`View → Docks` can re-show any hidden panel.

---

## 5. Projects and image import

### 5.1 Create, open and save

**New Project** asks for:

- **Name** — becomes the folder and manifest name.
- **Parent folder** — must exist.
- **Storage** — *Copy images into project* (recommended) or *Link to source
  files*.
- **Thumbnail size** — 64–256 px.

The project is created at `<parent>/<name>/` with `<name>.pechaproj` inside.
The target folder must be empty. **Save As** copies the whole project to a new
parent folder and name. **Close** prompts if there are unsaved changes.

### 5.2 Project folder layout

```
MyProject/
├── MyProject.pechaproj          # atomic JSON manifest (+ .bak)
├── assets/                      # copied source images (linked mode stores refs)
├── thumbnails/                  # cached thumbnails
├── analysis/                    # statistics/histogram/ROI records
├── exports/                     # default analysis export destination
├── artifacts/                   # content-addressed derived artifacts
├── processing/graphs/           # processing graph records
├── workflows/
│   ├── definitions/             # saved workflow JSON
│   └── runs/<run_id>/           # run.json, decisions.json, reviews.json
└── .pecha/
    ├── journal/                 # autosave journals
    └── trash/                   # removed project-owned copies
```

### 5.3 Import options

**Import Images** (`Ctrl+I`) offers:

- **Copy into project** — the source is copied; removing the asset moves the
  project copy to trash.
- **Link to source** — the original is read in place; Pecha never writes it.
- **Include subfolders** — recursive folder import.
- **Duplicates** — *Skip duplicates* (by content) or *Import anyway*.
- Choose one or more files, or one or more folders.

Supported inputs are recognised by content signature: **PNG** (including
8-/16-bit), **JPEG**, **TIFF** (including 16-bit and float), **BMP** and
**WebP**. Unsupported or mislabelled files are skipped and reported.

A summary reports imported, skipped, failed and cancelled counts, with details
for skipped/failed items.

### 5.4 Image Library

The Library dock has two tabs:

- **Image Library** — thumbnail grid with filename, format, dimensions and a
  status dot. A filter row provides filename filter, status filter, format
  filter and sort by name/imported/size. Multi-selection is supported.
- **Project** — project name, summary, and recent projects.

Status colours:

| Status              | Meaning                                |
| ------------------- | -------------------------------------- |
| Pending / Importing | Work in progress                       |
| Ready               | Healthy asset                          |
| Analysis stale      | Source checksum changed since analysis |
| Missing             | Linked or copied file absent           |
| Modified externally | Linked source changed                  |
| Failed              | Import/decode failed                   |

Removing assets asks for confirmation. Project-owned copies go to `.pecha/trash`
and are permanently deleted at the next successful save; linked originals are
never touched. **Clear collection** removes all images from the project.

### 5.5 Recovery

Pecha writes autosave journals. If a newer journal exists when a project opens,
a recovery dialog offers **Recover**, **Discard**, or **Save Recovered As Copy**.
`Help → Recover Session…` exposes the same choice later. The previous manifest is
kept as `.bak`.

---

## 6. The Image Viewer

The Viewer shows the source image or a derived preview. It displays:

- filename, dimensions, dtype and load state in the header,
- a checkerboard for transparent regions,
- ROI rectangles,
- facial overlay boxes, landmark skeletons and label masks,
- a pixel inspector strip at the bottom.

### 6.1 Navigation

| Action            | How                                 |
| ----------------- | ----------------------------------- |
| Zoom              | Mouse wheel (anchored under cursor) |
| Pan               | Drag with the left mouse button     |
| Fit               | `Ctrl+0`, `Home`, toolbar *Fit*     |
| Actual size       | `Ctrl+1`, toolbar *Actual*          |
| Zoom in/out       | `+` / `-`                           |
| Pan by keyboard   | Arrow keys                          |
| Pin pixel readout | Click a pixel; click again to move  |

The pixel inspector reports coordinates, channel values and Rec. 709 intensity.
A pixel grid appears at high zoom. The status bar mirrors pointer coordinates and
zoom percentage while the Viewer/Matrix page is active.

### 6.2 ROI editing

1. Press `R`, or click **ROI Mode**, or use the ROI tab's **New** button.
2. Drag a rectangle. It is created, clipped to the image, listed in the ROI tab
   and measured automatically after a short debounce.
3. Select an ROI to highlight it in the viewer and in the ROI table.
4. Edit X/Y/W/H directly in the ROI table, or drag the rectangle/handles.
5. Rename or delete from the ROI tab or press `Delete` in ROI mode.
6. Press `Esc` or toggle ROI mode off to leave drawing mode.

Measurements slice the source array, not the display preview. Editing geometry
recomputes them and records the source checksum. A changed source makes the run
**stale**, which is labelled rather than silently reused.

### 6.3 Derived previews and overlays

Tools-panel processing previews display a derived array in this viewer without
changing the source selection. (Results-page visualization is separate: it
composites selected results over the original inside the Results page itself
and never touches this Viewer tab — §12.3.) Facial overlays use solid green
boxes for model predictions and dashed amber boxes for manually reviewed boxes.
Masks are drawn with adjustable opacity.

---

## 7. The Information Inspector

The **Information** tab contains five sub-tabs plus the pixel inspector.

### 7.1 Overview

Shows image ID, format, dimensions, megapixels, colour mode, source bit depth,
channels, alpha, ICC presence, storage mode, file size, SHA-256, import time and
status. Warnings (missing file, modified link, decode caveats) appear in amber.

### 7.2 Meta

A three-column table of file, image, ICC, EXIF and raw metadata. **Copy
metadata** copies a readable text form. ICC profiles are reported but never
applied to the stored grid.

### 7.3 Stats

Per-channel and luminance table with minimum, maximum, mean, median, population
standard deviation, count, NaN count and Inf count. The header shows dimensions,
sample count and a **STALE** marker when the source changed. Integer statistics
are exact; float statistics use float64.

### 7.4 Histogram

A painted histogram with:

- **Log scale** toggle,
- channel selector,
- per-channel overlays,
- hover readout showing bin range, pixel count and cumulative percentage.

Integer bins are native; float bins span the finite range. Counts sum to the
finite sample count.

### 7.5 ROI

The ROI table lists name, X, Y, W, H. Buttons: **New**, **Measure**, **Rename…**,
**Delete**. The lower table shows pixel count, min, max, mean, median and
population standard deviation per channel for the selected ROI. Geometry edits
are validated and clipped.

### 7.6 Analysis workflow

1. Select one or more images.
2. Press `F5` or **Analysis → Run Analysis…**.
3. Choose **Current image**, **Selected images** or **All images**, and whether
   to compute histograms.
4. Watch progress in **Tasks**; results appear in Stats/Histogram for the
   selected image.

Analysis runs are recorded per asset and per ROI. Exporting without stored
results recomputes from the source and stamps the method/version.

---

## 8. Analysis and analysis export

### 8.1 Export dialog

`Ctrl+E` or **Analysis → Export…** opens **Export Analysis**:

| Option                               | Meaning                                                            |
| ------------------------------------ | ------------------------------------------------------------------ |
| **Scope**                            | Current image, Selected images, or All images in project           |
| **Content**                          | Statistics, Histograms, ROI measurements, Metadata                 |
| **Include raw histogram bin counts** | Adds full count arrays to JSON; in CSV this expands histogram rows |
| **Format**                           | CSV (RFC 4180) or JSON (`pecha.export/1`)                          |
| **Destination**                      | Defaults to the project `exports/` folder                          |

At least one content type is required. Existing results are used; missing ones
are recomputed during export. If no records are available for the chosen scope,
the task fails with a clear message.

### 8.2 CSV

RFC 4180, UTF-8, CRLF, one measurement per row. Columns include record type,
image id, filename, SHA-256, ROI id/name, channel, metric, value, bin start/end,
method and version, timestamp, app version and library versions. Text beginning
with `=`, `+`, `-` or `@` is prefixed with an apostrophe to neutralise spreadsheet
formula injection.

### 8.3 JSON

```json
{
  "schema": "pecha.export/1",
  "application": {"name": "Pecha", "version": "1.0.0"},
  "generated_at": "2026-01-01T00:00:00Z",
  "scope": "current",
  "records": [ ... ]
}
```

Each record contains provenance: image id, filename, checksum, method,
method version, parameters, timestamp, app version and library versions.
Statistics records add per-channel measurements; histogram records add bin
metadata and optional raw counts; ROI records add the rectangle; metadata
records add the extracted metadata tree.

---

## 9. The Tools panel and the 27 operations

### 9.1 Panel anatomy

The Tools panel is a two-column dock:

**Left column — catalogue**

- Always-visible **Search** across names, ids, categories and keywords.
- Pinned **Favourites** and **Recent** groups.
- Categories: Geometry, Colour, Denoise, Enhance, Normalize, Edge, Quality,
  Facial.
- Double-clicking an operation applies it with current parameters.

**Right column — inspector**

- Operation title, description and favourite star.
- **Preset** dropdown plus **Save…** for named parameter presets per operation.
- Schema-generated parameter form with exact spin boxes and, where a finite
  range exists, a Blender-style slider.
- Inline validation/error label.
- Preview thumbnail.
- Backend label.
- **Preview**, **Apply**, **Reset**.

### 9.2 Parameter widgets

| Kind   | Widget                                 | Behaviour                       |
| ------ | -------------------------------------- | ------------------------------- |
| Float  | Decimal spin box (6 decimals) + slider | Typing and sliding stay in sync |
| Int    | Integer spin box + slider              | Bounded ranges enforce limits   |
| Bool   | Checkbox                               | Immediate preview debounce      |
| Choice | Combo box                              | Options from the spec           |
| String | Line edit                              | Validated length                |

Parameters with `visible_if` are hidden when irrelevant but still validate
against defaults. Invalid values are collected and reported before Apply.

### 9.3 Preview vs Apply

**Preview**

- Runs on a downscaled copy (longest side ≤ 1024 px) for interactivity.
- Never writes an artifact and never enters the cache.
- Debounces at 150 ms after parameter edits.
- Only image-producing operations can preview; tables and geometry show a
  message instead.
- Shows saturation count when pixels clip.

**Apply**

- Queues a background task (watch **Tasks**).
- Validates parameters, input type and resource limits.
- Uses tiled execution where the operation is pointwise/local.
- Commits an immutable artifact, updates the processing graph, selects the
  result in the Results page and displays it in the viewer.
- If an identical result is cached, it is reused and the status says so.

**Non-image inputs:** the Tools panel works on the selected **source image**.
Operations whose first input is not an image (currently `face.measure`, which
needs Geometry) are refused inline. Produce the required artifact first, then
use **Results → Apply…** or a workflow.

### 9.4 Operation reference

Notation: parameters are `name = default` with bounds/choices; outputs are in
**[brackets]**. “Downstream” describes what the produced artifact can feed.

#### 9.4.1 Geometry

| Operation                                  | Parameters                                                                                                                                                                                                            | Produces | Use when                                                          | Downstream                              |
| ------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------- | ----------------------------------------------------------------- | --------------------------------------- |
| **Crop** `geom.crop`                       | `x=0`, `y=0`, `width=100`, `height=100`                                                                                                                                                                               | Image    | Isolate a region; remove borders                                  | Chain, view, export TIFF                |
| **Rotate 90° steps** `geom.rotate90`       | `turns="1"` (`1`,`2`,`3` clockwise quarter turns)                                                                                                                                                                     | Image    | Exact orientation changes without interpolation                   | Chain, compare, export                  |
| **Rotate (arbitrary angle)** `geom.rotate` | `angle=0` (−360…360), `interpolation=bilinear` (nearest/bilinear/bicubic/lanczos/area), `canvas=expand` (`expand`,`keep`), `border=constant` (reflect101/reflect/replicate/constant), `fill=0`, `preserve_dtype=True` | Image    | Straighten scans, level horizons                                  | Chain, export                           |
| **Resize** `geom.resize`                   | `scale=1.0` (0.01…20), `width=0` (0 = from scale), `height=0`, `interpolation=auto` (auto/nearest/bilinear/bicubic/lanczos/area), `preserve_aspect=True`                                                              | Image    | Downscale for speed, upscale for inspection, normalise dimensions | Tools/Results chain, model prep, export |

Notes:

- `geom.crop` records a translation transform back to the source, so facial
  boxes and landmarks remain interpretable.
- `geom.rotate90` is a pure array permutation; no resampling.
- `geom.resize` with explicit width/height overrides `scale`. `auto` selects
  area for reduction and bicubic for enlargement. `preserve_aspect` adjusts the
  unspecified dimension.
- Rotating with `canvas=keep` may crop corners; use `expand` to keep everything.

**EXAMPLE — Straightening a tilted scan.** A 3000×2000 scan is tilted −2.5°.
Apply `geom.rotate` with `angle=2.5`, `interpolation=bicubic`,
`canvas=expand`, `border=replicate`. **Expected:** the text baselines are level, the canvas grows (you keep every corner), and the edge fill replicates the border pixels instead of showing black wedges. Then run `geom.crop` to trim the replicated margins — the crop's transform still maps every pixel back to the original scan, so a later face box drawn on the straightened page remains meaningful in source coordinates.

**EXAMPLE — Exact 90° work.** Rotating a portrait phone photo upright needs no guessing: `geom.rotate90` with `turns` `1`/`2`/`3` is a pure permutation.


**Why it matters:** unlike `geom.rotate`, no interpolation blurs a single pixel, so a subsequent `quality.metrics` sharpness is comparable before/after.

**EXAMPLE — Resize with intent.** Halve a 6000×4000 photo for a fast edge pass:
`geom.resize` `scale=0.5`, `interpolation=auto` (area for reduction) →
3000×2000, ~4× faster Sobel. To normalise a folder of mixed sizes to width
1600 while preserving aspect: `width=1600`, `height=0`, `preserve_aspect=True`, `interpolation=area`.

#### 9.4.2 Colour

| Operation                                | Parameters                                                                                                                                   | Produces                   | Use when                                                           | Downstream                              |
| ---------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------- | ------------------------------------------------------------------ | --------------------------------------- |
| **Grayscale** `color.grayscale`          | `standard=rec709` (`rec709`,`rec601`), `rounding=half_up` (`half_up`,`half_even`), `preserve_dtype=True`                                     | Image                      | Edge/statistics work, document scans, dimensionality reduction     | Edges, stretch, export                  |
| **Convert colour space** `color.convert` | `target=hsv` (`rgb`,`gray`,`hsv`,`lab`,`ycbcr`), `standard=bt601` (`bt601`,`bt709`), `range=full` (`full`,`limited`), `preserve_dtype=False` | Image (float32 by default) | Separate hue/saturation, perceptual Lab work, video-range handling | Analysis, export, further normalisation |

Notes:

- Grayscale is Rec. 709 luminance by default, matching the application’s
  statistical convention. Rec. 601 is selectable for legacy/video material.
- Colour conversion uses D65 for CIELAB. `preserve_dtype=False` deliberately
  yields float32 because colour models do not fit integer ranges.

**EXAMPLE — Choosing Rec. 709 vs Rec. 601.** A broadcast still was encoded with BT.601 primaries. `color.grayscale` with `standard=rec601` matches its encoding; the default `rec709` would weight green slightly differently and shift every downstream edge.

 **Rule:** match the standard to the source's encoding, not to your preference. When in doubt, the catalogue default (`rec709`) matches Pecha's own luminance/statistics convention.

**EXAMPLE — Lab for a colour-distance question.** Convert to Lab
(`target=lab`, `standard=bt709`, `preserve_dtype=False` → float32), then export TIFF. In Lab, Euclidean distance approximates *perceived* colour difference — the right space for “are these two patches the same cloth?” questions, and the wrong space for “how bright is it?” (use grayscale luminance for that).

#### 9.4.3 Denoise

| Operation                                | Parameters                                                                                                                                                       | Produces | Use when                                               | Downstream             |
| ---------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------- | ------------------------------------------------------ | ---------------------- |
| **Gaussian blur** `denoise.gaussian`     | `sigma_x=1.0`, `sigma_y=1.0` (0…100 px), `border=reflect101` (reflect101/reflect/replicate/constant), `constant=0` (when border=constant), `preserve_dtype=True` | Image    | Mild smoothing before edges or thresholds              | Edges, quality, export |
| **Median filter** `denoise.median`       | `kernel=3` (3…15, odd), `border=reflect101`, `preserve_dtype=True`                                                                                               | Image    | Salt-and-pepper / impulse noise while preserving edges | Edges, Canny, export   |
| **Bilateral filter** `denoise.bilateral` | `sigma_space=3.0` (0.1…50 px), `sigma_color=0.1` (0.001…1 range fraction), `border=reflect101`, `preserve_dtype=True`                                            | Image    | Edge-preserving cleanup of photographs                 | Enhance, edges, export |
| **Non-local means** `denoise.nlm`        | `strength=0.05` (0.001…0.5), `patch=7` (3…11), `search=21` (5…31), `border=reflect101`, `preserve_dtype=True`                                                    | Image    | High-quality denoise on small/medium images; slow      | Enhance, export        |

Notes:

- Bilateral `sigma_color` is a fraction of the value range, not an absolute
  intensity.
- NLM is limited to 24 MP and is substantially slower than the other filters.
- Denoise before edge detection or quantisation, not after.

**EXAMPLE — Salt-and-pepper vs Gaussian noise (pick the right filter).**
Photocopy speckles (isolated black/white pixels) → `denoise.median` `kernel=3`:
a 3×3 median deletes a lone speck while leaving a step edge intact.
Sensor read-noise (fine grain everywhere) → `denoise.gaussian` `sigma_x=1.0`:
a soft blur trades a little sharpness for a lot of SNR before Canny.
Photograph grain you must not blur across a subject edge →
`denoise.bilateral` `sigma_space=3`, `sigma_color=0.08`: similar colours
average, dissimilar colours do not.

**Worked check:** run `quality.metrics` before and after. **Expected:** noise
`noise_sigma` falls; `sharpness` falls *slightly* with Gaussian/median and
*less* with bilateral — if sharpness collapses, your sigma is too large, not
“better denoising”.

#### 9.4.4 Enhance

| Operation                                    | Parameters                                                                                                                                                             | Produces | Use when                                                | Downstream                       |
| -------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------- | ------------------------------------------------------- | -------------------------------- |
| **Histogram equalisation** `enhance.hist_eq` | `mode=luminance` (`luminance`,`per_channel`), `preserve_dtype=True`                                                                                                    | Image    | Global contrast recovery on washed-out images           | Edges, export                    |
| **CLAHE** `enhance.clahe`                    | `clip_limit=2.0` (0.1…10), `grid=8` (2…16 tiles), `mode=luminance`, `preserve_dtype=True`                                                                              | Image    | Local contrast on uneven illumination; limited to 50 MP | Edges, quality, export           |
| **Gamma** `enhance.gamma`                    | `gamma=1.0` (0.01…10), `mode=luminance`, `preserve_dtype=True`                                                                                                         | Image    | Lift shadows (`>1`) or compress highlights (`<1`)       | Denoise, stretch, export         |
| **Contrast stretch** `enhance.stretch`       | `mode=percentile` (`explicit`,`percentile`), `low=0` / `high=255` (explicit mode), `low_percentile=1.0` (0…49), `high_percentile=99.0` (51…100), `preserve_dtype=True` | Image    | Robust contrast normalisation with outlier rejection    | Edges, Canny, export, model prep |

Notes:

- Stretch `explicit` maps `[low, high]` to the output range; `percentile`
  derives the interval from the image. Percentile mode is usually safer when
  hot pixels or specular highlights exist.
- `mode=luminance` processes luminance and preserves colour ratios;
  `per_channel` equalises channels independently and can shift colour balance.

**EXAMPLE — Percentile stretch, computed.** An 8-bit image has p1 = 30 and
p99 = 220. `enhance.stretch` (`percentile`, 1 / 99) maps 30 → 0 and 220 → 255,
clipping the bottom/top 1% of pixels. A mid pixel at 125 becomes
`(125−30)/(220−30)×255 ≈ 127` — nearly unchanged, as it should be: stretch
repairs the *ends* of the range, it does not repaint the middle.

**EXAMPLE — Gamma direction, once and for all.** `enhance.gamma` applies
`out = in^γ` on the normalised range. `γ=1.6` **darkens** the mid-tones
(0.5 → 0.33) and deepens contrast; lifting shadows needs `γ<1` in this
convention (e.g. `γ=0.6`: 0.5 → 0.66). If your result looks opposite to
expectation, invert the exponent — then verify with `quality.metrics`
`exposure_mean` rather than eyeballing.

**EXAMPLE — CLAHE on a backlit portrait.** `enhance.clahe` `clip_limit=2`,
`grid=8`, `mode=luminance` lifts the shadowed face without blowing the sky.
If you see blocky tile artifacts, raise `grid` (more, smaller tiles) or lower
`clip_limit`; if a halo appears around the head, `grid=8` is too coarse for
that contrast step.

#### 9.4.5 Normalisation

| Operation                                           | Parameters                                        | Produces        | Use when                                              | Downstream                     |
| --------------------------------------------------- | ------------------------------------------------- | --------------- | ----------------------------------------------------- | ------------------------------ |
| **Min–max normalisation** `normalize.minmax`        | `out_min=0.0`, `out_max=1.0`, `per_channel=False` | Image (float32) | Map arbitrary bounds to a declared interval           | Export, comparison, model prep |
| **Z-score normalisation** `normalize.zscore`        | `per_channel=False`, `epsilon=1e-12` (≥0)         | Image (float32) | Standardise for statistical comparison; mean 0, std 1 | Export, analysis, comparison   |
| **Intensity range normalisation** `normalize.range` | `in_min=0.0`, `in_max=1.0`, `per_channel=False`   | Image (float32) | Clip a known interval and rescale to `[0, 1]`         | Export, model prep             |

Notes:

- `in_max` must be greater than `in_min` for range normalisation.
- `per_channel=False` uses one global statistic; `True` normalises each channel
  independently.
- These operations produce float32 deliberately and do not pretend to preserve
  integer display ranges.

**EXAMPLE — Min–max vs z-score, by numbers.** A channel spans 20…200 with
mean 100, std 40. `normalize.minmax` maps 20→0, 200→1, mean→0.444.
`normalize.zscore` maps every pixel to `(v−100)/40`: mean→0, 60→−1, 140→+1.
**Rule:** min–max when a downstream consumer expects a bounded range (0–1
tensors, exports); z-score when you are comparing *shapes* of distributions
across images with different exposures.

#### 9.4.6 Edges

| Operation                            | Parameters                                                                                                                      | Produces        | Use when                                         | Downstream                         |
| ------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------- | --------------- | ------------------------------------------------ | ---------------------------------- |
| **Sobel** `edge.sobel`               | `ksize=3` (1…31), `normalise=per_pixel` (`per_pixel`,`raw`), `border=reflect101`, `magnitude=l2` (`l2`,`l1`), `direction=False` | Field (float32) | General gradient magnitude for structure/texture | View, export, workflow thresholds  |
| **Scharr** `edge.scharr`             | Same as Sobel                                                                                                                   | Field           | Better rotational symmetry than 3×3 Sobel        | Same                               |
| **Prewitt** `edge.prewitt`           | Same as Sobel                                                                                                                   | Field           | Simple, inexpensive gradient                     | Same                               |
| **Roberts cross** `edge.roberts`     | `normalise=per_pixel`, `border=reflect101`, `magnitude=l2`, `direction=False`                                                   | Field           | Fast diagonal edge emphasis                      | Same                               |
| **Laplacian** `edge.laplacian`       | `ksize=3` (1…31), `border=reflect101`                                                                                           | Field           | Second-derivative structure, blob/edge energy    | Same                               |
| **Laplacian of Gaussian** `edge.log` | `sigma=2.0` (0.1…20 px), `scale_normalise=False`, `border=reflect101`                                                           | Field           | Blob detection and smoothed second derivative    | Same                               |
| **Canny edges** `edge.canny`         | `low=0.1` (0…1 range fraction), `high=0.3` (0…1), `aperture=3` (3…7), `norm=l2` (`l2`,`l1`)                                     | Mask (uint8)    | Clean binary edge maps; hysteresis linking       | Export PNG/TIFF, overlay, workflow |

Notes:

- The gradient family operates on luminance and emits float32 fields; it does
  not saturate to 8-bit.
- `normalise=per_pixel` divides by the kernel norm so magnitudes are comparable
  across kernels. `raw` keeps kernel-scale values.
- `direction=True` stacks **magnitude and angle** as a two-channel field.
- Canny thresholds are **fractions of the value range**, not absolute
  intensities. It is a whole-image operation and limited to 50 MP.
- “Field” artifacts are numeric arrays, not display images; use the Results
  preview (windowed) or export TIFF.

**EXAMPLE — Reading a Sobel field honestly.** A Sobel magnitude of 85 next to a
flat region's 2 means “strong edge here”, not “pixel value 85”. Edge fields are
*measurements*; the Results preview windows them for viewing, and the TIFF
export preserves float32. Compare operators on the same image with identical
`ksize`/`normalise`/`border` — then `normalise=per_pixel` makes Sobel, Scharr
and Prewitt magnitudes directly comparable (raw mode deliberately does not).

**EXAMPLE — Canny thresholds are fractions.** `low=0.1, high=0.3` mean 10% and
30% of the value range — on a float image in [0,1] those are the familiar
0.1/0.3, but on a 16-bit image they scale with range automatically. Too few
contours → lower both (0.05/0.15); noisy spaghetti → raise `high` first.

#### 9.4.7 Quality

| Operation                                   | Parameters               | Produces | Use when                                                                   | Downstream                                    |
| ------------------------------------------- | ------------------------ | -------- | -------------------------------------------------------------------------- | --------------------------------------------- |
| **Image quality metrics** `quality.metrics` | `include_luminance=True` | Table    | Triage sharpness, noise, contrast, clipping and exposure before processing | Results table, CSV export, workflow decisions |

The table contains rows for:

- `noise_sigma` — Laplacian-based noise estimate (intensity),
- `sharpness` — Laplacian variance,
- `contrast` — luminance standard deviation,
- `clipping_low_fraction` / `clipping_high_fraction` — fraction at the range
  limits,
- `exposure_mean` — mean position in the range (fraction),
- `dynamic_range` — p99 − p1 intensity,
- plus any additional estimator rows produced by the backend.

`sharpness` is the metric used by workflow decision rules (section 15.6).

**EXAMPLE — A triage table you can act on.** Two 8-bit photos:

| Metric                   | Photo A | Photo B | Reading                                                |
| ------------------------ | ------- | ------- | ------------------------------------------------------ |
| `sharpness`              | 1,240   | 86      | B is soft/blurred — investigate focus before enhancing |
| `noise_sigma`            | 2.1     | 11.8    | B is noisy — denoise, don't sharpen yet                |
| `clipping_high_fraction` | 0.001   | 0.041   | B clips 4.1% of highlights — information already lost  |

**Decision:** A is a candidate for CLAHE/edges now. B goes to gentle denoise +
gamma first, and the clipped highlights are flagged, not “recovered”. Export
this table as CSV (§12.4) and B's row is your audit trail for why it was
handled differently.

#### 9.4.8 Facial operations

| Operation                                       | Parameters                                                                  | Produces | Use when                                                     | Downstream                   |
| ----------------------------------------------- | --------------------------------------------------------------------------- | -------- | ------------------------------------------------------------ | ---------------------------- |
| **Extract face region** `face.extract`          | `x=0`, `y=0`, `width=100`, `height=100`, `margin=0.0` (0…1), `square=False` | Image    | Crop a known face box with margin; optional square expansion | Enlarge, enhance, export     |
| **Facial geometry measurements** `face.measure` | `schema_id=pecha.lm5` (`pecha.lm5`,`ibug68`,`dense468`)                     | Table    | Compute the 2-D measurement catalogue from landmark geometry | Results table, CSV, workflow |

Notes:

- `face.extract` clamps to the image, records a translation transform, and is
  what **Facial → Extract selected face** calls with a 10% margin.
- `face.measure` takes **Geometry** input, not an image. Run it from
  **Results → Apply…** after selecting a landmark artifact, or from a workflow
  with the correct `schema_id`.
- **Schema must match the geometry.** The default `pecha.lm5` works for
  5-point geometry. Applying it to 68-point or 468-point geometry will fail the
  point-count check; use a workflow node with `ibug68` or `dense468` as needed.

---

## 10. Orchestrating tools

### 10.1 How results flow

```
source image
   │
   ├─ Tools / Results Apply ──► image artifact ──► Results Apply ──► image artifact
   │                                │
   │                                ├─ Field artifact  (edges)
   │                                ├─ Mask artifact   (Canny, parsing)
   │                                ├─ Table artifact  (quality, measurements)
   │                                └─ Geometry artifact (landmarks, detections)
   │
   └─ Workflow DAG ──► node → node → node → outputs
```

Every step keeps provenance. A result can be viewed, exported, deleted or used
as input to another compatible operation. The processing graph also provides
cache reuse: identical inputs and parameters do not recompute.

### 10.2 Manual chaining with Results → Apply

1. Run the first operation from the Tools panel on the source image.
2. Open **Results**. Select the new artifact.
3. Click **Apply…**. Pecha lists operations whose first input type matches the
   artifact.
4. Choose the operation. It runs with that operation’s default parameters.
5. Repeat from the new result.

This is the path for image-to-image chains, and the only UI path for
`face.measure` (Geometry input). Because Apply uses defaults, use a workflow when
you need non-default parameters on a chained step.

### 10.3 Workflow chaining

A workflow chains operations by node id and carries non-default parameters per
node. It is the right tool for repeatable multi-step recipes, review checkpoints
and decision logging. See section 15.

### 10.4 Caching and repeated work

- The cache key includes operation id/version, backend id/version, canonical
  parameters and input content hash.
- Re-applying an identical operation reuses the existing artifact.
- Changing any parameter or the input creates a new artifact.
- Deleting an artifact leaves dependants; they are marked/treated as stale
  rather than silently regenerated.

### 10.5 Recipes

#### Recipe 1 — Document cleanup before edge extraction

1. `color.grayscale` — `standard=rec709`, `preserve_dtype=True`.
2. `enhance.stretch` — `mode=percentile`, `low_percentile=1`,
   `high_percentile=99`.
3. `enhance.clahe` — `clip_limit=2`, `grid=8`, `mode=luminance`.
4. `edge.canny` — `low=0.08`, `high=0.25`, `aperture=3`.

Result: a binary mask of document structure. Export the mask as PNG, or use it
as an overlay reference. If the page is skewed, apply `geom.rotate` before step
1 and use `canvas=expand`.

#### Recipe 2 — Low-light photograph recovery

1. `enhance.gamma` — `gamma=1.6`, `mode=luminance`.
2. `denoise.bilateral` — `sigma_space=3`, `sigma_color=0.08`.
3. `enhance.clahe` — `clip_limit=2.5`, `grid=8`.
4. `quality.metrics` — inspect clipping and sharpness.

Export the enhanced image as TIFF; export the quality table as CSV. Avoid strong
denoise before gamma if the image is very dark, because noise is amplified.

#### Recipe 3 — Face crop and enlargement

1. In **Facial**, select a face and click **Extract selected face** (this runs
   `face.extract` with 10% margin).
2. Open **Results**, select the crop, **Apply… → Resize**.
3. The default resize is 1×; for a deliberate enlargement, use a workflow with
   `geom.resize` `scale=2.0`, `interpolation=bicubic`, or run Resize from the
   Tools panel on the crop by making it the active artifact and using Apply with
   stored parameters.
4. Optional: `enhance.clahe` or `enhance.gamma` on the crop.

#### Recipe 4 — Detection → geometry measurements

1. **ML/DL Studio**: import and admit a `face_detection` ONNX model, select an
   image and run inference.
2. The model writes a Geometry artifact with `faces` boxes and scores; the
   viewer overlays them.
3. For landmark-driven measurement, run a `face_landmarks` model (5/68/468
   points) to produce a Geometry artifact with `points` and `schema_id`.
4. Open **Results**, select the landmark artifact, **Apply… → Facial geometry
   measurements**.
5. Export the resulting table as CSV, or use it in a workflow.

For non-default schemas, use a workflow node with the matching `schema_id`.

#### Recipe 5 — Edge operator comparison

Run the same image through `edge.sobel`, `edge.scharr`, `edge.prewitt` and
`edge.laplacian` with identical `ksize`, `normalise` and border settings. The
Results list keeps each field artifact side by side. View each one, export TIFF,
or use a workflow to produce all four in one run.

#### Recipe 6 — Preprocessing for external numeric analysis

1. `color.grayscale` (or `color.convert` to Lab/HSV).
2. `enhance.stretch` with percentile bounds.
3. `normalize.minmax` with `out_min=0`, `out_max=1`.
4. Export the float32 TIFF from Results.

This yields a documented, reproducible numeric array rather than an
undocumented screenshot.

#### Recipe 7 — Batch quality triage

For each image, run `quality.metrics`. The Results table is readable and
exportable. To automate triage, create a workflow that runs `quality.metrics`
with a rule pack on `sharpness` (section 15.6), or run tools per image and
compare exported CSVs.

#### Recipe 8 — ROI-guided processing

Use the ROI tab to measure a region first, then crop the same region with
`geom.crop` using the ROI's X/Y/W/H. This preserves the ROI semantics
(half-open rectangle) and gives a derived image whose transform points back to
the source.

### 10.6 Worked end-to-end scenarios

The recipes above are single chains. The scenarios below are complete jobs —
intake, inspection, processing, review and export — with the reasoning made
explicit, the way a senior operator would brief a junior one.

#### Scenario A — Archive scan rescue (document digitisation)

*Situation:* 240 scanned pages, grey, slightly skewed, uneven contrast; you
need clean binary edge/text maps and a defensible numeric record per page.

1. **Triage (2 pages first).** Open two representative pages; note Stats
   (clipped whites?) and run `quality.metrics`. **Expected reading:** low
   `sharpness` is *not* cured by sharpening tools — the scan itself is soft;
   you proceed to legibility processing, not fake detail.
2. **Straighten** each page with `geom.rotate` (measure the skew on the viewer
   grid; typical −1°…−3°), `canvas=expand`, `border=replicate`, then
   `geom.crop` the replicated margins.
3. **Normalise tone:** `color.grayscale` (rec709) → `enhance.stretch`
   percentile 1/99 → `enhance.clahe` (clip 2, grid 8, luminance).
4. **Extract structure:** `edge.canny` low 0.08 / high 0.25.
5. **Verify (10% sample):** on the Matrix page, confirm mask labels are only
   0/255 (binary) and no page is all-black/all-white (a failed stretch).
6. **Export** masks as PNG, the enhanced pages as TIFF, and keep the quality
   CSV with the batch. **Deliverable:** 240 masks + 240 TIFFs + one CSV that
   explains every page's condition.

> **Why not hist_eq instead of stretch+CLAHE?** Equalisation forces a global
> flat histogram — excellent for a single washed-out photo, harmful on
> documents where large white margins would consume the tonal budget.
> Percentile stretch + local CLAHE preserves document whites.

#### Scenario B — Field-photo exposure audit

*Situation:* 60 outdoor photos; a collaborator claims three were shot through
haze. You must confirm or refute, per image, without retouching evidence.

1. Import with **Link** mode (originals must never be written).

2. Run Analysis (`F5`, *All images*) for stored Stats/Histograms.

3. Run `quality.metrics` per image (Tools on each selection, or a workflow —
   §15.7). Export the tables as CSV.

4. **Read the evidence:** hazy frames show compressed `dynamic_range`
   (p99−p1 small), raised `exposure_mean` floor, and low `contrast` (luminance
   std). A typical hazy row vs clear row:
   
   | Metric          | Clear | Hazy |
   | --------------- | ----- | ---- |
   | `dynamic_range` | 198   | 74   |
   | `contrast`      | 52.3  | 21.6 |
   | `exposure_mean` | 0.44  | 0.57 |
   | `sharpness`     | 980   | 640  |

5. **Report:** cite the CSV rows; mark the three images with an ROI over the
   haziest region and re-measure — the ROI table usually widens the gap.
   You have *measured* haze, not asserted it. No processing was needed, and
   none is applied to the evidence copies.

#### Scenario C — Portrait measurement study (facial geometry, compliant)

*Situation:* a consented study needs interocular distances and mouth-width
ratios for 30 portraits, with a strict non-identification boundary.

1. **Consent first:** in the Facial tab, read the opt-in notice and enable
   facial analysis *for this project only* (§13.2). If consent is declined,
   stop — detection will refuse.
2. **Detect:** **Detect faces** (Haar if the OpenCV extra is installed, §13.3).
   Review every box; hide low-confidence rows with the Confidence slider.
3. **Measure:** select a face — the measurement table fills from the canonical
   5-point subset. Cross-check one face by hand on the Matrix page (pixel
   coordinates), and sanity-check a ratio: mouth width below looks like
   `60 px`, interocular `100 px` → `eye_mouth_ratio = 0.60` (Appendix B).
4. **Crop for the record:** **Extract selected face** (10% margin) creates the
   derived image artifact; optionally enlarge via a workflow (`geom.resize`
   scale 2, bicubic) — never by editing the source.
5. **Export with the notice:** **Export landmarks…** writes JSON + the PR-12
   sidecar; facial artifact exports ask you to confirm first (§12.4).
6. **Close-out:** report counts per image, delete exploratory faces with
   **Delete face…**, and verify “clean ✓”. The study file contains geometry and
   measurements — embeddings exist only if you enrolled faces (§13.5.3), and
   then only inside the encrypted gallery.

> **WARNING** — Scenario C is lawful inside Pecha only because the taxonomy is
> closed (§13.1). Do not export measurements into a system that joins them to
> identity; that use is prohibited by the consent notice printed on every
> facial export.

#### Scenario D — Detector evaluation without touching the evidence

*Situation:* you are given an `.onnx` face detector and must report whether
Pecha can run it, how accurate its boxes are, and reproduce the run months
later.

1. **Import** (§14.4): note the dialog's prefilled model id/name/task; enter
   the SPDX licence (remembered next time) and keep the auto licence record
   `local-<model_id>`. **Expected:** status `candidate`; weights + card under
   `~/.local/share/OSINET/Pecha/models/`.
2. **Admit** (§14.3): this re-verifies licence record, card and checksum.
   **Expected:** status `admitted`; selecting the model preloads its session.
3. **Run** on three images of known content (0, 1, and many faces). **Expected
   readings:** zero-face image → empty geometry artifact, no error; one-face →
   one box, score ≈ 1.00; crowd → threshold 0.7 + NMS keep the strongest box
   per face (≤1000). Boxes are in *original-image* pixels even if the model
   consumed a 640×480 tensor (§14.5).
4. **Reproduce:** the inference run record stores model/image checksums,
   input size, colour order, mean/scale and timings. Re-running the same
   model+image after a restart must yield the same boxes; if the model file
   changed, admission/checksum verification refuses (§14.4) rather than
   silently running different weights.

---

### 10.7 Tutorial library — how every tool is actually used

The operation reference (§9.4) tells you what each tool *is*. This section
teaches you how to *drive* each tool: the exact clicks, the parameter values
to start from, how to tell from the preview/result whether you chose well,
and what to do next. Every tutorial follows the same professional discipline:

1. **Baseline first.** Before changing anything, record Stats (`F5`) and, for
   processing work, a `quality.metrics` table. You cannot claim an improvement
   without a before-number.
2. **Preview, judge, then Apply.** Preview is free and writes nothing (§9.3).
   Judge it against the *evidence* (histogram moved? noise_sigma fell?) — not
   against taste.
3. **One variable at a time.** Change one parameter, preview again. If you
   change three, you have learned nothing attributable.
4. **Verify in Results/Matrix.** Read provenance, saturation and warnings;
   spot-check exact pixels on the Matrix page (§11).
5. **Export the evidence, not just the picture.** TIFF/PNG for the artifact,
   CSV for the numbers that justify it.

> **TIP — the universal Tools-panel routine.** Select image → **Tools** dock →
> **Search** the operation → click it once (single-click only *inspects*; it
> does not run) → set parameters → **Preview** → adjust → **Apply** → watch
> **Tasks** → land on **Results**. Double-clicking a catalogue row applies
> immediately with current parameters — use it only after Preview has taught
> you the parameters work.

#### Tutorial G1 — Crop exactly, and keep your coordinates honest

**Goal:** isolate a region (a face, a defect, a chart area) without losing the
ability to map back to the source. **Input:** any image.

1. Draw the region as an ROI first (`R`, drag, `Esc`) so the ROI tab gives you
   auditable X/Y/W/H, or read coordinates off the Matrix headers.
2. Tools → **Crop** (`geom.crop`). Enter those exact `x/y/width/height`.
3. **Preview** — confirm the thumbnail shows the intended content, not a
   neighbour region (the classic off-by-one: X is the left column *included*,
   §2.4).
4. **Apply**. **Verify:** in Results, the crop artifact's lineage points to the
   source; open it in the Viewer and confirm the transform — a face box drawn
   on the crop still maps to source pixels.
5. **Next:** chain Resize/Enhance via **Results → Apply…** (§10.2), or export
   TIFF.

**Pitfall:** cropping a *preview-sized* guess instead of ROI/Matrix
coordinates. On a zoomed-out 4000 px image your eye is ±20 px wrong; Matrix
headers are exact.

#### Tutorial G2 — Rotate 90° exactly vs straighten arbitrarily

**Goal:** upright a photo, or level a tilted scan. **Input:** any image.

- *Exact quarters:* **Rotate 90° steps** (`geom.rotate90`), `turns=1` (clockwise
  90°) / `2` (180°) / `3` (270°). No interpolation — pixels are permuted, so
  sharpness metrics are unchanged. Use this for phone portraits and EXIF-rotated
  scans (remember: Pecha never auto-applies EXIF orientation, §2.4 — this tool
  *is* your explicit, recorded orientation decision).
- *Arbitrary:* **Rotate** (`geom.rotate`). Measure tilt first (grid/ROI edge),
  then set `angle` to the *correction* (tilt −2.5° → `angle=2.5`),
  `interpolation=bicubic` for photos / `nearest` for masks & labels,
  `canvas=expand` to keep corners, `border=replicate` to avoid black wedges.
- **Apply, then crop** the replicated margins (G1). **Verify:** re-run
  `quality.metrics`; sharpness should drop only slightly (resampling), never
  collapse — a collapse means the angle/interpolation choice is wrong.

**Pitfall:** `canvas=keep` on a tilted photo silently amputates corners.
Always `expand` first, crop second.

#### Tutorial G3 — Resize with a stated purpose

**Goal:** speed, normalisation, or enlargement — three different jobs.

| Purpose                        | Settings                                                               | Why                                                        |
| ------------------------------ | ---------------------------------------------------------------------- | ---------------------------------------------------------- |
| Fast iteration on a huge image | `scale=0.5`, `interpolation=auto` (area)                               | ~4× fewer pixels for edge/quality passes                   |
| Normalise a mixed-size batch   | `width=1600`, `height=0`, `preserve_aspect=True`, `interpolation=area` | One dimension exact, aspect preserved                      |
| Enlarge a crop for inspection  | `scale=2.0`, `interpolation=bicubic`                                   | Smooth enlargement; adds no detail — say so in your report |
| Shrink a mask/label map        | `interpolation=nearest`                                                | Never bilinear-blur discrete labels into invalid values    |

**Verify:** Results shape readout matches the target exactly; for masks,
Matrix spot-check shows only legal label ids. **Next:** the resized artifact
is a normal image artifact — chain, view, export, or feed a workflow node.

#### Tutorial C1 — Grayscale that matches your statistics

**Goal:** a luminance image whose numbers agree with Stats/Histogram.
**Settings:** **Grayscale** (`color.grayscale`), `standard=rec709` (default —
matches Pecha luminance everywhere, §2.5), `rounding=half_up`,
`preserve_dtype=True` for integer sources.

**Verify:** the artifact's mean/median in Results detail match the source
luminance row from Stats. Switch to `rec601` only for BT.601-encoded legacy
material (§9.4.2) — and record that choice in provenance-sensitive work.
**Next:** edges, stretch, CLAHE, or export — the canonical first step of most
document pipelines (Recipe 1, §10.5).

#### Tutorial C2 — Colour-space conversion as an analytical instrument

**Goal:** separate *what* differs — hue, lightness, or chroma. **Settings:**
**Convert colour space** (`color.convert`):

| Target  | Question it answers                                                                             | Watch out                                          |
| ------- | ----------------------------------------------------------------------------------------------- | -------------------------------------------------- |
| `hsv`   | “Which hues are present, regardless of brightness?”                                             | Hue is unstable near grey/black                    |
| `lab`   | “How different do two patches *look*?” (perceptual distance)                                    | float32 output by default (`preserve_dtype=False`) |
| `ycbcr` | “How was this video/broadcast still encoded?” respecting `range=limited/full` and `bt601/bt709` | Wrong range = washed or crushed blacks             |
| `gray`  | A conversion-path luminance (compare with C1; prefer C1 for stats consistency)                  | —                                                  |
| `rgb`   | Round-trip / channel-order sanity                                                               | —                                                  |

**Procedure:** convert → for RGB sources also view per-channel Stats →
export TIFF. **Verify:** in Lab, two visually-similar patches have small
Euclidean distance; in RGB they may not. **Pitfall:** analysing Hue on
near-black pixels — saturation there is noise, not colour.

#### Tutorial D1 — Denoise: diagnose first, filter second

**Goal:** reduce noise without melting structure. **Prerequisite:** baseline
`quality.metrics` (note `noise_sigma`, `sharpness`).

1. **Identify the noise by eye + Matrix:** isolated black/white speckles
   (impulse) vs fine everywhere-grain (Gaussian/read noise) vs grain that
   must not cross edges (photo grain).

2. **Choose:**
   
   | Noise                                     | Tool                                       | Starting parameters                                    |
   | ----------------------------------------- | ------------------------------------------ | ------------------------------------------------------ |
   | Salt-and-pepper / speckles                | **Median filter** (`denoise.median`)       | `kernel=3` (raise to 5 only if speckles survive)       |
   | General fine grain                        | **Gaussian blur** (`denoise.gaussian`)     | `sigma_x=sigma_y=1.0`                                  |
   | Grain + edges to keep                     | **Bilateral filter** (`denoise.bilateral`) | `sigma_space=3.0`, `sigma_color=0.08`                  |
   | Severe grain, small image, time available | **Non-local means** (`denoise.nlm`)        | `strength=0.05`, `patch=7`, `search=21` (≤24 MP, slow) |

3. **Preview** at full zoom on a busy region (not a flat sky — flat areas hide
   both noise *and* damage).

4. **Apply**, then re-run `quality.metrics` on the artifact (Results → Apply →
   Quality, or Tools on the source with the same settings for comparison).
   **Expected:** `noise_sigma` down materially; `sharpness` down only
   modestly. Sharpness collapse = over-filtering: halve the strength and redo.

5. **Next:** edges/enhance, or export. Record both metric rows in your report.

**Pitfall:** median with even kernels is refused by design (odd 3–15 only);
NLM on a 100 MP image will refuse on the megapixel guard — crop or downscale
(G3) first, denoise the region of interest.

#### Tutorial E1 — Contrast stretch guided by the histogram

**Goal:** use the full tonal range without clipping away information.
**Prerequisite:** Histogram tab open; note p1/p99 bunching and any spikes at
0/255.

1. Tools → **Contrast stretch** (`enhance.stretch`), `mode=percentile`,
   `low_percentile=1`, `high_percentile=99` (safe default).
2. **Preview.** Check the preview thumbnail *and* reason about the histogram:
   blacks should deepen without a new spike glued to 0, whites should lift
   without a spike glued to 255.
3. **Apply. Verify with the artifact's own `quality.metrics`:**
   `clipping_low/high_fraction` should be ≈ the percentile you chose
   (≈0.01 each), not 0.10. If clipping exploded, widen to 0.5/99.5.
4. **Explicit mode** (`low/high`) only when you know the physical range
   (e.g. sensor values 40…4000 on a 12-bit source): it is a *calibration*,
   not an enhancement — document where the numbers came from.

**Next:** CLAHE for local contrast (E2), Canny (X2), or export. **Pitfall:**
stretching per-channel (`mode` is luminance/per_channel on hist_eq & CLAHE;
stretch itself is global) — colour casts appear when channels are stretched
independently; keep document/photo work in luminance mode.

#### Tutorial E2 — CLAHE and histogram equalisation: local vs global

**Goal:** recover local detail (faces in backlight, text in uneven light).

- **CLAHE** (`enhance.clahe`): start `clip_limit=2.0`, `grid=8`,
  `mode=luminance`. Tile artifacts → raise `grid` (to 16) or lower
  `clip_limit`. Halftone/noise amplification → lower `clip_limit` toward 1.0.
  Limit 50 MP; crop first if refused.
- **Histogram equalisation** (`enhance.hist_eq`): global, `mode=luminance`.
  Best for a single washed-out frame. Avoid on documents with large white
  margins (the margin eats the tonal budget, §10.6 Scenario A) and avoid
  `per_channel` unless a colour cast remap is the explicit goal.

**Verify:** ROI-measure the region you cared about (the shadowed face, the
faint stamp) before/after — mean and std of that ROI are your evidence, the
full-frame look is not. **Next:** edges or export.

#### Tutorial E3 — Gamma without fooling yourself

**Goal:** lift shadows or deepen contrast deliberately. Remember the
convention (§9.4.4): `out = in^γ` on normalised values, so `γ<1` lifts
(0.5→0.66 at γ=0.6) and `γ>1` darkens (0.5→0.33 at γ=1.6).

1. Baseline `exposure_mean` from `quality.metrics`.
2. Preview at γ=0.6 and γ=1.6 in turn; pick the direction the evidence wants.
3. Apply; re-measure `exposure_mean` — it must have moved the predicted way.
   **Pitfall:** strong gamma *before* denoise amplifies shadow noise into
   visibility; denoise first (D1), gamma second, in low light.

#### Tutorial N1 — Normalisation for downstream consumers

**Goal:** a numeric array another tool/person can consume exactly.

| Consumer expects                | Tool                                    | Settings                                                   |
| ------------------------------- | --------------------------------------- | ---------------------------------------------------------- |
| Bounded [0,1] floats            | **Min–max** (`normalize.minmax`)        | `out_min=0`, `out_max=1`, `per_channel=False` (global)     |
| Known interval clipped to [0,1] | **Intensity range** (`normalize.range`) | `in_min/in_max` = the physical interval; must have max>min |
| Zero-mean/unit-std comparison   | **Z-score** (`normalize.zscore`)        | `per_channel=False` unless channels are incomparable units |

**Procedure:** normalise → export TIFF (float32 preserved, §12.4) → in your
handoff note state the exact mapping (e.g. “(v−100)/40 globally”). **Verify**
on the Matrix page: min/max of the artifact equal the declared bounds
(min–max) or mean≈0/std≈1 (z-score). **Pitfall:** `per_channel=True` silently
destroys cross-channel colour meaning — use it for multi-sensor data, never
for photographs you will later colour-measure.

#### Tutorial X1 — Gradient edges (Sobel family) done comparably

**Goal:** a numeric edge-strength field for measurement, not a pretty picture.

1. Tools → **Sobel** (or Scharr/Prewitt/Roberts). Keep `ksize=3`,
   `normalise=per_pixel`, `border=reflect101`, `magnitude=l2`, `direction=False`
   as the *comparison baseline*.
2. **Apply the same settings to each operator** (Recipe 5) so magnitudes are
   comparable — `per_pixel` normalisation is what licences that comparison.
3. **Read the field correctly:** view the windowed preview for *where* edges
   are; export TIFF for the actual float32 values. Thresholding a preview
   screenshot is not analysis.
4. `direction=True` when orientation matters (texture, fibre direction): the
   artifact becomes 2-channel [magnitude, angle]. `ksize` 5–7 smooths noise
   at the cost of localisation — denoise (D1) first instead on grainy input.

**Choose:** Scharr for rotationally-clean 3×3 work; Prewitt for cheapest
sane gradient; Roberts for fast diagonal emphasis; Laplacian (`edge.laplacian`)
for second-derivative/blobs; LoG (`edge.log`, `sigma≈2`) for smoothed blob
energy. **Next:** threshold via Canny (X2), export, or workflow decision input.

#### Tutorial X2 — Canny: tuning a binary edge map

**Goal:** clean 0/255 structure map (documents, outlines, silhouettes).

1. Denoise/stretch first (D1/E1) — Canny on raw grain returns spaghetti.
2. Tools → **Canny edges** (`edge.canny`), start `low=0.1`, `high=0.3`
   (**fractions of range**, §9.4.6), `aperture=3`, `norm=l2`.
3. **Tune by symptom:** too few contours → lower `low` gradually (0.08, 0.05);
   noise contours joining structures → raise `high` first (0.4, 0.5);
   broken lines → lower `low` while holding `high`.
4. **Apply. Verify on Matrix:** values are only 0/255 (or range-equivalent
   uint8); count edge pixels in an ROI to quantify density changes between
   parameter sets — “looks cleaner” becomes a number.
5. **Export** PNG (mask) or TIFF. Whole-image op, ≤50 MP guard.

#### Tutorial Q1 — Quality metrics as a go/no-go instrument

**Goal:** decide *whether and how* to process, with a record. (Metric
definitions: §9.4.7.)

1. Run **Image quality metrics** (`quality.metrics`) on the untouched source.
   Save/export the table *before* any processing (baseline, §10.7 intro).

2. **Read it as a triage officer:**
   
   | Signal                                    | Likely condition               | First move                                                   |
   | ----------------------------------------- | ------------------------------ | ------------------------------------------------------------ |
   | High `noise_sigma`, decent `sharpness`    | Grainy but focused             | Denoise (D1), then re-measure                                |
   | Low `sharpness`, low noise                | Blur / soft scan / motion      | Do **not** sharpen blindly; check focus, enlarge ROI, report |
   | High clipping fraction either end         | Exposure loss already incurred | Flag loss; stretch cannot recover clipped data (E1)          |
   | Low `dynamic_range` + mid `exposure_mean` | Haze/flat light                | Scenario B protocol (§10.6)                                  |

3. After each processing step, re-run quality on the artifact and **diff the
   rows**. Keep the CSV pair (before/after) — that pair is your proof the
   step helped its stated target and what it cost elsewhere.

#### Tutorial F1 — Face extract & measure (the two facial tools)

**Goal:** a reproducible crop, and defensible 2-D measurements.

1. **Extract:** Facial tab → select face → **Extract selected face** (§13.6;
   internally `face.extract`, 10% margin, transform recorded). Or manually:
   Tools → **Extract face region** with the box X/Y/W/H from Matrix/ROI,
   `margin=0.1`, `square=True` if a square crop is required downstream.
   **Verify:** the crop artifact in Results shows the whole face plus margin;
   edges of the image clamp cleanly (no black border invented).
2. **Measure:** `face.measure` needs **Geometry**, so run it from
   **Results → Apply… → Facial geometry measurements** on a landmark
   artifact — *not* from the Tools panel on the source image (it will refuse,
   §9.3). Beforehand check the geometry payload's `schema_id`
   (`pecha.lm5`/`ibug68`/`dense468`, Appendix D.3) and ensure the operation's
   `schema_id` matches; a mismatch fails the point-count check (§19).
3. **Verify by hand once:** recompute one ratio from Appendix B formulas
   against the exported table CSV. **Export** the table; keep the `.NOTICE.txt`
   sidecar with it (§12.4).
   **Next:** enlarge/enhance the crop (G3/E2), model landmarks via Studio (§14),
   or a facial `face.measure` workflow node (§15.8, Tutorial W5).

---

### 10.8 Techniques: extracting useful information from images

Tools transform pixels; *techniques* answer questions. Start from the
question, pick the cheapest sufficient technique, and produce evidence a
third party can re-derive.

| Question you must answer                                  | Technique (tutorial)                            | Evidence to keep                    |
| --------------------------------------------------------- | ----------------------------------------------- | ----------------------------------- |
| “Is this frame usable at all?”                            | Quality triage (Q1)                             | Before-table CSV + go/no-go note    |
| “How bright / clipped is it, really?”                     | Stats + Histogram + clipping fractions (E1, §7) | Analysis export (§8), ROI table     |
| “What is in this region, numerically?”                    | Fixed ROI measurement (§7.5) + Matrix (§11)     | ROI CSV rows with checksum          |
| “Where are the structures/edges?”                         | Gradient field (X1) → Canny mask (X2)           | Field TIFF / mask PNG               |
| “Same scene, different condition?” (haze, exposure drift) | Per-image quality rows (Scenario B)             | All-images CSV, ROI deltas          |
| “What colours are actually present?”                      | Per-channel Stats + Lab/HSV conversion (C2)     | Conversion provenance + TIFF        |
| “Did my processing help or hurt?”                         | Before/after metric diff (Q1)                   | Paired CSVs, one variable at a time |
| “Where exactly is X, in source pixels?”                   | Detection/landmarks + transform map (§14)       | Geometry JSON (§D.2/D.3)            |
| “Can someone reproduce this next year?”                   | Provenance handover (E.4)                       | Manifest + exports + run records    |

#### Technique T-A — Diagnosis before treatment (the professional order)

Every image job, in this order — never skip ahead:

1. **Identify:** Overview (format, size, checksum), Meta (provenance metadata).
2. **Characterise:** `F5` → Stats/Histogram. Note clipping spikes, channel
   imbalance, NaN/Inf counts.
3. **Triage:** `quality.metrics` baseline (Q1). Write down the defect list.
4. **Treat one defect** with the matching tutorial (D1/E1/E2/G2…).
5. **Re-measure the same metric** on the artifact. If the target metric did
   not improve, the treatment was wrong — revert conceptually (the source is
   untouched) and choose again.
6. **Export both numbers.** A deliverable without its diagnosis is an opinion.

#### Technique T-B — Local truth vs global averages

Global Stats lie politely: a face can be perfectly exposed in a frame whose
*mean* is dragged down by a black background. The fix is ROI discipline:

1. Draw the ROI on the *subject* (Tutorial G1 coordinates).
2. Compare ROI Stats vs whole-image Stats. Worked reading: whole mean 118,
   face-ROI mean 96 with std 18 → the face is darker and flatter than the
   frame suggests; target CLAHE/gamma at the ROI (E2/E3), verify on the ROI.
3. Export ROI rows (§8) — they carry the rectangle, so anyone can re-slice
   the identical pixels. **Rule:** every quantitative claim names its region:
   whole-frame or ROI-at-coordinates. Unnamed numbers are not evidence.

#### Technique T-C — Comparison done honestly (before/after & A/B)

1. Freeze the comparison subject: same ROI, same Matrix page, same metric.
2. Change **one** variable (one parameter, one operator). Preview is for
   screening; Apply both variants so Results holds two artifacts.
3. Compare the paired `quality.metrics` rows (and ROI rows) in a table —
   target metric *and* side-effect metrics (sharpness after denoise,
   clipping after stretch).
4. Decide in writing: “Variant B chosen: noise_sigma 11.8→3.0, sharpness
   640→585 (−8%, acceptable).” That sentence is the audit trail (E.4).

#### Technique T-D — Turning pictures into measurements (export discipline)

- **Images → TIFF** preserves float32/16-bit (§12.4); screenshots do not.
  If a number matters, it must survive export — check Appendix D formats.
- **Tables → CSV** with schema header (§D.1/D.4); verify one row by hand
  against Stats/Matrix before sending a batch.
- **Masks → PNG** with only legal labels; verify with Matrix (X2, step 4).
- **Geometry → JSON** in original-image pixels (D.2/D.3); verify a corner
  against Matrix headers.
- **Everything → provenance:** keep the Results provenance block screenshot-
  free — export the CSV/JSON records; text exports are the evidence.

#### Technique T-E — Colour information without colour confusion

1. Per-channel Stats first: a blue-channel mean far from R/G with normal
   luminance usually means a cast or a genuinely blue subject — Meta/Overview
   context decides which.
2. Convert to Lab (C2) for *difference* questions; HSV for *hue-presence*
   questions; grayscale (C1) for brightness/edge statistics.
3. Never measure hue on near-black pixels, never compare RGB distances as
   if they were perceptions, never `per_channel`-normalise (N1) a photo you
   intend to colour-measure later.

---

### 10.9 Orchestration patterns (from single tools to systems)

Orchestration = deciding **what feeds what, with which parameters, proven
how**. Four patterns cover professional use; §15 then automates them in
workflows.

**Pattern 1 — Linear chain (manual).** Source → A (Tools **Apply**) →
Results → **Apply…** B → **Apply…** C. Results→Apply runs B with *defaults*
(§10.2), so use this only when defaults are your intent (e.g. quality check
after stretch, `face.measure` after landmarks). For non-default parameters
mid-chain, you need Pattern 4. *Example:* grayscale → stretch → Canny
(Recipe 1) with defaults at the last step only if `low=0.1/high=0.3` suit you;
otherwise workflow it.

**Pattern 2 — Branch & compare (A/B).** From one artifact, Apply two variants
(different operator or parameter), keep both in Results, compare paired
metrics (T-C), export the winner + the comparison CSV. *Example:* Sobel vs
Scharr fields (X1); bilateral vs Gaussian after-results (D1). Branching is
free — artifacts are immutable and cached (§10.4).

**Pattern 3 — Fan-out & collect (batch triage).** Same operation, many
images: run Analysis (`F5`, All) for records, or `quality.metrics` per image,
then export one CSV (§8) and **sort/filter the spreadsheet** — that sorted
table *is* the orchestration output (Scenario B). For repeatability at
scale, graduate this pattern to a workflow (§15).

**Pattern 4 — Declarative pipeline (workflow).** Nodes carry their own
non-default parameters, branching outputs, failure policies and review
points (§15.1). Use it when: the recipe must rerun identically on the next
batch, a human must approve a step, or a metric must gate acceptance
(Tutorial W3/W4). Manual chaining (Patterns 1–2) is for exploration; once a
recipe is proven, freeze it as a workflow — that transition, exploration →
declarative, is the professional workflow lifecycle taught in §15.8.

**Orchestration rules that prevent the classic failures**

- **Type-check before you chain:** Image→Image ops accept artifacts; `face.measure`
  accepts Geometry only; tables are terminal evidence, not image inputs (§9.3, F1).
- **Defaults are parameters too.** Results→Apply's defaults are recorded in
  provenance — read them before citing a result.
- **Cache is your friend and your trap.** Identical re-runs reuse instantly
  (§10.4) — wonderful for batches, confusing when you *meant* to change
  something: change a parameter explicitly, or pick a different input.
- **Delete upstream, dependants go stale — never silently regenerate.**
  Re-derive deliberately and note it; stale labels (§19) are the warning.
- **Every branch that matters gets compared, every chain that matters gets
  frozen** into a workflow definition saved in the project (§15.3 **Save**).

---

## 11. Matrix Inspector

The Matrix page shows the **exact stored values** of the selected image, not a
display preview.

- Shape, dtype and page size (`50 × 25`) are shown.
- **X/Y** set the page origin; values are clamped to the image.
- **Channel** selects all channels or one channel.
- **Go** renders the page with true pixel coordinates in the row/column headers.
- **Export page CSV…** writes the visible page plus a `.meta.json` sidecar with
  shape, dtype, origin, channel and coordinate convention.

Use it to verify bit depth, inspect saturated pixels, confirm mask label ids, or
debug a processing result. It virtualises the page, so a 100 MP image does not
create a giant table.

---

## 12. Results page

The Results page is a master/detail view of derived artifacts for the selected
source asset.

### 12.1 Master list

Each row shows the artifact label, type and truncated id. The list supports
**multi-selection** (click, then Ctrl-click / Shift-click more rows). List actions:

| Button      | Effect                                                                  |
| ----------- | ----------------------------------------------------------------------- |
| **Refresh** | Reload artifacts for the current asset                                  |
| **View**    | Toggle the current result in the composite preview (§12.3)              |
| **Apply…**  | Apply a compatible operation to the selected artifact                   |
| **Export…** | Export the artifact; facial exports require confirmation                |
| **Delete…** | Delete the artifact; dependants become stale                            |

Double-clicking a row also toggles it in the composite preview. The **Viewer
tab is never used by Results visualization** — selecting, viewing or clearing
results here changes nothing on the Viewer page.

### 12.2 Detail pane (bottom)

The bottom pane renders the current result by type, with provenance below it:

- **Image / Field** — a windowed preview.
- **Mask** — a label-colour preview using the facial taxonomy palette (background
  transparent).
- **Table** — a sortable table of rows.
- **Geometry / model output** — a human-readable summary (faces, scores, point
  counts, measurement rows), not a raw JSON dump.

Below the rendering, the provenance block shows operation, version, backend,
parameters, status, creation time, content hash, source asset, duration,
saturation and warnings, plus the lineage chain.

### 12.3 Composite preview window (multi-result visualization)

The **second window** (right-hand pane of the split view, beside the result
list) is the composite preview: **hidden while nothing is selected**.
Selecting one or more results makes it appear,
showing those results **composited over a preview of the original image**,
in list order — the first selected result directly over the original, each
subsequent one on top of the previous composite. Unselecting a result
removes exactly its layer; the window hides again when the selection empties.
Drag the splitter handle to share width between the list and the preview;
the detail pane (§12.2) remains fixed in the bottom slot spanning the page.
The preview canvas itself is zoomable and pannable like the Viewer: mouse
wheel zooms at the cursor, drag pans, `+`/`−` zoom, `0`/`Home` fits, `1`
shows actual size, arrow keys pan — with **Fit** / **100%** buttons and a
live zoom-percentage readout in the preview header.

| Selected kind | How it is composited |
|---|---|
| **Mask** | Taxonomy-coloured label overlay (background transparent) alpha-blended over the composite below |
| **Image / Field** | Windowed 55%-alpha blend over the composite below |
| **Geometry** (faces/points) | Boxes and landmark points/lines drawn on top of the composite |
| **Table** | No image representation — named in the preview title (“no image preview: …”) |

The window header shows the selected count and a **Refresh** button that
**clears all visualizations at once** (deselects everything and hides the
window) — no need to unselect results one by one. Reloading the list
(**Refresh** in the master list) also clears the preview with the old
selection. The master/detail detail pane (§12.2) continues to show the
*current* result's typed rendering and provenance alongside the composite.

### 12.4 Exporting

Artifacts export by type:

| Type                    | Default suffix | Content                                                 |
| ----------------------- | -------------- | ------------------------------------------------------- |
| Image / Field           | `.tif`         | TIFF, deflate-compressed, photometric RGB or minisblack |
| Mask                    | `.png`         | Label image (or NPZ if a non-image suffix is chosen)    |
| Table                   | `.csv`         | All rows, union of columns                              |
| Geometry / model output | `.json`        | Structured payload                                      |

Facial artifacts trigger a confirmation and write a `.NOTICE.txt` sidecar with
the prohibited-use notice. Every artifact export is recorded in the project
export index.

---

## 13. Facial Analysis

### 13.1 Privacy model

Facial analysis is **opt-in per project**, **local-only**, and restricted to a
closed taxonomy:

- `face_detection` — face boxes,
- `face_landmarks` — 5/68/468 landmark points,
- `face_parsing` — label masks,
- `face_embedding` — a 512-d ArcFace-style biometric template (encrypted gallery only),
- `face_verification` — 1:1 same-person decision (cosine vs threshold),
- `face_identification` — 1:N ranked candidates from the enrolled gallery.

The following remain refused by design and cannot be expressed through the typed
adapters or task taxonomy: tracking, age, sex, gender, ethnicity, race, emotion,
affect, health, attractiveness and trustworthiness. Recognition additionally
requires facial consent **and** an unlocked encrypted gallery (§13.5.3).

Facial records stay in the project on this device. They are never sent to the
legacy CLI or any network service. You can delete a face, an image's faces, or
all facial data at any time.

### 13.2 Consent

The first time you use the Facial tab, a consent dialog explains intended and
prohibited use. Enabling records consent version, timestamp, tasks and taxonomy
in the project. **Disable** stops further facial work but keeps existing records;
use the delete buttons to remove data.

### 13.3 Detection

**Detect faces** runs the available detector:

- If OpenCV is installed (`.[opencv]`, included by default by
  `setup-env.sh`), the OpenCV frontal-face Haar cascade is used. The panel
  shows a warning note whenever the cascade is unavailable.
- Otherwise detection **fails loudly** with an explanatory error (install
  instructions included) — it never silently reports “0 faces”. Manual boxes
  via the service API and ONNX detectors in ML/DL Studio remain available.

For each detected face, Pecha stores:

- a box and optional score,
- a derived 5-point landmark record (`pecha.lm5`) — from the detector box these are
  box-proportional baseline estimates (confidence 0, not observed landmarks;
  measurements from them are geometric estimates, unlike real model landmarks),
- a closed-taxonomy component mask,
- the 2-D measurement set.

Model output is labelled as prediction, not verified fact.

### 13.4 Face list and overlays

The face list shows truncated face id, box, review status and score. The
**Confidence** slider filters the displayed list without re-running detection.
Use it to hide low-score predictions.

Overlay toggles:

- **Boxes** — solid green for model boxes, dashed amber for manually reviewed
  boxes.
- **Landmarks** — selected face's points and connections.
- **Mask** — selected face's component mask.
- **Mask opacity** — 10–100%.

Selecting a face updates the landmark table (index, x, y, confidence) and the
measurement table (name, value, unit).

### 13.5 Measurements

The measurement table shows the values computed from the canonical 5-point
subset. All are 2-D image-plane quantities, affected by pose, perspective and
resolution. They are not attributes or identity. The full catalogue is in
Appendix B.

#### 13.5.1 Detailed shape measurements (68/468-point geometry)

When the landmark geometry comes from a 68- or 468-point model, `face.measure`
(and the measurement table) additionally reports **region-level shape
measurements** — eye widths and their asymmetry, eyebrow length/curvature and
brow–eye distances, nose bridge length and nose width, upper/lower lip
heights and mouth opening, jawline length, face width (max jaw spread), and
brow-to-chin face height with width/height and mouth/face-width ratios. The
full list with units and schema availability is in Appendix B. The 5-point
baseline derivation (Facial-panel detection) reports the original ten
canonical measurements only — detailed values require real landmark points
from an admitted `face_landmarks` model (Tutorial M5).

#### 13.5.2 Visualizing landmark shape

Landmark overlays are **region-coloured**: eyes (blue/green), eyebrows
(purple shades), nose (amber), lips (red/orange), jawline (cyan), with
region polylines drawn for every recipe region and text labels (Jawline,
Brow Left, Lips Outer, …) at each region when viewing 68/468-point geometry
via the Facial panel or the Results composite preview (§12.3). Dot size adapts to face size and
point density so a 468-point mesh remains readable. Any future dense-mesh
recipe needs no viewer change — producers pass `regions` and the viewer
colours/labels them.

#### 13.5.3 Biometric recognition (ArcFace embeddings, encrypted gallery)

Pecha can now enrol faces as **biometric templates** and compare them, inside
one project, under three gates: facial consent enabled, gallery unlocked with
your passphrase, and a single admitted `face_embedding` model (import e.g.
`Models/arcface.onnx` in ML/DL Studio — NHWC 112×112, 512-d output;
preprocessing `(pixel − 127.5) / 127.5`).

- **Unlock gallery…** — decrypts `<project>/biometric/gallery.enc.json`
  (AES-256-GCM, PBKDF2-HMAC-SHA256). Wrong passphrase or tampering is refused.
  First enrolment creates the gallery; the passphrase is never stored.
- **Enrol selected face…** — creates a person (or adds a template to one).
  The vector is written **only** to the encrypted gallery; the manifest keeps
  metadata (model id/checksum, landmark source, dimensions). Vectors never
  appear in artifacts or exports.
- **Verify selected…** — 1:1 cosine check against one person's templates.
- **Identify selected** — 1:N ranked candidates at/above the match threshold
  (default cosine 0.40 — an uncalibrated starting point, see
  `docs/biometric-recognition.md`).
- **Delete person…** — removes the person, template metadata and vectors;
  deleting a face cascades the same way (orphan vectors are purged on unlock).

Alignment uses the face's five landmarks warped to the ArcFace 112×112
template. When an admitted `face_landmarks` ONNX model is available, both
enrolment (for box-derived faces) and matching probes use its measured
landmarks (per-box crop, mapped back to image coordinates); otherwise they
fall back to baseline box-proportional points — the source actually used is
recorded per template/run (`landmark_source` / `probe_landmark_source`), so
scores from measured landmarks are never confused with box estimates.
Landmarks from a real landmark model are far more accurate than the
baseline box-proportional points. Scores are cosine similarities (model
predictions), never proof of identity. Matching/import operations run on the
task coordinator (progress in **Tasks**), never on the GUI thread.

**Matching test sets.** **Import test set…** copies local images (files or a
folder) into `biometric/testsets/` — deliberately separate from the Library,
which stays the tools/analysis surface. Imports are bounded (1,000 images,
image extensions only, the project's own `biometric/` store excluded) and
deduplicated by content checksum. **Run matching test…** matches every
test image against an enrolled person or the selected library face: faces are
detected, embedded with the same model, and each image is scored by its
best-matching face (a distinct `no face detected` outcome is reported when an
image has none). The outcome is presented as a **ranked results table** under
the test-set controls — bold summary line (matched/total, threshold, model),
per-image score and colour-coded verdict (`MATCH` green, `no match`, `no face
detected` amber, `failed` red with the error as tooltip), sorted by score
descending; **double-clicking a row opens that test image in the Viewer**.
Results are saved with the run and restored with the project; test embeddings
themselves are not retained.

### 13.6 Actions

| Action                    | Effect                                                    |
| ------------------------- | --------------------------------------------------------- |
| **Detect faces**          | Run detection and derive landmarks, mask and measurements |
| **Refresh**               | Reload records for the selected image                     |
| **Extract selected face** | `face.extract` with a 10% margin into a derived image     |
| **Delete face…**          | Delete one face and its cascade; verify residue           |
| **Delete image…**         | Delete all facial data for the image                      |
| **Delete all…**           | Delete all facial data in the project                     |
| **Export landmarks…**     | Export the selected landmark record with a PR-12 notice   |

Deletion is verified: the UI reports “clean ✓” or residue if anything remains.
Deleting facial data removes associated landmarks, masks, measurements and
artifacts.

### 13.7 Using facial results downstream

- **Extract selected face** creates an image artifact suitable for resize,
  enhance, edge work or export.
- **Facial landmark geometry** can be measured with `face.measure` from Results
  → Apply (matching schema) or a workflow.
- **Component masks** can be viewed, exported and used as overlays for manual
  interpretation.

**EXAMPLE — One detected face, end to end.** Detection returns a box
`[x=412, y=180, w=240, h=300]` with score 0.92 on a 1600×1200 portrait.
Pecha derives the canonical 5-point record (eye centres, nose tip, mouth
corners as fractions of that box) and measures, for example:

| Measurement          | Value | Unit  |
| -------------------- | ----- | ----- |
| Interocular distance | 96.4  | px    |
| Mouth width          | 58.1  | px    |
| Eye–mouth ratio      | 0.60  | ratio |
| Eye–nose distance    | 41.0  | px    |
| Mouth angle          | 1.8   | deg   |

**Verify it yourself:** `58.1 / 96.4 = 0.603` ✔. Then open the Matrix page at
`(412,180)` and confirm the box corner lands where the overlay's green
rectangle starts — overlays, matrix headers and measurements all share the
stored-pixel convention (§2.4), so they must agree to the pixel.

> **WARNING** — These numbers describe *this image's geometry under this pose*.
> A head turn shortens the apparent interocular distance without any anatomy
> changing. Report the pose limitation alongside the numbers (the consent
> notice requires exactly this honesty).

---

## 14. ML/DL Studio (ONNX)

### 14.1 Runtime status

The Studio header reports the ONNX Runtime version when available, or “not
installed”. The tooltip lists availability and supported tasks. The runtime is
loaded lazily; Pecha does not import it until a model runs.

### 14.2 Installing ONNX Runtime

- **Install ONNX Runtime…** runs `pip install onnxruntime>=1.16` in the running
  interpreter’s environment as a background task. Network access is required
  once. Progress and pip output are visible in the Activity Console.
- Alternatively run `./setup-env.sh` (it repairs the environment and installs the
  `ml` extra) or `.venv/bin/pip install -e '.[ml]'`.
- If installation succeeds but the import is not visible until restart, restart
  Pecha. The Studio reports that case explicitly.

### 14.3 Model list and cards

The model list shows `name · task · status`. Selecting a model fills the card
table with all non-empty card fields:

`model_id`, `name`, `version`, `task`, `runtime`, `architecture`,
`input_schema`, `output_schema`, `taxonomy_id`, `checksum`, `licence`,
`licence_record`, `source`, `publisher`, `status`, `input_width`,
`input_height`, `input_channels`, `mean`, `scale`, `colour_order`,
`allow_external_data`, `size_bytes`, `created_at`, notes, intended/prohibited
use, evaluation summary, known limitations and training-data summary.

Problems (missing licence approval, checksum mismatch, invalid task) are shown
in red. Selecting an **admitted** model preloads its session in the background
(bounded LRU cache, two sessions) so the first Run is fast.

### 14.4 Importing a model

ONNX only. Pickle and framework checkpoints (`.pt`, `.pth`, `.pkl`, `.pickle`,
`.ckpt`, `.safetensors`, `.h5`, `.pb`, `.joblib`, `.dill`, `.bin`) are refused;
export to ONNX instead.

**Import model…** opens one prefilled dialog:

| Field              | Default                                          | Notes                                                             |
| ------------------ | ------------------------------------------------ | ----------------------------------------------------------------- |
| **Model ID**       | Sanitised filename stem; `-2`, `-3` on collision | Used for card and weight filenames                                |
| **Name**           | File stem                                        | Display name                                                      |
| **Task**           | `face_detection`                                 | Closed taxonomy: detection / landmarks / parsing                  |
| **Output schema**  | Auto by task                                     | `pecha.faces.boxes.v1`, `pecha.lm5.v1`, or `pecha.mask.labels.v1` |
| **Licence (SPDX)** | Last used licence                                | Required; e.g. `MIT`, `Apache-2.0`                                |
| **Licence record** | `local-<model_id>`                               | Auto-created and approved for local use                           |
| **Checksum**       | SHA-256 of the file                              | Shown truncated; verified at import                               |

At import Pecha:

1. Computes the SHA-256 checksum.
2. Probes the `.onnx` file for static input dimensions and fills
   `input_width`, `input_height`, `input_channels`. Static model dimensions win
   over the card and over the image size.
3. Copies the weights into the application data directory
   (`~/.local/share/OSINET/Pecha/models/weights/<model_id>/`) and writes the
   card under `models/cards/`.
4. Registers the model as a **candidate**.

The model must be **admitted** before it can run. Admission re-checks the
licence record, card validity and weight checksum. Checksum verification is
cached by `(size, mtime)` and re-hashes only when the file changes.

### 14.5 Running inference

Select an admitted model and an image, then **Run inference**.

Preprocessing:

- image converted to float32; integer images divided by their dtype maximum,
- resized to the model’s effective input size (static `.onnx` dimensions first,
  then card, then image size),
- channel count adapted (repeat/truncate),
- mean subtracted and scale applied,
- colour order respected (`RGB` or `BGR`),
- NCHW tensor layout (`1 × C × H × W`).

Only NCHW is fed. A model declaring NHWC input is refused with a message; it
needs a layout adapter.

Output decoding by task:

| Task               | Accepted output                                                                      | Post-processing                                                                                                                                    |
| ------------------ | ------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------- |
| **face_detection** | Combined `(N, ≥5)` rows: x, y, w, h, score; or separate `(N,4)` corner boxes + `(N,1 | 2)` scores                                                                                                                                         |
| **face_landmarks** | Array reshaped to `(points, 2)`                                                      | Schema must be `pecha.lm5`, `ibug68` or `dense468` (declared as `<schema>.v1`); point count must match; coordinates mapped to original image frame |
| **face_parsing**   | `(C,H,W)` or `(H,W,C)` logits with 13 classes                                        | Argmax to a label map; nearest-resize to image dimensions; legend from the closed taxonomy                                                         |

If score and box outputs have different counts, the model needs an adapter and
is refused rather than guessed. Other output families produce an explicit
“unexpected detection output shape” error.

After inference:

- An immutable artifact is written (Geometry for detections/landmarks, Mask for
  parsing).
- The run is recorded with model id, model checksum, image checksum, input size,
  colour order, mean/scale, timings, provider, status and error.
- The viewer draws detection/landmark overlays; parsing masks are available as
  artifacts.
- The run appears under **Inference runs (this image)**.

### 14.6 Model families and limits

The built-in typed adapters intentionally support only the declared facial
tasks and the output shapes above — including `face_embedding`, whose vectors
are returned in memory only and persisted solely via the encrypted biometric
gallery (§13.5.3), never as artifacts. Common off-the-shelf families work when they emit
compatible boxes/scores, landmark arrays, label logits or embedding vectors.
Models needing graph surgery, NHWC input (outside the embedding path, which
aligns 112×112 crops itself), custom anchors/NMS or non-facial heads are
outside the current adapter contract and are refused with a diagnostic.

**EXAMPLE — UltraFace `version-RFB-640`, step by step.** This is a complete,
real import-and-run sequence (the model that motivated several Studio fixes):

1. **Import** `version-RFB-640.onnx`. The dialog suggests model id
   `version-rfb-640`, name `version-RFB-640`, task `face_detection`, output
   schema `pecha.faces.boxes.v1`. Enter licence `MIT`; the licence record
   defaults to `local-version-rfb-640`.
2. **Probing fills the card:** the file declares input `[1,3,480,640]` (NCHW),
   so `input_width=640`, `input_height=480`, `input_channels=3` are recorded
   automatically — you never type them, and a later “invalid dimensions”
   error cannot occur from a stale card.
3. **Admit**, select any portrait, **Run inference**.
   **Preprocessing:** the portrait is resized to 640×480 (nearest sampling,
   recorded in the run), `RGB`, mean 0, scale 1.
4. **Output decoding:** the graph emits two heads — scores `(1,17640,2)` and
   boxes `(1,17640,4)` *corners*, in either order. Pecha pairs them by shape,
   converts corners→xywh, takes the foreground probability column, applies
   threshold **0.7**, NMS IoU **0.3**, cap **1000**, and maps boxes into
   original-image pixels.
5. **Expected result on a single-face photo:** one green box, score ≈ 1.00,
   tightly framing the face in the Viewer; a Geometry artifact in Results
   whose payload lists `faces: [{box:[x,y,w,h], score:…}]`; and an inference
   run record with `input_size [640,480]`, provider `CPUExecutionProvider`,
   and millisecond timings.

> **NOTE** — If the same file were re-exported with NHWC input
> `[1,480,640,3]`, Pecha refuses with “expects NHWC input … needs a layout
> adapter” (§19). That refusal is deliberate: silently transposing tensors
> produces confident garbage. Re-export as NCHW instead.

---

### 14.7 Machine learning in Pecha — the mental model

Machine learning in Pecha is deliberately narrow, typed and auditable. A model
never returns opaque arrays to the UI. It returns a **typed payload** produced
by one of three closed facial tasks (§13.1), stored as an immutable artifact
with full provenance. Learn these five objects and every tutorial below is
mechanical:

| Object                   | What it is                                                                                                               | Where you meet it                                           |
| ------------------------ | ------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------- |
| **Model card**           | Declarative identity + licence + checksum + input contract (`§14.3`)                                                     | Studio card table; problems shown in red                    |
| **Candidate → Admitted** | Import registers a *candidate*; only an *admitted* card may run (§14.4)                                                  | **Import model…**, then **Admit**                           |
| **Session**              | Lazy ONNX Runtime session, cached in a bounded LRU (2 sessions), preloaded in the background for admitted models (§14.3) | Selecting a model warms it; first **Run inference** is fast |
| **Typed output**         | Geometry (`faces` boxes / `points`) or Mask (label map), mapped to original-image coordinates (§14.5)                    | Viewer overlays + Results artifact                          |
| **Inference run record** | Model/image checksums, input size, colour order, mean/scale, timings, provider, status/error (§14.5)                     | **Inference runs (this image)** list                        |

**The information each model family gives you — and what it cannot give:**

| Family (task)    | Information you get                                          | Downstream uses (§14.12)                                                                 | Explicitly *not* available                                                  |
| ---------------- | ------------------------------------------------------------ | ---------------------------------------------------------------------------------------- | --------------------------------------------------------------------------- |
| `face_detection` | *Where* faces are: boxes + confidence scores, per image      | Count faces; crop each face; ROI definitions; presence/absence audit                     | Who they are; age/sex/emotion; tracking across images                       |
| `face_landmarks` | *Geometry*: 5 / 68 / 468 point coordinates in source pixels  | `face.measure` tables (ratios, distances, angles); pose/geometry studies; overlay review | Expression/affect labels                                                      |
| `face_embedding` | *Biometric template*: 512-d unit vector per aligned face     | Encrypted-gallery enrolment; 1:1 verify; 1:N identify; matching test sets (§13.5.3)      | Attribute inference; raw-vector export (vectors never leave the encrypted gallery) |
| `face_parsing`   | *Per-pixel component map*: 13-class label per pixel (§14.11) | Region masks, area fractions, component overlays, mask export                            | Person re-identification; clothing/object segmentation beyond the 13 labels |

> **WARNING — scope honesty.** Pecha's Studio is **not** a general ML runner.
> Generic detectors/classifiers/segmenters (e.g. COCO object detection,
> image classification, non-facial segmentation) are outside the closed task
> taxonomy (`assert_task_allowed`, §13.1) and are refused at card/admission
> time. Pecha can still help those jobs around the edges: deterministic tools
> (§9) preprocess and export images for external tools, and compliant ONNX
> exports of the three facial tasks run natively. Do not fight the boundary —
> pick the model family that matches the question (§14.8).

### 14.8 Tutorial M1 — Choosing the right model for your question

**Goal:** download/export the model that Pecha can actually run, once.

1. **Name the question first** (Technique table §10.8), then map it:
   
   | Your question                              | Task to choose   | Output schema (auto-filled, §14.4)           |
   | ------------------------------------------ | ---------------- | -------------------------------------------- |
   | “How many faces, and where?”               | `face_detection` | `pecha.faces.boxes.v1`                       |
   | “Where exactly are eyes/nose/mouth?”       | `face_landmarks` | `pecha.lm5.v1` / `ibug68.v1` / `dense468.v1` |
   | “Which pixels belong to skin/hair/eyes/…?” | `face_parsing`   | `pecha.mask.labels.v1`                       |

2. **Check the export contract before importing** (from the model's release
   page/repo — if any answer is “unknown”, expect a refusal and a §19 entry):
   
   - Format is **ONNX** (`.onnx`)? Pickle/framework checkpoints are refused (§14.4/§19).
   
   - Input layout **NCHW** with a static or discoverable size (§14.4 probing)?
   
   - Output heads match §14.5 (boxes+scores / points / 13-class logits)?
   
   - Licence is SPDX-identifiable (weights *and* training data, §14.4)?
   
   - Preprocessing known: input size, channels, `RGB`/`BGR`, mean/scale?

3. **Record expectations:** intended use, known limitations §14.3 card fields
   exist for this — fill them from the model card/release notes at import
   time where the dialog allows; they travel with every run record.

**EXAMPLE — sizing a detector choice.** “Count faces in 200 crowd photos,
small faces acceptable to miss below 40 px” → a detection model with a
640×480-class input (UltraFace worked example above) is a sane first try.
“Measure mouth width to ±2 px” → detection alone is *insufficient*: you need
landmarks (M5) plus a hand-verified ratio (F1). Choosing the family is the
experiment design; importing is clerical.

### 14.9 Tutorial M2 — Import and admit any model, step by step

**Goal:** from a downloaded `.onnx` file to a runnable, admitted model.

1. **Install runtime if needed:** header shows `not installed` → **Install
   ONNX Runtime…** (§14.2). **Expected:** installed (or “restart Pecha” note).
2. **Import model…** (`Alt+4` ML/DL Studio layout). Accept the prefilled
   dialog (§14.4): verify **Model ID** (sanitised stem, `-2` on collision),
   name, **Task** (§14.8 table — this sets the output schema label), SPDX
   **Licence**, licence record `local-<model_id>`. **Checksum** is shown
   (truncated, full SHA-256 stored).
3. **Expected:** status line `Imported <id> (candidate — Admit after review)`;
   model appears as `name · task · candidate`. Weights copied to
   `~/.local/share/OSINET/Pecha/models/weights/<model_id>/`, card alongside
   (§14.4). A candidate cannot run — by design (§14.3).
4. **Inspect the card (§14.3):** confirm probed `input_width/height/channels`,
   `output_schema`, checksum, no red problems. Red = fix the cause (missing
   licence approval, checksum mismatch, invalid task, §19) — admission will
   refuse until clean.
5. **Admit.** Admission re-checks licence record, card validity and weight
   checksum (§14.4). **Expected:** status `admitted`; selecting it preloads
   its session in the background (bounded LRU, §14.3) so step §14.10 is fast.
   **Verify:** intentionally, a tampered weight file makes admission/run
   refuse with a checksum problem — test this once on a throwaway model to
   learn what tamper-evidence feels like, then re-import the clean file.

> **TIP** — Importing the *same* model twice yields `<id>` and `<id>-2` cards
> pointing at separately copied weights. Dedupe happens by model id, not by
> content: delete/ignore the duplicate card deliberately rather than letting
> two look-alike models accumulate in your registry.

### 14.10 Tutorial M3 — Run inference and verify the result (all families)

**Goal:** one trustworthy run, verified before any downstream use.

1. Select the **source image** (Library) and the **admitted model** (Studio
   list). Confirm the card shows no red problems.
2. Click **Run inference**. Work runs as a background task — watch **Tasks**
   (§16.2); the Studio disables/re-enables controls around the run.
3. **Preprocessing Pecha performs** (§14.5 — know it, because it defines what
   “the model saw”): integer images ÷ dtype-max → float32; nearest-neighbour
   resize (pixel-centre sampling) to the *effective* size (static `.onnx`
   dims > card > image size); channels truncated/repeated to the model's
   count; `(value − mean) × scale`; `colour_order` honoured; fed as a single
   NCHW tensor `1×C×H×W`. NHWC-declaring models are refused (§19).
4. **Expected:** status reports duration (`<name> finished in N ms`); Viewer
   overlays appear for detection/landmarks; a new artifact lands in
   **Results**; a row appears under **Inference runs (this image)**.
5. **Verify like an auditor (never skip):**
   
   - *Geometry:* zoom the Viewer — does the box/point set sit on the face?
     Spot-check one coordinate against Matrix headers (must agree in
     original-image pixels, §14.5/§11).
   
   - *Mask:* open the Results preview — regions follow the taxonomy palette
     (background transparent, §12.2); Matrix-check a label id.
   
   - *Record:* open the run row/record — model checksum, image checksum,
     `input_size`, colour order, mean/scale, timings, provider (§14.5).
     Re-running the same model+image must reproduce the same artifact
     (identical inputs reuse by content hash, §10.4 — Scenario D).
6. **Act downstream** per §14.12; **export** per §12.4 (facial exports ask
   first and write `.NOTICE.txt`).

### 14.11 Tutorial M4 — Face detection in depth

**Goal:** reliable face *locations and counts*, with stated limits.

**What Pecha decodes (§14.5):** combined `(N,≥5)` rows `[x,y,w,h,score,…]`,
or separate `(N,4)` **corner** boxes + `(N,1|2)` score heads (any output
order — UltraFace example §14.6), or a single `(N,4)` boxes output.
Scores are decoded from probabilities or logits (softmax/sigmoid handled).
Boxes are detected as normalised (values ≲1.5 → scaled to original size) or
model-pixel (→ scaled by original/effective ratio), corners converted to
xywh, filtered at **score ≥ 0.7**, non-maximum-suppressed at **IoU 0.3**,
capped at **1000** faces. Score/box count mismatches are refused, not guessed.

**EXAMPLE — corners → pixels, computed.** Separate-head output gives corners
`(0.25, 0.20, 0.50, 0.60)`, score row foreground `0.97`, on a 1600×1200 photo.
Normalised ⇒ clipped/scaled: `x=400, y=240, x2=800, y2=720` ⇒ stored box
`[400, 240, 400, 480]`, score `0.97 ≥ 0.7` ⇒ kept (subject to NMS vs higher
scores). The Geometry JSON payload (Appendix D.2) shows exactly that box —
recompute one box this way for your first model and you will never misread
a detection export again.

**Procedure:** M3 run → read `faces` count/scores in Results detail →
overlay-check every box on images you will publish numbers from →
**export geometry JSON** (§12.4) as the count record.

**Evaluate honestly (see also M7):** test 0-face (expect empty geometry, no
error), 1-face (expect 1, tight box), many-face, profile/occluded/small-face
images. Record misses/false alarms per image. Thresholds are fixed product
constants (0.7/0.3) — you cannot tune them in Pecha; a model whose scores
cluster at 0.6 needs a different export/model, not a slider (§19).

**Pitfalls:** boxes-only models yield no scores (no threshold/NMS beyond
positivity/finiteness filters — counts can surprise); models emitting
per-anchor duplicates without their own NMS rely on Pecha's IoU 0.3, which
may merge genuinely overlapping faces; extra columns beyond the score in
combined rows are ignored by the typed decoder (§14.5).

### 14.12 Tutorial M5 — Landmarks → measurements (geometry pipeline)

**Goal:** defensible 2-D facial measurements from a landmark model.

1. **Import with the right schema:** task `face_landmarks`; output schema
   declares the layout — `pecha.lm5.v1` (5 points), `ibug68.v1` (68), or
   `dense468.v1` (468). The suffix is stripped to the registered schema id
   (§14.5); unknown ids refuse at admission.
2. **Run (M3).** Pecha takes the model's first output, reshapes to
   `(points, 2)`, enforces the exact point count and finiteness, and maps
   coordinates to the original frame (normalised outputs ≲1.5 scale by
   original size; model-pixel outputs by original/effective ratio, §14.5).
   Geometry artifact payload: `{"schema_id": …, "points": [[x,y], …]}`
   (Appendix D.3). **Note the single-face contract:** one point set per run —
   multi-face landmark graphs need an export/adapter that emits one face
   per graph output, or run per detected crop (M8/export-reimport, §14.14).
3. **Measure:** Results → select landmark artifact → **Apply… → Facial
   geometry measurements** (`face.measure`, Geometry input — F1). The
   operation's `schema_id` **must match** the payload's; mismatch = point-
   count refusal (§19), selection lists only compatible operations anyway.
4. **Verify once by hand** (Appendix B): from D.3's five points, interocular
   distance between point 0 `(470,300)` and point 1 `(590,298)` is
   `√(120²+2²) ≈ 120.0 px`; your exported table must agree to rounding.
5. **Use the numbers:** export CSV (§12.4, with `.NOTICE.txt`); report pose/
   perspective limits (§13.5); aggregate ratios (eye–mouth, eye–nose,
   nose–mouth) across a consented study (Scenario C, §10.6). Measurements
   are image-plane geometry — never identity or attributes (§13.1).

### 14.13 Tutorial M6 — Parsing → component masks & region information

**Goal:** per-pixel facial-component regions you can quantify and export.

1. **Import/run (M2/M3):** task `face_parsing`, schema `pecha.mask.labels.v1`.
   Pecha argmaxes `(C,H,W)` or `(H,W,C)` logits — **C must be 13**, the closed
   taxonomy (`pecha.facelabels.v1`): background, skin, hair, eye_left,
   eye_right, brow_left, brow_right, nose, mouth, ear_left, ear_right, neck,
   other (§13.1/Appendix B palette). Nearest-neighbour resize maps the label
   map to original dimensions (labels are never bilinear-blurred, §14.5).
2. **View:** Results mask preview (taxonomy colours, background transparent,
   §12.2) and Viewer overlay where supported (§6.3). **Verify on Matrix:**
   pick a skin pixel and an eye pixel; ids must match the legend order above
   (skin=1, eye_left=3, eye_right=4, nose=7, mouth=8 in the taxonomy list).
3. **Quantify (external counting step, stated honestly):** export the mask
   (PNG label image, or NPZ for exact arrays, §12.4), then count labels in
   your tool of choice. **EXAMPLE:** a 1600×1200 mask (1,920,000 px) counts
   skin=182,400 → skin fraction `182400/1920000 = 9.5%`; hair=96,000 → 5.0%.
   Report fractions *with the model id + image checksum* (run record, §14.5)
   — a parsing fraction without its model/checksum is unreproducible.
4. **Uses:** component overlays for manual review; per-region ROI statistics
   (crop the component bbox via G1 coordinates from the mask, then §7.5 ROI
   Stats on the *source*); mask exports for downstream research tools under
   the PR-12 notice (§12.4). **Pitfall:** a parsing model trained at
   256×256 upscaled to a 12 MP original produces blocky boundaries — report
   the model's effective input size alongside any area fraction.

### 14.14 Tutorial M7 — Orchestrating ML with deterministic tools

Models rarely finish a job alone. The proven compositions:

| Composition                  | Steps                                                                                                         | When                                                                                                                                                                                                      |
| ---------------------------- | ------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Detect → crop → enhance      | Run detector (M4) → read box → **Extract face region**/Crop (F1/G1) → CLAHE/gamma on crop (E2/E3) → export    | Portrait deliverables                                                                                                                                                                                     |
| Detect → crop → landmarks    | Detector box → export crop TIFF → **import crop as a new asset** → landmarks model on the crop (M5) → measure | Small faces: landmarks improve at crop scale. *Honest note:* Studio runs on the selected **source asset**; a derived crop becomes an asset via export→import, so record that lineage in your report (E.4) |
| Landmarks → measure → decide | Landmarks (M5) → `face.measure` (Results→Apply) → export CSV → study statistics                               | Measurement studies (Scenario C)                                                                                                                                                                          |
| Parsing → region stats       | Parsing (M6) → mask bbox → ROI on source (§7.5) → export both                                                 | Component-wise exposure/colour questions                                                                                                                                                                  |
| Tools → model-ready input    | Resize/grayscale/normalise (G3/C1/N1) → export TIFF → import as asset → run model whose contract matches (M1) | When the model's expected input differs from the original (size/colour) — provenance note required, as above                                                                                              |
| Model → quality audit        | Inference run record (M3 step 5) + `quality.metrics` on source (Q1) → evaluation table (M8)                   | Model acceptance decisions                                                                                                                                                                                |

**Anti-patterns:** chaining Results→Apply with *defaults* mid-pipeline when
parameters matter (use a workflow, §15.8/W3); feeding screenshots/previews
to models (values are windowed for display, §9.3 F/T-D); treating a detector
score as ground truth without the M8 test set.

### 14.15 Tutorial M8 — Evaluate a model before trusting it (acceptance protocol)

**Goal:** a written go/no-go decision for *your* images, reproducible later.

1. **Golden set:** assemble 9–15 images with known content: zero-face,
   single-face frontal (near/far), many-face, profile, occluded (mask/hand),
   low-light, small-face. Record expected counts/boxes *before* running.

2. **Run M3 on each; fill the acceptance table:**
   
   | Image          | Expected  | Got (count, scores) | Box/point check (Matrix)      | Verdict                           |
   | -------------- | --------- | ------------------- | ----------------------------- | --------------------------------- |
   | `zero.jpg`     | 0 faces   | 0                   | —                             | pass                              |
   | `portrait.jpg` | 1 face    | 1 @ 0.99            | corners match overlay ±2 px   | pass                              |
   | `crowd.jpg`    | ≥12 faces | 9 @ 0.71–0.99       | 3 small faces missed (<40 px) | conditional: state the size limit |
   | `profile.jpg`  | 0–1 faces | 0 @ —               | detector is frontal-only      | known limitation (§14.5 card)     |

3. **Failure taxonomy:** miss (FN), false box (FP), loose box (IoU poor),
   wrong schema/count (landmarks), blocky mask (parsing). Note which stage
   failed — preprocessing mismatch vs model capability — via the run record
   (input size/colour/mean) and §19 diagnostics.

4. **Decide & record:** admit-for-purpose (with stated limits written into
   the card's known-limitations or your study protocol), reject with reason,
   or trial a second model on the *same* golden set (M1) and compare tables.
   **Reproducibility:** later, re-running any row must reproduce it (M3
   step 5, Scenario D) — checksums make silent model swaps impossible (§14.4).

### 14.16 ML troubleshooting clinic

| Symptom (exact message)                                      | Cause → fix                                                                                                                              |
| ------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------- |
| “ONNX Runtime is not installed”                              | §14.2 install → restart if import invisible                                                                                              |
| “model status is candidate; only admitted models may run”    | Admit first (M2 step 5); red card problems must be cleared                                                                               |
| “Got invalid dimensions … Expected W×H” + auto-detected hint | Fixed-size model; sizes probe from `.onnx` — re-import/re-admit so the card records them (§14.4); hint in message names the size         |
| “This model expects NHWC input … needs a layout adapter”     | Re-export NCHW; Pecha will not transpose silently (§14.5)                                                                                |
| “Unexpected detection output shape(s) …”                     | Only §14.11 shapes decode; choose a compatible export or add an adapter (§19)                                                            |
| “score and box outputs have different detection counts …”    | Exporter head mismatch; re-export with aligned heads (§14.5)                                                                             |
| “<schema> expects N points, model returned M” (landmarks)    | Output-schema choice ≠ model layout; align task schema (M5 step 1)                                                                       |
| “label-map logits must have 13 classes” (parsing)            | Model's class count ≠ closed taxonomy; needs a mapping adapter/export (§14.13)                                                           |
| “The model returned no outputs” / run `failed` in list       | Empty graph output or runtime error — read the run record error + Console source filter (§16.1, W2 drill)                                |
| Checksum problems in red, admission refuses                  | Weights changed since import (cached by size+mtime, §14.4): re-import the intended file; never bypass                                    |
| No faces where you expect faces                              | Check golden-set limits (M8): frontal/profile, size, occlusion, score<0.7 — record as known limitation, try a second model family/export |

**EXAMPLE — reading a failed run end-to-end.** Status `failed`, error
“invalid dimensions … Expected 640×480 (auto-detected…)”. Diagnosis: the card
predates probing or the file was swapped. Fix: re-import the `.onnx` (fresh
probe fills 640×480), re-admit, rerun M3. **Expected:** same image now yields
the §14.6 UltraFace-style result; the failed row remains in **Inference runs**
as evidence of the broken attempt — failures are records, not litter.

---

## 15. Workflows

### 15.1 What a workflow is

A workflow is a declarative, versioned DAG of catalogue operations. It contains
no executable code. Each node names:

- a node id (unique; `source` is reserved for the raw input),
- an operation id,
- canonical parameters,
- input node ids (default `source`),
- a failure policy,
- an automation level,
- an optional title.

Outputs name a node id and artifact slot. Review points mark nodes that require
human approval. An optional rule pack records decision rules. A workflow can
declare `facial_enabled`; if true, the project must have facial analysis enabled.

### 15.2 Built-in template

The product ships one template, **Denoise and enhance** (`denoise.basic` v1.0.0):

```
source → gray (color.grayscale)
       → denoise (denoise.gaussian)
       → stretch (enhance.stretch)
       → edges (edge.sobel)
outputs: enhanced=stretch, edges=edges
review point: stretch (not required)
```

It demonstrates a linear image pipeline with two outputs and a non-blocking
review note.

### 15.3 Workflows page

| Control              | Effect                                                                                                               |
| -------------------- | -------------------------------------------------------------------------------------------------------------------- |
| **Definitions list** | Templates plus saved definitions from `workflows/definitions/`                                                       |
| **Validate**         | Check schema, unique ids, topology, operation existence and parameter validity; shows a problem list or a valid flow |
| **Run**              | Execute on the current image; runs in the background                                                                 |
| **Save**             | Persist the selected definition into the project                                                                     |
| **Approve review**   | Approve the queued review point and resume the run                                                                   |
| **Refresh**          | Reload definitions and runs                                                                                          |
| **Runs list**        | All persisted runs with id, status and workflow id                                                                   |
| **Decision table**   | Step, outcome, metric, value, rule, automation; hover a row for the reason                                           |

Selecting a run shows its header and decision log. “Why?” is answered by the
decision row's metric/value/rule/reason, not by a raw log dump.

### 15.4 Execution semantics

- Nodes execute in topological order.
- A node whose non-`source` input was skipped is skipped.
- A failed node follows its failure policy:
  - `abort` — the run fails,
  - `skip` — mark skipped and continue,
  - `retry_once` — retry once, then fail,
  - `request_review` — pause the run for review.
- Inputs resolve to the source image for `source`, or to the first artifact of
  the named upstream node. Arrays feed image operations; dictionaries feed
  geometry inputs; lists become table rows.
- Pointwise/local operations use tiled execution.
- Outputs are the first artifact of each named output node.
- Runs are persisted under `workflows/runs/<run_id>/` as `run.json`,
  `decisions.json` and `reviews.json`.
- Approving a required review records an accepted review and resumes from the
  saved node states. A rejected review (through the workflow service API)
  cancels the run; the desktop panel exposes **Approve review** only.

### 15.5 Authoring a workflow

The UI runs and saves definitions; authoring is file-based. Put a JSON file in:

```
<project>/workflows/definitions/<workflow_id>.json
```

then click **Refresh** in the Workflows panel.

Minimal valid example — a quality-gated denoise and stretch:

```json
{
  "schema": "pecha.workflow/1",
  "workflow_id": "quality.denoise",
  "name": "Quality-gated denoise",
  "version": "1.0.0",
  "description": "Denoise, measure quality, then stretch contrast.",
  "facial_enabled": false,
  "nodes": [
    {
      "node_id": "denoise",
      "operation_id": "denoise.gaussian",
      "params": {
        "sigma_x": 1.2,
        "sigma_y": 1.2,
        "border": "reflect101",
        "constant": 0.0,
        "preserve_dtype": true
      },
      "inputs": ["source"],
      "failure_policy": "abort",
      "automation": "assisted",
      "title": "Gentle denoise"
    },
    {
      "node_id": "metrics",
      "operation_id": "quality.metrics",
      "params": {"include_luminance": true},
      "inputs": ["denoise"],
      "failure_policy": "skip",
      "automation": "assisted",
      "title": "Quality check"
    },
    {
      "node_id": "stretch",
      "operation_id": "enhance.stretch",
      "params": {
        "mode": "percentile",
        "low": 0.0,
        "high": 255.0,
        "low_percentile": 1.0,
        "high_percentile": 99.0,
        "preserve_dtype": true
      },
      "inputs": ["denoise"],
      "failure_policy": "abort",
      "automation": "assisted",
      "title": "Percentile stretch"
    }
  ],
  "outputs": [
    {"name": "enhanced", "node_id": "stretch", "artifact": "primary"},
    {"name": "metrics", "node_id": "metrics", "artifact": "primary"}
  ],
  "review_points": [
    {"node_id": "stretch", "required": false, "note": "Check clipping after stretching."}
  ],
  "rule_pack": {
    "pack_id": "local-quality",
    "version": "1.0.0",
    "calibrated": false,
    "approved_by_mrb": false,
    "max_automation": "assisted",
    "rules": [
      {
        "rule_id": "sharp-low",
        "metric": "sharpness",
        "operator": "lt",
        "threshold": 100.0,
        "outcome": "request_review",
        "reason": "Sharpness is low; inspect before accepting.",
        "version": "1.0.0"
      }
    ]
  }
}
```

Validation rules enforced:

- `schema` must be `pecha.workflow/1`.
- `workflow_id`, `name` and `version` are required.
- At least one node; unique node ids; `source` is reserved.
- Every node's operation must exist and its parameters must validate.
- Inputs must reference `source` or an existing node; cycles are rejected.
- Outputs and review points must reference existing nodes.
- Rule packs validate operators, outcomes, overlapping rules and automation
  ceiling. `automatic` requires a calibrated pack approved by the MRB.

### 15.6 Decision log and rule packs

A decision is recorded only when a metric is available:

- `quality_floor` from output metadata, or
- the `sharpness` row from a `quality.metrics` table output.

The rule pack evaluates rules for that metric and records the outcome
(`apply`, `skip`, `recommend`, `request_review`, `reject`), rule id/version,
operator/threshold and reason. When no rule matches, the recorded outcome is
`apply`. Automation is capped by the pack's `max_automation`; an `automatic`
node in a non-automatic pack is downgraded to `assisted`.

Important: rules document and recommend; a `request_review` outcome in the
decision log is not the same as a required `review_point`. Only a required
review point pauses execution and queues approval.

### 15.7 Workflow recipes

**Review-gated denoise:** add a required review point on the denoise node,
run, inspect the artifact in Results, then **Approve review**. The run resumes
from the saved state.

**Facial measurement workflow:** enable facial analysis for the project, add a
`face.measure` node with `schema_id` matching the geometry produced upstream,
and set `facial_enabled: true`. The workflow refuses to start if consent is not
enabled.

**Failure-tolerant chain:** set a non-critical analysis node to `skip`, keep the
main image path on `abort`, and use `retry_once` only for operations known to be
transient (for example external resource contention).

**EXAMPLE — A complete run, narrated.** Run the built-in **Denoise and enhance**
template (§15.2) on a noisy street photo (sharpness after denoise measured on
the stretch output):

| Step (node) | Outcome | Metric    | Value | Why                                                       |
| ----------- | ------- | --------- | ----- | --------------------------------------------------------- |
| `gray`      | apply   | —         | —     | no rule pack metric on this node                          |
| `denoise`   | apply   | sharpness | 142.0 | rule `sharp-low` (lt 100) not triggered                   |
| `stretch`   | apply   | —         | —     | review point present but **not required** — run continues |
| `edges`     | apply   | —         | —     | Sobel field written as second output                      |

Status bar: `Workflow succeeded: 2 output(s)`. Now run the §15.5 custom
workflow on a *soft* photo (sharpness 86): the decision table shows
`metrics → request_review · sharpness · 86 · sharp-low · assisted` with reason
“Sharpness is low; inspect before accepting.” The run still completes — the
rule *recommends* — but your audit record now proves the soft frame was
flagged at processing time, not discovered months later. Add a **required**
review point on `stretch` and the same run instead pauses at `NEEDS_REVIEW`
until **Approve review** resumes it from the persisted node states (§15.4).

---

### 15.8 Workflow tutorials — from first run to production pipeline

Workflows (§15.1–15.7) freeze a proven manual recipe into a declarative,
reusable, auditable DAG. Learn them in this order: run the template (W1),
read a run like an auditor (W2), author your first file (W3), gate on quality
(W4), add a human checkpoint (W5-review), handle failure (W6), branch outputs
(W7), and wire facial measurement (W8). The Workflows page (§15.3) is your
control surface for all of them: **Validate → Run → inspect decisions →
Approve review** when paused.

#### Tutorial W1 — Run the built-in template (5 minutes)

**Goal:** see a complete DAG execute and produce two artifacts.
**Input:** any photographic image selected in the Library. **Layout:** press
`Alt+6` (Workflow Management).

1. In **Workflow definitions**, select **Denoise and enhance · v1.0.0 ·
   4 node(s)** (`denoise.basic`, §15.2). The info box shows the flow:
   `gray → denoise → stretch → edges`.
2. Click **Validate**. **Expected:** `Valid ✓` and the flow line. If it shows
   problems, read them literally — validation names the offending node/field.
3. Click **Run**. **Expected:** status `Workflow succeeded: 2 output(s)`;
   **enhanced** (stretch) and **edges** (Sobel field) artifacts appear in
   Results for this source.
4. Switch to **Results**: view the enhanced image; view the edges field
   (windowed preview — export TIFF for float32 values, X1).
5. Select the run in the **Runs** list and read the **Decision table**.
   **Expected:** rows of `apply` (no rule pack in the template, so no
   `request_review` outcomes — §15.6).

**Pitfall:** the review point on `stretch` is *not required* — the run does
not pause. That is intentional in the shipped template; W5 makes one that does.

#### Tutorial W2 — Read a run like an auditor (the “Why?” drill)

**Goal:** answer “why did step X apply/skip/recommend?” without opening logs.

1. Select a run (§15.3). Note its **status** (`succeeded / failed /
   needs_review / cancelled`, §15.4 state names on disk).
2. Read the decision table left→right: **Step** (node id) → **Outcome** →
   **Metric/Value** → **Rule** → **Automation**. Hover a row for its recorded
   reason. **Worked reading:** `metrics · request_review · sharpness · 86 ·
   sharp-low · assisted` = “the quality node measured sharpness 86; rule
   `sharp-low` (lt 100) fired; outcome recorded as request_review at assisted
   automation” (§15.7 example).
3. Cross-open the artifacts named as outputs (§15.4) and confirm provenance
   (operation + parameters match the definition's node params). A decision
   without its artifact is an anecdote; with it, it's evidence (E.4).
4. For a failed run, open each node's state: the failed node carries the
   error, its policy (`abort/skip/retry_once/request_review`, §15.4) explains
   what happened next. **Debugging rule:** read node states first, console
   second (§16.1 — filter Source to workflows).

#### Tutorial W3 — Author your first workflow file (branching + outputs)

**Goal:** a saved, validated definition that runs a 2-branch pipeline:
enhanced image **and** edges from one shared trunk. Save by file (§15.5):
`<project>/workflows/definitions/<workflow_id>.json`, then **Refresh**.

```json
{
  "schema": "pecha.workflow/1",
  "workflow_id": "archive.branch",
  "name": "Archive branch",
  "version": "1.0.0",
  "description": "Shared grayscale+stretch trunk, then enhance and edges.",
  "facial_enabled": false,
  "nodes": [
    {"node_id": "gray", "operation_id": "color.grayscale",
     "params": {"standard": "rec709", "rounding": "half_up", "preserve_dtype": true},
     "inputs": ["source"], "failure_policy": "abort", "automation": "assisted"},
    {"node_id": "stretch", "operation_id": "enhance.stretch",
     "params": {"mode": "percentile", "low": 0.0, "high": 255.0,
                "low_percentile": 1.0, "high_percentile": 99.0, "preserve_dtype": true},
     "inputs": ["gray"], "failure_policy": "abort", "automation": "assisted"},
    {"node_id": "edges", "operation_id": "edge.sobel",
     "params": {"ksize": 3, "normalise": "per_pixel", "border": "reflect101",
                "magnitude": "l2", "direction": false},
     "inputs": ["stretch"], "failure_policy": "skip", "automation": "assisted"},
    {"node_id": "metrics", "operation_id": "quality.metrics",
     "params": {"include_luminance": true},
     "inputs": ["stretch"], "failure_policy": "skip", "automation": "assisted"}
  ],
  "outputs": [
    {"name": "enhanced", "node_id": "stretch", "artifact": "primary"},
    {"name": "edges", "node_id": "edges", "artifact": "primary"},
    {"name": "metrics", "node_id": "metrics", "artifact": "primary"}
  ],
  "review_points": []
}
```

**Read the design, not just the JSON:** `stretch` fans out to *two* children
(`edges`, `metrics`) — branching is expressed by several nodes naming the
same input node, and multiple **outputs** collect the branches (Pattern 4,
§10.9). `edges`/`metrics` are `skip`-on-failure because the enhanced image is
the deliverable; the trunk is `abort` because nothing downstream is
meaningful without it.

**Procedure:** save file → Workflows **Refresh** → select **Archive branch**
→ **Validate** (`Valid ✓`, flow `gray → stretch → edges`, `metrics`) → **Run**
on a scan → **Expected:** 3 outputs; Results holds enhanced/edges/metrics;
decision table still only records rows where a metric exists (§15.6) — a
two-branch run with no rule pack legitimately shows few/no decision rows.
**Save** from the panel persists the selected definition into this project
for handover (§15.3).

#### Tutorial W4 — Quality gate with a rule pack

**Goal:** every run records an auditable accept/recommend decision from
`sharpness` (and/or `quality_floor` metadata, §15.6). Start from the complete
§15.5 example (`quality.denoise`) — it already wires `denoise → metrics +
stretch`, outputs `enhanced`+`metrics`, and a rule:
`sharp-low: sharpness lt 100 → request_review`.

1. **Validate** it. **Expected:** `Valid ✓`. (If you edit the rule, keep the
   pack valid: operators in `lt/le/gt/ge/eq/ne`, outcomes in
   `apply/skip/recommend/request_review/reject`, no ambiguous overlaps —
   §15.5 checks; `automatic` needs calibrated+MRB-approved, §15.6.)
2. **Run on a sharp photo** (sharpness ≥100): decision `apply`.
   **Run on a soft photo** (<100): decision `request_review` with the rule's
   reason verbatim in the table — *the run completes*; the rule recommends.
3. **Explain the limit honestly in your report:** a decision-log
   `request_review` ≠ a pausing review point. Gate-and-pause is W5.
4. Tune the threshold from *your* corpus: export several `quality.metrics`
   CSVs (Q1), look at the sharpness distribution, then set the threshold
   between your good and bad clusters — not at a round-number guess.

#### Tutorial W5 — Human checkpoint: required review point

**Goal:** the run *pauses* before the consequential step; a human inspects
the intermediate artifact, then resumes. From W4's definition, change the
review point to:

```json
"review_points": [
  {"node_id": "stretch", "required": true, "note": "Confirm clipping fractions before release."}
]
```

1. **Validate → Run** on any image. **Expected:** status `NEEDS_REVIEW` with
   “Review required before …” — the pause happens *before* the gated node
   (`stretch`) executes. Upstream nodes are complete and their artifacts are
   inspectable in Results; the gated node's output does not exist yet.
2. **Inspect the upstream result:** open Results, view the pre-`stretch`
   artifact (e.g. the denoised image), and judge the input you are about to
   release into the consequential step — run `quality.metrics` on it if the
   gate is about input condition (clipping is judged on the stretched output
   *after* resume; see step 3's verification note).
3. Back in Workflows, select that run → **Approve review**.
   **Expected:** status message `Review approved — run …`; the run resumes
   from persisted node states to completion. Rejecting (service API) cancels
   the run; the desktop panel exposes approve-only (§15.4).

**Use required reviews for:** irreversible-feeling steps (batch release,
facial measurement export preparatory steps), first runs of a new definition,
and anything entering a client deliverable. Remove the requirement only after
the definition has proven itself on a representative sample.

#### Tutorial W6 — Failure policies: abort, skip, retry_once, request_review

**Goal:** a flaky optional node never kills a good pipeline — and a broken
trunk never produces silent garbage. Choose per node (§15.1 fields):

| Policy           | Behaviour on failure (§15.4)                                         | Use for                                                       |
| ---------------- | -------------------------------------------------------------------- | ------------------------------------------------------------- |
| `abort`          | Run fails immediately                                                | Trunk nodes everything depends on                             |
| `skip`           | Node marked skipped; dependents of it are skipped; siblings continue | Optional branches (W3's `edges`)                              |
| `retry_once`     | One retry, then fail                                                 | Transient resource contention only — not wrong-parameter bugs |
| `request_review` | Run pauses for review (`NEEDS_REVIEW`)                               | Suspicious-but-recoverable failures a human should judge      |

**Drill:** temporarily break a *copy* of W3 (rename an operation id to
`edge.nonexistent`) in a scratch project. Validate must refuse it before any
run (§15.5) — that's your first line of defence. Then break a *parameter*
(e.g. `sigma_x` out of range): validation refuses again. Only runtime-shaped
failures (oversized image for a guarded op) reach run time — set those nodes
to `skip` if optional. **Never** set a trunk node to `skip` to make a red
dashboard green.

#### Tutorial W7 — Debugging an invalid workflow (checklist)

Work top-down; each step is a validation rule in §15.5:

1. **Schema/id/version present?** `schema="pecha.workflow/1"`,
   `workflow_id`, `name`, `version` non-empty; node ids unique; no node id
   named `source`.
2. **Operations exist?** Every `operation_id` is in Appendix A (exact ids,
   e.g. `denoise.gaussian` not “Gaussian blur”).
3. **Parameters validate?** Names, types, ranges exactly as §9.4 (e.g.
   `kernel` odd 3–15; stretch percentile bounds ordered; `in_max>in_min`).
4. **Graph shape:** every `inputs` entry is `source` or an existing node id;
   no cycles (a node may not depend on itself, directly or transitively).
5. **References:** every output/review-point node id exists.
6. **Rule pack (if present):** legal operators/outcomes, no ambiguous
   overlaps, automation ceiling honest (`automatic` ⇒ calibrated + MRB).
7. Panel **Validate** prints problems as a list — fix in the file, **Refresh**,
   re-validate. Don't hand-edit `workflows/runs/` — runs are engine output.

#### Tutorial W8 — Facial measurement workflow (consented)

**Goal:** detection-agnostic measurement: land-marks in → measurement table
out, inside the consent boundary.

1. **Consent:** enable facial analysis for the project (§13.2). Set
   `"facial_enabled": true` in the definition — the workflow refuses to start
   without consent (§15.1). Leave it `false` for non-facial pipelines.
2. **Upstream geometry:** the workflow's image operations produce images; the
   `face.measure` node consumes a **Geometry** artifact (§9.4.8). In practice
   that geometry comes from a `face_landmarks` Studio run (§14.5) or the
   Facial panel's derived landmarks (§13.3) — your workflow measures what
   those produced; it does not invent landmarks with catalogue ops.
3. **Node:** `operation_id="face.measure"`, `params={"schema_id": "<matching>"}`
   (`pecha.lm5` for 5-point, `ibug68` for 68-point, `dense468` for 468-point —
   Appendix B/D.3). Wrong schema ⇒ point-count failure at run time (W6 drill:
   make this node `skip` only if measurement is genuinely optional).
4. **Run → outputs:** the measurement Table artifact (§12.2 sorts/displays
   it). Export CSV + keep `.NOTICE.txt` sidecar discipline (§12.4).
5. **Verify once by hand** (F1 step 3). Then delete exploratory facial data
   per §13.6 if the study protocol requires it — workflow runs/decisions
   remain as the audit record, facial records are removable on demand.

#### Tutorial W9 — From exploration to production (the lifecycle)

1. **Explore manually** (Patterns 1–2, §10.9) until parameters are evidence-
   based (T-C comparisons written down).
2. **Freeze** as a definition file (W3); **Validate**; run on a 3-image
   representative set (easy / typical / hard).
3. **Add the gate** (W4) calibrated from your corpus; **add the checkpoint**
   (W5) if the output leaves the building.
4. **Save** the definition in the project; hand over per E.4 (definition +
   run records + decisions). Future batches: select image → **Refresh** →
   **Validate** → **Run** → inspect decisions → export. Identical inputs hit
   the artifact cache (§10.4) — a fast, identical rerun is the system working,
   and the run record proves it.
5. **Version** consciously: changing a parameter or threshold = bump
   `version`, re-validate, re-run the 3-image set. Old run records still
   describe the old version — that immutability is the audit trail.

---

## 16. Activity Console and Tasks

### 16.1 Activity Console

The console reads the real JSON Lines log. Controls:

- **Min level** — DEBUG/INFO/WARNING/ERROR/CRITICAL.
- **Source filter** — logger name substring.
- **Search messages** — free text.
- **Pause auto-scroll** — keeps new records buffered without scrolling.
- **Table / Text** tabs — structured rows or monospaced stream.
- **Copy** — copy selection or all visible text.
- **Export…** — write filtered records as JSONL/text.
- **Clear visible** — clear the buffered view (log files remain).

Use it to diagnose model installs, decode warnings, cache reuse and workflow
node failures.

### 16.2 Tasks

The Tasks panel lists background jobs with kind, state, progress bar, message and
a per-row **Cancel** button. **Cancel task** cancels the selected row(s); with no
selection it cancels the most recent active task. **Clear finished** removes
completed rows. Import, analysis, export, processing, inference and ONNX install
all run here.

A watchdog detects stalls and reports them. A bounded thread pool and memory
admission control keep large jobs from exhausting the machine.

---

## 17. Export formats

| Export                         | Path                      | Format                                           |
| ------------------------------ | ------------------------- | ------------------------------------------------ |
| Analysis                       | `Ctrl+E`                  | CSV (`pecha` columns) or JSON (`pecha.export/1`) |
| Artifact image/field           | Results → Export          | TIFF, deflate, photometric RGB/minisblack        |
| Artifact mask                  | Results → Export          | PNG/TIFF label image, or NPZ                     |
| Artifact table                 | Results → Export          | CSV                                              |
| Artifact geometry/model output | Results → Export          | JSON                                             |
| Matrix page                    | Matrix → Export page CSV  | CSV + `.meta.json`                               |
| Facial landmarks               | Facial → Export landmarks | JSON + PR-12 notice                              |
| Facial artifact                | Results → Export          | Format by type + confirmation + `.NOTICE.txt`    |

Export destinations are recorded in the project export index. Analysis exports
default to `exports/`. Numbers are locale-independent; `NaN`, `Inf` and `-Inf`
have explicit spellings; CSV is RFC 4180 with CRLF and formula neutralisation.

---

## 18. Data safety and privacy

- Source images are **never modified**. Copy mode duplicates into the project;
  link mode reads in place.
- Project-owned copies removed from the project go to `.pecha/trash` and are
  deleted at the next successful save. Linked originals are never touched.
- Manifests are written atomically; the previous manifest is kept as `.bak`.
- Autosave journals support crash recovery.
- A lock prevents two writers.
- Missing/modified linked sources are reported at open and in the Library status.
- Facial analysis is opt-in and local-only; geometry is non-identifying,
  and biometric recognition (§13.5.3) exists only behind consent + the
  encrypted gallery. Attribute inference and tracking remain refused.
- No network access and no telemetry at runtime. ONNX Runtime installation is
  the one explicit network action, initiated by the user.
- Logs live in the XDG state directory; settings live in
  `~/.config/OSINET/Pecha.conf`. `Help → Open Log Folder` opens the log directory.

---

## 19. Troubleshooting

| Symptom                                        | Cause and fix                                                                                                                                             |
| ---------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **“ONNX Runtime is not installed”**            | Use **Install ONNX Runtime…**, run `./setup-env.sh`, or `pip install -e '.[ml]'`. Restart if the import is not visible.                                   |
| **“Got invalid dimensions … Expected …”**      | The model has fixed input dimensions. They are probed from the `.onnx` file at import and run time; re-import the model if the card has stale dimensions. |
| **“This model expects NHWC input”**            | The model is channels-last; Pecha feeds NCHW. Use a layout adapter/export with NCHW.                                                                      |
| **“Unexpected detection output shape”**        | Only combined `(N,≥5)` boxes or separate `(N,4)` boxes + `(N,1                                                                                            |
| **Score/box count mismatch**                   | The exporter’s heads disagree; use a model whose boxes and scores align, or add an adapter.                                                               |
| **No faces detected**                          | Automatic Haar detection needs the OpenCV extra (installed by default via `setup-env.sh`; `PECHA_SKIP_OPENCV=1` opts out). If missing, Detect faces now errors with install instructions and the Facial panel shows a warning note — it no longer silently reports 0 faces. |
| **Facial panel says disabled**                 | Facial analysis is opt-in per project; accept the consent dialog or click Enable.                                                                         |
| **`face.measure` refuses in Tools**            | It needs Geometry input, not the source image. Select a landmark artifact in Results → Apply, or use a workflow.                                          |
| **`face.measure` point-count error**           | The operation’s `schema_id` does not match the geometry. Use `pecha.lm5`, `ibug68` or `dense468` as appropriate.                                          |
| **“Reused cached …”**                          | An identical operation/parameters/input already exists; this is expected. Change a parameter or input for a new result.                                   |
| **Analysis marked STALE**                      | The source checksum changed. Re-run analysis. Stale values are never silently reused.                                                                     |
| **Project opens with missing/modified assets** | Linked files moved or changed. Re-link by re-importing, or restore the referenced files.                                                                  |
| **Project already open / lock error**          | Another Pecha instance holds the lock. Close it, or recover from the journal if the previous session crashed.                                             |
| **Very slow NLM / CLAHE / Canny**              | These are whole-image or slow operations with MP limits. Downscale first, or crop to the region of interest.                                              |
| **Preview looks soft**                         | Previews are downscaled to ≤1024 px for interactivity; Apply uses full resolution.                                                                        |
| **Export says no results**                     | The chosen scope has no statistics/metadata/ROI records. Run Analysis or choose the correct scope.                                                        |
| **Text in the viewer is clipped**              | Use the Results detail pane for tables/geometry text; the viewer is intentionally visual.                                                                 |

**Logs and settings**

- Logs: `~/.local/state/pecha/logs/` (or `$XDG_STATE_HOME`).
- Settings: `~/.config/OSINET/Pecha.conf`.
- Models: `~/.local/share/OSINET/Pecha/models/` (or `$XDG_DATA_HOME`).

---

## 20. Glossary

| Term                     | Meaning                                                                   |
| ------------------------ | ------------------------------------------------------------------------- |
| **Artifact**             | Immutable derived output with provenance and content hash                 |
| **Backend**              | Execution engine for an operation (NumPy or OpenCV)                       |
| **Coordinate transform** | Affine mapping from artifact coordinates to source coordinates            |
| **Decision record**      | Why a workflow step was applied/skipped/recommended                       |
| **Field**                | Float numeric array, typically an edge/gradient result                    |
| **Geometry**             | Structured coordinates: face boxes or landmark points                     |
| **Half-open ROI**        | Rectangle including its top/left edge and excluding its bottom/right edge |
| **Label map**            | Integer mask whose values index the facial taxonomy                       |
| **Model card**           | Declarative metadata, licence and checksum for a model                    |
| **NMS**                  | Non-maximum suppression of overlapping detections                         |
| **Operation**            | Declarative image-processing spec                                         |
| **Review point**         | A workflow node that pauses for human approval                            |
| **Rule pack**            | Declarative metric thresholds and outcomes for decisions                  |
| **Stale**                | A result whose source checksum no longer matches                          |
| **Workflow run**         | Persisted execution of a workflow definition                              |

---

## Appendix A — Operation quick reference

| Id                  | Name                          | Input → Output          | Category  |
| ------------------- | ----------------------------- | ----------------------- | --------- |
| `geom.crop`         | Crop                          | Image → Image           | Geometry  |
| `geom.rotate90`     | Rotate 90° steps              | Image → Image           | Geometry  |
| `geom.rotate`       | Rotate (arbitrary)            | Image → Image           | Geometry  |
| `geom.resize`       | Resize                        | Image → Image           | Geometry  |
| `color.grayscale`   | Grayscale                     | Image → Image           | Colour    |
| `color.convert`     | Convert colour space          | Image → Image           | Colour    |
| `denoise.gaussian`  | Gaussian blur                 | Image → Image           | Denoise   |
| `denoise.median`    | Median filter                 | Image → Image           | Denoise   |
| `denoise.bilateral` | Bilateral filter              | Image → Image           | Denoise   |
| `denoise.nlm`       | Non-local means               | Image → Image           | Denoise   |
| `enhance.hist_eq`   | Histogram equalisation        | Image → Image           | Enhance   |
| `enhance.clahe`     | CLAHE                         | Image → Image           | Enhance   |
| `enhance.gamma`     | Gamma                         | Image → Image           | Enhance   |
| `enhance.stretch`   | Contrast stretch              | Image → Image           | Enhance   |
| `normalize.minmax`  | Min–max normalisation         | Image → Image (float32) | Normalize |
| `normalize.zscore`  | Z-score normalisation         | Image → Image (float32) | Normalize |
| `normalize.range`   | Intensity range normalisation | Image → Image (float32) | Normalize |
| `edge.sobel`        | Sobel                         | Image → Field           | Edge      |
| `edge.scharr`       | Scharr                        | Image → Field           | Edge      |
| `edge.prewitt`      | Prewitt                       | Image → Field           | Edge      |
| `edge.roberts`      | Roberts cross                 | Image → Field           | Edge      |
| `edge.laplacian`    | Laplacian                     | Image → Field           | Edge      |
| `edge.log`          | Laplacian of Gaussian         | Image → Field           | Edge      |
| `edge.canny`        | Canny edges                   | Image → Mask            | Edge      |
| `quality.metrics`   | Image quality metrics         | Image → Table           | Quality   |
| `face.extract`      | Extract face region           | Image → Image           | Facial    |
| `face.measure`      | Facial geometry measurements  | Geometry → Table        | Facial    |

---

## Appendix B — Facial measurements

All measurements are 2-D image-plane quantities. “Ratio” means unitless.

| Name                     | Unit  | Required canonical points         | Formula                                   |
| ------------------------ | ----- | --------------------------------- | ----------------------------------------- |
| **Interocular distance** | px    | eye_left, eye_right               | Euclidean distance between eye centres    |
| **Mouth width**          | px    | mouth_left, mouth_right           | Distance between mouth corners            |
| **Eye–nose distance**    | px    | eye_left, eye_right, nose_tip     | Nose tip to interocular midpoint          |
| **Nose–mouth distance**  | px    | nose_tip, mouth_left, mouth_right | Nose tip to mouth midpoint                |
| **Eye–mouth ratio**      | ratio | eyes, mouth corners               | Mouth width ÷ interocular distance        |
| **Eye–nose ratio**       | ratio | eyes, nose_tip                    | Eye–nose distance ÷ interocular distance  |
| **Nose–mouth ratio**     | ratio | nose_tip, eyes, mouth corners     | Nose–mouth distance ÷ eye–nose distance   |
| **Mouth asymmetry**      | ratio | nose_tip, mouth corners           |                                           |
| **Eye-height asymmetry** | ratio | eye_left, eye_right               |                                           |
| **Mouth angle**          | deg   | mouth_left, mouth_right           | `atan2(dy, dx)` of the mouth line, y down |

Canonical point mapping:

- `pecha.lm5` — direct: eyes, nose tip, mouth corners.
- `ibug68` — eyes are the mean of points 36–41 / 42–47; nose tip 30; mouth
  corners 48 and 54.
- `dense468` — eyes 33/263, nose 1, mouth corners 61/291.

#### Detailed region measurements (68/468-point schemas only)

Computed from the schema's own region points (§13.5.1); absent — never
fabricated — when a schema defines no recipe for the structure.

| Name | Unit | Schemas | Definition |
|---|---|---|---|
| `eye_left_width` / `eye_right_width` | px | ibug68, dense468 | Distance between the eye's corner points |
| `eye_width_asymmetry` | ratio | ibug68, dense468 | \|wL−wR\| ÷ interocular distance |
| `brow_left_length` / `brow_right_length` | px | ibug68, dense468 | Polyline length along the brow points |
| `brow_left_curvature` / `brow_right_curvature` | ratio | ibug68, dense468 | Max interior deviation from the brow chord ÷ chord length |
| `brow_eye_distance_left/right` | px | ibug68, dense468 | Brow centroid to eye centroid |
| `nose_bridge_length` | px | ibug68, dense468 | Polyline length along the bridge points to the tip |
| `nose_width` / `nose_width_ratio` | px / ratio | ibug68 | Nostril-corner (31–35) distance; ratio ÷ interocular |
| `upper_lip_height` / `lower_lip_height` | px | ibug68, dense468 | Outer-mid to inner-mid lip boundary distance |
| `mouth_opening_height` | px | ibug68, dense468 | Inner upper-mid to inner lower-mid distance |
| `jawline_length` | px | ibug68 | Polyline length along jaw points 0–16 |
| `face_width` | px | ibug68 (max jaw spread), dense468 (cheek points) | Widest jaw/cheek distance |
| `face_height_brow_chin` | px | ibug68, dense468 | Brow midpoint to chin point |
| `face_width_height_ratio` | ratio | ibug68, dense468 | Face width ÷ brow-to-chin height |
| `mouth_to_face_width_ratio` | ratio | ibug68, dense468 | Mouth width ÷ face width |

---

## Appendix C — Artifact file formats

| Artifact type | Default export | Internal storage                         |
| ------------- | -------------- | ---------------------------------------- |
| Image         | `.tif`         | Content-addressed array (TIFF at export) |
| Field         | `.tif`         | float32 array                            |
| Mask          | `.png`         | uint8/uint16 label array + legend        |
| Geometry      | `.json`        | JSON payload (faces/points/schema)       |
| Table         | `.csv`         | Row list                                 |
| Model output  | `.json`        | Structured payload                       |

Default filenames use a sanitised label plus the artifact token, with suffixes
`.tif`, `.png`, `.csv` and `.json` as above. A facial export also writes a
`.NOTICE.txt` sidecar naming the artifact and the prohibited-use notice.

---

## Appendix D — Worked sample outputs

Use these samples to verify your own exports byte-for-byte in structure
(values will differ with your images; columns, keys and spellings must not).

### D.1 Analysis CSV (first rows, abbreviated)

```csv
record_type,image_id,filename,sha256,roi_id,roi_name,channel,metric,value,bin_start,bin_end,method,method_version,timestamp_utc,app_version,numpy_version,pillow_version,python_version,parameters
statistics,asset_000001,street.jpg,9f2c…(64 hex)…,luminance,mean,118.41,,,pecha.statistics,1.0.0,2026-01-01T00:00:00Z,1.0.0,2.x,11.x,3.1x,"{...}"
statistics,asset_000001,street.jpg,9f2c…,…,channel_0,mean,121.07,,,…
histogram,asset_000001,street.jpg,9f2c…,…,channel_0,count,4120,128,129,pecha.histogram,1.0.0,…,…,…,…,…,
roi_statistics,asset_000001,street.jpg,9f2c…,roi_000001,subject,luminance,mean,96.2,,,…
```

**Checks:** CRLF line endings; a filename beginning with `=` is exported as
`'=…` (formula neutralisation, §8.2); `NaN`/`Inf`/`-Inf` are spelled literally;
`sha256` is the full 64-hex digest of the source file.

### D.2 Detection geometry JSON (`face_detection` artifact)

```json
{
  "faces": [
    {"box": [412.0, 180.0, 240.0, 300.0], "score": 0.99}
  ]
}
```

**Checks:** `box` is `[x, y, width, height]` in **original-image pixels**
even when the model consumed 640×480; scores lie in [0,1] and (for separate-
head models) have already passed the 0.7 threshold + NMS (§14.5).

### D.3 Landmark geometry JSON (`face_landmarks` artifact)

```json
{"schema_id": "pecha.lm5", "points": [[470.0, 300.0], [590.0, 298.0], [530.0, 360.0], [500.0, 410.0], [560.0, 409.0]]}
```

**Checks:** exactly 5 points for `pecha.lm5` (68 for `ibug68`, 468 for
`dense468`); every coordinate finite; `face.measure` with the matching
`schema_id` reproduces Appendix B values from these points.

### D.4 Quality table CSV (artifact export)

```csv
metric,value,unit,channel
noise_sigma,2.14,intensity,luminance
sharpness,1240.5,variance,luminance
contrast,41.2,stddev,luminance
clipping_low_fraction,0.002,fraction,luminance
clipping_high_fraction,0.001,fraction,luminance
exposure_mean,0.44,range_fraction,luminance
dynamic_range,198.0,intensity,luminance
channel_mean,121.07,intensity,channel_0
```

**Checks:** `sharpness` is the workflow-rule metric name (§15.6); fractions
lie in [0,1]; a clipped fraction of 0.041 means 4.1% of pixels sit at the
range limit — decide *before* enhancing whether that loss matters.

### D.5 Matrix page sidecar (`matrix_page.csv.meta.json`)

```json
{"shape": [1200, 1600, 3], "dtype": "uint8", "origin": [100, 200], "channel": "All", "convention": "pecha.corner.v1"}
```

**Checks:** `origin` matches the X/Y you set (after clamping, §11); CSV row
labels start at that Y and column labels at that X.

---

## Appendix E — Operator checklists

### E.1 Before processing a batch

- [ ] Project created with the correct storage mode (Copy = portable archive;
  
      Link = evidence stays in place)
- [ ] Import report read: imported / skipped / failed counts explained
- [ ] One image inspected end-to-end (Overview → Stats → Histogram → Matrix)
- [ ] `quality.metrics` run on a representative image; parameters chosen from
  
      evidence, not habit
- [ ] For facial work: consent enabled **for this project** and reviewed
- [ ] For models: card admitted; checksum verified; input size auto-probed
- [ ] For workflows: **Validate** shows `Valid ✓`; failure policies reviewed

### E.2 Before exporting a deliverable

- [ ] Scope correct (Current / Selected / All) — the #1 silent error (§8.1)
- [ ] At least one content type ticked; destination folder exists
- [ ] Derived artifact provenance read: operation, parameters, saturation
- [ ] Facial export: confirmation seen; `.NOTICE.txt` sidecar present
- [ ] Spot-check the export: open the CSV/JSON/TIFF and confirm a value
  
      against the on-screen record (§2, Appendix D)

### E.3 Before deleting anything

- [ ] Understand the blast radius: artifact (dependants go stale, §10.4),
  
      asset (project copy → trash, deleted at next successful save; linked
      original untouched, §5.4), face (cascade + verification, §13.6),
      facial-all (project-wide, §13.6)
- [ ] Confirm the selection is really the item named in the dialog
- [ ] After deletion, verify: Results list / face list / “clean ✓”

### E.4 Reproducibility handover (give this to whoever audits you)

1. Project folder (manifest + `.bak` + journals).
2. Analysis CSV/JSON (§8) with checksums and library versions.
3. For each derived artifact: provenance block (§12.2) — operation, version,
   backend, canonical parameters, input hash, output hash.
4. For each model run: model id + checksum, image checksum, input size,
   colour order, mean/scale, timings (§14.5).
5. For each workflow run: `run.json` + `decisions.json` + `reviews.json`
   (§15.4) — including *why* each step was applied/recommended.

---

## Appendix F — Frequently asked questions

**Q: I edited a parameter and the preview didn’t change. Is it broken?**
Preview edits debounce 150 ms and run on a ≤1024 px copy (§9.3). Check that
the operation can preview at all (tables/geometry cannot), that the error
label under the form is empty, and give the debounce a beat. If Apply also
does nothing, read the Tasks panel — a queued job is not a hung job.

**Q: Why does Apply say “reused cached result”?**
The exact operation + version + backend + parameters + input hash already
exists (§10.4). Change any parameter (even one slider step) or apply to a
different input to force a new artifact.

**Q: My image is 16-bit/float — why did the preview look washed out?**
Previews are windowed for display; Apply and TIFF export keep full precision.
Judge exposure from Stats/`exposure_mean`, not from the preview thumbnail.

**Q: Can Pecha recognise who someone is, or estimate age/emotion?**
No — by design (§13.1). The closed taxonomy (detection, landmarks, parsing)
has no task slot for those questions, and the typed adapters refuse them.
This is a hard product boundary, not a missing menu.

**Q: The model worked in another tool but fails here. Why?**
Pecha feeds NCHW, decodes only the documented head shapes, and refuses
NHWC/graph-surgery/custom-NMS models with a diagnostic (§14.5–§14.6).
Re-export to NCHW with boxes+scores (or points, or 13-class logits) and it
will run through the typed adapter.

**Q: Where do my models live, and can a project carry its own weights?**
Weights live once, globally, under `~/.local/share/OSINET/Pecha/models/`
(cards + weights, checksum-verified) — never inside a project (§14.4).
Projects record model *references* (id + checksum) in inference runs.

**Q: I closed the app mid-job — is my project corrupt?**
No. Autosave journals + atomic manifest writes + `.bak` recovery (§5.5)
are built for exactly this. Reopen the project and accept **Recover** if
offered; discard only if you prefer the last saved state.

**Q: What is the difference between Analysis (`F5`) and Tools?**
Analysis *measures the source* (statistics, histograms, ROI tables — stored
records, exportable). Tools *derive new artifacts* (images, fields, masks,
tables) with lineage. A stretched image does not rewrite your Stats;
re-run Analysis on the source, or measure the artifact as its own asset of
record via Results (§2.6).

**Q: Two users, one project folder — what happens?**
A lock prevents two simultaneous writers (§2.1, §18). Share the folder by
copying it, or work sequentially; never edit the same project from two
live instances.

**Q: How do I prove a result months later?**
Appendix E.4 is the handover recipe: manifest, checksummed exports,
provenance blocks, inference-run records and workflow decision logs are
designed to be re-verified without this machine.
