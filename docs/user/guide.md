# পেঁচা user guide

## First steps

1. **Create a project** (`Ctrl+N`). Choose a parent folder, a project name and a
   default storage mode. *Copy* stores a project-owned copy of every imported
   image; *link* reads the original in place.
2. **Import images** (`Ctrl+I`) or drop files/folders onto the window. Supported
   formats include PNG (8-/16-bit), JPEG, TIFF (including 16-bit and float),
   BMP and WebP. Subfolders are optional.
3. Select an image in the Image Library. The viewer, Overview, Metadata,
   Statistics, Histogram and ROI panels update together.
4. **Run analysis** (`F5`) for the current image, the selection, or all images.
5. **Draw ROIs** (`R`, then drag) and edit their names or geometry in the ROI
   tab. Measurements appear automatically.
6. **Export** (`Ctrl+E`) as CSV or JSON, choosing scope, content and destination.

## Layout

- **Top toolbar**: New/Open/Save/Import, Run Analysis, ROI Mode, Fit/Actual,
  layout presets, and navigation (Projects, Image Library, Analysis, Tasks,
  Settings, About).
- **Library** dock: thumbnail grid with filename, format, dimensions, status and
  a filter/sort bar. Context menu offers import, remove and clear.
- **Viewer**: zoom with the wheel, pan by dragging, fit (`Ctrl+0`), actual size
  (`Ctrl+1`). A pixel grid appears at high zoom. Click to pin a pixel readout.
- **Information** dock: Overview, Metadata, Statistics, Histograms, ROIs, and
  the pixel inspector.
- **Activity Console / Tasks** docks: real log records and background jobs with
  progress and cancellation.
- **Status bar**: pointer coordinates, zoom percentage, active task count and
  unsaved-change indicator.

The window layout is remembered per user; `View → Reset Layout` restores the
default. `Ctrl+,` opens Preferences.

### Workspace presets

The toolbar **layout** drop-down, `View → Layouts`, and `Alt+1`…`Alt+7` switch
between ready-made workspaces (General Analysis, Image Processing, Facial
Analysis, ML/DL Studio, Matrix Inspection, Workflow Management, Results Review).
Every dock remains resizable; presets only change which panels are shown.

## Facial analysis (opt-in)

Facial features are disabled by default. Enabling them is per project and
records local consent; processing never leaves the machine. Detection,
landmarks, measurements and masking are available, plus opt-in biometric
recognition (enrol/verify/identify) into a passphrase-encrypted gallery —
see docs/biometric-recognition.md. Attribute inference is refused by design. **Delete facial data** in the
Facial panel removes derived artifacts for the project.

## ML/DL Studio (ONNX)

The Studio reports whether ONNX Runtime is installed. If it is missing, click
**Install ONNX Runtime…** once (network required) or run
`.venv/bin/pip install -e '.[ml]'`; no restart is normally needed.

**Import model…** opens a single form with defaults already filled in: the
model ID is derived from the filename (made unique), the name from the file
stem, the task is `face_detection`, and the licence is remembered from your
last import. Pick the `.onnx` file, adjust anything you need, and click
*Import*. Fixed input dimensions declared inside the `.onnx` file are detected
automatically, so fixed-size models run without manual card editing.
Selecting an admitted model preloads its session in the background; *Run
inference* then starts immediately. Licences are still gated: approve the
licence record and the SHA-256 checksum is verified before use.

## Workflows

Workflows chain operations and facial models over selections or batches. They
validate inputs before running, surface per-item decisions in a table, and keep
runs and reviews attached to the project.

## Troubleshooting (continued)

- **“ONNX Runtime is not installed”** — use the Studio's install button, or
  re-run `./setup-env.sh` (it repairs an existing environment and installs the
  `ml` extra; `PECHA_SKIP_ONNX=1` opts out).
- **“Got invalid dimensions … Expected …”** — the model has fixed input
  dimensions. Pecha reads them from the `.onnx` file at import and at run time;
  if you see this, re-import the model so its card records the correct size.
- **“This model expects NHWC input”** — the model uses a channels-last layout
  that Pecha does not feed directly; it needs a layout adapter.
- **“Unexpected detection output shape”** — Pecha decodes combined
  `(N, 5+)` boxes and the common separate `(N, 4)` boxes + `(N, 2)` scores
  layout (e.g. UltraFace / version-RFB-640, with score thresholding and NMS).
  Other model families need a typed output adapter.

## Data safety

- Source images are never modified. Imported copies can be removed from the
  project (they go to the project trash and are deleted at the next successful
  save); linked sources are never touched.
- The project manifest is written atomically and the previous version is kept
  as `.bak`. Autosave journals allow recovery after a crash.
- A project lock prevents two writers. A second instance reports that the
  project is already open.
- If copied files are missing or linked files changed, the project opens with a
  warning and per-image status indicators.

## Analysis conventions

See [`numerical-conventions.md`](../numerical-conventions.md) or press `F1` in
the application. In short: stored-pixel coordinates with a top-left origin,
half-open ROIs, exact integer statistics, float64 for float images, population
standard deviation, explicit NaN/Inf counts, native-precision histograms.

## Export schema

- CSV: RFC 4180, CRLF, UTF-8, one measurement per row. Formula-like text is
  neutralised.
- JSON: `{"schema": "pecha.export/1", "application": …, "generated_at": …,
  "scope": …, "records": […]}` with provenance, methods, parameters and library
  versions.

## Troubleshooting

Logs live in `~/.local/state/pecha/logs/` (or `$XDG_STATE_HOME`). Use
`Help → Open Log Folder` to open the directory. Settings live in
`~/.config/OSINET/Pecha.conf`. If a project will not open, check the lock file
and the `.bak` manifest; `Help → Recover Previous Session…` exposes available
autosave journals.
