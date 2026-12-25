# পেঁচা (Pecha)

Pecha is a non-destructive, project-based image inspection application for
OSINT and scientific workflows. It imports images at their source precision,
shows exact integer and float64 statistics, offers pixel and region-of-interest
inspection, and exports provenance-rich CSV and JSON — without ever modifying a
source file.

The implementation follows the architecture in
[`PCH-SRS-001`](Pecha%20(পেঁচা)%20—%20Refined%20Project%20Plan%20and%20Architecture%20Specification%20(PCH-SRS-001).md):
a Qt-free domain and application layer, filesystem adapters, and a PySide6 /
PyQt6 presentation layer behind a small import shim.

> **Name.** The product name is পেঁচা. The ASCII executable, package and file
> extensions are `pecha` / `.pechaproj` so that shells, menus and scripts remain
> straightforward.

## Features

- **Projects** — a self-contained folder with an atomically written, JSON
  Schema-validated manifest, copied or linked assets, thumbnails, analysis
  results and exports.
- **Safe by construction** — source images are opened read-only; never written,
  moved or deleted. A project lock prevents two writers, autosave journals
  allow crash recovery, and saves keep the previous manifest as `.bak`.
- **Exact numbers** — integer statistics use exact integer accumulation; float
  images use float64. Population standard deviation (`ddof = 0`), explicit
  NaN/±Inf counts, Rec. 709 luminance.
- **Native histograms** — 256 bins for 8-bit, 65,536 bins for 16-bit, 1,024
  bins for float images, with log view and per-channel toggles.
- **Viewer** — zoom/pan, pixel grid, memory-bounded decoded-array cache, pixel
  readout/pinning, and movable/resizable half-open ROIs.
- **Background work** — a single bounded, prioritised `QThreadPool` with
  cancellation, progress, memory admission control and an event-loop watchdog.
- **Export** — RFC 4180 CSV and `pecha.export/1` JSON with method, parameters,
  source checksum, application/library versions and timestamps. Spreadsheet
  formula injection is neutralised.
- **Activity console** — live, filterable, pausable view of the real JSON Lines
  log, with export and task cancellation.
- **Phase 2 image processing (PCH-SRS-002)** — non-destructive Tools panel with
  a 27-operation catalogue (geometry, colour, denoise, enhancement,
  normalisation, edges, quality metrics), schema-generated parameter forms,
  preview/apply, typed derived artifacts (TIFF/NPZ/JSON), an immutable
  content-addressed processing graph with revisions and caching, a virtualised
  matrix inspector, and tiled execution (halo/two-pass). NumPy is the reference
  backend; OpenCV headless (`pip install -e '.[opencv]'`) is an optional
  accelerator.
- **Phase 2 facial analysis (opt-in, local-only)** — Haar/manual detection,
  multi-face records, landmark schemas (lm5/ibug68/dense468), landmark-derived
  component masks, 2D geometry measurements, manual correction, and a tested
  deletion cascade (§8.3).
- **Biometric recognition (opt-in, encrypted local gallery)** — ArcFace-style
  `face_embedding` models (NHWC/NCHW 112×112 → 512-d; download one
  yourself — see [`Models/README.md`](Models/README.md)) enrol templates into a passphrase-encrypted project gallery
  (AES-256-GCM; vectors never enter the manifest or artifacts), then 1:1
  verification and 1:N identification by cosine similarity. Attribute
  inference and tracking remain refused. See
  [`docs/biometric-recognition.md`](docs/biometric-recognition.md) — including
  the important calibration/quality caveats before trusting any score.
- **Web Search (opt-in)** — a panel that runs a bundled local search-engine
  sidecar and re-ranks image results with Pecha's own embeddings: ArcFace
  faces against a probe photo, or CLIP-style general-image/text embeddings,
  indexed with FAISS (`pip install -e '.[vector]'`). Optional signed-in
  platform sessions use a persistent headed Chromium profile you sign into
  yourself (no credentials stored). Off by default; queries go to the public
  engines you select. See [`docs/web-vector-search.md`](docs/web-vector-search.md).
- **Phase 2 ML/DL Studio & workflows** — ONNX-only model registry with cards,
  licence gates and checksums (`pip install -e '.[ml]'`), typed inference
  adapters, and DAG workflows with decision logs, review checkpoints and runs.

## Requirements

- Python ≥ 3.11 (developed and tested on 3.14)
- Qt 6 through **PySide6** (preferred) or **PyQt6** (fallback)
- NumPy, Pillow, jsonschema, tifffile, pypng

No network access and no telemetry are used at runtime.

## Quick start

Works on any mainstream Linux distribution (Debian/Ubuntu, Fedora/RHEL,
Arch, openSUSE; x86_64/aarch64, Python ≥ 3.11) — see
[`docs/install.md`](docs/install.md) for per-distro notes, headless use, and
troubleshooting. Easiest — one command sets everything up and installs
launchers (app-grid entry, Desktop icon, and a `pecha` terminal command):

```bash
./install-launcher.sh
```

Then launch **Pecha** from your app launcher, the Desktop icon, or by typing
`pecha`. Without the integration, `./launch-pecha.sh` (first run creates the
`.venv` automatically; later runs are instant). The splash stays up ≥ 3 s by
default — click it to skip, or use `--splash-ms=0` / `PECHA_SPLASH_MS=0`.

Manual setup:

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -e '.[qt]'      # installs the pecha package and GUI entry point
pecha
```

In this checkout, without installation:

```bash
cd src
PYTHONPATH=. python3 -m pecha
```

The repository root also contains a pre-existing OSINT CLI named `pecha_cli.py`.
Running `python3 pecha_cli.py` uses that CLI. (It was renamed from `pecha.py`
because a `pecha.py` module at the repository root shadowed the `pecha`
package whenever the root was on `sys.path`.)

Open a project directly from the shell:

```bash
pecha /path/to/MyProject.pechaproj
```

## Testing

The suite runs headless with the Qt `offscreen` platform:

```bash
pip install -e '.[tests]'
QT_QPA_PLATFORM=offscreen python3 -m pytest
```

Coverage includes exact statistics/histogram oracles, ROI geometry, project
round-trips, locking and journal recovery, real PNG/16-bit import, analysis and
export, and GUI action/undo smoke tests. Test logs and settings are redirected
to a temporary XDG root.

See [`docs/user/guide.md`](docs/user/guide.md) for the user guide,
[`docs/numerical-conventions.md`](docs/numerical-conventions.md) for the
normative numerical rules,
[`docs/format/project-format.md`](docs/format/project-format.md) for the
manifest format, and
[`docs/architecture/overview.md`](docs/architecture/overview.md) for the
architecture and the status of each ADR.

## Packaging

- Desktop entry: `packaging/pecha.desktop`
- MIME association: `packaging/pecha-mime.xml`
- Icon: `src/pecha/presentation/resources/pecha.svg`
- Entry point: `pecha = pecha.app:main`

Install the desktop files under `$XDG_DATA_HOME` (or `/usr/local/share`) as
described in [`docs/install.md`](docs/install.md).

## Licensing note (must be resolved before distribution)

The project plan leaves the Qt binding decision open (D-01). The shim prefers
**PySide6** (LGPLv3, compatible with a proprietary application when dynamically
linked and relinkable) and falls back to **PyQt6** (GPLv3 or a commercial Riverbank
licence). Distributing a proprietary build that uses PyQt6 requires a commercial
PyQt licence; otherwise the build must comply with the GPL or switch to
PySide6. PySide6 is therefore the intended distribution binding. NumPy,
Pillow, tifffile and pypng use BSD-style licences; jsonschema uses MIT.
See `THIRD_PARTY_NOTICES.md` for the current inventory.

## Scope

The current v1.0 target guarantees up to **100 MP per image** and up to
**2,000 assets per project** (decision D-03). Very large pyramids, network
filesystems with unreliable `flock`, and multi-user editing are out of scope.
