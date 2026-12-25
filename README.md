<p align="center">
  <img src="docs/assets/pecha-hero.svg" alt="পেঁচা (Pecha) — See every pixel. Prove every number. — it watches in the dark" width="100%">
</p>

<p align="center">
  <a href="https://github.com/arashi-00/Pecha"><img alt="Version" src="https://img.shields.io/badge/version-2.0.0-dc2626?style=for-the-badge"></a>
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-proprietary%20source--visible-111111?style=for-the-badge"></a>
  <img alt="Python" src="https://img.shields.io/badge/Python-%E2%89%A5%203.11-b91c1c?style=for-the-badge">
  <img alt="Platform" src="https://img.shields.io/badge/platform-Linux%20x86_64%20%7C%20aarch64-450a0a?style=for-the-badge">
  <img alt="Telemetry" src="https://img.shields.io/badge/telemetry-none-262626?style=for-the-badge">
</p>

<p align="center">
  <b>Non-destructive image inspection for OSINT &amp; scientific workflows</b><br>
  Exact statistics · ROI inspection · local face &amp; image embeddings · opt-in web search<br>
  <i>Your source files are never modified. No network, no telemetry — unless you enable Web Search yourself.</i>
</p>

---

## 📖 Contents

- [What is Pecha?](#-what-is-pecha)
- [Who it is for](#-who-it-is-for) · [Who should not use it](#-who-should-not-use-it)
- [Features](#-features)
- [Install](#-install) · [Use](#-use-it) · [Uninstall](#-uninstall)
- [Compatibility](#-compatibility--supported-systems)
- [Models you can load](#-models-you-can-load-vector-embeddings--vision)
- [Troubleshooting](#-troubleshooting)
- [Development](#-development) · [Licensing](#-licensing)

---

## 🔍 What is Pecha?

Pecha (পেঁচা, "owl") is a **project-based, non-destructive image
inspection application**. You import images into a self-contained
project folder; Pecha copies or links them, records them in a
schema-validated manifest, and lets you measure, visualize and export
them at their **source precision** (8-bit, 16-bit, float) — with exact
integer / float64 statistics — **without ever writing to, moving, or
deleting a source file**.

On top of that core, Pecha layers local, opt-in intelligence:

- **Image processing** — a 27-operation non-destructive toolbox with a
  preview/content-addressed processing graph.
- **Facial analysis & biometrics** — detection, landmarks, measurements,
  and an encrypted local gallery for 1:1 / 1:N face matching (ArcFace).
- **Web Search** — a bundled local search-engine sidecar whose results
  Pecha re-ranks with its own embeddings (faces or whole images, FAISS).
- **ML/DL Studio & workflows** — an ONNX-only model registry with
  licence gates and checksums, typed inference, and DAG workflows.

Architecture: a Qt-free domain/application core, filesystem adapters,
and a PySide6 (preferred) / PyQt6 (fallback) presentation layer — see
[`PCH-SRS-001`](Pecha%20(%E0%A6%AA%E0%A7%87%E0%A6%81%E0%A6%9A%E0%A6%BE)%20%E2%80%94%20Refined%20Project%20Plan%20and%20Architecture%20Specification%20(PCH-SRS-001).md)
and [`docs/architecture/overview.md`](docs/architecture/overview.md).

> **Name.** The product name is পেঁচা. ASCII executable, package and
> file extension are `pecha` / `.pechaproj` so shells, menus and
> scripts stay straightforward.

## 👥 Who it is for

- **OSINT investigators & journalists** verifying imagery pixel-by-pixel
  (exact stats, histograms, checksums, provenance-rich exports).
- **Forensic / lab analysts** who must show their numbers: integer-exact
  statistics, float64 math, explicit NaN/Inf accounting, reproducible
  processing graphs.
- **Researchers** studying images scientifically (16-bit, float, TIFF)
  with non-destructive, revisable operations.
- **Privacy-conscious users**: everything is local; the encrypted face
  gallery never leaves the project; biometrics are opt-in per project.

## ⛔ Who should not use it

- **Anyone identifying private individuals without a lawful basis.**
  Face matching is a tool for material you are authorized to work with;
  scores are *uncalibrated leads*, never proof of identity.
- **Surveillance or tracking use.** Attribute inference (age, sex,
  ethnicity, emotion…) and tracking are deliberately impossible in
  Pecha's taxonomies.
- **Platform-scraping at scale.** Web Search is for human-supervised,
  rate-limited looking — not bulk harvesting; signed-in sessions are
  your own accounts, used under each platform's terms.
- **Windows / macOS users** (Linux only — see Compatibility), anyone
  needing multi-user editing, >100 MP images, or >2,000 assets/project.

## ✨ Features

- **Projects** — self-contained folder, atomically written JSON
  Schema-validated manifest, copied/linked assets, thumbnails, exports.
- **Safe by construction** — read-only sources, project lock, autosave
  journals, `.bak` manifests.
- **Exact numbers** — integer-exact accumulation, float64, *population*
  standard deviation (`ddof = 0`), NaN/±Inf counts, Rec. 709 luminance.
- **Native histograms** — 256 / 65,536 / 1,024 bins for 8-bit / 16-bit /
  float, log view, per-channel toggles.
- **Viewer** — zoom/pan, pixel grid, memory-bounded decode cache,
  pixel readout/pinning, movable half-open ROIs.
- **Background work** — single bounded, prioritised `QThreadPool` with
  cancellation, progress and memory admission control.
- **Export** — CSV (RFC 4180) and `pecha.export/1` JSON with method,
  parameters, checksums, versions, timestamps; formula injection
  neutralised.
- **Activity console** — live, filterable, pausable JSON-Lines log.
- **Image processing (Phase 2)** — 27 operations (geometry, colour,
  denoise, enhancement, normalisation, edges, quality metrics),
  schema-generated forms, preview/apply, typed TIFF/NPZ/JSON artifacts,
  immutable processing graph with revisions/caching, matrix inspector,
  tiled execution. NumPy reference; OpenCV headless optional.
- **Facial analysis (opt-in, local)** — detection (YuNet bundled-model
  download / Haar / manual), landmarks (lm5/ibug68/dense468), masks,
  geometry measurements, manual correction, tested deletion cascade.
- **Biometric recognition (opt-in, encrypted)** — ArcFace-style models
  enrol into a passphrase-encrypted gallery (AES-256-GCM; vectors never
  enter the manifest), then 1:1 verification and 1:N identification.
  Calibration caveats: [`docs/biometric-recognition.md`](docs/biometric-recognition.md).
- **Web Search (opt-in)** — bundled local sidecar (`openserp/`, see
  below); results re-ranked by ArcFace faces or CLIP-style embeddings
  over FAISS; optional signed-in platform sessions via a persistent
  headed Chromium profile *you* sign into (no credentials stored).
  [`docs/web-vector-search.md`](docs/web-vector-search.md)
- **ML/DL Studio & workflows** — ONNX registry with licence gates,
  checksums, typed adapters, DAG workflows with review checkpoints.

## 🚀 Install

**Requirements:** Linux · Python ≥ 3.11 · x86_64 or aarch64 · a Qt 6
binding (PySide6 preferred; PyQt6 fallback). Optional: Go ≥ 1.24 (builds
the Web Search sidecar), a Chromium/Chrome browser (Web Search + session
login), network access on first install only.

### Easiest — one command

```bash
./install-launcher.sh
```

Sets up the environment (system packages where supported), creates
`.venv`, installs `pecha`, builds the search sidecar if Go is present,
and adds launchers: app-grid entry, Desktop icon, and a `pecha`
terminal command. Then launch **Pecha** from your app launcher, the
Desktop icon, or by typing `pecha`.

### Manual

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -e '.[qt]'        # GUI (add extras as needed, see below)
pecha
```

| Extra | Adds |
|---|---|
| `.[qt]` | PySide6 GUI binding |
| `.[ml]` | ONNX Runtime (ML/DL Studio inference) |
| `.[opencv]` | OpenCV headless accelerator + Haar/YuNet detection |
| `.[vector]` | FAISS — fast ANN ranking for Web Search |
| `.[biometric]` | `cryptography` — encrypted face gallery |
| `.[tests]` | pytest + pytest-qt (development) |

Without installing, from a checkout:

```bash
./launch-pecha.sh                                    # auto-creates .venv
cd src && PYTHONPATH=. python3 -m pecha              # from source
```

Per-distro system packages, headless use and more:
[`docs/install.md`](docs/install.md).

## 🎛️ Use it

1. **Create/open a project** (`File → New/Open`, or `pecha MyProject.pechaproj`).
2. **Import images** — copied (default) or linked; sources are never touched.
3. **Inspect** — viewer, pixel readout, ROIs, statistics, histograms.
4. **Process** (optional) — Tools panel previews; Apply records the
   operation in the immutable processing graph.
5. **Faces** (optional, needs consent + an admitted model) — Facial
   panel detects/corrects faces; enrol into the encrypted gallery to
   verify/identify.
6. **Web Search** (optional, enable in Preferences) — type a query,
   optionally pick search engines, tick a re-ranking lane and provide
   a reference photo; results are scored, selectable, savable to the
   project, and exportable. Platform sign-in: configure a `sessions:`
   entry in `openserp/config.yaml`, Refresh in the panel, **Sign in…**,
   log in inside the browser window, then **Finish sign-in**.
7. **Export** — provenance-rich CSV/JSON from the panels or search.

Splash screen: stays ≥ 3 s by default — click to skip, or
`--splash-ms=0` / `PECHA_SPLASH_MS=0`. Full guide:
[`docs/user/guide.md`](docs/user/guide.md).

## 🗑️ Uninstall

```bash
# 1. Launchers & terminal command
rm -f ~/.local/share/applications/org.pecha.Pecha.desktop \
      ~/.local/share/icons/hicolor/scalable/apps/pecha.svg \
      ~/.local/share/mime/packages/pecha.xml \
      ~/Desktop/Pecha.desktop ~/.local/bin/pecha
# 2. The checkout's environment and the sidecar binary
rm -rf .venv openserp/openserp
# 3. Optional: Pecha's own data (settings, logs, downloaded models)
rm -rf ~/.config/OSINET ~/.local/state/pecha \
       ~/.local/share/OSINET/Pecha/models \
       ~/.cache/pecha/websearch-downloads \
       ~/.local/share/openserp/sessions
# 4. Delete the checkout folder itself when done.
```

Your **projects are ordinary folders and are never removed** by
uninstalling — delete them yourself if wanted.

## 🖥️ Compatibility — supported systems

| | Supported |
|---|---|
| **OS** | Linux only (Debian/Ubuntu/Kali/Mint, Fedora/RHEL family, Arch family, openSUSE; Wayland or X11; headless via `offscreen`/`xvfb-run`) |
| **CPU** | x86_64, aarch64 (other arches need a distro Qt binding) |
| **Python** | ≥ 3.11 (developed/tested on 3.14) |
| **libc** | glibc for pip Qt wheels; Alpine/musl needs distro Qt packages |
| **Not supported** | Windows, macOS · Python < 3.11 · >100 MP/image · >2,000 assets/project · multi-user editing · unreliable network filesystems (`flock`) |

## 🧠 Models you can load (vector embeddings & vision)

No weights ship with Pecha (size + licence reasons). Download your own
and admit them in **ML/DL Studio** (Import → licence → Admit); Pecha's
taxonomies are closed — only the tasks below can be admitted.
Step-by-step: [`Models/README.md`](Models/README.md) ·
`./tools/download-models.sh` fetches YuNet for you.

### Face detection — task `face_detection`
| Model | Notes |
|---|---|
| **YuNet** (`face_detection_yunet_2023mar.onnx`, OpenCV Zoo, Apache-2.0) | Default when placed in `Models/`; boxes **+ measured lm5 landmarks** |
| Haar cascades (`haarcascade_frontalface_default`, profile) | OpenCV built-ins; boxes only, weakest recall |
| UltraFace **RFB-320 / RFB-640** (ONNX exports) | Via ML/DL Studio; boxes only |
| RetinaFace / SCRFD ONNX exports | Via ML/DL Studio (boxes); mind each model's licence |

### Face landmarks — task `face_landmarks`
| Model | Notes |
|---|---|
| ONNX lm5 landmarkers (e.g. MobileFaceNet-style 5-point, InsightFace 2D-landmark exports) | Upgrades alignment from box geometry to measured points |

### Face embedding — task `face_embedding` (→ encrypted gallery)
| Model family | Typical input → output |
|---|---|
| **ArcFace** (InsightFace `buffalo_l/s`, `antelopev2` exports) | 112×112 → 512-d — *note InsightFace weights licence* |
| MobileFaceNet / ShuffleFaceNet ONNX | 112×112 → 128/512-d, CPU-friendly |
| FaceNet (InceptionResnetV1) ONNX | 160×160 → 512-d |
| VGGFace2 / ResNet50-face ONNX | 224×224 → 512/2048-d |
| CurricularFace / AdaFace / MagFace ONNX | 112×112 → 512-d |

### Face parsing — task `face_parsing`
| Model | Notes |
|---|---|
| BiSeNet ONNX (LaPa / CelebAMask-HQ exports) | Component masks: skin, eyes, brows, lips, hair… |

### General image embedding — task `image_embedding` (Web Search)
| Model family | Use |
|---|---|
| **CLIP ViT-B/32** (e.g. Xenova ONNX exports) | Probe-image ranking; pairs with text tower below |
| CLIP ViT-L/14, OpenCLIP ConvNeXt/CLIP variants | Stronger, heavier |
| **SigLIP / SigLIP 2** (So400m, base…) | Strong image+text pairing |
| MobileCLIP (S0/S2) | Fast, small |
| **DINOv2 / DINOv3** (ViT-S/B) | Image-only probe ranking (no text) |
| BLIP / BLIP-2 image encoders | Image-only ranking |

### Text embedding — task `text_embedding` (pairs with the above)
| Model | Notes |
|---|---|
| CLIP / SigLIP text towers matching your vision model | + `tokenizer.json` beside the weights; enables query-text ranking (no probe photo needed) |

> Scores from every lane are cosine similarities with model-specific
> scales — calibrate the threshold per model and material. Pecha will
> refuse models outside its closed taxonomies, pickle checkpoints, and
> unlicensed admissions.

## 🔧 Troubleshooting

| Symptom | Fix |
|---|---|
| `libEGL.so.1: cannot open shared object` | Install Mesa EGL/GL (see [`docs/install.md`](docs/install.md)), or run headless: `QT_QPA_PLATFORM=offscreen pecha` |
| Web Search says service not found | Build it: `(cd openserp && go build -o openserp .)`, ensure Go ≥ 1.24, or set the binary path in Preferences → Web search |
| "No admitted … model" | Import + license + **Admit** the model in ML/DL Studio (see [Models](#-models-you-can-load-vector-embeddings--vision)) |
| Face features unavailable | Enable facial analysis for the project **and** admit a `face_embedding` model; gallery needs unlocking |
| Qt binding errors after moving the checkout | Recreate env: `rm -rf .venv && ./setup-env.sh` |
| Python < 3.11 default (e.g. Ubuntu 22.04) | Install a newer Python or set `PECHA_PYTHON=/path/to/python3.12` |
| Externally-managed-environment (PEP 668) | Always use the project `.venv`; never pip-install into system Python |
| Wayland issues | Force X11: `QT_QPA_PLATFORM=xcb pecha` |
| Musl/Alpine | Use distro Qt: `apk add py3-pyside6` (installer handles `--system-site-packages`) |
| Search returns captcha/timeout | Engine-side rate limiting — wait, reduce engines, or configure proxies in `openserp/config.yaml` |

More: [`docs/install.md`](docs/install.md) (env vars, runtime data paths).

## 🛠️ Development

```bash
pip install -e '.[tests]'
QT_QPA_PLATFORM=offscreen python3 -m pytest
```

Headless suite: exact-statistics oracles, ROI/project round-trips,
locking & journal recovery, real PNG/16-bit import, analysis/export,
GUI smoke tests. Numerical rules:
[`docs/numerical-conventions.md`](docs/numerical-conventions.md);
project format: [`docs/format/project-format.md`](docs/format/project-format.md).

Repo CLI note: `pecha_cli.py` at the root is a separate, pre-existing
OSINT CLI template (`python3 pecha_cli.py -t example.com --dns --headers`).

## ⚖️ Licensing

Pecha itself is **proprietary, source-visible** (`LICENSE`, all rights
reserved). The search engine vendored under `openserp/` is a modified
part of Pecha based on **karust/openserp (MIT)** — its licence file is
retained in-tree. Qt binding: **PySide6 (LGPLv3)** intended for
distribution (dynamically linked, relinkable; text in `LICENSES/`);
PyQt6 fallback is GPL/commercial — see the D-01 note in the README
history and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for the
full inventory (NumPy/Pillow BSD-style, jsonschema MIT, FAISS MIT,
YuNet Apache-2.0, …).

## Scope

Guaranteed envelope: ≤ **100 MP/image**, ≤ **2,000 assets/project**.
Out of scope: image pyramids beyond that, network filesystems with
unreliable `flock`, multi-user editing. No telemetry; no runtime
network except opt-in Web Search (queries leave the machine only to
the engines you select).
