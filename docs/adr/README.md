# Architecture decision records

The normative decision register is §3 of `PCH-SRS-001`. This page records the
status of each decision **as implemented in this tree**, so reviewers can see
where the code intentionally differs from the paper design.

| ADR | Decision | Status in this tree |
| --- | --- | --- |
| 001R | PySide6 via an import shim (supersedes PyQt6) | Implemented: `pecha.qtcore` / `pecha.presentation.qt` prefer PySide6 and fall back to PyQt6 |
| 002 | Qt Widgets | Implemented |
| 003 | `QMainWindow` shell | Implemented |
| 004 | `QDockWidget` panels | Implemented |
| 005R | Layered architecture with dependency inversion | Implemented; see `docs/architecture/overview.md` |
| 006R | NumPy + reader port with Pillow, tifffile, 16-bit PNG backends | Implemented in `infrastructure/imaging/readers.py` |
| 007 | `QGraphicsView` viewport | Implemented |
| 008 | `QThreadPool` for background work | Implemented, wrapped by `TaskCoordinator` |
| 009 | Queued signals across threads | Implemented |
| 010 | JSON manifest | Implemented with canonical JSON and schema validation |
| 011 | `QSettings` | Implemented with typed accessors and validation |
| 012 | Python logging with a Qt bridge | Implemented (JSON Lines + ring buffer + 10 Hz drain) |
| 013 | Non-destructive processing | Implemented: sources opened read-only; copies only inside projects |
| 014 | Project directories | Implemented (assets, thumbnails, analysis, exports, `.pecha/`) |
| 015R | PyInstaller onedir packaging | **Not built**: desktop/MIME/icon assets only |
| 016 | Ports and adapters; domain free of Qt | Implemented; enforced by tests for Qt imports |
| 017 | Custom `QPainter` histograms | Implemented; no Matplotlib dependency |
| 018 | Threads, not processes, with memory admission | Implemented |
| 019 | §6.7 statistical conventions are normative | Implemented and documented |
| 020 | Autosave journal, never the manifest | Implemented with three rotating snapshots |
| 021 | Single-writer domain on the GUI thread | Implemented |
| 022 | JSON Schema validation and forward-only migrations | Implemented; migration registry is empty in schema v1 |
| 023 | Qt Linguist i18n with a Bangla-capable font | **Infrastructure only**: translatable strings, no catalogues bundled |
| 024 | Display pipeline separate from analysis; tiled pyramid above 50 MP | **Partial**: separate preview pipeline and byte-bounded cache, no tiled pyramid |
| 025 | Ruff, mypy, pytest, import-linter, pip-audit, hash-pinned lockfile | Config in `pyproject.toml`; only pytest is available in this environment |
| 026 | Split `OperationSpec` (domain) from backend implementations | Implemented: `domain/operations/spec.py`, `application/image_tools/backends.py` |
| 027 | Typed artifacts (Image/Field/Mask/Geometry/Table/ModelOutput) | Implemented: `domain/artifacts`, `infrastructure/persistence/artifact_store.py` |
| 028 | Immutable content-addressed processing graph, revisions, stale propagation | Implemented: `domain/graph`, `graph_store.py` |
| 029 | Backend capability matrix; restricted OpenCV API surface | Implemented: `resolver.py`, `opencv_backend.py` (headless, lazy) |
| 030 | Numeric/colour/coordinate conventions (§5.6) | Implemented: `domain/operations/conventions.py`, NumPy reference backend |
| 031 | Model registry, model cards, trust levels | Implemented: `domain/models`, `model_storage/store.py` |
| 032 | ONNX Runtime only; typed adapters only | Implemented: `ml_runtime/onnx_runtime.py`, `model_adapters/typed.py` |
| 033 | Facial data model: multi-face, schemas, corrections, review | Implemented: `domain/facial/*`, `application/facial/service.py` |
| 034 | Workflow definition / run / provenance separation | Implemented: `domain/workflows`, `application/workflows/service.py` |
| 035 | Execution classes, halo, two-pass tiling | Implemented: `application/image_tools/tiling.py` |
| 036 | Model/weight/dataset licensing; MRB gate | Implemented in code (`ModelStore.problems`/`admit`); MRB charter procedural |
| 037 | Privacy, retention, deletion cascade (§8.3 verification) | Implemented: consent gate, export index, `ResultManager.verify_deletion` |
| 038 | ML/DL Studio as workspace perspective | Service implemented; UI in `presentation/phase2.StudioPanel` dock |
| 039 | Preview semantics: 1:1 region, latest-wins | Service `preview()` implemented; Tools panel debounced preview |
| 040 | Manifest schema v2 additive; forward refusal | Implemented: `migrations.py`, `manifest_codec.py` |
| 041 | Virtualised matrix inspector | Implemented: `presentation/phase2.MatrixInspector` (page slice only) |
| 042 | Thread/resource budgeting (Qt/OpenCV/ORT) | Implemented: `TaskCoordinator`, single-threaded OpenCV/ORT options |

## Consequences recorded for release

- **Licence (D-01).** The intended distribution binding is PySide6 (LGPLv3).
  PyQt6 is a development fallback and requires GPLv3 compliance or a Riverbank
  commercial licence for proprietary distribution. See `THIRD_PARTY_NOTICES.md`.
- **Large images (D-03).** The guaranteed envelope is 100 MP per image and
  2,000 assets per project. Readers reject images beyond the bit-depth guard;
  the viewer's preview pipeline keeps memory bounded.
- **No network, no telemetry (D-08).** No networking modules are imported at
  runtime; the only network code in the repository is the untouched legacy
  `pecha.py` OSINT CLI, which is not part of the application package.
