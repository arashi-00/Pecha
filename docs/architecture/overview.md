# Architecture overview

Pecha is a layered, ports-and-adapters desktop application. The dependency
direction is `presentation → application → domain`, with infrastructure
implementing ports and `pecha.app` acting as the only composition root.

```text
┌──────────────────────────────────────────────────────────────┐
│ Presentation  main_window, viewer, panels, dialogs, theme     │
│               browser, console, splash, qt shim               │
└───────────────────────────┬──────────────────────────────────┘
                            │ calls services, reads frozen results
┌───────────────────────────▼──────────────────────────────────┐
│ Application   ProjectService, ImportService, AnalysisService  │
│               ExportService, SettingsService, TaskCoordinator │
│               LoggingService (QtCore signals only)            │
└───────────────────────────┬──────────────────────────────────┘
                            │ uses ports and pure algorithms
┌───────────────────────────▼──────────────────────────────────┐
│ Domain        entities, value objects, errors, ports,         │
│               statistics, histograms, ROI geometry            │
│               Python stdlib + NumPy only; no Qt, no I/O       │
└───────────────────────────▲──────────────────────────────────┘
                            │ implements ports
┌───────────────────────────┴──────────────────────────────────┐
│ Infrastructure  readers (Pillow/tifffile/pypng), thumbnails,  │
│                 cache, project store, lock, journal, atomic   │
│                 I/O, path guard, migrations, QSettings store, │
│                 log handlers, CSV/JSON exporters              │
└──────────────────────────────────────────────────────────────┘
```

`pecha.app` constructs every adapter and injects it into services and the main
window; no other module reaches across layers for construction.

## Package map

| Path | Responsibility |
| --- | --- |
| `src/pecha/domain/` | Pure entities, ports and numerical algorithms |
| `src/pecha/domain/analysis/` | Exact statistics, native histograms, ROI maths |
| `src/pecha/application/` | Use cases, orchestration, task scheduling, logging bridge |
| `src/pecha/infrastructure/imaging/` | Signature-based readers, metadata, thumbnail cache |
| `src/pecha/infrastructure/persistence/` | Manifest codec, atomic save, lock, journal, migrations |
| `src/pecha/infrastructure/export/` | RFC 4180 CSV and `pecha.export/1` JSON |
| `src/pecha/presentation/` | Qt widgets, viewer, docks, dialogs, theme, splash |
| `src/pecha/qtcore.py` | QtCore-only shim used by application code |
| `src/pecha/presentation/qt.py` | Full Qt shim used by presentation only |

The Qt shim imports **PySide6** first and falls back to **PyQt6**. This keeps the
domain and application layers free of binding-specific code and lets a
distribution choose the binding required by its licence.

## Threading and memory

- Widgets live on the GUI thread. Domain state is mutated there only.
- `TaskCoordinator` owns one bounded `QThreadPool`. Tasks carry an id, kind,
  priority, progress, cancellation token and estimated memory.
- Admission control starts work only while the aggregate estimate stays within
  the memory budget (50 % of RAM, capped at 8 GB); an oversized task runs alone.
- Workers return immutable dataclasses or read-only arrays; results cross to the
  GUI thread through queued signals.
- A 10 Hz drain moves log records from a bounded queue into the console and ring
  buffer, so logging never blocks a worker.

## Persistence flow

1. `ProjectService` owns the in-memory `Project` and marks it dirty.
2. Autosave writes a full snapshot to `.pecha/journal/` (never the manifest).
3. Save serialises canonical JSON, validates the schema, keeps the previous
   manifest as `.bak`, and `os.replace`s the temporary file over the manifest.
4. The advisory `flock` in `.pecha/lock.json` enforces a single writer.
5. On open, a stale lock or a journal newer than the manifest triggers the
   recovery dialog: Recover, Discard, or Save Recovered As Copy.

## Failure handling

- Invalid input and integrity failures raise `UserInputError` /
  `DataIntegrityError`; the UI shows a message and logs the details.
- A failed task reports state, message and traceback to the Tasks panel without
  terminating the application.
- An event-loop watchdog in the task coordinator records stalls for diagnosis.
- Unexpected bootstrap failures show a dialog and write a crash note under
  `$XDG_STATE_HOME/pecha/crash/`.

## Deliberate v1.0 simplifications

The specification describes several forward-looking items that are represented
by interfaces but not fully implemented in this release:

- **Large-image pyramid** — the viewer decodes a single bounded preview and
  keeps the decoded array in an LRU byte cache; a tiled pyramid above 50 MP
  (ADR-024) remains future work. The 100 MP / 2,000 asset envelope (D-03) is the
  supported target.
- **i18n** — strings are ready for Qt Linguist, but no `.ts`/`.qm` catalogues
  are shipped yet (ADR-023).
- **Packaging** — the desktop entry, MIME file and SVG icon are provided; the
  PyInstaller/deb/AppImage recipes (ADR-015R) are not built here.
- **Static enforcement** — the layering rules are covered by tests, but
  `import-linter`, Ruff, mypy, pip-audit and the hash-pinned lockfile are not
  installed in this environment. Application services currently type their
  constructor arguments with the concrete adapter classes they receive from the
  composition root; the domain itself remains Qt-free and I/O-free.

## Testing

```bash
python3 -m pytest                  # pytest config adds src/ to sys.path
QT_QPA_PLATFORM=offscreen python3 -m pytest
```

Tests cover exact statistics and histogram oracles, ROI geometry, manifest
validation and path containment, project round-trips, locking and journal
recovery, real 8/16-bit import, analysis/export provenance, and headless GUI
smoke tests for the main window, undo/redo and preferences.
