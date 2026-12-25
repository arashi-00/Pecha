# পেঁচা (Pecha) — Refined Project Plan and Software Architecture Specification

*Document ID PCH-SRS-001 · Revision 2.0 · Status: Draft for baseline approval · Supersedes Rev 1.0 · Issued 11 December 2026 · Classification: Confidential*

## 0. Document Control

### 0.1 Revision history

| Rev | Date | Author | Summary |
| --- | --- | --- | --- |
| 1.0 | — | Product owner | Initial planning baseline (feature specification) |
| 2.0 | 2026-12-11 | Architecture and planning team | Full review. Adds charter, measurable requirements, ports-and-adapters architecture, persistence and recovery design, security, quality plan, CI/CD, schedule, WBS with estimates, risk register, governance |

### 0.2 Approval required to baseline

| Role | Name | Decision (Approve / Reject / Approve with changes) | Date |
| --- | --- | --- | --- |
| Product Owner |  |  |  |
| Technical Lead / Architect |  |  |  |
| QA Lead |  |  |  |
| DevOps / Release Lead |  |  |  |
| Legal / licensing reviewer |  |  |  |

### 0.3 References (used as guidance; no formal certification is claimed)

ISO/IEC/IEEE 29148 (requirements engineering) · ISO/IEC/IEEE 42010 (architecture description) · ISO/IEC 25010 (product quality model) · ISO/IEC/IEEE 29119 (software testing) · ISO/IEC/IEEE 12207 (lifecycle processes) · IEEE 1016 (design descriptions) · RFC 2119 (requirement keywords) · Semantic Versioning 2.0.0 · MADR (architecture decision records) · XDG Base Directory Specification · freedesktop Desktop Entry Specification · SPDX / CycloneDX (SBOM) · SIL Open Font License 1.1.

### 0.4 Conventions

- **Keywords.** *Shall* = mandatory, *should* = recommended, *may* = optional.
- **Priority (MoSCoW).** M = Must (v1.0 blocker), S = Should (planned, droppable under schedule pressure), C = Could (only if capacity remains), W = Won't in v1.0.
- **Verification.** T = automated or manual test, I = inspection/review, D = demonstration, A = analysis/measurement.
- **IDs.** FR-nnn-mm functional, NFR-nnn non-functional, SC-nn success criterion, D-nn decision, ADR-nnn architecture decision, F-nn review finding, R-nn risk, S-nn spike, UC-nn use case, A-nn assumption, C-nn constraint.
- Rev 1.0 identifiers FR-001 to FR-012 and NFR-001 to NFR-014 are preserved so existing traceability is not lost.

### 0.5 Document map

1 Revision summary · 2 Baseline review findings · 3 Project charter · 4 Decisions and ADRs · 5 Requirements · 6 Architecture · 7 Data model and persistence · 8 Security and privacy · 9 Quality assurance plan · 10 Engineering practices and CI/CD · 11 Packaging, release and support · 12 Schedule and milestones · 13 WBS, estimates and staffing · 14 Risk register · 15 Governance · 16 Acceptance and release readiness · Appendices A–C.

## 1. Revision Summary

### 1.1 Purpose

Rev 1.0 provides a sound product vision, module inventory and technology direction. It is a feature specification, not yet an executable project plan: requirements are not individually testable, several technology decisions carry unresolved legal and technical defects, and there is no schedule, staffing, estimate, quality gate or governance model. Rev 2.0 turns it into a baseline a team can estimate, build, verify and release.

### 1.2 Principal changes

1. Requirements now carry unique IDs, priorities, acceptance criteria and verification methods (§5). Non-functional requirements are quantified against reference hardware.
2. Architecture is restated as ports-and-adapters with enforced dependency rules, an explicit threading model, a memory budget model and defined numerical conventions (§6).
3. Persistence is redesigned for crash consistency: atomic writes, project lock, autosave journal, schema migration, link-mode staleness detection (§7).
4. Background execution moves from Phase 8 to Phase 1, because import, thumbnails and analysis all depend on it.
5. Two baseline decisions are challenged and revised: PyQt6 licensing (ADR-001) and Pillow-only decoding (ADR-006).
6. Security, QA, CI/CD, packaging and release processes are specified (§8–§11).
7. A 13-sprint schedule, a 654 person-day WBS, staffing model, risk register with scoring, and change-control governance are provided (§12–§15).

### 1.3 Decisions requiring sign-off in Sprint 0

| Ref | Decision | Recommendation |
| --- | --- | --- |
| D-01 | Qt binding and licence | PySide6 (LGPL) behind an import shim; PyQt6 commercial licence as fallback |
| D-02 | Supported Linux targets | Ubuntu 22.04 and 24.04 LTS as Tier 1 |
| D-03 | Image and project size limits | 100 MP guaranteed per image, 2,000 assets per project |
| D-05 | Image reader backends | Pillow + tifffile + a 16-bit PNG backend, behind one reader port |
| D-07 | v1.0 scope boundary | Bangla UI translation, Flatpak and tiled-viewer polish deferred as noted |

## 2. Baseline Review Findings (Rev 1.0)

| ID | Severity | Finding | Resolution |
| --- | --- | --- | --- |
| F-01 | Critical | PyQt6 is dual-licensed GPLv3 / Riverbank commercial. Proprietary distribution requires the commercial licence. ADR-001 fixed PyQt6 despite listing this as a risk | D-01, ADR-001R |
| F-02 | Critical | Pillow is not guaranteed to decode 16-bit-per-channel RGB(A) PNG or float/multi-channel TIFF at source precision, which conflicts with NFR-002 | D-05, ADR-006R, spike S-01 |
| F-03 | High | Background processing is scheduled in Phase 8 but required from Phase 6 (import, thumbnails) | Moved to Phase 1 (§12) |
| F-04 | High | Statistical conventions undefined: population vs sample deviation, even-count median, NaN handling, grayscale conversion, alpha treatment | §6.7 |
| F-05 | High | No reference hardware or performance budgets; NFRs such as "responsive" and "controlled" are untestable | §5.4, SC-01..SC-08 |
| F-06 | High | Requirements lack acceptance criteria, priorities and verification methods | §5.3 |
| F-07 | High | Persistence lacks crash-consistency design: multi-file atomicity, locking, autosave vs save, schema migration | §7 |
| F-08 | Medium | No large-image strategy; a single QPixmap does not scale to very large rasters | §6.8, ADR-024 |
| F-09 | Medium | Coordinate system, EXIF orientation, multi-page/animated files, palette, CMYK and bit-depth handling undefined | §6.5–§6.7 |
| F-10 | Medium | Embedding Matplotlib enlarges the bundle, slows startup and renders interactively slowly | D-06, ADR-017 |
| F-11 | Medium | Layered architecture states layers but not dependency direction; infrastructure at the bottom hurts testability | ADR-016, §6.2 |
| F-12 | Medium | Missing: undo/redo, internationalisation (Bangla product name, font shaping), accessibility, theming assets, X11/Wayland, desktop integration | FR-013..FR-015 |
| F-13 | Medium | No CI/CD, branching, review policy, quality gates, coverage targets, golden datasets or defect classification | §9, §10 |
| F-14 | Medium | Risk register lacks probability, owner, trigger and contingency; no schedule, staffing or estimates | §12–§14 |
| F-15 | Medium | "Recover Previous Session" is undefined; link-mode staleness (file changed externally) is not handled | §7.6, §7.8 |
| F-16 | Low | Console lacks log schema, ring-buffer bound, rotation and flood control | §6.10 |
| F-17 | Low | Export lacks schema versioning, numeric formatting and locale independence | FR-009 |
| F-18 | Low | Packaging unspecified: onefile vs onedir under LGPL, libxcb-cursor dependency, glibc baseline, signing, SBOM | §11 |
| F-19 | Low | Definition of Done lacks measurable evidence | §16 |
| F-20 | Low | No statement on telemetry, privacy, EULA or support policy | D-08, D-09, §8.5, §11.6 |

## 3. Project Charter

### 3.1 Vision and problem statement

Technical users who inspect large collections of raster images need one offline desktop workspace that shows an image, exposes its exact stored pixel values and metadata, computes trustworthy statistics and regions of interest, and keeps all of it in a durable project. Existing tools either edit images (and risk altering them), or are scripts without a persistent workspace. Pecha provides **non-destructive, numerically faithful, project-based image inspection** on Linux.

### 3.2 Objectives and measurable success criteria

| ID | Success criterion | Measure | Verification |
| --- | --- | --- | --- |
| SC-01 | Fast startup | Cold start to interactive main window ≤ 3.0 s (P95) on reference hardware | A |
| SC-02 | Responsive import | 100 × 12 MP JPEG import completes ≤ 30 s; no GUI event-loop stall > 100 ms | A |
| SC-03 | Analysis speed | Full statistics on 24 MP 8-bit RGB ≤ 1.5 s; on 100 MP 16-bit RGB ≤ 15 s with progress; cancel latency ≤ 500 ms | A |
| SC-04 | Numerical correctness | Integer statistics exact on 100% of golden datasets; float results within 1e-9 relative error of float64 reference | T |
| SC-05 | Data safety | Source images never modified (checksum-verified); project recovers after forced termination at any point in 1,000 randomized fault-injection runs | T |
| SC-06 | Stability | Zero open S1/S2 defects at release; ≥ 99.5% crash-free beta sessions | A |
| SC-07 | Code quality | Coverage ≥ 80% overall (domain ≥ 90%); zero lint/type errors on gated packages | A |
| SC-08 | Deployability | Packaged build passes clean-install smoke tests on every Tier 1 target | T |

### 3.3 Scope

**In scope (v1.0).** Splash screen; dashboard shell; project lifecycle; multi-image import (PNG, JPEG, TIFF, BMP, WebP); image browser; viewer with zoom/pan; metadata; statistics and histograms; pixel inspection; rectangular ROIs; CSV/JSON export; background task framework; activity console; preferences; recovery; Linux packaging.

**Out of scope (v1.0).** Image editing or filtering; DICOM, FITS, RAW and other specialised formats; polygonal/freehand ROIs; cloud, multi-user or networked features; plugin API; telemetry and auto-update; Windows and macOS; headless CLI (Could for v1.1); video and animation playback; technical licence activation (pending D-09).

**MoSCoW summary.**

| Class | Items |
| --- | --- |
| Must | Splash, project lifecycle, import, browser, viewer, metadata, statistics, histograms, pixel and ROI inspection, CSV/JSON export, background tasks, console, preferences, atomic persistence, recovery, packaged .deb and tarball, i18n infrastructure |
| Should | Autosave tuning UI, link-mode relinking wizard, EXIF-orientation display toggle, percentile display windowing, AppImage, tiled viewer for > 50 MP, undo/redo for ROI edits |
| Could | ICC-aware display, multi-page TIFF page selector, headless CLI, Bangla UI translation, matplotlib PNG chart export |
| Won't | See out-of-scope list |

### 3.4 Assumptions

| ID | Assumption |
| --- | --- |
| A-01 | Team of about 5.5 FTE as in §13.1 is available from Sprint 0 |
| A-02 | Users are technical, run Linux on x86-64, and work offline |
| A-03 | Source images are trusted only after validation; users may open images from untrusted origins |
| A-04 | The owl artwork and Bangla wordmark are produced in-house or commissioned with written IP assignment |
| A-05 | A representative dataset can be assembled by Sprint 1 (D-11) |
| A-06 | Counsel is available to review licensing before Sprint 1 ends |

### 3.5 Constraints and dependencies

| ID | Constraint / dependency |
| --- | --- |
| C-01 | Proprietary commercial distribution: all dependencies must have licences compatible with closed-source distribution |
| C-02 | Python and Qt Widgets only (no Electron, no QML for core UI) |
| C-03 | Linux x86-64 only; Ubuntu 22.04 glibc is the binary compatibility floor |
| C-04 | Offline operation; no network calls in v1.0 |
| C-05 | Source images are never modified |
| Dep-1 | Legal review of Qt binding, fonts and artwork |
| Dep-2 | Golden datasets and reference tools (ImageMagick, scikit-image) for cross-validation |
| Dep-3 | CI infrastructure with container builds on Ubuntu 22.04 |

### 3.6 Stakeholders and user personas

| Stakeholder | Interest |
| --- | --- |
| Product owner / sponsor | Scope, schedule, commercial viability |
| Analyst (primary user) | Trustworthy pixel-level statistics, repeatable projects, exports |
| Researcher / student | Learnability, clear logs, shareable results |
| IT administrator | Clean install, no elevated privileges, predictable dependencies |
| Engineering and QA | Maintainable architecture, testability |
| Legal | Licence compliance, EULA, IP provenance |

### 3.7 Roles and RACI

| Role | FTE | Responsibility |
| --- | --- | --- |
| Product Owner / PM (PO) | 0.5 | Backlog, priorities, stakeholder communication, schedule, risks |
| Technical Lead / Architect (TL) | 1.0 | Architecture, ADRs, code standards, core implementation |
| Senior Engineers (SE) ×2 | 2.0 | Feature implementation, reviews, performance |
| QA / SDET (QA) | 1.0 | Test strategy, automation, datasets, release verification |
| UX/UI Designer (UX) | 0.4 | Wireframes, design tokens, icons, accessibility review |
| DevOps / Release Engineer (DO) | 0.4 | CI/CD, build containers, packaging, signing, SBOM |
| Technical Writer (TW) | 0.2 | User guide, format specification, release notes (from Sprint 9) |

R = Responsible, A = Accountable, C = Consulted, I = Informed. Legal (LG) is an external reviewer.

| Activity | PO | TL | SE | QA | UX | DO | LG |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Backlog and priorities | A/R | C | I | I | C | I | I |
| Requirements baseline | A | R | C | C | C | I | I |
| Architecture and ADRs | I | A/R | C | C | I | C | C |
| Implementation | I | A | R | I | C | C | – |
| Code review and merge | – | A | R | C | – | I | – |
| Test strategy and automation | I | C | C | A/R | I | C | – |
| UX design and usability checks | A | C | C | C | R | – | – |
| CI/CD and packaging | I | A | C | C | – | R | I |
| Licensing and SBOM | A | R | C | I | C | R | C |
| Change control | A | R | C | C | C | I | I |
| Risk management | A | R | C | C | I | C | C |
| Release go/no-go | A | R | C | R | I | R | C |

## 4. Decisions and Architecture Decision Records

### 4.1 Outstanding decisions, resolved as proposals (close by end of Sprint 0)

| ID | Decision | Proposed resolution | Rationale | Owner |
| --- | --- | --- | --- | --- |
| D-01 | Qt binding and licence | PySide6 (Qt for Python, LGPL) behind a single `pecha.presentation.qt` import shim; keep PyQt6 commercial as fallback | APIs are near-identical; LGPL permits proprietary use if Qt is dynamically linked and replaceable; avoids per-developer licence cost. Counsel to confirm | PO, LG |
| D-02 | Linux targets | Tier 1: Ubuntu 22.04 and 24.04 LTS (GNOME, X11 and Wayland). Tier 2: Debian 12, current Fedora, KDE Plasma sessions. Tier 3: best effort on glibc ≥ 2.35 | Largest installed base; glibc floor set by oldest Tier 1 | TL |
| D-03 | Size limits | Guaranteed ≤ 100 MP per image, ≤ 2,000 assets and ≤ 50 GB per project, performance-tested at 500 assets. Best effort up to 500 MP via tiled path. Refuse beyond 500 MP unless raised in Preferences | Sizes performance work and test data | TL, PO |
| D-04 | Domain and formats | General-purpose statistics; formats as in FR-003; 8/16-bit integer and 32-bit float TIFF supported; specialised formats become future modules | Keeps v1.0 achievable | PO |
| D-05 | Reader backends | Pillow (JPEG, BMP, WebP, 8-bit and 16-bit grayscale PNG), tifffile (all TIFF), a 16-bit RGB(A) PNG decoder (pypng or imagecodecs, chosen in S-01) | Preserves NFR-002 precision | TL |
| D-06 | Histogram rendering | Custom QPainter chart widget; pyqtgraph evaluated in S-04; Matplotlib dropped from the core bundle | Smaller bundle, faster start, interactive redraw | TL |
| D-07 | v1.0 scope boundary | i18n infrastructure, Bangla wordmark and bundled Bangla font in v1.0; Bangla UI translation and Flatpak deferred to v1.1 | Protects schedule | PO |
| D-08 | Telemetry and updates | None. No network access. Updates delivered as new packages | Privacy; offline use | PO |
| D-09 | Licensing mechanism | EULA shipped with v1.0; technical activation not included; revisit before release candidate | Avoids unplanned scope | PO, LG |
| D-10 | Brand asset provenance | Original SVG artwork under written IP assignment; only OFL-licensed fonts bundled (Noto Sans Bengali, Noto Sans Mono) | Clean IP chain | PO, UX |
| D-11 | Reference datasets | Golden dataset plan in §9.4, assembled by Sprint 1 | Required for SC-04 | QA |

### 4.2 Architecture decision register (revised)

| ADR | Decision | Status | Note |
| --- | --- | --- | --- |
| ADR-001R | PySide6 via import shim (supersedes PyQt6) | Proposed | See D-01 |
| ADR-002 | Qt Widgets | Accepted | Unchanged |
| ADR-003 | QMainWindow | Accepted | Unchanged |
| ADR-004 | QDockWidget for panels | Accepted | Unchanged |
| ADR-005R | Layered architecture with dependency inversion | Accepted | Superseded in detail by ADR-016 |
| ADR-006R | NumPy plus a reader port with Pillow, tifffile and 16-bit PNG backends | Proposed | See D-05 |
| ADR-007 | QGraphicsView viewport | Accepted | Extended by ADR-024 |
| ADR-008 | QThreadPool for background work | Accepted | Wrapped by Task Coordinator (ADR-018) |
| ADR-009 | Signals and slots across threads (queued connections) | Accepted | Unchanged |
| ADR-010 | JSON manifest | Accepted | Plus schema validation (ADR-022) |
| ADR-011 | QSettings | Accepted | Versioned keys and validation |
| ADR-012 | Python logging | Accepted | Plus Qt log bridge (§6.10) |
| ADR-013 | Non-destructive processing | Accepted | Enforced by read-only source policy |
| ADR-014 | Project directories | Accepted | Plus lock, autosave journal (ADR-020) |
| ADR-015R | PyInstaller in onedir mode | Proposed | onefile rejected: LGPL relinking and startup cost |
| ADR-016 | Ports and adapters; domain free of Qt; import rules enforced by import-linter | Accepted | §6.2 |
| ADR-017 | Custom QPainter histograms | Proposed | See D-06 |
| ADR-018 | Threads, not processes, in v1.0; admission control by memory budget | Accepted | Revisit if GIL contention measured (R-09) |
| ADR-019 | Statistical conventions in §6.7 are normative | Accepted | Documented in user guide |
| ADR-020 | Autosave to a recovery journal, never to the manifest | Accepted | §7.5 |
| ADR-021 | Single-writer rule: domain state mutated only on the GUI thread | Accepted | §6.4 |
| ADR-022 | JSON Schema validation and forward-only migrations | Accepted | §7.7 |
| ADR-023 | Qt Linguist for i18n; bundled Bangla-capable font | Accepted | D-07 |
| ADR-024 | Display pipeline separate from analysis data; tiled pyramid above 50 MP | Proposed | §6.8 |
| ADR-025 | Tooling: Ruff, mypy, pytest, import-linter, pip-audit, hash-pinned lockfile | Accepted | §10 |

## 5. Requirements Specification

### 5.1 Use cases

| ID | Use case | Primary actor |
| --- | --- | --- |
| UC-01 | Create a project and import a batch of images | Analyst |
| UC-02 | Inspect an image: view, zoom, pan, read pixel values | Analyst |
| UC-03 | Review file and EXIF/ICC metadata | Analyst |
| UC-04 | Compute and review statistics and histograms | Analyst |
| UC-05 | Define rectangular ROIs and measure them | Analyst |
| UC-06 | Export results as CSV or JSON | Analyst |
| UC-07 | Recover work after a crash or power loss | Analyst |
| UC-08 | Reopen a project whose linked images moved or changed | Analyst |
| UC-09 | Diagnose a problem using the activity console and exported logs | Analyst, support |

### 5.2 Reference hardware

**Ref-H:** 4 physical cores x86-64 at 3.0 GHz or faster, 16 GB RAM, NVMe SSD, 1920×1080 at 100% scale. **Min-H:** 2 cores, 4 GB RAM, SATA SSD. Performance budgets apply to Ref-H. On Min-H the application shall remain correct and stable, with budgets relaxed up to 3×.

### 5.3 Functional requirements

#### FR-001 Startup and splash screen

| ID | Requirement | Pri | Acceptance criterion | Ver |
| --- | --- | --- | --- | --- |
| FR-001-01 | A splash screen shall appear before the main window | M | Splash visible within 500 ms of process start | A |
| FR-001-02 | Splash shall show dark background, original owl SVG artwork, subtle lighting, and the wordmark পেঁচা rendered with the bundled Bangla font | M | Reference screenshot matches on Tier 1 targets; conjuncts and chandrabindu render correctly | T |
| FR-001-03 | Owl eyes shall illuminate gradually via Qt animation; the progress indicator shall reflect real bootstrap stages | M | Progress value derives from completed stages (unit test); no fixed-duration fake timers | T |
| FR-001-04 | Reduced-motion mode shall show static artwork and transition instantly | M | Enabled by preference or `PECHA_REDUCED_MOTION=1`; no animation objects created | T |
| FR-001-05 | Splash shall not delay startup by more than 300 ms beyond bootstrap completion; any key or click skips the fade | S | Measured transition time | A |
| FR-001-06 | A bootstrap failure shall show an error dialog naming the log file path, never hang | M | Fault-injected failures at every stage show the dialog | T |

#### FR-002 Project management

| ID | Requirement | Pri | Acceptance criterion | Ver |
| --- | --- | --- | --- | --- |
| FR-002-01 | Create Project: choose parent folder and name; create directory layout (§7.1), manifest, UUIDv4 project\_id | M | Refuses non-empty target, invalid names (path separators, reserved characters, > 128 characters); names stored Unicode NFC | T |
| FR-002-02 | Open Project: validate manifest against JSON Schema, check schema version, acquire lock | M | Invalid manifest yields a specific error and loads nothing | T |
| FR-002-03 | Save Project shall be atomic | M | Forced kill during save leaves old or new manifest intact, never a partial file (fault injection) | T |
| FR-002-04 | Save As: copy-mode projects copy assets with progress and cancel; link-mode projects copy manifest and analysis only | M | Source project unchanged; new project opens with identical content | T |
| FR-002-05 | Close Project: prompt on unsaved changes; confirm before cancelling running tasks; release lock | M | Lock file removed on clean close | T |
| FR-002-06 | Recent projects: default 10 entries (max 30); missing entries marked; list clearable | M | Entry for deleted project shown disabled, not crashing | T |
| FR-002-07 | Recover Previous Session: if the lock is stale and a journal newer than the manifest exists, offer Recover, Discard, or Save Recovered As Copy | M | After `kill -9`, unsaved ROIs and image list are restored | T |
| FR-002-08 | Autosave every 120 s when dirty (configurable 30–600 s) to the recovery journal only | M | GUI blocked ≤ 100 ms per autosave; manifest untouched | T |
| FR-002-09 | A project shall be opened by one process at a time; a second attempt shall offer read-only open or cancel | M | Two-process test | T |
| FR-002-10 | Newer schema\_version than supported shall be refused; older shall be migrated after a backup is made | M | Migration test per released version | T |
| FR-002-11 | Project-level settings (default storage mode, thumbnail size) stored in the manifest | M | Round-trip test | T |

#### FR-003 Multi-image import

| ID | Requirement | Pri | Acceptance criterion | Ver |
| --- | --- | --- | --- | --- |
| FR-003-01 | Import via file dialog, multi-select and drag-and-drop of files or folders (non-recursive by default) | M | UC-01 demonstrated; recursive option available | D |
| FR-003-02 | Format detected by content signature, not extension; mismatch logged as warning; unsupported types rejected with reason | M | Mis-named file corpus passes | T |
| FR-003-03 | Pipeline: validate → probe → checksum → duplicate check → store → metadata → register → thumbnail → mark dirty. One file's failure shall never abort the batch | M | Batch with injected failures completes with correct summary | T |
| FR-003-04 | Duplicates detected by SHA-256; user chooses skip, import anyway, or apply to all | M | Duplicate test | T |
| FR-003-05 | Storage mode chosen per import: copy (default) or link; recorded per asset | M | Both modes tested | T |
| FR-003-06 | Source files shall be opened read-only; copies written to a temporary name then renamed | M | Source SHA-256 unchanged after import and analysis | T |
| FR-003-07 | Pixel-count guard before decode enforces D-03 limits (decompression-bomb protection) | M | Oversized and bomb samples rejected without memory spike > 500 MB | T |
| FR-003-08 | Corrupt or truncated files shall yield status Failed with message and log entry, never a crash | M | ≥ 50-file malformed corpus, zero crashes | T |
| FR-003-09 | Import shall be cancellable; temporary files cleaned; already-registered assets remain | M | Cancel test leaves no orphan files | T |
| FR-003-10 | A summary of imported, skipped and failed files shall be shown and logged | M | Counts match | T |
| FR-003-11 | Source dtype preserved: uint8, uint16, float32 natively; palette images expanded to RGB(A); 1-bit images expanded to uint8 values 0/1, each noted in metadata | M | Golden dataset | T |
| FR-003-12 | Multi-page TIFF and animated WebP import the first frame with a warning | S | Warning logged | T |

#### FR-004 Image browser

| ID | Requirement | Pri | Acceptance criterion | Ver |
| --- | --- | --- | --- | --- |
| FR-004-01 | Thumbnail list with filename and status icon; thumbnails loaded lazily for visible rows | M | 2,000 items scroll at ≥ 30 FPS | A |
| FR-004-02 | Single and multi-selection (Ctrl, Shift); last-selected image drives the viewer | M | Viewer updates ≤ 150 ms for cached images | A |
| FR-004-03 | Remove selected: project reference removed immediately; project-owned copies deleted at next successful Save; link-mode originals never touched | M | Original file still present after removal | T |
| FR-004-04 | Clear collection requires confirmation | M | Dialog shown | T |
| FR-004-05 | Import additional images from the browser | M | Same pipeline as FR-003 | D |
| FR-004-06 | Status indicators: Pending, Importing, Ready, Failed, Missing, Modified externally, Analysis stale | M | Each state reachable in tests | T |
| FR-004-07 | Filter by filename (case-insensitive, Unicode-aware), format and status | M | ≤ 100 ms on 2,000 items | A |
| FR-004-08 | Thumbnail size 64–256 px; sort by name, date, size | S | Preference honoured | T |

#### FR-005 Image viewer

| ID | Requirement | Pri | Acceptance criterion | Ver |
| --- | --- | --- | --- | --- |
| FR-005-01 | Fit, actual size (1 image pixel = 1 physical screen pixel), zoom in/out, wheel zoom anchored at cursor, pan, center, reset; zoom range 1%–6400% | M | Behaviour verified by GUI tests | T |
| FR-005-02 | Nearest-neighbour rendering above 200% zoom, smooth below; optional pixel grid above 800% | M | Visual regression test | T |
| FR-005-03 | Show dimensions, zoom percentage and loading state (Loading, Ready, Failed with Retry) | M | State machine test | T |
| FR-005-04 | Pan and zoom ≥ 30 FPS for images ≤ 24 MP | M | Measured on Ref-H | A |
| FR-005-05 | Non-8-bit data shall be mapped to 8-bit by a display-only window/level (default auto min–max); an indicator shows when mapping is active | M | Analysis values unaffected by display window | T |
| FR-005-06 | Percentile (0.5/99.5) and manual window controls | S | Demonstrated | D |
| FR-005-07 | Transparency shown over a checker pattern | M | Visual test | T |
| FR-005-08 | EXIF orientation display toggle; coordinates remain in stored pixel space | S | Rotated-sample test | T |
| FR-005-09 | Tiled pyramid path for images > 50 MP with bounded memory | S | 500 MP sample opens within memory budget | A |
| FR-005-10 | Keyboard: + and − zoom, 0 fit, 1 actual size, arrows pan, Home center | M | Keyboard test | T |

#### FR-006 Metadata

| ID | Requirement | Pri | Acceptance criterion | Ver |
| --- | --- | --- | --- | --- |
| FR-006-01 | Show filename, location, format, size, dimensions, color mode, bit depth, channels, transparency, EXIF, ICC availability; unavailable fields shown as "Not available" | M | Golden dataset | T |
| FR-006-02 | EXIF grouped (Image, Exif, GPS) with decoded values and raw fallback; copy to clipboard | M | Sample with GPS and maker notes | T |
| FR-006-03 | ICC profile: presence, description, size; no colour conversion in v1.0 | M | Indicator "present, not applied" | T |
| FR-006-04 | Extraction runs off the GUI thread; results cached per asset | M | Event-loop watchdog clean | T |
| FR-006-05 | Malformed metadata shall not fail an import; the field-level error is logged | M | Corrupt-EXIF corpus | T |

#### FR-007 Statistics and histograms

| ID | Requirement | Pri | Acceptance criterion | Ver |
| --- | --- | --- | --- | --- |
| FR-007-01 | Compute minimum, maximum, mean, median, standard deviation, pixel count per channel; multi-channel colour images also report luminance; alpha reported separately | M | Matches reference per SC-04 | T |
| FR-007-02 | Conventions of §6.7 are normative and documented in the help | M | Help text reviewed | I |
| FR-007-03 | Integer data computed exactly; floating-point accumulation in float64 with pairwise or Chan merging | M | SC-04 | T |
| FR-007-04 | NaN and Inf excluded from statistics and counted separately | M | Float TIFF with NaN sample | T |
| FR-007-05 | Histograms: grayscale, R, G, B, alpha; native bins for ≤ 8-bit; 16-bit computed at 65,536 bins and re-binned for display (256/512/1024); float uses 1,024 bins over \[min, max\]; linear or log vertical axis | M | Counts sum to pixel count | T |
| FR-007-06 | Runs asynchronous with progress and cancel; partial results are never stored | M | Cancel test | T |
| FR-007-07 | Each run stored as an AnalysisRun with full provenance (§7.3) | M | Fields present | T |
| FR-007-08 | Results flagged stale when the source checksum changes | M | Link-mode modification test | T |
| FR-007-09 | Histogram cursor readout: bin range, count, cumulative percentage | S | Demonstrated | D |

#### FR-008 Pixel and ROI inspection

| ID | Requirement | Pri | Acceptance criterion | Ver |
| --- | --- | --- | --- | --- |
| FR-008-01 | Pixel inspector shows X, Y (integers, origin top-left of stored pixel grid), all channel values at native dtype, and intensity | M | Update ≤ 50 ms after mouse move | A |
| FR-008-02 | Click pins the inspector reading until the next click | M | GUI test | T |
| FR-008-03 | Rectangular ROI by drag; integer, half-open \[x, x+w) × \[y, y+h), clipped to bounds, minimum 1×1 | M | Boundary tests | T |
| FR-008-04 | ROI edit: move, resize handles, numeric entry, rename, delete; up to 500 ROIs per image | M | GUI and unit tests | T |
| FR-008-05 | ROI measurements: dimensions, pixel count, min, max, mean, median, standard deviation, per channel; asynchronous; recomputed 250 ms after last edit | M | Equals independent NumPy slice calculation | T |
| FR-008-06 | ROIs saved in the project and restored after restart | M | Round-trip test | T |
| FR-008-07 | ROI undo and redo | S | See FR-014 | T |
| FR-008-08 | Copy ROI set to other images at identical coordinates | C | Demonstrated | D |

#### FR-009 Analysis export

| ID | Requirement | Pri | Acceptance criterion | Ver |
| --- | --- | --- | --- | --- |
| FR-009-01 | CSV per RFC 4180, UTF-8 (BOM optional), `.` decimal separator regardless of locale, numbers written with round-trip precision | M | Re-import test reproduces values bit-exactly | T |
| FR-009-02 | JSON with schema identifier `pecha.export/1` and documented schema | M | Validates against published schema | T |
| FR-009-03 | Each record: image id, filename, SHA-256, method id and version, parameters, measurements, UTC ISO-8601 timestamp, application version, numerical library versions | M | Field checklist | T |
| FR-009-04 | Scope selectable: current image, selection, or all; content selectable: statistics, histograms, ROIs, metadata | M | Demonstrated | D |
| FR-009-05 | Export runs in background, writes atomically, confirms overwrite, and is logged | M | Kill-during-export test | T |
| FR-009-06 | Text cells beginning with `=`, `+`, `−`, `@` are neutralised to prevent spreadsheet formula injection | S | Hostile filename test | T |

#### FR-010 Background processing

| ID | Requirement | Pri | Acceptance criterion | Ver |
| --- | --- | --- | --- | --- |
| FR-010-01 | Any operation expected to exceed 50 ms shall run off the GUI thread | M | Event-loop watchdog reports no stall > 100 ms in integration runs | T |
| FR-010-02 | Task Coordinator provides priorities (interactive, normal, background), bounded concurrency (default min(4, cores−1), at least 1), memory-based admission control, progress, cancellation | M | Unit and stress tests | T |
| FR-010-03 | Workers shall not import or touch QtWidgets/QtGui; results return via signals as immutable objects | M | import-linter rule enforced in CI | T |
| FR-010-04 | Worker exceptions caught, logged with traceback and task id; task marked Failed; application continues | M | Fault injection | T |
| FR-010-05 | Tasks panel lists queued, running and finished tasks with progress and cancel | M | GUI test | T |
| FR-010-06 | Shutdown cancels tasks gracefully, waits up to 5 s, then abandons without corrupting data | M | Shutdown test | T |

#### FR-011 Activity console

| ID | Requirement | Pri | Acceptance criterion | Ver |
| --- | --- | --- | --- | --- |
| FR-011-01 | Display records from the real logging infrastructure: timestamp (local, ms), severity, source, message | M | Every logged event appears | T |
| FR-011-02 | Severity shown by colour and text label, never colour alone | M | Accessibility check | I |
| FR-011-03 | Filter by minimum severity and source; text search with highlight and next/previous | M | GUI test | T |
| FR-011-04 | Auto-scroll with pause/resume; buffered new lines counted while paused | M | GUI test | T |
| FR-011-05 | Copy selected lines; export as text or JSON Lines; clear visible history (file log unaffected) | M | Demonstrated | D |
| FR-011-06 | Console is read-only: no command input, no shell, no evaluation | M | Design inspection | I |
| FR-011-07 | In-memory ring buffer of 50,000 records; sustained 5,000 messages/s shall not stall the GUI > 100 ms (batched flush at 10 Hz) | M | Flood test | T |
| FR-011-08 | Rotating file log in the XDG state directory, 5 MB × 5 files | M | Rotation test | T |

#### FR-012 Preferences

| ID | Requirement | Pri | Acceptance criterion | Ver |
| --- | --- | --- | --- | --- |
| FR-012-01 | Persist theme, window geometry and dock state, panel visibility and arrangement, thumbnail size, default zoom behaviour, console options, recent projects, reduced-motion | M | Restart restores all | T |
| FR-012-02 | Settings are validated on read; corrupt values fall back to defaults with a warning | M | Corrupt-settings test | T |
| FR-012-03 | Restored geometry is clamped to currently available screens | M | Monitor-change test | T |
| FR-012-04 | Preferences dialog applies changes live; Reset to Defaults available | M | Demonstrated | D |

#### FR-013 Dashboard shell and navigation

| ID | Requirement | Pri | Acceptance criterion | Ver |
| --- | --- | --- | --- | --- |
| FR-013-01 | QMainWindow with navigation, browser and console docks; each dock closable, floatable, restorable from View; Reset Layout | M | GUI test | T |
| FR-013-02 | Menus and primary toolbar per §4 of Rev 1.0; actions disabled when not applicable; tooltips and standard shortcuts | M | Action-state matrix test | T |
| FR-013-03 | Navigation sections (Projects, Image Library, Analysis, Tasks, Settings, About) switch their panels | M | GUI test | T |
| FR-013-04 | Information tabs: Overview, Metadata, Statistics, Histograms, ROI Measurements | M | GUI test | T |
| FR-013-05 | Status bar: pointer coordinates, zoom, active task count, project dirty marker | M | GUI test | T |
| FR-013-06 | Run Analysis dialog selects scope and analyses; Cancel Task cancels the selected or most recent task | M | GUI test | T |

#### FR-014 Undo and redo

| ID | Requirement | Pri | Acceptance criterion | Ver |
| --- | --- | --- | --- | --- |
| FR-014-01 | Edit menu Undo/Redo via QUndoStack for ROI create, edit, delete and asset add/remove; depth ≥ 100; cleared on project close | S | Command tests | T |

#### FR-015 Accessibility, internationalisation, desktop integration

| ID | Requirement | Pri | Acceptance criterion | Ver |
| --- | --- | --- | --- | --- |
| FR-015-01 | Full keyboard operability with visible focus and logical tab order | M | Keyboard-only walkthrough of UC-01..UC-06 | T |
| FR-015-02 | All user-visible strings wrapped for translation; English shipped | M | Lint check for untranslated literals | T |
| FR-015-03 | Bangla text renders correctly (conjuncts, ঁ, ও) in splash, title bar and About | M | Screenshot test | T |
| FR-015-04 | Light and dark themes plus follow-system; text contrast ≥ 4.5:1 | M | Contrast audit | I |
| FR-015-05 | Desktop entry (Name পেঁচা, ASCII executable `pecha`), icons 16–512 px plus SVG, MIME type for `.pechaproj` | M | Double-click opens project on Tier 1 | T |
| FR-015-06 | HiDPI with integer and fractional scaling | M | 100%, 150%, 200% tests | T |
| FR-015-07 | Accessible names for key controls (QAccessible) | S | Orca smoke test | T |
| FR-015-08 | Run under X11 and Wayland sessions | M | CI and manual matrix | T |

### 5.4 Non-functional requirements

| ID | Requirement | Measure | Ver |
| --- | --- | --- | --- |
| NFR-001 | GUI responsiveness | No event-loop stall > 100 ms during import or analysis; input latency P99 < 50 ms | A |
| NFR-002 | Numerical precision | Source dtype preserved; integer statistics exact; float64 accumulators | T |
| NFR-003 | Source immutability | Sources opened read-only; checksums unchanged in all tests | T |
| NFR-004 | Persistence | All project state survives restart; round-trip test on every entity | T |
| NFR-005 | Corrupt input tolerance | ≥ 50-file malformed corpus and fuzz runs produce zero crashes | T |
| NFR-006 | Missing assets | Detected at open (stat only, ≤ 1 s for 2,000 assets) and on access; reported in status and log | T |
| NFR-007 | Recoverability | RPO ≤ autosave interval (default 2 min); recovery offer ≤ 5 s after open | T |
| NFR-008 | Modularity | Layer rules enforced in CI; no import cycles; every module has unit tests | I/T |
| NFR-009 | Error recording | 100% of worker exceptions logged with traceback and task id | T |
| NFR-010 | Memory | Peak RSS ≤ 2 GB analysing 100 MP 16-bit RGB; image cache default 1 GB LRU; < 5% growth over an 8-hour soak | A |
| NFR-011 | Provenance | Every result stores source checksum, method, version, parameters | T |
| NFR-012 | Keyboard navigation | Every function reachable without a pointer | T |
| NFR-013 | Reduced motion | No animation when enabled | T |
| NFR-014 | Packaging | Clean-install smoke test on each Tier 1 target per release candidate | T |
| NFR-015 | Startup | SC-01 | A |
| NFR-016 | Scalability | 2,000-asset project usable ≤ 3 s after open (lazy thumbnails) | A |
| NFR-017 | Compatibility | X11 and Wayland; HiDPI; Tier 1 and 2 targets | T |
| NFR-018 | Maintainability | Cyclomatic complexity ≤ 15 per function; public APIs fully typed | I |
| NFR-019 | Usability | 5 representative users; ≥ 4 complete UC-01..UC-06 unaided within 15 minutes | A |
| NFR-020 | Privacy | Application opens no network sockets (verified by test under denied-network namespace) | T |
| NFR-021 | Project portability | Copy-mode projects relocate between machines unmodified (relative paths) | T |
| NFR-022 | Backward compatibility | Every v1.x release opens projects from all earlier v1.x releases | T |
| NFR-023 | Observability | Every task logs start, end, duration and outcome | T |

## 6. Software Architecture

### 6.1 Principles

1. **Domain first.** Numerical and project logic is plain Python and NumPy, testable without a display.
2. **Dependency inversion.** Inner layers define ports (Python `Protocol` classes); outer layers implement them.
3. **Single writer.** Domain state is mutated on the GUI thread only; workers return immutable results (ADR-021).
4. **Non-destructive by construction.** Source files are only ever opened read-only; this is enforced in one infrastructure class, not by convention.
5. **Fail small.** Every file, task and panel fails independently and visibly; nothing fails silently.
6. **Measure, don't guess.** Performance budgets (§5.4) are verified by automated benchmarks in CI.
7. **Replace by interface.** Readers, histogram renderer, storage and settings can change without touching callers.

### 6.2 Layers and dependency rules (ADR-016)

| Layer | Contains | May depend on | Must not depend on |
| --- | --- | --- | --- |
| Domain | Entities, value objects, domain errors, ports, pure analysis algorithms (statistics, histogram, ROI math) | Python stdlib, NumPy | Qt, Pillow, tifffile, filesystem, any other layer |
| Application | Services and use cases: ProjectService, ImportService, AnalysisService, ExportService, SettingsService, TaskCoordinator, LoggingService | Domain; QtCore only (signals, QThreadPool, QTimer) | QtWidgets, QtGui, infrastructure implementations |
| Infrastructure | Adapters: image readers, metadata extractor, thumbnail generator, project store, lock manager, QSettings store, log handlers, exporters, path guard | Domain, Application ports, third-party libraries | Presentation |
| Presentation | Main window, docks, viewer, panels, dialogs, models, theme, splash | Application, Domain (read-only views) | Infrastructure (reached only through the composition root) |
| Composition root | `pecha.app`: constructs adapters, injects them into services and the main window | All layers | – |

The rules are enforced in CI with **import-linter** contracts: layers contract, "domain is Qt-free", "workers do not import QtWidgets/QtGui", and "no import cycles". A violation fails the build.

### 6.3 Repository and package layout

```text
pecha/
  pyproject.toml            # metadata, tool config (ruff, mypy, pytest, import-linter)
  requirements.lock         # hash-pinned (pip-compile --generate-hashes)
  src/pecha/
    __main__.py  app.py     # entry point, composition root, bootstrap stages
    domain/                 # entities, value_objects, errors, ports, analysis/{statistics,histogram,roi}
    application/            # services, use_cases, task_coordinator, dto, events
    infrastructure/
      imaging/              # reader_pillow, reader_tiff, reader_png16, metadata, thumbnails, cache
      persistence/          # manifest_codec, project_store, atomic_io, lock, journal, path_guard, migrations
      settings/  logging/  export/  paths/
    presentation/
      qt/                   # PySide6/PyQt6 import shim (ADR-001R)
      main_window/  splash/  docks/  viewer/  panels/  dialogs/  models/  theme/  resources/
  tests/  unit/ integration/ gui/ performance/ recovery/ data/ (golden, corpus)
  docs/   adr/ architecture/ format/ user/
  packaging/  pyinstaller/ deb/ appimage/ desktop/
  tools/  dataset generation, benchmarks, release scripts
```

### 6.4 Concurrency and memory model (ADR-008, 018, 021)

**Threads.** The GUI thread renders and handles input. A single `QThreadPool` owned by the **Task Coordinator** runs `QRunnable` workers. NumPy, Pillow and tifffile release the GIL during heavy work, so threads give real parallelism for v1.0. Processes are deferred (R-09).

**Task lifecycle.** `Queued → Running → (Succeeded | Failed | Cancelled)`, with `Cancelling` as a transitional state. Each task has an id, kind, priority, progress (0–1 with message), cancel token (`threading.Event`), and an estimated peak memory.

**Admission control.** A task starts only if `running_memory_estimate + task_estimate ≤ budget` (default budget: 50% of available RAM, capped at 8 GB). Oversized single tasks run alone. This bounds memory as required by FR-010-02 and NFR-010.

**Cancellation.** Workers poll the token at tile or row-band boundaries (target latency ≤ 500 ms); cancelled tasks release buffers and delete temporary files.

**Results.** Workers return frozen dataclasses or read-only arrays through a queued signal. The owning service applies them to domain state on the GUI thread. Widgets are never referenced from workers.

| Task kind | Priority | Typical cost | Peak memory estimate | Cancellable |
| --- | --- | --- | --- | --- |
| Autosave journal | Background | < 50 ms | < 10 MB | No |
| Import file | Normal | 0.1–2 s | decoded size × 1.5 | Yes |
| Thumbnail | Background | 50–300 ms | decoded size × 1.2 | Yes |
| Metadata | Normal | < 50 ms | < 20 MB | Yes |
| Display image / tiles | Interactive | 50–500 ms | output size × 2 | Yes |
| Statistics and histograms | Normal | 0.1–15 s | one tile band × 3 | Yes |
| ROI measurement | Interactive | < 100 ms | ROI size × 3 | Yes |
| Export | Normal | 0.1–10 s | < 100 MB | Yes |

**Event-loop watchdog.** In debug and CI builds, a `QTimer` heartbeat records any gap > 100 ms with the current stack, supporting NFR-001 verification.

### 6.5 Image reading subsystem (ADR-006R)

All decoding is behind one port so backends can be selected per format and replaced independently.

```python
class ImageReader(Protocol):
    def probe(self, path: Path) -> ImageProbe: ...       # header only: format, width, height, dtype, channels, frames
    def read(self, path: Path, *, region: Rect | None = None,
             frame: int = 0, cancel: CancelToken) -> ImageData: ...
    def read_metadata(self, path: Path) -> ImageMetadata: ...

@dataclass(frozen=True)
class ImageData:
    array: np.ndarray        # read-only; shape (H, W) or (H, W, C); native dtype
    channel_names: tuple[str, ...]; color_model: str; has_alpha: bool
    source_bit_depth: int;   icc_profile: bytes | None
```

**Bit-depth guard.** After decoding, the reader asserts that the array dtype matches the header-declared sample format and bit depth. A mismatch (for example a 16-bit RGB PNG silently reduced to 8-bit) raises `ImageDecodeError` instead of producing wrong numbers. Spike S-01 confirms backend behaviour on real files.

| Source | Backend | In-memory representation | Notes |
| --- | --- | --- | --- |
| 8-bit gray, RGB, RGBA (PNG, JPEG, BMP, WebP) | Pillow | uint8, (H, W) or (H, W, C) | Lossy formats analysed as decoded |
| 16-bit gray PNG | Pillow or PNG16 backend | uint16 |  |
| 16-bit RGB(A) PNG | PNG16 backend (pypng or imagecodecs) | uint16 (H, W, C) | Pillow down-conversion forbidden by the guard |
| TIFF: uint8, uint16, int32, float32, float64; any channel count; strips or tiles | tifffile | native dtype | First page only (FR-003-12) |
| Palette | Pillow | RGB(A) uint8 | Expansion recorded in metadata |
| 1-bit | Pillow | uint8 with values 0/1 | `source_bit_depth = 1` |
| CMYK (JPEG, TIFF) | Pillow or tifffile | uint8 four channels, analysed natively | Display uses an approximate RGB conversion, flagged in the UI |

**Region reads.** Tiled or striped TIFF and row-oriented PNG backends support `region` so statistics stream in bands. Formats without random access (JPEG, WebP, BMP) decode fully within D-03 limits and are sliced as views.

**Coordinate system.** The canonical coordinate system is the stored pixel grid with origin at the top-left, x to the right, y downward, integer indices. EXIF orientation is metadata only; the viewer may apply it for display (FR-005-08) and converts pointer positions back to stored coordinates.

### 6.6 Module catalogue

| Module | Layer | Responsibility | Principal interface |
| --- | --- | --- | --- |
| Application Bootstrap / Composition Root | App | Staged initialisation, dependency wiring, session restore | `Bootstrap.run(progress)` |
| Splash Manager | Presentation | Splash, animation, reduced-motion, hand-off | `SplashManager.show(), advance(stage)` |
| Main Window | Presentation | Docks, menus, toolbar, actions, layout restore | `MainWindow` (QMainWindow) |
| Project Service | Application | Project lifecycle, dirty tracking, recent list, recovery orchestration | `ProjectRepository` port |
| Project Store | Infrastructure | Manifest codec, atomic I/O, lock, journal, migrations | implements `ProjectRepository` |
| Image Import Service | Application | Import pipeline orchestration, duplicate policy, summary | `ImportService.import_paths()` |
| Image Reader backends | Infrastructure | Probe, decode, metadata | `ImageReader` port |
| Image Model | Presentation | Qt item model for assets, filter proxy, status roles | `AssetListModel` |
| Thumbnail Generator | Infrastructure | Thumbnails and on-disk cache | `ThumbnailPort` |
| Image Cache | Infrastructure | Byte-bounded LRU of decoded arrays | `ImageCache` |
| Image Viewer | Presentation | QGraphicsView, overlays, interaction | `ViewerWidget` |
| Display Pipeline | Presentation + Domain | Window/level, channel mapping, tiles | `DisplayTransform` |
| Analysis Engine | Domain | Statistics, histograms, ROI measurement (pure functions) | `compute_statistics()` etc. |
| Analysis Service | Application | Run coordination, provenance, staleness | `AnalysisService.run()` |
| Histogram Renderer | Presentation | QPainter chart widget | `HistogramView` |
| ROI Manager | Application + Presentation | ROI state, edit commands, measurement triggers | `RoiService`, `RoiOverlay` |
| Task Coordinator | Application | Pool, priorities, admission, cancel, progress | `TaskCoordinator.submit()` |
| Activity Console | Presentation | Log model, filters, search, export | `ConsoleDock` |
| Logging Service | Application + Infrastructure | Handlers, Qt bridge, ring buffer, file rotation | `LogBridge` |
| Export Service | Application | CSV/JSON assembly and writing | `ExporterPort` |
| Settings Service | Application | Typed settings, defaults, validation | `SettingsPort` |
| Path Guard | Infrastructure | Safe project-relative path resolution | `resolve_in_project()` |
| Undo Manager | Application | QUndoStack integration | `UndoService` |
| Theme Manager | Presentation | Tokens, palette, stylesheet, icons | `ThemeManager.apply()` |

### 6.7 Statistical conventions (normative, ADR-019)

| Topic | Convention |
| --- | --- |
| Values analysed | Stored sample values in native dtype; no gamma, colour conversion or scaling |
| Minimum, maximum | Exact over finite samples |
| Mean | Integer data: exact integer sum (Python int / uint64; 500 MP × 65,535 ≈ 3.3×10¹³ fits) divided in float64. Float data: float64 with pairwise accumulation per tile and Chan merging |
| Standard deviation | Population (ddof = 0). Integer data: variance from exact integer sums of x and x² (histogram moments), avoiding cancellation. Float data: Chan parallel algorithm. Sample deviation (ddof = 1) is an export option |
| Median | Odd count: middle value. Even count: mean of the two middle values (NumPy convention). Integer data: exact from cumulative histogram. Float data: exact selection when within memory budget, otherwise two-pass histogram refinement with error ≤ 1e-6 of range and an `approximate` flag |
| Luminance | RGB: Y = 0.2126 R + 0.7152 G + 0.0722 B on stored values (Rec. 709 weights, no linearisation), rounded half-up to the native integer range so statistics and histogram agree. Float: unrounded float64 |
| Alpha | Straight (non-premultiplied); reported as its own channel; colour channels analysed over all pixels |
| NaN, Inf | Excluded; `nan_count` and `inf_count` reported; per-channel N is the finite sample count |
| Pixel count | Width × height; per-channel finite sample count reported separately |
| Determinism | Results independent of thread count: tiles merged in fixed index order |
| Display precision | Six significant digits in the UI; full round-trip precision in exports |
| Orientation | Analysis uses the stored pixel grid; EXIF orientation is ignored |

### 6.8 Viewer and display pipeline (ADR-007, ADR-024)

- **Scene.** `QGraphicsScene` holds an image item (single pixmap up to 50 MP; `TiledImageItem` above), ROI items with handles, optional pixel-grid overlay and pin marker.
- **Separation.** Analysis reads the source array; display reads a derived 8-bit image. The display window never changes a statistic.
- **Conversion.** A worker applies `DisplayTransform` (window/level, channel mapping, alpha handling) and builds a `QImage` (thread-safe). The GUI thread converts to `QPixmap` (not thread-safe) and swaps it in.
- **Tiling.** Above 50 MP a pyramid of 2× area-averaged levels with 512 px tiles is built in the background; visible tiles are fetched on demand into a 256 MB LRU tile cache, with a low-resolution placeholder while loading.
- **Rendering.** Smooth transformation below 200%, nearest-neighbour above; no resampling of source data.
- **Pixel inspector.** Reads values from the source array (or a one-pixel region read), never from the display image.
- **ICC.** v1.0 displays assuming sRGB and shows "ICC profile present, not applied". Colour-managed display is a Could for v1.1.

### 6.9 Key sequences

**Import.**

1. Presentation passes paths and mode to `ImportService`.
2. For each file a task runs: validate (existence, regular file, size, signature) → probe (pixel-count guard) → streaming SHA-256.
3. On the GUI thread: duplicate check against the asset index; prompt if needed.
4. Worker: copy to `assets/<asset_id>/` via temp name and rename (copy mode) or record fingerprint (link mode); extract metadata.
5. GUI thread registers the asset (single writer), marks the project dirty, emits `asset_added`.
6. A background thumbnail task runs; the browser updates the row when it completes.

**Analysis.**

1. User selects scope and runs analysis; `AnalysisService` creates one task per asset.
2. Worker streams bands through `compute_statistics`/`compute_histogram` with cancel checks and progress.
3. The result DTO is returned; the GUI thread creates an `AnalysisRun` with provenance and writes the detail file atomically, then updates the manifest index.
4. Panels refresh via signals.

**Open project.**

1. Acquire lock → read manifest → schema validation → migration if older → journal check.
2. Stat-only verification of assets (Missing, Modified suspected).
3. Build models lazily; request thumbnails for visible rows only.

**Crash recovery.**

1. On start, the Project Service sees a stale lock and a journal newer than the manifest.
2. User chooses Recover, Discard, or Save Recovered As Copy.
3. Recover loads the journal snapshot, marks the project dirty, and logs the action.

### 6.10 Logging architecture (ADR-012)

- Logger names follow `pecha.<layer>.<module>`. `contextvars` attach `task_id`, `project_id`, `asset_id` to every record.
- Handlers: a rotating JSON Lines file handler (XDG state directory) and a Qt bridge handler that puts records on a thread-safe queue; a 100 ms `QTimer` drains the queue on the GUI thread into the console model (50,000-record ring buffer), so floods never stall the UI.
- The console uses `QAbstractTableModel` plus `QSortFilterProxyModel` for severity, source and text filters.
- Policy: DEBUG off by default (toggle); INFO for user-visible operations; WARNING for recoverable anomalies; ERROR for failed operations; CRITICAL for application-level failures.
- Privacy: home directory shown as `~`; GPS coordinates and file contents never logged; control characters in messages are escaped to prevent log injection.
- Crash capture: `sys.excepthook`, `threading.excepthook`, a Qt message handler, and `faulthandler` writing to the crash directory.

### 6.11 Bootstrap, settings, theming and internationalisation

**Bootstrap stages (each reports real progress to the splash):** 1 Qt application and HiDPI attributes → 2 paths and logging → 3 settings → 4 fonts, theme, translations → 5 service wiring → 6 main window construction (panels created lazily) → 7 session restore and recovery check → 8 ready.

**Settings.** Typed `Settings` dataclass over `QSettings` (INI, `~/.config`), versioned keys, validation, defaults. Window state saved with a layout version so incompatible layouts reset gracefully.

**Theming.** Design tokens (colour, spacing, radius, type scale) generate a `QPalette` and stylesheet for light, dark and follow-system modes. Icons are SVG and recoloured at runtime.

**Internationalisation.** `tr()` everywhere, Qt Linguist catalogues, locale-independent number formatting in exports. Bundled fonts: Noto Sans Bengali, a UI sans, Noto Sans Mono for the console (all OFL).

### 6.12 Error handling taxonomy

| Class | Examples | User presentation | Log level |
| --- | --- | --- | --- |
| `UserInputError` | Invalid project name | Inline message | INFO |
| `DataIntegrityError` | Manifest invalid, checksum mismatch, missing asset | Dialog with actions (Relink, Restore backup) | WARNING / ERROR |
| `ImageDecodeError`, `UnsupportedFormatError` | Truncated PNG, unknown format | Asset status Failed with message | WARNING |
| `ResourceLimitError` | Image above limit, out of memory, disk full | Dialog with remedy | ERROR |
| `TaskCancelled` | User cancel | Status Cancelled, not an error | INFO |
| `InternalError` | Programming defect | Crash dialog with diagnostics to copy | CRITICAL |

Allocation sites in workers catch `MemoryError` and convert it to `ResourceLimitError`, leaving the application running.

## 7. Data Model and Persistence

### 7.1 Project directory layout (ADR-014)

```text
MyProject/
├── MyProject.pechaproj        # manifest: JSON, schema-validated, commit point
├── MyProject.pechaproj.bak    # last known-good manifest
├── assets/                    # copy-mode images: assets/asset_000001/<original filename>
├── thumbnails/                # regenerable cache keyed by checksum and spec version
├── analysis/
│   └── asset_000001/          # metadata.json, run_<analysis_id>.json, hist_<analysis_id>.npz
├── exports/                   # default export destination
└── .pecha/
    ├── lock.json              # advisory lock descriptor (§7.6)
    ├── journal/               # autosave snapshots (§7.5)
    └── trash/                 # assets pending deletion until the next successful Save
```

Per-asset folders keep the original filename (for humans) while preventing collisions. `asset_id` values are sequential per project, never reused, and recorded with the next-counter value in the manifest.

### 7.2 Entities (persisted unless marked runtime)

| Entity | Fields |
| --- | --- |
| **Project** | project\_id (UUIDv4), name, created\_at, updated\_at (UTC ISO 8601), schema\_version (integer), created\_with\_version, saved\_with\_version, settings {default\_storage\_mode, thumbnail\_size}, asset\_counter, assets\[\], rois\[\], analysis\_index\[\] |
| **ImageAsset** | asset\_id, filename, storage\_mode (copy \| link), project\_path (relative, copy mode), source\_path (absolute; informational for copy mode, authoritative for link mode), format, width, height, channels, dtype, source\_bit\_depth, color\_mode, has\_alpha, icc\_present, file\_size, mtime\_ns, checksum (SHA-256 hex), imported\_at, status, warnings\[\] |
| **AnalysisRun** | analysis\_id (UUIDv4), asset\_id, asset\_checksum, roi\_id (nullable), method (id) and method\_version, parameters (object), results\_ref (relative path) plus summary, started\_at, completed\_at, duration\_ms, status (Succeeded \| Failed \| Cancelled), error, software\_version, library\_versions |
| **RegionOfInterest** | roi\_id, asset\_id, name, x, y, width, height, created\_at, updated\_at (measurements are AnalysisRuns with roi\_id set) |
| **BackgroundTask** (runtime) | task\_id, kind, state, priority, progress, message, created\_at, started\_at, finished\_at, error, cancel token |
| **LogEvent** (runtime) | ts\_utc, level, logger, message, task\_id, project\_id, asset\_id, exception text |

### 7.3 Provenance and result storage

Every AnalysisRun stores the SHA-256 of the source it was computed from, the method id and version, all parameters, the application version, and versions of NumPy, Pillow, tifffile and Qt. Large results (histograms) are stored in `analysis/<asset_id>/` as `.npz`; the manifest holds only an index and scalar summaries. A run whose `asset_checksum` differs from the asset's current checksum is **stale** and is shown as such, never silently reused (FR-007-08).

### 7.4 Manifest format (excerpt)

```json
{
  "format": "pecha.project",
  "schema_version": 1,
  "project_id": "7b0c3c0e-5b2a-4a5e-9f0e-6c1d2f3a4b5c",
  "name": "MyProject",
  "created_at": "2026-12-11T09:30:00Z",
  "updated_at": "2026-12-11T10:05:41Z",
  "saved_with_version": "1.0.0",
  "settings": { "default_storage_mode": "copy", "thumbnail_size": 128 },
  "asset_counter": 2,
  "assets": [
    { "asset_id": "asset_000001", "filename": "scan_01.tif", "storage_mode": "copy",
      "project_path": "assets/asset_000001/scan_01.tif", "format": "TIFF",
      "width": 4096, "height": 3072, "channels": 3, "dtype": "uint16",
      "checksum": "sha256:…", "status": "ready" }
  ],
  "rois": [ { "roi_id": "…", "asset_id": "asset_000001", "name": "ROI 1", "x": 120, "y": 80, "width": 256, "height": 256 } ],
  "analysis_index": [ { "analysis_id": "…", "asset_id": "asset_000001", "method": "stats.basic", "results_ref": "analysis/asset_000001/run_….json" } ]
}
```

The JSON Schema and a field-by-field format specification are published in `docs/format/` and shipped with the product (supports NFR-021 and third-party tooling).

### 7.5 Atomic writes, autosave journal and recovery (ADR-020)

**Commit protocol.** The manifest is the single commit point. Auxiliary files (copied assets, analysis details) are written first under unique names; orphans are harmless and are garbage-collected by Save As and a "Verify Project" command.

1. Serialise canonical JSON (sorted keys, 2-space indent, UTF-8) and validate against the schema.
2. Write to `MyProject.pechaproj.tmp-<pid>` in the same directory; `flush` and `fsync`.
3. Copy the current manifest to `.bak` through a temp file and rename.
4. `os.replace(tmp, manifest)`.
5. `fsync` the directory.

**Journal.** While dirty, a background task writes a full manifest snapshot to `.pecha/journal/journal-<seq>.json` every 120 s using the same atomic procedure. The three most recent are kept. A successful Save or a clean Close deletes the journal. The manifest is never touched by autosave.

**Recovery decision.** On open: if the lock is stale (§7.6) and a journal is newer than the manifest, offer Recover, Discard, or Save Recovered As Copy. If the manifest is invalid and `.bak` is valid, offer Restore Backup. Every decision is logged.

**Failure points tested by fault injection:** before temp write, mid-write, after write before fsync, after temp before rename, after rename before directory fsync, and during journal write.

### 7.6 Project lock

On open, the application creates `.pecha/lock.json` (pid, hostname, start time, application version) and takes an advisory `flock` on it, held for the process lifetime. If the file exists but the `flock` can be acquired, the previous process died: the lock is **stale** and recovery logic runs. If the `flock` is held, a second instance offers read-only open or cancel. Network file systems with unreliable `flock` are unsupported for write access (documented); the pid/hostname heuristic is used only to warn.

### 7.7 Schema validation and migration (ADR-022)

- Manifests validate against JSON Schema 2020-12 (`jsonschema`) before use. Limits: file size ≤ 64 MB, nesting depth ≤ 32, string length ≤ 4,096.
- `schema_version` is an integer. Newer than supported: refuse with an upgrade message. Older: back up to `MyProject.pechaproj.v<N>.bak`, apply pure forward migrations `migrate_vN_to_vN+1(dict) -> dict`, validate, and mark dirty.
- Unknown keys under the `x-` prefix are preserved on round trip for forward compatibility.
- Each released schema version ships a fixture project; CI migrates every fixture to head.

### 7.8 Link mode integrity and relinking

Link-mode assets store size, `mtime_ns` and SHA-256. On open, a stat-only pass marks assets Missing or Modified (suspected). On first access of a suspected-modified asset a background task recomputes the checksum. If it differs the asset becomes **Modified externally**, its analysis runs become stale, and the user chooses Accept New Version, Relink Elsewhere, or Remove. The **Relink wizard** accepts a folder, matches by filename and size, verifies the checksum, and relinks in batch. Link-mode sources are never written, moved or deleted by Pecha.

### 7.9 Path safety

All stored project paths are relative, POSIX-style, NFC-normalised. `resolve_in_project(root, rel)` rejects absolute paths, `..` segments, NUL and backslash, resolves with `realpath`, and requires the result to remain inside the project root; symlinks that leave the root are rejected. Copy-mode reads open files with `O_NOFOLLOW` where possible and `fstat` after open to avoid check-then-use races.

### 7.10 Caches and standard locations

| Item | Location | Notes |
| --- | --- | --- |
| Settings | `~/.config/<org>/Pecha.conf` | QSettings INI |
| Logs | `~/.local/state/pecha/logs/` | JSON Lines, rotating |
| Crash reports | `~/.local/state/pecha/crash/` | Local only; user decides whether to share |
| Thumbnails | `<project>/thumbnails/` | Regenerable; key = checksum + size + generator version |
| Decoded-array cache | Memory | Byte-bounded LRU (default 1 GB) |
| Tile cache | Memory | 256 MB LRU |

## 8. Security and Privacy

### 8.1 Trust boundaries and threat model

Untrusted inputs: image files, project manifests and other project files, filenames, and EXIF text. The application runs unprivileged, offline, with no network access.

| ID | Threat | Mitigation | Residual risk |
| --- | --- | --- | --- |
| T-01 | Hostile image: decoder memory corruption, decompression bomb | Pixel-count guard before decode; current Pillow/libtiff/libwebp; fuzzing; memory admission control; failure isolation per task | Decoding is in-process; subprocess sandbox considered for v1.x |
| T-02 | Hostile manifest: traversal, giant or deeply nested JSON | Schema validation, size and depth limits, path guard; no `pickle`, `eval`, `exec`, unsafe YAML | Low |
| T-03 | Symlink or TOCTOU tricks inside project folders | `realpath` containment, `O_NOFOLLOW`, `fstat` after open | Low |
| T-04 | Spreadsheet formula injection via filenames in CSV | Neutralise leading `=`, `+`, `-`, `@` (FR-009-06) | Low |
| T-05 | Log injection or sensitive data in logs | Escape control characters; redact home path; never log GPS or content | Low |
| T-06 | Vulnerable dependencies | Hash-pinned lockfile, weekly `pip-audit`, SBOM, 7-day patch target for critical CVEs | Medium |
| T-07 | Tampered distribution | Signed artifacts (GPG), published SHA-256 sums, container-based reproducible builds | Low |
| T-08 | Concurrent writers corrupting a project | `flock` lock and atomic writes | Low |
| T-09 | Privacy leak of location through exports | Metadata export is opt-in; GPS shown with an explicit warning | Low |
| T-10 | Resource exhaustion by oversized inputs | Size limits (D-03), memory budget, cancellable tasks | Low |

### 8.2 Secure engineering controls

- Ruff security rules (S) and Bandit run in CI; `subprocess` with `shell=True`, `eval`, `exec`, `pickle` and `yaml.load` are banned by lint.
- Temporary files are created with restrictive permissions in the destination directory; the process umask is respected for user data.
- The test suite includes a network-denied run proving no sockets are opened (NFR-020).
- Third-party licence and vulnerability review is a gate in the release checklist (§16).

### 8.3 Privacy statement (D-08)

Pecha collects no telemetry, performs no network communication, and sends no data to the vendor. Logs and crash reports stay on the user's machine. The EULA and user guide state this explicitly.

## 9. Quality Assurance Plan

### 9.1 Test levels

| Level | Scope | Tooling | Owner |
| --- | --- | --- | --- |
| Unit | Domain algorithms, models, codecs, path guard, settings, exporters | pytest, Hypothesis | SE, QA |
| Property | Tiling and thread-count invariance of statistics; ROI equals slice; manifest round trip; path guard rejects all traversal forms | Hypothesis | QA |
| Integration | Import pipeline, project persistence, analysis runs, task coordination, logging bridge | pytest with temporary directories and real readers | SE, QA |
| GUI | Splash, docks, toolbar, selection, zoom/pan, ROI, histograms, console filtering | pytest-qt on offscreen and Xvfb | QA |
| Performance | SC-01..SC-03, NFR-010, NFR-016 | pytest-benchmark, scripted scenarios on Ref-H | QA |
| Recovery and fault injection | Kill at defined injection points; corrupt manifests; missing assets; full disk | Custom harness (`os._exit` at hooks), 1,000 randomised runs | QA |
| Fuzzing | Readers, metadata parsers, manifest loader | Atheris or Hypothesis with mutation corpora | SE |
| Packaging | Clean install and launch on Tier 1 and 2 targets | Containers plus Xvfb smoke tests | DO, QA |
| Usability / UAT | UC-01..UC-06 with representative users | Moderated sessions | PO, UX |

### 9.2 Quality gates

| Gate | Threshold |
| --- | --- |
| Pull request | Ruff lint and format clean; mypy strict on domain and application; unit and integration tests green; import-linter green; no new Bandit findings |
| Coverage | Domain ≥ 90%, application ≥ 85%, infrastructure ≥ 80%, presentation ≥ 60%, overall ≥ 80% |
| Mutation testing (Should) | Analysis engine mutation score ≥ 80% |
| Nightly | Full suite plus performance benchmarks with regression alert at > 10% slowdown |
| Release candidate | All gates plus recovery suite, 8-hour soak, packaging matrix, licence audit |

### 9.3 Test environments

Automated: Ubuntu 22.04 and 24.04 containers with Xvfb (xcb) and offscreen. Manual matrix per release candidate: Ubuntu 22.04 GNOME (X11 and Wayland), Ubuntu 24.04 GNOME Wayland, Debian 12 KDE, current Fedora GNOME, each at 100% and 200% scaling, on Ref-H and Min-H.

### 9.4 Golden datasets and numerical validation (D-11)

| Set | Content | Purpose |
| --- | --- | --- |
| G-01 Synthetic analytic | Constant, horizontal ramps (8-bit, 16-bit), two-value checkerboards, seeded random fields, float32 with NaN and Inf, sizes 1×1, 1×N, N×1, odd dimensions, 24 MP and 100 MP generated on demand | Known-answer statistics and histograms |
| G-02 Format corner cases | Palette, 1-bit, 16-bit gray and RGB(A) PNG, RGBA, CMYK and progressive JPEG, EXIF-rotated, multi-page and tiled TIFF, float32/64 TIFF, LZW/Deflate/PackBits, lossless and animated WebP, BMP variants | Reader correctness and bit-depth guard |
| G-03 Hostile corpus | Truncated, zero-byte, wrong extension, absurd declared dimensions, corrupt EXIF/ICC, fuzz-derived samples (≥ 50 files) | NFR-005 |
| G-04 Real-world | At least 30 licence-cleared photographs and scientific-style images | Cross-validation and UAT |

**Oracles.** An independent reference script (NumPy float64, plus exact `fractions.Fraction` arithmetic on tiny images) generates expected values. G-04 results are cross-checked against ImageMagick `identify -verbose` and scikit-image. **Tolerances:** integer statistics bit-exact; float statistics ≤ 1e-9 relative error; histogram counts exact.

### 9.5 Defect management

| Severity | Definition | Release rule |
| --- | --- | --- |
| S1 Critical | Crash, data loss or corruption, source modification, or **any silently wrong numerical result** | Zero open |
| S2 Major | Feature unusable with no workaround | Zero open |
| S3 Minor | Workaround exists | ≤ 10 open, each documented in release notes |
| S4 Cosmetic | No functional impact | Backlog |

Triage runs twice weekly; S1 defects stop the sprint until a fix plan exists.

### 9.6 Entry and exit criteria

- **Test entry:** build is green on gates, feature flagged complete, test data available, acceptance criteria reviewed.
- **Beta exit:** no S1/S2, ≥ 90% of Must requirements verified, crash-free sessions ≥ 99.5%, usability target NFR-019 met.
- **Release exit:** §16 checklist complete.

## 10. Engineering Practices and CI/CD

### 10.1 Toolchain (ADR-025)

| Concern | Tool / policy |
| --- | --- |
| Language and runtime | Python 3.12 (one pinned minor version, bundled in the package) |
| Dependency management | `pip-tools` or `uv` producing a hash-pinned `requirements.lock`; direct and transitive licences reviewed |
| Lint and format | Ruff (lint, format, complexity C901 ≤ 15, security S rules) |
| Types | mypy strict on `domain` and `application`; typed public APIs elsewhere |
| Architecture rules | import-linter contracts (§6.2) |
| Tests | pytest, pytest-qt, Hypothesis, pytest-benchmark, coverage.py |
| Security | Bandit, `pip-audit`, SBOM generation |
| Hooks | pre-commit running Ruff, mypy (changed files) and secret scanning |
| Docs | Markdown in repository, built with MkDocs; ADRs in MADR format under `docs/adr/` |

### 10.2 Branching, review and commits

- **Trunk-based development.** `main` is always releasable and protected. Short-lived feature branches (≤ 3 days) merge by pull request.
- **Review.** At least one approving review; two for `domain/`, `infrastructure/persistence/` and `application/task_coordinator`. Authors cannot approve their own pull request. CODEOWNERS routes reviews.
- **Commits.** Conventional Commits (`feat:`, `fix:`, `perf:`, `docs:`, `test:`, `build:`); the changelog is generated from them.
- **Feature flags** keep incomplete work merged but inactive.
- **Release branches** `release/1.0` are cut at feature complete (M6); only fixes are cherry-picked.

### 10.3 CI/CD pipeline

| Stage | Trigger | Actions |
| --- | --- | --- |
| 1. Static | Every push | Ruff, mypy, import-linter, Bandit, licence check |
| 2. Unit and integration | Every push | pytest on Ubuntu 22.04 and 24.04 containers, coverage gates |
| 3. GUI | Pull request | pytest-qt offscreen and Xvfb |
| 4. Build | Pull request and `main` | PyInstaller onedir in the Ubuntu 22.04 build container; artifact smoke launch |
| 5. Nightly | Daily | Full suite, benchmarks (regression alert > 10%), fuzz run (30 min), `pip-audit` |
| 6. Release | Tag `v*` | Build all packages, SBOM, checksums, GPG signature, clean-install matrix |

Builds run inside pinned container images so they are reproducible. Failing a gate blocks merge; flaky tests are quarantined within one working day and fixed within one sprint.

### 10.4 Coding standards (summary)

- No blocking I/O or long computation in a slot or on the GUI thread; use the Task Coordinator.
- Every `QObject` has an explicit parent or owner; connections use method references, not lambdas that capture widgets.
- Domain code is pure: no globals, no clock or filesystem access except through ports.
- Exceptions derive from `PechaError` (§6.12); bare `except:` is forbidden; every swallowed exception is logged.
- User-visible strings use `tr()`; log messages are not translated.
- Public functions carry type hints and a docstring stating units, coordinate conventions and error behaviour.

### 10.5 Documentation deliverables

Architecture views (context, container, component) kept in `docs/architecture/`; ADRs for every significant decision; project file format specification; export schema specification; user guide; installation guide; release notes; third-party notices. Documentation changes are part of the Definition of Done.

## 11. Packaging, Release and Support

### 11.1 Build and packaging (ADR-015R)

- **PyInstaller onedir** built on Ubuntu 22.04 (glibc 2.35 floor). onefile is rejected: it conflicts with LGPL replaceability of Qt libraries and slows start-up by unpacking to a temporary directory.
- Only required Qt modules and plugins are collected (`xcb`, `wayland`, image formats, platform themes); unused modules are excluded. Size budget: ≤ 300 MB installed, ≤ 120 MB compressed download.
- Documented system dependencies verified on clean images: `libxcb-cursor0`, `libxkbcommon-x11-0`, `libegl1`, `libfontconfig1`.
- Nightly packaged builds start in Sprint 2 so packaging defects surface early (R-06).

### 11.2 Distribution artifacts

| Artifact | Priority | Notes |
| --- | --- | --- |
| `pecha-<ver>-linux-x86_64.tar.xz` | Must | Portable onedir bundle |
| `pecha_<ver>_amd64.deb` | Must | Installs to `/opt/pecha`, symlink `/usr/bin/pecha`, desktop entry, icons, MIME type, AppStream metainfo; declares system dependencies |
| AppImage | Should | Wraps the onedir bundle |
| Flatpak | Won't (v1.1) | Sandbox and portal work scheduled separately |
| `SHA256SUMS`, `.sig`, CycloneDX SBOM, `THIRD_PARTY_NOTICES` | Must | Published with every release |

### 11.3 Versioning and release process

Semantic Versioning. Pre-release tags `0.x` (alpha), `1.0.0-beta.N`, `1.0.0-rc.N`, then `1.0.0`. The version is shown in About, written to logs, and embedded in every export and project manifest.

**Release steps:** freeze scope (M6) → cut `release/1.0` → beta builds → RC builds → release readiness review (§16) → tag, sign, publish → post-release review. **Hotfixes** branch from the release tag, receive a patch version, and pass the full gate set.

### 11.4 Licence compliance deliverables

A machine-generated SBOM and a human-readable notices file list every bundled component with licence text. For LGPL components the product ships replaceable shared libraries (onedir), the licence text, and a written offer or link for corresponding source. EULA text is supplied by Legal by Sprint 10 (D-09).

### 11.5 Support and maintenance policy (targets)

- The current minor release receives security and S1/S2 fixes for 18 months after GA.
- Targets: S1 defect triage within 1 business day, fix plan within 5 business days.
- Known issues and workarounds are listed in release notes; the format specification guarantees v1.x projects open in all later v1.x releases (NFR-022).

## 12. Schedule and Milestones

### 12.1 Planning basis

Two-week sprints; Sprint 0 for initiation; 13 sprints (26 weeks) of planned work followed by a 4-week schedule reserve. The calendar below assumes a kickoff on **Monday 11 January 2027** and must be adjusted for local public holidays in Sprint 0. Planned completion of RC-final is **Friday 9 July 2027**; the committed GA date including reserve is **Friday 6 August 2027**.

### 12.2 Phases, deliverables, dependencies and acceptance

| Phase | Sprints | Deliverables | Depends on | Acceptance criteria |
| --- | --- | --- | --- | --- |
| P0 Initiation and discovery | S0 | Approved baseline; D-01..D-11 closed; spike reports S-01..S-05; repository and CI skeleton; wireframes and design tokens; dataset plan | Charter approval | Milestone M0 checklist; spike outcomes recorded as ADRs |
| P1 Foundation | S1 | Composition root, domain model, logging, settings, Task Coordinator, error framework, crash handler, enforced layer rules | P0 | Walking skeleton runs on Ubuntu 22.04; cancel and progress demonstrated; 1,000-task stress test passes; CI gates active |
| P2 Dashboard shell | S2 | Splash, main window, docks, navigation, theming, console UI, preferences persistence, nightly package build | P1 | FR-001, FR-011, FR-012, FR-013 criteria met |
| P3 Project management | S3–S4 | Manifest and schema, lifecycle, atomic writes, lock, autosave and recovery, recent projects, migration framework, reader port and chosen backends | P1, S-01 | All FR-002 criteria; ≥ 200 fault-injection runs pass |
| P4 Ingestion and visualisation | S5–S6 | Import pipeline, metadata, thumbnails, browser, viewer, display pipeline, drag-and-drop | P3 | FR-003, FR-004, FR-005 (Must), FR-006 criteria met |
| P5 Analysis engine | S7–S8 | Statistics and histogram engine, pixel inspector, AnalysisRun provenance, information tabs | P4 | FR-007, FR-008-01/02; SC-04 on G-01 and G-02 |
| P6 ROI and export | S9 | ROI manager and measurements, undo/redo, CSV/JSON export; scope freeze | P5 | FR-008, FR-009, FR-014 criteria met; release branch cut (M6) |
| P7 Hardening and performance | S10 | Large-image tiling, batch analysis, performance tuning, security review, fuzzing, packages, Beta 1 | P6 | SC-01..SC-03, NFR-010, NFR-016 met; packages install on Tier 1 |
| P8 Beta and QA | S11 | UAT and usability study, 8-hour soak, 1,000-run recovery suite, packaging matrix, documentation draft | P7 | Beta exit criteria (§9.6); RC1 |
| P9 Release preparation | S12 + reserve | Stabilisation, final documentation, licence audit, signing, release readiness review, GA | P8 | §16 checklist complete |

### 12.3 Technical spikes (time-boxed to 4 person-days each, Sprint 0)

| ID | Question | Exit criterion |
| --- | --- | --- |
| S-01 | Which backends decode 16-bit RGB(A) PNG and float/multi-channel TIFF at source precision? | Backend chosen per format; bit-depth guard demonstrated on G-02 |
| S-02 | Can PySide6 and PyInstaller onedir run on Ubuntu 22.04 and 24.04 under X11 and Wayland with documented dependencies? | Clean-container launch recorded; size measured |
| S-03 | Can a tiled `QGraphicsItem` display 100–500 MP images within the memory budget at ≥ 30 FPS? | Prototype benchmark report |
| S-04 | Custom QPainter histogram vs pyqtgraph at 65,536 bins | Decision recorded in ADR-017 |
| S-05 | Do Bangla text and the eye-glow animation render and perform correctly on Tier 1 targets and reduced-motion mode? | Reference screenshots and frame timings |

### 12.4 Sprint plan

| Sprint | Dates (2027) | Goal | Key deliverables |
| --- | --- | --- | --- |
| S0 | 11 Jan – 22 Jan | Initiate | Baseline approval, decisions, spikes, CI skeleton, wireframes |
| S1 | 25 Jan – 5 Feb | Foundation | Bootstrap, domain model, logging, settings, Task Coordinator |
| S2 | 8 Feb – 19 Feb | Dashboard shell | Splash, docks, theme, console, preferences |
| S3 | 22 Feb – 5 Mar | Projects I | Manifest, schema, create/open/save/close, atomic I/O, lock |
| S4 | 8 Mar – 19 Mar | Projects II | Autosave, recovery, recent, migration framework, reader port |
| S5 | 22 Mar – 2 Apr | Ingestion | Readers, metadata, import pipeline, thumbnails, browser |
| S6 | 5 Apr – 16 Apr | Viewer | Display pipeline, zoom/pan, selection sync, drag-and-drop |
| S7 | 19 Apr – 30 Apr | Statistics | Statistics engine, overview/metadata/statistics tabs |
| S8 | 3 May – 14 May | Histograms and inspection | Histogram engine and view, pixel inspector, AnalysisRun provenance |
| S9 | 17 May – 28 May | ROI and export | ROI manager, measurements, undo/redo, CSV/JSON export |
| S10 | 31 May – 11 Jun | Hardening | Tiled viewer, batch analysis, performance, security review, packages |
| S11 | 14 Jun – 25 Jun | Beta | UAT, soak, 1,000-run recovery suite, packaging matrix |
| S12 | 28 Jun – 9 Jul | Stabilise | Defect burn-down, documentation, licence audit |
| Reserve | 12 Jul – 6 Aug | Contingency | Slippage absorption, release readiness review, GA |

### 12.5 Milestones

| ID | Milestone | Date | Evidence |
| --- | --- | --- | --- |
| M0 | Baseline approved; decisions closed | 22 Jan 2027 | Signed §0.2; D-01..D-11 resolved |
| M1 | Walking skeleton | 5 Feb 2027 | App launches; logs, settings and tasks work; CI green |
| M2 | Dashboard alpha | 19 Feb 2027 | Splash and all docks functional |
| M3 | Projects alpha | 19 Mar 2027 | Create, save, reopen, recover demonstrated |
| M4 | Import and view | 16 Apr 2027 | UC-01, UC-02, UC-03 demonstrated |
| M5 | Analysis alpha | 14 May 2027 | UC-04 demonstrated; SC-04 on golden sets |
| M6 | Feature complete; release branch | 28 May 2027 | All Must requirements implemented |
| M7 | Beta 1 | 11 Jun 2027 | Signed packages install on Tier 1 |
| M8 | RC1 | 25 Jun 2027 | Beta exit criteria met |
| M9 | RC-final and readiness review | 9 Jul 2027 | §16 checklist substantially complete |
| M10 | General availability v1.0.0 | 6 Aug 2027 (commit), 23 Jul 2027 (target) | Release published |

### 12.6 Critical path

Decision D-01 and spikes S-01/S-02 → Foundation (Task Coordinator) → Project persistence and reader port → Import pipeline → Viewer → Statistics engine → ROI and export → Hardening → Beta → Release. Near-critical items: licensing review, large-image performance, packaging. The dashboard shell (P2), test infrastructure and documentation run in parallel and carry float.

## 13. Work Breakdown Structure, Estimates and Staffing

### 13.1 Team and capacity

Team as in §3.7 totals 5.5 FTE. Net capacity assumes 80% availability (leave, ceremonies, reviews): 5.5 × 5 days × 0.8 = 22 person-days (pd) per week, giving **572 pd over 26 weeks** and a further **88 pd in the 4-week reserve**. Staffing profile: UX is concentrated in S0–S2 and S10; QA starts in S1; DevOps peaks in S0–S2 and S10–S12; the technical writer joins in S9.

### 13.2 Work breakdown and effort (most-likely estimates, person-days)

| WBS | Work package | pd |
| --- | --- | --- |
| **1.0** | **Project management and governance** | **50** |
| 1.1 | Planning, reporting, ceremonies | 40 |
| 1.2 | Risk, change and stakeholder management | 10 |
| **2.0** | **Initiation and discovery** | **51** |
| 2.1 | Decision closure and ADR revisions | 6 |
| 2.2 | Spikes S-01..S-05 | 20 |
| 2.3 | Repository, CI skeleton, dev environment, build containers | 10 |
| 2.4 | Wireframes, design tokens, icons, artwork integration | 15 |
| **3.0** | **Foundation** | **44** |
| 3.1 | Package structure, composition root, bootstrap | 6 |
| 3.2 | Logging infrastructure and console model | 8 |
| 3.3 | Settings service | 5 |
| 3.4 | Task Coordinator (priorities, admission, cancel, progress) | 12 |
| 3.5 | Domain model, DTOs, validation | 8 |
| 3.6 | Error framework and crash handler | 5 |
| **4.0** | **Presentation shell** | **45** |
| 4.1 | Splash and animation | 8 |
| 4.2 | Main window, docks, menus, toolbar, actions, shortcuts | 14 |
| 4.3 | Navigation panel | 5 |
| 4.4 | Theming, fonts, i18n infrastructure | 8 |
| 4.5 | Activity console UI | 10 |
| **5.0** | **Project management** | **47** |
| 5.1 | Manifest schema, codec, validator, migration framework | 10 |
| 5.2 | Project service lifecycle | 12 |
| 5.3 | Atomic writes, backup, locking | 6 |
| 5.4 | Autosave and session recovery | 8 |
| 5.5 | Recent projects | 3 |
| 5.6 | Link mode, relinking, missing-asset handling | 8 |
| **6.0** | **Ingestion, browser and viewer** | **86** |
| 6.1 | Reader port and backends | 14 |
| 6.2 | Metadata extraction (EXIF, ICC) | 8 |
| 6.3 | Import pipeline | 12 |
| 6.4 | Thumbnail generator and cache | 8 |
| 6.5 | Image browser (model, filter, selection, removal) | 12 |
| 6.6 | Viewer and display pipeline | 16 |
| 6.7 | Drag-and-drop and dialogs | 4 |
| 6.8 | Large-image tiled path | 12 |
| **7.0** | **Analysis** | **78** |
| 7.1 | Statistics engine (tiled, exact integer path, float path) | 16 |
| 7.2 | Histogram engine and renderer | 12 |
| 7.3 | Pixel inspector | 6 |
| 7.4 | ROI manager including undo/redo | 16 |
| 7.5 | ROI measurements | 6 |
| 7.6 | AnalysisRun, provenance, batch runner | 10 |
| 7.7 | Information tabs | 12 |
| **8.0** | **Export** | **12** |
| 8.1 | CSV and JSON exporters, schemas | 10 |
| 8.2 | Log export | 2 |
| **9.0** | **Quality engineering** | **106** |
| 9.1 | Test infrastructure, golden datasets, reference oracle | 14 |
| 9.2 | Unit and integration tests (continuous) | 40 |
| 9.3 | GUI test automation | 14 |
| 9.4 | Performance and soak testing | 12 |
| 9.5 | Recovery and fault-injection testing | 8 |
| 9.6 | Security review and fuzzing | 8 |
| 9.7 | Beta and UAT coordination | 10 |
| **10.0** | **Packaging and release** | **50** |
| 10.1 | PyInstaller build, hooks, reproducible containers | 12 |
| 10.2 | `.deb`, tarball, AppImage | 10 |
| 10.3 | Clean-install matrix testing | 8 |
| 10.4 | SBOM, licence audit, signing, checksums | 6 |
| 10.5 | Documentation: user guide, install guide, format spec, release notes | 14 |
|  | **Subtotal (1.0–10.0)** | **569** |
| 11.0 | Contingency (15% of subtotal) | 85 |
|  | **Total** | **654** |

The subtotal of 569 pd fits the 572 pd net capacity of the 26 planned weeks; contingency of 85 pd corresponds to the 88 pd available in the reserve period. The plan is therefore feasible but has no further slack; scope reduction by priority (Could, then Should items, ≈ 15% of effort) is the agreed response to schedule pressure.

### 13.3 Estimation method and re-planning

Estimates are most-likely values with an uncertainty of ±25% at baseline. The team re-estimates remaining work at M2 and M4 using measured velocity, issues a revised forecast to the Product Owner, and applies the change-control process (§15.1) to any forecast beyond the committed date.

### 13.4 Sensitivity to team size

If the project is staffed by two engineers instead of the full team, the roughly 400 pd of engineering-owned work implies about 12 months of calendar time at 8 net pd per week. In that case the recommended approach is incremental delivery: a 0.9 internal release (projects, import, viewer, metadata) first, then statistics and histograms, then ROI and export, dropping Should and Could items from v1.0.

## 14. Risk Register

Scoring: Probability (P) and Impact (I) each 1–5; Score = P × I. Bands: ≥ 15 High, 8–14 Medium, ≤ 7 Low. Risks are reviewed weekly; any risk scoring ≥ 15 is escalated to the Product Owner immediately and carries an owner-led action plan.

| ID | Risk | P | I | Score | Owner | Mitigation | Contingency / trigger |
| --- | --- | --- | --- | --- | --- | --- | --- |
| R-01 | Qt binding licence non-compliance (PyQt6 GPL vs proprietary) | 3 | 5 | 15 | PO, LG | Close D-01 in S0; import shim; counsel review; onedir packaging | Counsel objects: buy PyQt commercial licence or complete PySide6 switch |
| R-02 | Decoder precision loss (e.g. 16-bit RGB down-converted) | 3 | 5 | 15 | TL | S-01; bit-depth guard; golden datasets G-01/G-02 | Guard fails on G-02: add backend or restrict supported variants |
| R-08 | Scope creep | 4 | 4 | 16 | PO | MoSCoW; change control; scope freeze at M6 | Cut Could, then Should items |
| R-03 | Linux distribution and X11/Wayland incompatibilities | 3 | 4 | 12 | DO | Tier definition; container and manual matrix; S-02 | Reduce Tier 2 claims |
| R-04 | High memory use on large images | 3 | 4 | 12 | TL | Admission control; tiling; cache budgets; benchmarks | Lower guaranteed limits (D-03) |
| R-06 | Packaging failures (hidden imports, Qt plugins, glibc) | 3 | 4 | 12 | DO | S-02; nightly package builds from S2; clean-install tests | Fall back to tarball plus venv-based .deb |
| R-10 | Schedule overrun from estimation error | 3 | 4 | 12 | PO | Re-estimate at M2 and M4; velocity tracking; 4-week reserve | Descoping per §13.2 |
| R-11 | Key-person dependency or attrition | 3 | 4 | 12 | PO | Two reviewers on core modules; ADRs; pairing rotation; documentation | Backfill or contractor |
| R-12 | Vulnerabilities in decoders or Qt | 3 | 4 | 12 | DO | Nightly `pip-audit`; 7-day target for critical CVEs; SBOM | Emergency patch release |
| R-05 | GUI freezes | 2 | 4 | 8 | TL | Task Coordinator; watchdog; review rule; CI measurement | Stop-the-line fix |
| R-07 | Project data corruption | 2 | 5 | 10 | TL | Atomic writes; backup; journal; fault-injection suite | S1 process; immediate patch |
| R-16 | Incorrect statistics shipped | 2 | 5 | 10 | QA | Independent oracle; property tests; two-engineer review of algorithms | S1 process; recall notice |
| R-15 | Insufficient test data | 2 | 4 | 8 | QA | Synthetic generation (G-01); licence-cleared set by S1 | Synthetic substitutes |
| R-19 | Requirements gaps for specialised users | 3 | 3 | 9 | PO | Stakeholder reviews at M2, M4, M6; UAT | Change control |
| R-09 | GIL or thread contention limits speed-up | 2 | 3 | 6 | TL | Early benchmarks (S1, S7); NumPy releases GIL | Process pool for batch analysis (ADR-018) |
| R-13 | Artwork or font IP defects | 2 | 3 | 6 | PO | D-10; written assignment; OFL fonts only | Substitute artwork |
| R-14 | Bangla shaping or font defects | 2 | 3 | 6 | UX | S-05; bundled font; screenshot tests | Fallback font stack |
| R-17 | Qt/PySide6 regressions on upgrade | 2 | 3 | 6 | TL | Exact version pins; upgrades only at sprint boundary with full suite | Roll back |
| R-18 | Poor usability | 2 | 3 | 6 | UX | Wireframe review S0; usability tests S6 and S11 | UI rework from reserve |

## 15. Governance

### 15.1 Change control

A change request (CR) is required for any change to a baselined requirement, scope item, ADR, or the committed date.

1. **Raise:** requester submits a CR with ID, description, reason and urgency.
2. **Assess (≤ 2 working days):** TL, QA and PO document effort (pd), schedule, risk, quality, licence and documentation impact.
3. **Decide:** weekly Change Control Board (PO chair; TL, QA, DO as needed).
4. **Implement:** update this document and its revision history, affected ADRs, backlog and tests; communicate the outcome.

| Impact | Authority |
| --- | --- |
| ≤ 3 pd and swappable within sprint scope | PO and TL |
| 3–15 pd, or any change to a Must requirement | Change Control Board |
| > 15 pd or any change to the committed GA date | Sponsor sign-off |

**Rule:** additions must displace equal effort unless the contingency reserve is explicitly released by the Product Owner.

### 15.2 Communication plan

| Forum | Cadence | Participants | Purpose |
| --- | --- | --- | --- |
| Daily stand-up | Daily, 15 min | Team | Coordination, blockers |
| Sprint planning | Sprint start, 2 h | Team | Commitment, capacity |
| Backlog refinement | Weekly, 1 h | PO, TL, QA, UX | Readiness, acceptance criteria |
| Sprint review and demo | Sprint end, 1 h | Team, stakeholders | Demonstrate increments, gather feedback |
| Retrospective | Sprint end, 1 h | Team | Process improvement |
| Architecture review | Weekly, 1 h | TL, SEs, DO | Design decisions, ADRs |
| Risk and RAID review | Weekly, 30 min | PO, TL, QA | Risk scores, actions |
| Defect triage | Twice weekly, 30 min | TL, QA, PO | Severity, ownership |
| Status report | Fortnightly, written | PO to sponsor | Progress, forecast, risks, decisions needed |
| Milestone review | M0–M10 | Sponsor, team | Evidence-based approval |

### 15.3 Definitions of Ready and Done

**Definition of Ready (story):** linked requirement ID; acceptance criteria stated and testable; dependencies identified; design or wireframe attached when UI is involved; estimate agreed; test data identified.

**Definition of Done (story):** code reviewed and merged; all CI gates green; unit and integration tests added; GUI tests where applicable; strings internationalised; logging and errors follow §6.10 and §6.12; documentation and ADRs updated; acceptance criteria demonstrated to the Product Owner; no new S1/S2 defects.

**Definition of Done (sprint):** increment installable from the nightly package; demonstrated at sprint review; risk register and burn-up updated.

### 15.4 Metrics and reporting

Tracked per sprint: velocity and burn-up against the pd plan; schedule performance index (earned pd / planned pd); defect discovery and closure rates and escaped defects; coverage by layer; performance benchmark trends; risk burn-down. **Escalation trigger:** schedule performance index below 0.85 for two consecutive sprints, or any High risk without an action plan.

### 15.5 Baseline and records management

This document is version-controlled; each approved change increments the revision. Requirements are tracked in the issue tracker by ID with links to tests (Appendix A). RAID records (risks, assumptions, issues, decisions) are kept in `docs/governance/` and reviewed weekly.

## 16. Acceptance and Release Readiness

### 16.1 Definition of Done for v1.0 with required evidence

| # | Rev 1.0 criterion | Evidence required |
| --- | --- | --- |
| 1 | Application starts reliably | 200 consecutive cold starts per Tier 1 target without failure; SC-01 |
| 2 | Splash operates correctly | FR-001 tests and reference screenshots pass |
| 3 | All dashboard panels functional | FR-013 GUI tests pass |
| 4 | Multiple images can be imported | FR-003 tests; UC-01 demonstrated |
| 5 | Previews synchronised | FR-004-02 test and measurement |
| 6 | Basic analysis correct | SC-04 on G-01, G-02, G-04 |
| 7 | Pixel and ROI inspection correct | FR-008 tests; ROI results equal reference |
| 8 | Results exportable | FR-009 tests; bit-exact re-import |
| 9 | Projects save and reopen | FR-002 and NFR-004 tests; SC-05 recovery suite (1,000 runs) |
| 10 | Background work does not freeze the GUI | NFR-001 watchdog report across import and analysis scenarios |
| 11 | Console displays actual events | FR-011-01 test comparing log file and console |
| 12 | Error handling and recovery verified | NFR-005..007 evidence; hostile corpus, fuzz and fault-injection reports |
| 13 | Automated acceptance tests pass | Every Must requirement has a passing automated or documented manual test; gates of §9.2 green |
| 14 | Packaged application works on declared targets | NFR-014 and SC-08 clean-install records for each Tier 1 target |
| 15 | Commercial licensing satisfied | Legal-signed licence audit; D-01 and D-09 closed; SBOM and notices published |

### 16.2 Release readiness checklist

| Area | Item | Owner |
| --- | --- | --- |
| Requirements | All Must requirements verified; Should/Could status recorded | QA |
| Quality | No open S1/S2; S3 ≤ 10 documented; crash-free beta sessions ≥ 99.5% | QA |
| Performance | SC-01..SC-03, NFR-010, NFR-016 measured on Ref-H and recorded | QA |
| Security | Security review closed; fuzzing campaign summary; `pip-audit` clean or exceptions accepted | TL |
| Licensing | Licence audit, SBOM, notices, LGPL obligations, EULA | PO, LG |
| Packaging | Signed artifacts, checksums, clean-install matrix | DO |
| Documentation | User guide, install guide, format specification, release notes, known issues | TW |
| Operations | Support process and defect intake ready | PO |
| Governance | All CRs closed; baseline document at final revision; lessons-learned session scheduled | PO |

### 16.3 Go / no-go rule

Release proceeds only if every checklist area is complete and signed by its owner at the release readiness review (M9). Any S1 defect, any open licensing item, or any unverified Must requirement is a no-go.

## Appendix A. Requirements Traceability (summary)

| Requirement group | Primary modules | Verification artefacts |
| --- | --- | --- |
| FR-001 Splash | Splash Manager, Bootstrap | GUI tests, screenshots, startup benchmark |
| FR-002 Projects | Project Service, Project Store, Lock, Journal | Integration, recovery and fault-injection suites |
| FR-003 Import | Import Service, Reader backends, Path Guard | Integration, golden and hostile corpora, fuzzing |
| FR-004 Browser | Image Model, Thumbnail Generator | GUI and performance tests |
| FR-005 Viewer | Viewer, Display Pipeline, Image Cache | GUI, visual regression, benchmarks |
| FR-006 Metadata | Reader backends (metadata) | Unit tests on golden set G-02 |
| FR-007 Statistics and histograms | Analysis Engine, Analysis Service, Histogram Renderer | Unit, property, reference-oracle tests |
| FR-008 Pixel and ROI | ROI Manager, Analysis Engine | Unit, property, GUI tests |
| FR-009 Export | Export Service | Schema validation, round-trip tests |
| FR-010 Background | Task Coordinator | Stress, cancellation, watchdog tests |
| FR-011 Console | Logging Service, Activity Console | Flood and GUI tests |
| FR-012 Preferences | Settings Service | Unit and GUI tests |
| FR-013 Shell | Main Window, Navigation | GUI action-state matrix |
| FR-014 Undo | Undo Manager | Command unit tests |
| FR-015 Accessibility, i18n, integration | Theme Manager, packaging | Keyboard, contrast, screenshot and install tests |
| NFR-001..023 | Cross-cutting | As listed in §5.4 |

## Appendix B. Glossary

| Term | Meaning |
| --- | --- |
| Asset | An image registered in a project, either copied into it or linked |
| Analysis run | One recorded computation with source checksum, method, parameters and results |
| Commit point | The manifest file whose atomic replacement defines a saved project state |
| Golden dataset | Images with independently known statistics used as test oracles |
| Journal | Autosave snapshot used only for recovery |
| Port | A Python Protocol defining a capability that an outer layer implements |
| ROI | Region of interest: an integer, half-open rectangle in stored pixel coordinates |
| Stale | An analysis result computed from a source whose checksum has since changed |
| Stored pixel grid | The image's pixels in file order, before any EXIF orientation |
| Tier 1 / 2 / 3 | Support levels for Linux targets defined in D-02 |

## Appendix C. Immediate Next Actions (first ten working days)

| # | Action | Owner | Due |
| --- | --- | --- | --- |
| 1 | Review this document; record approval or required changes in §0.2 | PO and all leads | Day 3 |
| 2 | Close D-01 with counsel; decide PySide6 or purchase PyQt commercial licence | PO, LG | Day 7 |
| 3 | Confirm D-02, D-03, D-05, D-07 | PO, TL | Day 5 |
| 4 | Create repository, CI skeleton, build containers, pre-commit, import-linter contracts | TL, DO | Day 8 |
| 5 | Run spikes S-01 and S-02 first (they gate decisions D-01 and D-05) | TL, SE | Day 8 |
| 6 | Produce wireframes, design tokens and artwork brief; confirm IP provenance (D-10) | UX, PO | Day 10 |
| 7 | Start golden-dataset generation and licence-cleared image collection | QA | Day 10 |
| 8 | Adjust sprint calendar for public holidays; schedule ceremonies | PO | Day 5 |
| 9 | Open the RAID logs and populate from §3.4, §4 and §14 | PO | Day 5 |

---

**END OF DOCUMENT** · পেঁচা (Pecha) · PCH-SRS-001 · Revision 2.0 · Draft for baseline approval
