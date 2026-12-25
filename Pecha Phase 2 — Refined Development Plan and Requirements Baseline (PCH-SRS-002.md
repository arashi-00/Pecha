# Pecha Phase 2 — Image Processing, Facial Analysis and ML/DL Studio: Refined Development Plan and Requirements Baseline

*Document ID PCH-SRS-002 · Draft 0.2 (supersedes proposed baseline Draft 0.1) · Status: For review and baseline approval · Extends PCH-SRS-001 Rev 2.0 · Issued 12 December 2026 · Classification: Confidential*

## 0. Document Control

### 0.1 Revision history

| Rev | Date | Author | Summary |
| --- | --- | --- | --- |
| Draft 0.1 | 2026-12 | Product owner (proposal) | Proposed engineering baseline for Pecha 1.1–2.0 |
| Draft 0.2 | 2026-12-12 | Architecture, computer-vision, ML and QA leads | Expert review of Draft 0.1. Adds typed artifact model, operation specification/implementation split, numeric and colour conventions, tiled execution model, graph semantics, facial-data model, model governance, enforceable privacy requirements, evaluation gates, bottom-up WBS, release-aligned schedule, scored risk register |

### 0.2 Approval required to baseline

| Role | Name | Decision | Date |
| --- | --- | --- | --- |
| Product Owner |  |  |  |
| Technical Lead / Architect |  |  |  |
| Computer Vision Lead |  |  |  |
| ML/DL Lead |  |  |  |
| QA Lead |  |  |  |
| DevOps / Release Lead |  |  |  |
| Legal / licensing reviewer |  |  |  |
| Privacy and ethics reviewer |  |  |  |

### 0.3 References (guidance; no certification claimed)

PCH-SRS-001 Rev 2.0 (architecture, persistence, QA and governance baseline) · ISO/IEC/IEEE 29148, 42010, 29119 · ISO/IEC 25010 and 25059 (quality models, including AI systems) · ISO/IEC 23894 and NIST AI RMF 1.0 (AI risk management) · ITU-R BT.601 and BT.709 · IEC 61966-2-1 (sRGB) · CIE colorimetry (CIELAB, D65) · ONNX specification · MADR · Semantic Versioning 2.0.0. Facial data may fall under biometric or special-category data rules in some jurisdictions (for example GDPR Article 9, Illinois BIPA); these are cited as design drivers only and are not legal advice.

### 0.4 Conventions

All conventions of PCH-SRS-001 §0.4 apply. Numbering continues from Revision 2.0 of that document: FR-016 onward, NFR-024 onward, SC-09 onward, D-12 onward, ADR-026 onward, R-20 onward, F-21 onward, S-06 onward, UC-10 onward. New prefixes: **PR** privacy requirement, **AC** acceptance criterion, **MRB** Model Review Board. Operation identifiers use the form `category.name` (for example `denoise.gaussian`).

### 0.5 Document map

1 Executive summary and review · 2 Project charter · 3 Decisions and ADRs · 4 Requirements · 5 Architecture · 6 Operation catalogue · 7 Facial analysis and ML governance · 8 Security and privacy · 9 Quality assurance plan · 10 Schedule and milestones · 11 WBS, estimates and staffing · 12 Risk register · 13 Governance additions · 14 Acceptance and release readiness · Appendices A–C.

## 1. Executive Summary and Review of Draft 0.1

### 1.1 Conclusions

1. **The direction is sound.** One reusable operation engine shared by manual tools, ML/DL Studio and workflows; a non-destructive processing graph; an inference-first Studio; and an explicit privacy boundary are all retained.
2. **The draft needs engineering depth in 22 places** (§1.3). The most consequential are: face-model weight licensing, an operation contract that mixes specification with implementation, no artifact type system for non-image outputs, no halo or two-pass model for tiled execution, unresolved OpenCV numeric semantics, a storage layout that would break shipped 1.0 projects, and a privacy boundary that was stated but not enforceable.
3. **Effort is understated.** Draft 0.1 estimates 189–276 person-days. A bottom-up WBS gives **795 person-days most likely (range 612–1,092)**, plus 15% contingency. With the 7.4 FTE team of §11.1 this is **28 planned weeks plus a 4-week reserve**. With 4–5 people it is about 12 months; the draft's 18–24 weeks for that team covers roughly Release 1.1 only.
4. **Licensing of pretrained weights, not code, is the dominant commercial risk.** Several popular face models and the datasets they were trained on carry research-only terms. The plan adds a sourcing strategy and a Model Review Board gate (§7).
5. **The release train is kept** (1.1 image processing, 1.2 facial analysis, 1.3 ML/DL Studio, 2.0 workflows), but each release now has its own scope, acceptance criteria and hardening.
6. **The privacy boundary becomes testable requirements** (PR-01..PR-13): a closed task taxonomy, typed adapters with no raw-tensor path, opt-in activation, deletion cascade, no attribute inference, and isolation from the legacy CLI.

### 1.2 Decisions requiring sign-off at Sprint 0

| Ref | Decision | Recommendation |
| --- | --- | --- |
| D-12 | Image-processing backend | OpenCV (headless build) plus NumPy in the product; scikit-image, SciPy and colour-science as test oracles only |
| D-13 | Numeric and colour conventions | Adopt §5.6 (including Rec. 709 grayscale default, consistent with Pecha 1.0 luminance) |
| D-16 | Model sourcing and licence gate | Permissive weights first; in-house training or commercial licence only by MRB decision |
| D-17 | ML runtime | ONNX Runtime only; PyTorch development-side only; no pickle-based checkpoints in the product |
| D-20 | Privacy policy | Opt-in facial module, closed task taxonomy, no identity, attribute or cross-image association |
| D-22 | Team and release train | 7.4 FTE, four releases over 28 weeks plus 4-week reserve |

### 1.3 Review findings on Draft 0.1

| ID | Sev. | Finding | Resolution |
| --- | --- | --- | --- |
| F-21 | Critical | Estimate of 189–276 person-days is inconsistent with the scope; graph persistence, artifact system, tiling, privacy controls, review checkpoints and batch execution are not costed | §11 |
| F-22 | Critical | Candidate face detectors, landmark and parsing models are listed without a weight/dataset licensing strategy; several carry non-commercial terms | D-16, §7.2 |
| F-23 | High | `ImageOperation` places `execute` in the domain although the domain may not import OpenCV or ONNX Runtime | ADR-026, §5.4 |
| F-24 | High | Only images are modelled as outputs; gradient fields, masks, landmarks, detections and tables need typed artifacts | ADR-027, §5.4 |
| F-25 | High | Neighbourhood and global operations cannot be tiled without halo or two-pass logic; Canny hysteresis, CLAHE and non-local means are not tile-local | ADR-035, §5.5 |
| F-26 | High | OpenCV semantics conflict with Pecha conventions: BGR order, Rec. 601 grayscale (Pecha 1.0 uses Rec. 709), 8-bit-only paths, correlation vs convolution, 0–179 hue, scale-dependent sigma parameters | ADR-030, §5.6 |
| F-27 | High | Proposed tree moves sources to `assets/originals/` and shows the manifest as the project root; this conflicts with the shipped layout (`assets/asset_nnnnnn/`, project directory) and forces a risky file migration | ADR-040, §5.13 |
| F-28 | High | Graph editing semantics undefined: mutate in place or revise; no identity or cache rule | ADR-028, §5.7 |
| F-29 | High | Workflow definition, workflow run and provenance graph are conflated | ADR-034, §5.11 |
| F-30 | High | Decision engine depends on quality estimates with no defined estimators, calibration or downstream validation; preprocessing can reduce detector accuracy | §5.11.3, §9.4 |
| F-31 | High | Multi-face images, manual corrections, model output vs reviewed result vs ground truth are not modelled | ADR-033, §5.9 |
| F-32 | High | Privacy boundary is declarative only | PR-01..PR-13, §8 |
| F-33 | Medium | Runtime security: PyTorch checkpoints can execute code; ONNX external data and custom operators widen the attack surface | ADR-032, §5.10 |
| F-34 | Medium | Dependency footprint and conflicts: `opencv-python` bundles Qt plugins that conflict with the application's Qt; scikit-image pulls SciPy; GPU wheels are very large | D-12, S-13 |
| F-35 | Medium | Landmark schemas differ across models (5, 68, 98, 468 points); no schema abstraction | §5.9.2 |
| F-36 | Medium | HOG is listed as a face detector although it needs a dlib-class dependency outside the proposed stack | D-15 |
| F-37 | Medium | No convention for sub-pixel coordinates or for mapping derived-image coordinates back to the source | §5.6.3, §5.7 |
| F-38 | Medium | ML inference is not bit-exact across CPUs and runtime versions; reproducibility must be tolerance-based | NFR-035 |
| F-39 | Medium | Four releases are named but only one linear sprint plan is given; no per-release acceptance or hardening | §2.4, §10 |
| F-40 | Medium | ML/DL Studio as a separate window duplicates viewer, project and task integration | ADR-038 |
| F-41 | Low | Version label 2.0 vs Semantic Versioning; 3D feature and attribute inference unscoped | D-21, D-23 |
| F-42 | Low | No dataset cards, subgroup performance reporting or fairness gate | §7.4 |

## 2. Project Charter

### 2.1 Vision

Extend Pecha from a numerically faithful image inspector into a **non-destructive image-processing and analysis platform**: reusable operations with documented numerics, auditable derivation history, locally governed ML models, non-identifying facial analysis, and reviewable automated workflows, all offline and all reproducible.

### 2.2 Success criteria

| ID | Criterion | Measure | Ver |
| --- | --- | --- | --- |
| SC-09 | Numerical fidelity | Every Must operation passes known-answer tests at documented tolerances; zero silent dtype, range or channel-order changes | T |
| SC-10 | Source safety | Source checksums unchanged across all operations and workflows | T |
| SC-11 | Interactive speed | Preview of a local operation on a ≤ 4 MP region ≤ 300 ms (P95) on Ref-H | A |
| SC-12 | Reproducibility | Re-running a recorded node reproduces classical outputs bit-exactly (same backend version) and ML outputs within §NFR-035 tolerances | T |
| SC-13 | Model quality | Admitted models meet the gates of §7.3 | A |
| SC-14 | Licence cleanliness | 100% of bundled code, weights and evaluation datasets have an approved licence record before release | I |
| SC-15 | Privacy conformance | 100% of PR requirements verified; no identity-matching capability reachable by any path | T |
| SC-16 | Stability | Pecha 1.0 regression suite (70 tests at 1.0) green at every release; zero open S1/S2; crash-free beta sessions ≥ 99.5% | A |
| SC-17 | Workflow reliability | Golden workflows reproduce; 100% of decisions logged with their inputs | T |
| SC-18 | Footprint | Core install growth ≤ 120 MB, excluding optional model packs | A |

### 2.3 Scope

**In scope.** Tools panel and catalogue; derived assets and processing graph; geometric, colour, denoising, enhancement, normalisation and edge operations; matrix inspector; face detection and extraction; landmarks; facial component masks; per-image geometry measurements; ML/DL Studio with local model registry; configurable workflows with decision log, review checkpoints and batch execution.

**Out of scope for Phase 2.** Face identification, verification or matching; face embeddings or templates; inference of age, sex, ethnicity, emotion, health or other attributes; tracking across images or video; 3D reconstruction (separate feasibility study after Release 1.3); model training or fine-tuning inside the product (development environment only); network features; GPU as a default path; third-party plugin API; video processing.

### 2.4 Release train

| Release | Theme | Scope | Exit criteria | Target (indicative) |
| --- | --- | --- | --- | --- |
| 1.1 | Image processing | Processing foundation, Tools panel, derived assets and graph, geometry, matrix inspector, colour, denoising, enhancement, normalisation, edges, quality metrics, schema v2 migration | AC-01..AC-06, AC-13..AC-16 for these features; SC-09..SC-11, SC-16 | 23 Apr 2027 |
| 1.2 | Facial analysis | Detector port with Haar baseline and one admitted neural detector, multi-face model, manual correction, extraction, landmark schemas, landmark-derived region masks, ML segmentation if admitted, measurements, privacy controls | AC-07..AC-09, AC-18; SC-13, SC-14, SC-15 | 4 Jun 2027 |
| 1.3 | ML/DL Studio | Model registry and cards, ONNX Runtime adapter, adapter framework, Studio workspace, inference records, model pack | AC-10, AC-11; NFR-028, NFR-033 | 2 Jul 2027 |
| 2.0 | Automated workflows | Workflow schema, executor, decision service, review checkpoints, batch execution, editor and monitor, templates | AC-12, AC-17; SC-17 | 27 Aug 2027 |

### 2.5 Assumptions and constraints

| ID | Statement |
| --- | --- |
| A-07 | Pecha 1.0 is stable; its Task Coordinator, reader port, artifact-free project store and Qt shim can be extended without redesign |
| A-08 | The team of §11.1 is available from kickoff; ML engineering effort before Sprint 7 is spent on evaluation and licensing |
| A-09 | Legal counsel and a privacy reviewer are available for review at Sprint 0, before each release, and on demand |
| A-10 | A consented, licence-cleared evaluation set can be assembled by Sprint 6 |
| C-06 | Proprietary distribution: every dependency, model weight and evaluation dataset passes the licence gate (D-16) |
| C-07 | Offline operation; no automatic model or data downloads |
| C-08 | Existing architecture rules, single-writer rule and import-linter contracts of PCH-SRS-001 remain in force |
| C-09 | The legacy `pecha.py` OSINT CLI and `report.json` are out of scope and shall not be modified. Facial-analysis outputs shall not be exposed to, or consumed by, the legacy CLI |
| C-10 | Python 3.12 pinned; no pickle-based model formats in the product |

### 2.6 Roles and responsibilities (additions to PCH-SRS-001 §3.7)

| Role | FTE | Responsibility |
| --- | --- | --- |
| Computer Vision Engineer (CV) | 1.0 | Operation numerics, backend adapters, tiling, face-analysis pipeline, evaluation harness |
| ML/DL Engineer (ML) | 1.0 | Model evaluation, ONNX export and adapters, inference runtime, model cards |
| Model Review Board (MRB) | n/a | TL, ML, CV, QA, Legal, Privacy; admits or rejects models, datasets and rule packs |
| Privacy and Ethics Reviewer | external | Reviews data flows, consent texts, retention and deletion behaviour |

| Activity | PO | TL | SE | CV | ML | QA | UX | DO | LG |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Operation specifications and numerics | I | A | C | R | C | C | I | I | – |
| Artifact, graph and schema v2 | I | A | R | C | C | C | I | I | – |
| Model admission | C | R | I | C | R | C | I | I | A |
| Dataset approval and consent | A | C | I | C | C | C | – | – | R |
| Decision rules and calibration | A | C | I | R | C | C | C | – | I |
| Privacy review and deletion verification | A | C | C | I | I | R | C | I | R |
| Tools, Studio and workflow UI | A | C | R | C | C | C | R | I | – |
| Packaging and model pack | I | A | C | C | C | C | – | R | C |

## 3. Decisions and Architecture Decision Records

### 3.1 Decisions (proposed; close by end of Sprint 0)

| ID | Decision | Proposed resolution | Rationale |
| --- | --- | --- | --- |
| D-12 | Image-processing backend | `opencv-python-headless` (pinned) and NumPy in the product. scikit-image, SciPy and colour-science are development-time oracles only. OpenCV decoding and video APIs (`imread`, `imdecode`, `VideoCapture`) are banned by lint | Headless build avoids Qt plugin conflicts; Pecha readers remain the only decoders; smaller bundle |
| D-13 | Numeric and colour conventions | Normative tables in §5.6 | Prevents silent precision and convention drift |
| D-14 | Artifact storage formats | Image-like artifacts as lossless TIFF; masks and label maps as compressed `.npz` or PNG; vector data as JSON; large arrays never in the manifest | Reuses existing tifffile backend; open formats |
| D-15 | Detector shortlist | Haar cascade (baseline); one lightweight CNN detector; one permissive-weights alternative; RetinaFace, MTCNN and YOLO-family benchmarked only if weights pass the licence gate. HOG deferred: it needs a dlib-class dependency and is generally dominated by CNN detectors | Reduces dependency and licence risk |
| D-16 | Model sourcing | Order of preference: (1) pretrained weights with permissive code, weight and training-data terms; (2) in-house training on consented, licensed data; (3) commercial licence by MRB and PO decision. No model enters the official registry without a licence record | §7.2 |
| D-17 | ML runtime | ONNX Runtime (CPU default). PyTorch only in the development environment for export. Optional GPU provider delivered as a separate add-on pack | Safe, data-only model format; small default footprint |
| D-18 | ML/DL Studio form | A workspace perspective of the main window (swappable docks), detachable on request | Shares project, viewer and Task Coordinator |
| D-19 | Automation levels | Advisory (recommend only), Assisted (apply with review checkpoint, default), Automatic (apply and log; only with a calibrated rule pack) | Controls the risk of harmful auto-processing |
| D-20 | Privacy policy | Opt-in facial module; closed task taxonomy; no identification, attribute inference, cross-image association or tracking; deletion cascade | §8 |
| D-21 | Version naming | Keep Release 2.0 as the workflow platform name only if the project format is unchanged beyond additive migration; otherwise Semantic Versioning implies 1.4 | Avoids a misleading major version |
| D-22 | Team and release train | §10 and §11 |  |
| D-23 | 3D visualisation | Excluded from Phase 2. Any later study requires its own privacy impact assessment and shall not create reusable facial profiles | Scope control |

### 3.2 Architecture decision register (new)

| ADR | Decision | Status |
| --- | --- | --- |
| ADR-026 | Split `OperationSpec` (domain, declarative) from `OperationImpl` (infrastructure adapter) | Proposed |
| ADR-027 | Typed artifact system: Image, Field, Mask, Geometry, Table, ModelOutput | Proposed |
| ADR-028 | Processing graph: immutable content-addressed nodes, revisions, stale propagation | Proposed |
| ADR-029 | Backend selection by capability matrix; restricted OpenCV API surface | Proposed |
| ADR-030 | Numeric, colour and coordinate conventions | Proposed |
| ADR-031 | Model registry, model cards, trust levels | Proposed |
| ADR-032 | ONNX Runtime only; typed adapters are the only inference path | Proposed |
| ADR-033 | Facial-analysis data model: multi-face, schemas, corrections, review | Proposed |
| ADR-034 | Workflow definition, run and provenance are separate concepts | Proposed |
| ADR-035 | Operation execution classes, halo and two-pass tiling | Proposed |
| ADR-036 | Model, weight and dataset licensing policy; MRB charter | Proposed |
| ADR-037 | Privacy, retention and deletion cascade | Proposed |
| ADR-038 | ML/DL Studio as workspace perspective | Proposed |
| ADR-039 | Preview semantics: 1:1 region with halo, latest-wins cancellation | Proposed |
| ADR-040 | Manifest schema v2, additive layout, forward-refusal policy | Proposed |
| ADR-041 | Virtualised matrix inspector | Proposed |
| ADR-042 | Thread and resource budgeting across Qt, OpenCV and ONNX Runtime | Proposed |

## 4. Requirements Specification

### 4.1 Use cases

| ID | Use case |
| --- | --- |
| UC-10 | Apply a chain of operations (denoise, enhance, edge-detect), compare with the original, and save derived results |
| UC-11 | Inspect the raw pixel matrix of an image region and export it |
| UC-12 | Detect faces, correct boxes manually, and extract face regions with traceable source coordinates |
| UC-13 | View landmarks, component masks and per-image geometry measurements |
| UC-14 | Load a model in ML/DL Studio, run inference, and review the visualised result and its provenance |
| UC-15 | Configure a workflow, run it on a batch with review checkpoints, and inspect why each step was chosen |
| UC-16 | Delete all facial-analysis data for an image or a project |

Priorities (M/S/C) and verification methods (T/I/D/A) follow PCH-SRS-001 §0.4. Reference hardware Ref-H and Min-H are as defined in PCH-SRS-001 §5.2.

### 4.2 Functional requirements

#### FR-016 Tools panel and catalogue

| ID | Requirement | Pri | Acceptance criterion | Ver |
| --- | --- | --- | --- | --- |
| FR-016-01 | A dockable Tools panel shall be tabified with Navigation by default (left); image browser and console unchanged | M | Layout restores after restart; Reset Layout works | T |
| FR-016-02 | The catalogue shall list every registered operation by category with search across name, category and keywords (case-insensitive, Unicode-aware) | M | Result update ≤ 50 ms for 100 operations | A |
| FR-016-03 | Each tool shall display description, supported dtypes and channels, size limits, resolved backend and operation version | M | Info panel present for every operation | I |
| FR-016-04 | Parameter forms shall be generated from the operation's parameter schema; invalid values are blocked inline with the reason; Reset restores defaults | M | Schema fuzz test: no invalid value reaches execution | T |
| FR-016-05 | Favourites, recent tools and saved parameter presets | S | Persisted in settings | T |

#### FR-017 Non-destructive pipeline, derived assets and processing graph

| ID | Requirement | Pri | Acceptance criterion | Ver |
| --- | --- | --- | --- | --- |
| FR-017-01 | No operation shall modify a source asset or any existing artifact | M | Source and artifact checksums unchanged after every operation test | T |
| FR-017-02 | Apply shall create a derived asset registered in the project, shown in the browser with lineage and a deterministic name | M | Derived asset opens in the viewer and survives restart | T |
| FR-017-03 | Each graph node shall record: node id, operation id and version, backend id and version, parameters, input and output artifact ids, input content hash, dtype policy, coordinate transform, status, timestamps, duration, warnings, library versions | M | Schema validation; 100% fields populated | T |
| FR-017-04 | Editing a node's parameters shall create a new revision; downstream nodes become Stale; Regenerate recomputes only stale nodes; prior revisions are retained until purged | M | Revision and stale tests on branching graphs | T |
| FR-017-05 | Nodes with identical operation, version, parameters and input hashes shall reuse the cached artifact | M | Cache-hit test: no recomputation | T |
| FR-017-06 | An operation history panel shall show the chain for the selected asset, allow jumping to a node, and branching from any node | M | GUI test | T |
| FR-017-07 | Applying and removing derived assets shall participate in undo/redo | S | Command tests | T |

#### FR-018 Crop, rotation and matrix inspector

| ID | Requirement | Pri | Acceptance criterion | Ver |
| --- | --- | --- | --- | --- |
| FR-018-01 | Crop by interactive rectangle or numeric x, y, width, height; aspect lock; bounds checking; preview | M | Output equals array slice exactly; transform recorded | T |
| FR-018-02 | Rotation presets 90°, 180°, 270° shall be exact permutations with no interpolation | M | Bit-exact against NumPy `rot90` | T |
| FR-018-03 | Arbitrary-angle rotation with interpolation (nearest, bilinear, bicubic), canvas mode (expand or keep), border mode and fill value; the 2×3 transform is stored as float64 | M | Point-mapping test within 1e-9; rotate(θ) then rotate(−θ) within documented tolerance | T |
| FR-018-04 | The matrix inspector shall show shape, dtype, channel names and bit depth; channel selection; coordinate navigation and go-to; rectangular selection | M | Values equal source array exactly | T |
| FR-018-05 | The matrix inspector shall be virtualised: only visible cells are read; a page of 100×50 cells from a 100 MP image ≤ 100 ms | M | Benchmark on Ref-H | A |
| FR-018-06 | Value search (exact, range) runs as a cancellable background task | M | Cancel latency ≤ 500 ms | T |
| FR-018-07 | Copy and export of a selected region as CSV or NPY with metadata sidecar; GUI copy limited to 10⁷ cells, larger exports via task with progress | M | Round-trip equality | T |

#### FR-019 Colour-space conversion and grayscale

| ID | Requirement | Pri | Acceptance criterion | Ver |
| --- | --- | --- | --- | --- |
| FR-019-01 | Conversions among RGB, grayscale, HSV, LAB and YCbCr shall follow §5.6.2 | M | Reference vectors and independent-oracle parity | T |
| FR-019-02 | Grayscale shall be implemented within the colour subsystem; default weights Rec. 709 (consistent with Pecha 1.0 luminance); Rec. 601 selectable | M | Gray equals Pecha 1.0 luminance for the same input | T |
| FR-019-03 | Output dtype policy shall be explicit: preserve, float32, or user-selected; any quantisation is a visible parameter and recorded | M | No dtype change without parameter | T |
| FR-019-04 | 16-bit inputs shall convert without precision loss (native or via float32/float64) or the operation is disabled with an explanation | M | uint16 round-trip within §5.6.2 tolerances | T |
| FR-019-05 | Alpha is preserved unchanged; each conversion records source and target space, channel order, numeric range, convention and alpha handling | M | Provenance fields present | T |

#### FR-020 Denoising and contrast enhancement

| ID | Requirement | Pri | Acceptance criterion | Ver |
| --- | --- | --- | --- | --- |
| FR-020-01 | Gaussian, median, bilateral and non-local means filters with the parameters of §6 | M | Parity with oracle within tolerance table (§9.3) | T |
| FR-020-02 | Every filter shall support preview, cancellation, border-mode selection, dtype preservation and timing display | M | Cancel test; dtype test | T |
| FR-020-03 | Non-local means shall enforce a configurable size limit (default 24 MP) and a memory estimate before start | M | Over-limit input rejected with reason | T |
| FR-020-04 | Histogram equalisation, CLAHE, gamma and contrast stretching; luminance mode by default for multi-channel images; per-channel mode available | M | Luminance-mode colour-shift test | T |
| FR-020-05 | Before/after histograms and statistics for every enhancement | M | Panels present | D |
| FR-020-06 | 8-bit and 16-bit support for enhancement operations | M | 16-bit golden tests | T |

#### FR-021 Resizing and normalisation

| ID | Requirement | Pri | Acceptance criterion | Ver |
| --- | --- | --- | --- | --- |
| FR-021-01 | Resize by percentage or pixel dimensions with aspect-ratio preservation; interpolation nearest, bilinear, bicubic, Lanczos, area; Auto selects area for reduction and bicubic for enlargement and records the resolved method | M | Dimension and identity tests | T |
| FR-021-02 | Integer outputs of overshooting interpolators shall saturate and record the saturation count | M | Overshoot test | T |
| FR-021-03 | Normalisation modes: min–max, z-score, user range, per-channel, intensity-based; the statistics used are recorded | M | Exact-range and statistics tests | T |
| FR-021-04 | Display normalisation (viewer window) and analytical normalisation (derived data) are distinct features and are labelled differently | M | Inspection | I |

#### FR-022 Edge detection

| ID | Requirement | Pri | Acceptance criterion | Ver |
| --- | --- | --- | --- | --- |
| FR-022-01 | Sobel, Prewitt, Roberts cross, Scharr, Laplacian, LoG and Canny through the unified operation interface | M | Synthetic step, ramp and circle tests | T |
| FR-022-02 | Gradient operators shall output float32 magnitude (and direction where defined) as Field artifacts; Canny outputs a Mask artifact | M | Artifact types verified | T |
| FR-022-03 | Sign, direction and kernel conventions shall be documented and tested (§5.6.4) | M | Direction known-answer tests | T |
| FR-022-04 | Threshold controls, colormap selection (perceptually uniform default), comparison with the original, and export | M | Demonstrated | D |

#### FR-023 Face detection and extraction

| ID | Requirement | Pri | Acceptance criterion | Ver |
| --- | --- | --- | --- | --- |
| FR-023-01 | A `FaceDetectorPort` shall support multiple faces per image, each with a stable per-run face id, box, score and detector provenance | M | Multi-face tests | T |
| FR-023-02 | A Haar cascade baseline detector shall be provided | M | Detection on approved fixtures | T |
| FR-023-03 | At least one neural detector admitted by the MRB shall be provided; if none passes the gate, the release ships Haar-only with a documented exception | M | MRB record or exception record | I |
| FR-023-04 | Detection results shall be shown as boxes with confidence; a threshold control re-filters without re-running inference | M | GUI test | T |
| FR-023-05 | Manual add, move, resize and delete of boxes; manual boxes are stored as `source: manual` and never overwrite model output | M | Both versions retained | T |
| FR-023-06 | Extraction shall crop with optional margin and square option into a derived asset with coordinate transform to the source and the face id | M | Round-trip coordinate test | T |
| FR-023-07 | Detection runs at a model-appropriate scale; scale factors are recorded and boxes mapped back to input coordinates | M | Scale-mapping tests | T |

#### FR-024 Landmarks

| ID | Requirement | Pri | Acceptance criterion | Ver |
| --- | --- | --- | --- | --- |
| FR-024-01 | A `LandmarkDetectorPort` shall return a schema id and per-face float32 sub-pixel points with optional confidence and visibility | M | Schema validation | T |
| FR-024-02 | Landmark schemas (point names, groups, connectivity) shall be defined declaratively; at least one schema ships | M | Schema registry tests | T |
| FR-024-03 | Overlay: points, group connections, per-group toggles, coordinate table, confidence display | M | GUI test | T |
| FR-024-04 | Export of per-image landmarks as CSV and JSON including schema id, coordinate convention and provenance | M | Export validation | T |
| FR-024-05 | If no face is found no landmarks are produced or inferred | M | Negative test | T |

#### FR-025 Facial component segmentation

| ID | Requirement | Pri | Acceptance criterion | Ver |
| --- | --- | --- | --- | --- |
| FR-025-01 | Landmark-derived region masks (face oval, eyes, eyebrows, nose, mouth) as a baseline requiring no segmentation model | S | Polygon rasterisation tests | T |
| FR-025-02 | ML segmentation through `SegmentationPort` with a declared label taxonomy; task (semantic or instance) and architecture stored as separate metadata | S | Metadata validation | T |
| FR-025-03 | Overlay with opacity and per-label visibility; mask export as label-map PNG plus JSON legend | S | Export round trip | T |
| FR-025-04 | Masks stored as uint8 label arrays in artifacts, not in the manifest | S | Manifest size test | T |

#### FR-026 Facial geometry measurements

| ID | Requirement | Pri | Acceptance criterion | Ver |
| --- | --- | --- | --- | --- |
| FR-026-01 | A catalogue of named measurements (distances, ratios, angles) each with formula, required landmark schema, unit and normalisation | S | Catalogue reviewed | I |
| FR-026-02 | Measurements computed from landmarks equal analytic values on synthetic landmark sets | S | Exact within 1e-6 | T |
| FR-026-03 | The UI states that measurements are 2D image-plane quantities affected by pose and perspective and carry a confidence flag | S | Text present | I |

#### FR-027 ML/DL Studio and model registry

| ID | Requirement | Pri | Acceptance criterion | Ver |
| --- | --- | --- | --- | --- |
| FR-027-01 | Studio shall open as a workspace perspective with model manager, inference viewer, configuration and results regions | M | Layout test | T |
| FR-027-02 | Models are imported only from local files; every model has a model card (§7.1) with checksum verification at import and when file size or mtime changes | M | Tamper test | T |
| FR-027-03 | Registry task taxonomy is closed (§7.1); models of other task types are rejected | M | Rejection test | T |
| FR-027-04 | Trust levels: Official (signed pack) and User-imported (unverified, excluded from automated workflows unless allow-listed) | M | Policy test | T |
| FR-027-05 | Projects reference models by id and checksum; a missing or different model is reported and never silently substituted; stored results remain viewable | M | Missing-model test | T |

#### FR-028 Inference visualisation and records

| ID | Requirement | Pri | Acceptance criterion | Ver |
| --- | --- | --- | --- | --- |
| FR-028-01 | Run configuration: input size, thresholds, execution provider, thread count | M | Applied and recorded | T |
| FR-028-02 | Overlays for boxes, landmarks and masks, with confidence indicators; model output is visually distinct from manual corrections | M | GUI test | T |
| FR-028-03 | Per-run performance: load, pre-processing, inference, post-processing times, provider, threads, input and output shapes | M | Values recorded | T |
| FR-028-04 | Any conversion from the working image to model input (for example 16-bit to 8-bit) is an explicit recorded step | M | Provenance test | T |
| FR-028-05 | Inference runs are recorded with image checksum, model checksum, runtime version, parameters and timestamps | M | Schema validation | T |

#### FR-029 to FR-030 Workflows and history

| ID | Requirement | Pri | Acceptance criterion | Ver |
| --- | --- | --- | --- | --- |
| FR-029-01 | Workflow definitions are versioned JSON documents validated against a schema: operations, ordering, conditions, parameters, model dependencies, review points, outputs | M | Validator rejects cyclic, mistyped or unversioned definitions | T |
| FR-029-02 | Conditions use a restricted declarative grammar over recorded metrics; no code evaluation | M | Injection tests | T |
| FR-029-03 | Automation levels Advisory, Assisted (default) and Automatic; Automatic requires a calibrated rule pack | M | Policy tests | T |
| FR-029-04 | Every decision record contains the measured values, rule id and version, thresholds, outcome and any user override | M | 100% decisions logged | T |
| FR-029-05 | Execution in topological order with per-node failure policy (stop, skip, continue flagged); failed workflows never present partial outputs as valid | M | Fault-injection tests | T |
| FR-029-06 | Cancellation and crash recovery: a run resumes from the last committed node | M | Kill-and-resume test | T |
| FR-030-01 | Workflow runs store definition version, inputs, decisions, node results, timings and outputs; runs are listed and inspectable | M | Persistence test | T |
| FR-030-02 | Re-running a recorded run reproduces results per SC-12 | M | Reproducibility test | T |

#### FR-031 Facial-analysis safeguards

| ID | Requirement | Pri | Acceptance criterion | Ver |
| --- | --- | --- | --- | --- |
| FR-031-01 | The facial module shall be disabled until the user accepts an intended-use and prohibited-use notice; acceptance is recorded locally with timestamp and version | M | First-use test | T |
| FR-031-02 | All requirements PR-01..PR-13 are enforced | M | §8 verification matrix | T |
| FR-031-03 | Visualisation shall display results as model predictions with uncertainty, never as verified facts | M | UI inspection | I |

#### FR-032 to FR-036 Additional requirements

| ID | Requirement | Pri | Acceptance criterion | Ver |
| --- | --- | --- | --- | --- |
| FR-032-01 | Non-image artifacts (fields, masks, geometry, tables) shall be viewable, listed with lineage, and exportable | M | One viewer path per artifact type | T |
| FR-033-01 | Image-quality metrics (noise sigma, sharpness, contrast, clipping, exposure) with documented estimators and limitations | M | Synthetic known-answer tests | T |
| FR-034-01 | Review checkpoints persist an AwaitingReview state; outcomes (accepted, corrected, rejected) are recorded with timestamp; other images continue | M | Persistence and resume test | T |
| FR-035-01 | Multi-image batch execution with bounded concurrency, per-image status, aggregated results and export | M | Batch of 200 images completes with correct summary | T |
| FR-036-01 | Each operation declares size limits, cost model and execution class; exceeding limits yields a clear refusal before execution | M | Limit tests for every operation | T |

### 4.3 Non-functional requirements

| ID | Requirement | Measure | Ver |
| --- | --- | --- | --- |
| NFR-024 | Source immutability | Checksums unchanged in all tests | T |
| NFR-025 | Numeric conventions | Output dtype and range follow the operation's declared policy; zero undeclared changes | T |
| NFR-026 | GUI responsiveness | No event-loop stall > 100 ms; first preview result ≤ 300 ms for ≤ 4 MP local operations | A |
| NFR-027 | Provenance | 100% of artifacts have a complete provenance record | T |
| NFR-028 | Model verification | SHA-256 verified at import and on file change; 100% of loads use a verified model | T |
| NFR-029 | Memory | No task starts above the admission budget; observed peak ≤ 1.3× the operation's estimate | A |
| NFR-030 | Schema migration | v1 to v2 lossless; Pecha 1.0 refuses v2 with a clear message | T |
| NFR-031 | Data locality | Facial data local only; deletion verified (§8.3) | T |
| NFR-032 | Cancellation | Tile-capable operations ≤ 500 ms; whole-image operations ≤ 2 s; inference between calls (mid-call termination assessed in S-11) | T |
| NFR-033 | Licensing | No model, dependency or dataset without an approved record | I |
| NFR-034 | Decision inspectability | 100% of automated decisions inspectable and overridable | T |
| NFR-035 | Reproducibility | Classical operations: bit-exact on the same backend version and machine class; floats ≤ 1e-6 relative across supported CPUs. ML: boxes IoU ≥ 0.99, landmarks ≤ 0.25 px, masks IoU ≥ 0.995 across supported CPUs | T |
| NFR-036 | Performance | Targets of §9.5 met on Ref-H | A |
| NFR-037 | Packaging | Core growth ≤ 120 MB; model packs separate; onedir preserved | A |
| NFR-038 | Compatibility | Every 1.x release opens projects from earlier 1.x releases | T |
| NFR-039 | Usability | 5 users complete UC-10 and UC-11 unaided in ≤ 10 minutes (≥ 4 succeed) | A |
| NFR-040 | Accessibility | Overlays use colour-blind-safe palettes and non-colour cues; Tools panel fully keyboard operable | T |
| NFR-041 | Privacy | No network sockets from any Phase 2 component (extends NFR-020) | T |
| NFR-042 | Observability | Every operation and inference logs start, end, duration, backend and outcome, without facial coordinates | T |
| NFR-043 | Maintainability | A new operation requires one spec, one implementation and one registration; complexity limits of PCH-SRS-001 §10 apply | I |
| NFR-044 | Regression | Existing 1.0 suite remains green and unmodified except by change control | T |

### 4.4 Privacy and ethics requirements

| ID | Requirement | Ver |
| --- | --- | --- |
| PR-01 | An intended-use and prohibited-use statement is shown on first activation and in the EULA and user guide | I |
| PR-02 | The facial module is opt-in (FR-031-01) and can be disabled again | T |
| PR-03 | No face identification, verification, matching, embedding, template or cross-image association exists in any build; the registry task taxonomy is closed and adapters accept only declared box, landmark and mask outputs | T, I |
| PR-04 | No inference of age, sex, ethnicity, emotion, health or similar attributes | I |
| PR-05 | Release builds expose no raw-tensor or embedding export path | T |
| PR-06 | Processing is local and offline; no facial data is uploaded | T |
| PR-07 | Data minimisation: only artifacts required by the selected task are stored; an ephemeral mode keeps results in memory only | T |
| PR-08 | Deletion commands for facial artifacts per image, per face and per project cascade to derived assets, graph nodes, thumbnails, journals, caches and exports index | T |
| PR-09 | Logs, crash reports and journals contain no landmark coordinates, masks or face crops | T |
| PR-10 | Facial artifacts are not readable by the legacy CLI or any module outside the facial subsystem and its viewers | I |
| PR-11 | Face ids are scoped to a single run and image; no persistent person identifier exists | T |
| PR-12 | Exporting facial data requires confirmation and writes a notice into the export | T |
| PR-13 | Test and evaluation data have documented consent and licence; unlicensed data is not stored in the repository | I |

## 5. Software Architecture

### 5.1 Principles for Phase 2

1. **One engine, three front ends.** Manual tools, ML/DL Studio and workflows call the same operations through the same service and produce the same provenance.
2. **Specification is not implementation.** What an operation means (parameters, types, numerics, limits) lives in the domain; how a backend computes it lives in infrastructure.
3. **Everything derived is an artifact.** Images, gradient fields, masks, geometry and tables are typed, hashed, lineage-tracked and never overwrite anything.
4. **No silent numerics.** Every dtype, range, colour or coordinate change is a declared parameter and a recorded fact.
5. **Models are data, adapters are code.** A model can do only what its typed adapter decodes; the product contains no generic "run any model" path.
6. **Existing constraints stand.** Dependency inversion, single-writer GUI-thread mutation, bounded workers, atomic persistence and layered import rules of PCH-SRS-001 §6 remain in force.

### 5.2 Layers, dependency rules and package map

Additional import-linter contracts: the domain imports neither `cv2`, `onnxruntime` nor any model package; `application` never imports `infrastructure.ml_runtime` or `infrastructure.image_processing`; `presentation` never imports either; `cv2.imread`, `imwrite`, `imdecode`, `VideoCapture` and `dnn` are banned by lint; worker modules import no `QtWidgets` or `QtGui`.

The map below **extends** the shipped layout and corrects Draft 0.1: algorithms with OpenCV live in infrastructure, while the domain holds specifications, parameter schemas, conventions and NumPy-only reference semantics.

```text
src/pecha/
  domain/
    operations/        # OperationSpec, ParamSchema, DtypePolicy, ExecClass, registries of specs
      geometry/ color/ denoising/ enhancement/ normalization/ edges/ quality/
    artifacts/         # Artifact types, ContentHash, CoordinateTransform, Provenance
    graph/             # ProcessingNode, ProcessingGraph, revision and stale rules
    facial/            # FaceRecord, LandmarkSchema, SegmentationTaxonomy, measurement catalogue
    models/            # ModelCard, ModelTask (closed enum), trust levels
    workflows/         # WorkflowDefinition, node types, condition grammar, validation
    ports.py           # OperationBackendPort, FaceDetectorPort, LandmarkDetectorPort,
                       # SegmentationPort, InferenceRuntimePort, ModelRegistryPort,
                       # ArtifactRepositoryPort, WorkflowExecutorPort
  application/
    image_tools/       # ToolRegistry, ProcessingService, PreviewService, GraphService
    facial/            # DetectionService, LandmarkService, SegmentationService, MeasurementService
    ml_studio/         # ModelRegistryService, ModelLoader, InferenceService
    workflows/         # WorkflowService, WorkflowExecutor, DecisionService, ReviewService
    results/           # ResultManager (artifact commit, lineage, deletion cascade)
  infrastructure/
    image_processing/  # opencv_backend, numpy_backend (reference and colour), capability matrix
    ml_runtime/        # onnx_runtime adapter, session cache
    model_adapters/    # typed pre/post-processing per model family
    persistence/       # artifact_store (TIFF, NPZ, JSON), graph_store, schema v2 migrations
    model_storage/     # model cache, pack installer, signature verification
  presentation/
    tools/  matrix/  compare/  facial/  studio/  workflows/  overlays/
```

PyTorch is not part of this tree; export tooling lives under `tools/model_export/` in the development environment.

### 5.3 Component interaction

| Caller | Service | Collaborators | Result |
| --- | --- | --- | --- |
| Tools dock | ProcessingService | ToolRegistry, backend resolver, Task Coordinator | Preview (ephemeral) or applied node and derived asset |
| Facial panel | DetectionService, LandmarkService | Model adapters, Task Coordinator, ResultManager | Face records, landmarks, masks as artifacts |
| ML/DL Studio | InferenceService | ModelRegistryService, ONNX Runtime adapter, ResultManager | Inference run and typed outputs |
| Workflow editor/monitor | WorkflowExecutor | DecisionService, ProcessingService, InferenceService, ReviewService | Workflow run, decisions, graph nodes |
| All of the above | ResultManager | ArtifactRepositoryPort, journal, graph store | Atomic commit, lineage, deletion cascade |

All mutation of project state occurs on the GUI thread (ADR-021); workers return immutable results.

### 5.4 Core abstractions (ADR-026, ADR-027, ADR-029)

```python
@dataclass(frozen=True)
class OperationSpec:                       # domain: declarative, no backend imports
    operation_id: str                      # "denoise.gaussian"
    version: str                           # version of the semantics; bump on any numeric change
    category: str
    params: ParamSchema                    # types, ranges, defaults, units, visibility rules
    inputs: tuple[ArtifactType, ...]
    outputs: tuple[ArtifactType, ...]
    dtype_policy: DtypePolicy              # PRESERVE | FLOAT32 | EXPLICIT
    exec_class: ExecClass                  # POINTWISE | LOCAL | TWO_PASS | WHOLE_IMAGE | GEOMETRIC
    accepts_nonfinite: bool
    def halo(self, params) -> int: ...     # pixels of context a tile needs
    def estimate(self, shape, dtype, params) -> ResourceEstimate: ...   # peak bytes, cost class
    def validate(self, info: ArtifactInfo, params) -> ValidationResult: ...

class OperationBackendPort(Protocol):      # infrastructure adapter
    backend_id: str; backend_version: str
    def capability(self, operation_id: str) -> BackendCapability: ...  # dtypes, channels, max kernel,
                                                                       # deterministic, tile-safe
    def run(self, spec: OperationSpec, data: ImageView, params,
            ctx: ExecutionContext) -> OperationResult: ...
```

`ExecutionContext` carries the cancel token, progress reporter, tile scheduler and contextual logger. `OperationResult` carries artifacts, the coordinate transform, metrics and warnings. Specifications are registered once in the **ToolRegistry**; the **backend resolver** chooses the first backend whose capability matrix accepts the input (dtype, channels, kernel size), falling back (for example OpenCV to NumPy) and recording the chosen backend in provenance. Results from different backends are never mixed within one cached node.

**Artifact types.**

| Type | Content | Typical producer | Storage |
| --- | --- | --- | --- |
| Image | Raster in native dtype, channel names, optional effective range | Crop, filters, colour, enhancement | Lossless TIFF |
| Field | Float32 scalar or vector field | Gradient magnitude and direction, LoG response | TIFF (float32) |
| Mask | Boolean or uint8 label array with legend | Canny, face parsing | Compressed NPZ or PNG |
| Geometry | Boxes, points, polygons with coordinate convention | Detectors, landmarks | JSON |
| Table | Named measurements and metrics | Quality metrics, geometry measurements | JSON and CSV on export |
| ModelOutput | Typed result of an inference run (box, landmark or mask sets) | Inference service | JSON plus Mask/Geometry artifacts |

Every artifact has an id, a content hash, a type, its producing node and a coordinate transform to its source.

### 5.5 Execution classes and tiled processing (ADR-035)

| Class | Definition | Examples | Execution |
| --- | --- | --- | --- |
| POINTWISE | Output pixel depends only on the same input pixel | Gamma, fixed-range stretch, colour conversion | Row bands, halo 0 |
| LOCAL | Depends on a bounded neighbourhood | Gaussian, median, bilateral, non-local means, Sobel, Laplacian, LoG | Tiles with halo = `spec.halo(params)`; edge tiles padded with the selected border mode; result cropped |
| TWO\_PASS | Needs a global statistic before pointwise application | Histogram equalisation, normalisation, percentile stretch, quality metrics | Pass 1 streams exact statistics with the v1.0 analysis engine; pass 2 applies row bands |
| GEOMETRIC | Output sample maps to a source location | Crop, rotate, resize | Output tiles; source region = inverse-mapped bounds plus interpolation margin |
| WHOLE\_IMAGE | Not tile-local | CLAHE (tile-grid interpolation), Canny (hysteresis linking) | Full array, strict size limit; tiled variants considered later |

**Invariant (tested for every tile-capable operation):** tiled output equals whole-image output exactly for integer outputs and within 1e-6 relative for float outputs, for any tile size, tile order and thread count. A per-operation **cost model** feeds the Task Coordinator's admission control and the size-limit check of FR-036-01; limits are benchmarked per operation and published, never claimed globally.

### 5.6 Normative numeric, colour and coordinate conventions (ADR-030)

#### 5.6.1 Numeric policy

| Topic | Convention |
| --- | --- |
| Representation | Native-dtype NumPy arrays, shape (H, W) or (H, W, C); channel order R, G, B(, A). OpenCV adapters convert to and from BGR at the adapter boundary only |
| Dtype policy | PRESERVE for filters, geometry and enhancement; FLOAT32 for fields, normalisation and non-RGB colour spaces; EXPLICIT when the user selects the output type. A change of dtype is never implicit |
| Intermediates | uint8 and uint16 inputs use float32 intermediates when exactness is provable (uint16 to float32 is exact); uint32, int32 and float64 use float64 |
| Integer rounding | Round to nearest, ties to even, with saturation; the saturated-pixel count is recorded |
| Value range | Integer types use the full dtype range unless the asset or user declares an effective range (for example 12-bit in uint16). Float inputs use the declared range, otherwise the observed \[min, max\], recorded in provenance |
| Non-finite values | Operations declare `accepts_nonfinite`; by default they reject non-finite input with the remedy "replace non-finite with value" |
| Alpha | Colour operations and filters act on colour channels; alpha is preserved. Geometric operations transform alpha with the same interpolation. Premultiplied-alpha handling is deferred |
| Threads | OpenCV internal threading set to 1 inside workers (ADR-042) so results do not depend on thread count and cores are not oversubscribed |

#### 5.6.2 Colour conventions

| Space | Definition | Output | Notes |
| --- | --- | --- | --- |
| RGB | sRGB-encoded values as stored; ICC profiles are not applied in v1.x | native | Same assumption as the viewer |
| Grayscale | Y = 0.2126 R + 0.7152 G + 0.0722 B on encoded values; Rec. 601 weights (0.299, 0.587, 0.114) selectable | PRESERVE (half-up rounding for integers) | Equals Pecha 1.0 luminance; OpenCV's default Rec. 601 conversion is not used for the default |
| HSV | H in degrees \[0, 360), S and V in \[0, 1\], V = max(R, G, B) divided by the range maximum | float32 | Not OpenCV's 8-bit 0–179 hue; an 8-bit OpenCV-compatible export is an explicit option |
| CIELAB | CIE 1976 L*a*b\*, D65 white, 2° observer, sRGB primaries with the IEC 61966-2-1 transfer function, no chromatic adaptation | float32: L\* in \[0, 100\], a\*, b\* unbounded (about ±128) | Colorimetric assumptions shown in the tool info |
| YCbCr | Y = Kr R + (1−Kr−Kb) G + Kb B; Cb = (B−Y) / (2(1−Kb)); Cr = (R−Y) / (2(1−Kr)). Default BT.601 full range (Kr 0.299, Kb 0.114); BT.709 (Kr 0.2126, Kb 0.0722) and limited range (8-bit Y 16–235, C 16–240) selectable. Channel order Y, Cb, Cr | float32: Y in \[0, 1\], Cb and Cr in \[−0.5, 0.5\] | Offset-binary storage option for 8-bit |

**Round-trip tolerances:** float32 ≤ 1e-5 absolute in normalised units; uint8 and uint16 ≤ 1 LSB. The product path for HSV, LAB and YCbCr is a vectorised float32 NumPy implementation for **all** dtypes, which guarantees uniform conventions; OpenCV accelerates a conversion only on dtypes where a parity test against the NumPy path passes. Independent oracle: colour-science (development only).

#### 5.6.3 Coordinate conventions

| Topic | Convention |
| --- | --- |
| Pixel indices | Integers, origin top-left, x right, y down; used by ROI, matrix inspector and pixel inspector (unchanged from Pecha 1.0) |
| Continuous coordinates | Float; the top-left corner of the top-left pixel is (0, 0); the centre of pixel (i, j) is (i + 0.5, j + 0.5). Identifier `pecha.corner.v1`. Used by boxes, landmarks and polygons. Adapters convert from model conventions (many treat integers as pixel centres) at the boundary |
| Boxes | (x, y, w, h), float, half-open extent |
| Coordinate transform | Every derived artifact stores a transform from its own coordinates to its source: identity, translation (crop), or affine 2×3 float64 (rotate, resize). Transforms compose by matrix multiplication along the graph. Points map exactly; boxes map to the axis-aligned bounds of mapped corners (flagged approximate under rotation); masks are resampled with nearest-neighbour |
| Orientation | Analysis uses the stored pixel grid. Face detection offers an explicit **auto-orient** working-image step (EXIF orientation, on by default) recorded with its transform |

#### 5.6.4 Filter and edge conventions

| Topic | Convention |
| --- | --- |
| Border modes | Reflect-101 (mirror without repeating the edge pixel, the default), Reflect, Replicate, Constant(value); the selection is recorded |
| Sigma and radius | Gaussian sigma is in pixels; kernel size is derived as 2·ceil(3σ)+1 unless set explicitly; OpenCV's sigma = 0 auto-derivation is not used |
| Intensity-scale parameters | Bilateral `sigma_color`, non-local-means strength and Canny thresholds are expressed as fractions of the value range, so presets behave identically for 8-bit and 16-bit data |
| Correlation vs convolution | OpenCV `filter2D` computes correlation. Pecha defines each kernel so that a positive Gx means intensity increases left to right and a positive Gy means it increases top to bottom |
| Gradient units | Derivative operators are normalised to intensity change per pixel (Sobel 3×3 divided by 8, Scharr by 32, Prewitt by 6); each operator's scale factor is documented in §6 |
| Direction | θ = atan2(Gy, Gx) in degrees in \[−180, 180) in image coordinates (y down), so positive angles appear clockwise |
| Magnitude | L2 by default; L1 optional |
| Laplacian and LoG | Output float32 without saturation; LoG kernel radius ceil(3σ); scale-normalised response (multiplication by σ²) optional |
| Resampling | Integer outputs saturate; reduction defaults to area interpolation to avoid aliasing |

### 5.7 Processing graph semantics (ADR-028)

- **Nodes are immutable.** Node identity is the SHA-256 of canonical JSON containing operation id and version, backend id and version, canonicalised parameters, and the content hashes of all inputs. Source assets are leaves identified by their SHA-256.
- **Cache rule.** A node with an existing identity is reused, never recomputed. A backend or operation version change alters identity, so stale cache can never be reused.
- **Revision, not mutation.** Editing parameters creates a new node linked to the previous revision. Dependants of the old output are marked Stale; **Regenerate** creates new revisions of the stale chain; earlier revisions remain until the user purges them.
- **Materialisation.** Applied nodes are persisted. Intermediate nodes of a multi-operation chain are persisted when "keep intermediates" is set, otherwise cached with eviction; they remain regenerable because provenance is always recorded. Regeneration under a different backend version raises a warning.
- **Failures** are recorded as nodes with status Failed and no output.
- **Transforms** compose along the graph so any point or box can be mapped between a derived artifact and its source.
- **Mutation** of the graph happens on the GUI thread; execution happens in tasks; artifact files are written before the manifest commit (PCH-SRS-001 §7.5).

```json
{
  "node_id": "node_3f9c…", "revision": 2, "parent_revision": "node_77aa…",
  "operation_id": "denoise.gaussian", "operation_version": "1.0.0",
  "backend": { "id": "opencv", "version": "4.x.y" },
  "params": { "sigma_x": 1.5, "sigma_y": 1.5, "border": "reflect101" },
  "inputs": ["art_0a12…"], "outputs": ["art_5be9…"],
  "input_hash": "sha256:…", "dtype_policy": "preserve", "saturated_pixels": 0,
  "transform": { "type": "identity" },
  "status": "succeeded", "started_at": "…", "duration_ms": 312,
  "env": { "numpy": "…", "opencv": "…", "pecha": "1.1.0" }, "warnings": []
}
```

### 5.8 Preview semantics (ADR-039)

- **Default: region preview at 1:1.** The operation runs on the visible viewport region at full resolution, capped at 4 MP (centred window with a visible notice when larger), with its halo, so the preview is what Apply will produce for that region.
- **Global statistics.** TWO\_PASS operations take their statistics from the full image (cached after the first pass, with progress), never from the preview window.
- **Proxy preview** (down-sampled) is optional, offered only for operations declared scale-equivariant, and labelled **Approximate**.
- **Responsiveness.** Parameter changes are debounced (150 ms); a new preview cancels the in-flight one (latest wins); previews run at interactive priority and live in an in-memory LRU, never in the graph.
- **Compare modes:** toggle, split slider, side-by-side, and difference map with statistics (mean absolute difference, maximum difference, changed-pixel fraction).

### 5.9 Facial analysis architecture (ADR-033)

#### 5.9.1 Pipeline and ports

The subsystem is independent of the traditional tools but reuses the readers, Task Coordinator, artifact store and overlay layer.

1. **Working image preparation.** Optional auto-orient, explicit conversion to the colour model and dtype the model card requires (for example 16-bit to 8-bit), each recorded as a step with its transform and any quantisation.
2. **Detection** through `FaceDetectorPort` returns zero or more faces per image.
3. **Review** (optional per policy): the user accepts, corrects or rejects boxes.
4. **Landmarks** through `LandmarkDetectorPort` and **segmentation** through `SegmentationPort`, both per face and using the reviewed box when present.
5. **Measurements** from landmarks; **visualisation** and **recording** through the ResultManager.

Every adapter declares its input requirements, output schema id and model card reference. No adapter output is interpreted outside its declared schema.

#### 5.9.2 Landmark schemas

A schema is a declarative document: ordered point names, named groups, connectivity (polylines for overlays) and the left/right convention used. The registry includes at least the following, and each model adapter declares which schema it emits.

| Schema id | Points | Groups |
| --- | --- | --- |
| `pecha.lm5` | 5 | Eye centres (2), nose tip, mouth corners (2) |
| `ibug68` | 68 | Jaw 0–16, brows 17–26, nose 27–35, eyes 36–47, mouth 48–67 (layout only; not a model) |
| `dense` | 400+ | Group-indexed mesh (face oval, eyes, brows, lips, nose) with per-model index tables |

Every schema defines a mapping to the canonical `pecha.lm5` subset, so different models can be compared without changing the GUI.

#### 5.9.3 Data model

| Entity | Key fields |
| --- | --- |
| FaceRecord | face\_id (scoped to one run and image), run id, input artifact id, box\_model, box\_reviewed (nullable), review\_status (unreviewed, accepted, corrected, rejected), score, detector provenance, scale factors, coordinate convention |
| LandmarkRecord | face\_id, schema id, points float32 (N, 2), confidence and visibility arrays (optional), model provenance |
| SegmentationRecord | face\_id, taxonomy id, label-map artifact id, task (semantic or instance), architecture, model provenance, per-label confidence if available |
| MeasurementRecord | face\_id, measurement id, value, unit, normalisation, validity flags, landmark record id |
| InferenceRun | run id, image checksum, model id and checksum, runtime and provider, parameters, input conversion steps, timings, outputs |
| ReviewRecord | target id, outcome, timestamp, previous and new values |

Model output, manual correction and ground truth are distinct kinds and are never merged. There is no identifier that persists across images or runs (PR-11).

#### 5.9.4 Measurement catalogue (initial)

| ID | Measurement | Definition | Requires |
| --- | --- | --- | --- |
| GM-01 | Inter-ocular distance | Distance between eye centres; the normaliser for the others | lm5 or mapped |
| GM-02 | Eye-line roll angle | Angle of the eye-centre line against the image x-axis | lm5 or mapped |
| GM-03 | Mouth width ratio | Mouth-corner distance divided by GM-01 | lm5 or mapped |
| GM-04 | Nose width ratio | Nostril-extent distance divided by GM-01 | ibug68 or dense |
| GM-05 | Face width-to-height ratio | Jaw-extent width divided by oval height | ibug68 or dense |
| GM-06 | Eye aperture ratio | Eyelid opening divided by eye width, per eye | ibug68 or dense |
| GM-07 | Mouth aperture ratio | Lip opening divided by mouth width | ibug68 or dense |
| GM-08 | Landmark extent aspect ratio | Width over height of the landmark bounding box | any |

Measurements are geometric quantities in the image plane. They are affected by pose, perspective and lens distortion, are flagged when landmark confidence is low, and are not interpreted as states, traits or attributes.

#### 5.9.5 Segmentation taxonomy

The canonical taxonomy `pecha.facelabels.v1` contains: 0 background, 1 face skin, 2 and 3 eyebrows, 4 and 5 eyes, 6 nose, 7 upper lip, 8 lower lip, 9 mouth interior, 255 other or unmapped. Each ML model declares a mapping from its native classes; unmapped classes become 255. The baseline **landmark-derived masks** rasterise polygons from landmark groups and need no segmentation model. Task (semantic or instance) and architecture (for example U-Net, DeepLabV3+, Mask R-CNN) are separate metadata fields.

### 5.10 ML runtime and model registry (ADR-031, ADR-032)

#### 5.10.1 Model card

| Field | Description |
| --- | --- |
| model\_id, name, version | Unique identity and human-readable name |
| task | Closed enumeration: `face_detection`, `face_landmarks`, `face_parsing` |
| architecture | For example CNN single-shot detector, U-Net |
| format | ONNX with opset version |
| input and output specification | Tensor names, shapes, dtypes, colour order, normalisation, resize or letterbox policy, output decoder id |
| pre- and post-processing adapter ids | Typed adapters from the adapter library |
| checksum | SHA-256 of the model file (and any external data) |
| licence record | SPDX identifiers and URLs for code, weights and training data |
| source and publisher | Provenance |
| training-data summary | Dataset cards, consent and licence status |
| intended and prohibited use | Statements shown in the UI |
| evaluation summary | Metrics, subgroup results, resource profile (memory, time per input size) |
| known limitations | Shown in the UI before first use |
| trust level, signature, MRB record | Official or user-imported; approval evidence |

#### 5.10.2 Registry storage

The application-managed model cache lives in the user data directory (`~/.local/share/pecha/models/<model_id>/<version>/`). **Projects store references only** (id, version, checksum) in the manifest, so projects stay portable and small; Draft 0.1's per-project `model_registry.json` is not adopted. Official models arrive only as an offline signed model pack installed by the user; there are no automatic downloads.

#### 5.10.3 Adapter contract

`preprocess(image, card) -> (tensors, mapping)`, `run(tensors) -> raw outputs`, `postprocess(raw, mapping) -> typed result` where the typed result is a set of boxes, landmark sets or label maps. The mapping records resize, letterbox and coordinate conversions so results map back exactly. The GUI has no path that returns arbitrary tensors; a developer-only tensor viewer exists in debug builds and is excluded from release builds (PR-05).

#### 5.10.4 Model-loading safety rules

- Only ONNX files; no pickle-based formats; PyTorch is never loaded by the product.
- External-data references must resolve inside the model directory (same path-guard as projects); custom-operator libraries are disabled; session options are fixed by the application.
- SHA-256 verified at import and re-verified when size or modification time changes; input and output names, shapes and dtypes validated against the card; mismatches reject the model.
- Maximum model file size (default 500 MB) and maximum input tensor size are enforced to prevent memory exhaustion.
- User-imported models are marked unverified, show a warning, and are excluded from automated workflows unless allow-listed.

#### 5.10.5 Runtime, resources and reproducibility

- One ONNX Runtime environment; a session cache (default two sessions, LRU) counted in the memory budget; load and unload are tasks.
- CPU execution provider by default. Optional providers (for example GPU) come from a separate add-on pack, are auto-detected at start, and run with concurrency 1 per device.
- Intra-op threads are taken from the Task Coordinator's thread budget (§5.14).
- Each run records runtime version, provider, thread count and graph-optimisation level. ML reproducibility is **tolerance-based** (NFR-035), not bit-exact.
- Cancellation acts between inference calls; terminating a call in progress is assessed in S-11.

### 5.11 Workflow engine (ADR-034)

#### 5.11.1 Concepts

| Concept | Meaning |
| --- | --- |
| WorkflowDefinition | Versioned, reusable template: nodes, edges, conditions, parameters, model dependencies, review points |
| WorkflowRun | One execution of a definition on one or more inputs; owns its decisions and reviews |
| ProcessingGraph | Provenance record of what was executed; written by manual tools and by workflow runs alike |
| RulePack | Versioned set of decision rules with calibration evidence |
| DecisionRecord, ReviewRecord | Why a step was taken or skipped, and what a human decided |

#### 5.11.2 Definition and execution

Node types: `operation`, `inference`, `condition`, `review`, `for_each_image`, `export`. Edges are typed by artifact type. Validation rejects cycles, type mismatches, unknown operation or rule versions, missing or untrusted models, and resource estimates beyond limits. Conditions use a declarative grammar (`all`, `any`, `not`, comparisons on named metrics with units); no code is evaluated.

Execution is topological with per-node failure policy (stop, skip, continue flagged). Nodes are idempotent through the graph's content-addressed cache, so a run **resumes from the last committed node** after a crash. A review node moves the item to `AwaitingReview` (persisted) while other images continue. A failed or cancelled workflow never presents partial outputs as valid.

#### 5.11.3 Quality metrics and decision service

| Metric | Estimator | Units | Limitations |
| --- | --- | --- | --- |
| noise\_sigma | Robust high-pass estimate (Laplacian-residual or finest-scale wavelet MAD) on luminance | Fraction of value range | Assumes additive, roughly white noise; biased upward by texture |
| sharpness | Variance of the Laplacian on luminance (gradient energy as alternative) | Relative index | Scale- and content-dependent; meaningful only when comparing like with like |
| contrast | RMS contrast and percentile spread (p99 − p1) | Fraction of value range | Depends on scene content |
| clipping | Fraction of samples at dtype minimum or maximum, per channel | Fraction | Cannot distinguish deliberate saturation |
| exposure | Median relative to value range | Fraction | Scene-dependent |
| face\_size | Short side of the reviewed face box | Pixels | Requires a detection |

The **decision service** evaluates a RulePack against measured values and returns one of Apply, Skip, Recommend, RequestReview or Reject-with-reason, with the evidence. Automation levels: **Advisory** (recommend only), **Assisted** (apply after a review checkpoint; default), **Automatic** (apply and log; permitted only for a calibrated rule pack approved by the MRB).

**Calibration rule.** Thresholds are set on a development split and validated on a held-out split. A preprocessing rule is admitted only if downstream task metrics (detector recall or AP, landmark NME) with the rule are not worse than without it beyond a stated margin. Image-quality metrics such as PSNR and SSIM alone are insufficient, because denoising or contrast enhancement can reduce detector accuracy on models trained on natural images.

#### 5.11.4 Explainability

Each decision record stores the metric values, rule id and version, thresholds, outcome, and any user override. The monitor shows a "Why?" panel per step; users may force or skip supported steps, and every override is recorded. The workflow log reads as the draft's example, but every line is backed by a stored record.

### 5.12 Presentation design

- **Tools dock.** Category tree with search, favourites and recent tools; a parameter panel generated from the schema; preview, Apply, Cancel, Reset, Compare and Add-to-workflow actions; status line with backend, time and warnings.
- **Compare view.** Toggle, split slider, side-by-side and difference map, with before/after histograms.
- **Operation history.** Per-asset chain with revisions, stale markers, jump and branch.
- **Matrix inspector (ADR-041).** A table model that reads only visible cells from the source array through region reads, with an LRU page cache, coordinate headers, go-to, channel selector, value search and export. It never materialises the full matrix.
- **Overlays.** A layer panel (Detections, Landmarks, Masks, Fields) with per-face visibility, opacity and colour-blind-safe palettes; points and polylines carry non-colour cues; model output is visually distinct from manual edits.
- **ML/DL Studio (ADR-038).** A perspective of the main window swapping docks: model manager and card viewer (left), inference viewer (centre), configuration and results (bottom); detachable on request.
- **Workflow editor and monitor.** Node-link canvas with palette, property panel and validation badges; monitor with run table, per-node status, decision log and review queue.

### 5.13 Persistence (ADR-040, ADR-037)

#### 5.13.1 Project layout (additive; existing 1.0 paths unchanged)

```text
MyProject/
├── MyProject.pechaproj                 # manifest, schema_version 2
├── assets/asset_000001/<original>      # sources (unchanged)
├── thumbnails/
├── analysis/asset_000001/              # v1.0 statistics runs (unchanged)
├── artifacts/                          # NEW: every derived artifact
│   └── art_<id>/  artifact.json + payload (.tif, .npz, .json)
├── processing/graphs/<graph_id>.json   # NEW
├── workflows/                          # NEW
│   ├── definitions/<id>.json
│   └── runs/<run_id>/  run.json, decisions.json, reviews.json
├── exports/
└── .pecha/  lock.json  journal/  trash/
```

The project remains a directory whose commit point is the manifest. Draft 0.1's relocation of sources to `assets/originals/` is rejected because it would require migrating shipped projects. Model weights and rule packs live in the application data directory, not in the project.

#### 5.13.2 Manifest v2 and compatibility

The manifest gains index arrays only (`artifacts`, `graphs`, `inference_runs`, `workflows`, `workflow_runs`, `model_refs`); bulk data stays in files. The 1→2 migration is pure and additive (no file moves), backs up as `MyProject.pechaproj.v1.bak`, and is covered by fixtures from Pecha 1.0 projects. Pecha 1.0 refuses a v2 project with an upgrade message (PCH-SRS-001 §7.7). Unknown `x-` keys are preserved. Commit protocol, journal and recovery of PCH-SRS-001 §7.5 apply unchanged: artifacts are written first under unique ids; the manifest is the commit point.

#### 5.13.3 Storage formats

| Artifact | Format |
| --- | --- |
| Image, Field | Lossless TIFF via the existing tifffile adapter (uint8, uint16, float32); Deflate compression |
| Mask, label map | Compressed NPZ (PNG label map on export) |
| Geometry, Table, ModelOutput | JSON with round-trip float representation; CSV on export |

#### 5.13.4 Retention and deletion cascade

Deleting a derived artifact reports dependants and offers cascade. **Delete facial analysis data** (per face, per image, or per project) removes face, landmark, segmentation, measurement and inference records, the artifacts they produced, dependent graph nodes, derived crops, thumbnails, entries in the export index, and rewrites journal snapshots; it produces a deletion report and a verification pass (§8.3). Deletion removes files and references; physical erasure depends on the file system and storage device, so the user guide recommends full-disk encryption, and best-effort overwrite is a Could. A project-level storage indicator and "Purge intermediates" command limit growth.

### 5.14 Concurrency and resource budgeting (ADR-042)

- **Thread budget.** Total compute threads ≤ the configured limit (default cores − 1). Qt workers use one OpenCV thread each; ONNX Runtime intra-op threads are drawn from the same budget; no layer may create its own pool.
- **Admission control** (extends PCH-SRS-001 §6.4) accounts for tile memory, loaded model sessions, caches and GPU slots; the operation and model cost models supply the estimates, and observed peaks are compared with them in tests (NFR-029).
- **Priorities.** Preview (interactive, latest-wins), apply and inference (normal), workflow batch (background, capped at 50% of workers while interactive tasks exist).
- **Cancellation propagates** from a workflow run to its child tasks; the event-loop watchdog of PCH-SRS-001 stays active in CI and debug builds.

## 6. Operation Catalogue

Defaults below are initial; they are fixed after spikes S-06 and S-08. All operations declare dtype policy, size limits and cost model through their `OperationSpec` (FR-036-01). "Oracle" is the independent reference used in tests (§9.3); oracles are development-only dependencies.

### 6.1 Image-processing operations

| Operation | Class | Backend | Native dtypes | Key parameters (defaults) | Limits and notes | Oracle |
| --- | --- | --- | --- | --- | --- | --- |
| `geom.crop` | GEOMETRIC | NumPy | all | x, y, width, height | Within bounds; transform = translation | NumPy slice |
| `geom.rotate90` | GEOMETRIC | NumPy | all | quarter turns 1–3 | Exact permutation | `np.rot90` |
| `geom.rotate` | GEOMETRIC | OpenCV warp | uint8, uint16, float32 (others via float64 NumPy) | angle, interpolation (bilinear), canvas (expand), border (constant 0) | ≤ 100 MP; stores 2×3 float64 transform | Analytic point mapping; skimage rotate |
| `geom.resize` | GEOMETRIC | OpenCV resize | uint8, uint16, float32 | scale or size; interpolation Auto (area down, bicubic up) | Output ≤ 100 MP; saturation count recorded | NumPy reference of the documented kernels |
| `color.convert` | POINTWISE | NumPy float32; OpenCV acceleration after parity | all | source, target, standard (BT.601), range (full) | No dtype change unless set | colour-science; hand vectors |
| `color.grayscale` | POINTWISE | NumPy | all | weights Rec. 709 | Equals Pecha 1.0 luminance | PCH-SRS-001 §6.7 reference |
| `denoise.gaussian` | LOCAL | OpenCV | uint8, uint16, float32 | σx = σy = 1.0 px; border Reflect-101 | halo = ceil(3σ) | `scipy.ndimage.gaussian_filter` |
| `denoise.median` | LOCAL | OpenCV; SciPy fallback | uint8 any k; uint16, float32 small k (confirm in S-06) | k = 3 | halo = k // 2 | `scipy.ndimage.median_filter` |
| `denoise.bilateral` | LOCAL | OpenCV | uint8, float32; uint16 via float32 | σspace 3 px; σcolor 0.1 of range | halo from σspace; slow-preview class | Property tests; skimage parity within documented differences |
| `denoise.nlm` | LOCAL (large halo) | OpenCV | uint8 native; others via explicit recorded scaling (S-06) | strength 0.05 of range; patch 7; search 21 | Default limit 24 MP; memory estimate before start; slow-preview class | Quality metrics on synthetic noise |
| `enhance.hist_eq` | TWO\_PASS | NumPy LUT | uint8, uint16 | mode Luminance | CDF mapping with cdf\_min normalisation | Formula reference |
| `enhance.clahe` | WHOLE\_IMAGE | OpenCV | uint8, uint16 | clip 2.0 (multiple of uniform bin); grid 8×8; mode Luminance | ≤ 50 MP | Property tests (clip bound, range) |
| `enhance.gamma` | POINTWISE | NumPy LUT | integers, float32 | γ = 1.0; input range | Maps through normalised range, clips | Formula |
| `enhance.stretch` | POINTWISE / TWO\_PASS | NumPy | all | lo, hi or percentiles; output range | Percentiles from the full image | Formula |
| `normalize.*` | TWO\_PASS | NumPy | all → float32 | mode min–max; output \[0, 1\]; per-channel option | Statistics recorded; analytical normalisation | Formula, exact range |
| `edge.sobel` | LOCAL | OpenCV | all → float32 | ksize 3; normalised; magnitude L2 | halo = ksize // 2; direction output | `scipy.ndimage.sobel` with scaling |
| `edge.scharr`, `edge.prewitt`, `edge.roberts` | LOCAL | OpenCV (Scharr); filter kernels | all → float32 | normalised; magnitude L2 | halo 1 | skimage filters |
| `edge.laplacian` | LOCAL | OpenCV | all → float32 | ksize 3 | halo 1; kernel verified by known answers | `scipy.ndimage.laplace` |
| `edge.log` | LOCAL | OpenCV | all → float32 | σ 2.0 px; optional zero-crossing mask | halo = ceil(3σ) + 1 | `scipy.ndimage.gaussian_laplace` |
| `edge.canny` | WHOLE\_IMAGE | OpenCV | uint8 native; wider types need explicit quantisation or a gradient path (S-06) | low 0.1, high 0.3 (range-normalised gradient scale); aperture 3; L2 | ≤ 50 MP; Mask output | Property and F-score tests |
| `quality.*` | TWO\_PASS | NumPy | all | noise, sharpness, contrast, clipping, exposure | Table artifact; estimator limits shown | Synthetic known-answer |

### 6.2 Facial operations

| Operation | Backend | Output | Notes |
| --- | --- | --- | --- |
| `face.detect.haar` | OpenCV cascade | Geometry (boxes) | Baseline; frontal faces; detection at reduced scale with recorded scale factor |
| `face.detect.model` | ONNX adapter | Geometry (boxes, scores) | Admitted models only |
| `face.landmarks.model` | ONNX adapter | Geometry (points) with schema id | Per reviewed box |
| `face.segment.regions` | NumPy rasteriser | Mask (labels) | Landmark-derived polygons; no model |
| `face.segment.model` | ONNX adapter | Mask (labels) with taxonomy mapping | Admitted models only |
| `face.extract` | NumPy | Image | Crop with margin and optional square; transform to source and face id |
| `face.measure` | NumPy | Table | Measurement catalogue §5.9.4 |

## 7. Facial Analysis and ML Governance

### 7.1 Model governance and admission

**Closed task taxonomy.** Registry tasks are exactly `face_detection`, `face_landmarks` and `face_parsing`. Not permitted in any build: recognition, verification, embedding or template extraction, re-identification, attribute classification (age, sex, ethnicity, emotion, health), gaze or biometric templates. Enforcement points: the registry's task enumeration; typed decoders that produce only boxes, landmark sets or label maps; import validation of output specifications against a decoder; a release-build scan proving no embedding decoder or tensor-export path exists; a parametrised test that the registry rejects every non-permitted task; and a code-review checklist item.

**Model Review Board.** Members: Technical Lead, ML lead, CV lead, QA lead, Legal, Privacy reviewer (PO attends). Decisions are by consensus; Legal and Privacy hold veto on licensing and data-protection grounds. The MRB admits a model only when all of the following evidence is recorded.

| Admission criterion | Evidence |
| --- | --- |
| Licence of code, weights and training data permits proprietary commercial redistribution | Licence record (SPDX ids, URLs, counsel note) |
| Provenance and integrity | Publisher, version, SHA-256, signature |
| Complete model card (§5.10.1) including intended and prohibited use | Card review |
| Meets quality gates (§7.3) on approved data | Evaluation report |
| Subgroup and robustness results documented (§7.4) | Fairness and robustness report |
| Loads safely (§5.10.4) | Security test record |
| Resource profile measured | Benchmark on Ref-H and Min-H |

**Lifecycle.** Proposed → Under review → Admitted (Official) or Rejected. A new version requires re-review. If a licence is withdrawn the model is revoked from the pack; existing projects keep their stored results with a banner naming the revoked model. Updates never silently replace a model a project references (FR-027-05).

### 7.2 Sourcing strategy and candidate shortlist (D-15, D-16)

| Option | Approach | Licence risk | Cost and effort |
| --- | --- | --- | --- |
| A | Pretrained weights with permissive code, weight and data terms | Low if verified | Lowest; adapter and evaluation work only |
| B | Train or fine-tune in-house on consented, licensed data (development environment) | Low | High: data collection, annotation, training, evaluation |
| C | Commercial licence for a third-party model or dataset | Contractual | Licence fee plus legal review |
| D | Research-licensed weights used internally for benchmarking only | Evaluation use may itself be restricted | Never shipped; allowed only if terms permit internal evaluation |

The table lists **reported** terms at the time of writing and must be verified in S-14; this document approves none of them.

| Candidate | Role | Licensing points to verify | Notes |
| --- | --- | --- | --- |
| Haar cascades (OpenCV) | Baseline detector | Library Apache-2.0; each cascade file carries its own licence header | Frontal faces; many false positives; tiny |
| YuNet-class light CNN (OpenCV Zoo) | Primary neural detector candidate | Repository reported permissive (MIT); training-data terms | Small ONNX model; five landmarks; decoder written in the adapter |
| BlazeFace and MediaPipe face landmarker family | Permissive alternative with dense landmarks | Code and models reported Apache-2.0; conversion to ONNX alters provenance and tooling licence | Dense mesh landmarks |
| MTCNN | Benchmark only | Implementations vary (MIT common); original weights and training data terms | Multi-stage, slower |
| RetinaFace (InsightFace family) | Benchmark only | Pretrained models reported non-commercial | Likely excluded |
| YOLO-family face detectors | Benchmark only | AGPL-3.0 or commercial enterprise licence | Not a mandatory dependency |
| dlib HOG with 68-point predictor | Not planned | 68-point model trained on iBUG 300-W, reported research-only | HOG deferred (D-15) |
| BiSeNet, U-Net and DeepLabV3+ face-parsing checkpoints | Segmentation candidates | Common checkpoints trained on CelebAMask-HQ, reported non-commercial; architectures are open | In-house training may be required |
| Mask R-CNN | Instance-segmentation architecture | Architecture open; weights per source | Probably unnecessary for single-face parsing |

Face-recognition model zoos (including recognition models distributed alongside detectors) are excluded by policy and shall not be imported.

### 7.3 Quality gates for model admission (initial proposals, ratified by the MRB after S-09 and S-10)

| Task | Metric | Gate |
| --- | --- | --- |
| Detection | AP at IoU 0.5 for faces with short side ≥ 40 px | ≥ 0.90 |
| Detection | False positives per image at the default threshold | ≤ 0.05 |
| Detection | Mean IoU of matched boxes | ≥ 0.80 |
| Landmarks | Mean NME normalised by inter-ocular distance | ≤ 0.05 |
| Landmarks | Failure rate (NME > 0.10) | ≤ 3% |
| Segmentation | Mean IoU over canonical labels | ≥ 0.75 |
| Segmentation | IoU for skin, eyes, mouth | ≥ 0.80 each |
| Resources | Time and memory on Ref-H | Within §9.5 |
| Robustness | JPEG quality 30–90, blur, noise, brightness, in-plane rotation ±30°, occlusion | Degradation curves reported in the card; no pass/fail threshold |
| Subgroups | Detection recall and landmark NME per subgroup | Gap above 5 percentage points (recall) or NME ratio above 1.25 requires a documented limitation and UI warning; MRB may reject |

### 7.4 Datasets, consent and fairness

- **Dataset cards** are mandatory: source, licence, consent basis, collection method, annotation protocol, demographic composition where lawfully recorded, splits, intended use.
- **Public datasets** are used only where their terms permit evaluation for a commercial product; many are research-only and are then excluded (option D rules).
- **In-house consented set:** at least 500 images with written informed consent for evaluation, minimal metadata, encrypted at rest, access-controlled, limited retention and deletion on withdrawal. Annotation by two independent annotators with adjudication and reported agreement.
- **Splits:** a fixed development split and a held-out split; no tuning on the held-out split.
- **Subgroup evaluation** uses attributes only where consented and lawful; attribute labels are stored separately from images with strict access. Results are reported as ranges, not suppressed.
- **Harness:** `tools/eval/` runs deterministically and emits JSON and HTML reports referenced by model cards; heavy evaluations run on demand, not in CI.

## 8. Security and Privacy

### 8.1 Threat model additions (extends PCH-SRS-001 §8.1)

| ID | Threat | Mitigation | Residual |
| --- | --- | --- | --- |
| T-11 | Malicious or malformed ONNX model (external-data traversal, custom operators, oversized tensors, runtime bugs) | §5.10.4 rules; trust levels; current runtime; loader fuzzing; resource caps | Runtime runs in-process; sandboxing considered for a later release |
| T-12 | Code execution through pickle-style model formats | Not supported; PyTorch not shipped | None |
| T-13 | Hostile images or parameters into operations (huge dimensions, NaN, degenerate kernels) | Validation, size limits, no OpenCV decoding, property and fuzz tests | Low |
| T-14 | Workflow or rule-pack JSON abuse (expression injection, cycles, resource blow-up) | Schema validation, DAG only, no code evaluation, caps (500 nodes per definition, 10,000 images per batch), signed official rule packs | Low |
| T-15 | Facial data exposure at rest, in logs, journals or exports | PR-07 to PR-09, PR-12; journals hold indices only; no coordinates in logs | Depends on device security; full-disk encryption advised |
| T-16 | Tampered model pack or supply chain | Signed packs, SHA-256, SBOM | Low |
| T-17 | Repurposing for identification or tracking | Closed taxonomy, typed decoders, no tensor export, no cross-image identifiers, legacy-CLI isolation, intended-use statement | A determined developer could modify the source; controlled by code review and release scan |
| T-18 | Resource exhaustion by batch or workflow | Admission control, per-run caps, cancellation | Low |
| T-19 | Path and symlink attacks on `artifacts/` | PCH-SRS-001 §7.9 path guard applies | Low |
| T-20 | Vulnerable dependencies (OpenCV, ONNX Runtime, NumPy) | Nightly `pip-audit`; patch targets as PCH-SRS-001 §8 | Medium |

### 8.2 Privacy-requirement verification matrix

| Requirements | Verification | Release |
| --- | --- | --- |
| PR-01, PR-02 | First-use test; EULA and guide review; disable-and-re-enable test | 1.2 |
| PR-03, PR-04, PR-05 | Parametrised registry-rejection test; static scan for embedding or attribute decoders and tensor-export code; code-review checklist | 1.2, 1.3 |
| PR-06 | Network-denied test across all facial and Studio flows (NFR-041) | 1.2, 1.3 |
| PR-07 | Ephemeral-mode test: nothing persisted | 1.2 |
| PR-08 | Deletion verification (§8.3) | 1.2 |
| PR-09 | Log, crash-report and journal scan for coordinate and mask patterns | 1.2 |
| PR-10 | Dependency and import review proving the legacy CLI neither reads nor imports facial artifacts | 1.2 |
| PR-11 | Schema inspection and test: no persistent person identifier; face ids reset per run | 1.2 |
| PR-12 | Export test: confirmation shown, notice present | 1.2 |
| PR-13 | Dataset-card audit before any evaluation | 1.2 |

### 8.3 Deletion verification

After a deletion command the verifier (1) scans manifest and graphs for references to deleted ids, (2) scans `artifacts/` for orphan files, (3) scans journal snapshots, (4) scans the export index, thumbnails and caches, and (5) produces a deletion report. Automated tests build projects with many faces, delete at each scope, assert zero residue and intact non-facial data, and interrupt deletion mid-way to prove it resumes idempotently. Deletion is logged without facial data.

## 9. Quality Assurance Plan

### 9.1 Test levels (additions to PCH-SRS-001 §9.1)

| Level | Phase 2 scope |
| --- | --- |
| Unit | Operation specs, parameter schemas, conventions (§5.6), artifact hashing, transform composition, decoders on hand-built tensors |
| Property | Tiling invariance (any tile size, order, thread count); dtype and range preservation; identity parameters; crop and point-operation commutation; transform composition; graph revision and stale propagation |
| Known-answer | Synthetic images with analytically known results |
| Oracle parity | Comparison with SciPy, scikit-image and colour-science (development only) under §9.3 |
| Integration | Operation → graph → artifact → persistence → reload; model import and inference; workflow runs |
| GUI | Tools dock, forms, compare modes, matrix inspector, overlays, Studio, workflow editor and monitor |
| ML evaluation | Offline harness against dataset cards (§9.4) |
| Security and fuzz | Model loader, workflow and rule-pack parsers, operations on hostile arrays |
| Migration and recovery | v1→v2 fixtures; kill during node execution, artifact write, deletion and workflow runs |
| Privacy | §8.2 matrix |
| Performance and memory | §9.5, soak with repeated workflows |
| Packaging | Clean install with OpenCV and ONNX Runtime on Tier 1 targets; model pack install |

### 9.2 Synthetic and golden data

Generators (seeded, in `tools/datasets/`): constant fields; 8-bit and 16-bit ramps; step edges at known positions and angles; checkerboards; circles and rings; Gaussian noise of known sigma (clipped and unclipped); salt-and-pepper noise of known density; colour charts (primaries, grayscale ramp, saturated edges); degenerate sizes (1×1, 1×N, odd dimensions); float images with NaN and Inf; 24 MP and 100 MP images generated on demand. Real-image sets must be licence-cleared; face fixtures in the repository are limited to images whose licence and consent permit redistribution, otherwise they live in a private test store referenced by checksum.

### 9.3 Parity and tolerance table

| Operation family | Oracle | Tolerance |
| --- | --- | --- |
| Crop, rotate90, LUT operations | NumPy | Exact |
| Colour conversions | colour-science and hand vectors | ΔE\*ab ≤ 0.01 for L\*a*b*; ≤ 1e-5 normalised for HSV and YCbCr; round trips per §5.6.2 |
| Gaussian, median | `scipy.ndimage` with border-mode mapping | ≤ 1 LSB for integers; ≤ 1e-5 relative for float32 |
| Bilateral, non-local means | No exact oracle (algorithm variants differ) | Invariants, determinism and PSNR/SSIM gain over the noisy input at known sigma, with baselines set in S-08 |
| Resize, rotate | Analytic mapping and NumPy kernel reference (documented cubic coefficient) | Point mapping ≤ 1e-9; interpolated values ≤ 1 LSB |
| Gradient operators, Laplacian, LoG | `scipy.ndimage` and skimage with documented scaling | ≤ 1e-5 relative; direction ≤ 1e-4 rad |
| Canny | Property tests | F-score ≥ 0.95 against ideal edges at 1 px tolerance on synthetic shapes; determinism |
| Histogram equalisation, gamma, stretch, normalisation | Formula reference | Exact for integers; ≤ 1e-6 relative for float |
| CLAHE | Property tests | Clip-limit bound, output range, local-contrast increase; no exact parity |
| Tiled vs whole-image | Same operation | Exact (integers); ≤ 1e-6 relative (float) |

### 9.4 ML and workflow validation

- **Adapters:** pre- and post-processing, letterbox and scale mapping, non-maximum suppression and landmark decoding are tested on hand-built tensors, independent of any model weights.
- **Model regression:** small licensed fixtures with golden outputs per model version under the §NFR-035 tolerances run in CI; full evaluations run on demand.
- **Rule packs:** reproducible calibration (same splits give the same thresholds) and the downstream **non-inferiority test** of §5.11.3 are release gates for any rule used in Automatic mode.
- **Workflows:** definition fuzzing with Hypothesis (cycles, type mismatches, missing models); golden runs with stored decision logs; kill-and-resume; review-checkpoint persistence; batch of 200 images.
- **Failure semantics:** a workflow that produces an incorrect output has failed even if no component raised an exception.

### 9.5 Performance targets (initial, Ref-H, calibrated in S-06; operations whose cost model exceeds the interactive budget are labelled slow-preview with progress and cancel and are excluded from SC-11)

| Item | Input | Target |
| --- | --- | --- |
| Preview (interactive class) | ≤ 4 MP region | ≤ 300 ms (Gaussian σ ≤ 3 ≤ 100 ms) |
| Gaussian | 24 MP uint8 RGB | ≤ 0.6 s |
| Median k = 5 | 24 MP | ≤ 2 s |
| Bilateral d = 9 | 24 MP | ≤ 4 s |
| Non-local means | 4 MP | ≤ 10 s |
| Histogram equalisation, resize, Sobel | 24 MP | ≤ 0.5 s each |
| CLAHE | 24 MP | ≤ 1.5 s |
| Rotate | 24 MP | ≤ 0.8 s |
| Canny | 24 MP | ≤ 1.2 s |
| LAB conversion (float32 NumPy) | 24 MP | ≤ 4 s |
| Matrix inspector page | 100 MP source | ≤ 100 ms |
| Face detection | 12 MP | ≤ 600 ms |
| Landmarks | per face | ≤ 150 ms |
| Face parsing | per face crop | ≤ 800 ms |
| Model load | ≤ 100 MB model | ≤ 2 s |
| Workflow overhead | per node | ≤ 50 ms excluding operation time |

### 9.6 Gates and defect rules

All gates of PCH-SRS-001 §9.2 apply to the new packages with the same coverage thresholds. Additionally: mutation testing (Should) on colour and edge numerics; **wrong numerical results, silent dtype or range changes, and any violation of the privacy boundary are S1 defects**; a model, dependency or dataset without an approved licence record is a release blocker. Each release runs the full regression suite, the migration fixtures, the packaging matrix and the privacy matrix of §8.2.

## 10. Schedule and Milestones

### 10.1 Planning basis

Two-week sprints; 14 planned sprints (S0 to S13, 28 weeks) followed by a 4-week reserve. The calendar assumes a kickoff on **Monday 18 January 2027** and shifts one-for-one with the real approval date; it must also be adjusted for local public holidays in Sprint 0. Releases 1.1, 1.2 and 1.3 are tagged at the end of S6, S9 and S11. Release 2.0 reaches feature complete at the end of S13, release candidate during the reserve, and general availability on **Friday 27 August 2027** (commit date).

### 10.2 Phases, deliverables, dependencies and acceptance

| Phase | Sprints | Deliverables | Depends on | Acceptance criteria |
| --- | --- | --- | --- | --- |
| P2-0 Discovery | S0 | Approved baseline; D-12..D-23 closed; repository audit; spike reports S-06..S-14; conventions ADRs; UX wireframes; evaluation-data plan | Charter approval | M0 checklist; each spike recorded with data, environment, measurements and recommendation |
| P2-1 Processing foundation | S1–S2 | Specs, parameter schemas, ToolRegistry, ProcessingService, backend resolver, Task Coordinator extensions, artifact store, ResultManager, graph, schema v2 migration, derived assets in browser and viewer | P2-0 | FR-017 criteria; migration fixtures pass; tiling-invariance harness exists |
| P2-2 Tools and basic operations | S3–S4 | Tools dock, forms, preview, compare, history; crop, rotate, resize; colour spaces; matrix inspector; normalisation; quality metrics | P2-1 | FR-016, FR-018, FR-019, FR-021 (normalisation), FR-033 |
| P2-3 Filtering, enhancement, edges; Release 1.1 | S5–S6 | Tiling framework, denoising, enhancement, edges, limits and cost models; hardening, packaging, documentation | P2-2 | AC-01..AC-09; SC-09, SC-11, SC-16; Release 1.1 readiness |
| P2-4 Facial analysis; Release 1.2 | S7–S9 | Detector port, Haar baseline, admitted neural detector, multi-face model, review and extraction, landmark schemas and adapters, landmark-derived masks, ML segmentation if admitted, measurements, privacy controls and deletion cascade | P2-3, S-09, S-10, S-14, MRB decisions | AC-10..AC-14; §8.2 matrix; SC-13..SC-15 |
| P2-5 ML/DL Studio; Release 1.3 | S10–S11 | Registry and cards, import validation, ONNX Runtime adapter, adapter framework, Studio perspective, inference records, model pack, optional GPU add-on if not deferred | P2-4, S-11 | AC-14, AC-15; NFR-028, NFR-033 |
| P2-6 Workflows; Release 2.0 | S12–S13 and reserve | Workflow schema, validator, executor, decision service, review checkpoints, batch execution, editor and monitor, templates, rule-pack calibration; stabilisation | P2-5 | AC-16..AC-21; SC-17; release readiness (§14) |

### 10.3 Technical spikes (time-boxed to 4 person-days each)

| ID | Question | Exit criterion |
| --- | --- | --- |
| S-06 | Which OpenCV and NumPy paths preserve uint8, uint16 and float32 for each operation? Where do BGR, Rec. 601, correlation and range conventions diverge from §5.6? | Dtype and semantics support matrix; parity report; adapter decisions |
| S-07 | Can Gaussian, median, bilateral, two-pass and geometric operations run tiled with bounded memory and exact tiling invariance? | Prototype and benchmark report; halo and cost-model formulas |
| S-08 | Which denoising defaults and limits work on synthetic noise (Gaussian, impulse)? | Evaluation report with PSNR, SSIM and visual review; defaults fixed |
| S-09 | How do Haar and the shortlisted neural detectors perform on licence-cleared data, and what are their resource profiles? | Detector benchmark report; MRB recommendation |
| S-10 | Can landmark and segmentation models be wrapped in typed adapters with schema and taxonomy mapping? | Adapter prototypes; mapping tables |
| S-11 | How does ONNX Runtime behave on Ref-H and Min-H: thread budgeting, memory, cancellation, optional GPU provider? | Runtime configuration report |
| S-12 | Can graph, artifact and schema v2 persistence survive kill-and-recover with 1.0 projects migrated? | Prototype, fixtures, fault-injection results |
| S-13 | Do OpenCV headless, ONNX Runtime and Qt coexist in a PyInstaller onedir on Ubuntu 22.04 and 24.04, and what is the size delta? | Clean-container launch records; size report |
| S-14 | What are the licence and provenance terms of every candidate library, weight file and evaluation dataset? | Licence register with counsel notes; MRB inputs |

### 10.4 Sprint plan (indicative dates, 2027)

| Sprint | Dates | Goal | Key deliverables |
| --- | --- | --- | --- |
| S0 | 18 Jan – 29 Jan | Discover | Baseline approval, repository audit, spikes S-06, S-07, S-12, S-13, S-14 start, wireframes |
| S1 | 1 Feb – 12 Feb | Foundation I | Specs, schemas, ToolRegistry, ProcessingService, backend resolver, Task Coordinator extensions; spikes S-08, S-09 |
| S2 | 15 Feb – 26 Feb | Foundation II | Artifact store, ResultManager, graph, schema v2, derived assets in browser and viewer |
| S3 | 1 Mar – 12 Mar | Tools I | Tools dock, forms, preview, compare, history; crop, rotate, resize |
| S4 | 15 Mar – 26 Mar | Tools II | Colour spaces, matrix inspector, normalisation, quality metrics; spike S-10 |
| S5 | 29 Mar – 9 Apr | Filtering | Tiling framework, denoising, enhancement |
| S6 | 12 Apr – 23 Apr | Edges and Release 1.1 | Edge operators, limits, hardening, packaging, documentation, Release 1.1 |
| S7 | 26 Apr – 7 May | Faces I | Detector port, Haar, neural detector adapter, multi-face model, evaluation harness, privacy controls, detection overlays |
| S8 | 10 May – 21 May | Faces II | Manual correction, extraction, landmark port, schemas, adapter, overlays, export |
| S9 | 24 May – 4 Jun | Faces III and Release 1.2 | Landmark-derived masks, ML segmentation, measurements, deletion cascade, privacy verification, hardening, Release 1.2 |
| S10 | 7 Jun – 18 Jun | Studio I | Model registry, import validation, ONNX Runtime adapter, adapter framework; spike S-11 results applied |
| S11 | 21 Jun – 2 Jul | Studio II and Release 1.3 | Studio perspective, inference records, model pack, hardening, Release 1.3 |
| S12 | 5 Jul – 16 Jul | Workflows I | Workflow schema, validator, executor, decision service, review checkpoints |
| S13 | 19 Jul – 30 Jul | Workflows II | Batch execution, editor and monitor, templates, rule-pack calibration; feature complete |
| Reserve | 2 Aug – 27 Aug | Contingency | Slippage absorption, regression, licence audit, release readiness review, Release 2.0 |

ML and CV engineers run evaluation and licensing work in parallel with S1–S6, which is why the facial and Studio sprints are shorter than their effort alone suggests.

### 10.5 Milestones

| ID | Milestone | Date | Evidence |
| --- | --- | --- | --- |
| M0 | Baseline approved; D-12..D-23 closed | 29 Jan 2027 | Signed §0.2; spike reports |
| M1 | Foundation complete (artifacts, graph, schema v2) | 26 Feb 2027 | Migration fixtures; derived asset round trip |
| M2 | Tools alpha | 12 Mar 2027 | UC-10 with crop, rotate, resize |
| M3 | Release 1.1 feature complete | 16 Apr 2027 | All Release 1.1 Must requirements implemented |
| M4 | Release 1.1 general availability | 23 Apr 2027 | AC-01..AC-09 evidence |
| M5 | Release 1.2 beta | 21 May 2027 | Detection, landmarks, privacy controls demonstrable |
| M6 | Release 1.2 general availability | 4 Jun 2027 | AC-10..AC-14; privacy matrix |
| M7 | Release 1.3 beta | 18 Jun 2027 | Models load and run in Studio |
| M8 | Release 1.3 general availability | 2 Jul 2027 | AC-14, AC-15 |
| M9 | Release 2.0 feature complete | 30 Jul 2027 | Workflows run end to end |
| M10 | Release 2.0 release candidate | 13 Aug 2027 | Regression, migration and privacy suites green |
| M11 | Release 2.0 general availability (commit) | 27 Aug 2027 | §14 checklist signed |

### 10.6 Critical path and parallel work

Critical path: decisions D-12 and D-16 with spikes S-06, S-07, S-12 → processing foundation → operations and Release 1.1 → model admission (S-14, S-09, S-10, MRB) → detection and landmarks → ONNX Runtime adapter → Studio → workflow executor and decision service → Release 2.0. Near-critical: licensing outcome for neural weights (may reduce Release 1.2 to the Haar baseline plus landmark-derived masks), packaging of OpenCV and ONNX Runtime, and large-image tiling. Parallel with float: UX design, documentation, QA infrastructure and evaluation-data collection.

## 11. Work Breakdown Structure, Estimates and Staffing

### 11.1 Team and capacity

| Role | FTE |
| --- | --- |
| Product Owner / PM | 0.5 |
| Technical Lead / Architect | 1.0 |
| Senior Python engineers | 2.0 |
| Computer Vision engineer | 1.0 |
| ML/DL engineer | 1.0 |
| QA / SDET | 1.0 |
| UX/UI designer | 0.4 |
| DevOps / release engineer | 0.3 |
| Technical writer | 0.2 |
| **Total** | **7.4** |

Net capacity at 80% availability: 7.4 × 5 × 0.8 = **29.6 person-days (pd) per week**, giving 828.8 pd over the 28 planned weeks and 118.4 pd in the 4-week reserve. Legal and privacy reviewers are external; their effort is included in WBS 2.4 and 9.6 as coordination time only.

### 11.2 Work breakdown and effort (person-days: minimum / most likely / maximum)

| WBS | Work package | Min | Likely | Max |
| --- | --- | --- | --- | --- |
| **1.0** | **Project management and governance** | **38** | **48** | **60** |
| 1.1 | Planning, reporting, ceremonies | 30 | 38 | 46 |
| 1.2 | Risk, change, MRB and licensing coordination | 8 | 10 | 14 |
| **2.0** | **Discovery and architecture** | **68** | **85** | **113** |
| 2.1 | Repository audit and compatibility report | 4 | 5 | 7 |
| 2.2 | Spikes S-06..S-14 | 30 | 36 | 45 |
| 2.3 | Numeric, colour and coordinate conventions; oracle setup | 6 | 8 | 11 |
| 2.4 | Licensing and provenance review (code, weights, datasets) | 10 | 14 | 20 |
| 2.5 | ADRs 026–042 and PCH-SRS-002 finalisation | 8 | 10 | 14 |
| 2.6 | UX specification and wireframes | 10 | 12 | 16 |
| **3.0** | **Processing foundation** | **68** | **87** | **118** |
| 3.1 | Domain: specs, parameter schemas, artifact types, dtype policy, errors | 8 | 10 | 13 |
| 3.2 | Application: ToolRegistry, ProcessingService, PreviewService, backend resolver | 12 | 15 | 20 |
| 3.3 | Task Coordinator extensions (cost models, latest-wins, resource slots) | 6 | 8 | 11 |
| 3.4 | Artifact store, content hashing, cache, ResultManager | 12 | 15 | 20 |
| 3.5 | Processing graph: nodes, revisions, stale propagation, regenerate | 12 | 16 | 22 |
| 3.6 | Manifest schema v2, migration, journal and recovery integration, fixtures | 8 | 10 | 14 |
| 3.7 | Browser and viewer extension: derived assets, field and mask display, lineage | 10 | 13 | 18 |
| **4.0** | **Tools panel and UX** | **30** | **39** | **54** |
| 4.1 | Tools dock, catalogue, search, favourites | 6 | 8 | 11 |
| 4.2 | Parameter form generator, validation, presets | 6 | 8 | 11 |
| 4.3 | Preview, compare views, before/after histograms, history panel | 10 | 13 | 18 |
| 4.4 | Matrix inspector (virtualised, search, export) | 8 | 10 | 14 |
| **5.0** | **Image-processing operations** | **70** | **92** | **127** |
| 5.1 | Geometry: crop, rotate, resize, transforms | 8 | 10 | 14 |
| 5.2 | Colour spaces and grayscale | 10 | 13 | 18 |
| 5.3 | Denoising: Gaussian, median, bilateral, non-local means | 12 | 16 | 22 |
| 5.4 | Enhancement: histogram equalisation, CLAHE, gamma, stretch | 8 | 11 | 15 |
| 5.5 | Normalisation | 4 | 5 | 7 |
| 5.6 | Edge operators and field outputs | 10 | 13 | 18 |
| 5.7 | Image-quality metrics | 6 | 8 | 11 |
| 5.8 | Tiling, halo and two-pass framework; limits and cost models | 12 | 16 | 22 |
| **6.0** | **Facial analysis** | **83** | **109** | **156** |
| 6.1 | Detector port and adapters, multi-face model | 12 | 16 | 22 |
| 6.2 | Evaluation harness (metrics, reports, dataset cards) | 8 | 10 | 14 |
| 6.3 | Overlays, manual correction, extraction with transforms | 10 | 13 | 18 |
| 6.4 | Landmark port, schemas, adapters | 12 | 16 | 24 |
| 6.5 | Landmark overlays, groups, export | 6 | 8 | 11 |
| 6.6 | Segmentation port, taxonomy, landmark-derived masks, ML adapter | 14 | 20 | 30 |
| 6.7 | Mask overlays and export | 5 | 6 | 9 |
| 6.8 | Measurement catalogue and validation | 8 | 10 | 14 |
| 6.9 | Privacy controls: opt-in, notices, deletion cascade, redaction | 8 | 10 | 14 |
| **7.0** | **ML/DL Studio** | **62** | **82** | **115** |
| 7.1 | Model registry, cards, import wizard, trust levels | 12 | 15 | 20 |
| 7.2 | ONNX Runtime adapter: sessions, providers, thread and memory accounting | 10 | 14 | 20 |
| 7.3 | Adapter framework and schema validation | 8 | 10 | 14 |
| 7.4 | Studio workspace and result inspector | 14 | 18 | 25 |
| 7.5 | Inference records, performance information, export | 6 | 8 | 11 |
| 7.6 | Optional GPU add-on path | 6 | 9 | 14 |
| 7.7 | Model pack: signing, offline install | 6 | 8 | 11 |
| **8.0** | **Workflow engine** | **67** | **90** | **128** |
| 8.1 | Definition schema and validator | 10 | 13 | 18 |
| 8.2 | Executor: topological order, policies, caching, resume | 12 | 16 | 23 |
| 8.3 | Decision service, rule packs, condition grammar | 10 | 14 | 20 |
| 8.4 | Review checkpoints and review UI | 7 | 9 | 13 |
| 8.5 | Batch execution and aggregated results | 8 | 11 | 15 |
| 8.6 | Workflow editor and monitor | 14 | 19 | 27 |
| 8.7 | Templates and rule-pack calibration | 6 | 8 | 12 |
| **9.0** | **Quality engineering** | **96** | **124** | **167** |
| 9.1 | Oracles, generators, golden datasets | 10 | 13 | 18 |
| 9.2 | Unit and integration tests (continuous) | 38 | 48 | 62 |
| 9.3 | GUI test automation | 12 | 16 | 22 |
| 9.4 | Performance, memory and soak testing | 10 | 13 | 18 |
| 9.5 | Security review and fuzzing | 8 | 10 | 14 |
| 9.6 | Privacy and ethics verification | 4 | 6 | 9 |
| 9.7 | Regression, beta and UAT for four releases | 14 | 18 | 24 |
| **10.0** | **Packaging, release and documentation** | **30** | **39** | **54** |
| 10.1 | Dependency integration (OpenCV headless, ONNX Runtime), hooks, size control | 8 | 10 | 14 |
| 10.2 | Packages, model pack, SBOM, notices, signing, clean-install matrix × 4 | 10 | 13 | 18 |
| 10.3 | Documentation: operation reference, model cards, privacy notice, format updates, release notes | 12 | 16 | 22 |
|  | **Subtotal (1.0–10.0)** | **612** | **795** | **1,092** |
| 11.0 | Contingency (15% of most likely) |  | 119 |  |
|  | **Planned total (most likely plus contingency)** |  | **914** |  |

The PERT expectation of the subtotal is (612 + 4 × 795 + 1,092) / 6 = 814 pd, which the plan covers with the 914 pd total. The 795 pd of planned work fits the 828.8 pd capacity of the 28 planned weeks (96% utilisation); the 119 pd contingency corresponds to the 118.4 pd of the reserve. The plan is feasible but has no further slack.

### 11.3 Indicative effort by release

| Release | Effort (pd, indicative) | Content |
| --- | --- | --- |
| 1.1 | 340 | Discovery share, foundation, Tools UI, operations, tiling, QA and packaging share |
| 1.2 | 180 | Facial analysis, evaluation, privacy controls, QA and packaging share |
| 1.3 | 140 | Registry, runtime, Studio, model pack, QA and packaging share |
| 2.0 | 135 | Workflows, decision service, batch, editor, QA and packaging share |
| **Total** | **795** |  |

### 11.4 Reconciliation with the Draft 0.1 estimate (189–276 pd)

| Source of difference | Approximate effort not covered or understated in the draft |
| --- | --- |
| Artifact store, graph, schema v2, derived-asset UI (WBS 3.4–3.7) | 54 pd, absent from the draft |
| Tiling, halo and cost-model framework (3.3, 5.8) | 24 pd, absent |
| Preview, compare and history UI (4.3) | 13 pd, absent |
| Facial analysis (6.0) | 109 pd against 43–66 pd in the draft |
| ML/DL Studio (7.0) | 82 pd against 20–30 pd |
| Workflow engine (8.0) | 90 pd against 24–35 pd |
| Licensing, evaluation harness, privacy controls, privacy verification (2.4, 6.2, 6.9, 9.6) | 40 pd, largely absent |
| Quality engineering over four releases (9.0) | 124 pd against 30–42 pd |

With 4–5 people (taken as 4.5 FTE, 18 pd per week) the planned work takes about 44 weeks and the 914 pd total about 51 weeks, roughly 12 months. The draft's 18–24 weeks for that team provides about 378 pd, close to Release 1.1 alone.

### 11.5 Scope-reduction options (if schedule pressure requires)

| Option | Saving (pd, likely) | Consequence |
| --- | --- | --- |
| C1 Defer the optional GPU add-on (7.6) | 9 | CPU inference only |
| C2 Ship landmark-derived masks only; defer ML segmentation adapter (6.6) | 12 | No ML face parsing in Release 1.2 |
| C3 Form-based sequential workflow editor with read-only graph view (8.6) | 9 | Less flexible authoring in Release 2.0 |
| C4 Defer non-local means (5.3) | 5 | Three denoising filters at Release 1.1 |
| **Total** | **35** | About 4% of planned effort; not a substitute for adequate staffing |

### 11.6 Smaller teams

Two engineers deliver about 8 net pd per week. For the engineering-owned share of the work this implies roughly 18–24 months for the full programme and 8–10 months for Release 1.1 alone. The recommended approach for a small team is strict release-by-release delivery, deferring Releases 1.2 onward until the model licensing outcome is known.

### 11.7 Estimation method and re-baselining

Estimates are three-point values with a most-likely basis. The team re-estimates remaining work at M2, M4, M6 and M8 using measured velocity and spike results, and issues a revised forecast to the Product Owner under change control (PCH-SRS-001 §15.1). Spike results S-06, S-09 and S-14 are expected to move estimates most.

## 12. Risk Register

Scoring as in PCH-SRS-001 §14: Probability (P) and Impact (I) from 1 to 5; Score = P × I; High ≥ 15, Medium 8–14, Low ≤ 7. Risks are reviewed weekly; any risk scoring 15 or more is escalated to the Product Owner immediately with an owner-led plan. IDs continue from R-19 of PCH-SRS-001.

| ID | Risk | P | I | Score | Owner | Mitigation | Trigger / contingency |
| --- | --- | --- | --- | --- | --- | --- | --- |
| R-20 | Licence conflicts in face-model weights or evaluation datasets | 4 | 5 | 20 | PO, LG | D-16 sourcing order; S-14; MRB gate; permissive candidates first | No admissible neural weights by S9: ship Haar plus landmark-derived masks (FR-023-03); consider in-house training or commercial licence |
| R-22 | Backend numeric inconsistencies (BGR order, Rec. 601 vs Rec. 709, 8-bit-only paths, correlation vs convolution, hue range) | 4 | 4 | 16 | CV | §5.6 conventions; S-06 matrix; oracle parity tests; adapter-boundary conversion | Parity failure: use NumPy path or decline the dtype |
| R-32 | Scope creep (3D, recognition, training, extra detectors) | 3 | 4 | 12 | PO | Out-of-scope list; change control; MRB for models | Reject or defer by change request |
| R-21 | Silent loss of precision or range (16-bit to 8-bit, saturation) | 3 | 5 | 15 | CV | Explicit dtype policy; tests asserting output dtype and range; recorded quantisation | Any occurrence is an S1 defect |
| R-24 | Facial-data privacy or regulatory exposure | 3 | 5 | 15 | PO, LG | PR-01..PR-13; opt-in; deletion cascade; local-only; privacy review before 1.2 | Reviewer objection blocks Release 1.2 facial features |
| R-25 | Misuse of facial outputs for identification or tracking | 2 | 5 | 10 | PO | Closed taxonomy, typed decoders, no tensor export, no cross-image ids, legacy-CLI isolation | Release scan failure blocks release |
| R-23 | Memory or time blow-up (non-local means, CLAHE, bilateral, inference) | 3 | 4 | 12 | TL | Cost models; admission control; per-operation limits; benchmarks | Lower published limits |
| R-26 | Performance disparity of detectors and landmark models across groups | 3 | 4 | 12 | ML | §7.3 subgroup gates; documented limitations and UI warnings | MRB rejection or restriction |
| R-27 | Automated preprocessing harms downstream accuracy | 3 | 4 | 12 | CV | Non-inferiority calibration; Assisted default; decision log | Disable the rule; remain Advisory |
| R-28 | Schema v2 migration defects or graph corruption | 2 | 5 | 10 | TL | Additive migration; backups; fixtures; fault injection; atomic commit | S1 process; patch release |
| R-29 | Dependency conflicts and bundle bloat (OpenCV and Qt plugins, ONNX Runtime, GPU wheels) | 3 | 4 | 12 | DO | Headless OpenCV; S-13; model packs separate; GPU add-on separate | Drop optional components |
| R-30 | Malicious or malformed model files | 2 | 4 | 8 | ML | §5.10.4; trust levels; fuzzing | Disable user import |
| R-31 | Graph complexity, stale-propagation defects, storage growth | 3 | 3 | 9 | TL | Property tests; purge tools; storage indicator | Simplify revision UI |
| R-33 | Estimation uncertainty in ML and CV work | 4 | 3 | 12 | PO | Spikes first; re-estimate at M2, M4, M6, M8; contingency | Descope per §11.5 |
| R-34 | Specialist skills unavailable (CV, ML) | 3 | 4 | 12 | PO | Name owners at kickoff; knowledge sharing; documentation | Contractor or schedule change |
| R-35 | Preview latency perceived as poor | 3 | 3 | 9 | SE | Region preview; debounce; latest-wins; slow-preview labelling | UX tuning in reserve |
| R-36 | Evaluation data scarcity or consent delays | 3 | 4 | 12 | QA | Start data plan at S0; consent templates; licence-cleared public data where permitted | Defer neural gate; ship baseline |
| R-37 | GPU provider variability and driver issues | 3 | 2 | 6 | ML | CPU default; optional add-on; separate testing | Defer C1 |
| R-38 | Cross-CPU non-determinism undermines reproducibility claims | 3 | 3 | 9 | ML | Tolerance-based criteria (NFR-035); record runtime and provider | Adjust tolerances with evidence |
| R-39 | Users misread 2D measurements as anthropometric facts | 3 | 3 | 9 | UX | Notices; confidence flags; no interpretation | Reword or remove measurement |
| R-40 | Regression of Pecha 1.0 behaviour | 2 | 4 | 8 | QA | 1.0 suite as gate; import-linter; migration fixtures | Revert and fix before release |
| R-41 | No neural detector passes the licence or quality gate | 3 | 3 | 9 | PO | Early benchmarking (S-09); multiple candidates; in-house option | Release 1.2 ships Haar-only with documented exception |

## 13. Governance Additions

### 13.1 Model Review Board

The MRB (§2.6) meets weekly from S0 to S9 and on demand afterwards. It decides model admission, dataset approval, rule-pack calibration approval and licence exceptions. Minutes and decisions are kept in `docs/governance/mrb/`, and each admitted model links to its record from its model card.

### 13.2 Change control extensions (build on PCH-SRS-001 §15.1)

- Adding, replacing or removing a model, dataset or rule pack requires an MRB decision.
- Any change that touches PR-01..PR-13 requires the Privacy reviewer and the Product Owner.
- A change to numeric conventions (§5.6) or an operation's semantics bumps the operation version, regenerates golden data, and is an architecture-level change request.
- Scope additions displace equal effort unless contingency is released by the Product Owner.

### 13.3 Definition of Done additions

A story involving image operations or models is done only when: the specification and numeric conventions are documented; an oracle and tolerance are stated and tests pass; tiling invariance is verified where applicable; provenance fields are verified; a licence record exists for any new dependency or weight; schema changes have migration fixtures; and, for facial features, the §8.2 checks relevant to the change pass.

### 13.4 Additional reporting metrics

Oracle-parity pass rate; tiling-invariance pass rate; operations with complete specs and limits; model gate status; privacy matrix status; decision-log completeness; performance targets met (§9.5); open licence items.

## 14. Acceptance and Release Readiness

### 14.1 Acceptance criteria

| ID | Criterion | Release | Evidence |
| --- | --- | --- | --- |
| AC-01 | Tools panel functional | 1.1 | FR-016 GUI tests |
| AC-02 | Operations are non-destructive and create derived assets with lineage | 1.1 | Checksum and graph tests (FR-017) |
| AC-03 | Matrix inspector returns exact stored values within performance targets | 1.1 | Numerical and benchmark tests (FR-018) |
| AC-04 | Geometry operations and coordinate transforms correct | 1.1 | Known-answer and transform tests |
| AC-05 | Colour conversions pass reference tests under §5.6.2 | 1.1 | Oracle parity and round-trip tests |
| AC-06 | Denoising, enhancement, resizing and normalisation work within documented limits | 1.1 | Parity and benchmark reports |
| AC-07 | All required edge operators work with documented conventions | 1.1 | Synthetic reference tests |
| AC-08 | Tiled and whole-image results agree; limits enforced | 1.1 | Tiling-invariance suite (FR-036) |
| AC-09 | Schema v2 migration, recovery and forward-refusal work | 1.1 and later | Fixtures and fault-injection tests |
| AC-10 | Face detection, manual correction and extraction work | 1.2 | Fixture tests, GUI tests |
| AC-11 | Landmark detection and visualisation work | 1.2 | Adapter and GUI tests |
| AC-12 | Component masks and measurements work (Should) | 1.2 | Rasterisation and measurement tests |
| AC-13 | Privacy safeguards implemented and verified | 1.2 | §8.2 matrix |
| AC-14 | Admitted models have complete cards, licence records and passed gates | 1.2, 1.3 | MRB records, evaluation reports |
| AC-15 | Studio loads, runs and visualises approved models and records runs | 1.3 | Integration and GUI tests |
| AC-16 | Every result has complete provenance | All | Schema validation (NFR-027) |
| AC-17 | Workflows repeatable with decision log, review and batch | 2.0 | Workflow suite (FR-029..FR-035) |
| AC-18 | GUI never freezes during processing or inference | All | Event-loop watchdog report |
| AC-19 | Source images unchanged | All | Checksum verification |
| AC-20 | Licensing audit signed for all code, weights and datasets | All | Signed licence register |
| AC-21 | Pecha 1.0 regression suite green | All | CI record (NFR-044) |

### 14.2 Release readiness checklist (per release)

| Area | Item | Owner |
| --- | --- | --- |
| Requirements | All Must requirements of the release verified; Should and Could status recorded | QA |
| Quality | No open S1 or S2; S3 ≤ 10 documented; crash-free beta sessions ≥ 99.5% | QA |
| Numerics | Oracle-parity and tiling-invariance suites green; dtype and range audit clean | CV |
| Performance | §9.5 targets measured on Ref-H and Min-H and recorded | QA |
| Models | MRB records, model cards, evaluation and subgroup reports for every shipped model | ML |
| Privacy | §8.2 matrix complete; deletion verification passed; privacy reviewer sign-off | QA, Privacy |
| Security | Model-loader and parser fuzzing summary; dependency audit clean or exceptions accepted | TL |
| Licensing | Licence register, SBOM and notices updated; LGPL obligations unchanged; model pack licences listed | PO, LG |
| Migration | Schema fixtures from all earlier releases pass; backup behaviour verified | TL |
| Packaging | Signed artifacts; size within NFR-037; clean-install matrix; model pack install | DO |
| Documentation | Operation reference with numeric conventions; user-facing model cards; privacy notice and EULA text; release notes | TW |
| Governance | All change requests closed; baseline document at final revision | PO |

### 14.3 Go / no-go rule

A release proceeds only if every checklist area is signed by its owner. Any S1 defect, any open licence item, any unverified PR requirement, or any facial feature without Privacy reviewer sign-off is a no-go for that release.

## Appendix A. Traceability to Draft 0.1

| Draft 0.1 content | Disposition | Refined reference |
| --- | --- | --- |
| §1 Executive assessment, product evolution | Retained | §1, §2.4 |
| §2 Scope and privacy boundary | Strengthened into enforceable requirements | PR-01..PR-13, §7.1, §8 |
| §3 Four subsystems | Retained | §5.1, §5.3 |
| §4 Tools panel, non-destructive editing | Refined | FR-016, FR-017, §5.7, §5.8, §5.12 |
| §5 Image-processing engine (groups A–F) | Detailed with conventions and tolerances | FR-018..FR-022, §5.6, §6.1 |
| §6 Facial analysis engine | Refined; multi-face, schemas, corrections, baseline masks | FR-023..FR-026, §5.9, §6.2, §7 |
| §7 ML/DL Studio | Refined; workspace perspective; references-only project storage | FR-027, FR-028, §5.10, ADR-038 |
| §8 Automated processing engine | Refined; definition/run/provenance separated; calibration rules | FR-029, FR-030, FR-034, FR-035, §5.11 |
| §9 Architecture changes, storage layout | Corrected: spec/impl split, artifacts, additive layout | §5.2, §5.4, §5.13 |
| §10 Technology and licensing | Refined; sourcing strategy, dev-only oracles | D-12, D-16, D-17, §7.2 |
| §11 Requirements FR-016..031, NFR-024..034 | Retained and extended (FR-032..036, NFR-035..044, PR); FR-031 raised to Must | §4 |
| §12 Roadmap | Release-aligned with spikes and milestones | §10 |
| §13 WBS | Replaced by bottom-up estimate | §11 |
| §14 QA | Extended | §9 |
| §15 Risks R-21..R-32 | Re-scored and extended to R-20..R-41 | §12 |
| §16 Acceptance AC-01..AC-18 | Re-cut by release; AC-19..AC-21 added | §14 |
| §17 Governance, ADR-026..037 | Extended; ADR-026..042 | §3.2, §13 |
| §18–21 Priorities, next actions, spikes S-06..S-12, frozen decisions | Retained; S-13, S-14 added | §3.1, §10.3, Appendix C |

## Appendix B. Glossary (additions)

| Term | Meaning |
| --- | --- |
| Artifact | A typed, hashed, lineage-tracked output (Image, Field, Mask, Geometry, Table, ModelOutput) |
| Backend / capability matrix | An implementation provider for operations and its declared dtype, channel and size support |
| Content hash | SHA-256 of an artifact's canonical payload; part of node identity |
| Coordinate transform | Mapping from a derived artifact's coordinates to its source (identity, translation, affine) |
| Execution class | POINTWISE, LOCAL, TWO\_PASS, GEOMETRIC or WHOLE\_IMAGE; governs tiling |
| Field | A float32 scalar or vector field such as gradient magnitude |
| Halo | Extra context pixels a tile needs so tiled and whole-image results agree |
| Label map | A uint8 mask where each value denotes a taxonomy label |
| Landmark schema | Declarative definition of landmark points, groups and connectivity |
| Model card | Versioned metadata, licence, evaluation and limitation record for a model |
| MRB | Model Review Board |
| Rule pack | Versioned decision rules with calibration evidence |
| Stale node | A graph node whose input has a newer revision |
| Two-pass operation | An operation requiring a global statistic before pointwise application |
| Working image | The validated, possibly oriented or converted image used as input to a model, with every conversion recorded |

## Appendix C. Immediate Next Actions (first ten working days)

| # | Action | Owner | Due |
| --- | --- | --- | --- |
| 1 | Review this document; record approval or changes in §0.2; close D-12..D-23 | PO and leads | Day 5 |
| 2 | Audit the Pecha 1.0 repository: Task Coordinator, reader port, project store, import-linter contracts; confirm the 70-test baseline | TL | Day 5 |
| 3 | Start the licence and provenance audit (S-14) for candidate libraries, weights and datasets; convene the MRB | ML, LG | Report Day 10 |
| 4 | Run S-06 and S-13: OpenCV and NumPy dtype and semantics matrix; headless OpenCV, ONNX Runtime and Qt coexistence in onedir | CV, DO | Day 8 |
| 5 | Run S-07: tiling and halo prototype for Gaussian, median and two-pass operations | CV, SE | Day 10 |
| 6 | Run S-12: graph and artifact persistence with v1→v2 migration fixtures | TL, SE | Day 10 |
| 7 | Prepare the evaluation-data plan: dataset cards, consent form, annotation protocol, storage and retention rules | QA, LG, ML | Day 10 |
| 8 | Produce wireframes for Tools dock, compare view, matrix inspector, overlays, Studio and workflow editor | UX | Day 10 |
| 9 | Draft the intended-use and prohibited-use text and the facial-module opt-in notice | PO, LG, Privacy | Day 10 |
| 10 | Confirm staffing (name the CV and ML engineers) and adjust the sprint calendar for holidays | PO | Day 5 |

---

**END OF DOCUMENT** · Pecha Phase 2 · PCH-SRS-002 · Draft 0.2 · For review and baseline approval
