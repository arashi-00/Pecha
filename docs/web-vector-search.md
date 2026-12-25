# Web Vector Search — Surgery Plan (Pecha + embedded SERP engine)

Status: **Phases 0–5 code-complete + UX round.** UX round: cancel token
now flows panel→service→pipeline (Stop button + Tasks Cancel both work),
live QProgressBar from coordinator progress, background thumbnails rendered
in result rows, lane radios disabled with actionable tooltips when models
or facial consent are missing, QGroupBox sections + radio semantics,
human wording ("reference photo", labelled threshold), Finish-sign-in
hidden until pending, generation guard dropping stale search renders.
Phase 5: session header wired
end-to-end (Pecha client/service/panel `X-Use-Session`), save-selected-
to-project via ImportService, export via the shared ExportService,
`THIRD_PARTY_NOTICES.md` rows (MIT sidecar + FAISS), README feature.
Phase 4: Go persistent login
sessions (`core/session.go`, `BrowserOpts.UserDataDir` +
`PersistentProfile` default-context navigation, rod-Cleanup trap avoided,
`X-Use-Session` header on search/mega/extract, `GET /sessions`,
`openserp session login|list|logout` with 0700 profile dirs) + Pecha
session UI (combo populated from the sidecar, sign-in/finish handed off
by newline over the child's stdin — credentials never enter Pecha).
Verified live (2026-12-24): maintainer signed in to Facebook in the
headed profile; cookies (`c_user`/`xs`) persisted and rendered
`/extract` with `X-Use-Session` returned the logged-in home page.
That run exposed a real hang — `Browser.Close()` waited forever on the
exited channel that persistent profiles never close (Cleanup skipped);
fixed in `core/browser.go` (kill launcher explicitly, don't wait) and
re-verified (login exits 0, session saved).
Phase 3: general-vision taxonomy
(`domain/vision/`, facial taxonomy untouched), ML Studio admission for
`image_embedding`/`text_embedding` cards, dependency-free CLIP BPE
tokenizer + ONNX image/text embedders (`infrastructure/websearch/clip.py`,
EOS pooling for per-token text graphs), `ImageSearchPipeline`
(probe-image and query-text ranking via the Phase-0 `VectorIndex`, which
auto-switches Flat→HNSW at 50k), panel Images mode. Caveat: no CLIP
weights are bundled (none licence/source-available in this environment);
users admit exported CLIP ONNX files + `tokenizer.json` via ML/DL Studio.
Fix-all round (2026-12-24): YuNet detector bundled + wired as default
(Apache-2.0, OpenCV Zoo; measured lm5 landmarks), redirect-safe SSRF
guard, bounded concurrent downloads, real `has_profile` (Cookies-file
check), login window-close/lock detection, login stderr captured to a
log and surfaced on failure, persistent-profile fingerprint kept real,
full-image-first save to a stable cache dir, real CSV columns, card-aware
CLIP preprocessing, prefs binary Browse button, launcher builds the
sidecar, Go config loopback+secure defaults.
Phase 2: bounded candidate downloader
(`infrastructure/websearch/downloader.py`, SSRF guard incl. redirects +
caps), face lane (`application/websearch/faces.py`: YuNet (default,
measured landmarks) or Haar → ArcFace → FAISS rank, probe-image flow,
threshold in panel).
Phase 0: FAISS/numpy `VectorIndex` in
`src/pecha/infrastructure/vector_index/` (oracle-parity tests in
`tests/unit/test_vector_index.py`). Phase 1: Go structured image fields
(`image_url`/`thumbnail_url`/dims/`source_page_url` on `SearchResult`,
preferred by `EnrichImageResult` with description-parsing fallback);
Pecha sidecar lifecycle (`infrastructure/websearch/` spawn/health/kill,
adopt-if-healthy, explicit binary path authoritative), opt-in settings
(`websearch/enabled|binary_path|port`, default off), `WebSearchService`,
and the "Web Search" inspector panel (`presentation/websearch.py`,
text → results list; no upstream name in the UI).
Decisions locked with the maintainer:

1. **Scope:** faces (ArcFace) **and** general images/objects (CLIP-family).
2. **Logged-in platforms:** persistent headed Chromium profile; the human logs in
   once (password + 2FA stay human). No passwords stored, no automated login,
   no credential stuffing. Sessions live in a per-platform profile dir (`0700`).
3. **GUI:** a new panel **inside Pecha**. It carries **no upstream name** in the
   UI — to the user it is simply part of Pecha ("Web Search" working title).
   Legal attribution for the MIT-licensed Go engine stays in
   `THIRD_PARTY_NOTICES.md` (required by the license; invisible in the UI).
4. **Flows:** both — text query → vector-filter, and probe image → reverse search.
5. **Index:** FAISS (`IndexFlatIP` exact → HNSW at scale) in Python.

## Principle: Pecha owns intelligence, the Go binary stays a dumb sidecar

```
Pecha GUI panel ──HTTP(127.0.0.1)──▶ Go engine (openserp/ sidecar binary)
      │                                  serve /mega/search|image, /extract
      ▼
download candidates → detect/embed (ArcFace / CLIP) → FAISS rank → grid
      │
      ▼
encrypted gallery / project index (existing GalleryStore, passphrase-gated)
```

The Go code is **not** forked into a vector engine (no ONNX-in-Go, no Go ANN):
Pecha already has the ONNX runtime, model registry, encrypted gallery, task
coordinator, and Qt panels. Go changes are limited to (a) image-result fields,
(b) persistent login profiles, (c) lifecycle config. GUI shows no upstream name;
the sidecar binary/process is internal plumbing managed by Pecha.

## Verified gaps (why this is surgery, not wiring)

| # | Gap | Evidence |
|---|-----|----------|
| 1 | No ANN; 1:N is an O(N) Python loop over templates | `src/pecha/domain/biometric/matching.py:98-130` |
| 2 | ArcFace embeds **faces only**, needs lm5 landmarks; Haar/manual detection is weak on web thumbnails | `src/pecha/infrastructure/biometric/embedder.py:67-88` (`embed(image, lm5_points)`), `Models/` has only `arcface.onnx` + RFB detectors |
| 3 | No general-image embedder/model (objects, scenes, full bodies) | `Models/` listing; ML Studio admits ONNX cards (`src/pecha/infrastructure/model_adapters/typed.py`) |
| 4 | Go engine has **no persistent browser profile**: per-request isolated contexts, disposed after use; `core/browser/profile.go` is a *fingerprint* catalog (UA/viewport), not a user-data-dir. No `UserDataDir` anywhere (non-test) | `openserp/core/browser.go:630-664` (`createIsolatedPage`/`disposeBrowserContext`) |
| 5 | `SearchResult` has **no thumbnail/image-URL field**; Google image search stuffs dimensions + source page into `Description` | `openserp/core/common.go:107-130`, `openserp/google/search.go:612` |
| 6 | Gallery vectors are passphrase-encrypted, 1:1/1:N only; no candidate-image index, no web-result storage | `src/pecha/infrastructure/biometric/gallery_store.py`, `application/biometrics/service.py` |

## Architecture

### A. Go engine surgery (`openserp/`, minimal)

1. **Image fields:** add `image_url`, `thumbnail_url`, `width`, `height` to
   `core.SearchResult` (`openserp/core/common.go:107`); populate in each
   engine's image parser (`google/search.go:588-612`, `bing/search.go`,
   `duckduckgo/`, `ecosia/`). Keep `Description` behavior for compat.
2. **Persistent profiles (login):** new `core.SessionProfile` config:
   `{platform, user_data_dir}`. When set, launch via rod
   `launcher.UserDir(dir)` headed (`IsHeadless=false` forced for login),
   **one Chrome per profile dir** (Chromium locks the dir), never disposed
   between requests; flock/lockfile guard. New CLI: `openserp session login
   --platform facebook` opens the site headed and waits for the human; normal
   `serve` reuses the same dir headless. Dir perms `0700`, created under
   Pecha's XDG data dir (path passed via `--config` generated by Pecha).
   - Expose as engine-agnostic "platforms": facebook, instagram, x, linkedin,
     youtube… each = {login_url, search_url template, profile_id}. Parsing
     logged-in feeds is per-platform later work; Phase 3 ships login+reuse on
     the platforms' own search pages only.
   - Reuse existing proxy-lane/cookie-drop machinery (`core/proxy_lane.go`)
     only where compatible; authenticated profile + pool keying must not mix.
3. **Lifecycle:** Pecha spawns `serve` on `127.0.0.1:0`-style free port (or a
   configured one), unix socket preferred (`server.host: unix:<path>.sock`
   already supported, `openserp/core/server.go` listen path). Health-gate on
   `/health` before enabling the panel. Kill on app exit (existing graceful
   shutdown in `openserp/cmd/serve.go:184`).
4. **No rebrand of module path** (`github.com/karust/openserp` stays in
   `go.mod`); shipping binary may be named `pecha-webengine`. UI/log strings
   shown to users come from Pecha, not the binary.

### B. Pecha Python surgery

New package `src/pecha/application/websearch/` + `infrastructure/websearch/`:

1. **Sidecar client** (`infrastructure/websearch/client.py`): stdlib
   `urllib` (no new dep) → `/mega/search`, `/mega/image`, `/{engine}/search`,
   `/extract`; process spawn/health/retry; respects Pecha's
   "no network at runtime" expectation by being **opt-in** (panel first-run
   consent + Settings toggle; default off).
2. **Candidate pipeline** (runs on existing `TaskCoordinator`/`QThreadPool`,
   cancellable, memory-bounded like image import):
   text/probe → engine results → download thumbnails (size/time caps,
   SSRF guard reuse from `openserp/extract` policy) → dedupe by URL+checksum
   → embed → FAISS rank → GUI grid.
3. **Face lane:** detect (upgrade: SCRFD/RetinaFace ONNX admitted via ML
   Studio, Haar remains fallback) → lm5 → existing `ArcFaceEmbedder`
   (`embedder.py:67`) → cosine via FAISS `IndexFlatIP` (unit vectors ⇒ IP =
   cosine). Threshold semantics unchanged: `DEFAULT_THRESHOLD = 0.40`
   (`matching.py:22`) is a *starting point*, panel must label scores as
   uncalibrated (existing biometric docs caveat).
4. **General lane:** admit a CLIP/SigLIP ONNX model card (image + text
   tower) through ML Studio's licence-gated registry
   (`model_adapters/typed.py` pattern; new task types
   `image_embedding`/`text_embedding` — taxonomy is currently face-closed,
   `domain/facial/taxonomy.py`, so this needs its own non-biometric taxonomy,
   deliberately **outside** the biometric gallery: general vectors are not
   face templates and must not enter `gallery.enc.json`).
5. **FAISS index** (`infrastructure/vectorindex/`): new optional extra
   `vector = ["faiss-cpu"]` in `pyproject.toml`. Two indexes: face index
   (built from decrypted gallery templates in memory only, never persisted
   unencrypted) and image index (candidate thumbnails, persisted as
   `IndexHNSWFlat` + sidecar JSON of {url, engine, rank, checksum, scores}
   under the project; vectors stored alongside project, deletable with it).
   Exact `IndexFlatIP` below ~50k vectors, HNSW above; expose switch.
   Brute-force numpy fallback when FAISS absent (single matmul is fine
   small-scale).
6. **Flows:**
   - *Text → filter:* query → `/mega/image` (+optional `/mega/search`) →
     embed candidates → rank vs enrolled person (face lane) and/or CLIP
     text embedding → grid sorted by score, engine+rank badges preserved.
   - *Probe → reverse:* probe face/photo → embed once → same candidate
     pipeline ranked against probe (CLIP image-image and/or ArcFace).
7. **GUI panel** (`presentation/websearch.py`, new tab in the right-hand
   inspector/navigation beside existing panels — `main_window.py`
   `_build_navigation`/`inspector_tabs`): query box, engine chips, lane
   selector (Faces / Images / Both), threshold slider, results grid with
   score/engine/rank, "save to project" (imports chosen images as normal
   assets), session section ("Sign in to platform…" → spawns headed login,
   status dot from `/health`+session probe). **No upstream branding anywhere
   in the panel.** All work via existing background-task plumbing like
   `FacialPanel` (`presentation/phase2.py:1792`).

### C. Settings, privacy, safety

- Opt-in toggle, default **off** (preserves README's "no network at runtime"
  guarantee for existing users; stated in panel + settings copy).
- Probe/gallery vectors never leave the machine; only queries + candidate
  downloads transit the local sidecar. Web queries themselves go to search
  engines — panel must say so before first use.
- Session profile dirs: `0700`, per platform, under XDG data; "Sign out /
  delete session" wipes the dir. Pecha never sees passwords or cookies.
- Rate limits: rely on engine limiters (`rate_requests` in `config.yaml`);
  no bulk/background harvesting mode.
- Scores are investigative leads, not identification proof — copy + docs
  caveat inherited from `docs/biometric-recognition.md`.

## Phases

| Phase | Deliverable | Verification |
|-------|-------------|--------------|
| 0 | This plan; FAISS spike: `vectorindex` (FlatIP) + tests vs `matching.py` oracle on synthetic vectors | pytest, oracle equality |
| 1 | ✅ Sidecar lifecycle in Pecha (spawn/health/kill, Settings toggle) + Go image fields (`image_url`, thumbnails, dims) + panel skeleton with text→image list (no vector rank yet; thumbnails Phase 2) | Go tests for parsers + `EnrichImageResult`; Python unit (client/settings/lifecycle vs real binary) + GUI smoke (offscreen) |
| 2 | ✅ Face lane: embed candidates (existing detector/lm5/ArcFace chain), FAISS re-rank, threshold UI; probe-image flow. Detector upgrade (SCRFD/YuNet adapter) deferred — no licensed model in-repo; detector stays pluggable | pytest with fake detector/embedder + local HTTP server; GUI smoke |
| 3 | ✅ General lane: CLIP ONNX card admission (ML Studio tasks added), text/image embeddings, HNSW via VectorIndex threshold; probe-image + query-text ranking. Combined face+image ranking deferred (panel modes are exclusive) | pytest (tokenizer/embedder fakes, pipeline vs local server); 100k synthetic scale smoke done in Phase 0 |
| 4 | ✅(code) Logged-in platforms: Go persistent profiles + `session login`, Pecha session UI, X-Use-Session reuse on search/extract. Live sign-in human-verified for Facebook; other platforms pending | Go unit tests (validation, /sessions, header routing); CLI smoke; Pecha E2E smoke vs real binary; manual headed test TODO |
| 5 | ✅ Session-header wiring in Pecha client/service/panel; save-selected-to-project; export (shared ExportService); docs/notices/README | Unit (header on wire, export records) + GUI panel save/session tests; full unit+integration+GUI suites pass |

## Explicit non-goals

- No automated credential login, captcha bypass, or account creation.
- No storing passwords/cookies in Pecha; Chromium profile dir is the session.
- No Go-side embeddings/ANN (kept in Python where Pecha's stack lives).
- No cloud vector DB; no telemetry.

## Risks

- **Detector quality** on web thumbnails (small/occluded faces) caps face-lane
  recall — SCRFD-class model is the mitigation, Haar will disappoint.
- **Platform anti-bot**: even human-login profiles get challenged; expect
  per-platform fragility and possible ToS limits — Phase 4 is opt-in and
  per-platform.
- **CLIP model size/licence**: pick a permissively-licensed ONNX export and
  admit it through the existing licence gate; do not bundle without checking.
- **FAISS wheel availability** per platform/Python version — optional extra +
  numpy fallback keeps Pecha installable everywhere it runs today.
