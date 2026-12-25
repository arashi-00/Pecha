# Pecha project format (`pecha.project`, schema 1)

A project is a directory. The manifest is the single commit point; every other
file is either an asset, a regenerable cache, or an auxiliary result referenced
by the manifest.

```text
MyProject/
├── MyProject.pechaproj        JSON manifest (commit point)
├── MyProject.pechaproj.bak    previous known-good manifest
├── assets/
│   └── asset_000001/
│       └── scan_01.tif        original filename preserved
├── thumbnails/                regenerable, keyed by checksum + size + version
├── analysis/
│   └── asset_000001/
│       ├── run_<analysis_id>.json
│       └── hist_<analysis_id>.npz
├── exports/                   default export destination
└── .pecha/
    ├── lock.json              advisory-lock descriptor
    ├── journal/               up to three autosave snapshots
    └── trash/                 copies pending deletion at the next save
```

## Manifest

- Encoding: UTF-8, canonical JSON (sorted keys, 2-space indent, trailing
  newline).
- Root is an object with `"format": "pecha.project"` and an integer
  `schema_version` (currently `1`).
- Validation: JSON Schema 2020-12 before use; maximum manifest size 64 MB,
  nesting depth 32, string length 4,096.
- Unknown top-level keys are preserved (`additionalProperties: true`) to allow
  forward-compatible annotations. Keys under the `x-` prefix are reserved for
  experiment-specific data.

### Required top-level fields

| Field | Type | Notes |
| --- | --- | --- |
| `format` | string | exactly `pecha.project` |
| `schema_version` | integer | ≥ 1; newer versions are refused with an upgrade message |
| `project_id` | string | UUIDv4 |
| `name` | string | 1–128 characters |
| `created_at`, `updated_at` | string | UTC ISO 8601 |
| `asset_counter` | integer | last allocated numeric asset suffix; never reused |
| `assets` | array | see below |
| `rois` | array | see below |
| `analysis_index` | array | see below |

Optional metadata includes `created_with_version`, `saved_with_version`, and
`settings` (`default_storage_mode`: `copy` or `link`, `thumbnail_size`:
64–256).

### `assets[]`

Required: `asset_id` (pattern `asset_[0-9]{6,}`), `filename`, `storage_mode`
(`copy` or `link`), `status`.

Other persisted fields: `project_path` (relative POSIX path, copy mode),
`source_path` (absolute, informational in copy mode and authoritative in link
mode), `format`, `width`, `height`, `channels`, `dtype`, `source_bit_depth`,
`color_mode`, `has_alpha`, `icc_present`, `file_size`, `mtime_ns`, `checksum`
(`sha256:<hex>`), `imported_at`, and `warnings[]`.

### `rois[]`

Required: `roi_id`, `asset_id`, `name`, non-negative `x`/`y`, positive
`width`/`height`, plus `created_at` and `updated_at`. Rectangles are half-open:
`[x, x+width) × [y, y+height)` on the stored pixel grid, origin top-left.

### `analysis_index[]`

Required: `analysis_id`, `asset_id`, `method`, `status` (`running`, `succeeded`,
`failed`, `cancelled`).

Optional provenance: `asset_checksum`, `roi_id`, `method_version`,
`parameters`, `results_ref` (relative path under `analysis/`), `summary`,
`started_at`, `completed_at`, `duration_ms`, `error`, `software_version`,
`library_versions`.

A run is stale if `asset_checksum` differs from the asset's current checksum.

## Write protocol

1. Serialise canonical JSON and validate the schema.
2. Write `.<manifest>.tmp-<pid>-<nonce>` in the same directory, `flush`,
   `fsync`.
3. Copy the current manifest to `<manifest>.bak` through a temporary file.
4. `os.replace` the temporary manifest over the commit point.
5. `fsync` the parent directory.

While dirty, a background autosave writes a full snapshot to
`.pecha/journal/journal-<seq>.json` using the same atomic procedure. The three
most recent journals are kept. A successful save or a clean close clears them.
The manifest itself is never touched by autosave.

## Recovery

On open, if `.pecha/lock.json` exists but its `flock` can be acquired, the
previous process died. If a journal is newer than the manifest, Pecha offers
**Recover**, **Discard**, or **Save Recovered As Copy**. Decisions are logged.

## Security

- All stored project paths are relative, POSIX-style and NFC-normalised.
  Absolute paths, `..`, NUL and backslash are rejected; resolved paths must
  remain inside the project root.
- Source images are opened read-only. Link-mode sources are never written,
  moved or deleted.
- The manifest is never executed; it is parsed as data and schema-validated.
