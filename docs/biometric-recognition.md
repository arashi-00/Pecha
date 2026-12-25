# পেঁচা biometric recognition — rescope notes

Pecha originally shipped a deliberately **non-identifying** facial pipeline
(closed task taxonomy: detection / landmarks / parsing only, PR-03/PR-11).
This rescope adds **face-only** biometric recognition — 1:1 verification and
1:N identification — while keeping every inspection/geometry feature. It is
implemented end-to-end in this change; this note records the design, the
threat model, and the caveats that must not be lost.

## Pipeline

```
image ─▶ detector (Haar / RFB via ML Studio / manual box)
      ─▶ 5 landmarks (landmark model, or baseline box-proportional lm5)
      ─▶ similarity alignment to ArcFace 112×112 template
      ─▶ admitted face_embedding ONNX model (NHWC, (px−127.5)/127.5)
      ─▶ L2-normalised embedding (e.g. 512-d)
      ─▶ cosine similarity: verify (1:1) / identify (1:N)
```

Your own ArcFace ONNX placed at `Models/arcface.onnx` (SHA-256
`ffe014a45c948850…5b36e8039975fa5d4683db`, input `(*,112,112,3)` float,
output `(*,512)`) is the reference model. It is **not** auto-admitted: import
it in ML/DL Studio with task `face_embedding`, output schema
`pecha.face.embedding.v1`, record its licence, and admit it. Its licence was
not verified by this change — do not distribute it on the basis of this note.

## Storage & gates

| Artefact | Where | Protection |
| --- | --- | --- |
| Person names, template provenance (model id/checksum, landmark source, dim) | project manifest (`persons`, `biometric_templates`) | project-local plaintext — treat the folder as sensitive |
| Embedding vectors | `<project>/biometric/gallery.enc.json` | AES-256-GCM, PBKDF2-HMAC-SHA256 (600k iterations), fresh nonce per save; passphrase never stored |
| Studio `face_embedding` runs | artifact metadata only (`embedding_dim`, `sensitive: true`) | vectors are **never** written to artifacts/exports |

Three gates must all hold: (1) facial consent enabled for the project,
(2) gallery unlocked, (3) a single admitted recognition model — templates are
only compared within the same `(model_id, model_checksum)`.

Deletion cascades: deleting a person removes metadata and vectors; deleting a
face removes its template metadata immediately and any orphaned vector is
purged from the gallery at the next unlock (reconciliation). Deleting the
project folder deletes everything; there is no recovery of a forgotten
passphrase (by design — the gallery becomes unreadable).

## Decisions & caveats (read before trusting a score)

- **Threshold 0.40 is a starting point, not a validated operating point.**
  ArcFace cosine distributions depend on the exact model, cameras, pose,
  age gap and demographics. Calibrate on your own authorised data before any
  consequential use; expect a human-in-the-loop decision process.
- **Baseline landmarks are proportional estimates**, not detections. Templates
  record `landmark_source` (`model` vs `baseline.geometry`); enrolment quality
  with baseline points will be materially worse. Prefer a real 5-point
  landmark model for enrolment-grade data.
- **A cosine score is a model prediction, not proof of identity.** False
  accepts and false rejects both occur, unevenly across populations.
- **Embeddings are biometric identifiers.** Encrypting them at rest does not
  anonymise them: anyone who can unlock the gallery (or match against it) can
  link faces. Legal bases, consent of the depicted people, retention limits
  and deletion duties are the operator's responsibility — Pecha enforces the
  technical gates, not the lawfulness of a given gallery.
- Still refused, by taxonomy: attribute inference (age, sex, ethnicity,
  emotion, health, …), tracking across scenes/video, external/network
  galleries, and cross-model matching.

## Matching test sets

Separate from the project Library, a project can hold **test sets**: local
images imported (files or a folder) and copied under
`biometric/testsets/<id>/`. A matching run takes one reference — an enrolled
person (gallery templates) or a single library face — detects faces in each
test image, embeds them with the same admitted model, and scores each image
by its best-matching face. Results (`matched` / `no_match` / `no_face` /
`failed`, cosine score, detector + best-face box + interocular distance as
supporting outputs) are persisted in the manifest and as
`biometric/runs/<run_id>.json`. Test embeddings are ephemeral: only scores
are kept, so re-running (or changing threshold/model) recomputes them.
Faces in test images need automatic detection (`[opencv]` Haar in Pecha
today); without it there is no manual-box path for test-set images.

## Code map

- Domain: `src/pecha/domain/biometric/` (records, cosine/verify/identify)
- Crypto/gallery/alignment/embedder: `src/pecha/infrastructure/biometric/`
- Service: `src/pecha/application/biometrics/service.py` (`import_test_set`, `run_matching`)
- Taxonomy: `face_embedding|face_verification|face_identification` added in
  `src/pecha/domain/facial/taxonomy.py`; typed schema
  `pecha.face.embedding.v1` in `infrastructure/model_adapters/typed.py`
- UI: Facial panel “Biometric recognition” section (`presentation/phase2.py`)
- Tests: `tests/unit/test_biometrics.py`
