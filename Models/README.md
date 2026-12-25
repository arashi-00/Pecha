# Models — download & loading instructions

Model weight files are **not shipped in this repository** (size and
licence reasons). Pecha works without them: features that need a model
say so in the UI and point here. Everything below is optional and
opt-in; nothing is downloaded automatically at runtime.

## 1. Face detection — YuNet (recommended, Apache-2.0)

Small (228 KB), detects faces and measures 5-point landmarks. This is
the detector the Web Search face lane and Facial panel use by default
when present (Haar cascades remain the fallback).

```bash
./tools/download-models.sh        # fetches YuNet only (Apache-2.0)
```

Manual alternative:

```bash
curl -L -o Models/face_detection_yunet_2023mar.onnx \
  https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
```

Expected SHA-256 (first 16): `8f2383e4dd3cfbb4`
Expected file: `Models/face_detection_yunet_2023mar.onnx`
Override location with the `PECHA_YUNET_MODEL=/path/to/model.onnx`
environment variable.

## 2. Face embedding — ArcFace-style ONNX (your licence, your file)

Pecha needs an admitted ONNX recognition model (NHWC or NCHW
112×112 input → 512-d embedding, L2-normalised output). Obtain one
under a licence that permits your use — e.g. an InsightFace
ArcFace export (**note: InsightFace's pretrained weights are
non-commercial research licences** — check the terms for your use),
or another ArcFace-family ONNX export.

Load it (once):

1. Open Pecha → **ML/DL Studio** → Import ONNX model.
2. Task: `face_embedding`; Licence (SPDX): the licence covering the
   weights you obtained; the import records its SHA-256 checksum.
3. **Admit** the card after review.
4. Enrol people from the Facial panel (gallery is passphrase-encrypted).

The Web Search face lane uses the most recently admitted
`face_embedding` card automatically.

## 3. General image/text embeddings — CLIP-style ONNX pair (optional)

For the Web Search "Image filter" lane. Two separate ONNX files, plus
the tokenizer:

| Piece | ML Studio task | Where it goes |
|-------|----------------|---------------|
| Vision encoder (pooled image embedding out) | `image_embedding` | imported via ML/DL Studio |
| Text encoder (pooled/EOS text embedding out) | `text_embedding` | imported via ML/DL Studio |
| `tokenizer.json` (HF BPE vocab) | — | beside the text weights: `…/weights/<text-model-id>/tokenizer.json` in the model store |

A convenient source of permissive ONNX exports is the Xenova CLIP
ViT-B/32 ONNX set on Hugging Face (`onnx/vision_model_quantized.onnx`,
`onnx/text_model_quantized.onnx`, `tokenizer.json`) — verify each
file's licence before admitting it. Record the licence accurately in
the import dialog; Pecha refuses admission without one.

Preprocessing defaults to CLIP's (resize + centre crop,
`(px/255 − mean) / std`); if your model's card declares a different
`mean`, Pecha honours it.

## 4. Landmarks (optional)

An admitted `face_landmarks` ONNX model (lm5-style schemas) upgrades
alignment quality over detector-box geometry. Import/admit it in
ML/DL Studio exactly like the embedding models above.

## Notes

- `*.onnx` under `Models/` is git-ignored — files you place here stay
  on your machine and are never committed.
- No telemetry and no automatic downloads: these steps are manual by
  design, so licences stay yours to accept.
