#!/usr/bin/env bash
# Download the one model Pecha can fetch for you: YuNet face detection
# (Apache-2.0, 228 KB, from the OpenCV Zoo).
#
# ArcFace / CLIP weights are NOT auto-downloaded: their licences vary
# (e.g. InsightFace pretrained weights are non-commercial), so you
# obtain them yourself and admit them in ML/DL Studio.
# See Models/README.md for full instructions.
set -eu

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODELS_DIR="$SCRIPT_DIR/../Models"
mkdir -p "$MODELS_DIR"

URL="https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
OUT="$MODELS_DIR/face_detection_yunet_2023mar.onnx"

if [ -f "$OUT" ]; then
    echo "YuNet already present: $OUT"
else
    echo "Downloading YuNet face detector (Apache-2.0)..."
    if ! curl -L --fail --retry 2 --max-time 90 -o "$OUT" "$URL"; then
        echo "Download failed. Fetch it manually instead:"
        echo "  $URL"
        echo "  -> save as $OUT"
        rm -f "$OUT"
        exit 1
    fi
    echo "Saved: $OUT"
    sha256sum "$OUT" 2>/dev/null || shasum -a 256 "$OUT"
fi

cat <<'EOF'

Done (YuNet). Still manual, by design (see Models/README.md):
  * ArcFace-style face_embedding ONNX  -> import + admit in ML/DL Studio
  * CLIP vision + text ONNX pair        -> import + admit in ML/DL Studio
    (+ tokenizer.json beside the text model's weights)
  * Web-search sidecar binary           -> (cd openserp && go build -o openserp .)
EOF
