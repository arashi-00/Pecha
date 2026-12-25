# Third-party notices

Pecha 1.0 is distributed with the following third-party components. This
inventory is informational and must be reviewed by legal before a commercial
release (open item D-01/D-09 in the project plan).

| Component | Version used in development | Licence | Role |
| --- | --- | --- | --- |
| Qt 6 | 6.x | LGPLv3 / GPLv3 / commercial | GUI toolkit |
| PySide6 | 6.x | LGPLv3 / GPLv3 / commercial | preferred Qt binding |
| PyQt6 | 6.12 | GPLv3 / commercial (Riverbank) | fallback Qt binding |
| NumPy | ≥ 1.26 | BSD-3-Clause | array maths |
| Pillow | ≥ 10 | HPND | image decoding/encoding |
| jsonschema | ≥ 4.18 | MIT | manifest validation |
| tifffile | ≥ 2023.7 | BSD-3-Clause | TIFF decoding |
| pypng | ≥ 0.20220715 | MIT | 16-bit PNG decoding |
| OpenCV (optional `opencv` extra, headless) | ≥ 4.8 | Apache-2.0 | image-processing accelerator |
| YuNet face detector model (`Models/face_detection_yunet_2023mar.onnx`, via OpenCV Zoo) | 2023mar | Apache-2.0 | face boxes + landmarks for the web-search face lane |
| ONNX Runtime (optional `ml` extra) | ≥ 1.16 | MIT | ONNX model inference |
| pytest (dev only) | ≥ 8 | MIT | tests |
| Web-search engine sidecar (`openserp/`, karust/openserp) | 0.8.22 | MIT | opt-in local search binary spawned by the Web Search panel; built from included source (`openserp/go.mod` lists its Go dependencies) |
| FAISS (optional `vector` extra) | ≥ 1.8 | MIT | ANN index (`IndexFlatIP`/`IndexHNSWFlat`) for face/image candidate ranking |

## Qt binding decision

The application imports **PySide6 first** and falls back to **PyQt6**. For a
proprietary distribution:

- PySide6 is usable under the LGPLv3 provided Qt/PySide6 remain dynamically
  linked and users can replace the library. Ship the LGPL text and offer the
  corresponding source.
- PyQt6 is GPLv3 or commercial. A proprietary build using PyQt6 requires a
  commercial Riverbank licence; otherwise the whole distribution must comply
  with the GPLv3.

PySide6 is the intended release binding. CI should test both bindings where
licensing permits.

## Fonts and icons

The owl icon in `src/pecha/presentation/resources/pecha.svg` is original project
artwork. The UI uses the system font; no font files are bundled.
