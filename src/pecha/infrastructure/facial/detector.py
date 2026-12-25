"""Face detection adapters: optional Haar cascade plus manual boxes (ADR-033).

No detector here produces an identity, embedding or attribute. A detector only
returns image-plane rectangles. The OpenCV cascade is optional; when it is not
installed the module still imports and the UI falls back to manual boxes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, Sequence

import numpy as np

from pecha.domain.errors import UserInputError


@dataclass(frozen=True, slots=True)
class FaceCandidate:
    box: tuple[float, float, float, float]  # x, y, width, height
    score: float | None = None
    detector: str = ""
    detector_version: str = ""
    # Optional measured 5-point landmarks in Pecha's positional lm5 order
    # (image-left eye, image-right eye, nose, image-left mouth, image-right
    # mouth) — the same convention baseline.derive_lm5 produces.
    landmarks: tuple[tuple[float, float], ...] | None = None


@dataclass(frozen=True, slots=True)
class DetectorInfo:
    detector_id: str
    version: str
    available: bool
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "detector_id": self.detector_id,
            "version": self.version,
            "available": self.available,
            "description": self.description,
        }


class FaceDetector(Protocol):
    detector_id: str
    version: str

    def detect(self, array: np.ndarray) -> list[FaceCandidate]: ...


class ManualDetector:
    """A detector that only echoes boxes drawn or corrected by the user."""

    detector_id = "pecha.manual"
    version = "1.0.0"

    def __init__(self, boxes: Sequence[Sequence[float]] = ()) -> None:
        validated: list[tuple[float, float, float, float]] = []
        for box in boxes:
            if len(box) < 4:
                raise UserInputError("A manual face box needs x, y, width and height")
            x, y, w, h = (float(v) for v in box[:4])
            if not all(np.isfinite([x, y, w, h])) or w <= 0 or h <= 0:
                raise UserInputError(
                    "Manual face boxes must be finite with positive width/height"
                )
            validated.append((x, y, w, h))
        self.boxes = validated

    def detect(self, array: np.ndarray) -> list[FaceCandidate]:
        return [
            FaceCandidate(box, None, self.detector_id, self.version)
            for box in self.boxes
        ]


def opencv_available() -> bool:
    try:
        import cv2  # noqa: F401
    except Exception:
        return False
    return True


def _cascade_path() -> str:
    import cv2

    return str(cv2.data.haarcascades) + "haarcascade_frontalface_default.xml"


def _profile_cascade_path() -> str:
    import cv2

    return str(cv2.data.haarcascades) + "haarcascade_profileface.xml"


class HaarDetector:
    detector_id = "pecha.haar.cascade"
    version = "2.0.0"

    def __init__(self, *, scale_factor: float = 1.1, min_neighbours: int = 5) -> None:
        self.scale_factor = float(scale_factor)
        self.min_neighbours = int(min_neighbours)
        self._cascade: Any = None

    @staticmethod
    def available() -> bool:
        if not opencv_available():
            return False
        try:
            import os

            import cv2

            # OpenCV 5 removed CascadeClassifier (and the cascade XML data);
            # require both the API and the bundled frontal-face cascade.
            if not hasattr(cv2, "CascadeClassifier"):
                return False
            return os.path.isfile(_cascade_path())
        except Exception:
            return False

    def _load(self) -> Any:
        if self._cascade is None:
            import cv2

            path = _cascade_path()
            cascade = cv2.CascadeClassifier(path)
            if cascade.empty():
                raise UserInputError("The OpenCV frontal-face cascade could not be loaded")
            self._cascade = cascade
        return self._cascade

    def _load_profile(self) -> Any | None:
        cached = getattr(self, "_profile_cascade", None)
        if cached is None:
            import os

            import cv2

            path = _profile_cascade_path()
            if not os.path.isfile(path):
                return None
            cascade = cv2.CascadeClassifier(path)
            cached = None if cascade.empty() else cascade
            self._profile_cascade = cached
        return cached

    @staticmethod
    def _to_gray8(array: np.ndarray) -> np.ndarray:
        """Scale any reader dtype to a normal 0..255 grayscale plane.

        Cascades expect ordinary intensity: clipping a uint16 image to
        [0,255] saturates it white and a float [0,1] image truncates to
        black, so non-uint8 data is range-scaled from its finite bounds.
        """
        import cv2

        data = np.asarray(array)
        if data.dtype == bool:
            data = (data.astype(np.float32) * 255.0)
            if data.ndim == 3:
                return cv2.cvtColor(data.astype(np.uint8), cv2.COLOR_RGB2GRAY)
            return data.astype(np.uint8)
        if data.ndim == 3:
            data = data[..., :3]
        if data.dtype == np.uint8:
            return cv2.cvtColor(data, cv2.COLOR_RGB2GRAY) if data.ndim == 3 else data
        values = data.astype(np.float64)
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            plane = np.zeros(values.shape[:2], dtype=np.uint8)
            return plane
        lo, hi = float(finite.min()), float(finite.max())
        if hi <= lo:
            hi = lo + 1.0
        scaled = np.clip(
            (np.nan_to_num(values) - lo) * (255.0 / (hi - lo)), 0, 255
        ).astype(np.uint8)
        return cv2.cvtColor(scaled, cv2.COLOR_RGB2GRAY) if scaled.ndim == 3 else scaled

    def detect(self, array: np.ndarray) -> list[FaceCandidate]:

        plane = self._to_gray8(array)
        # Native scale only: downscaling/equalization measurably reduced
        # recall on real photos (cascade multi-scale handles size itself).
        scale = 1.0

        def _run(cascade: Any) -> list[tuple[float, float, float, float]]:
            found = cascade.detectMultiScale(
                plane,
                scaleFactor=self.scale_factor,
                minNeighbors=self.min_neighbours,
                minSize=(24, 24),
            )
            return [
                (float(x) / scale, float(y) / scale, float(w) / scale, float(h) / scale)
                for x, y, w, h in found
            ]

        boxes = _run(self._load())
        profile = self._load_profile()
        if profile is not None:
            # Profile faces are invisible to the frontal cascade.
            boxes += _run(profile)

        def _iou(
            a: tuple[float, float, float, float], b: tuple[float, float, float, float]
        ) -> float:
            ax0, ay0, ax1, ay1 = a[0], a[1], a[0] + a[2], a[1] + a[3]
            bx0, by0, bx1, by1 = b[0], b[1], b[0] + b[2], b[1] + b[3]
            iw = max(0.0, min(ax1, bx1) - max(ax0, bx0))
            ih = max(0.0, min(ay1, by1) - max(ay0, by0))
            inter = iw * ih
            union = a[2] * a[3] + b[2] * b[3] - inter
            return inter / union if union > 0 else 0.0

        unique: list[tuple[float, float, float, float]] = []
        for box in boxes:
            if any(_iou(box, kept) > 0.4 for kept in unique):
                continue
            unique.append(box)
        return [
            FaceCandidate(box, None, self.detector_id, self.version)
            for box in unique
        ]


def _yunet_model_path() -> str:
    import os
    from pathlib import Path

    override = os.environ.get("PECHA_YUNET_MODEL", "").strip()
    if override:
        return override
    repo_root = Path(__file__).resolve().parents[4]
    return str(repo_root / "Models" / "face_detection_yunet_2023mar.onnx")


class YuNetDetector:
    """OpenCV YuNet ONNX detector (bundled, Apache-2.0 via OpenCV Zoo).

    Returns boxes with measured 5-point landmarks in Pecha's positional
    lm5 order, unlike the Haar cascade's boxes alone. Recreated per call
    because YuNet takes the input size at creation.
    """

    detector_id = "pecha.yunet"
    version = "2023mar"

    def __init__(
        self,
        model_path: str | None = None,
        *,
        score_threshold: float = 0.6,
        nms_threshold: float = 0.3,
        top_k: int = 5000,
    ) -> None:
        self.model_path = model_path or _yunet_model_path()
        self.score_threshold = float(score_threshold)
        self.nms_threshold = float(nms_threshold)
        self.top_k = int(top_k)

    @staticmethod
    def available() -> bool:
        try:
            import os

            import cv2  # noqa: F401 - availability probe

            if not hasattr(cv2, "FaceDetectorYN_create"):
                return False
            return os.path.isfile(_yunet_model_path())
        except Exception:
            return False

    def detect(self, array: np.ndarray) -> list[FaceCandidate]:
        import cv2

        data = np.asarray(array)
        if data.ndim == 3 and data.shape[2] >= 3:
            data = data[..., :3]
        if data.dtype != np.uint8:
            plane = HaarDetector._to_gray8(data)
            data = np.stack([plane] * 3, axis=-1)
        elif data.ndim == 2:
            data = np.stack([data] * 3, axis=-1)
        bgr = cv2.cvtColor(np.ascontiguousarray(data), cv2.COLOR_RGB2BGR)
        height, width = bgr.shape[:2]
        detector = cv2.FaceDetectorYN_create(
            self.model_path,
            "",
            (width, height),
            self.score_threshold,
            self.nms_threshold,
            self.top_k,
        )
        _retval, faces = detector.detect(bgr)
        if faces is None:
            return []
        candidates: list[FaceCandidate] = []
        for row in np.asarray(faces, dtype=np.float64).reshape(-1, 15):
            box = (float(row[0]), float(row[1]), float(row[2]), float(row[3]))
            # YuNet's 5 landmarks are emitted in image order: image-left
            # eye, image-right eye, nose tip, image-left mouth corner,
            # image-right mouth corner — the same positional convention
            # Pecha's lm5 (and align_face) expects.
            landmarks = tuple(
                (float(row[4 + 2 * i]), float(row[5 + 2 * i])) for i in range(5)
            )
            candidates.append(
                FaceCandidate(
                    box,
                    float(row[14]),
                    self.detector_id,
                    self.version,
                    landmarks,
                )
            )
        return candidates


def detector_information() -> list[dict[str, Any]]:
    return [
        DetectorInfo("pecha.manual", "1.0.0", True, "User-defined boxes").to_dict(),
        DetectorInfo(
            YuNetDetector.detector_id,
            YuNetDetector.version,
            YuNetDetector.available(),
            "OpenCV YuNet ONNX (bundled model; boxes + measured landmarks)",
        ).to_dict(),
        DetectorInfo(
            HaarDetector.detector_id,
            HaarDetector.version,
            HaarDetector.available(),
            "OpenCV frontal-face Haar cascade (optional dependency)",
        ).to_dict(),
    ]


def default_detector() -> FaceDetector | None:
    if YuNetDetector.available():
        return YuNetDetector()
    if HaarDetector.available():
        return HaarDetector()
    return None
