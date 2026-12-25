"""Thumbnail generation with an on-disk, regenerable cache (FR-004-01)."""

from __future__ import annotations

import os
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

from pecha.domain.errors import ImageDecodeError
from pecha.domain.ports import CancelToken
from pecha.infrastructure.imaging.readers import ReaderRegistry
from pecha.infrastructure.persistence.project_store import ProjectStore

THUMBNAIL_VERSION = 1


class ThumbnailGenerator:
    def __init__(self, store: ProjectStore, registry: ReaderRegistry | None = None) -> None:
        self.store = store
        self.registry = registry or ReaderRegistry()

    def generate(
        self,
        asset_id: str,
        source: Path,
        checksum: str,
        size: int,
        cancel: CancelToken | None = None,
    ) -> Path:
        destination = self.store.thumbnail_path(checksum, size, THUMBNAIL_VERSION)
        if destination.is_file() and destination.stat().st_size > 0:
            return destination
        if cancel is not None and cancel.is_cancelled():
            from pecha.domain.errors import TaskCancelled

            raise TaskCancelled("thumbnail cancelled")
        try:
            with Image.open(source) as image:
                image.load()
                image.thumbnail((size, size), Image.Resampling.LANCZOS)
                if image.mode not in {"RGB", "RGBA"}:
                    image = image.convert("RGBA" if "A" in image.mode else "RGB")
                temporary = destination.with_name(f".{destination.name}.tmp-{os.getpid()}-{uuid.uuid4().hex}")
                image.save(temporary, format="PNG")
                os.replace(temporary, destination)
                return destination
        except Exception:
            # Pillow cannot render some high-bit-depth TIFFs; fall back to the
            # authoritative reader plus a deterministic nearest-neighbour scale.
            try:
                data = self.registry.read(source)
                array = data.array
                step = max(1, max(array.shape[0], array.shape[1]) // size)
                small = array[::step, ::step]
                rgb = _to_uint8(small)
                image = Image.fromarray(rgb)
                image.thumbnail((size, size), Image.Resampling.NEAREST)
                temporary = destination.with_name(f".{destination.name}.tmp-{os.getpid()}-{uuid.uuid4().hex}")
                image.save(temporary, format="PNG")
                os.replace(temporary, destination)
                return destination
            except Exception as exc:
                raise ImageDecodeError(f"Cannot generate thumbnail: {exc}") from exc


def _to_uint8(array: np.ndarray) -> np.ndarray:
    if array.ndim == 2:
        array = np.stack([array] * 3, axis=-1)
    if array.shape[2] == 2:
        array = np.stack([array[:, :, 0]] * 3, axis=-1)
    elif array.shape[2] >= 4:
        array = array[:, :, :3]
    if array.dtype == np.uint8:
        return array
    if array.dtype == np.uint16:
        return (array.astype(np.uint32) // 257).astype(np.uint8)
    finite = np.isfinite(array)
    if not finite.any():
        return np.zeros(array.shape, dtype=np.uint8)
    # nanmin/nanmax include +-Inf; one Inf pixel made the whole range infinite
    # and every finite pixel scaled to black. Use finite-only bounds.
    finite_values = array[finite]
    minimum = float(finite_values.min())
    maximum = float(finite_values.max())
    if maximum <= minimum:
        return np.zeros(array.shape, dtype=np.uint8)
    scaled = (array.astype(np.float64) - minimum) * (255.0 / (maximum - minimum))
    scaled = np.where(finite, scaled, 0.0)
    return np.clip(scaled, 0, 255).astype(np.uint8)
