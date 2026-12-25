"""Synthetic dataset generators for testing and evaluation (§9.2).

All generators are seeded and deterministic. Real-image fixtures must be
licence-cleared and live outside this repository unless their licence and
consent permit redistribution.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ImageFixture:
    name: str
    array: np.ndarray
    dtype: np.dtype[Any]
    description: str


def _rng(seed: int | None = None) -> np.random.Generator:
    return np.random.default_rng(seed)


def constant(seed: int = 0, value: float = 128.0, shape: tuple[int, int, int] = (512, 512, 3)) -> ImageFixture:
    """Constant field of a given value."""
    dtype = np.uint8
    array = np.full(shape, value, dtype=dtype)
    return ImageFixture("constant", array, dtype, "constant grey field")


def ramp(seed: int = 0, shape: tuple[int, int, int] = (512, 512, 3)) -> ImageFixture:
    """Linear ramp across the width, per channel."""
    dtype = np.uint8
    x = np.linspace(0, 255, shape[1], dtype=np.float32)
    array = np.tile(x, (shape[0], 1))
    if shape[2] == 3:
        array = np.stack([array, array, array], axis=-1)
    elif shape[2] == 1:
        array = array[..., None]
    return ImageFixture("ramp", array.astype(dtype), dtype, "linear intensity ramp")


def step_edge(
    seed: int = 0, shape: tuple[int, int, int] = (512, 512, 3), angle_deg: float = 0.0
) -> ImageFixture:
    """Step edge at a known position and angle."""
    dtype = np.uint8
    height, width = shape[:2]
    array = np.zeros((height, width), dtype=np.float32)
    cx, cy = width // 2, height // 2
    angle = np.radians(angle_deg)
    for yy in range(height):
        for xx in range(width):
            dx, dy = xx - cx, yy - cy
            # Distance to the edge line
            dist = -dx * np.sin(angle) + dy * np.cos(angle)
            if dist > 0:
                array[yy, xx] = 255.0
    if shape[2] == 3:
        array = np.stack([array, array, array], axis=-1)
    elif shape[2] == 1:
        array = array[..., None]
    return ImageFixture("step_edge", array.astype(dtype), dtype, f"step edge at {angle_deg}°")


def checkerboard(
    seed: int = 0, shape: tuple[int, int, int] = (512, 512, 3), tile: int = 64
) -> ImageFixture:
    """Checkerboard pattern with known tile size."""
    dtype = np.uint8
    height, width = shape[:2]
    yy, xx = np.mgrid[0:height, 0:width]
    pattern = ((xx // tile) + (yy // tile)) % 2
    array = np.where(pattern == 0, 255, 0).astype(np.float32)
    if shape[2] == 3:
        array = np.stack([array, array, array], axis=-1)
    elif shape[2] == 1:
        array = array[..., None]
    return ImageFixture("checkerboard", array.astype(dtype), dtype, f"checkerboard tile={tile}")


def circles(
    seed: int = 0, shape: tuple[int, int, int] = (512, 512, 3)
) -> ImageFixture:
    """Concentric circles with known radii."""
    dtype = np.uint8
    height, width = shape[:2]
    yy, xx = np.mgrid[0:height, 0:width]
    cx, cy = width // 2, height // 2
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    array = np.where(dist < 80, 255, np.where(dist < 160, 128, 0)).astype(np.float32)
    if shape[2] == 3:
        array = np.stack([array, array, array], axis=-1)
    elif shape[2] == 1:
        array = array[..., None]
    return ImageFixture("circles", array.astype(dtype), dtype, "concentric circles")


def gaussian_noise(
    seed: int = 0,
    shape: tuple[int, int, int] = (512, 512, 3),
    sigma: float = 20.0,
    base: float = 128.0,
    clip: bool = True,
) -> ImageFixture:
    """Gaussian noise of known sigma over a constant base."""
    dtype = np.uint8
    rng = _rng(seed)
    array = np.full(shape, base, dtype=np.float32)
    noise = rng.normal(0.0, sigma, size=shape).astype(np.float32)
    array = array + noise
    if clip:
        array = np.clip(array, 0.0, 255.0)
    return ImageFixture("gaussian_noise", array.astype(dtype), dtype, f"Gaussian noise sigma={sigma}")


def salt_and_pepper(
    seed: int = 0,
    shape: tuple[int, int, int] = (512, 512, 3),
    density: float = 0.05,
    base: float = 128.0,
) -> ImageFixture:
    """Salt-and-pepper noise of known density."""
    dtype = np.uint8
    rng = _rng(seed)
    array = np.full(shape, base, dtype=np.float32)
    mask = rng.random(shape) < density
    salt = rng.random(shape) < 0.5
    array[mask & salt] = 255.0
    array[mask & ~salt] = 0.0
    return ImageFixture("salt_and_pepper", array.astype(dtype), dtype, f"salt-and-pepper density={density}")


def colour_chart(seed: int = 0, shape: tuple[int, int, int] = (512, 512, 3)) -> ImageFixture:
    """Colour chart: primaries, grayscale ramp, saturated edges."""
    dtype = np.uint8
    height, width = shape[:2]
    array = np.zeros((height, width, 3), dtype=np.float32)
    # Primary blocks
    array[0:height // 3, 0:width // 3] = [255, 0, 0]  # red
    array[0:height // 3, width // 3 : 2 * width // 3] = [0, 255, 0]  # green
    array[0:height // 3, 2 * width // 3 :] = [0, 0, 255]  # blue
    # Grayscale ramp
    ramp = np.linspace(0, 255, width, dtype=np.float32)
    array[height // 3 : 2 * height // 3, :] = np.tile(ramp, (height // 3, 1))[..., None]
    # Saturated edges
    array[2 * height // 3 :, :] = [255, 255, 255]
    return ImageFixture("colour_chart", array.astype(dtype), dtype, "colour reference chart")


def degenerate(
    seed: int = 0,
) -> list[ImageFixture]:
    """Degenerate sizes: 1x1, 1xN, odd dimensions."""
    fixtures: list[ImageFixture] = []
    fixtures.append(
        ImageFixture("1x1", np.full((1, 1, 3), 128, dtype=np.uint8), np.uint8, "single pixel")
    )
    fixtures.append(
        ImageFixture("1xN", np.tile(np.arange(10, dtype=np.uint8), (1, 10))[..., None], np.uint8, "1x10 strip")
    )
    fixtures.append(
        ImageFixture("odd_7x7", np.full((7, 7, 3), 128, dtype=np.uint8), np.uint8, "odd 7x7")
    )
    return fixtures


def float_with_nan(seed: int = 0, shape: tuple[int, int, int] = (64, 64, 3)) -> ImageFixture:
    """Float image with NaN and Inf values."""
    dtype = np.float32
    rng = _rng(seed)
    array = rng.random(shape).astype(dtype)
    array[0, 0] = np.nan
    array[1, 0] = np.inf
    array[2, 0] = -np.inf
    return ImageFixture("float_nan_inf", array, dtype, "float32 with NaN and Inf")


def all_generators() -> dict[str, Any]:
    """All named generators, keyed by fixture name."""
    return {
        "constant": constant,
        "ramp": ramp,
        "step_edge": step_edge,
        "checkerboard": checkerboard,
        "circles": circles,
        "gaussian_noise": gaussian_noise,
        "salt_and_pepper": salt_and_pepper,
        "colour_chart": colour_chart,
        "float_with_nan": float_with_nan,
        "degenerate": degenerate,
    }
