"""Oracle regression tests.

Each test encodes behaviour specified independently of the implementation
(numerical-conventions doc, catalogue descriptions, conventional definitions)
and guards a bug that the pre-existing suite did not catch.
"""

from __future__ import annotations

import numpy as np

from pecha.application.image_tools.backends import OperationInput
from pecha.domain.operations import build_catalogue
from pecha.domain.operations import conventions as cv
from pecha.infrastructure.image_processing.numpy_backend import NumpyBackend

_backend = NumpyBackend()
_cat = build_catalogue()


def _run(op_id: str, array, **params):
    spec = _cat.require(op_id)
    full = spec.params.defaults()
    full.update(params)
    return _backend.execute(spec, OperationInput(array), full).array


# colour conversions -----------------------------------------------------------
def test_hsv_roundtrip_multirow() -> None:
    rng = np.random.default_rng(1)
    rgb = rng.random((9, 11, 3)).astype(np.float32)
    back = cv.hsv_to_rgb(cv.rgb_to_hsv(rgb))
    assert np.max(np.abs(back - rgb)) < 2e-6


def test_lab_known_values() -> None:
    red = np.array([[[1.0, 0.0, 0.0]]], dtype=np.float32)
    assert np.allclose(cv.rgb_to_lab(red)[0, 0], [53.24, 80.09, 67.20], atol=0.15)
    white = np.ones((1, 1, 3), dtype=np.float32)
    assert np.allclose(cv.rgb_to_lab(white)[0, 0], [100.0, 0.0, 0.0], atol=0.05)


def test_ycbcr_limited_red_and_roundtrip() -> None:
    red = np.array([[[1.0, 0.0, 0.0]]], dtype=np.float32)
    limited = cv.rgb_to_ycbcr(red, limited=True)[0, 0] * 255
    assert np.allclose(limited, [81.5, 90.0, 240.0], atol=1.5)
    rng = np.random.default_rng(2)
    rgb = rng.random((7, 5, 3)).astype(np.float32)
    back = cv.ycbcr_to_rgb(cv.rgb_to_ycbcr(rgb, limited=True), limited=True)
    assert np.max(np.abs(back - rgb)) < 2e-6


# histogram equalisation is a pointwise CDF map -------------------------------
def test_hist_eq_constant_stays_constant() -> None:
    out = _run("enhance.hist_eq", np.full((8, 8), 77, dtype=np.uint8), mode="per_channel", preserve_dtype=True)
    assert np.all(out == 77)


def test_hist_eq_equal_values_equal_outputs() -> None:
    img = np.array([[0, 0, 0, 255]], dtype=np.uint8)
    out = _run("enhance.hist_eq", img, mode="per_channel", preserve_dtype=True)
    assert out[0, 0] == out[0, 1] == out[0, 2]


# edge kernels -----------------------------------------------------------------
def test_sobel_large_kernel_is_square() -> None:
    for k in (5, 7, 9):
        gx, gy, _ = cv.edge_kernels("sobel", k)
        assert gx.shape == (k, k) and gy.shape == (k, k)


def test_laplacian_kernel_grows_with_ksize() -> None:
    k3 = cv.edge_kernels("laplacian", 3)[0]
    k5 = cv.edge_kernels("laplacian", 5)[0]
    k7 = cv.edge_kernels("laplacian", 7)[0]
    assert k5.shape == (5, 5) and k7.shape == (7, 7)
    assert np.allclose(k3[1], [1, -4, 1])  # unchanged 3x3 cross kernel
    assert abs(float(k5.sum())) < 1e-12 and abs(float(k7.sum())) < 1e-12


def test_canny_step_thins_to_one_pixel() -> None:
    step = np.zeros((12, 12), dtype=np.float32)
    step[:, 6:] = 1.0
    mask = _run("edge.canny", step, low=0.1, high=0.3, aperture=3, norm="l2")
    cols = np.flatnonzero(mask.sum(axis=0))
    assert cols.size <= 2 and mask.sum() >= 10


# geometry ----------------------------------------------------------------------
def test_rotate_180_expand_canvas_exact() -> None:
    arr = np.arange(24, dtype=np.uint8).reshape(4, 6)
    out = _run("geom.rotate", arr, angle=180.0, interpolation="nearest", canvas="expand", border="constant", fill=0)
    assert out.shape == (4, 6)
    assert np.array_equal(out, np.rot90(arr, k=2))


def test_warp_border_modes_differ() -> None:
    rng = np.random.default_rng(3)
    img = rng.integers(0, 256, (20, 20), dtype=np.uint8)
    refl = _run("geom.rotate", img, angle=10.0, interpolation="bilinear", canvas="crop", border="reflect101", fill=0)
    repl = _run("geom.rotate", img, angle=10.0, interpolation="bilinear", canvas="crop", border="replicate", fill=0)
    assert not np.allclose(refl, repl)


def test_resize_area_block_means() -> None:
    blk = np.arange(16, dtype=np.float32).reshape(4, 4)
    out = _run("geom.resize", blk, scale=0, width=2, height=2, preserve_aspect=False, interpolation="area")
    assert np.allclose(out, [[2.5, 4.5], [10.5, 12.5]])


# display windowing ------------------------------------------------------------
def test_display_finite_window_with_inf_pixel() -> None:
    from pecha.presentation.display import to_display_rgb

    a = np.array([[0.0, 0.5], [1.0, np.inf]], dtype=np.float32)
    disp, windowed = to_display_rgb(a)
    assert windowed
    assert disp[0, 1, 0] in (127, 128) and disp[1, 0, 0] == 255


def test_display_alpha_absolute_scaling() -> None:
    from pecha.presentation.display import to_display_rgb

    rgba = np.zeros((2, 2, 4), dtype=np.uint16)
    rgba[..., 3] = 32768
    rgba[..., 0] = 65535
    disp, _ = to_display_rgb(rgba, color_model="RGBA")
    assert int(disp[0, 0, 3]) == 128
    assert int(disp[0, 0, 0]) == 255
