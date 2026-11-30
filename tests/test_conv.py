"""Convolution and pooling: correctness against naive loops, plus gradient checks."""

import numpy as np
import pytest

from nn.gradcheck import check_layer
from nn.layers import Conv2D, MaxPool2D, col2im, im2col

TOL = 1e-6


@pytest.fixture
def rng():
    return np.random.default_rng(7)


def naive_conv(x, W, b, pad):
    x = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    n, _, h, w = x.shape
    f, _, k, _ = W.shape
    out = np.zeros((n, f, h - k + 1, w - k + 1))
    for i in range(h - k + 1):
        for j in range(w - k + 1):
            patch = x[:, :, i : i + k, j : j + k]  # (N, C, k, k)
            out[:, :, i, j] = np.tensordot(patch, W, axes=([1, 2, 3], [1, 2, 3])) + b
    return out


@pytest.mark.parametrize("pad", [0, 1, 2])
def test_conv_matches_naive_loop(rng, pad):
    layer = Conv2D(3, 4, 3, rng, pad=pad, dtype=np.float64)
    layer.params["b"] = rng.standard_normal(4)
    x = rng.standard_normal((2, 3, 6, 7))
    np.testing.assert_allclose(layer.forward(x), naive_conv(x, layer.params["W"], layer.params["b"], pad), atol=1e-12)


def test_col2im_is_the_adjoint_of_im2col(rng):
    # <im2col(x), y> == <x, col2im(y)> for all x, y: col2im is exactly the transpose of im2col.
    x = rng.standard_normal((2, 3, 6, 5))
    cols = im2col(x, 3)
    y = rng.standard_normal(cols.shape)
    assert np.isclose(np.sum(cols * y), np.sum(x * col2im(y, x.shape, 3)))


@pytest.mark.parametrize("pad,k", [(0, 3), (1, 3), (2, 5)])
def test_conv_gradients(rng, pad, k):
    layer = Conv2D(2, 3, k, rng, pad=pad, dtype=np.float64)
    layer.params["b"] = rng.standard_normal(3)
    errors = check_layer(layer, rng.standard_normal((2, 2, 5, 5)), rng)
    for name, err in errors.items():
        assert err < TOL, f"grad of {name}: relative error {err:.2e}"


def test_maxpool_forward(rng):
    x = rng.standard_normal((2, 3, 4, 6))
    expected = x.reshape(2, 3, 2, 2, 3, 2).max(axis=(3, 5))
    np.testing.assert_array_equal(MaxPool2D(2).forward(x), expected)


def test_maxpool_gradients(rng):
    # Well-separated values: a finite-difference step must never change which element is the max.
    x = rng.permutation(2 * 3 * 4 * 4).reshape(2, 3, 4, 4).astype(np.float64)
    errors = check_layer(MaxPool2D(2), x, rng)
    assert errors["x"] < TOL


def test_maxpool_routes_ties_to_a_single_position():
    x = np.zeros((1, 1, 2, 2))  # e.g. a window that a ReLU zeroed out
    layer = MaxPool2D(2)
    layer.forward(x)
    dx = layer.backward(np.ones((1, 1, 1, 1)))
    assert dx.sum() == 1.0 and np.count_nonzero(dx) == 1


def test_conv_keeps_float32(rng):
    layer = Conv2D(1, 4, 3, rng, pad=1)
    out = layer.forward(np.zeros((2, 1, 6, 6), dtype=np.float32))
    assert out.dtype == np.float32
    assert layer.backward(np.ones_like(out)).dtype == np.float32
