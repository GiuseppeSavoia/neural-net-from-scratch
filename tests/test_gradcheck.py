"""Gradient checks: every hand-written backward pass is compared with finite differences."""

import numpy as np
import pytest

from nn.gradcheck import check_layer, numerical_grad, rel_error
from nn.layers import BatchNorm, Dense, Dropout, Flatten, ReLU
from nn.losses import SoftmaxCrossEntropy, log_softmax
from nn.model import Sequential

TOL = 1e-6


@pytest.fixture
def rng():
    return np.random.default_rng(42)


def assert_small(errors):
    for name, err in errors.items():
        assert err < TOL, f"grad of {name}: relative error {err:.2e}"


def test_dense(rng):
    layer = Dense(7, 5, rng, dtype=np.float64)
    layer.params["b"] = rng.standard_normal(5)  # non-zero bias so its grad is really exercised
    assert_small(check_layer(layer, rng.standard_normal((4, 7)), rng))


def test_relu(rng):
    # Keep inputs away from 0, where ReLU is not differentiable.
    x = rng.standard_normal((4, 6))
    x += np.sign(x) * 0.1
    assert_small(check_layer(ReLU(), x, rng))


def test_flatten(rng):
    assert_small(check_layer(Flatten(), rng.standard_normal((3, 2, 4, 4)), rng))


def test_softmax_cross_entropy(rng):
    logits = rng.standard_normal((6, 10))
    y = rng.integers(0, 10, size=6)
    loss = SoftmaxCrossEntropy()
    loss.forward(logits, y)
    analytic = loss.backward()
    numeric = numerical_grad(lambda: loss.forward(logits, y), logits)
    assert rel_error(analytic, numeric) < TOL


def test_log_softmax_is_stable():
    logits = np.array([[1000.0, 0.0, -1000.0]])
    out = log_softmax(logits)
    assert np.all(np.isfinite(out))
    np.testing.assert_allclose(out[0, 0], 0.0, atol=1e-12)


def test_whole_mlp(rng):
    """End to end: loss of a small MLP wrt its input and every parameter."""
    model = Sequential([Flatten(), Dense(12, 8, rng, np.float64), ReLU(), Dense(8, 10, rng, np.float64)])
    x = rng.standard_normal((5, 3, 2, 2))
    y = rng.integers(0, 10, size=5)
    loss = SoftmaxCrossEntropy()

    def f():
        return loss.forward(model.forward(x), y)

    f()
    analytic_x = model.backward(loss.backward())
    assert rel_error(analytic_x, numerical_grad(f, x)) < TOL
    for layer in model.layers:
        analytic = {k: g.copy() for k, g in layer.grads.items()}
        for k, p in layer.params.items():
            assert rel_error(analytic[k], numerical_grad(f, p)) < TOL


def test_dropout(rng):
    layer = Dropout(0.5, np.random.default_rng(0))

    def reseed():
        layer.rng = np.random.default_rng(0)

    assert_small(check_layer(layer, rng.standard_normal((4, 6)), rng, before_forward=reseed))


def test_dropout_is_identity_in_inference(rng):
    x = rng.standard_normal((4, 6))
    np.testing.assert_array_equal(Dropout(0.5, rng).forward(x, training=False), x)


def test_dropout_preserves_expectation():
    x = np.ones((2000, 50))
    out = Dropout(0.3, np.random.default_rng(0)).forward(x)
    assert abs(out.mean() - 1.0) < 0.02


@pytest.mark.parametrize("shape", [(6, 5), (4, 3, 5, 5)])
def test_batchnorm(rng, shape):
    layer = BatchNorm(shape[1], dtype=np.float64)
    layer.params["gamma"] = rng.standard_normal(shape[1])
    layer.params["beta"] = rng.standard_normal(shape[1])
    assert_small(check_layer(layer, rng.standard_normal(shape) * 3 + 1, rng))


def test_batchnorm_normalises_and_tracks_running_stats(rng):
    layer = BatchNorm(3, momentum=0.0, dtype=np.float64)  # momentum 0: running stats = last batch
    x = rng.standard_normal((500, 3)) * 4 + 2
    out = layer.forward(x, training=True)
    np.testing.assert_allclose(out.mean(axis=0), 0, atol=1e-10)
    np.testing.assert_allclose(out.std(axis=0), 1, atol=1e-4)
    np.testing.assert_allclose(layer.running_mean, x.mean(axis=0))
    # In inference the same batch goes through the stored statistics.
    np.testing.assert_allclose(layer.forward(x, training=False), out, atol=1e-2)
