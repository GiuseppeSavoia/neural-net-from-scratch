import numpy as np

from nn.layers import BatchNorm, Dense
from nn.optim import SGD, Adam


def _layer(rng):
    layer = Dense(3, 2, rng, dtype=np.float64)
    layer.params["b"] = rng.standard_normal(2)
    layer.grads = {"W": rng.standard_normal((3, 2)), "b": rng.standard_normal(2)}
    return layer


def test_sgd_momentum_matches_hand_computation():
    rng = np.random.default_rng(0)
    layer = _layer(rng)
    w0, g = layer.params["W"].copy(), layer.grads["W"].copy()
    opt = SGD([layer], lr=0.1, momentum=0.9)
    opt.step()  # v = g
    opt.step()  # v = 0.9 g + g
    np.testing.assert_allclose(layer.params["W"], w0 - 0.1 * g - 0.1 * 1.9 * g)


def test_adam_first_step_is_lr_times_sign():
    # With bias correction, the first Adam step is lr * g / (|g| + eps) ~ lr * sign(g).
    rng = np.random.default_rng(1)
    layer = _layer(rng)
    w0, g = layer.params["W"].copy(), layer.grads["W"].copy()
    Adam([layer], lr=0.01).step()
    np.testing.assert_allclose(layer.params["W"], w0 - 0.01 * np.sign(g), rtol=1e-6)


def test_weight_decay_only_touches_weights():
    rng = np.random.default_rng(2)
    for make_opt in (lambda ls: SGD(ls, lr=0.1, weight_decay=0.5), lambda ls: Adam(ls, lr=0.1, weight_decay=0.5)):
        dense, bn = _layer(rng), BatchNorm(2, dtype=np.float64)
        for layer in (dense, bn):
            layer.grads = {k: np.zeros_like(p) for k, p in layer.params.items()}
        w0, b0 = dense.params["W"].copy(), dense.params["b"].copy()
        gamma0 = bn.params["gamma"].copy()
        make_opt([dense, bn]).step()
        # Zero gradients: only decay can move a parameter, and it must shrink W alone.
        np.testing.assert_allclose(dense.params["W"], w0 * (1 - 0.1 * 0.5))
        np.testing.assert_array_equal(dense.params["b"], b0)
        np.testing.assert_array_equal(bn.params["gamma"], gamma0)
