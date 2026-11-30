"""Numerical gradient checking with central differences.

To test a layer's backward pass we reduce its output to a scalar with a fixed
random weighting, L = sum(forward(x) * G). Then dL/d(out) = G, so backward(G)
must match the finite-difference derivative of L wrt the input and every
parameter. Run in float64: in float32 the finite-difference error swamps the signal.
"""

import numpy as np


def numerical_grad(f, x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Central-difference gradient of the scalar function f() wrt array x (modified in place, then restored).

    The truncation error is O(eps^2) but rounding error grows like 1/eps; in float64,
    eps = 1e-5 balances the two (1e-6 is already dominated by rounding on BatchNorm).
    """
    grad = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        orig = x[i]
        x[i] = orig + eps
        f_plus = f()
        x[i] = orig - eps
        f_minus = f()
        x[i] = orig
        grad[i] = (f_plus - f_minus) / (2 * eps)
    return grad


def rel_error(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a - b) / np.maximum(1e-8, np.abs(a) + np.abs(b))))


def check_layer(layer, x: np.ndarray, rng: np.random.Generator, training: bool = True,
                before_forward=None) -> dict[str, float]:
    """Return the max relative error of the input grad and of every parameter grad.

    `before_forward()`, if given, runs before every forward pass: stochastic layers
    such as dropout use it to reset their rng, so every pass sees the same mask.
    """
    prepare = before_forward or (lambda: None)
    prepare()
    out = layer.forward(x, training)
    G = rng.standard_normal(out.shape)

    def loss():
        prepare()
        return float(np.sum(layer.forward(x, training) * G))

    prepare()
    layer.forward(x, training)
    analytic_x = layer.backward(G)
    analytic_p = {k: g.copy() for k, g in layer.grads.items()}

    errors = {"x": rel_error(analytic_x, numerical_grad(loss, x))}
    for k, p in layer.params.items():
        errors[k] = rel_error(analytic_p[k], numerical_grad(loss, p))
    return errors
