"""Checks for the option-pricing extension: the Black-Scholes reference, and the surrogate's Greeks."""

import numpy as np
import pytest

from nn.gradcheck import check_layer, numerical_grad, rel_error
from nn.layers import SiLU
from nn.losses import MSE
from quant import black_scholes as bs
from quant import surrogate as sg

TOL = 1e-6


@pytest.fixture
def rng():
    return np.random.default_rng(7)


def central_diff(f, z, i):
    """Element-wise d f / d z_i, f mapping (N, 4) -> (N,). The step is 1e-5 of the input's half-range, so every
    input is perturbed by the same amount in the network's own [-1, 1] units."""
    h = 1e-5 / sg.SCALE[i]
    zp, zm = z.copy(), z.copy()
    zp[:, i] += h
    zm[:, i] -= h
    return (f(zp) - f(zm)) / (2 * h)


def scaled_error(a, b):
    """Max absolute difference relative to the size of the function: element-wise relative error is
    meaningless where the true value is ~0 (a deep out-of-the-money delta, SiLU's left tail)."""
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


# --- new layers ---------------------------------------------------------------------------------------------

def test_silu_gradcheck(rng):
    errors = check_layer(SiLU(), rng.standard_normal((5, 6)) * 3, rng)
    assert errors["x"] < TOL


def test_silu_derivatives_match_finite_differences():
    x = np.linspace(-20, 20, 801)
    f, f1, f2 = SiLU.derivatives(x)
    h = 1e-5
    assert scaled_error(f1, (SiLU.derivatives(x + h)[0] - SiLU.derivatives(x - h)[0]) / (2 * h)) < TOL
    assert scaled_error(f2, (SiLU.derivatives(x + h)[1] - SiLU.derivatives(x - h)[1]) / (2 * h)) < TOL
    assert np.all(np.isfinite(f)) and np.all(np.isfinite(f2))


def test_mse_gradient(rng):
    pred, target = rng.standard_normal((4, 3)), rng.standard_normal((4, 3))
    loss = MSE()
    loss.forward(pred, target)
    num = numerical_grad(lambda: MSE().forward(pred, target), pred)
    assert rel_error(loss.backward(), num) < TOL


# --- Black-Scholes reference --------------------------------------------------------------------------------

def test_black_scholes_greeks_match_finite_differences(rng):
    z = sg.sample_inputs(200, rng)
    g = bs.call_greeks(*z.T)
    price = lambda z: bs.call_price(*z.T)  # noqa: E731
    delta = lambda z: bs.call_greeks(*z.T)["delta"]  # noqa: E731
    np.testing.assert_allclose(g["price"], price(z))
    assert scaled_error(g["delta"], central_diff(price, z, 0)) < TOL
    assert scaled_error(g["gamma"], central_diff(delta, z, 0)) < TOL
    assert scaled_error(g["vega"], central_diff(price, z, 2)) < TOL
    assert scaled_error(g["theta"], -central_diff(price, z, 1)) < TOL
    assert scaled_error(g["rho"], central_diff(price, z, 3)) < TOL


def test_black_scholes_known_value_and_parity():
    # S = K = 1, T = 1, sigma = 0.2, r = 0.05: the textbook value 0.104506 (per unit strike).
    assert abs(float(bs.call_price(1.0, 1.0, 0.2, 0.05)) - 0.1045058) < 1e-6
    s, t, sigma, r = np.array([0.8, 1.2]), np.array([0.5, 2.0]), np.array([0.3, 0.1]), np.array([0.01, 0.04])
    lhs = bs.call_price(s, t, sigma, r) - bs.put_price(s, t, sigma, r)
    np.testing.assert_allclose(lhs, s - np.exp(-r * t), atol=1e-14)


# --- surrogate Greeks: exact derivatives of the network -----------------------------------------------------

@pytest.fixture
def model(rng):
    m = sg.build_mlp(rng, width=16, depth=3)
    for layer in m.layers:  # non-zero biases so every term of the derivatives is exercised
        if "b" in layer.params:
            layer.params["b"] = rng.standard_normal(layer.params["b"].shape) * 0.5
    return m


def test_input_gradient_matches_finite_differences(model, rng):
    z = sg.sample_inputs(50, rng)
    g = sg.input_gradient(model, z)
    for i in range(4):
        assert scaled_error(g[:, i], central_diff(lambda z: sg.price(model, z), z, i)) < TOL


def test_taylor_mode_matches_reverse_mode_and_finite_differences(model, rng):
    z = sg.sample_inputs(50, rng)
    for i in range(4):
        d1, d2 = sg.second_derivative(model, z, i)
        # Forward mode and reverse mode must agree on the first derivative (to rounding).
        np.testing.assert_allclose(d1, sg.input_gradient(model, z)[:, i], rtol=1e-10, atol=1e-12)
        # The second derivative is the derivative of the backprop gradient.
        assert scaled_error(d2, central_diff(lambda z: sg.input_gradient(model, z)[:, i], z, i)) < TOL


def test_taylor_mode_rejects_unsupported_layers(rng):
    from nn.layers import ReLU
    from nn.model import Sequential
    with pytest.raises(TypeError):
        sg.second_derivative(Sequential([ReLU()]), sg.sample_inputs(2, rng), 0)


def test_surrogate_learns_a_smooth_function(rng):
    """Tiny end-to-end run: the training loop reduces the price error by orders of magnitude."""
    z = sg.sample_inputs(2000, rng)
    y = bs.call_price(*z.T)
    model = sg.build_mlp(rng, width=16, depth=2)
    h = sg.fit_regression(model, (z, y), (z, y), epochs=20, batch_size=64, lr=3e-3, rng=rng)
    assert h["val_mse"][-1] < h["val_mse"][0] / 10
