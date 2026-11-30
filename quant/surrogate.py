"""A neural network that approximates the Black-Scholes call price, and its Greeks.

Inputs are z = (S, T, sigma, r) with strike K = 1 (see quant/black_scholes.py), mapped linearly from the
sampling box DOMAIN onto [-1, 1] before the first layer: u = 2 (z - lo) / (hi - lo) - 1.

The Greeks are derivatives of the network itself, computed exactly, not by finite differences:

- First order (delta, vega, theta, rho): one reverse-mode pass. Back-propagating a gradient of 1 from the
  output gives dprice/du for all four inputs at once, the same backward pass used for training, stopped at the
  input instead of the weights.
- Second order (gamma): forward-mode Taylor propagation along the spot direction. Each activation carries its
  value h, its first derivative h' and its second derivative h'' with respect to S:
      Dense:  h  -> h W + b,   h'  -> h' W,   h'' -> h'' W
      SiLU:   h  -> f(h),      h'  -> f'(h) h',   h'' -> f''(h) h'^2 + f'(h) h''
  This is exact and costs about three forward passes.

Each derivative order with respect to an original input picks up one factor 2 / (hi - lo) from the scaling.
"""

import time

import numpy as np

from nn.data import iterate_minibatches
from nn.layers import Dense, SiLU
from nn.losses import MSE
from nn.model import Sequential
from nn.optim import Adam, cosine_schedule

INPUTS = ("S", "T", "sigma", "r")
DOMAIN = dict(S=(0.6, 1.4), T=(0.1, 2.0), sigma=(0.1, 0.5), r=(0.0, 0.05))
LO = np.array([DOMAIN[k][0] for k in INPUTS])
HI = np.array([DOMAIN[k][1] for k in INPUTS])
SCALE = 2.0 / (HI - LO)  # du/dz for each input


def sample_inputs(n: int, rng: np.random.Generator) -> np.ndarray:
    """n points drawn uniformly from DOMAIN, columns ordered as INPUTS."""
    return LO + (HI - LO) * rng.random((n, len(INPUTS)))


def to_unit(z: np.ndarray) -> np.ndarray:
    return (z - LO) * SCALE - 1.0


def build_mlp(rng: np.random.Generator, width: int = 64, depth: int = 3) -> Sequential:
    """4 -> width (x depth, SiLU) -> 1, in float64: derivatives of a float32 network are too noisy."""
    layers, n_in = [], len(INPUTS)
    for _ in range(depth):
        layers += [Dense(n_in, width, rng, dtype=np.float64), SiLU()]
        n_in = width
    layers.append(Dense(n_in, 1, rng, dtype=np.float64))
    return Sequential(layers)


def price(model: Sequential, z: np.ndarray) -> np.ndarray:
    return model.forward(to_unit(z), training=False)[:, 0]


def input_gradient(model: Sequential, z: np.ndarray) -> np.ndarray:
    """d price / d z for each sample, shape (N, 4), by back-propagating a gradient of ones."""
    out = model.forward(to_unit(z), training=False)
    du = model.backward(np.ones_like(out))  # rows are independent: each sample's own gradient
    return du * SCALE


def second_derivative(model: Sequential, z: np.ndarray, i: int) -> tuple[np.ndarray, np.ndarray]:
    """(d price / d z_i, d2 price / d z_i^2) by forward-mode Taylor propagation along input i."""
    h = to_unit(z)
    dh = np.zeros_like(h)
    dh[:, i] = 1.0
    d2h = np.zeros_like(h)
    for layer in model.layers:
        if isinstance(layer, Dense):
            w = layer.params["W"]
            h, dh, d2h = h @ w + layer.params["b"], dh @ w, d2h @ w
        elif isinstance(layer, SiLU):
            f, f1, f2 = SiLU.derivatives(h)
            h, dh, d2h = f, f1 * dh, f2 * dh ** 2 + f1 * d2h
        else:
            raise TypeError(f"Taylor mode supports Dense and SiLU only, got {type(layer).__name__}")
    return dh[:, 0] * SCALE[i], d2h[:, 0] * SCALE[i] ** 2


def greeks(model: Sequential, z: np.ndarray) -> dict:
    """Price and Greeks of the surrogate, with the same names and conventions as black_scholes.call_greeks."""
    g = input_gradient(model, z)
    _, gamma = second_derivative(model, z, INPUTS.index("S"))
    return dict(price=price(model, z), delta=g[:, 0], gamma=gamma, vega=g[:, 2], theta=-g[:, 1], rho=g[:, 3])


def fit_regression(model: Sequential, train, val, epochs: int, batch_size: int, lr: float,
                   rng: np.random.Generator, verbose: bool = False) -> dict:
    """Adam with a cosine schedule on the MSE of the price. train / val are (z, price) pairs."""
    loss_fn = MSE()
    optimizer = Adam(model.layers, lr=lr)
    history = {"train_mse": [], "val_mse": [], "seconds": []}
    (zt, yt), (zv, yv) = train, val
    ut = to_unit(zt)
    for epoch in range(epochs):
        optimizer.lr = lr * cosine_schedule(epoch, epochs)
        start = time.perf_counter()
        total, seen = 0.0, 0
        for ub, yb in iterate_minibatches(ut, yt[:, None], batch_size, rng):
            total += loss_fn.forward(model.forward(ub, training=True), yb) * len(yb)
            seen += len(yb)
            model.backward(loss_fn.backward())
            optimizer.step()
        history["train_mse"].append(total / seen)
        history["val_mse"].append(float(np.mean((price(model, zv) - yv) ** 2)))
        history["seconds"].append(time.perf_counter() - start)
        if verbose and (epoch + 1) % 10 == 0:
            print(f"epoch {epoch + 1:4d}  train rmse {np.sqrt(history['train_mse'][-1]):.2e}  "
                  f"val rmse {np.sqrt(history['val_mse'][-1]):.2e}", flush=True)
    return history
