"""Layers with hand-written forward and backward passes.

Every layer follows the same contract:
    forward(x, training)  -> output, caching whatever backward needs
    backward(grad_out)    -> grad wrt the input, storing parameter grads in self.grads
Parameters live in self.params and their gradients in self.grads, under the same keys.
"""

import numpy as np


class Layer:
    def __init__(self):
        self.params: dict[str, np.ndarray] = {}
        self.grads: dict[str, np.ndarray] = {}

    def forward(self, x: np.ndarray, training: bool = True) -> np.ndarray:
        raise NotImplementedError

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class Dense(Layer):
    """Fully connected layer: y = x @ W + b, with He initialisation (suited to ReLU)."""

    def __init__(self, n_in: int, n_out: int, rng: np.random.Generator, dtype=np.float32):
        super().__init__()
        std = np.sqrt(2.0 / n_in)
        self.params["W"] = (rng.standard_normal((n_in, n_out)) * std).astype(dtype)
        self.params["b"] = np.zeros(n_out, dtype=dtype)

    def forward(self, x, training=True):
        self.x = x
        return x @ self.params["W"] + self.params["b"]

    def backward(self, grad_out):
        # y_nj = sum_i x_ni W_ij + b_j
        self.grads["W"] = self.x.T @ grad_out  # dL/dW_ij = sum_n x_ni g_nj
        self.grads["b"] = grad_out.sum(axis=0)  # dL/db_j  = sum_n g_nj
        return grad_out @ self.params["W"].T  # dL/dx_ni = sum_j g_nj W_ij


class ReLU(Layer):
    def forward(self, x, training=True):
        self.mask = x > 0
        return x * self.mask

    def backward(self, grad_out):
        return grad_out * self.mask


class Flatten(Layer):
    """(N, ...) -> (N, prod(...))."""

    def forward(self, x, training=True):
        self.shape = x.shape
        return x.reshape(x.shape[0], -1)

    def backward(self, grad_out):
        return grad_out.reshape(self.shape)
