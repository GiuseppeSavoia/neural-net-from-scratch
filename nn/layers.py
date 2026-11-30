"""Layers with hand-written forward and backward passes.

Every layer follows the same contract:
    forward(x, training)  -> output, caching whatever backward needs
    backward(grad_out)    -> grad wrt the input, storing parameter grads in self.grads
Parameters live in self.params and their gradients in self.grads, under the same keys.
`decay_keys` lists the params that weight decay applies to.
"""

import numpy as np


class Layer:
    decay_keys: tuple[str, ...] = ()

    def __init__(self):
        self.params: dict[str, np.ndarray] = {}
        self.grads: dict[str, np.ndarray] = {}

    def forward(self, x: np.ndarray, training: bool = True) -> np.ndarray:
        raise NotImplementedError

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class Dense(Layer):
    """Fully connected layer: y = x @ W + b, with He initialisation (suited to ReLU)."""

    decay_keys = ("W",)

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


class Dropout(Layer):
    """Inverted dropout: in training, zero each unit with probability p and scale
    the survivors by 1/(1-p), so that inference needs no rescaling."""

    def __init__(self, p: float, rng: np.random.Generator):
        super().__init__()
        self.p = p
        self.rng = rng

    def forward(self, x, training=True):
        if not training or self.p == 0:
            self.mask = None
            return x
        self.mask = (self.rng.random(x.shape) >= self.p).astype(x.dtype) / (1 - self.p)
        return x * self.mask

    def backward(self, grad_out):
        return grad_out if self.mask is None else grad_out * self.mask


class BatchNorm(Layer):
    """Batch normalisation over the feature / channel axis 1.

    Works on (N, C) and on (N, C, H, W); for images the statistics are taken over
    N, H and W, one mean and variance per channel. In training it uses the batch
    statistics and updates running averages; in inference it uses the running averages.
    """

    def __init__(self, n_features: int, momentum: float = 0.9, eps: float = 1e-5, dtype=np.float32):
        super().__init__()
        self.params["gamma"] = np.ones(n_features, dtype=dtype)
        self.params["beta"] = np.zeros(n_features, dtype=dtype)
        self.running_mean = np.zeros(n_features, dtype=dtype)
        self.running_var = np.ones(n_features, dtype=dtype)
        self.momentum = momentum
        self.eps = eps

    def _axes_and_shape(self, x):
        axes = (0,) if x.ndim == 2 else (0, 2, 3)
        shape = (1, -1) if x.ndim == 2 else (1, -1, 1, 1)
        return axes, shape

    def forward(self, x, training=True):
        axes, shape = self._axes_and_shape(x)
        gamma = self.params["gamma"].reshape(shape)
        beta = self.params["beta"].reshape(shape)
        if training:
            mean = x.mean(axis=axes)
            var = x.var(axis=axes)
            m = x.size // x.shape[1]
            mom = self.momentum
            self.running_mean = (mom * self.running_mean + (1 - mom) * mean).astype(self.running_mean.dtype)
            # Running variance uses the unbiased estimate.
            self.running_var = (mom * self.running_var + (1 - mom) * var * m / max(m - 1, 1)).astype(self.running_var.dtype)
        else:
            mean, var = self.running_mean, self.running_var
        self.inv_std = (1.0 / np.sqrt(var + self.eps)).reshape(shape)
        self.xhat = (x - mean.reshape(shape)) * self.inv_std
        self.axes, self.shape = axes, shape
        return gamma * self.xhat + beta

    def backward(self, grad_out):
        # Training-mode backward: the batch mean and variance depend on x too.
        # With m values per feature and dxhat = g * gamma:
        #   dx = inv_std / m * (m * dxhat - sum(dxhat) - xhat * sum(dxhat * xhat))
        axes, shape = self.axes, self.shape
        self.grads["gamma"] = (grad_out * self.xhat).sum(axis=axes)
        self.grads["beta"] = grad_out.sum(axis=axes)
        dxhat = grad_out * self.params["gamma"].reshape(shape)
        m = grad_out.size // grad_out.shape[1]
        return (self.inv_std / m) * (
            m * dxhat
            - dxhat.sum(axis=axes, keepdims=True)
            - self.xhat * (dxhat * self.xhat).sum(axis=axes, keepdims=True)
        )
