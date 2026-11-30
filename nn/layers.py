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
    buffers: tuple[str, ...] = ()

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


class SiLU(Layer):
    """SiLU / swish: f(x) = x * sigmoid(x). Smooth, so its second derivative is not zero almost everywhere
    as ReLU's is: needed when the network's own second derivative matters (option gamma)."""

    @staticmethod
    def derivatives(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """f(x), f'(x), f''(x)."""
        s = 0.5 * (1.0 + np.tanh(0.5 * x))  # sigmoid, without overflow for large |x|
        return x * s, s * (1.0 + x * (1.0 - s)), s * (1.0 - s) * (2.0 + x * (1.0 - 2.0 * s))

    def forward(self, x, training=True):
        self.x = x  # cached in inference too: input gradients (Greeks) are taken in inference mode
        return self.derivatives(x)[0]

    def backward(self, grad_out):
        return grad_out * self.derivatives(self.x)[1]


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

    buffers = ("running_mean", "running_var")  # state that is saved with the model but not trained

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


def im2col(x: np.ndarray, k: int) -> np.ndarray:
    """(N, C, H, W) already padded -> (N * Ho * Wo, C * k * k), one row per output pixel.

    sliding_window_view builds a zero-copy (N, C, Ho, Wo, k, k) view; the reshape
    after the transpose is the only copy.
    """
    n, c, h, w = x.shape
    ho, wo = h - k + 1, w - k + 1
    windows = np.lib.stride_tricks.sliding_window_view(x, (k, k), axis=(2, 3))  # (N, C, Ho, Wo, k, k)
    return windows.transpose(0, 2, 3, 1, 4, 5).reshape(n * ho * wo, c * k * k)


def col2im(cols: np.ndarray, x_shape: tuple, k: int) -> np.ndarray:
    """Adjoint of im2col: scatter-add each row back onto the (padded) input it was read from.

    The loop runs over the k*k kernel offsets only; each iteration is vectorised over
    the batch, the channels and all output positions. Accumulating in channels-last
    layout keeps every slice contiguous in its last axis (2-2.5x faster than NCHW).
    """
    n, c, h, w = x_shape
    ho, wo = h - k + 1, w - k + 1
    t = np.ascontiguousarray(cols.reshape(n, ho, wo, c, k, k).transpose(0, 4, 5, 1, 2, 3))  # (N, k, k, Ho, Wo, C)
    dx = np.zeros((n, h, w, c), dtype=cols.dtype)
    for i in range(k):
        for j in range(k):
            dx[:, i : i + ho, j : j + wo, :] += t[:, i, j]
    return dx.transpose(0, 3, 1, 2)


class Conv2D(Layer):
    """2D convolution (cross-correlation), stride 1, zero padding `pad`, via im2col.

    Forward is one matrix product: cols (N*Ho*Wo, C*k*k) @ W_flat.T (C*k*k, F).
    Backward reuses the same matrices:
        dW = dout.T @ cols,  db = sum(dout),  dx = col2im(dout @ W_flat).
    """

    decay_keys = ("W",)

    def __init__(self, c_in: int, c_out: int, k: int, rng: np.random.Generator, pad: int = 0, dtype=np.float32):
        super().__init__()
        std = np.sqrt(2.0 / (c_in * k * k))
        self.params["W"] = (rng.standard_normal((c_out, c_in, k, k)) * std).astype(dtype)
        self.params["b"] = np.zeros(c_out, dtype=dtype)
        self.k, self.pad = k, pad

    def forward(self, x, training=True):
        p, k = self.pad, self.k
        if p:
            x = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)))
        n, _, h, w = x.shape
        ho, wo = h - k + 1, w - k + 1
        W = self.params["W"]
        cols = im2col(x, k)
        out = cols @ W.reshape(W.shape[0], -1).T + self.params["b"]  # (N*Ho*Wo, F)
        if training:  # the cols matrix is large: keep it only when backward will need it
            self.cols, self.padded_shape = cols, x.shape
        return out.reshape(n, ho, wo, -1).transpose(0, 3, 1, 2)

    def backward(self, grad_out):
        W = self.params["W"]
        f = W.shape[0]
        dout = grad_out.transpose(0, 2, 3, 1).reshape(-1, f)  # (N*Ho*Wo, F)
        self.grads["W"] = (dout.T @ self.cols).reshape(W.shape)
        self.grads["b"] = dout.sum(axis=0)
        dx = col2im(dout @ W.reshape(f, -1), self.padded_shape, self.k)
        self.cols = None
        p = self.pad
        return dx[:, :, p:-p, p:-p] if p else dx


class MaxPool2D(Layer):
    """Non-overlapping max pooling with a size x size window (H and W must be divisible by size).

    The gradient goes to exactly one position per window (the first argmax), so
    windows with ties, e.g. all zeros after a ReLU, do not multiply the gradient.
    """

    def __init__(self, size: int = 2):
        super().__init__()
        self.size = size

    def forward(self, x, training=True):
        n, c, h, w = x.shape
        s = self.size
        assert h % s == 0 and w % s == 0, "input size must be divisible by the pool size"
        # (N, C, H/s, s, W/s, s) -> (N, C, H/s, W/s, s*s): one row per window
        windows = x.reshape(n, c, h // s, s, w // s, s).transpose(0, 1, 2, 4, 3, 5).reshape(n, c, h // s, w // s, s * s)
        self.argmax = windows.argmax(axis=-1)
        self.x_shape = x.shape
        return np.take_along_axis(windows, self.argmax[..., None], axis=-1)[..., 0]

    def backward(self, grad_out):
        n, c, h, w = self.x_shape
        s = self.size
        dwin = np.zeros((n, c, h // s, w // s, s * s), dtype=grad_out.dtype)
        np.put_along_axis(dwin, self.argmax[..., None], grad_out[..., None], axis=-1)
        return dwin.reshape(n, c, h // s, w // s, s, s).transpose(0, 1, 2, 4, 3, 5).reshape(n, c, h, w)
