"""Optimisers. Each one updates the params of a list of layers in place.

Weight decay is applied only to the keys a layer lists in `decay_keys`
(the weight matrices), never to biases or BatchNorm's scale and shift.
"""

import numpy as np


class Optimizer:
    def __init__(self, layers, lr: float, weight_decay: float = 0.0):
        self.lr = lr
        self.weight_decay = weight_decay
        # Flat list of (layer, key) so that per-parameter state can be indexed by position.
        self.slots = [(layer, k) for layer in layers for k in layer.params]

    def step(self):
        for i, (layer, k) in enumerate(self.slots):
            decay = self.weight_decay if k in layer.decay_keys else 0.0
            self.update(i, layer.params[k], layer.grads[k], decay)

    def update(self, i: int, p: np.ndarray, g: np.ndarray, decay: float):
        raise NotImplementedError


class SGD(Optimizer):
    """SGD with optional (heavy-ball) momentum and L2 weight decay:
        g <- g + wd * p ;  v <- mu * v + g ;  p <- p - lr * v
    """

    def __init__(self, layers, lr: float = 0.1, momentum: float = 0.0, weight_decay: float = 0.0):
        super().__init__(layers, lr, weight_decay)
        self.momentum = momentum
        self.velocity = [np.zeros_like(layer.params[k]) for layer, k in self.slots]

    def update(self, i, p, g, decay):
        if decay:
            g = g + decay * p
        if self.momentum:
            v = self.velocity[i]
            v *= self.momentum
            v += g
            g = v
        p -= self.lr * g


class Adam(Optimizer):
    """Adam with bias correction and decoupled weight decay (AdamW):
        m <- b1 m + (1-b1) g ;  v <- b2 v + (1-b2) g^2
        p <- p - lr * ( m_hat / (sqrt(v_hat) + eps) + wd * p )
    """

    def __init__(self, layers, lr: float = 1e-3, betas=(0.9, 0.999), eps: float = 1e-8, weight_decay: float = 0.0):
        super().__init__(layers, lr, weight_decay)
        self.b1, self.b2 = betas
        self.eps = eps
        self.t = 0
        self.m = [np.zeros_like(layer.params[k]) for layer, k in self.slots]
        self.v = [np.zeros_like(layer.params[k]) for layer, k in self.slots]

    def step(self):
        self.t += 1
        super().step()

    def update(self, i, p, g, decay):
        m, v = self.m[i], self.v[i]
        m *= self.b1
        m += (1 - self.b1) * g
        v *= self.b2
        v += (1 - self.b2) * g * g
        m_hat = m / (1 - self.b1 ** self.t)
        v_hat = v / (1 - self.b2 ** self.t)
        p -= self.lr * (m_hat / (np.sqrt(v_hat) + self.eps) + decay * p)


def cosine_schedule(epoch: int, epochs: int) -> float:
    """Learning-rate multiplier for epoch (0-based): decays from 1 towards 0 along half a cosine."""
    return 0.5 * (1 + np.cos(np.pi * epoch / epochs))
