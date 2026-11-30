"""Softmax fused with cross-entropy, computed in a numerically stable way."""

import numpy as np


def log_softmax(logits: np.ndarray) -> np.ndarray:
    # log softmax(z)_k = z_k - logsumexp(z). Subtracting the row max keeps exp() from overflowing.
    shifted = logits - logits.max(axis=1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


class SoftmaxCrossEntropy:
    """Mean cross-entropy of softmax(logits) against integer labels.

    Fusing the two makes the gradient simple and stable:
        dL/dz = (softmax(z) - onehot(y)) / N
    """

    def forward(self, logits: np.ndarray, y: np.ndarray) -> float:
        logp = log_softmax(logits)
        self.probs = np.exp(logp)
        self.y = y
        return float(-logp[np.arange(len(y)), y].mean())

    def backward(self) -> np.ndarray:
        grad = self.probs.copy()
        grad[np.arange(len(self.y)), self.y] -= 1.0
        return grad / len(self.y)


class MSE:
    """Mean squared error over all elements: L = mean((pred - target)^2), dL/dpred = 2 (pred - target) / size."""

    def forward(self, pred: np.ndarray, target: np.ndarray) -> float:
        self.diff = pred - target
        return float(np.mean(self.diff ** 2))

    def backward(self) -> np.ndarray:
        return 2.0 * self.diff / self.diff.size
