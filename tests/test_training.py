import numpy as np

from nn.layers import Dense, ReLU
from nn.losses import SoftmaxCrossEntropy
from nn.model import Sequential
from nn.optim import SGD


def _train_tiny(seed):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((32, 10)).astype(np.float32)
    y = rng.integers(0, 3, size=32)
    model = Sequential([Dense(10, 32, rng), ReLU(), Dense(32, 3, rng)])
    loss, opt = SoftmaxCrossEntropy(), SGD(model.layers, lr=0.5)
    history = []
    for _ in range(200):
        history.append(loss.forward(model.forward(x), y))
        model.backward(loss.backward())
        opt.step()
    return history, model.accuracy(x, y)


def test_sgd_overfits_a_tiny_batch():
    history, acc = _train_tiny(0)
    assert history[-1] < 0.1 * history[0]
    assert acc == 1.0


def test_training_is_deterministic():
    assert _train_tiny(3)[0] == _train_tiny(3)[0]
