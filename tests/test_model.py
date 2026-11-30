import numpy as np

from nn.layers import BatchNorm, Conv2D, Dense, Flatten, MaxPool2D, ReLU
from nn.model import Sequential


def _small_cnn(seed):
    rng = np.random.default_rng(seed)
    return Sequential([Conv2D(1, 4, 3, rng, pad=1), BatchNorm(4), ReLU(), MaxPool2D(2),
                       Flatten(), Dense(4 * 4 * 4, 10, rng)])


def test_save_and_load_round_trip(tmp_path):
    rng = np.random.default_rng(0)
    x = rng.standard_normal((16, 1, 8, 8)).astype(np.float32)
    model = _small_cnn(0)
    for _ in range(3):  # move the BatchNorm running statistics away from their initial values
        model.forward(x, training=True)
    model.save(tmp_path / "m.npz")

    fresh = _small_cnn(1)  # different initialisation
    fresh.load(tmp_path / "m.npz")
    np.testing.assert_array_equal(fresh.forward(x, training=False), model.forward(x, training=False))


def test_cnn_end_to_end_shapes():
    model = _small_cnn(0)
    out = model.forward(np.zeros((3, 1, 8, 8), dtype=np.float32))
    assert out.shape == (3, 10)
    assert model.backward(np.ones_like(out)).shape == (3, 1, 8, 8)
