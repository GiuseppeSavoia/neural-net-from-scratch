"""MNIST loading, train/validation split and mini-batching."""

import gzip
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def read_idx(path: Path) -> np.ndarray:
    """Read a (possibly gzipped) IDX file into a uint8 array.

    The header is: two zero bytes, a dtype code (0x08 = uint8), the number of
    dimensions, then each dimension as a big-endian uint32.
    """
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rb") as f:
        raw = f.read()
    zero, dtype_code, ndim = raw[0:2], raw[2], raw[3]
    if zero != b"\x00\x00" or dtype_code != 0x08:
        raise ValueError(f"{path} is not a uint8 IDX file")
    shape = tuple(int.from_bytes(raw[4 + 4 * i : 8 + 4 * i], "big") for i in range(ndim))
    data = np.frombuffer(raw, dtype=np.uint8, offset=4 + 4 * ndim)
    if data.size != int(np.prod(shape)):
        raise ValueError(f"{path}: expected {np.prod(shape)} values, found {data.size}")
    return data.reshape(shape)


def _load_pair(prefix: str, data_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    images = read_idx(data_dir / f"{prefix}-images-idx3-ubyte.gz")
    labels = read_idx(data_dir / f"{prefix}-labels-idx1-ubyte.gz")
    # Scale to [0, 1] and add a channel axis: (N, 1, 28, 28).
    x = (images.astype(np.float32) / 255.0)[:, None, :, :]
    return x, labels.astype(np.int64)


def load_mnist(n_val: int = 10_000, seed: int = 0, data_dir: Path = DATA_DIR) -> dict:
    """Return train / val / test splits as a dict of (x, y) tuples.

    The validation set is carved out of the official 60k training set with a
    fixed seed. The official 10k test set is returned untouched and must only be
    used once, for the final evaluation.
    """
    x_train, y_train = _load_pair("train", data_dir)
    x_test, y_test = _load_pair("t10k", data_dir)
    perm = np.random.default_rng(seed).permutation(len(x_train))
    val_idx, train_idx = perm[:n_val], perm[n_val:]
    return {
        "train": (x_train[train_idx], y_train[train_idx]),
        "val": (x_train[val_idx], y_train[val_idx]),
        "test": (x_test, y_test),
    }


def iterate_minibatches(x: np.ndarray, y: np.ndarray, batch_size: int, rng: np.random.Generator | None = None):
    """Yield (x_batch, y_batch). Shuffles when an rng is given; the last batch may be smaller."""
    idx = rng.permutation(len(x)) if rng is not None else np.arange(len(x))
    for start in range(0, len(x), batch_size):
        b = idx[start : start + batch_size]
        yield x[b], y[b]


def random_shift(x: np.ndarray, rng: np.random.Generator, max_shift: int = 2) -> np.ndarray:
    """Translate every image by its own random (dy, dx) in [-max_shift, max_shift], filling with zeros.

    Fully vectorised: pad once, then gather each image's shifted 28x28 window with fancy indexing.
    """
    n, c, h, w = x.shape
    s = max_shift
    padded = np.pad(x, ((0, 0), (0, 0), (s, s), (s, s)))
    dy, dx = rng.integers(-s, s + 1, size=(2, n))
    rows = (s - dy)[:, None] + np.arange(h)  # (N, H)
    cols = (s - dx)[:, None] + np.arange(w)  # (N, W)
    return padded[
        np.arange(n)[:, None, None, None],
        np.arange(c)[None, :, None, None],
        rows[:, None, :, None],
        cols[:, None, None, :],
    ]
