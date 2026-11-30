import gzip

import numpy as np
import pytest

from nn.data import DATA_DIR, iterate_minibatches, load_mnist, random_shift, read_idx


def _write_idx(path, array):
    header = b"\x00\x00\x08" + bytes([array.ndim])
    header += b"".join(int(d).to_bytes(4, "big") for d in array.shape)
    with gzip.open(path, "wb") as f:
        f.write(header + array.astype(np.uint8).tobytes())


def test_read_idx_roundtrip(tmp_path):
    a = np.random.default_rng(0).integers(0, 256, size=(5, 28, 28), dtype=np.uint8)
    _write_idx(tmp_path / "x.gz", a)
    np.testing.assert_array_equal(read_idx(tmp_path / "x.gz"), a)


def test_read_idx_rejects_truncated(tmp_path):
    path = tmp_path / "bad.gz"
    with gzip.open(path, "wb") as f:
        f.write(b"\x00\x00\x08\x01" + (10).to_bytes(4, "big") + b"\x00" * 5)
    with pytest.raises(ValueError):
        read_idx(path)


def test_minibatches_cover_everything_once():
    x = np.arange(10)[:, None]
    y = np.arange(10)
    seen = np.concatenate([yb for _, yb in iterate_minibatches(x, y, 3, np.random.default_rng(1))])
    assert sorted(seen.tolist()) == list(range(10))
    sizes = [len(yb) for _, yb in iterate_minibatches(x, y, 3)]
    assert sizes == [3, 3, 3, 1]


needs_mnist = pytest.mark.skipif(
    not (DATA_DIR / "t10k-labels-idx1-ubyte.gz").exists(),
    reason="MNIST not downloaded (run scripts/download_mnist.py)",
)


@needs_mnist
def test_split_shapes_and_disjointness():
    d = load_mnist()
    (xtr, ytr), (xva, yva), (xte, yte) = d["train"], d["val"], d["test"]
    assert xtr.shape == (50_000, 1, 28, 28) and ytr.shape == (50_000,)
    assert xva.shape == (10_000, 1, 28, 28) and yva.shape == (10_000,)
    assert xte.shape == (10_000, 1, 28, 28) and yte.shape == (10_000,)
    assert xtr.dtype == np.float32 and 0.0 <= xtr.min() and xtr.max() <= 1.0
    assert set(np.unique(ytr)) == set(range(10))
    # Train and validation together are exactly the official training set.
    assert len(ytr) + len(yva) == 60_000


@needs_mnist
def test_split_is_deterministic():
    a, b = load_mnist(seed=0), load_mnist(seed=0)
    np.testing.assert_array_equal(a["val"][1], b["val"][1])
    c = load_mnist(seed=1)
    assert not np.array_equal(a["val"][1], c["val"][1])


def test_random_shift_moves_content_without_losing_it():
    x = np.zeros((50, 1, 28, 28), dtype=np.float32)
    x[:, 0, 10:18, 10:18] = 1.0  # content well inside the borders
    out = random_shift(x, np.random.default_rng(0), max_shift=2)
    assert out.shape == x.shape and out.dtype == np.float32
    np.testing.assert_array_equal(out.sum(axis=(1, 2, 3)), x.sum(axis=(1, 2, 3)))
    # Every shift is a pure translation within +-2 pixels in each direction.
    for img in out[:, 0]:
        ys, xs = np.nonzero(img)
        assert 8 <= ys.min() <= 12 and 8 <= xs.min() <= 12
        assert ys.max() - ys.min() == 7 and xs.max() - xs.min() == 7
    # And the shifts are not all the same.
    assert len({tuple(np.argwhere(img)[0]) for img in out[:, 0]}) > 5
