"""Analysis plots for the final model, from predictions that are already saved.

Usage:
    python scripts/analyze.py [--config cnn_vgg] [--split test]

Reads results/<split>_predictions.npz (written by scripts/evaluate.py), so it does
not run the model on the test set again. Writes to docs/:
    confusion_matrix.png   counts of true vs predicted digit
    worst_errors.png       misclassified images the model was most confident about
    first_layer.png        the first convolution's filters and their response to a
                           validation digit
    analysis.json          most confused pairs and per-class accuracy
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from configs import CONFIGS, build  # noqa: E402
from nn.data import load_mnist  # noqa: E402

DOCS, RESULTS = ROOT / "docs", ROOT / "results"


def confusion_matrix(y, pred, n_classes=10) -> np.ndarray:
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (y, pred), 1)
    return cm


def plot_confusion(cm, path: Path, title: str) -> None:
    off = cm.copy()
    np.fill_diagonal(off, 0)  # colour only the errors, otherwise the diagonal hides them
    fig, ax = plt.subplots(figsize=(6, 5.4))
    im = ax.imshow(off, cmap="Reds")
    for i in range(10):
        for j in range(10):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                        color="#888888" if i == j else ("white" if off[i, j] > off.max() / 2 else "black"))
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, label="errors (off-diagonal)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_worst_errors(x, y, pred, probs, path: Path, n=24) -> None:
    wrong = np.flatnonzero(pred != y)
    order = wrong[np.argsort(-probs[wrong, pred[wrong]])][:n]
    cols = 8
    rows = int(np.ceil(len(order) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.3, rows * 1.55))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, i in zip(axes.ravel(), order):
        ax.imshow(x[i, 0], cmap="gray_r")
        ax.set_title(f"true {y[i]} | pred {pred[i]}\np={probs[i, pred[i]]:.2f}", fontsize=7)
    fig.suptitle(f"Most confident mistakes ({len(order)} of {len(wrong)})", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_first_layer(model, digit, path: Path) -> None:
    w = model.layers[0].params["W"][:, 0]  # (C, k, k)
    act = digit[None]
    for layer in model.layers[:3]:  # conv -> batch norm -> ReLU
        act = layer.forward(act, training=False)
    act = act[0]
    c = len(w)
    fig, axes = plt.subplots(4, c // 2, figsize=(c // 2 * 0.9, 4 * 0.95))
    lim = np.abs(w).max()
    for k in range(c):
        r, col = divmod(k, c // 2)
        axes[2 * r, col].imshow(w[k], cmap="RdBu_r", vmin=-lim, vmax=lim)
        axes[2 * r + 1, col].imshow(act[k], cmap="magma")
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    axes[0, 0].set_ylabel("filter", fontsize=7)
    axes[1, 0].set_ylabel("ReLU out", fontsize=7)
    axes[2, 0].set_ylabel("filter", fontsize=7)
    axes[3, 0].set_ylabel("ReLU out", fontsize=7)
    fig.suptitle("First convolution: 3x3 filters (red +, blue -) and their response to a validation digit",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", choices=sorted(CONFIGS), default="cnn_vgg")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    args = parser.parse_args()

    pred_path = RESULTS / f"{args.split}_predictions.npz"
    if not pred_path.exists():
        raise SystemExit(f"{pred_path.relative_to(ROOT)} not found: run scripts/evaluate.py --split {args.split}")
    p = np.load(pred_path)
    y, pred, probs = p["y"], p["pred"], p["probs"]
    data = load_mnist()
    x = data[args.split][0]
    assert np.array_equal(data[args.split][1], y), "saved predictions do not match the split"

    cm = confusion_matrix(y, pred)
    DOCS.mkdir(exist_ok=True)
    plot_confusion(cm, DOCS / "confusion_matrix.png",
                   f"Confusion matrix, {args.split} ({int((pred != y).sum())} errors / {len(y)})")
    plot_worst_errors(x, y, pred, probs, DOCS / "worst_errors.png")

    model, _, _ = build(args.config, np.random.default_rng(0))
    model.load(RESULTS / f"{args.config}.npz")
    plot_first_layer(model, data["val"][0][0], DOCS / "first_layer.png")

    off = cm.copy()
    np.fill_diagonal(off, 0)
    pairs = sorted(((int(off[i, j]), i, j) for i in range(10) for j in range(10) if off[i, j]), reverse=True)
    summary = dict(
        split=args.split, errors=int(off.sum()), n=len(y),
        per_class_accuracy={str(c): round(float(cm[c, c] / cm[c].sum()), 4) for c in range(10)},
        most_confused=[dict(true=i, pred=j, count=n) for n, i, j in pairs[:5]],
    )
    (DOCS / "analysis.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary["most_confused"]))


if __name__ == "__main__":
    main()
