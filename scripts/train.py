"""Train a model on MNIST and save its learning curves.

Usage:
    python scripts/train.py --config mlp_baseline

Only the train and validation splits are used here. The test set is touched
once, at the very end of the project, by scripts/evaluate.py.
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nn.data import load_mnist  # noqa: E402
from nn.layers import Dense, Flatten, ReLU  # noqa: E402
from nn.model import Sequential  # noqa: E402
from nn.optim import SGD  # noqa: E402
from nn.train import fit  # noqa: E402

DOCS = ROOT / "docs"


def mlp_baseline(rng):
    model = Sequential([
        Flatten(),
        Dense(784, 256, rng), ReLU(),
        Dense(256, 128, rng), ReLU(),
        Dense(128, 10, rng),
    ])
    return model, SGD(model.layers, lr=0.1), {"epochs": 20, "batch_size": 64}


CONFIGS = {"mlp_baseline": mlp_baseline}


def plot_history(history: dict, title: str, path: Path) -> None:
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(10, 4))
    ax_loss.plot(epochs, history["train_loss"], label="train")
    ax_loss.plot(epochs, history["val_loss"], label="validation")
    ax_loss.set(xlabel="epoch", ylabel="cross-entropy loss", title="Loss")
    ax_acc.plot(epochs, np.array(history["train_acc"]) * 100, label="train")
    ax_acc.plot(epochs, np.array(history["val_acc"]) * 100, label="validation")
    ax_acc.set(xlabel="epoch", ylabel="accuracy (%)", title="Accuracy")
    for ax in (ax_loss, ax_acc):
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", choices=sorted(CONFIGS), default="mlp_baseline")
    parser.add_argument("--epochs", type=int, help="override the config's number of epochs")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    data = load_mnist(seed=args.seed)
    model, optimizer, settings = CONFIGS[args.config](rng)
    epochs = args.epochs or settings["epochs"]

    history = fit(model, optimizer, data["train"], data["val"], epochs, settings["batch_size"], rng)

    DOCS.mkdir(exist_ok=True)
    (DOCS / f"{args.config}_history.json").write_text(json.dumps(history, indent=1))
    plot_history(history, f"{args.config}: best validation accuracy {max(history['val_acc']) * 100:.2f}%",
                 DOCS / f"{args.config}_curves.png")
    print(f"final val acc {history['val_acc'][-1] * 100:.2f}%  "
          f"total time {sum(history['seconds']):.0f}s  -> docs/{args.config}_*")


if __name__ == "__main__":
    main()
