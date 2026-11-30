"""Evaluate a trained model on the validation or the test split.

Usage:
    python scripts/evaluate.py --config cnn_vgg --split val
    python scripts/evaluate.py --config cnn_vgg --split test   # once, at the very end

The test split is the honest final measurement, so it is guarded: a second run
refuses to overwrite docs/test_result.json unless --force is given. Predictions
and probabilities are saved to results/<split>_predictions.npz for the analysis
plots, so the analysis never needs to touch the test set again.
"""

import argparse
import datetime
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from configs import CONFIGS, build  # noqa: E402
from nn.data import load_mnist  # noqa: E402
from nn.losses import log_softmax  # noqa: E402

DOCS, RESULTS = ROOT / "docs", ROOT / "results"


def git_commit() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                             check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                               capture_output=True, text=True, check=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", choices=sorted(CONFIGS), default="cnn_vgg")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--force", action="store_true", help="allow re-running the test evaluation")
    args = parser.parse_args()

    result_path = DOCS / "test_result.json"
    if args.split == "test" and result_path.exists() and not args.force:
        raise SystemExit(f"{result_path.relative_to(ROOT)} already exists: the test set has been used. "
                         "Use --force only to reproduce that same evaluation.")

    weights = RESULTS / f"{args.config}.npz"
    if not weights.exists():
        raise SystemExit(f"{weights.relative_to(ROOT)} not found: run scripts/train.py --config {args.config} first")
    model, _, _ = build(args.config, np.random.default_rng(0))
    model.load(weights)

    x, y = load_mnist()[args.split]
    probs = np.concatenate([np.exp(log_softmax(model.forward(x[i : i + 250], training=False).astype(np.float64)))
                            for i in range(0, len(x), 250)])
    pred = probs.argmax(axis=1)
    acc = float((pred == y).mean())
    print(f"{args.config} on {args.split}: accuracy {acc * 100:.2f}%  ({int((pred != y).sum())} errors / {len(y)})")

    RESULTS.mkdir(exist_ok=True)
    np.savez(RESULTS / f"{args.split}_predictions.npz", y=y, pred=pred, probs=probs)
    if args.split == "test":
        result_path.write_text(json.dumps(dict(
            config=args.config, accuracy=acc, errors=int((pred != y).sum()), n=len(y),
            commit=git_commit(), date=datetime.date.today().isoformat(),
        ), indent=1) + "\n")


if __name__ == "__main__":
    main()
