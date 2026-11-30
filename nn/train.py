"""Training loop and evaluation helpers."""

import time

import numpy as np

from nn.data import iterate_minibatches
from nn.losses import SoftmaxCrossEntropy


def evaluate(model, x: np.ndarray, y: np.ndarray, batch_size: int = 1000) -> tuple[float, float]:
    """Mean loss and accuracy in inference mode."""
    loss_fn = SoftmaxCrossEntropy()
    total_loss, correct = 0.0, 0
    for xb, yb in iterate_minibatches(x, y, batch_size):
        logits = model.forward(xb, training=False)
        total_loss += loss_fn.forward(logits, yb) * len(yb)
        correct += int((logits.argmax(axis=1) == yb).sum())
    return total_loss / len(y), correct / len(y)


def fit(model, optimizer, train, val, epochs: int, batch_size: int, rng: np.random.Generator,
        transform=None, lr_schedule=None, verbose: bool = True) -> dict:
    """Train with mini-batch gradient descent and return the per-epoch history.

    train_loss / train_acc are running averages over the epoch's mini-batches
    (training mode); val_loss / val_acc are measured in inference mode after each epoch.
    `transform(x_batch, rng)`, if given, is applied to each training batch (data augmentation).
    `lr_schedule(epoch, epochs)`, if given, returns the multiplier of the initial learning rate for each epoch.
    """
    loss_fn = SoftmaxCrossEntropy()
    history = {k: [] for k in ("train_loss", "train_acc", "val_loss", "val_acc", "seconds")}
    base_lr = optimizer.lr
    for epoch in range(1, epochs + 1):
        if lr_schedule is not None:
            optimizer.lr = base_lr * lr_schedule(epoch - 1, epochs)
        start = time.perf_counter()
        total_loss, correct, seen = 0.0, 0, 0
        for xb, yb in iterate_minibatches(*train, batch_size, rng):
            if transform is not None:
                xb = transform(xb, rng)
            logits = model.forward(xb, training=True)
            total_loss += loss_fn.forward(logits, yb) * len(yb)
            correct += int((logits.argmax(axis=1) == yb).sum())
            seen += len(yb)
            model.backward(loss_fn.backward())
            optimizer.step()
        val_loss, val_acc = evaluate(model, *val)
        elapsed = time.perf_counter() - start
        for k, v in zip(history, (total_loss / seen, correct / seen, val_loss, val_acc, elapsed)):
            history[k].append(v)
        if verbose:
            print(f"epoch {epoch:3d}  train loss {total_loss / seen:.4f} acc {correct / seen:.4f}  "
                  f"val loss {val_loss:.4f} acc {val_acc:.4f}  ({elapsed:.1f}s)", flush=True)
    return history
