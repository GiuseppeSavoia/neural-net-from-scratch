"""Named model + optimiser configurations shared by train.py and ablation.py.

Every hyperparameter here was chosen on the validation set only.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nn.layers import BatchNorm, Dense, Dropout, Flatten, ReLU  # noqa: E402
from nn.model import Sequential  # noqa: E402
from nn.optim import SGD, Adam, cosine_schedule  # noqa: E402

OPTIMIZERS = {"sgd": SGD, "adam": Adam}


def mlp(rng, hidden=(256, 128), dropout: float = 0.0, batchnorm: bool = False) -> Sequential:
    """784 -> hidden... -> 10, each hidden block being Dense [-> BatchNorm] -> ReLU [-> Dropout]."""
    layers, n_in = [Flatten()], 784
    for n_out in hidden:
        layers.append(Dense(n_in, n_out, rng))
        if batchnorm:
            layers.append(BatchNorm(n_out))
        layers.append(ReLU())
        if dropout:
            layers.append(Dropout(dropout, rng))
        n_in = n_out
    layers.append(Dense(n_in, 10, rng))
    return Sequential(layers)


ADAM = ("adam", dict(lr=1e-3))
ADAM_WD = ("adam", dict(lr=1e-3, weight_decay=0.05))  # decoupled (AdamW-style) weight decay
COSINE = dict(lr_schedule=cosine_schedule)
DROP = 0.2  # dropout probability

# The MLP ablation is cumulative: each row adds one ingredient to the previous one.
CONFIGS = {
    "mlp_baseline": dict(model={}, opt=("sgd", dict(lr=0.1))),
    "mlp_momentum": dict(model={}, opt=("sgd", dict(lr=0.02, momentum=0.9))),
    "mlp_adam": dict(model={}, opt=ADAM),
    "mlp_adam_cosine": dict(model={}, opt=ADAM, settings=COSINE),
    "mlp_dropout": dict(model=dict(dropout=DROP), opt=ADAM, settings=COSINE),
    "mlp_batchnorm": dict(model=dict(dropout=DROP, batchnorm=True), opt=ADAM, settings=COSINE),
    "mlp_weight_decay": dict(model=dict(dropout=DROP, batchnorm=True), opt=ADAM_WD, settings=COSINE),
}
MLP_ABLATION = list(CONFIGS)
LABELS = {
    "mlp_baseline": "SGD (baseline)",
    "mlp_momentum": "+ momentum 0.9",
    "mlp_adam": "Adam instead of SGD",
    "mlp_adam_cosine": "+ cosine learning-rate decay",
    "mlp_dropout": "+ dropout 0.2",
    "mlp_batchnorm": "+ batch normalisation",
    "mlp_weight_decay": "+ weight decay 0.05",
}

DEFAULTS = dict(epochs=20, batch_size=64, lr_schedule=None)


def build(name: str, rng):
    """Return (model, optimizer, settings) for a named config."""
    spec = CONFIGS[name]
    model = mlp(rng, **spec["model"])
    opt_name, opt_kwargs = spec["opt"]
    optimizer = OPTIMIZERS[opt_name](model.layers, **opt_kwargs)
    return model, optimizer, {**DEFAULTS, **spec.get("settings", {})}
