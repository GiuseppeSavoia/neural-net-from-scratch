"""Named model + optimiser configurations shared by train.py and ablation.py.

Every hyperparameter here was chosen on the validation set only.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nn.data import random_shift  # noqa: E402
from nn.layers import BatchNorm, Conv2D, Dense, Dropout, Flatten, MaxPool2D, ReLU  # noqa: E402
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


def cnn(rng, dropout: float = 0.3) -> Sequential:
    """LeNet-style CNN: two 5x5 conv blocks (32 and 64 channels), each Conv -> BN -> ReLU -> 2x2 max pool,
    then Dense 256 -> BN -> ReLU -> Dropout -> Dense 10. 28x28 -> 14x14 -> 7x7 spatially."""
    return Sequential([
        Conv2D(1, 32, 5, rng, pad=2), BatchNorm(32), ReLU(), MaxPool2D(2),
        Conv2D(32, 64, 5, rng, pad=2), BatchNorm(64), ReLU(), MaxPool2D(2),
        Flatten(),
        Dense(64 * 7 * 7, 256, rng), BatchNorm(256), ReLU(), Dropout(dropout, rng),
        Dense(256, 10, rng),
    ])


def cnn_vgg(rng, dropout: float = 0.3) -> Sequential:
    """VGG-style CNN: two blocks of two 3x3 convs (32 then 64 channels), each conv followed by BN and ReLU,
    each block ending in a 2x2 max pool; then Dense 128 -> BN -> ReLU -> Dropout -> Dense 10."""
    def block(c_in, c_out):
        return [Conv2D(c_in, c_out, 3, rng, pad=1), BatchNorm(c_out), ReLU(),
                Conv2D(c_out, c_out, 3, rng, pad=1), BatchNorm(c_out), ReLU(), MaxPool2D(2)]
    return Sequential([
        *block(1, 32), *block(32, 64),
        Flatten(),
        Dense(64 * 7 * 7, 128, rng), BatchNorm(128), ReLU(), Dropout(dropout, rng),
        Dense(128, 10, rng),
    ])


ARCHITECTURES = {"mlp": mlp, "cnn": cnn, "cnn_vgg": cnn_vgg}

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

CNN_SETTINGS = dict(epochs=15, batch_size=128, lr_schedule=cosine_schedule)
CONFIGS["cnn_no_augmentation"] = dict(arch="cnn", model={}, opt=ADAM, settings=CNN_SETTINGS)
CONFIGS["cnn"] = dict(arch="cnn", model={}, opt=ADAM, settings={**CNN_SETTINGS, "transform": random_shift})
CONFIGS["cnn_vgg"] = dict(arch="cnn_vgg", model={}, opt=ADAM, settings={**CNN_SETTINGS, "transform": random_shift})
LABELS = {
    "mlp_baseline": "SGD (baseline)",
    "mlp_momentum": "+ momentum 0.9",
    "mlp_adam": "Adam instead of SGD",
    "mlp_adam_cosine": "+ cosine learning-rate decay",
    "mlp_dropout": "+ dropout 0.2",
    "mlp_batchnorm": "+ batch normalisation",
    "mlp_weight_decay": "+ weight decay 0.05",
    "cnn_no_augmentation": "CNN",
    "cnn": "CNN + random shifts of up to 2 px",
    "cnn_vgg": "VGG-style 3x3 CNN + random shifts",
}

DEFAULTS = dict(epochs=20, batch_size=64, lr_schedule=None, transform=None)


def build(name: str, rng):
    """Return (model, optimizer, settings) for a named config."""
    spec = CONFIGS[name]
    model = ARCHITECTURES[spec.get("arch", "mlp")](rng, **spec["model"])
    opt_name, opt_kwargs = spec["opt"]
    optimizer = OPTIMIZERS[opt_name](model.layers, **opt_kwargs)
    return model, optimizer, {**DEFAULTS, **spec.get("settings", {})}
