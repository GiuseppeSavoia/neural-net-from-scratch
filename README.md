# Neural network from scratch in NumPy

**99.59% test accuracy on MNIST (41 errors out of 10,000)**, with a convolutional network whose forward and
backward passes are written by hand in NumPy. No PyTorch, TensorFlow, JAX, scikit-learn or autograd library:
just arrays, the chain rule, and numerical gradient checks to prove the maths is right.

The test set was used **once**, at the very end, after every choice (architecture, optimiser, augmentation,
number of epochs) had been made on a separate validation split. The result is recorded in
[`docs/test_result.json`](docs/test_result.json) together with the commit it was measured on.

| | |
|---|---|
| Final model | VGG-style CNN, 468k parameters ([`scripts/configs.py`](scripts/configs.py)) |
| Validation accuracy | 99.46% (used for every decision) |
| **Test accuracy** | **99.59%**, measured once |
| Training time | 47 min on the CPU of an Apple M1 Pro laptop (15 epochs) |
| Tests | 45 `pytest` tests, including a numerical gradient check for every layer |

![Training curves of the final model](docs/cnn_vgg_curves.png)

## What this project demonstrates

- **Deep learning below the library level.**
  - Every layer's forward and backward pass is derived and written by hand, convolution and batch norm
    included.
  - A numerical gradient check proves each one, so the maths can be verified rather than trusted.
  - im2col / col2im and a memory-layout optimisation make a CNN trainable in pure NumPy on a laptop CPU.
- **Honest experimental discipline.** This is the same discipline that keeps a backtest from being overfit.
  - Train, validation and test splits are separate. Every choice was made on validation, and the test set was
    used once; a guard in the code enforces this and records the commit.
  - The ablation is run over several seeds, with standard deviations. It also reports what did *not* help.
  - Validation and test are compared with an explicit standard-error argument.
- **Machine learning applied to quantitative finance.**
  - A network prices options, and its Greeks are exact derivatives of the network.
    - Reverse mode gives delta, vega, theta and rho.
    - Second-order forward mode gives gamma.
    - This is the idea behind adjoint algorithmic differentiation (AAD), which banks use to compute risk.
  - The Black-Scholes reference is itself validated.
  - The limits are stated plainly. For Black-Scholes the closed form is faster than the surrogate, and nothing
    forces the learned price to be arbitrage-free.

What it is not: MNIST at 99.6% is a well-known benchmark, so the value is in *how* the result was reached, not in
the number. The code favours readability over production concerns: there is no GPU support and no packaging.

## What I implemented by hand

Everything under [`nn/`](nn/) (about 600 lines), in NumPy only:

- **Layers**, each with a forward and a backward pass ([`nn/layers.py`](nn/layers.py)):
  - `Dense`, `ReLU`, `SiLU` (smooth, used for the pricing surrogate), `Flatten`;
  - `Dropout` (inverted dropout, identity at inference);
  - `BatchNorm` for both dense `(N, C)` and convolutional `(N, C, H, W)` inputs, with running statistics for
    inference and the compact closed-form backward pass;
  - `Conv2D` via **im2col**: the image is unfolded into patches with `sliding_window_view` so the convolution
    becomes one matrix product; the backward pass uses **col2im**, its adjoint, which scatters the patch
    gradients back onto the image;
  - `MaxPool2D`, routing the gradient to the argmax of each window.
- **Loss**: softmax cross-entropy computed through log-sum-exp, so it never overflows, with gradient
  `(softmax − one_hot) / N` ([`nn/losses.py`](nn/losses.py)); mean squared error for regression.
- **Optimisers** ([`nn/optim.py`](nn/optim.py)):
  - SGD with momentum;
  - **Adam** with bias correction and decoupled weight decay applied to weights only, not to biases or batch
    norm parameters;
  - cosine learning-rate schedule.
- **Model and training** ([`nn/model.py`](nn/model.py), [`nn/train.py`](nn/train.py)): a `Sequential`
  container, mini-batch training loop, and saving / loading of weights and batch norm statistics.
- **Data** ([`nn/data.py`](nn/data.py)):
  - a reader for the original IDX files;
  - a seeded train / validation split;
  - vectorised random-shift augmentation.
- **Gradient checking** ([`nn/gradcheck.py`](nn/gradcheck.py)): central finite differences in float64. Each
  layer's analytic gradients, with respect to both its input and its parameters, must agree with the numerical
  ones to a relative error below 1e-6.

## How the result was reached

Every row below was measured on the 10k validation split, never on the test set.

**MLP ablation.** Each row adds one ingredient to the previous one. Three seeds per row, varying initialisation
and batch order.

| Configuration (cumulative) | Validation accuracy (%) | Change vs previous | s / epoch |
|---|---|---|---|
| SGD (baseline) | 97.77 ± 0.06 |  | 0.3 |
| + momentum 0.9 | 98.01 ± 0.05 | +0.23 | 0.3 |
| Adam instead of SGD | 97.64 ± 0.24 | -0.37 | 0.7 |
| + cosine learning-rate decay | 98.10 ± 0.03 | +0.46 | 1.0 |
| + dropout 0.2 | 98.35 ± 0.02 | +0.25 | 1.1 |
| + batch normalisation | 98.29 ± 0.06 | -0.06 | 1.3 |
| + weight decay 0.05 | 98.30 ± 0.04 | +0.01 | 1.3 |

*Mean ± sample std over seeds 0, 1, 2. Generated by `scripts/ablation.py`
([`docs/ablation_mlp.md`](docs/ablation_mlp.md)).*

![MLP ablation](docs/ablation_mlp.png)

**CNN.** A fully connected network plateaus around 98.3%, so the next step is convolutions.

| Configuration | Parameters | Validation accuracy (%) | Change vs previous | Training time |
|---|---|---|---|---|
| CNN | 858,442 | 99.23 |  | 25 min (15 epochs, Apple M1 Pro) |
| CNN + random shifts of up to 2 px | 858,442 | 99.37 | +0.14 | 23 min (15 epochs, Apple M1 Pro) |
| VGG-style 3x3 CNN + random shifts | 468,458 | 99.46 | +0.09 | 47 min (15 epochs, Apple M1 Pro) |

*One seed per row: a CNN run is too slow on a laptop CPU for several seeds. Generated by
`scripts/ablation.py --cnn` ([`docs/ablation_cnn.md`](docs/ablation_cnn.md)).*

The CNN in the first row is LeNet-style: two 5×5 conv blocks, then dense layers. The final model, in the last
row, has two blocks of two 3×3 convolutions (32 then 64 channels), each convolution followed by batch norm and
ReLU, and each block ending in 2×2 max pooling. Then come a 128-unit dense layer with dropout 0.3 and the output
layer. All three CNNs are trained with Adam, a cosine schedule, batch size 128 and 15 epochs.

Without augmentation the CNN reaches 100% training accuracy and stops improving on validation
([curves](docs/cnn_no_augmentation_curves.png)). Random shifts keep it from memorising the training set.

## Analysis of the final model

Built by [`scripts/analyze.py`](scripts/analyze.py) from the saved test predictions, without running the model on
the test set again.

**Confusion matrix.** Only the errors are coloured. The most common mistakes are 9 read as 4 (5 times) and 5 read
as 3 (4 times).

![Confusion matrix](docs/confusion_matrix.png)

**The mistakes the model was most sure about.** Several are ambiguous to a human too, and a few look like
labelling noise.

![Most confident mistakes](docs/worst_errors.png)

**First convolutional layer.** The 32 learned 3×3 filters and what each one responds to on a digit. Most act as
edge detectors at different orientations; some respond to the background or the whole stroke.

![First layer filters](docs/first_layer.png)

## Extension: an option-pricing surrogate with Greeks from backprop

The same library, reused for a quant problem. A small network learns the **Black-Scholes price of a European call**
from synthetic data, and its **Greeks are derivatives of the network itself**, computed exactly, never shown to it
in training. Code in [`quant/`](quant/), driver in [`scripts/pricing.py`](scripts/pricing.py).

- **Data.** Inputs (S, T, σ, r) are drawn uniformly from S/K ∈ [0.6, 1.4], T ∈ [0.1, 2] years, σ ∈ [0.1, 0.5]
  and r ∈ [0, 5%]. Labels come from the closed form. The price is homogeneous of degree one in spot and strike,
  so K = 1 without loss of generality. Train (100k), validation (20k) and test (20k) are drawn with three
  different seeds.
- **Model.** An MLP with 4 hidden layers of 128 units in float64, with the smooth SiLU activation: ReLU's second
  derivative is zero almost everywhere, which would make gamma meaningless. It is trained with Adam and a cosine
  schedule on the price MSE, for 300 epochs (about 6 min on an M1 Pro).
  - Width, depth and learning rate were chosen on validation
    ([`docs/pricing_sweep.md`](docs/pricing_sweep.md)).
  - 300 epochs instead of the sweep's 150 halved the validation RMSE.
- **Delta, vega, theta, rho: one backward pass.** Back-propagating a gradient of 1 from the price gives its
  derivative with respect to all four inputs at once. It is the training backward pass stopped at the input
  instead of the weights.
- **Gamma: forward-mode Taylor propagation.** Each activation carries its value and its first and second
  derivatives with respect to S through every layer (`h'' → f''(h)·h'² + f'(h)·h''` for SiLU), which gives the
  exact second derivative.
  - A test checks that this forward pass gives the same first derivative as the reverse pass, to rounding.
  - Another test checks that its second derivative matches finite differences of the backprop delta.
- **Validated reference.** Another test checks the analytic Black-Scholes Greeks against finite differences of the
  price, against a textbook value and against put-call parity.

![Surrogate vs Black-Scholes](docs/pricing_greeks.png)

**Errors on the test split** (measured once, recorded in
[`docs/pricing_test_result.json`](docs/pricing_test_result.json)):

| Quantity | Mean abs error | Max abs error | Mean abs true value |
|---|---|---|---|
| price | 2.11e-05 | 4.82e-04 | 0.166 |
| delta | 5.29e-04 | 2.36e-02 | 0.550 |
| gamma | 2.00e-02 | 7.34e-01 | 1.038 |
| vega | 6.55e-04 | 1.92e-02 | 0.265 |
| theta | 2.30e-04 | 1.45e-02 | 0.057 |
| rho | 2.50e-03 | 3.98e-02 | 0.463 |

| Mean abs error by maturity | T in [0.1, 0.25) | T in [0.25, 0.5) | T in [0.5, 1.0) | T in [1.0, 2.0) |
|---|---|---|---|---|
| price | 4.78e-05 | 2.61e-05 | 1.84e-05 | 1.70e-05 |
| delta | 1.12e-03 | 6.79e-04 | 4.66e-04 | 4.30e-04 |
| gamma | 4.25e-02 | 2.82e-02 | 1.75e-02 | 1.58e-02 |
| vega | 1.05e-03 | 6.49e-04 | 5.90e-04 | 6.27e-04 |

20,000 points of the test split, strike K = 1. Theta = -dC/dT. Generated by `scripts/pricing.py`.

How to read it:

- **Price.** The mean price error is about 2e-5 per unit of strike, i.e. 0.2 cents on a 100-strike option.
- **Short maturities.** All errors are largest at short maturity. There gamma is a narrow spike, peaking near 13 at
  the corner of the domain, and the network only ever saw prices.
- **Gamma.** The mean gamma error is about 2% of its typical size. The plot shows the network's gamma wiggling and
  dipping slightly below zero near the edges of the box: nothing forces the learned price to be convex, i.e.
  arbitrage-free.

**Speed, honestly.** On 100k options in one batch, the closed form takes about 0.17 µs per option, price and
Greeks included. The surrogate takes about 10 µs for the price and about 40 µs with all Greeks. The closed form
wins easily, even though my implementation calls `math.erfc` once per element in Python to avoid adding scipy.

A surrogate is not useful for Black-Scholes. This is a check that the machinery is exact, on a model where the
right answer is known. Surrogates pay off for models *without* a closed form, such as Heston or path-dependent
payoffs priced by Monte Carlo, where one price costs milliseconds and the network's single forward and backward
pass replaces thousands of simulations per Greek.

## Reproduce

Requires Python 3.10+.

```bash
pip install -r requirements.txt
```

The second command downloads the original MNIST IDX files into `data/` and checks their SHA-256 hashes:

```bash
python scripts/download_mnist.py
```

The third command trains the final model (about 47 min on an M1 Pro CPU) and then measures it on the test set:

```bash
python scripts/train.py && python scripts/evaluate.py --split test --force
```

`--force` is needed because `docs/test_result.json` already records the single official test evaluation. The
evaluate script refuses to run on the test set otherwise, so that it cannot be used repeatedly by accident. Running it with `--force` replaces that record in your copy.

Other commands:

```bash
python -m pytest
```

Run the MLP ablation (about 6 min):

```bash
python scripts/ablation.py
```

Train any configuration from `scripts/configs.py`:

```bash
python scripts/train.py --config cnn
```

Option-pricing surrogate (hyperparameter sweep about 17 min, training about 6 min). The test
command refuses to run twice without `--force`:

```bash
python scripts/pricing.py sweep
```

```bash
python scripts/pricing.py train
```

```bash
python scripts/pricing.py test --force
```

Rebuild the analysis plots. This needs `results/cnn_vgg.npz` and `results/test_predictions.npz`, written by the
train and evaluate commands above:

```bash
python scripts/analyze.py
```

All randomness comes from seeded NumPy generators. The train / validation split always uses seed 0. Re-running a
script on the same machine should give the same numbers; `tests/test_training.py` checks this on a small model. Different BLAS builds can change the last digits.

## Project layout

```
nn/          the library: layers, losses, optimisers, model, data, training loop, gradient check
quant/       Black-Scholes reference and the pricing surrogate (Greeks by reverse and forward mode)
scripts/     download, train, evaluate, ablation, analysis, and the named configurations
tests/       gradient checks, shapes, determinism, optimiser updates, save / load
docs/        every plot and table in this README, generated by the scripts
```

## What I learned

- **The gradient check needs the right step size.** My first BatchNorm check failed at 4e-6. The error grew as
  the finite-difference step shrank, which is the signature of floating-point rounding, not of a wrong
  derivative. Moving the step from 1e-6 to 1e-5 fixed it.
- **The fastest NumPy is the one with the right memory layout.** In `col2im` I accumulate the gradient
  channels-last, so every addition touches contiguous memory. That made `col2im` 2–2.5× faster and cut a CNN
  epoch from about 100 s to about 80 s, with no change to the maths.
- **Not every famous trick helps.**
  - Adam alone was *worse* than SGD with momentum until it got a learning-rate schedule.
  - Batch norm and weight decay added nothing measurable to the MLP: their differences are within one standard
    deviation across seeds.
  - Without augmentation the CNN memorised the training set (100% train accuracy, flat validation curve);
    random shifts prevented that. With one seed per CNN run, I do not rank the +0.14 and +0.09 gains: their
    gap is well within noise.
- **Be honest about noise.** Test accuracy (99.59%) came out higher than validation accuracy (99.46%). That is
  luck, not a sign of a better model. The standard error of an accuracy near 99.5% on 10,000 images is about
  0.07 points, so the 0.13-point gap is about 1.3 standard errors of the difference. I chose the model on
  validation and expected roughly that number on test.
- **Keep a rule for the test set.** Saving the test predictions once lets every later analysis plot reuse them
  instead of evaluating the model on the test set again.

## License

MIT, see [`LICENSE`](LICENSE).
