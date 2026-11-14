# Handwritten Digit Recognition — two small neural networks

Two independent implementations of digit recognition, written to compare a
high-level framework against hand-written backpropagation.

| File | Approach | Dataset | Verified test accuracy |
|---|---|---|---|
| `number.py` | NumPy MLP, hand-written backprop, no framework | sklearn `load_digits` (8×8, 1797 samples) | **96.7%** |
| `neuralNetwork.py` | Keras `Sequential` | MNIST (28×28, 70000 samples) | not run here — see [Status](#status) |
| `visualize.py` | Same model as `number.py`, plus plots | sklearn `load_digits` | 96.7% (same weights) |

The two files are **not** a fair head-to-head: different datasets, different
input sizes, different frameworks. Treat them as two studies, not a race.

## Results

`number.py`, full-batch gradient descent, `lr = 0.5`, early stopping on a
validation split:

```
epoch   50: train 0.36721  val 0.41877
epoch  100: train 0.17700  val 0.24379
epoch  200: train 0.09242  val 0.18421
epoch  300: train 0.06332  val 0.17254
epoch  400: train 0.04769  val 0.17064
early stop at epoch 403: no val improvement for 30 epochs
best val loss:  0.17056
train accuracy: 0.995085995085995
test accuracy:  0.9666666666666667
```

Splits are 68% train / 12% validation / 20% test, stratified at both stages.
Test data is touched only for the final measurement.

![learning curves](training_curve.png)

![predictions](predictions.png)

## Usage

```bash
pip install -r requirements.txt

python number.py        # train + report accuracy
python visualize.py     # writes training_curve.png and predictions.png
python neuralNetwork.py # Keras version (needs TensorFlow)
```

On this machine the bare `python` (3.10.6) has no third-party packages; the
scripts were run with `py -3.14`, which has numpy 2.5.3, scikit-learn 1.9.1 and
matplotlib 3.11.2.

## What was verified

- **Gradients are correct.** Analytic gradients in `number.py` were compared
  against central finite differences across all four parameter arrays (2410
  entries): cosine similarity `1.0000000000`, max error ~1e-10. Perturbations
  crossing a ReLU kink were excluded, since finite differences are undefined
  there.
- **The `d1` / `W2` ordering matters.** `d1` is computed from `W2` *before*
  `W2` is updated in the same step. Swapping those lines silently breaks the
  gradient.
- **Stable across seeds.** 8 seeds give 96.1%–96.9%, mean 96.5%, std 0.28%.
- **Deterministic.** Two consecutive runs of `number.py` produce identical
  output.
- **No test leakage.** Scaling uses a constant (16), the split happens before
  one-hot encoding, and `Y_train` is built from training labels only.

## Observations

- **300 epochs is not converged.** The original fixed loop stopped while the
  loss was still falling; validation peaks near epoch 400. Early stopping now
  picks the stopping point instead of guessing it.
- **Errors are often confident, not uncertain.** On the test set the model
  reads a 6 as 1 at 100% confidence, an 8 as 1 at 96%, a 0 as 4 at 92%. On 8×8
  images an 8 and a 1 can be a couple of pixels apart, and a dense MLP sees
  neighboring pixels as unrelated features — no spatial structure to exploit.
- **Digit 8 is the weakest class**, appearing in half of all errors and in most
  of the lowest-confidence correct reads.

## Status

`neuralNetwork.py` has had five bugs fixed (`keras.datasets` typo,
`keras.Sequential` casing, a comma where a dot belongs, `epoch=` vs `epochs=`,
and a `predict(...).round()[3]` expression replaced with `argmax`), and its
syntax compiles. It has **not** been executed: TensorFlow is not installed on
any interpreter here, so its accuracy is unknown and deliberately not claimed.

## Possible next steps

- Run `neuralNetwork.py` and record its actual MNIST accuracy.
- Add mini-batch SGD and a learning-rate schedule to `number.py`.
- Replace the dense net with a small CNN on 28×28 MNIST — the resolution, not
  the optimizer, is what limits accuracy on 8×8 digits.
