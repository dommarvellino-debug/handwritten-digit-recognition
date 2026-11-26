"""Shared data, MLP, and training loop for the sklearn digits experiment.

`number.py` (accuracy report) and `visualize.py` (plots) both use this module,
so the model has one implementation to keep correct. The maths and seeds are
unchanged from the original scripts.
"""
from dataclasses import dataclass

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

LR = 0.5
MAX_EPOCHS = 1000
PATIENCE = 30
SEED = 0

PARAM_NAMES = ("W1", "b1", "W2", "b2")
MODEL_FORMAT = 1


@dataclass
class DigitsData:
    X_train: np.ndarray
    y_train: np.ndarray
    Y_train: np.ndarray  # one-hot training labels only
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray


@dataclass
class TrainResult:
    params: dict[str, np.ndarray]
    hist_train: list[float]
    hist_val: list[float]
    best_epoch: int
    stop_epoch: int
    best_val_loss: float
    data: DigitsData


def load_data() -> DigitsData:
    """Stratified 68% train / 12% validation / 20% test split."""
    X, y = load_digits(return_X_y=True)
    X = X / 16.0  # pixel values are 0..16
    X_tr, X_test, y_tr, y_test = train_test_split(
        X, y, test_size=0.2, random_state=0, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tr, y_tr, test_size=0.15, random_state=0, stratify=y_tr)
    return DigitsData(X_train, y_train, np.eye(10)[y_train],
                      X_val, y_val, X_test, y_test)


def init_params(seed: int = SEED) -> dict[str, np.ndarray]:
    # Deliberately uses the global RNG to reproduce the original weights.
    np.random.seed(seed)
    return {
        "W1": np.random.randn(64, 32) * 0.1,
        "b1": np.zeros(32),
        "W2": np.random.randn(32, 10) * 0.1,
        "b2": np.zeros(10),
    }


def forward(X: np.ndarray, p: dict[str, np.ndarray]):
    h = np.maximum(0, X @ p["W1"] + p["b1"])
    z = h @ p["W2"] + p["b2"]
    z -= z.max(1, keepdims=True)  # keeps exp() from overflowing
    e = np.exp(z)
    return h, e / e.sum(1, keepdims=True)


def loss_of(X: np.ndarray, y: np.ndarray, p: dict[str, np.ndarray]) -> float:
    prob = forward(X, p)[1]
    return float(-np.mean(np.log(prob[np.arange(len(y)), y] + 1e-12)))


def accuracy(X: np.ndarray, y: np.ndarray, p: dict[str, np.ndarray]) -> float:
    return float((forward(X, p)[1].argmax(1) == y).mean())


def backward(X, Y, h, prob, p: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Analytic gradients for one full batch; call before updating W2."""
    d2 = (prob - Y) / len(X)
    d1 = (d2 @ p["W2"].T) * (h > 0)  # uses pre-update W2, as it must
    return {
        "W1": X.T @ d1,
        "b1": d1.sum(0),
        "W2": h.T @ d2,
        "b2": d2.sum(0),
    }


def train(lr: float = LR, max_epochs: int = MAX_EPOCHS,
          patience: int = PATIENCE, seed: int = SEED,
          verbose: bool = True) -> TrainResult:
    """Full-batch gradient descent with early stopping on validation loss."""
    data = load_data()
    p = init_params(seed)
    hist_train: list[float] = []
    hist_val: list[float] = []
    best_val, best_params, wait = np.inf, None, 0
    best_epoch = stop_epoch = 0

    for epoch in range(1, max_epochs + 1):
        h, prob = forward(data.X_train, p)
        grad = backward(data.X_train, data.Y_train, h, prob, p)
        for name in ("W1", "b1", "W2", "b2"):
            p[name] -= lr * grad[name]

        train_loss = loss_of(data.X_train, data.y_train, p)
        val_loss = loss_of(data.X_val, data.y_val, p)
        hist_train.append(train_loss)
        hist_val.append(val_loss)

        if val_loss < best_val - 1e-6:
            best_val, wait, best_epoch = val_loss, 0, epoch
            best_params = {name: value.copy() for name, value in p.items()}
        else:
            wait += 1
            if wait >= patience:
                stop_epoch = epoch
                if verbose:
                    print(f"early stop at epoch {epoch}: "
                          f"no val improvement for {patience} epochs")
                break
        if verbose and epoch % 50 == 0:
            print(f"epoch {epoch:4d}: train {train_loss:.5f}  val {val_loss:.5f}")

    if stop_epoch == 0:  # no early stop: ran all epochs
        stop_epoch = max_epochs
    p = best_params  # keep the best epoch, not the last one

    if verbose:
        print(f"best val loss:  {best_val:.5f}")
        print(f"train accuracy: {accuracy(data.X_train, data.y_train, p)}")
        print(f"test accuracy:  {accuracy(data.X_test, data.y_test, p)}")

    return TrainResult(p, hist_train, hist_val, best_epoch,
                       stop_epoch, best_val, data)


def save_params(path, p: dict[str, np.ndarray], best_epoch: int = 0) -> None:
    """Save the trained weights so they can be reused without retraining."""
    np.savez_compressed(
        path,
        **{name: p[name] for name in PARAM_NAMES},
        format=np.array(MODEL_FORMAT),
        best_epoch=np.array(best_epoch, dtype=np.int64),
    )


def load_params(path) -> tuple[dict[str, np.ndarray], int]:
    """Load weights saved by `save_params`; reject unknown formats."""
    with np.load(path, allow_pickle=False) as saved:
        if int(saved["format"]) != MODEL_FORMAT:
            raise ValueError(f"unsupported model format in {path}")
        missing = [name for name in PARAM_NAMES if name not in saved.files]
        if missing:
            raise ValueError(f"missing parameters in {path}: {', '.join(missing)}")
        p = {name: saved[name].copy() for name in PARAM_NAMES}
        return p, int(saved["best_epoch"])
