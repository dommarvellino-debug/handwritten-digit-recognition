"""Visualises number.py: training curve, per-class accuracy, and live predictions.

Run with:  py -3.14 visualize.py
Writes training_curve.png and predictions.png next to this file.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

# ---------- data: identical splits/seeds to number.py ----------
X, y = load_digits(return_X_y=True)
X = X / 16.0  # pixel values are 0..16
X_tr, X_test, y_tr, y_test = train_test_split(
    X, y, test_size=0.2, random_state=0, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(
    X_tr, y_tr, test_size=0.15, random_state=0, stratify=y_tr)
Y_train = np.eye(10)[y_train]

np.random.seed(0); lr = 0.5
W1, b1 = np.random.randn(64, 32) * 0.1, np.zeros(32)
W2, b2 = np.random.randn(32, 10) * 0.1, np.zeros(10)

def forward(X):
    h = np.maximum(0, X @ W1 + b1)
    z = h @ W2 + b2
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return h, e / e.sum(1, keepdims=True)

def loss_of(X, y):
    p = forward(X)[1]
    return -np.mean(np.log(p[np.arange(len(y)), y] + 1e-12))

# ---------- train, recording history ----------
max_epochs, patience = 1000, 30
best_val, best_params, wait = np.inf, None, 0
best_epoch = stop_epoch = 0
hist_train, hist_val = [], []

for epoch in range(1, max_epochs + 1):
    h, p = forward(X_train)
    d2 = (p - Y_train) / len(X_train)
    d1 = (d2 @ W2.T) * (h > 0)
    W2 -= lr * h.T @ d2; b2 -= lr * d2.sum(0)
    W1 -= lr * X_train.T @ d1; b1 -= lr * d1.sum(0)

    hist_train.append(loss_of(X_train, y_train))
    hist_val.append(loss_of(X_val, y_val))

    if hist_val[-1] < best_val - 1e-6:
        best_val, wait, best_epoch = hist_val[-1], 0, epoch
        best_params = [W1.copy(), b1.copy(), W2.copy(), b2.copy()]
    else:
        wait += 1
        if wait >= patience:
            stop_epoch = epoch
            break

W1, b1, W2, b2 = best_params  # best epoch, not the last one

prob_test = forward(X_test)[1]
pred_test = prob_test.argmax(1)
acc = (pred_test == y_test).mean()
print(f"best epoch {best_epoch} of {stop_epoch}, test accuracy {acc:.4f}")

# ---------- figure 1: learning curves + per-class accuracy ----------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

ax1.plot(hist_train, label="train loss", lw=1.6)
ax1.plot(hist_val, label="validation loss", lw=1.6)
ax1.axvline(best_epoch - 1, color="green", ls="--", lw=1.2,
            label=f"best val (epoch {best_epoch})")
ax1.axvline(stop_epoch - 1, color="red", ls=":", lw=1.2,
            label=f"early stop (epoch {stop_epoch})")
ax1.set_xlabel("epoch")
ax1.set_ylabel("cross-entropy loss")
ax1.set_title("Learning curves")
ax1.legend(frameon=False)
ax1.grid(alpha=0.3)

per_class = [(pred_test[y_test == d] == d).mean() for d in range(10)]
counts = [(y_test == d).sum() for d in range(10)]
ax2.bar(range(10), per_class, color="#4c72b0")
ax2.set_ylim(0, 1.05)
ax2.axhline(acc, color="black", ls="--", lw=1,
            label=f"overall {acc:.1%}")
ax2.set_xlabel("digit")
ax2.set_ylabel("recall")
ax2.set_title("Per-class test accuracy")
ax2.set_xticks(range(10))
for d in range(10):
    ax2.text(d, per_class[d] + 0.02, f"{per_class[d]:.0%}\nn={counts[d]}",
             ha="center", fontsize=7, va="bottom")
ax2.legend(frameon=False, loc="lower right")
fig.suptitle("number.py — 64-32-10 MLP on sklearn digits (8x8)", fontsize=12)
fig.tight_layout()
fig.savefig("training_curve.png", dpi=130)
plt.close(fig)

# ---------- figure 2: predictions on unseen test images ----------
rng = np.random.default_rng(3)
wrong = np.flatnonzero(pred_test != y_test)
right = np.flatnonzero(pred_test == y_test)
pick = np.concatenate([rng.choice(wrong, min(6, len(wrong)), replace=False),
                       rng.choice(right, 20 - min(6, len(wrong)), replace=False)])
rng.shuffle(pick)

fig, axes = plt.subplots(4, 5, figsize=(9, 8))
for ax, i in zip(axes.ravel(), pick):
    img = X_test[i].reshape(8, 8)
    ok = pred_test[i] == y_test[i]
    conf = prob_test[i, pred_test[i]]
    ax.imshow(img, cmap="gray_r", interpolation="nearest")
    ax.set_title(f"pred {pred_test[i]} ({conf:.0%})\ntrue {y_test[i]}",
                 fontsize=8, color="green" if ok else "red",
                 fontweight="bold" if not ok else "normal")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel("correct" if ok else "WRONG", fontsize=7,
                  color="green" if ok else "red")
    ax.xaxis.set_label_position("bottom")
n_err = len(wrong)
fig.suptitle(f"Unseen test images — {n_err} of {len(y_test)} wrong "
             f"({acc:.1%} accuracy); 6 errors placed first", fontsize=10)
fig.tight_layout()
fig.savefig("predictions.png", dpi=130)
plt.close(fig)
print("wrote training_curve.png and predictions.png")
