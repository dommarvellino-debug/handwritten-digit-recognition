"""Visualise digits_mlp.py: learning curves, per-class accuracy, predictions.

Run with:  python visualize.py
Writes training_curve.png and predictions.png next to this file (or to
--output-dir).
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from digits_mlp import accuracy, forward, train


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(__file__).resolve().parent,
                        help="where to write the PNG files")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    result = train(verbose=False)
    p, data = result.params, result.data
    prob_test = forward(data.X_test, p)[1]
    pred_test = prob_test.argmax(1)
    acc = accuracy(data.X_test, data.y_test, p)
    print(f"best epoch {result.best_epoch} of {result.stop_epoch}, "
          f"test accuracy {acc:.4f}")

    # ---------- figure 1: learning curves + per-class accuracy ----------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    ax1.plot(result.hist_train, label="train loss", lw=1.6)
    ax1.plot(result.hist_val, label="validation loss", lw=1.6)
    ax1.axvline(result.best_epoch - 1, color="green", ls="--", lw=1.2,
                label=f"best val (epoch {result.best_epoch})")
    ax1.axvline(result.stop_epoch - 1, color="red", ls=":", lw=1.2,
                label=f"early stop (epoch {result.stop_epoch})")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("cross-entropy loss")
    ax1.set_title("Learning curves")
    ax1.legend(frameon=False)
    ax1.grid(alpha=0.3)

    per_class = [(pred_test[data.y_test == d] == d).mean() for d in range(10)]
    counts = [(data.y_test == d).sum() for d in range(10)]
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
    fig.savefig(args.output_dir / "training_curve.png", dpi=130)
    plt.close(fig)

    # ---------- figure 2: predictions on unseen test images ----------
    rng = np.random.default_rng(3)
    wrong = np.flatnonzero(pred_test != data.y_test)
    right = np.flatnonzero(pred_test == data.y_test)
    pick = np.concatenate([rng.choice(wrong, min(6, len(wrong)), replace=False),
                           rng.choice(right, 20 - min(6, len(wrong)), replace=False)])
    rng.shuffle(pick)

    fig, axes = plt.subplots(4, 5, figsize=(9, 8))
    for ax, i in zip(axes.ravel(), pick):
        img = data.X_test[i].reshape(8, 8)
        ok = pred_test[i] == data.y_test[i]
        conf = prob_test[i, pred_test[i]]
        ax.imshow(img, cmap="gray_r", interpolation="nearest")
        ax.set_title(f"pred {pred_test[i]} ({conf:.0%})\ntrue {data.y_test[i]}",
                     fontsize=8, color="green" if ok else "red",
                     fontweight="bold" if not ok else "normal")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlabel("correct" if ok else "WRONG", fontsize=7,
                      color="green" if ok else "red")
        ax.xaxis.set_label_position("bottom")
    fig.suptitle(f"Unseen test images — {len(wrong)} of {len(data.y_test)} wrong "
                 f"({acc:.1%} accuracy); 6 errors placed first", fontsize=10)
    fig.tight_layout()
    fig.savefig(args.output_dir / "predictions.png", dpi=130)
    plt.close(fig)
    print("wrote training_curve.png and predictions.png")


if __name__ == "__main__":
    main()
