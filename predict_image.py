"""Classify a digit in an image file with weights saved by `number.py --save`.

Run with:  python predict_image.py digit.png --model digits_model.npz
The image is converted to 8x8 grayscale, the same shape the model trained on.
Background polarity is auto-detected; use --invert / --no-invert to override.
"""
import argparse

import numpy as np

from digits_mlp import forward, load_params
from image_prep import preprocess


def predict(path, model_path, invert: bool | None = None):
    """Return (digit, 10 probabilities, best training epoch) for one image."""
    params, best_epoch = load_params(model_path)
    prob = forward(preprocess(path, 8, invert), params)[1][0]
    return int(prob.argmax()), prob, best_epoch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", help="path to the digit image")
    parser.add_argument("--model", default="digits_model.npz",
                        help="weights saved by number.py --save")
    parser.add_argument("--invert", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="force inversion (or --no-invert to disable it)")
    args = parser.parse_args()

    digit, prob, best_epoch = predict(args.image, args.model, args.invert)
    top = np.argsort(prob)[::-1][:3]
    print("top predictions: " + ", ".join(f"{d} ({prob[d]:.1%})" for d in top))
    print(f"prediction: {digit} ({prob[digit]:.1%} confidence)")
    print(f"model saved at best epoch {best_epoch}")


if __name__ == "__main__":
    main()
