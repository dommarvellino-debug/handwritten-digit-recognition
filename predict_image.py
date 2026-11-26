"""Classify a digit in an image file with weights saved by `number.py --save`.

Run with:  python predict_image.py digit.png --model digits_model.npz
The image is converted to 8x8 grayscale, the same shape the model trained on.
Background polarity is auto-detected; use --invert / --no-invert to override.
"""
import argparse

import numpy as np
from PIL import Image, ImageOps

from digits_mlp import forward, load_params


def preprocess(path, invert: bool | None = None) -> np.ndarray:
    """Return one 64-pixel row scaled to 0..1, as in `digits_mlp.load_data`."""
    with Image.open(path) as image:
        gray = ImageOps.grayscale(image)
        if invert is None:
            # Assume the border is background: bright border means dark ink,
            # which must be flipped so ink is positive like sklearn digits.
            arr = np.asarray(gray, dtype=np.float64)
            edge = max(1, min(arr.shape) // 8)
            border = np.concatenate((arr[:edge].ravel(), arr[-edge:].ravel(),
                                     arr[:, :edge].ravel(), arr[:, -edge:].ravel()))
            invert = border.mean() > arr.mean()
        if invert:
            gray = ImageOps.invert(gray)
        small = gray.resize((8, 8), Image.Resampling.BOX)  # block average
        pixels = np.asarray(small, dtype=np.float64).ravel()

    if pixels.max() < 1:
        raise ValueError(f"image appears blank after background correction: {path}")
    return (pixels / 255.0).reshape(1, 64)


def predict(path, model_path, invert: bool | None = None):
    """Return (digit, 10 probabilities, best training epoch) for one image."""
    params, best_epoch = load_params(model_path)
    prob = forward(preprocess(path, invert), params)[1][0]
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
