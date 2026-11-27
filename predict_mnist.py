"""Classify a user-supplied 28x28 digit image with the trained Keras model.

Run with:  python predict_mnist.py digit.png
Requires TensorFlow and the committed `mnist_model.keras` (see README.md).
"""
import argparse
from functools import lru_cache

import numpy as np
from tensorflow import keras

from image_prep import preprocess


@lru_cache(maxsize=4)
def load_model(model_path: str):
    return keras.models.load_model(model_path)


def predict(path, model_path: str = "mnist_model.keras",
            invert: bool | None = None):
    """Return (digit, 10 probabilities) for one image."""
    model = load_model(str(model_path))
    image = preprocess(path, 28, invert).reshape(1, 28, 28)
    prob = model.predict(image, verbose=0)[0]
    return int(prob.argmax()), prob


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", help="path to the digit image")
    parser.add_argument("--model", default="mnist_model.keras",
                        help="Keras model to use")
    parser.add_argument("--invert", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="force inversion (or --no-invert to disable it)")
    args = parser.parse_args()

    digit, prob = predict(args.image, args.model, args.invert)
    top = np.argsort(prob)[::-1][:3]
    print("top predictions: " + ", ".join(f"{d} ({prob[d]:.1%})" for d in top))
    print(f"prediction: {digit} ({prob[digit]:.1%} confidence)")


if __name__ == "__main__":
    main()
