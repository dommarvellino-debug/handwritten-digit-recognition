"""Shared preprocessing for classifying user-supplied digit images.

Converts an image to grayscale ink-positive pixels of the size the model was
trained on: 8x8 for `predict_image.py`, 28x28 for `predict_mnist.py`.
"""
import numpy as np
from PIL import Image, ImageOps


def preprocess(path, size: int = 8, invert: bool | None = None) -> np.ndarray:
    """Return one row of `size * size` pixels scaled to 0..1.

    Dark ink on a light background is detected from the border and flipped, so
    the result matches the white-on-black digits in both training datasets.
    """
    with Image.open(path) as image:
        gray = ImageOps.grayscale(image)
        if invert is None:
            arr = np.asarray(gray, dtype=np.float64)
            edge = max(1, min(arr.shape) // 8)
            border = np.concatenate((arr[:edge].ravel(), arr[-edge:].ravel(),
                                     arr[:, :edge].ravel(), arr[:, -edge:].ravel()))
            invert = border.mean() > arr.mean()
        if invert:
            gray = ImageOps.invert(gray)
        small = gray.resize((size, size), Image.Resampling.BOX)  # block average
        pixels = np.asarray(small, dtype=np.float64).ravel()

    if pixels.max() < 1:
        raise ValueError(f"image appears blank after background correction: {path}")
    return (pixels / 255.0).reshape(1, -1)
