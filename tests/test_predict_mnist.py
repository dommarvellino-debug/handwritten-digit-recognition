"""MNIST inference checks. Run with the Keras venv; skipped otherwise."""
import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from image_prep import preprocess

TF_AVAILABLE = importlib.util.find_spec("tensorflow") is not None
MODEL = Path(__file__).resolve().parents[1] / "mnist_model.keras"


@unittest.skipUnless(TF_AVAILABLE and MODEL.exists(),
                     "TensorFlow or mnist_model.keras is unavailable")
class TestMnistInference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tensorflow import keras
        (_, _), (cls.x_test, cls.y_test) = keras.datasets.mnist.load_data()
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def make_image(self, index: int, invert: bool = False) -> Path:
        image = Image.fromarray(self.x_test[index])
        if invert:
            image = ImageOps.invert(image)
        path = self.dir / f"mnist_{index}_{int(invert)}.png"
        image.save(path)
        return path

    def test_saved_model_accuracy(self):
        from predict_mnist import predict
        correct = sum(predict(self.make_image(i), MODEL, invert=False)[0]
                      == int(self.y_test[i]) for i in range(20))
        self.assertGreaterEqual(correct, 18, f"only {correct}/20 correct")

    def test_auto_inverts_dark_ink_on_light_background(self):
        from predict_mnist import predict
        dark_bg = self.make_image(0)
        light_bg = self.make_image(0, invert=True)
        np.testing.assert_allclose(preprocess(light_bg, 28),
                                   preprocess(dark_bg, 28), atol=1 / 255)
        self.assertEqual(predict(light_bg, MODEL)[0], predict(dark_bg, MODEL)[0])


if __name__ == "__main__":
    unittest.main()
