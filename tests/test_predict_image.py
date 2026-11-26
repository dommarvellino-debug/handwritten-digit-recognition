"""End-to-end checks for saved weights and user-image inference."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from digits_mlp import PARAM_NAMES, load_params, save_params, train
from predict_image import predict, preprocess


class TestImageInference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.result = train(verbose=False)
        cls.model = cls.dir / "model.npz"
        save_params(cls.model, cls.result.params, cls.result.best_epoch)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def make_image(self, index: int, invert: bool = False) -> Path:
        """Render a test digit as an 8-bit 32x32 PNG (4x4 block per pixel)."""
        pixels = (self.result.data.X_test[index].reshape(8, 8) * 255).round().astype(np.uint8)
        image = Image.fromarray(pixels).resize((32, 32), Image.Resampling.NEAREST)
        if invert:
            image = ImageOps.invert(image)
        path = self.dir / f"digit_{index}_{int(invert)}.png"
        image.save(path)
        return path

    def test_saved_weights_round_trip(self):
        params, best_epoch = load_params(self.model)
        self.assertEqual(best_epoch, self.result.best_epoch)
        for name in PARAM_NAMES:
            np.testing.assert_array_equal(params[name], self.result.params[name])

    def test_predicts_upscaled_sklearn_digits(self):
        correct = 0
        for i in range(50):
            digit, _, _ = predict(self.make_image(i), self.model, invert=False)
            correct += digit == int(self.result.data.y_test[i])
        self.assertGreaterEqual(correct, 45, f"only {correct}/50 round-tripped")

    def test_auto_inverts_dark_ink_on_light_background(self):
        dark_bg = self.make_image(0)
        light_bg = self.make_image(0, invert=True)
        np.testing.assert_allclose(preprocess(light_bg), preprocess(dark_bg),
                                   atol=1 / 255)
        self.assertEqual(predict(light_bg, self.model)[0],
                         predict(dark_bg, self.model)[0])


if __name__ == "__main__":
    unittest.main()
