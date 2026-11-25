"""Regression tests for the shared digits MLP (stdlib unittest, no pytest)."""
import unittest
from functools import lru_cache

import numpy as np

from digits_mlp import backward, forward, init_params, load_data, loss_of, train


@lru_cache(maxsize=1)
def default_run():
    return train(verbose=False)


class TestData(unittest.TestCase):
    def test_split_is_stratified_and_one_hot_only_uses_train_labels(self):
        data = load_data()
        self.assertEqual((len(data.X_train), len(data.X_val), len(data.X_test)),
                         (1221, 216, 360))
        self.assertEqual(data.X_train.shape[1], 64)
        self.assertEqual(data.Y_train.shape, (len(data.y_train), 10))
        np.testing.assert_array_equal(data.Y_train.argmax(1), data.y_train)
        for labels in (data.y_train, data.y_val, data.y_test):
            self.assertEqual(set(np.unique(labels)), set(range(10)))
        self.assertLessEqual(data.X_test.max(), 1.0)


class TestTraining(unittest.TestCase):
    def test_reported_test_accuracy(self):
        result = default_run()
        pred = forward(result.data.X_test, result.params)[1].argmax(1)
        acc = (pred == result.data.y_test).mean()
        self.assertGreaterEqual(acc, 0.95)
        self.assertLessEqual(result.best_epoch, result.stop_epoch)
        self.assertEqual(len(result.hist_train), result.stop_epoch)

    def test_training_is_deterministic(self):
        a, b = train(verbose=False), train(verbose=False)
        np.testing.assert_array_equal(a.hist_val, b.hist_val)
        for name in a.params:
            np.testing.assert_array_equal(a.params[name], b.params[name])


class TestGradients(unittest.TestCase):
    def test_analytic_gradients_match_central_differences(self):
        data = load_data()
        p = init_params(seed=7)
        X, Y, y = data.X_train[:8], data.Y_train[:8], data.y_train[:8]
        h, prob = forward(X, p)
        grads = backward(X, Y, h, prob, p)
        mask0 = h > 0
        eps = 1e-5

        for name, analytic in grads.items():
            numeric = np.zeros_like(analytic)
            valid = np.zeros(analytic.size, dtype=bool)
            for i in range(analytic.size):
                variants = []
                for sign in (+eps, -eps):
                    changed = p[name].copy()
                    changed.ravel()[i] += sign
                    variant = {**p, name: changed}
                    hidden, _ = forward(X, variant)
                    if not np.array_equal(mask0, hidden > 0):
                        break  # finite difference crosses a ReLU kink
                    variants.append(loss_of(X, y, variant))
                if len(variants) == 2:
                    numeric.ravel()[i] = (variants[0] - variants[1]) / (2 * eps)
                    valid[i] = True

            a, n = analytic.ravel()[valid], numeric.ravel()[valid]
            self.assertGreater(valid.sum(), analytic.size * 0.8)
            cosine = a @ n / (np.linalg.norm(a) * np.linalg.norm(n))
            self.assertGreater(cosine, 0.999999)
            self.assertLess(np.max(np.abs(a - n)), 1e-6)


if __name__ == "__main__":
    unittest.main()
