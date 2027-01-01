import unittest

import numpy as np

from validation.fast_ripples.evaluate_detectors import match
from validation.fast_ripples.synthetic_challenge import trial


class EventTests(unittest.TestCase):
    def test_multiple_and_background(self):
        h, c = match([1, 2], [True, False], [0.95, 1.01, 2, 3])
        self.assertEqual(h.tolist(), [True, True])
        self.assertEqual(c, {"tp": 1, "fp": 3, "fn": 0})

    def test_empty(self):
        self.assertEqual(match([1], [True], [])[1]["fn"], 1)

    def test_ambiguity(self):
        with self.assertRaises(ValueError):
            match([1, 1.09], [True, True], [1.045])

    def test_tolerance(self):
        self.assertEqual(match([1], [True], [1.03], 0.025)[1]["tp"], 0)
        self.assertEqual(match([1], [True], [1.03], 0.05)[1]["tp"], 1)

    def test_generator(self):
        x, r = trial(0, np.random.default_rng(84923))
        self.assertEqual(x.shape, (60 * 2048,))
        self.assertTrue(np.isfinite(x).all())
        self.assertEqual(len(r), 56)
        self.assertEqual(len({row[3] for row in r}), 8)
