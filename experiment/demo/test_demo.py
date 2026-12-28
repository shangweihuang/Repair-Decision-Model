"""Tests for the bundled model and standard-library scorer."""

import math
import unittest

from predict import SYNTHETIC_MODEL, examples, load_model, score


class DemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = load_model(SYNTHETIC_MODEL)

    def test_examples_are_separate_and_replayable(self):
        training = {row["observation"] for row in examples("train")}
        demo = examples("demo")
        self.assertEqual(len(demo), 2)
        for row in demo:
            self.assertNotIn(row["observation"], training)
            prediction = int(score(self.model, row["observation"]) >= self.model["threshold"])
            self.assertEqual(prediction, int(row["label"]))

    def test_empty_and_unknown_inputs(self):
        for text in ("", "  ", "☃☃☃"):
            with self.assertRaises(ValueError):
                score(self.model, text)

    def test_normalization_and_repetition(self):
        model = {"features": {"aa": [1.0, 0.6], "aaa": [2.0, -0.5]}, "intercept": 0.4}
        term = 1 + math.log(2)
        logit = 0.4 + (0.6 * term - 1) / math.sqrt(term**2 + 4)
        self.assertAlmostEqual(score(model, "AAA"), 1 / (1 + math.exp(-logit)))

    def test_whitespace(self):
        self.assertAlmostEqual(score(self.model, "link  restored"),
                               score(self.model, "LINK restored"))


if __name__ == "__main__":
    unittest.main()
