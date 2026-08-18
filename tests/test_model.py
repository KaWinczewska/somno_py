import unittest

import numpy as np
from sklearn.metrics import matthews_corrcoef

from somnopy_actigraphy.model import SleepWakeClassifier, optimal_mcc_threshold


class ThresholdTests(unittest.TestCase):
    def test_exact_optimizer_matches_exhaustive_search(self):
        for seed in range(10):
            rng = np.random.default_rng(seed)
            values = np.round(rng.normal(size=500), 1)
            labels = rng.integers(0, 2, size=500)
            threshold = optimal_mcc_threshold(values, labels)
            exact_score = matthews_corrcoef(labels, values >= threshold)
            candidates = np.r_[np.nextafter(values.max(), np.inf), np.unique(values)]
            exhaustive_score = max(
                matthews_corrcoef(labels, values >= candidate) for candidate in candidates
            )
            self.assertAlmostEqual(exact_score, exhaustive_score)

    def test_tie_breaking_prefers_highest_threshold(self):
        values = np.array([4.0, 3.0, 2.0, 1.0])
        labels = np.array([1, 0, 1, 0])
        candidates = np.r_[np.nextafter(values.max(), np.inf), np.unique(values)]
        candidate_scores = np.array(
            [matthews_corrcoef(labels, values >= candidate) for candidate in candidates]
        )
        expected = candidates[candidate_scores == candidate_scores.max()].max()
        self.assertEqual(optimal_mcc_threshold(values, labels), expected)

    def test_optimizer_requires_both_classes(self):
        with self.assertRaisesRegex(ValueError, "both classes"):
            optimal_mcc_threshold(np.arange(100), np.zeros(100))

    def test_optimizer_does_not_truncate_fractional_labels(self):
        with self.assertRaisesRegex(ValueError, "only 0 and 1"):
            optimal_mcc_threshold(np.arange(100), np.tile([0.1, 0.9], 50))

    def test_large_input_does_not_overflow_confusion_counts(self):
        values = np.arange(100_000, dtype=float)
        labels = np.tile([0, 1], 50_000)
        threshold = optimal_mcc_threshold(values, labels)
        self.assertTrue(np.isfinite(threshold))


class ClassifierTests(unittest.TestCase):
    def test_filter_coefficients_are_cached(self):
        model = SleepWakeClassifier(1 / 30, 1 / 300, 4, 0.5)
        exposed = model.sos
        baseline = model.transform(np.ones(100))
        exposed.setflags(write=True)
        exposed[0, 0] = 1_000
        np.testing.assert_array_equal(model.transform(np.ones(100)), baseline)
        self.assertFalse(model.sos.flags.writeable)

    def test_transform_rejects_short_sequences(self):
        model = SleepWakeClassifier(1 / 30, 1 / 300, 4, 0.5)
        with self.assertRaisesRegex(ValueError, "too short"):
            model.transform(np.ones(3))

    def test_invalid_filter_configuration_has_a_specific_error(self):
        with self.assertRaisesRegex(ValueError, "Nyquist"):
            SleepWakeClassifier(1 / 30, 1.0, 4, 0.5)

    def test_filter_preserves_dc_and_attenuates_high_frequency(self):
        model = SleepWakeClassifier(
            sample_rate_hz=1.0, cutoff_hz=0.1, filter_order=4, threshold=0.5
        )
        dc = model.transform(np.ones(1_000))
        np.testing.assert_allclose(dc, 1.0, atol=1e-10)
        time = np.arange(2_000)
        high_frequency = np.sin(2 * np.pi * 0.3 * time)
        filtered = model.transform(high_frequency)
        self.assertLess(np.sqrt(np.mean(filtered[100:-100] ** 2)), 0.01)


if __name__ == "__main__":
    unittest.main()
