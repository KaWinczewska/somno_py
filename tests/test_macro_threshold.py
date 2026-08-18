import unittest

import numpy as np
from sklearn.metrics import matthews_corrcoef

from somnopy_actigraphy.dataset import ActigraphyDataset
from somnopy_actigraphy.filters import FilterFamily
from somnopy_actigraphy.model import (
    SleepWakeClassifier,
    optimal_macro_mcc_threshold,
    optimal_mcc_threshold,
)
from somnopy_actigraphy.optimization import OptimizationConfig, optimize_iir_filter
from somnopy_actigraphy.scoring import RawThresholdScorer


def _mean_mcc(values: list[np.ndarray], labels: list[np.ndarray], threshold: float) -> float:
    return float(
        np.mean(
            [
                matthews_corrcoef(target, scores >= threshold)
                for scores, target in zip(values, labels, strict=True)
            ]
        )
    )


class MacroThresholdTests(unittest.TestCase):
    def test_exact_optimizer_matches_exhaustive_search(self):
        for seed in range(12):
            rng = np.random.default_rng(seed)
            values = [np.round(rng.normal(size=size), 1) for size in (13, 17, 23)]
            labels = [rng.integers(0, 2, size=size) for size in (13, 17, 23)]
            for target in labels:
                target[:2] = (0, 1)

            combined = np.concatenate(values)
            candidates = np.r_[np.nextafter(combined.max(), np.inf), np.unique(combined)[::-1]]
            exhaustive_scores = np.asarray(
                [_mean_mcc(values, labels, threshold) for threshold in candidates]
            )
            expected = float(candidates[int(np.argmax(exhaustive_scores))])
            actual = optimal_macro_mcc_threshold(values, labels)

            self.assertEqual(actual, expected)
            self.assertAlmostEqual(
                _mean_mcc(values, labels, actual),
                float(exhaustive_scores.max()),
            )

    def test_macro_objective_does_not_give_longer_recordings_more_weight(self):
        values = [
            np.asarray([8.0, 6.0, 4.0, 2.0]),
            np.asarray([15.0, 13.0, 11.0, 9.0, 7.0, 5.0, 3.0, 1.0]),
        ]
        labels = [
            np.asarray([0, 0, 1, 0]),
            np.asarray([0, 1, 1, 0, 0, 1, 0, 0]),
        ]

        pooled = optimal_mcc_threshold(np.concatenate(values), np.concatenate(labels))
        macro = optimal_macro_mcc_threshold(values, labels)

        self.assertEqual(pooled, 11.0)
        self.assertEqual(macro, 4.0)
        self.assertGreater(_mean_mcc(values, labels, macro), _mean_mcc(values, labels, pooled))

    def test_numerically_equal_scores_prefer_the_higher_threshold(self):
        values = [np.asarray([2, -1, -4, 2, 3, -4, -2, 2, -3], dtype=float)]
        labels = [np.asarray([0, 1, 1, 1, 1, 1, 1, 1, 0])]

        threshold = optimal_macro_mcc_threshold(values, labels)

        self.assertEqual(threshold, 3.0)
        self.assertAlmostEqual(_mean_mcc(values, labels, 3.0), _mean_mcc(values, labels, -2.0))

    def test_raw_scorer_uses_the_macro_objective(self):
        first_values = np.tile([8.0, 6.0, 4.0, 2.0], 25)
        first_labels = np.tile([0, 0, 1, 0], 25)
        second_values = np.tile([15.0, 13.0, 11.0, 9.0, 7.0, 5.0, 3.0, 1.0], 25)
        second_labels = np.tile([0, 1, 1, 0, 0, 1, 0, 0], 25)
        recordings = [
            ActigraphyDataset(first_values, first_labels, "first", "participant-one"),
            ActigraphyDataset(second_values, second_labels, "second", "participant-two"),
        ]

        scorer = RawThresholdScorer.fit(recordings)

        self.assertEqual(scorer.threshold, 4.0)

    def test_input_sequences_are_validated(self):
        with self.assertRaisesRegex(ValueError, "non-empty and match"):
            optimal_macro_mcc_threshold([], [])
        with self.assertRaisesRegex(ValueError, "non-empty and match"):
            optimal_macro_mcc_threshold([np.arange(3.0)], [])
        with self.assertRaisesRegex(ValueError, "must match"):
            optimal_macro_mcc_threshold([np.arange(3.0)], [np.asarray([0, 1])])
        with self.assertRaisesRegex(ValueError, "only 0 and 1"):
            optimal_macro_mcc_threshold([np.arange(3.0)], [np.asarray([0.0, 0.5, 1.0])])
        with self.assertRaisesRegex(ValueError, "both classes"):
            optimal_macro_mcc_threshold([np.arange(3.0)], [np.zeros(3)])


class ConfigurationValidationTests(unittest.TestCase):
    def test_optimization_integer_settings_reject_bool_float_and_invalid_range(self):
        invalid_settings = [
            ("restarts", {"restarts": True}),
            ("restarts", {"restarts": 1.0}),
            ("restarts", {"restarts": 0}),
            ("max_iterations", {"max_iterations": False}),
            ("max_iterations", {"max_iterations": 2.5}),
            ("jobs", {"jobs": True}),
            ("jobs", {"jobs": 0}),
            ("seed", {"seed": True}),
            ("seed", {"seed": 1.0}),
            ("seed", {"seed": -1}),
        ]
        for name, arguments in invalid_settings:
            with self.subTest(name=name, arguments=arguments):
                with self.assertRaisesRegex(ValueError, name):
                    OptimizationConfig(**arguments)

    def test_optimization_family_must_be_an_enum_member(self):
        with self.assertRaisesRegex(ValueError, "family"):
            OptimizationConfig(family="ellip")  # type: ignore[arg-type]
        self.assertEqual(
            OptimizationConfig(family=FilterFamily.ELLIPTIC).family, FilterFamily.ELLIPTIC
        )

    def test_optimizer_rejects_invalid_sample_rate_before_division(self):
        for sample_rate in (0.0, -1.0, float("nan"), float("inf"), True):
            with self.subTest(sample_rate=sample_rate):
                with self.assertRaisesRegex(ValueError, "sample_rate_hz"):
                    optimize_iir_filter([], sample_rate)

    def test_classifier_filter_order_does_not_accept_bool(self):
        with self.assertRaisesRegex(ValueError, "filter_order"):
            SleepWakeClassifier(1.0, 0.1, True, 0.5)


if __name__ == "__main__":
    unittest.main()
