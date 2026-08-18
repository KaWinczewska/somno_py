import unittest

from somnopy_actigraphy.evaluation import RecordingScore
from somnopy_actigraphy.statistics import compare_all_scorers, compare_pair


def _score(
    participant: str,
    recording: str,
    scorer: str,
    mcc: float | None,
    *,
    dataset: str = "study",
    status: str = "ok",
) -> RecordingScore:
    return RecordingScore(
        dataset_id=dataset,
        participant_id=participant,
        recording_id=recording,
        scorer=scorer,
        status=status,
        samples=100,
        mcc=mcc,
        accuracy=0.8 if mcc is not None else None,
        balanced_accuracy=0.8 if mcc is not None else None,
        kappa=0.5 if mcc is not None else None,
        error=None if status == "ok" else "scoring failed",
    )


class ParticipantLevelComparisonTests(unittest.TestCase):
    def test_inference_settings_are_validated(self):
        scores = [
            _score("p1", "r1", "reference", 0.8),
            _score("p1", "r2", "comparator", 0.5),
            _score("p2", "r3", "reference", 0.7),
            _score("p2", "r4", "comparator", 0.4),
        ]
        with self.assertRaisesRegex(ValueError, "confidence"):
            compare_pair(scores, "reference", "comparator", confidence=True)
        with self.assertRaisesRegex(ValueError, "bootstrap samples"):
            compare_all_scorers(scores, ["reference", "comparator"], bootstrap_samples=True)
        with self.assertRaisesRegex(ValueError, "seed"):
            compare_all_scorers(scores, ["reference", "comparator"], seed=-1)

    def test_recordings_are_averaged_before_participants_are_paired(self):
        scores = [
            _score("p1", "night-1", "reference", 0.9),
            _score("p1", "night-2", "reference", 0.7),
            _score("p1", "night-1", "comparator", 0.4),
            _score("p1", "night-2", "comparator", 0.2),
            _score("p2", "night-3", "reference", 0.2),
            _score("p2", "night-3", "comparator", 0.4),
        ]

        result = compare_pair(
            scores,
            "reference",
            "comparator",
            bootstrap_samples=200,
            seed=7,
        )

        self.assertEqual(result.pairs, 2)
        self.assertAlmostEqual(result.reference_mean_mcc, 0.5)
        self.assertAlmostEqual(result.comparator_mean_mcc, 0.35)
        self.assertAlmostEqual(result.mean_difference, 0.15)
        self.assertAlmostEqual(result.median_difference, 0.15)

    def test_participant_ids_are_namespaced_by_dataset(self):
        scores = [
            _score("same-id", "night", "reference", 0.8, dataset="dataset-a"),
            _score("same-id", "night", "comparator", 0.3, dataset="dataset-a"),
            _score("same-id", "night", "reference", 0.2, dataset="dataset-b"),
            _score("same-id", "night", "comparator", 0.4, dataset="dataset-b"),
        ]

        result = compare_pair(scores, "reference", "comparator", bootstrap_samples=200)

        self.assertEqual(result.pairs, 2)
        self.assertAlmostEqual(result.mean_difference, 0.15)

    def test_only_participants_available_for_both_scorers_are_paired(self):
        scores = [
            _score("shared-1", "r1", "reference", 0.8),
            _score("shared-1", "r1", "comparator", 0.5),
            _score("shared-2", "r2", "reference", 0.7),
            _score("shared-2", "r2", "comparator", 0.6),
            _score("reference-only", "r5", "reference", 1.0),
            _score("comparator-only", "r6", "comparator", -1.0),
            _score("shared-1", "failed", "comparator", None, status="failed"),
        ]

        result = compare_pair(scores, "reference", "comparator", bootstrap_samples=200)

        self.assertEqual(result.pairs, 2)
        self.assertAlmostEqual(result.reference_mean_mcc, 0.75)
        self.assertAlmostEqual(result.comparator_mean_mcc, 0.55)
        self.assertAlmostEqual(result.mean_difference, 0.2)

    def test_each_pair_uses_the_same_valid_recordings(self):
        scores = [
            _score("p1", "night-1", "reference", 0.9),
            _score("p1", "night-2", "reference", -0.9),
            _score("p1", "night-1", "comparator", 0.9),
            _score("p2", "night-3", "reference", 0.5),
            _score("p2", "night-3", "comparator", 0.5),
        ]

        result = compare_pair(scores, "reference", "comparator", bootstrap_samples=200)

        self.assertEqual(result.pairs, 2)
        self.assertAlmostEqual(result.mean_difference, 0.0)

    def test_dataset_filter_is_applied_before_aggregation(self):
        scores = [
            _score("p1", "a1", "reference", 0.9, dataset="dataset-a"),
            _score("p1", "a1", "comparator", 0.5, dataset="dataset-a"),
            _score("p2", "a2", "reference", 0.7, dataset="dataset-a"),
            _score("p2", "a2", "comparator", 0.6, dataset="dataset-a"),
            _score("p1", "b1", "reference", -1.0, dataset="dataset-b"),
            _score("p1", "b1", "comparator", 1.0, dataset="dataset-b"),
        ]

        result = compare_pair(
            scores,
            "reference",
            "comparator",
            dataset_id="dataset-a",
            bootstrap_samples=200,
        )

        self.assertEqual(result.dataset_id, "dataset-a")
        self.assertEqual(result.scope, "dataset")
        self.assertEqual(result.pairs, 2)
        self.assertAlmostEqual(result.mean_difference, 0.25)

    def test_dataset_named_all_is_distinct_from_pooled_scope(self):
        scores = [
            _score("p1", "r1", "reference", 0.8, dataset="__all__"),
            _score("p1", "r1", "comparator", 0.5, dataset="__all__"),
            _score("p2", "r2", "reference", 0.7, dataset="__all__"),
            _score("p2", "r2", "comparator", 0.4, dataset="__all__"),
        ]

        pooled = compare_pair(scores, "reference", "comparator", bootstrap_samples=200)
        selected = compare_pair(
            scores,
            "reference",
            "comparator",
            dataset_id="__all__",
            bootstrap_samples=200,
        )

        self.assertEqual((pooled.scope, pooled.dataset_id), ("pooled", None))
        self.assertEqual((selected.scope, selected.dataset_id), ("dataset", "__all__"))

    def test_two_distinct_participants_are_required(self):
        scores = [
            _score("p1", "r1", "reference", 0.8),
            _score("p1", "r2", "reference", 0.6),
            _score("p1", "r1", "comparator", 0.5),
        ]

        with self.assertRaisesRegex(ValueError, "two paired participants"):
            compare_pair(scores, "reference", "comparator", bootstrap_samples=200)

        self.assertEqual(
            compare_all_scorers(
                scores,
                ["reference", "comparator"],
                bootstrap_samples=200,
            ),
            (),
        )

    def test_non_finite_valid_mcc_is_rejected(self):
        scores = [
            _score("p1", "r1", "reference", float("nan")),
            _score("p1", "r1", "comparator", 0.5),
            _score("p2", "r2", "reference", 0.7),
            _score("p2", "r2", "comparator", 0.4),
        ]

        with self.assertRaisesRegex(ValueError, "MCC values must be finite"):
            compare_pair(scores, "reference", "comparator", bootstrap_samples=200)

    def test_scorer_cannot_be_compared_with_itself(self):
        scores = [
            _score("p1", "r1", "reference", 0.8),
            _score("p2", "r2", "reference", 0.7),
        ]

        with self.assertRaisesRegex(ValueError, "must be different"):
            compare_pair(scores, "reference", "reference", bootstrap_samples=200)

    def test_equal_participant_means_have_neutral_inference(self):
        scores = [
            _score("p1", "r1", "reference", 0.8),
            _score("p1", "r1", "comparator", 0.7),
            _score("p1", "r2", "reference", 0.4),
            _score("p1", "r2", "comparator", 0.5),
            _score("p2", "r3", "reference", 0.3),
            _score("p2", "r3", "comparator", 0.3),
        ]

        result = compare_pair(scores, "reference", "comparator", bootstrap_samples=200)

        self.assertEqual(result.wilcoxon_statistic, 0.0)
        self.assertEqual(result.p_value, 1.0)
        self.assertAlmostEqual(result.mean_difference, 0.0)
        self.assertAlmostEqual(result.ci_low, 0.0)
        self.assertAlmostEqual(result.ci_high, 0.0)

    def test_holm_correction_is_retained_for_participant_comparisons(self):
        scores: list[RecordingScore] = []
        for index, values in enumerate(
            ((0.9, 0.6, 0.3), (0.8, 0.5, 0.2), (0.7, 0.4, 0.1), (0.6, 0.3, 0.0))
        ):
            for scorer, value in zip(("a", "b", "c"), values, strict=True):
                scores.append(_score(f"p{index}", f"r-{index}", scorer, value))

        comparisons = compare_all_scorers(
            scores,
            ["a", "b", "c"],
            bootstrap_samples=200,
        )

        self.assertEqual(len(comparisons), 3)
        self.assertTrue(all(comparison.p_value_holm is not None for comparison in comparisons))
        self.assertTrue(
            all(
                comparison.p_value_holm is not None
                and comparison.p_value_holm >= comparison.p_value
                for comparison in comparisons
            )
        )


if __name__ == "__main__":
    unittest.main()
