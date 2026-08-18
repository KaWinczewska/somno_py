import tempfile
import unittest
from pathlib import Path

import numpy as np

from somnopy_actigraphy.dataset import ActigraphyDataset, generate_demo_dataset
from somnopy_actigraphy.evaluation import RecordingScore, benchmark_scorers
from somnopy_actigraphy.scoring import MajorityScorer, PrecomputedScorer, RawThresholdScorer
from somnopy_actigraphy.statistics import compare_all_scorers, compare_pair


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.training = [generate_demo_dataset(200, seed) for seed in (1, 2)]
        self.test = [generate_demo_dataset(200, seed) for seed in (3, 4, 5)]
        self.scorers = [
            MajorityScorer.fit(self.training),
            RawThresholdScorer.fit(self.training),
        ]

    def test_parallel_and_sequential_results_match(self):
        sequential = benchmark_scorers(self.test, self.scorers, jobs=1)
        parallel = benchmark_scorers(self.test, self.scorers, jobs=2)
        self.assertEqual(sequential, parallel)
        self.assertEqual(len(sequential.scores), 6)
        self.assertEqual(len(sequential.summaries), 4)

    def test_missing_precomputed_prediction_is_visible_as_failure(self):
        scorer = PrecomputedScorer("external", {})
        result = benchmark_scorers(self.test, [scorer])
        self.assertTrue(all(row.status == "failed" for row in result.scores))
        self.assertEqual(result.summaries[-1].failed_recordings, 3)

    def test_precomputed_csv_requires_contiguous_epochs(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "predictions.csv"
            path.write_text(
                "dataset_id,recording_id,epoch,prediction\nsynthetic,r1,1,0\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "contiguous"):
                PrecomputedScorer.from_csv("external", path)

    def test_precomputed_csv_rejects_a_truncated_row(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "predictions.csv"
            path.write_text(
                "dataset_id,recording_id,epoch,prediction\nsynthetic,r1,0\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "invalid prediction row"):
                PrecomputedScorer.from_csv("external", path)

    def test_one_class_recording_is_an_explicit_failure(self):
        recording = ActigraphyDataset(
            np.ones(120), np.zeros(120), "one-class", "participant", "study"
        )
        result = benchmark_scorers([recording], self.scorers[:1])
        self.assertEqual(result.scores[0].status, "failed")
        self.assertIn("both sleep and wake", result.scores[0].error or "")

    def test_scorer_names_must_be_unique(self):
        duplicate = MajorityScorer.fit(self.training, name=self.scorers[0].name)
        with self.assertRaisesRegex(ValueError, "must be unique"):
            benchmark_scorers(self.test, [self.scorers[0], duplicate])

    def test_recording_identities_must_be_unique(self):
        with self.assertRaisesRegex(ValueError, "recording identifiers must be unique"):
            benchmark_scorers([self.test[0], self.test[0]], self.scorers)


class StatisticalComparisonTests(unittest.TestCase):
    def _scores(self) -> list[RecordingScore]:
        rows = []
        for index, (first, second) in enumerate(((0.6, 0.4), (0.5, 0.3), (0.7, 0.6))):
            for name, value in (("new", first), ("classic", second)):
                rows.append(
                    RecordingScore(
                        "study",
                        f"p{index}",
                        f"r{index}",
                        name,
                        "ok",
                        100,
                        value,
                        0.8,
                        0.8,
                        0.5,
                    )
                )
        return rows

    def test_paired_comparison_reports_effect_and_pair_count(self):
        result = compare_pair(self._scores(), "new", "classic", bootstrap_samples=200, seed=7)
        self.assertEqual(result.pairs, 3)
        self.assertAlmostEqual(result.mean_difference, 1 / 6)
        self.assertGreater(result.ci_high, result.ci_low)

    def test_holm_adjustment_is_applied(self):
        scores = self._scores()
        comparisons = compare_all_scorers(scores, ["new", "classic"], bootstrap_samples=200)
        self.assertEqual(len(comparisons), 1)
        self.assertIsNotNone(comparisons[0].p_value_holm)

    def test_too_few_pairs_returns_metrics_without_inference(self):
        scores = self._scores()[:2]
        comparisons = compare_all_scorers(scores, ["new", "classic"], bootstrap_samples=200)
        self.assertEqual(comparisons, ())


if __name__ == "__main__":
    unittest.main()
