import unittest
from pathlib import Path

import numpy as np

from somnopy_actigraphy.config import ExperimentConfig
from somnopy_actigraphy.dataset import ActigraphyDataset
from somnopy_actigraphy.evaluation import benchmark_scorers
from somnopy_actigraphy.filters import FilterFamily, IIRFilterSpec
from somnopy_actigraphy.manifest import DatasetManifest, RecordingRef
from somnopy_actigraphy.pipeline import evaluate_predictions, run_experiment
from somnopy_actigraphy.scoring import MajorityScorer, PrecomputedScorer, RawThresholdScorer


class DomainValidationTests(unittest.TestCase):
    def test_filter_order_rejects_boolean_values(self):
        with self.assertRaisesRegex(ValueError, "integer"):
            ExperimentConfig(filter_order=True)

    def test_dataset_normalizes_identifiers(self):
        dataset = ActigraphyDataset(
            np.ones(100),
            np.tile([0, 1], 50),
            recording_id=" night-01 ",
            participant_id=" p01 ",
            dataset_id=" cohort ",
        )
        self.assertEqual(dataset.recording_id, "night-01")
        self.assertEqual(dataset.participant_id, "p01")
        self.assertEqual(dataset.dataset_id, "cohort")

    def test_dataset_rejects_non_string_identifiers(self):
        with self.assertRaisesRegex(ValueError, "participant_id"):
            ActigraphyDataset(
                np.ones(100),
                np.tile([0, 1], 50),
                participant_id=1,  # type: ignore[arg-type]
            )

    def test_manifest_detects_unspecified_split_leakage(self):
        entries = (
            RecordingRef(Path("first.csv"), "cohort", "p01", "r01", "train", 30.0),
            RecordingRef(Path("second.csv"), "cohort", "p01", "r02", "unspecified", 30.0),
        )
        with self.assertRaisesRegex(ValueError, "multiple manifest splits"):
            DatasetManifest(entries)

    def test_filter_rejects_unknown_family_at_construction(self):
        with self.assertRaisesRegex(ValueError, "FilterFamily"):
            IIRFilterSpec("ellip", 1.0, 0.1, 0.2, 1.0, 20.0)  # type: ignore[arg-type]

    def test_causal_filter_rejects_non_finite_state(self):
        spec = IIRFilterSpec(FilterFamily.BUTTERWORTH, 1.0, 0.1, 0.2, 1.0, 20.0)
        state = np.zeros((len(spec.sos), 2))
        state[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            spec.apply_causal(np.ones(100), state)

    def test_dataset_named_all_does_not_collide_with_pooled_summary(self):
        labels = np.tile([0, 1], 50)
        recordings = [
            ActigraphyDataset(np.ones(100), labels, f"r{index}", f"p{index}", "__all__")
            for index in range(2)
        ]
        result = benchmark_scorers(recordings, [MajorityScorer("majority", 0)])
        self.assertEqual(len(result.summaries), 2)
        self.assertEqual({summary.scope for summary in result.summaries}, {"dataset", "pooled"})
        self.assertTrue(all(summary.total_recordings == 2 for summary in result.summaries))

    def test_participant_ids_are_namespaced_by_dataset_in_holdout(self):
        labels = np.tile([0, 1], 60)
        training = ActigraphyDataset(np.linspace(0, 1, 120), labels, "train", "p01", "cohort-a")
        test = ActigraphyDataset(np.linspace(0, 1, 120), labels, "test", "p01", "cohort-b")
        result = run_experiment([training], test, ExperimentConfig())
        self.assertEqual(result.test_recording_id, "test")

    def test_direct_scorer_construction_validates_public_fields(self):
        with self.assertRaisesRegex(ValueError, "scorer name"):
            RawThresholdScorer("  ", 0.5)
        with self.assertRaisesRegex(ValueError, "threshold"):
            RawThresholdScorer("raw", float("nan"))
        with self.assertRaisesRegex(ValueError, "label"):
            MajorityScorer("majority", True)
        with self.assertRaisesRegex(ValueError, "label"):
            MajorityScorer("majority", 0.0)  # type: ignore[arg-type]

    def test_evaluation_validates_majority_baseline(self):
        expected = np.array([0, 1])
        prediction = np.array([0, 1])
        for value in (True, float("nan"), -0.1, 1.1):
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(ValueError, "between zero and one"),
            ):
                evaluate_predictions(expected, prediction, value)

    def test_benchmark_rejects_non_integer_worker_counts(self):
        recording = ActigraphyDataset(np.ones(100), np.tile([0, 1], 50), "r1", "p1", "cohort")
        scorer = MajorityScorer("majority", 0)
        for jobs in (True, 1.5):
            with self.subTest(jobs=jobs), self.assertRaisesRegex(ValueError, "integer"):
                benchmark_scorers([recording], [scorer], jobs=jobs)  # type: ignore[arg-type]

    def test_precomputed_prediction_keys_are_normalized_and_validated(self):
        scorer = PrecomputedScorer("external", {(" cohort ", " night "): np.array([0, 1])})
        self.assertIn(("cohort", "night"), scorer.predictions)
        with self.assertRaisesRegex(ValueError, "identifiers"):
            PrecomputedScorer("external", {("cohort", " "): np.array([0, 1])})


if __name__ == "__main__":
    unittest.main()
