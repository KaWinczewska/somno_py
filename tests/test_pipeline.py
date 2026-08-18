import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from somnopy_actigraphy.cli import main
from somnopy_actigraphy.config import ExperimentConfig
from somnopy_actigraphy.dataset import ActigraphyDataset, generate_demo_dataset
from somnopy_actigraphy.pipeline import evaluate_predictions, run_experiment
from somnopy_actigraphy.reporting import write_report


class PipelineTests(unittest.TestCase):
    def test_demo_experiment_produces_valid_metrics(self):
        training = [generate_demo_dataset(samples=600, seed=seed) for seed in (7, 8, 9)]
        test = generate_demo_dataset(samples=600, seed=10)
        result = run_experiment(training, test, ExperimentConfig())
        self.assertGreaterEqual(result.evaluation.accuracy, 0)
        self.assertLessEqual(result.evaluation.accuracy, 1)
        self.assertEqual(result.evaluation.test_samples, 600)
        self.assertEqual(len(result.prediction), 600)

    def test_training_segment_requires_both_classes(self):
        activity = np.linspace(0, 1, 200)
        labels = np.zeros(200)
        training = ActigraphyDataset(activity, labels, "train", "train-participant")
        test = generate_demo_dataset(samples=200, seed=20)
        with self.assertRaisesRegex(ValueError, "training data"):
            run_experiment([training], test, ExperimentConfig())

    def test_recording_epoch_must_match_sample_rate(self):
        training = [generate_demo_dataset(samples=200, seed=1)]
        source = generate_demo_dataset(samples=200, seed=2)
        test = ActigraphyDataset(
            source.activity,
            source.labels,
            source.recording_id,
            source.participant_id,
            source.dataset_id,
            60.0,
        )
        with self.assertRaisesRegex(ValueError, "epoch does not match"):
            run_experiment(training, test, ExperimentConfig())

    def test_participant_cannot_leak_between_splits(self):
        training = generate_demo_dataset(samples=200, seed=1)
        test = ActigraphyDataset(
            generate_demo_dataset(samples=200, seed=2).activity,
            generate_demo_dataset(samples=200, seed=2).labels,
            "different-recording",
            training.participant_id,
            training.dataset_id,
        )
        with self.assertRaisesRegex(ValueError, "must not occur"):
            run_experiment([training], test, ExperimentConfig())

    def test_training_recording_cannot_be_repeated(self):
        training = generate_demo_dataset(samples=200, seed=1)
        test = generate_demo_dataset(samples=200, seed=2)
        with self.assertRaisesRegex(ValueError, "identifiers must be unique"):
            run_experiment([training, training], test, ExperimentConfig())

    def test_result_arrays_are_read_only(self):
        result = run_experiment(
            [generate_demo_dataset(samples=240, seed=1)],
            generate_demo_dataset(samples=240, seed=2),
            ExperimentConfig(),
        )
        with self.assertRaises(ValueError):
            result.prediction[0] = 1 - result.prediction[0]

    def test_test_data_cannot_change_fitted_threshold(self):
        training = [generate_demo_dataset(samples=240, seed=1)]
        first = run_experiment(
            training, generate_demo_dataset(samples=240, seed=2), ExperimentConfig()
        )
        second = run_experiment(
            training, generate_demo_dataset(samples=240, seed=3), ExperimentConfig()
        )
        self.assertEqual(first.model.threshold, second.model.threshold)

    def test_metrics_match_hand_calculated_confusion_matrix(self):
        result = evaluate_predictions(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1]), 0.5)
        self.assertEqual((result.true_negative, result.false_positive), (1, 1))
        self.assertEqual((result.false_negative, result.true_positive), (0, 2))
        self.assertAlmostEqual(result.accuracy, 0.75)
        self.assertAlmostEqual(result.balanced_accuracy, 0.75)
        self.assertAlmostEqual(result.kappa, 0.5)

    def test_metrics_reject_fractional_predictions(self):
        with self.assertRaisesRegex(ValueError, "only 0 and 1"):
            evaluate_predictions(np.tile([0, 1], 50), np.full(100, 0.9), 0.5)

    def test_report_contains_reproducibility_metadata(self):
        training = [generate_demo_dataset(samples=240, seed=seed) for seed in (1, 2)]
        test = generate_demo_dataset(samples=240, seed=3)
        config = ExperimentConfig()
        result = run_experiment(training, test, config)
        with tempfile.TemporaryDirectory() as folder:
            paths = write_report(result, config, folder, training, test)
            payload = json.loads((Path(folder) / "report.json").read_text())
            self.assertEqual(len(paths), 3)
        self.assertEqual(payload["schema_version"], 1)
        self.assertEqual(payload["test_recording"]["recording_id"], "demo-seed-3")
        self.assertEqual(len(payload["training_recordings"]), 2)
        self.assertTrue(payload["test_recording"]["fingerprint"].startswith("sha256:"))
        self.assertIn("majority_baseline_accuracy", payload["evaluation"])

    def test_cli_demo_runs_end_to_end(self):
        with tempfile.TemporaryDirectory() as folder:
            code = main(["demo", "--output", folder, "--samples", "240"])
            artifacts = {path.name for path in Path(folder).iterdir()}
        self.assertEqual(code, 0)
        self.assertEqual(
            artifacts,
            {
                "demo_test.csv",
                "demo_train_01.csv",
                "demo_train_02.csv",
                "demo_train_03.csv",
                "metrics.csv",
                "prediction.png",
                "report.json",
            },
        )

    def test_cli_demo_accepts_a_matching_custom_sample_rate(self):
        with tempfile.TemporaryDirectory() as folder:
            code = main(
                [
                    "demo",
                    "--output",
                    folder,
                    "--samples",
                    "240",
                    "--sample-rate-hz",
                    str(1 / 60),
                ]
            )
        self.assertEqual(code, 0)

    def test_cli_returns_nonzero_for_missing_input(self):
        with tempfile.TemporaryDirectory() as folder:
            code = main(
                [
                    "run",
                    "--train-input",
                    "missing-train.csv",
                    "--test-input",
                    "missing-test.csv",
                    "--output",
                    folder,
                ]
            )
        self.assertEqual(code, 2)


class ConfigurationTests(unittest.TestCase):
    def test_rejects_cutoff_above_nyquist(self):
        with self.assertRaises(ValueError):
            ExperimentConfig(cutoff_hz=1)

    def test_rejects_non_finite_values(self):
        with self.assertRaises(ValueError):
            ExperimentConfig(sample_rate_hz=float("nan"))


if __name__ == "__main__":
    unittest.main()
