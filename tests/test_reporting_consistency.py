import tempfile
import unittest
from pathlib import Path

from somnopy_actigraphy.config import ExperimentConfig
from somnopy_actigraphy.dataset import ActigraphyDataset, generate_demo_dataset
from somnopy_actigraphy.pipeline import run_experiment
from somnopy_actigraphy.reporting import dataset_fingerprint, write_report


class ReportingConsistencyTests(unittest.TestCase):
    def setUp(self):
        self.training = [generate_demo_dataset(120, seed) for seed in (1, 2)]
        self.test = generate_demo_dataset(120, 3)
        self.config = ExperimentConfig()
        self.result = run_experiment(self.training, self.test, self.config)

    def test_fingerprint_includes_recording_metadata(self):
        renamed = ActigraphyDataset(
            self.test.activity,
            self.test.labels,
            recording_id="renamed",
            participant_id=self.test.participant_id,
            dataset_id=self.test.dataset_id,
            epoch_seconds=self.test.epoch_seconds,
        )
        self.assertNotEqual(dataset_fingerprint(self.test), dataset_fingerprint(renamed))

    def test_report_rejects_different_training_recordings(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, "training recordings"):
                write_report(
                    self.result,
                    self.config,
                    Path(folder),
                    list(reversed(self.training)),
                    self.test,
                )

    def test_report_rejects_changed_training_values_with_same_identifiers(self):
        original = self.training[0]
        changed = ActigraphyDataset(
            original.activity + 0.01,
            original.labels,
            original.recording_id,
            original.participant_id,
            original.dataset_id,
            original.epoch_seconds,
        )
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, "training recordings"):
                write_report(
                    self.result,
                    self.config,
                    Path(folder),
                    [changed, *self.training[1:]],
                    self.test,
                )

    def test_report_rejects_configuration_that_does_not_match_model(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, "configuration"):
                write_report(
                    self.result,
                    ExperimentConfig(filter_order=3),
                    Path(folder),
                    self.training,
                    self.test,
                )

    def test_report_rejects_different_test_recording(self):
        renamed = ActigraphyDataset(
            self.test.activity,
            self.test.labels,
            recording_id="other-test",
            participant_id="other-participant",
            dataset_id=self.test.dataset_id,
            epoch_seconds=self.test.epoch_seconds,
        )
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, "test recording"):
                write_report(
                    self.result,
                    self.config,
                    Path(folder),
                    self.training,
                    renamed,
                )

    def test_report_rejects_changed_test_values_with_same_identifiers(self):
        changed = ActigraphyDataset(
            self.test.activity + 0.01,
            self.test.labels,
            self.test.recording_id,
            self.test.participant_id,
            self.test.dataset_id,
            self.test.epoch_seconds,
        )
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, "test recording"):
                write_report(
                    self.result,
                    self.config,
                    Path(folder),
                    self.training,
                    changed,
                )


if __name__ == "__main__":
    unittest.main()
