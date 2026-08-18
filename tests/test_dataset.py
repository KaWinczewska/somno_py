import tempfile
import unittest
from pathlib import Path

import numpy as np

from somnopy_actigraphy.dataset import ActigraphyDataset, generate_demo_dataset, load_csv, save_csv


class DatasetTests(unittest.TestCase):
    def test_demo_is_deterministic(self):
        first = generate_demo_dataset(samples=120, seed=7)
        second = generate_demo_dataset(samples=120, seed=7)
        np.testing.assert_array_equal(first.activity, second.activity)
        np.testing.assert_array_equal(first.labels, second.labels)

    def test_demo_parameters_require_non_negative_integers(self):
        for arguments in ({"samples": True}, {"samples": 120.5}, {"seed": True}, {"seed": -1}):
            with self.subTest(arguments=arguments), self.assertRaisesRegex(ValueError, "integer"):
                generate_demo_dataset(**arguments)

    def test_arrays_are_read_only(self):
        dataset = generate_demo_dataset(samples=120)
        with self.assertRaises(ValueError):
            dataset.activity[0] = 10

    def test_dataset_does_not_alias_caller_arrays(self):
        activity = np.ones(100)
        labels = np.tile([0, 1], 50)
        dataset = ActigraphyDataset(activity, labels)
        activity[0] = 99
        labels[0] = 1
        self.assertEqual(dataset.activity[0], 1)
        self.assertEqual(dataset.labels[0], 0)

    def test_fractional_labels_are_rejected_without_truncation(self):
        with self.assertRaisesRegex(ValueError, "only 0 and 1"):
            ActigraphyDataset(np.ones(100), np.full(100, 0.5))

    def test_csv_round_trip(self):
        dataset = generate_demo_dataset(samples=120, seed=1)
        with tempfile.TemporaryDirectory() as folder:
            path = save_csv(dataset, Path(folder) / "participant-01.csv")
            loaded = load_csv(path)
        np.testing.assert_array_equal(loaded.activity, dataset.activity)
        np.testing.assert_array_equal(loaded.labels, dataset.labels)
        self.assertEqual(loaded.recording_id, "participant-01")

    def test_missing_csv_columns_have_a_clear_error(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "invalid.csv"
            path.write_text("value,target\n1,0\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "missing CSV columns"):
                load_csv(path)

    def test_empty_csv_has_a_clear_error(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "empty.csv"
            path.write_text("", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "invalid or empty dataset CSV"):
                load_csv(path)


if __name__ == "__main__":
    unittest.main()
