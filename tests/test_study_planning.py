import tempfile
import unittest
from pathlib import Path

from somnopy_actigraphy.dataset import ActigraphyDataset, generate_demo_dataset
from somnopy_actigraphy.study import (
    OptimizationStudyConfig,
    StudyStore,
    plan_grouped_subsets,
)


def _recording(dataset_id: str, participant_id: str, seed: int) -> ActigraphyDataset:
    source = generate_demo_dataset(120, seed)
    return ActigraphyDataset(
        source.activity,
        source.labels,
        recording_id=f"{dataset_id}-{participant_id}",
        participant_id=participant_id,
        dataset_id=dataset_id,
    )


class StudyPlanningTests(unittest.TestCase):
    def test_plans_are_unique_and_keep_each_dataset_on_both_sides(self):
        recordings = [
            _recording(dataset, f"p{index}", seed=index + offset)
            for offset, dataset in enumerate(("a", "b"), start=10)
            for index in range(4)
        ]
        plans = plan_grouped_subsets(recordings, OptimizationStudyConfig(subsets=6))
        self.assertEqual(len({plan.train_participants for plan in plans}), 6)
        for plan in plans:
            self.assertEqual({dataset for dataset, _ in plan.train_participants}, {"a", "b"})
            self.assertEqual({dataset for dataset, _ in plan.test_participants}, {"a", "b"})

    def test_too_many_unique_splits_are_rejected(self):
        recordings = [generate_demo_dataset(120, seed) for seed in range(3)]
        with self.assertRaisesRegex(ValueError, "only 3 unique"):
            plan_grouped_subsets(recordings, OptimizationStudyConfig(subsets=4))

    def test_each_dataset_needs_two_participants(self):
        recordings = [
            _recording("a", "p1", 1),
            _recording("a", "p2", 2),
            _recording("b", "p3", 3),
        ]
        with self.assertRaisesRegex(ValueError, "at least two participants: b"):
            plan_grouped_subsets(recordings, OptimizationStudyConfig(subsets=1))

    def test_optimization_plans_reject_one_class_recordings(self):
        recordings = [
            _recording("a", "p1", 1),
            _recording("a", "p2", 2),
            ActigraphyDataset(
                [1.0] * 120,
                [0] * 120,
                recording_id="one-class",
                participant_id="p3",
                dataset_id="a",
            ),
        ]
        with self.assertRaisesRegex(ValueError, "both sleep and wake"):
            plan_grouped_subsets(recordings, OptimizationStudyConfig(subsets=1))

    def test_read_only_store_does_not_create_a_missing_database(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "missing.sqlite"
            with self.assertRaisesRegex(FileNotFoundError, "not found"):
                StudyStore(path, create=False)
            self.assertFalse(path.exists())

    def test_summary_rejects_boolean_restart_override(self):
        with tempfile.TemporaryDirectory() as folder:
            store = StudyStore(Path(folder) / "study.sqlite")
            with self.assertRaisesRegex(ValueError, "non-negative integer"):
                store.summary(True)

    def test_read_only_store_handles_uri_characters_in_filename(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "study?#copy.sqlite"
            StudyStore(path)
            summary = StudyStore(path, create=False).summary(0)
        self.assertEqual(summary.planned_subsets, 0)


if __name__ == "__main__":
    unittest.main()
