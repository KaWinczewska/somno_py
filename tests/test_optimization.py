import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from somnopy_actigraphy.dataset import ActigraphyDataset, generate_demo_dataset
from somnopy_actigraphy.filters import FilterFamily
from somnopy_actigraphy.optimization import (
    IIRSearchSpace,
    OptimizationConfig,
    optimize_iir_filter,
)
from somnopy_actigraphy.study import (
    OptimizationStudyConfig,
    StudyStore,
    plan_grouped_subsets,
    run_optimization_study,
)


class OptimizationTests(unittest.TestCase):
    def test_study_configuration_rejects_non_integral_execution_values(self):
        with self.assertRaisesRegex(ValueError, "subsets"):
            OptimizationStudyConfig(subsets=1.5)
        with self.assertRaisesRegex(ValueError, "jobs"):
            OptimizationStudyConfig(jobs=True)
        with self.assertRaisesRegex(ValueError, "seed"):
            OptimizationStudyConfig(seed=-1)

    def test_small_multistart_returns_valid_filter(self):
        recordings = [generate_demo_dataset(120, seed) for seed in (1, 2)]
        space = IIRSearchSpace(
            passband_hz=(0.0008, 0.0010),
            transition_hz=(0.0003, 0.0005),
            passband_loss_db=(2.0, 3.0),
            attenuation_gap_db=(15.0, 18.0),
        )
        config = OptimizationConfig(
            family=FilterFamily.ELLIPTIC,
            restarts=1,
            max_iterations=1,
            seed=5,
        )
        result = optimize_iir_filter(recordings, 1 / 30, config, space)
        self.assertEqual(len(result.restarts), 1)
        self.assertTrue(-1 <= result.training_mcc <= 1)
        self.assertEqual(result.filter_spec.family, FilterFamily.ELLIPTIC)

    def test_study_plan_represents_400_unique_splits_without_running_it(self):
        recordings = [generate_demo_dataset(120, seed) for seed in range(13)]
        config = OptimizationStudyConfig(
            subsets=400,
            optimization=OptimizationConfig(restarts=100),
        )
        first = plan_grouped_subsets(recordings, config)
        second = plan_grouped_subsets(recordings, config)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 400)
        self.assertEqual(len({plan.train_participants for plan in first}), 400)
        self.assertEqual(config.planned_restarts, 40_000)
        for plan in first:
            self.assertTrue(set(plan.train_participants).isdisjoint(plan.test_participants))

    def test_store_is_resumable_and_exports_trial_rows(self):
        recordings = [generate_demo_dataset(120, seed) for seed in range(3)]
        settings = OptimizationStudyConfig(
            subsets=2,
            optimization=OptimizationConfig(restarts=3),
        )
        plans = plan_grouped_subsets(recordings, settings)
        with tempfile.TemporaryDirectory() as folder:
            store = StudyStore(Path(folder) / "study.sqlite")
            store.register(plans)
            store.finish(
                0,
                "completed",
                1.5,
                {
                    "optimization": {
                        "restarts": [
                            {
                                "restart": 0,
                                "score": 0.5,
                                "evaluations": 10,
                                "converged": True,
                                "parameters": [1, 2, 3, 4],
                                "message": "ok",
                            }
                        ]
                    }
                },
            )
            self.assertEqual(store.completed_ids(), {0})
            paths = store.export(Path(folder) / "export", settings.planned_restarts)
            summary = store.summary(settings.planned_restarts)
            self.assertEqual(
                {path.name for path in paths},
                {
                    "best_models.csv",
                    "optimization_scores.png",
                    "parameter_distributions.png",
                    "restart_results.csv",
                    "split_plan.json",
                    "study_summary.json",
                    "subset_summary.csv",
                    "test_recording_metrics.csv",
                    "test_scorer_summary.csv",
                },
            )
        self.assertEqual(summary.completed_subsets, 1)
        self.assertEqual(summary.pending_subsets, 1)

    def test_store_rejects_a_different_plan_and_supports_explicit_reset(self):
        recordings = [generate_demo_dataset(120, seed) for seed in range(4)]
        settings = OptimizationStudyConfig(subsets=2, seed=10)
        plans = plan_grouped_subsets(recordings, settings)
        different_plans = plan_grouped_subsets(
            recordings, OptimizationStudyConfig(subsets=2, seed=11)
        )
        with tempfile.TemporaryDirectory() as folder:
            store = StudyStore(Path(folder) / "study.sqlite")
            store.register(plans)
            with self.assertRaisesRegex(ValueError, "must include a result"):
                store.finish(0, "completed", 0.1)
            store.finish(0, "completed", 0.1, {"value": float("nan")})
            store.register(plans, reset=True)
            reset_summary = store.summary(settings.planned_restarts)
            with self.assertRaisesRegex(ValueError, "different subset plan"):
                store.register(different_plans)
            with closing(sqlite3.connect(store.path)) as connection:
                result_json = connection.execute(
                    "SELECT result_json FROM subsets WHERE subset_id = 0"
                ).fetchone()[0]
        self.assertIsNone(result_json)
        self.assertEqual(reset_summary.completed_subsets, 0)
        self.assertEqual(reset_summary.pending_subsets, 2)

    def test_store_serializes_non_finite_metrics_as_json_null(self):
        recordings = [generate_demo_dataset(120, seed) for seed in range(3)]
        settings = OptimizationStudyConfig(subsets=1)
        plans = plan_grouped_subsets(recordings, settings)
        with tempfile.TemporaryDirectory() as folder:
            store = StudyStore(Path(folder) / "study.sqlite")
            store.register(plans)
            store.finish(0, "completed", 0.1, {"metric": float("nan")})
            with closing(sqlite3.connect(store.path)) as connection:
                payload = json.loads(
                    connection.execute(
                        "SELECT result_json FROM subsets WHERE subset_id = 0"
                    ).fetchone()[0]
                )
        self.assertIsNone(payload["metric"])

    def test_small_study_runs_and_resumes_without_duplicate_work(self):
        recordings = [generate_demo_dataset(120, seed) for seed in range(4)]
        settings = OptimizationStudyConfig(
            subsets=1,
            train_fraction=0.75,
            optimization=OptimizationConfig(restarts=1, max_iterations=1),
        )
        space = IIRSearchSpace(
            passband_hz=(0.0008, 0.0010),
            transition_hz=(0.0003, 0.0005),
            passband_loss_db=(2.0, 3.0),
            attenuation_gap_db=(15.0, 18.0),
        )
        with tempfile.TemporaryDirectory() as folder:
            database = Path(folder) / "study.sqlite"
            first = run_optimization_study(
                recordings, 1 / 30, database, settings, space, resume=True
            )
            second = run_optimization_study(
                recordings, 1 / 30, database, settings, space, resume=True
            )
            export_paths = StudyStore(database).export(Path(folder) / "export")
            best_models = (Path(folder) / "export" / "best_models.csv").read_text(encoding="utf-8")
            changed_settings = OptimizationStudyConfig(
                subsets=1,
                train_fraction=0.75,
                optimization=OptimizationConfig(restarts=1, max_iterations=2),
            )
            with self.assertRaisesRegex(ValueError, "different study definition"):
                run_optimization_study(
                    recordings,
                    1 / 30,
                    database,
                    changed_settings,
                    space,
                    resume=True,
                )

            first_recording = recordings[0]
            changed_recording = ActigraphyDataset(
                first_recording.activity + 0.01,
                first_recording.labels,
                first_recording.recording_id,
                first_recording.participant_id,
                first_recording.dataset_id,
                first_recording.epoch_seconds,
            )
            with self.assertRaisesRegex(ValueError, "different study definition"):
                run_optimization_study(
                    [changed_recording, *recordings[1:]],
                    1 / 30,
                    database,
                    settings,
                    space,
                    resume=True,
                )
        self.assertEqual(first.completed_subsets, 1)
        self.assertEqual(first.failed_subsets, 0)
        self.assertEqual(second, first)
        self.assertEqual(len(export_paths), 10)
        self.assertIn("training_mcc,threshold", best_models)

    def test_study_validates_every_recording_epoch_before_creating_database(self):
        recordings = [generate_demo_dataset(120, seed) for seed in range(3)]
        incompatible = ActigraphyDataset(
            recordings[-1].activity,
            recordings[-1].labels,
            recordings[-1].recording_id,
            recordings[-1].participant_id,
            recordings[-1].dataset_id,
            60.0,
        )
        with tempfile.TemporaryDirectory() as folder:
            database = Path(folder) / "study.sqlite"
            with self.assertRaisesRegex(ValueError, "epoch does not match"):
                run_optimization_study(
                    [*recordings[:-1], incompatible],
                    1 / 30,
                    database,
                    OptimizationStudyConfig(subsets=1),
                )
            self.assertFalse(database.exists())


if __name__ == "__main__":
    unittest.main()
