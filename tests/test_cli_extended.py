import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from somnopy_actigraphy.cli import build_parser, main
from somnopy_actigraphy.dataset import generate_demo_dataset, save_csv
from somnopy_actigraphy.study import (
    OptimizationStudyConfig,
    StudyStore,
    plan_grouped_subsets,
)


class ExtendedCliTests(unittest.TestCase):
    def _manifest(self, folder: str) -> Path:
        root = Path(folder)
        lines = ["path,dataset_id,participant_id,recording_id,split,epoch_seconds"]
        for index in range(5):
            path = save_csv(generate_demo_dataset(120, index), root / f"r{index}.csv")
            split = "train" if index < 3 else "test"
            lines.append(f"{path.name},study,p{index},r{index},{split},30")
        manifest = root / "manifest.csv"
        manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return manifest

    def test_validate_and_optimization_dry_run(self):
        with tempfile.TemporaryDirectory() as folder:
            manifest = self._manifest(folder)
            stdout = StringIO()
            with redirect_stdout(stdout):
                code = main(["validate-manifest", "--manifest", str(manifest)])
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(stdout.getvalue())["recordings"], 5)

            stdout = StringIO()
            with redirect_stdout(stdout):
                code = main(
                    [
                        "optimize",
                        "--manifest",
                        str(manifest),
                        "--database",
                        str(Path(folder) / "study.sqlite"),
                        "--output",
                        str(Path(folder) / "study"),
                        "--dry-run",
                    ]
                )
            payload = json.loads(stdout.getvalue())
            database = Path(folder) / "large-study.sqlite"
            with redirect_stdout(StringIO()):
                guarded_code = main(
                    [
                        "optimize",
                        "--manifest",
                        str(manifest),
                        "--database",
                        str(database),
                        "--output",
                        str(Path(folder) / "large-study"),
                        "--subsets",
                        "400",
                        "--restarts",
                        "100",
                    ]
                )
        self.assertEqual(code, 0)
        self.assertEqual(payload["planned_optimizer_runs"], 15)
        self.assertEqual(payload["participants"], 3)
        self.assertEqual(payload["manifest_pool"], "train")
        self.assertEqual(guarded_code, 2)
        self.assertFalse(database.exists())

    def test_optimization_defaults_match_study_configuration(self):
        args = build_parser().parse_args(
            [
                "optimize",
                "--manifest",
                "manifest.csv",
                "--database",
                "study.sqlite",
                "--output",
                "results",
            ]
        )
        defaults = OptimizationStudyConfig()
        self.assertEqual(args.subsets, defaults.subsets)
        self.assertEqual(args.restarts, defaults.optimization.restarts)
        self.assertEqual(args.max_iterations, defaults.optimization.max_iterations)
        self.assertEqual(args.train_fraction, defaults.train_fraction)
        self.assertEqual(args.jobs, defaults.jobs)
        self.assertEqual(args.seed, defaults.seed)

    def test_benchmark_and_filter_diagnostics(self):
        with tempfile.TemporaryDirectory() as folder:
            manifest = self._manifest(folder)
            benchmark_output = Path(folder) / "benchmark"
            with redirect_stdout(StringIO()):
                code = main(
                    [
                        "benchmark",
                        "--manifest",
                        str(manifest),
                        "--output",
                        str(benchmark_output),
                        "--bootstrap-samples",
                        "200",
                    ]
                )
            self.assertEqual(code, 0)
            self.assertEqual(
                {path.name for path in benchmark_output.iterdir()},
                {
                    "benchmark.json",
                    "paired_comparisons.csv",
                    "paired_mcc_differences.png",
                    "recording_metrics.csv",
                    "scorer_summary.csv",
                    "mcc_by_scorer.png",
                },
            )
            report = json.loads((benchmark_output / "benchmark.json").read_text())
            self.assertEqual(report["schema_version"], 2)
            self.assertEqual(len(report["run"]["training_recordings"]), 3)
            self.assertTrue(
                report["run"]["training_recordings"][0]["fingerprint"].startswith("sha256:")
            )
            filter_output = Path(folder) / "filter"
            with redirect_stdout(StringIO()):
                code = main(["inspect-filter", "--output", str(filter_output)])
            self.assertEqual(code, 0)
            self.assertEqual(len(list(filter_output.glob("*.png"))), 2)

    def test_analyze_study_reports_a_corrupt_database_without_traceback(self):
        with tempfile.TemporaryDirectory() as folder:
            database = Path(folder) / "corrupt.sqlite"
            database.write_bytes(b"not a SQLite database")
            with self.assertLogs(level="ERROR") as logs, redirect_stdout(StringIO()) as stdout:
                code = main(
                    [
                        "analyze-study",
                        "--database",
                        str(database),
                        "--output",
                        str(Path(folder) / "analysis"),
                    ]
                )
        self.assertEqual(code, 2)
        self.assertEqual(stdout.getvalue(), "")
        self.assertIn("database", " ".join(logs.output).lower())

    def test_analyze_study_reports_an_invalid_stored_result_without_traceback(self):
        with tempfile.TemporaryDirectory() as folder:
            database = Path(folder) / "study.sqlite"
            recordings = [generate_demo_dataset(120, seed) for seed in range(3)]
            settings = OptimizationStudyConfig(subsets=1)
            store = StudyStore(database)
            store.register(plan_grouped_subsets(recordings, settings))
            store.finish(0, "completed", 0.1, {})
            with self.assertLogs(level="ERROR"), redirect_stdout(StringIO()) as stdout:
                code = main(
                    [
                        "analyze-study",
                        "--database",
                        str(database),
                        "--output",
                        str(Path(folder) / "analysis"),
                        "--planned-restarts",
                        str(settings.planned_restarts),
                    ]
                )
        self.assertEqual(code, 2)
        self.assertEqual(stdout.getvalue(), "")


if __name__ == "__main__":
    unittest.main()
