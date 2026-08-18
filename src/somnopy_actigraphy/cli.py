"""Command-line interface for running SomnoPy workflows."""

import argparse
import csv
import json
import logging
import sqlite3
from dataclasses import asdict
from pathlib import Path

from . import __version__
from .config import ExperimentConfig
from .dataset import dataset_fingerprint, generate_demo_dataset, load_csv, save_csv
from .diagnostics import write_filter_diagnostics
from .evaluation import benchmark_scorers
from .filters import FilterFamily, IIRFilterSpec
from .manifest import load_manifest
from .optimization import OptimizationConfig
from .pipeline import run_experiment
from .reporting import write_benchmark_report, write_report
from .scoring import IIRScorer, MajorityScorer, PrecomputedScorer, RawThresholdScorer
from .statistics import compare_all_scorers
from .study import OptimizationStudyConfig, StudyStore, plan_grouped_subsets, run_optimization_study


def _add_output(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--output", type=Path, required=True, help="Directory for run artifacts")


def _add_sample_rate(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--sample-rate-hz", type=float, default=1 / 30)


def _add_filter_parameters(parser: argparse.ArgumentParser) -> None:
    _add_sample_rate(parser)
    parser.add_argument("--family", choices=[item.value for item in FilterFamily], default="ellip")
    parser.add_argument("--passband-hz", type=float, default=1 / 1_000)
    parser.add_argument("--stopband-hz", type=float, default=1 / 700)
    parser.add_argument("--passband-loss-db", type=float, default=6.0)
    parser.add_argument("--stopband-attenuation-db", type=float, default=29.0)


def _filter_spec(args: argparse.Namespace) -> IIRFilterSpec:
    return IIRFilterSpec(
        family=FilterFamily(args.family),
        sample_rate_hz=args.sample_rate_hz,
        passband_hz=args.passband_hz,
        stopband_hz=args.stopband_hz,
        passband_loss_db=args.passband_loss_db,
        stopband_attenuation_db=args.stopband_attenuation_db,
    )


def build_parser() -> argparse.ArgumentParser:
    """Create the top-level command parser and all subcommands."""
    parser = argparse.ArgumentParser(
        prog="somnopy-actigraphy",
        description="Actigraphy sleep/wake analysis and experiment pipeline",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    demo = commands.add_parser("demo", help="Run a deterministic synthetic holdout")
    demo.add_argument("--seed", type=int, default=42)
    demo.add_argument("--samples", type=int, default=960)
    demo.add_argument("--cutoff-hz", type=float, default=1 / 300)
    demo.add_argument("--filter-order", type=int, default=4)
    _add_sample_rate(demo)
    _add_output(demo)

    run = commands.add_parser("run", help="Run one train/test holdout from CSV files")
    run.add_argument("--train-input", type=Path, action="append", required=True)
    run.add_argument("--test-input", type=Path, required=True)
    run.add_argument("--cutoff-hz", type=float, default=1 / 300)
    run.add_argument("--filter-order", type=int, default=4)
    _add_sample_rate(run)
    _add_output(run)

    validate = commands.add_parser("validate-manifest", help="Validate a multi-dataset manifest")
    validate.add_argument("--manifest", type=Path, required=True)

    benchmark = commands.add_parser("benchmark", help="Compare scorers on manifest test records")
    benchmark.add_argument("--manifest", type=Path, required=True)
    benchmark.add_argument("--jobs", type=int, default=1)
    benchmark.add_argument(
        "--precomputed",
        action="append",
        default=[],
        metavar="NAME=CSV",
        help="Add predictions from a classical or external scorer",
    )
    benchmark.add_argument("--bootstrap-samples", type=int, default=10_000)
    _add_filter_parameters(benchmark)
    _add_output(benchmark)

    optimize = commands.add_parser("optimize", help="Run resumable grouped IIR optimization")
    optimize.add_argument("--manifest", type=Path, required=True)
    optimize.add_argument("--database", type=Path, required=True)
    optimize.add_argument("--subsets", type=int, default=3)
    optimize.add_argument("--restarts", type=int, default=5)
    optimize.add_argument("--max-iterations", type=int, default=50)
    optimize.add_argument("--train-fraction", type=float, default=0.7)
    optimize.add_argument("--jobs", type=int, default=1)
    optimize.add_argument("--seed", type=int, default=2025)
    optimize.add_argument(
        "--family", choices=[item.value for item in FilterFamily], default="ellip"
    )
    optimize.add_argument("--sample-rate-hz", type=float, default=1 / 30)
    optimize.add_argument("--dry-run", action="store_true")
    optimize.add_argument(
        "--confirm-large-study",
        action="store_true",
        help="Confirm execution when the plan exceeds 1,000 optimizer starts",
    )
    optimize.add_argument("--no-resume", action="store_true")
    _add_output(optimize)

    analyze = commands.add_parser("analyze-study", help="Export a study database to CSV and JSON")
    analyze.add_argument("--database", type=Path, required=True)
    analyze.add_argument(
        "--planned-restarts",
        type=int,
        help="Required when the database does not contain study metadata",
    )
    _add_output(analyze)

    inspect_filter = commands.add_parser("inspect-filter", help="Plot IIR filter diagnostics")
    _add_filter_parameters(inspect_filter)
    _add_output(inspect_filter)
    return parser


def _run_holdout(args: argparse.Namespace) -> tuple[dict[str, object], int]:
    config = ExperimentConfig(
        sample_rate_hz=args.sample_rate_hz,
        cutoff_hz=args.cutoff_hz,
        filter_order=args.filter_order,
    )
    epoch_seconds = 1 / config.sample_rate_hz
    if args.command == "run":
        training = [load_csv(path, epoch_seconds=epoch_seconds) for path in args.train_input]
        test = load_csv(args.test_input, epoch_seconds=epoch_seconds)
    else:
        training = [
            generate_demo_dataset(args.samples, args.seed + offset, epoch_seconds)
            for offset in range(3)
        ]
        test = generate_demo_dataset(args.samples, args.seed + 100, epoch_seconds)
    result = run_experiment(training, test, config)
    paths = list(write_report(result, config, args.output, training, test))
    if args.command == "demo":
        for index, recording in enumerate(training, start=1):
            paths.append(save_csv(recording, args.output / f"demo_train_{index:02d}.csv"))
        paths.append(save_csv(test, args.output / "demo_test.csv"))
    return {"evaluation": result.evaluation.to_dict(), "artifacts": len(paths)}, 0


def _parse_precomputed(values: list[str]) -> list[PrecomputedScorer]:
    scorers: list[PrecomputedScorer] = []
    for value in values:
        if "=" not in value:
            raise ValueError("--precomputed must use NAME=CSV")
        name, raw_path = value.split("=", 1)
        name = name.strip()
        raw_path = raw_path.strip()
        if not name or not raw_path:
            raise ValueError("--precomputed must use NAME=CSV")
        scorers.append(PrecomputedScorer.from_csv(name, raw_path))
    return scorers


def _run_benchmark(args: argparse.Namespace) -> tuple[dict[str, object], int]:
    manifest = load_manifest(args.manifest)
    training = manifest.load("train")
    test = manifest.load("test")
    if not training or not test:
        raise ValueError("benchmark requires train and test entries in the manifest")
    spec = _filter_spec(args)
    precomputed = _parse_precomputed(args.precomputed)
    majority = MajorityScorer.fit(training)
    raw_threshold = RawThresholdScorer.fit(training)
    iir = IIRScorer.fit(training, spec)
    scorers = [
        majority,
        raw_threshold,
        iir,
        *precomputed,
    ]
    benchmark = benchmark_scorers(test, scorers, jobs=args.jobs)
    names = [scorer.name for scorer in scorers]
    comparisons = compare_all_scorers(
        benchmark.scores,
        names,
        bootstrap_samples=args.bootstrap_samples,
    )
    run_metadata = {
        "manifest": str(args.manifest),
        "training_recordings": [
            {
                "dataset_id": recording.dataset_id,
                "participant_id": recording.participant_id,
                "recording_id": recording.recording_id,
                "samples": len(recording.activity),
                "fingerprint": dataset_fingerprint(recording),
            }
            for recording in training
        ],
        "test_recordings": [
            {
                "dataset_id": recording.dataset_id,
                "participant_id": recording.participant_id,
                "recording_id": recording.recording_id,
                "samples": len(recording.activity),
                "fingerprint": dataset_fingerprint(recording),
            }
            for recording in test
        ],
        "filter": spec.to_dict(),
        "fitted_scorers": [
            {"name": majority.name, "kind": "majority", "label": majority.label},
            {
                "name": raw_threshold.name,
                "kind": "raw_threshold",
                "threshold": raw_threshold.threshold,
            },
            {
                "name": iir.name,
                "kind": "iir_threshold",
                "threshold": iir.classifier.threshold,
            },
        ],
        "bootstrap_samples": args.bootstrap_samples,
        "jobs": args.jobs,
        "precomputed_sources": [
            {
                "name": scorer.name,
                "source": scorer.source,
                "fingerprint": scorer.source_fingerprint,
            }
            for scorer in precomputed
        ],
    }
    paths = write_benchmark_report(benchmark, comparisons, args.output, run_metadata)
    return {
        "recordings": len(test),
        "scorers": names,
        "comparisons": len(comparisons),
        "artifacts": len(paths),
    }, 0


def _run_optimization(args: argparse.Namespace) -> tuple[dict[str, object], int]:
    manifest = load_manifest(args.manifest)
    training_entries = manifest.select("train")
    unspecified_entries = manifest.select("unspecified")
    if training_entries:
        recordings = tuple(entry.load() for entry in training_entries)
        pool = "train"
    elif unspecified_entries:
        recordings = tuple(entry.load() for entry in unspecified_entries)
        pool = "unspecified"
    else:
        raise ValueError("optimization requires train or unspecified manifest entries")
    optimization = OptimizationConfig(
        family=FilterFamily(args.family),
        restarts=args.restarts,
        max_iterations=args.max_iterations,
        jobs=1,
        seed=args.seed,
    )
    settings = OptimizationStudyConfig(
        subsets=args.subsets,
        train_fraction=args.train_fraction,
        jobs=args.jobs,
        seed=args.seed,
        optimization=optimization,
    )
    if args.dry_run:
        plans = plan_grouped_subsets(recordings, settings)
        return {
            "recordings": len(recordings),
            "participants": len({(item.dataset_id, item.participant_id) for item in recordings}),
            "manifest_pool": pool,
            "subsets": len(plans),
            "restarts_per_subset": args.restarts,
            "planned_optimizer_runs": settings.planned_restarts,
        }, 0
    if settings.planned_restarts > 1_000 and not args.confirm_large_study:
        raise ValueError(
            "large study requires --confirm-large-study after reviewing --dry-run output"
        )
    summary = run_optimization_study(
        recordings,
        args.sample_rate_hz,
        args.database,
        config=settings,
        resume=not args.no_resume,
    )
    paths = StudyStore(args.database).export(args.output)
    return {**asdict(summary), "artifacts": len(paths)}, 0


def _dispatch(args: argparse.Namespace) -> tuple[dict[str, object], int]:
    if args.command in {"demo", "run"}:
        return _run_holdout(args)
    if args.command == "validate-manifest":
        manifest = load_manifest(args.manifest)
        recordings = manifest.load()
        return {
            "recordings": len(manifest.entries),
            "samples": sum(len(recording.activity) for recording in recordings),
            "datasets": manifest.counts_by_dataset(),
        }, 0
    if args.command == "benchmark":
        return _run_benchmark(args)
    if args.command == "optimize":
        return _run_optimization(args)
    if args.command == "analyze-study":
        paths = StudyStore(args.database, create=False).export(args.output, args.planned_restarts)
        return {"artifacts": len(paths)}, 0
    if args.command == "inspect-filter":
        paths = write_filter_diagnostics(_filter_spec(args), args.output)
        return {"artifacts": len(paths)}, 0
    raise ValueError(f"unknown command: {args.command}")


def main(argv: list[str] | None = None) -> int:
    """Run a CLI command and return its process exit code."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        payload, status = _dispatch(args)
        output = json.dumps(payload, indent=2, allow_nan=False)
    except (csv.Error, OSError, sqlite3.Error, ValueError, RuntimeError) as error:
        logging.error("%s", error)
        return 2
    print(output)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
