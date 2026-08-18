"""Writers for experiment tables, plots and JSON reports."""

import csv
import io
import json
import os
import platform
from collections.abc import Mapping, Sequence
from dataclasses import asdict, fields
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import scipy
import sklearn

from . import __version__
from .config import ExperimentConfig
from .dataset import ActigraphyDataset, dataset_fingerprint
from .evaluation import BenchmarkResult
from .pipeline import ExperimentResult
from .statistics import PairedComparison


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_name: str | None = None
    try:
        with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
            handle.write(content)
            temporary_name = handle.name
        os.replace(temporary_name, path)
    finally:
        if temporary_name and os.path.exists(temporary_name):
            os.unlink(temporary_name)


def _atomic_write_figure(path: Path, figure: object, *, dpi: int = 160) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_name: str | None = None
    try:
        with NamedTemporaryFile(suffix=path.suffix, dir=path.parent, delete=False) as handle:
            temporary_name = handle.name
        figure.savefig(temporary_name, dpi=dpi)
        os.replace(temporary_name, path)
    finally:
        if temporary_name and os.path.exists(temporary_name):
            os.unlink(temporary_name)


def _write_plot(path: Path, result: ExperimentResult, dataset: ActigraphyDataset) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    test_activity = dataset.activity
    figure, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    axes[0].plot(test_activity, color="#334155", linewidth=0.8)
    axes[0].set_ylabel("Activity")
    axes[0].set_title("Held-out test segment")
    axes[1].plot(result.filtered_activity, color="#0f766e", linewidth=1.0)
    axes[1].axhline(
        result.model.threshold,
        color="#b91c1c",
        linestyle="--",
        label="Fitted threshold",
    )
    axes[1].set_ylabel("Filtered")
    axes[1].legend(loc="upper right")
    epochs = np.arange(len(result.expected))
    axes[2].step(epochs, result.expected, where="post", label="PSG label")
    axes[2].step(epochs, result.prediction, where="post", label="Prediction", alpha=0.75)
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Wake")
    axes[2].set_yticks([0, 1])
    axes[2].legend(loc="upper right")
    figure.tight_layout()
    _atomic_write_figure(path, figure)
    plt.close(figure)


def write_report(
    result: ExperimentResult,
    config: ExperimentConfig,
    output_dir: str | Path,
    training_recordings: Sequence[ActigraphyDataset],
    test_recording: ActigraphyDataset,
) -> list[Path]:
    """Write JSON metrics, a CSV summary and a prediction plot."""
    training = tuple(training_recordings)
    if (
        tuple(item.recording_id for item in training) != result.training_recording_ids
        or tuple(dataset_fingerprint(item) for item in training) != result.training_fingerprints
    ):
        raise ValueError("training recordings do not match the experiment result")
    if (
        test_recording.recording_id != result.test_recording_id
        or dataset_fingerprint(test_recording) != result.test_fingerprint
    ):
        raise ValueError("test recording does not match the experiment result")
    if not np.array_equal(test_recording.labels, result.expected):
        raise ValueError("test labels do not match the experiment result")
    if len(result.prediction) != len(test_recording.labels) or len(result.filtered_activity) != len(
        test_recording.activity
    ):
        raise ValueError("result arrays do not match the test recording")
    if (
        not np.isclose(config.sample_rate_hz, result.model.sample_rate_hz)
        or not np.isclose(config.cutoff_hz, result.model.cutoff_hz)
        or config.filter_order != result.model.filter_order
    ):
        raise ValueError("configuration does not match the fitted model")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "training_recordings": [
            {
                "dataset_id": recording.dataset_id,
                "participant_id": recording.participant_id,
                "recording_id": recording.recording_id,
                "fingerprint": dataset_fingerprint(recording),
                "epoch_seconds": recording.epoch_seconds,
                "samples": len(recording.activity),
            }
            for recording in training
        ],
        "test_recording": {
            "dataset_id": test_recording.dataset_id,
            "participant_id": test_recording.participant_id,
            "recording_id": test_recording.recording_id,
            "fingerprint": dataset_fingerprint(test_recording),
            "epoch_seconds": test_recording.epoch_seconds,
            "samples": len(test_recording.activity),
            "wake_fraction": float(np.mean(test_recording.labels)),
        },
        "config": config.to_dict(),
        "model": asdict(result.model),
        "evaluation": result.evaluation.to_dict(),
        "environment": {
            "somnopy_actigraphy": __version__,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
        },
    }
    json_path = output / "report.json"
    _atomic_write_text(json_path, json.dumps(payload, indent=2, allow_nan=False) + "\n")

    csv_buffer = io.StringIO(newline="")
    writer = csv.writer(csv_buffer)
    writer.writerow(["metric", "value"])
    writer.writerows(result.evaluation.to_dict().items())
    csv_path = output / "metrics.csv"
    _atomic_write_text(csv_path, csv_buffer.getvalue())

    plot_path = output / "prediction.png"
    _write_plot(plot_path, result, test_recording)
    return [json_path, csv_path, plot_path]


def _csv_text(fieldnames: list[str], rows: list[dict[str, object]]) -> str:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def _write_benchmark_plots(
    result: BenchmarkResult,
    comparisons: Sequence[PairedComparison],
    output: Path,
) -> tuple[Path, Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    valid_scores = [row for row in result.scores if row.status == "ok" and row.mcc is not None]
    scorer_names = sorted({row.scorer for row in valid_scores})
    boxplot_path = output / "mcc_by_scorer.png"
    figure, axis = plt.subplots(figsize=(9, 6))
    if scorer_names:
        axis.boxplot(
            [[row.mcc for row in valid_scores if row.scorer == name] for name in scorer_names]
        )
        axis.set_xticks(range(1, len(scorer_names) + 1))
        axis.set_xticklabels(scorer_names)
    else:
        axis.text(0.5, 0.5, "No valid scorer results", ha="center", va="center")
    axis.set(ylabel="MCC", title="Per-recording scorer comparison")
    figure.tight_layout()
    _atomic_write_figure(boxplot_path, figure)
    plt.close(figure)

    differences_path = output / "paired_mcc_differences.png"
    figure, axis = plt.subplots(figsize=(9, 6))
    labels = [f"{row.reference} - {row.comparator}" for row in comparisons]
    differences = [row.mean_difference for row in comparisons]
    if differences:
        positions = range(len(differences))
        axis.hlines(
            positions,
            [row.ci_low for row in comparisons],
            [row.ci_high for row in comparisons],
            color="#0f766e",
        )
        axis.scatter(differences, positions, color="#0f766e", zorder=3)
        axis.set_yticks(range(len(labels)))
        axis.set_yticklabels(labels)
    else:
        axis.text(0.5, 0.5, "No paired comparisons", ha="center", va="center")
    axis.axvline(0, color="#334155", linewidth=0.8)
    axis.set(xlabel="Participant MCC difference", title="Mean difference and bootstrap CI")
    figure.tight_layout()
    _atomic_write_figure(differences_path, figure)
    plt.close(figure)
    return boxplot_path, differences_path


def write_benchmark_report(
    result: BenchmarkResult,
    comparisons: Sequence[PairedComparison],
    output_dir: str | Path,
    run_metadata: Mapping[str, object] | None = None,
) -> tuple[Path, ...]:
    """Write benchmark tables, metadata and comparison plots."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    score_rows = [row.to_dict() for row in result.scores]
    summary_rows = [row.to_dict() for row in result.summaries]
    comparison_rows = [row.to_dict() for row in comparisons]
    scores_path = output / "recording_metrics.csv"
    summaries_path = output / "scorer_summary.csv"
    comparisons_path = output / "paired_comparisons.csv"
    score_fields = [item.name for item in fields(result.scores[0])]
    summary_fields = [item.name for item in fields(result.summaries[0])]
    comparison_fields = [item.name for item in fields(PairedComparison)]
    _atomic_write_text(scores_path, _csv_text(score_fields, score_rows))
    _atomic_write_text(summaries_path, _csv_text(summary_fields, summary_rows))
    if comparison_rows:
        _atomic_write_text(
            comparisons_path,
            _csv_text(comparison_fields, comparison_rows),
        )
    else:
        _atomic_write_text(comparisons_path, _csv_text(comparison_fields, []))
    run_path = output / "benchmark.json"
    payload = {
        "schema_version": 2,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "recording_results": len(score_rows),
        "failed_results": sum(row.status == "failed" for row in result.scores),
        "scorers": sorted({row.scorer for row in result.scores}),
        "datasets": sorted({row.dataset_id for row in result.scores}),
        "summaries": summary_rows,
        "comparisons": comparison_rows,
        "run": dict(run_metadata or {}),
        "environment": {
            "somnopy_actigraphy": __version__,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
        },
    }
    _atomic_write_text(run_path, json.dumps(payload, indent=2, allow_nan=False) + "\n")

    boxplot_path, differences_path = _write_benchmark_plots(result, comparisons, output)
    return (
        scores_path,
        summaries_path,
        comparisons_path,
        run_path,
        boxplot_path,
        differences_path,
    )
