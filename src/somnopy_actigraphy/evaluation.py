"""Metrics and summaries for comparing sleep/wake scorers."""

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    matthews_corrcoef,
)

from .dataset import ActigraphyDataset
from .scoring import Scorer
from .validation import binary_vector


@dataclass(frozen=True)
class RecordingScore:
    """Metrics produced by one scorer on one recording."""

    dataset_id: str
    participant_id: str
    recording_id: str
    scorer: str
    status: str
    samples: int
    mcc: float | None
    accuracy: float | None
    balanced_accuracy: float | None
    kappa: float | None
    error: str | None = None

    def to_dict(self) -> dict[str, str | int | float | None]:
        return asdict(self)


@dataclass(frozen=True)
class ScorerSummary:
    """Aggregate results for a scorer within one dataset or the full benchmark."""

    scope: str
    dataset_id: str | None
    scorer: str
    total_recordings: int
    valid_recordings: int
    failed_recordings: int
    mean_mcc: float | None
    std_mcc: float | None
    median_mcc: float | None
    mean_accuracy: float | None

    def to_dict(self) -> dict[str, str | int | float | None]:
        return asdict(self)


@dataclass(frozen=True)
class BenchmarkResult:
    """Per-record scores and their aggregate summaries."""

    scores: tuple[RecordingScore, ...]
    summaries: tuple[ScorerSummary, ...]


def _score_one(recording: ActigraphyDataset, scorer: Scorer) -> RecordingScore:
    try:
        if len(np.unique(recording.labels)) != 2:
            raise ValueError("reference labels must contain both sleep and wake")
        prediction = binary_vector(scorer.predict(recording), "prediction")
        if len(prediction) != len(recording.labels):
            raise ValueError("prediction length does not match reference labels")
        return RecordingScore(
            dataset_id=recording.dataset_id,
            participant_id=recording.participant_id,
            recording_id=recording.recording_id,
            scorer=scorer.name,
            status="ok",
            samples=len(prediction),
            mcc=float(matthews_corrcoef(recording.labels, prediction)),
            accuracy=float(accuracy_score(recording.labels, prediction)),
            balanced_accuracy=float(balanced_accuracy_score(recording.labels, prediction)),
            kappa=float(cohen_kappa_score(recording.labels, prediction)),
        )
    except (KeyError, ValueError, FloatingPointError) as error:
        return RecordingScore(
            dataset_id=recording.dataset_id,
            participant_id=recording.participant_id,
            recording_id=recording.recording_id,
            scorer=scorer.name,
            status="failed",
            samples=len(recording.labels),
            mcc=None,
            accuracy=None,
            balanced_accuracy=None,
            kappa=None,
            error=str(error),
        )


def _summarize(scores: Sequence[RecordingScore]) -> tuple[ScorerSummary, ...]:
    groups: dict[tuple[str | None, str], list[RecordingScore]] = {}
    for score in scores:
        groups.setdefault((score.dataset_id, score.scorer), []).append(score)
        groups.setdefault((None, score.scorer), []).append(score)
    summaries: list[ScorerSummary] = []
    ordered_groups = sorted(
        groups.items(),
        key=lambda item: (item[0][0] is None, item[0][0] or "", item[0][1]),
    )
    for (dataset_id, scorer), rows in ordered_groups:
        valid = [row for row in rows if row.status == "ok" and row.mcc is not None]
        mcc = np.asarray([row.mcc for row in valid], dtype=float)
        accuracy = np.asarray([row.accuracy for row in valid], dtype=float)
        summaries.append(
            ScorerSummary(
                scope="pooled" if dataset_id is None else "dataset",
                dataset_id=dataset_id,
                scorer=scorer,
                total_recordings=len(rows),
                valid_recordings=len(valid),
                failed_recordings=len(rows) - len(valid),
                mean_mcc=float(np.mean(mcc)) if len(mcc) else None,
                std_mcc=float(np.std(mcc, ddof=1)) if len(mcc) > 1 else None,
                median_mcc=float(np.median(mcc)) if len(mcc) else None,
                mean_accuracy=float(np.mean(accuracy)) if len(accuracy) else None,
            )
        )
    return tuple(summaries)


def benchmark_scorers(
    recordings: Sequence[ActigraphyDataset],
    scorers: Sequence[Scorer],
    jobs: int = 1,
) -> BenchmarkResult:
    """Evaluate every scorer on every recording and summarize the results."""
    data = tuple(recordings)
    methods = tuple(scorers)
    if not data or not methods:
        raise ValueError("recordings and scorers must not be empty")
    identities = [(recording.dataset_id, recording.recording_id) for recording in data]
    if len(identities) != len(set(identities)):
        raise ValueError("recording identifiers must be unique within each dataset")
    if isinstance(jobs, bool) or not isinstance(jobs, int) or jobs < 1:
        raise ValueError("jobs must be an integer of at least 1")
    names = [scorer.name for scorer in methods]
    if any(not isinstance(name, str) or not name.strip() for name in names):
        raise ValueError("scorer names must not be empty")
    if len(names) != len(set(names)):
        raise ValueError("scorer names must be unique")
    tasks = [(recording, scorer) for recording in data for scorer in methods]
    if jobs == 1:
        rows = [_score_one(*task) for task in tasks]
    else:
        with ThreadPoolExecutor(max_workers=jobs) as executor:
            rows = list(executor.map(lambda task: _score_one(*task), tasks))
    rows.sort(key=lambda row: (row.dataset_id, row.recording_id, row.scorer))
    return BenchmarkResult(tuple(rows), _summarize(rows))
