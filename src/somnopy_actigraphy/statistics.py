"""Paired statistical comparisons between scorer results."""

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from itertools import combinations

import numpy as np
from scipy.stats import wilcoxon

from .evaluation import RecordingScore
from .validation import is_finite_real


@dataclass(frozen=True)
class PairedComparison:
    """Paired participant-level MCC comparison between two scorers."""

    scope: str
    dataset_id: str | None
    reference: str
    comparator: str
    pairs: int
    reference_mean_mcc: float
    comparator_mean_mcc: float
    mean_difference: float
    median_difference: float
    ci_low: float
    ci_high: float
    wilcoxon_statistic: float
    p_value: float
    p_value_holm: float | None = None

    def to_dict(self) -> dict[str, str | int | float | None]:
        return asdict(self)


def _bootstrap_mean_ci(
    differences: np.ndarray, confidence: float, samples: int, seed: int
) -> tuple[float, float]:
    if isinstance(samples, bool) or not isinstance(samples, int) or samples < 100:
        raise ValueError("bootstrap samples must be an integer of at least 100")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    rng = np.random.default_rng(seed)
    means = np.empty(samples, dtype=np.float64)
    # Batch resampling to avoid a samples-by-participants allocation for large cohorts.
    batch_size = max(1, min(samples, 1_000_000 // len(differences)))
    for start in range(0, samples, batch_size):
        stop = min(start + batch_size, samples)
        indices = rng.integers(0, len(differences), size=(stop - start, len(differences)))
        means[start:stop] = np.mean(differences[indices], axis=1)
    alpha = (1 - confidence) / 2
    return float(np.quantile(means, alpha)), float(np.quantile(means, 1 - alpha))


def _recording_mcc_by_scorer(
    scores: Sequence[RecordingScore], dataset_id: str | None
) -> dict[str, dict[tuple[str, str, str], float]]:
    """Collect valid MCC values by scorer and recording identity."""
    by_scorer: dict[str, dict[tuple[str, str, str], float]] = {}
    for row in scores:
        if row.status != "ok" or row.mcc is None:
            continue
        if dataset_id is not None and row.dataset_id != dataset_id:
            continue
        if not math.isfinite(row.mcc):
            raise ValueError("valid MCC values must be finite")
        key = (row.dataset_id, row.participant_id, row.recording_id)
        scorer_rows = by_scorer.setdefault(row.scorer, {})
        if key in scorer_rows:
            raise ValueError("duplicate scorer result for one recording")
        scorer_rows[key] = row.mcc
    return by_scorer


def _compare_participant_means(
    by_scorer: dict[str, dict[tuple[str, str, str], float]],
    reference: str,
    comparator: str,
    dataset_id: str | None,
    confidence: float,
    bootstrap_samples: int,
    seed: int,
) -> PairedComparison:
    if reference not in by_scorer or comparator not in by_scorer:
        raise ValueError("both scorers need valid results")
    recording_keys = sorted(set(by_scorer[reference]) & set(by_scorer[comparator]))
    paired_values: dict[tuple[str, str], list[tuple[float, float]]] = {}
    for key in recording_keys:
        participant = key[:2]
        paired_values.setdefault(participant, []).append(
            (by_scorer[reference][key], by_scorer[comparator][key])
        )
    participants = sorted(paired_values)
    if len(participants) < 2:
        raise ValueError("at least two paired participants are required")
    reference_values = np.asarray(
        [np.mean([pair[0] for pair in paired_values[key]]) for key in participants]
    )
    comparator_values = np.asarray(
        [np.mean([pair[1] for pair in paired_values[key]]) for key in participants]
    )
    differences = reference_values - comparator_values
    numerical_zero = np.finfo(np.float64).eps * 8
    if np.all(np.abs(differences) <= numerical_zero):
        statistic, p_value = 0.0, 1.0
    else:
        result = wilcoxon(differences, alternative="two-sided", zero_method="wilcox")
        statistic, p_value = float(result.statistic), float(result.pvalue)
    ci_low, ci_high = _bootstrap_mean_ci(differences, confidence, bootstrap_samples, seed)
    return PairedComparison(
        scope="pooled" if dataset_id is None else "dataset",
        dataset_id=dataset_id,
        reference=reference,
        comparator=comparator,
        pairs=len(participants),
        reference_mean_mcc=float(np.mean(reference_values)),
        comparator_mean_mcc=float(np.mean(comparator_values)),
        mean_difference=float(np.mean(differences)),
        median_difference=float(np.median(differences)),
        ci_low=ci_low,
        ci_high=ci_high,
        wilcoxon_statistic=statistic,
        p_value=p_value,
    )


def compare_pair(
    scores: Sequence[RecordingScore],
    reference: str,
    comparator: str,
    dataset_id: str | None = None,
    confidence: float = 0.95,
    bootstrap_samples: int = 10_000,
    seed: int = 42,
) -> PairedComparison:
    """Compare participant-level mean MCC values for two scorers.

    Recordings with valid results from both scorers are matched first. Their MCC
    values are then averaged within each participant, which keeps every participant
    equally weighted regardless of their number of recordings.
    """
    if not is_finite_real(confidence) or not 0 < confidence < 1:
        raise ValueError("confidence must be between zero and one")
    if reference == comparator:
        raise ValueError("reference and comparator must be different")
    by_scorer = _recording_mcc_by_scorer(scores, dataset_id)
    return _compare_participant_means(
        by_scorer,
        reference,
        comparator,
        dataset_id,
        confidence,
        bootstrap_samples,
        seed,
    )


def _holm_adjust(comparisons: Sequence[PairedComparison]) -> tuple[PairedComparison, ...]:
    ordered = sorted(enumerate(comparisons), key=lambda item: item[1].p_value)
    adjusted = [0.0] * len(comparisons)
    running = 0.0
    total = len(comparisons)
    for rank, (original_index, comparison) in enumerate(ordered):
        running = max(running, min(1.0, comparison.p_value * (total - rank)))
        adjusted[original_index] = running
    return tuple(
        replace(comparison, p_value_holm=adjusted[index])
        for index, comparison in enumerate(comparisons)
    )


def compare_all_scorers(
    scores: Sequence[RecordingScore],
    scorers: Sequence[str],
    dataset_id: str | None = None,
    seed: int = 42,
    bootstrap_samples: int = 10_000,
) -> tuple[PairedComparison, ...]:
    """Compare each scorer pair and apply Holm correction to the p-values."""
    if (
        isinstance(bootstrap_samples, bool)
        or not isinstance(bootstrap_samples, int)
        or bootstrap_samples < 100
    ):
        raise ValueError("bootstrap samples must be an integer of at least 100")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    scorer_pairs = tuple(combinations(sorted(set(scorers)), 2))
    if not scorer_pairs:
        return ()
    by_scorer = _recording_mcc_by_scorer(scores, dataset_id)
    comparisons = []
    for index, (first, second) in enumerate(scorer_pairs):
        try:
            comparison = _compare_participant_means(
                by_scorer,
                first,
                second,
                dataset_id,
                0.95,
                bootstrap_samples,
                seed + index,
            )
        except ValueError as error:
            if str(error) not in {
                "both scorers need valid results",
                "at least two paired participants are required",
            }:
                raise
            continue
        comparisons.append(comparison)
    return _holm_adjust(comparisons)
