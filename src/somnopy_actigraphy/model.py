"""Threshold-based sleep/wake classifier and fitting functions."""

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from numpy.typing import NDArray
from scipy.signal import butter, sosfiltfilt

from .validation import binary_vector, finite_float_vector, is_finite_real

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


def optimal_mcc_threshold(values: NDArray[np.generic], labels: NDArray[np.generic]) -> float:
    """Return the exact threshold that maximizes MCC for `value >= threshold`.

    Values are sorted once. Cumulative confusion-matrix counts then evaluate every
    distinct threshold in O(n log n) time without materializing an n by k prediction
    matrix. If several thresholds have the same score, the highest one is selected.
    """
    scores = finite_float_vector(values, "values")
    targets = binary_vector(labels, "labels")
    if len(targets) != len(scores):
        raise ValueError("labels must match values")
    if len(np.unique(targets)) != 2:
        raise ValueError("labels must contain both classes")

    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    sorted_targets = targets[order]
    group_ends = np.r_[np.flatnonzero(np.diff(sorted_scores)), len(scores) - 1]

    predicted_positive = group_ends + 1
    true_positive = np.cumsum(sorted_targets)[group_ends]
    false_positive = predicted_positive - true_positive
    positives = int(targets.sum())
    negatives = len(targets) - positives
    false_negative = positives - true_positive
    true_negative = negatives - false_positive

    tp = true_positive.astype(np.float64)
    tn = true_negative.astype(np.float64)
    fp = false_positive.astype(np.float64)
    fn = false_negative.astype(np.float64)
    numerator = tp * tn - fp * fn
    denominator = np.sqrt(
        predicted_positive.astype(np.float64) * float(positives) * float(negatives) * (tn + fn)
    )
    mcc = np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator, dtype=np.float64),
        where=denominator != 0,
    )
    best_index = int(np.argmax(mcc))
    if mcc[best_index] <= 0:
        all_negative_threshold = np.nextafter(sorted_scores[0], np.inf)
        if np.isfinite(all_negative_threshold):
            return float(all_negative_threshold)
    return float(sorted_scores[group_ends[best_index]])


def _optimal_macro_mcc_threshold(
    value_sequences: Sequence[NDArray[np.generic]],
    label_sequences: Sequence[NDArray[np.generic]],
) -> tuple[float, float]:
    """Return the best threshold and its mean per-recording MCC."""
    if len(value_sequences) == 0 or len(value_sequences) != len(label_sequences):
        raise ValueError("value_sequences and label_sequences must be non-empty and match")

    event_thresholds: list[FloatArray] = []
    event_deltas: list[FloatArray] = []
    maximum = -np.inf

    for index, (values, labels) in enumerate(zip(value_sequences, label_sequences, strict=True)):
        scores = finite_float_vector(values, f"value_sequences[{index}]")
        targets = binary_vector(labels, f"label_sequences[{index}]")
        if len(scores) != len(targets):
            raise ValueError("each label sequence must match its value sequence")
        if len(np.unique(targets)) != 2:
            raise ValueError(f"label_sequences[{index}] must contain both classes")

        order = np.argsort(-scores, kind="stable")
        sorted_scores = scores[order]
        sorted_targets = targets[order]
        group_ends = np.r_[np.flatnonzero(np.diff(sorted_scores)), len(scores) - 1]

        predicted_positive = group_ends + 1
        true_positive = np.cumsum(sorted_targets, dtype=np.int64)[group_ends]
        false_positive = predicted_positive - true_positive
        positives = int(targets.sum())
        negatives = len(targets) - positives
        false_negative = positives - true_positive
        true_negative = negatives - false_positive

        tp = true_positive.astype(np.float64)
        tn = true_negative.astype(np.float64)
        fp = false_positive.astype(np.float64)
        fn = false_negative.astype(np.float64)
        numerator = tp * tn - fp * fn
        denominator = np.sqrt(
            predicted_positive.astype(np.float64) * float(positives) * float(negatives) * (tn + fn)
        )
        mcc = np.divide(
            numerator,
            denominator,
            out=np.zeros_like(numerator, dtype=np.float64),
            where=denominator != 0,
        )

        # Lowering the global threshold changes this recording only at its own
        # observed values, so store MCC changes rather than full prediction vectors.
        event_thresholds.append(np.asarray(sorted_scores[group_ends], dtype=np.float64))
        event_deltas.append(np.diff(np.r_[0.0, mcc]))
        maximum = max(maximum, float(sorted_scores[0]))

    # Merge all recording-level changes in descending threshold order. Their
    # cumulative sum is the macro MCC at every distinct global boundary.
    thresholds = np.concatenate(event_thresholds)
    deltas = np.concatenate(event_deltas)
    order = np.argsort(-thresholds, kind="stable")
    sorted_thresholds = thresholds[order]
    sorted_deltas = deltas[order]
    group_ends = np.r_[np.flatnonzero(np.diff(sorted_thresholds)), len(thresholds) - 1]
    macro_mcc = np.cumsum(sorted_deltas, dtype=np.float64)[group_ends] / len(value_sequences)
    macro_mcc[np.isclose(macro_mcc, 0.0, rtol=0.0, atol=1e-15)] = 0.0

    best_score = float(np.max(macro_mcc))
    best_index = int(np.flatnonzero(np.isclose(macro_mcc, best_score, rtol=1e-12, atol=1e-15))[0])
    if best_score <= 0:
        all_negative_threshold = np.nextafter(maximum, np.inf)
        if np.isfinite(all_negative_threshold):
            return float(all_negative_threshold), 0.0
    return (
        float(sorted_thresholds[group_ends[best_index]]),
        float(macro_mcc[best_index]),
    )


def optimal_macro_mcc_threshold(
    value_sequences: Sequence[NDArray[np.generic]],
    label_sequences: Sequence[NDArray[np.generic]],
) -> float:
    """Return the threshold with the highest mean per-recording MCC.

    Every distinct value is considered exactly once. Each recording contributes
    equally to the objective, regardless of its number of samples. Ties are broken
    in favour of the highest threshold.
    """
    threshold, _ = _optimal_macro_mcc_threshold(value_sequences, label_sequences)
    return threshold


@dataclass(frozen=True)
class SleepWakeClassifier:
    """Zero-phase low-pass filter followed by an activity threshold."""

    sample_rate_hz: float
    cutoff_hz: float
    filter_order: int
    threshold: float

    def __post_init__(self) -> None:
        if not is_finite_real(self.sample_rate_hz) or self.sample_rate_hz <= 0:
            raise ValueError("sample_rate_hz must be positive")
        if not is_finite_real(self.cutoff_hz) or not 0 < self.cutoff_hz < self.sample_rate_hz / 2:
            raise ValueError("cutoff_hz must be between zero and the Nyquist frequency")
        if (
            isinstance(self.filter_order, bool)
            or not isinstance(self.filter_order, int)
            or not 1 <= self.filter_order <= 12
        ):
            raise ValueError("filter_order must be an integer between 1 and 12")
        if not is_finite_real(self.threshold):
            raise ValueError("threshold must be finite")
        object.__setattr__(self, "sample_rate_hz", float(self.sample_rate_hz))
        object.__setattr__(self, "cutoff_hz", float(self.cutoff_hz))
        object.__setattr__(self, "threshold", float(self.threshold))

    @cached_property
    def _sos(self) -> FloatArray:
        coefficients = np.asarray(
            butter(
                self.filter_order,
                self.cutoff_hz,
                btype="lowpass",
                fs=self.sample_rate_hz,
                output="sos",
            ),
            dtype=np.float64,
        )
        coefficients.setflags(write=False)
        return coefficients

    @property
    def sos(self) -> FloatArray:
        """Return a defensive copy of the cached filter coefficients."""
        coefficients = np.array(self._sos, copy=True, order="C")
        coefficients.setflags(write=False)
        return coefficients

    @property
    def minimum_samples(self) -> int:
        """Return the shortest input accepted by the configured filter."""
        zeros_at_origin = int((self._sos[:, 2] == 0).sum())
        poles_at_origin = int((self._sos[:, 5] == 0).sum())
        pad_length = 3 * (2 * len(self._sos) + 1 - min(zeros_at_origin, poles_at_origin))
        return pad_length + 1

    def transform(self, activity: NDArray[np.generic]) -> FloatArray:
        """Apply zero-phase filtering to an activity sequence."""
        values = finite_float_vector(activity, "activity")
        try:
            coefficients = np.array(self._sos, copy=True, order="C")
            with np.errstate(over="ignore", invalid="ignore"):
                filtered = np.asarray(sosfiltfilt(coefficients, values), dtype=np.float64)
        except ValueError as error:
            raise ValueError("activity is too short for the configured filter") from error
        if not np.isfinite(filtered).all():
            raise ValueError("filter output contains non-finite values")
        return filtered

    def predict_transformed(self, filtered_activity: NDArray[np.generic]) -> IntArray:
        """Classify an already filtered activity sequence."""
        values = finite_float_vector(filtered_activity, "filtered_activity")
        return np.asarray(values >= self.threshold, dtype=np.int64)

    def predict(self, activity: NDArray[np.generic]) -> IntArray:
        """Filter activity and return binary sleep/wake predictions."""
        return self.predict_transformed(self.transform(activity))


def fit_classifier(
    activity: NDArray[np.generic],
    labels: NDArray[np.generic],
    sample_rate_hz: float,
    cutoff_hz: float,
    filter_order: int,
) -> SleepWakeClassifier:
    """Fit a Butterworth classifier to one activity sequence."""
    template = SleepWakeClassifier(sample_rate_hz, cutoff_hz, filter_order, 0.0)
    filtered = template.transform(activity)
    threshold = optimal_mcc_threshold(filtered, labels)
    return SleepWakeClassifier(sample_rate_hz, cutoff_hz, filter_order, threshold)


def fit_classifier_many(
    activity_sequences: Sequence[NDArray[np.generic]],
    label_sequences: Sequence[NDArray[np.generic]],
    sample_rate_hz: float,
    cutoff_hz: float,
    filter_order: int,
) -> SleepWakeClassifier:
    """Fit one threshold that maximizes mean MCC across filtered recordings."""
    if len(activity_sequences) == 0 or len(activity_sequences) != len(label_sequences):
        raise ValueError("activity_sequences and label_sequences must be non-empty and match")
    template = SleepWakeClassifier(sample_rate_hz, cutoff_hz, filter_order, 0.0)
    filtered_parts: list[FloatArray] = []
    label_parts: list[IntArray] = []
    for activity, labels in zip(activity_sequences, label_sequences, strict=True):
        filtered = template.transform(activity)
        targets = binary_vector(labels, "labels")
        if len(filtered) != len(targets):
            raise ValueError("each label sequence must match its activity sequence")
        filtered_parts.append(filtered)
        label_parts.append(targets)
    threshold = optimal_macro_mcc_threshold(filtered_parts, label_parts)
    return SleepWakeClassifier(sample_rate_hz, cutoff_hz, filter_order, threshold)
