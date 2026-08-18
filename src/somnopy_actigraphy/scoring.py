"""Common interface and implementations for sleep/wake scorers."""

import csv
import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from .dataset import ActigraphyDataset
from .filters import IIRFilterSpec, IIRThresholdClassifier
from .model import optimal_macro_mcc_threshold
from .validation import binary_vector, is_finite_real, readonly_copy


class Scorer(Protocol):
    """Interface implemented by every benchmark scorer."""

    name: str

    def predict(self, recording: ActigraphyDataset) -> NDArray[np.int64]: ...


@dataclass(frozen=True)
class IIRScorer:
    """Sleep/wake scorer based on an IIR filter and fitted threshold."""

    name: str
    classifier: IIRThresholdClassifier

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("scorer name must not be empty")
        object.__setattr__(self, "name", self.name.strip())

    def predict(self, recording: ActigraphyDataset) -> NDArray[np.int64]:
        expected_epoch = 1 / self.classifier.filter_spec.sample_rate_hz
        if not np.isclose(recording.epoch_seconds, expected_epoch):
            raise ValueError(
                f"recording epoch does not match filter sample rate: {recording.recording_id}"
            )
        return self.classifier.predict(recording.activity)

    @classmethod
    def fit(
        cls,
        recordings: Sequence[ActigraphyDataset],
        filter_spec: IIRFilterSpec,
        name: str | None = None,
    ) -> "IIRScorer":
        training = tuple(recordings)
        if not training:
            raise ValueError("at least one training recording is required")
        expected_epoch = 1 / filter_spec.sample_rate_hz
        incompatible = [
            recording.recording_id
            for recording in training
            if not np.isclose(recording.epoch_seconds, expected_epoch)
        ]
        if incompatible:
            raise ValueError(
                "recording epoch does not match filter sample rate: " + ", ".join(incompatible)
            )
        filtered = [filter_spec.apply_offline(recording.activity) for recording in training]
        threshold = optimal_macro_mcc_threshold(
            filtered,
            [recording.labels for recording in training],
        )
        scorer_name = name or f"iir-{filter_spec.family.value}"
        return cls(scorer_name, IIRThresholdClassifier(filter_spec, threshold))


@dataclass(frozen=True)
class RawThresholdScorer:
    """Baseline scorer that thresholds unfiltered activity."""

    name: str
    threshold: float

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("scorer name must not be empty")
        if not is_finite_real(self.threshold):
            raise ValueError("threshold must be finite")
        object.__setattr__(self, "name", self.name.strip())
        object.__setattr__(self, "threshold", float(self.threshold))

    @classmethod
    def fit(
        cls, recordings: Sequence[ActigraphyDataset], name: str = "raw-threshold"
    ) -> "RawThresholdScorer":
        training = tuple(recordings)
        if not training:
            raise ValueError("at least one training recording is required")
        threshold = optimal_macro_mcc_threshold(
            [recording.activity for recording in training],
            [recording.labels for recording in training],
        )
        return cls(name, threshold)

    def predict(self, recording: ActigraphyDataset) -> NDArray[np.int64]:
        return np.asarray(recording.activity >= self.threshold, dtype=np.int64)


@dataclass(frozen=True)
class MajorityScorer:
    """Baseline scorer that always predicts the training-set majority class."""

    name: str
    label: int

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("scorer name must not be empty")
        if (
            isinstance(self.label, bool)
            or not isinstance(self.label, (int, np.integer))
            or self.label not in {0, 1}
        ):
            raise ValueError("label must be 0 or 1")
        object.__setattr__(self, "name", self.name.strip())
        object.__setattr__(self, "label", int(self.label))

    @classmethod
    def fit(
        cls, recordings: Sequence[ActigraphyDataset], name: str = "majority"
    ) -> "MajorityScorer":
        training = tuple(recordings)
        if not training:
            raise ValueError("at least one training recording is required")
        labels = np.concatenate([recording.labels for recording in training])
        return cls(name, int(np.mean(labels) >= 0.5))

    def predict(self, recording: ActigraphyDataset) -> NDArray[np.int64]:
        return np.full(len(recording.labels), self.label, dtype=np.int64)


@dataclass(frozen=True)
class PrecomputedScorer:
    """Adapter for predictions produced by an external scorer."""

    name: str
    predictions: Mapping[tuple[str, str], NDArray[np.int64]]
    source: str | None = None
    source_fingerprint: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("scorer name must not be empty")
        object.__setattr__(self, "name", self.name.strip())
        if not isinstance(self.predictions, Mapping):
            raise ValueError("predictions must be a mapping")
        copied: dict[tuple[str, str], NDArray[np.int64]] = {}
        for key, value in self.predictions.items():
            if (
                not isinstance(key, tuple)
                or len(key) != 2
                or not all(isinstance(item, str) and item.strip() for item in key)
            ):
                raise ValueError("prediction keys must contain dataset and recording identifiers")
            normalized_key = (key[0].strip(), key[1].strip())
            if normalized_key in copied:
                raise ValueError("prediction identifiers must be unique")
            copied[normalized_key] = readonly_copy(
                binary_vector(value, "prediction"), np.dtype(np.int64)
            )
        object.__setattr__(self, "predictions", MappingProxyType(copied))

    def predict(self, recording: ActigraphyDataset) -> NDArray[np.int64]:
        key = (recording.dataset_id, recording.recording_id)
        if key not in self.predictions:
            raise KeyError(
                f"missing predictions for {recording.dataset_id}/{recording.recording_id}"
            )
        prediction = binary_vector(self.predictions[key], "prediction")
        if len(prediction) != len(recording.labels):
            raise ValueError(f"prediction length does not match {recording.recording_id}")
        return prediction

    @classmethod
    def from_csv(cls, name: str, path: str | Path) -> "PrecomputedScorer":
        """Load long-form rows: dataset_id, recording_id, epoch, prediction."""
        source = Path(path)
        grouped: dict[tuple[str, str], list[tuple[int, int]]] = {}
        with source.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            required = {"dataset_id", "recording_id", "epoch", "prediction"}
            missing = required - set(reader.fieldnames or ())
            if missing:
                raise ValueError(f"missing prediction columns: {', '.join(sorted(missing))}")
            for line_number, row in enumerate(reader, start=2):
                dataset_id = (row["dataset_id"] or "").strip()
                recording_id = (row["recording_id"] or "").strip()
                if not dataset_id or not recording_id:
                    raise ValueError(f"empty prediction identifier on row {line_number}")
                key = (dataset_id, recording_id)
                try:
                    epoch = int(row["epoch"])
                    prediction = int(row["prediction"])
                except (TypeError, ValueError) as error:
                    raise ValueError(f"invalid prediction row {line_number}") from error
                grouped.setdefault(key, []).append((epoch, prediction))
        predictions: dict[tuple[str, str], NDArray[np.int64]] = {}
        for key, rows in grouped.items():
            ordered = sorted(rows)
            epochs = [epoch for epoch, _ in ordered]
            if epochs != list(range(len(ordered))):
                raise ValueError(f"epochs must be contiguous from zero for {key[0]}/{key[1]}")
            predictions[key] = binary_vector(
                np.asarray([prediction for _, prediction in ordered]), "prediction"
            )
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        return cls(name, predictions, str(source.resolve()), f"sha256:{digest}")
