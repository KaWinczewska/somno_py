"""Actigraphy recording model and CSV input/output helpers."""

import hashlib
import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .validation import binary_vector, finite_float_vector, is_finite_real, readonly_copy


@dataclass(frozen=True)
class ActigraphyDataset:
    """A validated sequence of activity samples and binary PSG labels."""

    activity: NDArray[np.float64]
    labels: NDArray[np.int64]
    recording_id: str = "recording"
    participant_id: str = "participant"
    dataset_id: str = "dataset"
    epoch_seconds: float = 30.0

    def __post_init__(self) -> None:
        activity = finite_float_vector(self.activity, "activity")
        labels = binary_vector(self.labels, "labels")
        if len(activity) != len(labels):
            raise ValueError("activity and labels must have equal lengths")
        if len(activity) < 100:
            raise ValueError("dataset must contain at least 100 samples")
        identifiers = {
            "recording_id": self.recording_id,
            "participant_id": self.participant_id,
            "dataset_id": self.dataset_id,
        }
        for name, value in identifiers.items():
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must not be empty")
            object.__setattr__(self, name, value.strip())
        if not is_finite_real(self.epoch_seconds) or self.epoch_seconds <= 0:
            raise ValueError("epoch_seconds must be positive")
        object.__setattr__(self, "epoch_seconds", float(self.epoch_seconds))
        object.__setattr__(self, "activity", readonly_copy(activity, np.dtype(np.float64)))
        object.__setattr__(self, "labels", readonly_copy(labels, np.dtype(np.int64)))


def dataset_fingerprint(dataset: ActigraphyDataset) -> str:
    """Calculate a stable SHA-256 fingerprint of a recording and its metadata."""
    digest = hashlib.sha256()
    metadata = json.dumps(
        {
            "dataset_id": dataset.dataset_id,
            "participant_id": dataset.participant_id,
            "recording_id": dataset.recording_id,
            "epoch_seconds": dataset.epoch_seconds,
        },
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    digest.update(len(metadata).to_bytes(8, "little"))
    digest.update(metadata)
    digest.update(np.asarray(dataset.activity, dtype="<f8").tobytes(order="C"))
    digest.update(np.asarray(dataset.labels, dtype="<i8").tobytes(order="C"))
    return f"sha256:{digest.hexdigest()}"


def load_csv(
    path: str | Path,
    *,
    participant_id: str | None = None,
    recording_id: str | None = None,
    dataset_id: str = "dataset",
    epoch_seconds: float = 30.0,
) -> ActigraphyDataset:
    """Load `activity` and `label` columns from a CSV file."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"dataset not found: {source}")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            rows = np.genfromtxt(
                source,
                delimiter=",",
                names=True,
                dtype=None,
                encoding="utf-8",
            )
    except (IndexError, TypeError, UserWarning, ValueError) as error:
        raise ValueError(f"invalid or empty dataset CSV: {source}") from error
    names = rows.dtype.names or ()
    missing = {"activity", "label"} - set(names)
    if missing:
        raise ValueError(f"missing CSV columns: {', '.join(sorted(missing))}")
    return ActigraphyDataset(
        rows["activity"],
        rows["label"],
        recording_id or source.stem,
        participant_id or source.stem,
        dataset_id,
        epoch_seconds,
    )


def save_csv(dataset: ActigraphyDataset, path: str | Path) -> Path:
    """Save one recording as an activity/label CSV file."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    values = np.column_stack((dataset.activity, dataset.labels))
    np.savetxt(
        destination,
        values,
        delimiter=",",
        header="activity,label",
        comments="",
        fmt=["%.17g", "%d"],
    )
    return destination


def generate_demo_dataset(
    samples: int = 960, seed: int = 42, epoch_seconds: float = 30.0
) -> ActigraphyDataset:
    """Generate a deterministic signal with sleep blocks and transition noise."""
    if isinstance(samples, bool) or not isinstance(samples, int) or samples < 100:
        raise ValueError("samples must be an integer of at least 100")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    rng = np.random.default_rng(seed)
    time = np.arange(samples)
    cycle = np.sin(2 * np.pi * time / max(100, samples // 2))
    labels = (cycle > -0.15).astype(int)
    baseline = np.where(labels == 1, 1.2, 0.2)
    bursts = (rng.random(samples) < np.where(labels == 1, 0.12, 0.025)) * rng.gamma(2, 0.7, samples)
    activity = np.clip(baseline + bursts + rng.normal(0, 0.16, samples), 0, None)
    identifier = f"demo-seed-{seed}"
    return ActigraphyDataset(
        activity,
        labels,
        identifier,
        identifier,
        "synthetic",
        epoch_seconds,
    )
