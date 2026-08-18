"""Manifest entries used to organize recordings and dataset splits."""

import csv
from dataclasses import dataclass
from pathlib import Path

from .dataset import ActigraphyDataset, load_csv
from .validation import is_finite_real

VALID_SPLITS = {"train", "validation", "test", "unspecified"}


@dataclass(frozen=True)
class RecordingRef:
    """Location and metadata of one recording listed in a manifest."""

    path: Path
    dataset_id: str
    participant_id: str
    recording_id: str
    split: str
    epoch_seconds: float

    def __post_init__(self) -> None:
        if not isinstance(self.split, str) or self.split not in VALID_SPLITS:
            raise ValueError(f"unknown split: {self.split}")
        try:
            object.__setattr__(self, "path", Path(self.path))
        except TypeError as error:
            raise ValueError("path must be a filesystem path") from error
        identifiers = {
            "dataset_id": self.dataset_id,
            "participant_id": self.participant_id,
            "recording_id": self.recording_id,
        }
        for name, value in identifiers.items():
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must not be empty")
            object.__setattr__(self, name, value.strip())
        if not is_finite_real(self.epoch_seconds) or self.epoch_seconds <= 0:
            raise ValueError("epoch_seconds must be positive")
        object.__setattr__(self, "epoch_seconds", float(self.epoch_seconds))

    def load(self) -> ActigraphyDataset:
        return load_csv(
            self.path,
            participant_id=self.participant_id,
            recording_id=self.recording_id,
            dataset_id=self.dataset_id,
            epoch_seconds=self.epoch_seconds,
        )


@dataclass(frozen=True)
class DatasetManifest:
    """Validated collection of recording references and split assignments."""

    entries: tuple[RecordingRef, ...]

    def __post_init__(self) -> None:
        entries = tuple(self.entries)
        if not entries:
            raise ValueError("manifest must contain at least one recording")
        if not all(isinstance(entry, RecordingRef) for entry in entries):
            raise ValueError("manifest entries must be RecordingRef objects")
        object.__setattr__(self, "entries", entries)
        identities = [(entry.dataset_id, entry.recording_id) for entry in entries]
        if len(identities) != len(set(identities)):
            raise ValueError("recording identifiers must be unique within each dataset")
        paths = [entry.path.resolve() for entry in entries]
        if len(paths) != len(set(paths)):
            raise ValueError("a recording file cannot occur more than once in a manifest")
        participant_splits: dict[tuple[str, str], set[str]] = {}
        for entry in entries:
            key = (entry.dataset_id, entry.participant_id)
            participant_splits.setdefault(key, set()).add(entry.split)
        leaked = [key for key, splits in participant_splits.items() if len(splits) > 1]
        if leaked:
            raise ValueError("a participant cannot occur in multiple manifest splits")

    def select(self, split: str | None = None) -> tuple[RecordingRef, ...]:
        if split is None:
            return self.entries
        if split not in VALID_SPLITS:
            raise ValueError(f"unknown split: {split}")
        return tuple(entry for entry in self.entries if entry.split == split)

    def load(self, split: str | None = None) -> tuple[ActigraphyDataset, ...]:
        return tuple(entry.load() for entry in self.select(split))

    def counts_by_dataset(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for entry in self.entries:
            counts[entry.dataset_id] = counts.get(entry.dataset_id, 0) + 1
        return counts


def load_manifest(path: str | Path) -> DatasetManifest:
    """Read and validate a study manifest from CSV."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"manifest not found: {source}")
    required = {"path", "dataset_id", "participant_id", "recording_id"}
    entries: list[RecordingRef] = []
    with source.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"missing manifest columns: {', '.join(sorted(missing))}")
        for line_number, row in enumerate(reader, start=2):
            empty = [name for name in required if not (row.get(name) or "").strip()]
            if empty:
                raise ValueError(
                    f"empty manifest values on line {line_number}: {', '.join(sorted(empty))}"
                )
            split = (row.get("split") or "unspecified").strip().lower()
            if split not in VALID_SPLITS:
                raise ValueError(f"invalid split on manifest line {line_number}: {split}")
            raw_path = Path(row["path"].strip())
            recording_path = raw_path if raw_path.is_absolute() else source.parent / raw_path
            try:
                epoch_seconds = float(row.get("epoch_seconds") or 30.0)
            except ValueError as error:
                raise ValueError(f"invalid epoch_seconds on manifest line {line_number}") from error
            entries.append(
                RecordingRef(
                    path=recording_path.resolve(),
                    dataset_id=row["dataset_id"].strip(),
                    participant_id=row["participant_id"].strip(),
                    recording_id=row["recording_id"].strip(),
                    split=split,
                    epoch_seconds=epoch_seconds,
                )
            )
    return DatasetManifest(tuple(entries))
