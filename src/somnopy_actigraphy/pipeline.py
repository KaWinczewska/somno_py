"""Train/test pipeline for the compact holdout experiment."""

from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, matthews_corrcoef

from .config import ExperimentConfig
from .dataset import ActigraphyDataset, dataset_fingerprint
from .model import SleepWakeClassifier, fit_classifier_many
from .validation import binary_vector, is_finite_real, readonly_copy


@dataclass(frozen=True)
class EvaluationResult:
    """Classification metrics for a held-out recording."""

    mcc: float
    accuracy: float
    balanced_accuracy: float
    kappa: float
    sensitivity: float
    specificity: float
    majority_baseline_accuracy: float
    true_negative: int
    false_positive: int
    false_negative: int
    true_positive: int
    test_samples: int

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


@dataclass(frozen=True)
class ExperimentResult:
    """Fitted model, predictions and evaluation from one holdout run."""

    model: SleepWakeClassifier
    evaluation: EvaluationResult
    training_recording_ids: tuple[str, ...]
    training_fingerprints: tuple[str, ...]
    test_recording_id: str
    test_fingerprint: str
    expected: NDArray[np.int64]
    prediction: NDArray[np.int64]
    filtered_activity: NDArray[np.float64]


def _require_both_classes(labels: NDArray[np.int64], segment: str) -> None:
    if len(np.unique(labels)) != 2:
        raise ValueError(f"{segment} data must contain both sleep and wake labels")


def evaluate_predictions(
    expected: NDArray[np.generic],
    prediction: NDArray[np.generic],
    majority_baseline_accuracy: float,
) -> EvaluationResult:
    """Calculate binary classification metrics for one prediction vector."""
    if not is_finite_real(majority_baseline_accuracy) or not 0 <= majority_baseline_accuracy <= 1:
        raise ValueError("majority_baseline_accuracy must be between zero and one")
    actual = binary_vector(expected, "expected")
    predicted = binary_vector(prediction, "prediction")
    if len(actual) != len(predicted):
        raise ValueError("expected and prediction must have equal lengths")
    _require_both_classes(actual, "test")
    tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[0, 1]).ravel()
    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)
    return EvaluationResult(
        mcc=float(matthews_corrcoef(actual, predicted)),
        accuracy=float(accuracy_score(actual, predicted)),
        balanced_accuracy=float((sensitivity + specificity) / 2),
        kappa=float(cohen_kappa_score(actual, predicted)),
        sensitivity=float(sensitivity),
        specificity=float(specificity),
        majority_baseline_accuracy=float(majority_baseline_accuracy),
        true_negative=int(tn),
        false_positive=int(fp),
        false_negative=int(fn),
        true_positive=int(tp),
        test_samples=len(actual),
    )


def run_experiment(
    training_recordings: Sequence[ActigraphyDataset],
    test_recording: ActigraphyDataset,
    config: ExperimentConfig,
) -> ExperimentResult:
    """Fit on complete recordings and evaluate on a held-out participant."""
    training = tuple(training_recordings)
    if not training:
        raise ValueError("at least one training recording is required")
    training_identities = [(item.dataset_id, item.recording_id) for item in training]
    if len(training_identities) != len(set(training_identities)):
        raise ValueError("training recording identifiers must be unique within each dataset")
    test_identity = (test_recording.dataset_id, test_recording.recording_id)
    if test_identity in training_identities:
        raise ValueError("test recording must not occur in the training recordings")
    training_participants = {
        (recording.dataset_id, recording.participant_id) for recording in training
    }
    test_participant = (test_recording.dataset_id, test_recording.participant_id)
    if test_participant in training_participants:
        raise ValueError("test participant must not occur in the training recordings")

    template = SleepWakeClassifier(
        config.sample_rate_hz, config.cutoff_hz, config.filter_order, 0.0
    )
    required_samples = template.minimum_samples
    all_recordings = (*training, test_recording)
    expected_epoch_seconds = 1 / config.sample_rate_hz
    incompatible_epochs = [
        recording.recording_id
        for recording in all_recordings
        if not np.isclose(recording.epoch_seconds, expected_epoch_seconds)
    ]
    if incompatible_epochs:
        raise ValueError(
            "recording epoch does not match sample rate: " + ", ".join(sorted(incompatible_epochs))
        )
    too_short = [
        recording.recording_id
        for recording in all_recordings
        if len(recording.activity) < required_samples
    ]
    if too_short:
        raise ValueError(
            f"recordings must contain at least {required_samples} samples for filter order "
            f"{config.filter_order}: {', '.join(too_short)}"
        )

    training_labels = np.concatenate([recording.labels for recording in training])
    _require_both_classes(training_labels, "training")
    _require_both_classes(test_recording.labels, "test")
    model = fit_classifier_many(
        [recording.activity for recording in training],
        [recording.labels for recording in training],
        config.sample_rate_hz,
        config.cutoff_hz,
        config.filter_order,
    )
    filtered = model.transform(test_recording.activity)
    prediction = model.predict_transformed(filtered)
    training_majority = int(np.mean(training_labels) >= 0.5)
    baseline_accuracy = float(np.mean(test_recording.labels == training_majority))
    evaluation = evaluate_predictions(test_recording.labels, prediction, baseline_accuracy)
    return ExperimentResult(
        model=model,
        evaluation=evaluation,
        training_recording_ids=tuple(recording.recording_id for recording in training),
        training_fingerprints=tuple(dataset_fingerprint(recording) for recording in training),
        test_recording_id=test_recording.recording_id,
        test_fingerprint=dataset_fingerprint(test_recording),
        expected=readonly_copy(test_recording.labels, np.dtype(np.int64)),
        prediction=readonly_copy(prediction, np.dtype(np.int64)),
        filtered_activity=readonly_copy(filtered, np.dtype(np.float64)),
    )
