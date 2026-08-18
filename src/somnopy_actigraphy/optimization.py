"""Multi-start optimization of IIR filter parameters."""

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from time import perf_counter

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import Bounds, minimize
from scipy.stats import qmc

from .dataset import ActigraphyDataset
from .filters import FilterFamily, IIRFilterSpec, IIRThresholdClassifier
from .model import _optimal_macro_mcc_threshold
from .validation import is_finite_real


@dataclass(frozen=True)
class IIRSearchSpace:
    """Bounds used when searching for IIR filter parameters."""

    passband_hz: tuple[float, float]
    transition_hz: tuple[float, float]
    passband_loss_db: tuple[float, float] = (0.1, 10.0)
    attenuation_gap_db: tuple[float, float] = (1.0, 50.0)

    def __post_init__(self) -> None:
        for name, interval in asdict(self).items():
            if (
                not isinstance(interval, tuple)
                or len(interval) != 2
                or not all(is_finite_real(value) for value in interval)
                or not 0 < interval[0] < interval[1]
            ):
                raise ValueError(f"{name} must be a positive increasing interval")
            object.__setattr__(self, name, (float(interval[0]), float(interval[1])))

    @classmethod
    def for_sample_rate(cls, sample_rate_hz: float) -> "IIRSearchSpace":
        if not is_finite_real(sample_rate_hz) or sample_rate_hz <= 0:
            raise ValueError("sample_rate_hz must be positive and finite")
        nyquist = sample_rate_hz / 2
        return cls(
            passband_hz=(nyquist / 2_000, nyquist * 0.4),
            transition_hz=(nyquist / 100, nyquist * 0.4),
        )

    @property
    def lower(self) -> NDArray[np.float64]:
        return np.asarray([interval[0] for interval in asdict(self).values()])

    @property
    def upper(self) -> NDArray[np.float64]:
        return np.asarray([interval[1] for interval in asdict(self).values()])

    def decode(
        self,
        vector: NDArray[np.generic],
        family: FilterFamily,
        sample_rate_hz: float,
    ) -> IIRFilterSpec:
        passband, transition, passband_loss, attenuation_gap = np.asarray(vector, dtype=float)
        return IIRFilterSpec(
            family=family,
            sample_rate_hz=sample_rate_hz,
            passband_hz=float(passband),
            stopband_hz=float(passband + transition),
            passband_loss_db=float(passband_loss),
            stopband_attenuation_db=float(passband_loss + attenuation_gap),
        )


@dataclass(frozen=True)
class OptimizationConfig:
    """Settings for a multi-start filter optimization."""

    family: FilterFamily = FilterFamily.ELLIPTIC
    restarts: int = 20
    max_iterations: int = 200
    jobs: int = 1
    seed: int = 42

    def __post_init__(self) -> None:
        if not isinstance(self.family, FilterFamily):
            raise ValueError("family must be a FilterFamily")
        for name in ("restarts", "max_iterations", "jobs"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be an integer of at least 1")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")


@dataclass(frozen=True)
class RestartResult:
    """Outcome and diagnostics from one optimizer restart."""

    restart: int
    initial_parameters: tuple[float, ...]
    parameters: tuple[float, ...]
    score: float
    evaluations: int
    invalid_evaluations: int
    duration_seconds: float
    converged: bool
    message: str


@dataclass(frozen=True)
class FilterOptimizationResult:
    """Best fitted filter together with all restart results."""

    filter_spec: IIRFilterSpec
    threshold: float
    training_mcc: float
    best_restart: int
    restarts: tuple[RestartResult, ...]

    @property
    def classifier(self) -> IIRThresholdClassifier:
        return IIRThresholdClassifier(self.filter_spec, self.threshold)

    def to_dict(self) -> dict[str, object]:
        return {
            "filter": self.filter_spec.to_dict(),
            "threshold": self.threshold,
            "training_mcc": self.training_mcc,
            "best_restart": self.best_restart,
            "restarts": [asdict(restart) for restart in self.restarts],
        }


class _Objective:
    def __init__(
        self,
        recordings: Sequence[ActigraphyDataset],
        search_space: IIRSearchSpace,
        family: FilterFamily,
        sample_rate_hz: float,
    ) -> None:
        self.recordings = tuple(recordings)
        self.labels = tuple(recording.labels for recording in self.recordings)
        self.search_space = search_space
        self.family = family
        self.sample_rate_hz = sample_rate_hz
        self.evaluations = 0
        self.invalid_evaluations = 0

    def __call__(self, vector: NDArray[np.float64]) -> float:
        self.evaluations += 1
        try:
            spec = self.search_space.decode(vector, self.family, self.sample_rate_hz)
            filtered = [spec.apply_offline(recording.activity) for recording in self.recordings]
            _, mean_score = _optimal_macro_mcc_threshold(filtered, self.labels)
            return -mean_score if np.isfinite(mean_score) else 1.0
        except (ValueError, OverflowError, FloatingPointError):
            self.invalid_evaluations += 1
            return 1.0


def _sample_initial_points(
    search_space: IIRSearchSpace, restarts: int, seed: int
) -> NDArray[np.float64]:
    sampler = qmc.LatinHypercube(d=4, seed=seed)
    return qmc.scale(sampler.random(restarts), search_space.lower, search_space.upper)


def optimize_iir_filter(
    recordings: Sequence[ActigraphyDataset],
    sample_rate_hz: float,
    config: OptimizationConfig | None = None,
    search_space: IIRSearchSpace | None = None,
) -> FilterOptimizationResult:
    """Run deterministic multi-start optimization over an IIR parameter space."""
    if (
        isinstance(sample_rate_hz, bool)
        or not isinstance(sample_rate_hz, (int, float, np.integer, np.floating))
        or not np.isfinite(sample_rate_hz)
        or sample_rate_hz <= 0
    ):
        raise ValueError("sample_rate_hz must be positive and finite")
    training = tuple(recordings)
    if not training:
        raise ValueError("at least one training recording is required")
    identities = [(recording.dataset_id, recording.recording_id) for recording in training]
    if len(identities) != len(set(identities)):
        raise ValueError("recording identifiers must be unique within each dataset")
    one_class = [
        recording.recording_id for recording in training if len(np.unique(recording.labels)) != 2
    ]
    if one_class:
        raise ValueError(
            "training recordings must contain both sleep and wake labels: " + ", ".join(one_class)
        )
    expected_epoch = 1 / sample_rate_hz
    incompatible = [
        recording.recording_id
        for recording in training
        if not np.isclose(recording.epoch_seconds, expected_epoch)
    ]
    if incompatible:
        raise ValueError(f"recording epoch does not match sample rate: {', '.join(incompatible)}")
    settings = config or OptimizationConfig()
    space = search_space or IIRSearchSpace.for_sample_rate(sample_rate_hz)
    starts = _sample_initial_points(space, settings.restarts, settings.seed)
    bounds = Bounds(space.lower, space.upper)

    def run_restart(item: tuple[int, NDArray[np.float64]]) -> RestartResult:
        restart, initial = item
        objective = _Objective(training, space, settings.family, sample_rate_hz)
        started = perf_counter()
        result = minimize(
            objective,
            initial,
            method="Powell",
            bounds=bounds,
            options={"maxiter": settings.max_iterations, "disp": False},
        )
        return RestartResult(
            restart=restart,
            initial_parameters=tuple(float(value) for value in initial),
            parameters=tuple(float(value) for value in result.x),
            score=float(-result.fun),
            evaluations=objective.evaluations,
            invalid_evaluations=objective.invalid_evaluations,
            duration_seconds=perf_counter() - started,
            converged=bool(result.success),
            message=str(result.message),
        )

    indexed_starts = list(enumerate(starts))
    if settings.jobs == 1:
        restart_results = tuple(run_restart(item) for item in indexed_starts)
    else:
        with ThreadPoolExecutor(max_workers=settings.jobs) as executor:
            restart_results = tuple(executor.map(run_restart, indexed_starts))
    best = max(restart_results, key=lambda result: (result.score, -result.restart))
    best_spec = space.decode(np.asarray(best.parameters), settings.family, sample_rate_hz)
    filtered = [best_spec.apply_offline(recording.activity) for recording in training]
    threshold, training_mcc = _optimal_macro_mcc_threshold(
        filtered,
        [recording.labels for recording in training],
    )
    return FilterOptimizationResult(
        filter_spec=best_spec,
        threshold=threshold,
        training_mcc=training_mcc,
        best_restart=best.restart,
        restarts=restart_results,
    )
