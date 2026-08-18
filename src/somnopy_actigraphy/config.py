"""Configuration for the compact train/test experiment."""

from dataclasses import asdict, dataclass

from .validation import is_finite_real


@dataclass(frozen=True)
class ExperimentConfig:
    """Configuration shared by training, evaluation and reporting."""

    sample_rate_hz: float = 1 / 30
    cutoff_hz: float = 1 / 300
    filter_order: int = 4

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
        object.__setattr__(self, "sample_rate_hz", float(self.sample_rate_hz))
        object.__setattr__(self, "cutoff_hz", float(self.cutoff_hz))

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)
