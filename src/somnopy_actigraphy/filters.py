"""IIR filter definitions and filtering operations."""

import warnings
from dataclasses import asdict, dataclass
from enum import Enum
from functools import cached_property

import numpy as np
from numpy.typing import NDArray
from scipy.signal import iirdesign, sosfilt, sosfiltfilt, sosfreqz

from .validation import finite_float_vector, is_finite_real


class FilterFamily(str, Enum):
    """IIR filter families supported by the package."""

    BUTTERWORTH = "butter"
    CHEBYSHEV_II = "cheby2"
    ELLIPTIC = "ellip"


@dataclass(frozen=True)
class IIRFilterSpec:
    """Physical filter parameters for a low-pass IIR design."""

    family: FilterFamily
    sample_rate_hz: float
    passband_hz: float
    stopband_hz: float
    passband_loss_db: float
    stopband_attenuation_db: float

    def __post_init__(self) -> None:
        if not isinstance(self.family, FilterFamily):
            raise ValueError("family must be a FilterFamily")
        values = (
            self.sample_rate_hz,
            self.passband_hz,
            self.stopband_hz,
            self.passband_loss_db,
            self.stopband_attenuation_db,
        )
        if not all(is_finite_real(value) for value in values):
            raise ValueError("filter parameters must be finite")
        if self.sample_rate_hz <= 0:
            raise ValueError("sample_rate_hz must be positive")
        if not 0 < self.passband_hz < self.stopband_hz < self.sample_rate_hz / 2:
            raise ValueError("frequencies must satisfy 0 < passband < stopband < Nyquist")
        if self.passband_loss_db <= 0:
            raise ValueError("passband_loss_db must be positive")
        if self.stopband_attenuation_db <= self.passband_loss_db:
            raise ValueError("stopband attenuation must exceed passband loss")
        for name in (
            "sample_rate_hz",
            "passband_hz",
            "stopband_hz",
            "passband_loss_db",
            "stopband_attenuation_db",
        ):
            object.__setattr__(self, name, float(getattr(self, name)))

    @cached_property
    def _sos(self) -> NDArray[np.float64]:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", RuntimeWarning)
                coefficients = np.asarray(
                    iirdesign(
                        wp=self.passband_hz,
                        ws=self.stopband_hz,
                        gpass=self.passband_loss_db,
                        gstop=self.stopband_attenuation_db,
                        ftype=self.family.value,
                        output="sos",
                        fs=self.sample_rate_hz,
                    ),
                    dtype=np.float64,
                )
        except (OverflowError, RuntimeWarning, ValueError) as error:
            raise ValueError("filter design failed for the supplied parameters") from error
        if not np.isfinite(coefficients).all():
            raise ValueError("filter design produced non-finite coefficients")
        coefficients.setflags(write=False)
        return coefficients

    @property
    def sos(self) -> NDArray[np.float64]:
        """Return a defensive copy of the cached filter coefficients."""
        coefficients = np.array(self._sos, copy=True, order="C")
        coefficients.setflags(write=False)
        return coefficients

    @property
    def minimum_samples(self) -> int:
        """Return the shortest input accepted by zero-phase filtering."""
        zeros_at_origin = int((self._sos[:, 2] == 0).sum())
        poles_at_origin = int((self._sos[:, 5] == 0).sum())
        return 3 * (2 * len(self._sos) + 1 - min(zeros_at_origin, poles_at_origin)) + 1

    def apply_offline(self, activity: NDArray[np.generic]) -> NDArray[np.float64]:
        """Filter a complete recording forward and backward."""
        values = finite_float_vector(activity, "activity")
        if len(values) < self.minimum_samples:
            raise ValueError(
                f"activity requires at least {self.minimum_samples} samples for this filter"
            )
        coefficients = np.array(self._sos, copy=True, order="C")
        with np.errstate(over="ignore", invalid="ignore"):
            filtered = np.asarray(sosfiltfilt(coefficients, values), dtype=np.float64)
        if not np.isfinite(filtered).all():
            raise ValueError("filter output contains non-finite values")
        return filtered

    def apply_causal(
        self,
        activity: NDArray[np.generic],
        state: NDArray[np.generic] | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Filter a signal once and return output together with final state."""
        values = finite_float_vector(activity, "activity")
        coefficients = np.array(self._sos, copy=True, order="C")
        if state is None:
            initial_state = np.zeros((len(coefficients), 2), dtype=np.float64)
        else:
            try:
                initial_state = np.asarray(state, dtype=np.float64)
            except (TypeError, ValueError) as error:
                raise ValueError("state must contain numeric values") from error
            if initial_state.shape != (len(coefficients), 2):
                raise ValueError(f"state must have shape {(len(coefficients), 2)}")
            if not np.isfinite(initial_state).all():
                raise ValueError("state must contain only finite values")
        with np.errstate(over="ignore", invalid="ignore"):
            filtered, final_state = sosfilt(coefficients, values, zi=initial_state)
        if not np.isfinite(filtered).all() or not np.isfinite(final_state).all():
            raise ValueError("filter output contains non-finite values")
        return np.asarray(filtered), np.asarray(final_state)

    def frequency_response(
        self, points: int = 2_048
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return response frequencies and magnitude in decibels."""
        if isinstance(points, bool) or not isinstance(points, int) or points < 16:
            raise ValueError("points must be an integer of at least 16")
        frequency, response = sosfreqz(self._sos, worN=points, fs=self.sample_rate_hz)
        magnitude_db = 20 * np.log10(np.maximum(np.abs(response), np.finfo(float).tiny))
        if not np.isfinite(magnitude_db).all():
            raise ValueError("frequency response contains non-finite values")
        return np.asarray(frequency), np.asarray(magnitude_db)

    def to_dict(self) -> dict[str, str | float]:
        values = asdict(self)
        values["family"] = self.family.value
        return values


@dataclass(frozen=True)
class IIRThresholdClassifier:
    """Classify filtered activity with one fitted threshold."""

    filter_spec: IIRFilterSpec
    threshold: float

    def __post_init__(self) -> None:
        if not is_finite_real(self.threshold):
            raise ValueError("threshold must be finite")
        object.__setattr__(self, "threshold", float(self.threshold))

    def transform(self, activity: NDArray[np.generic]) -> NDArray[np.float64]:
        return self.filter_spec.apply_offline(activity)

    def predict_transformed(self, filtered: NDArray[np.generic]) -> NDArray[np.int64]:
        values = finite_float_vector(filtered, "filtered")
        return np.asarray(values >= self.threshold, dtype=np.int64)

    def predict(self, activity: NDArray[np.generic]) -> NDArray[np.int64]:
        return self.predict_transformed(self.transform(activity))
