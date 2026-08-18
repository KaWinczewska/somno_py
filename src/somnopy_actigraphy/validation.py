"""Shared validation helpers for numerical arrays."""

from numbers import Real

import numpy as np
from numpy.typing import NDArray


def is_finite_real(value: object) -> bool:
    """Return whether a value is a finite real number, excluding booleans."""
    return not isinstance(value, bool) and isinstance(value, Real) and bool(np.isfinite(value))


def finite_float_vector(values: NDArray[np.generic], name: str) -> NDArray[np.float64]:
    """Convert input to a finite one-dimensional float array."""
    try:
        array = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must contain numeric values") from error
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if array.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains missing or infinite values")
    return array


def binary_vector(values: NDArray[np.generic], name: str) -> NDArray[np.int64]:
    """Convert input to an integer array containing only zero and one."""
    numeric = finite_float_vector(values, name)
    if not np.isin(numeric, [0.0, 1.0]).all():
        raise ValueError(f"{name} must contain only 0 and 1")
    return np.asarray(numeric, dtype=np.int64)


def readonly_copy(values: NDArray[np.generic], dtype: np.dtype) -> NDArray[np.generic]:
    """Return a contiguous read-only copy with the requested dtype."""
    copied = np.array(values, dtype=dtype, copy=True, order="C")
    copied.setflags(write=False)
    return copied
