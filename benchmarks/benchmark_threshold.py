"""Compare exact threshold selection with a 200-value threshold grid."""

import argparse
import json
import platform
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import matthews_corrcoef

from somnopy_actigraphy.model import optimal_mcc_threshold

ThresholdFunction = Callable[[NDArray[np.float64], NDArray[np.int64]], float]


def grid_threshold(values: NDArray[np.float64], labels: NDArray[np.int64]) -> float:
    candidates = np.linspace(float(values.min()), float(values.max()), 200)
    scores = [matthews_corrcoef(labels, values >= candidate) for candidate in candidates]
    return float(candidates[int(np.argmax(scores))])


def measure(
    function: ThresholdFunction,
    values: NDArray[np.float64],
    labels: NDArray[np.int64],
    repeats: int,
) -> tuple[float, float]:
    function(values[:1_000], labels[:1_000])
    durations: list[float] = []
    threshold = 0.0
    for _ in range(repeats):
        started = perf_counter()
        threshold = function(values, labels)
        durations.append(perf_counter() - started)
    return median(durations), float(matthews_corrcoef(labels, values >= threshold))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--include-million", action="store_true")
    parser.add_argument("--json-output", type=Path)
    parser.add_argument("--machine-label", help="Optional human-readable CPU or host label")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.repeats < 1:
        raise SystemExit("--repeats must be positive")
    print(f"Python {platform.python_version()}, NumPy {np.__version__}, repeats={args.repeats}")
    output = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": 42,
        "repeats": args.repeats,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "machine": platform.machine(),
            "machine_label": args.machine_label,
            "platform": platform.platform(),
        },
        "results": [],
    }
    sample_counts = [10_000, 100_000]
    if args.include_million:
        sample_counts.append(1_000_000)
    rng = np.random.default_rng(42)
    for sample_count in sample_counts:
        values = rng.normal(size=sample_count)
        labels = np.asarray(
            values + rng.normal(scale=1.5, size=sample_count) > 0,
            dtype=np.int64,
        )
        exact_time, exact_mcc = measure(optimal_mcc_threshold, values, labels, args.repeats)
        grid_time, grid_mcc = measure(grid_threshold, values, labels, args.repeats)
        if exact_mcc + 1e-12 < grid_mcc:
            raise RuntimeError("exact optimizer returned a worse threshold than the grid")
        output["results"].append(
            {
                "samples": sample_count,
                "exact_seconds": exact_time,
                "grid_200_seconds": grid_time,
                "speedup": grid_time / exact_time,
                "exact_mcc": exact_mcc,
                "grid_200_mcc": grid_mcc,
            }
        )
        print(
            f"n={sample_count:>9,}  exact={exact_time:.4f}s  grid={grid_time:.4f}s  "
            f"speedup={grid_time / exact_time:>6.1f}x  exact_mcc={exact_mcc:.5f}  "
            f"grid_mcc={grid_mcc:.5f}"
        )
    if args.json_output is not None:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(
            json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
