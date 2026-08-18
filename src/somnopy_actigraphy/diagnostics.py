"""Plots used to inspect a configured digital filter."""

from pathlib import Path

import numpy as np

from .filters import IIRFilterSpec


def write_filter_diagnostics(spec: IIRFilterSpec, output_dir: str | Path) -> tuple[Path, ...]:
    """Save frequency-response and time-response plots for a filter."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    frequency, magnitude = spec.frequency_response()
    response_path = output / f"{spec.family.value}_frequency_response.png"
    figure, axis = plt.subplots(figsize=(9, 5))
    axis.plot(frequency, magnitude)
    axis.axvline(spec.passband_hz, color="#0f766e", linestyle="--", label="Passband")
    axis.axvline(spec.stopband_hz, color="#b91c1c", linestyle="--", label="Stopband")
    axis.set(xlabel="Frequency [Hz]", ylabel="Magnitude [dB]", ylim=(-120, 5))
    axis.legend()
    figure.tight_layout()
    figure.savefig(response_path, dpi=160)
    plt.close(figure)

    samples = max(256, spec.minimum_samples * 8)
    epochs = np.arange(samples)
    impulse = np.zeros(samples)
    impulse[0] = 1
    step = np.ones(samples)
    impulse_response, _ = spec.apply_causal(impulse)
    step_response, _ = spec.apply_causal(step)
    time_hours = epochs / spec.sample_rate_hz / 3_600
    time_path = output / f"{spec.family.value}_time_response.png"
    figure, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    axes[0].plot(time_hours, impulse_response)
    axes[0].set_ylabel("Impulse response")
    axes[1].plot(time_hours, step_response)
    axes[1].set(xlabel="Time [h]", ylabel="Step response")
    figure.tight_layout()
    figure.savefig(time_path, dpi=160)
    plt.close(figure)
    return response_path, time_path
