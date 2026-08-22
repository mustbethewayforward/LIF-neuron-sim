"""Reusable injected-current waveforms for LIF experiments."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from .lif_neuron import CurrentFunction


def constant_current(amplitude_na: float) -> CurrentFunction:
    """Return a current function with a constant amplitude in nA."""

    if not np.isfinite(amplitude_na):
        raise ValueError("amplitude_na must be finite")

    def current(time_ms: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.full_like(time_ms, amplitude_na, dtype=float)

    return current


def pulse_current(
    amplitude_na: float, start_ms: float, stop_ms: float
) -> CurrentFunction:
    """Return a rectangular pulse active on ``start_ms <= t < stop_ms``."""

    if not np.isfinite(amplitude_na):
        raise ValueError("amplitude_na must be finite")
    if start_ms < 0 or stop_ms <= start_ms:
        raise ValueError("pulse bounds must satisfy 0 <= start_ms < stop_ms")

    def current(time_ms: NDArray[np.float64]) -> NDArray[np.float64]:
        is_active = (time_ms >= start_ms) & (time_ms < stop_ms)
        return np.where(is_active, amplitude_na, 0.0)

    return current


def piecewise_constant_current(
    segments: Sequence[tuple[float, float, float]],
) -> CurrentFunction:
    """Return non-overlapping constant-current segments.

    Each tuple is ``(start_ms, stop_ms, amplitude_na)``. Times not covered by
    a segment receive zero current.
    """

    ordered_segments = sorted(segments, key=lambda segment: segment[0])
    previous_stop = 0.0
    for start_ms, stop_ms, amplitude_na in ordered_segments:
        if start_ms < previous_stop or start_ms < 0 or stop_ms <= start_ms:
            raise ValueError("segments must be non-overlapping with valid bounds")
        if not np.isfinite(amplitude_na):
            raise ValueError("segment amplitudes must be finite")
        previous_stop = stop_ms

    def current(time_ms: NDArray[np.float64]) -> NDArray[np.float64]:
        values_na = np.zeros_like(time_ms, dtype=float)
        for start_ms, stop_ms, amplitude_na in ordered_segments:
            mask = (time_ms >= start_ms) & (time_ms < stop_ms)
            values_na[mask] = amplitude_na
        return values_na

    return current

