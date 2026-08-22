"""Timestep-sensitivity measurements for the Forward Euler LIF solver."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .currents import constant_current
from .experiments import DEFAULT_PARAMETERS
from .lif_neuron import LIFParameters, SimulationResult, simulate_lif


DEFAULT_TIMESTEPS_MS = (1.0, 0.5, 0.1, 0.05, 0.01)


@dataclass(frozen=True)
class TimestepMetrics:
    """Accuracy and cost measurements for one timestep."""

    dt_ms: float
    number_of_steps: int
    spike_count: int
    spike_count_difference: int
    voltage_rmse_mv: float
    mean_spike_time_error_ms: float
    max_spike_time_error_ms: float
    median_runtime_ms: float


@dataclass(frozen=True)
class TimestepStudy:
    """Complete results from a timestep comparison."""

    simulations: dict[float, SimulationResult]
    metrics: tuple[TimestepMetrics, ...]
    reference_dt_ms: float


def _median_runtime_ms(
    parameters: LIFParameters, duration_ms: float, dt_ms: float, repeats: int
) -> float:
    durations_s: list[float] = []
    current = constant_current(0.25)
    for _ in range(repeats):
        start = perf_counter()
        simulate_lif(parameters, current, duration_ms, dt_ms)
        durations_s.append(perf_counter() - start)
    return 1000.0 * float(np.median(durations_s))


def run_timestep_study(
    timesteps_ms: tuple[float, ...] = DEFAULT_TIMESTEPS_MS,
    reference_dt_ms: float = 0.01,
    duration_ms: float = 200.0,
    parameters: LIFParameters = DEFAULT_PARAMETERS,
    timing_repeats: int = 7,
) -> TimestepStudy:
    """Compare Euler solutions against the solution at ``reference_dt_ms``.

    Spike errors pair events by order, which is meaningful here because every
    tested timestep uses the same constant input. Voltage RMSE includes reset
    discontinuities, so small spike-time shifts can contribute visibly to it.
    The reference is only a fine-grid numerical baseline, not an exact solution.
    """

    if not timesteps_ms:
        raise ValueError("timesteps_ms cannot be empty")
    if reference_dt_ms <= 0:
        raise ValueError("reference_dt_ms must be positive")
    if timing_repeats <= 0:
        raise ValueError("timing_repeats must be positive")

    all_timesteps = tuple(dict.fromkeys((*timesteps_ms, reference_dt_ms)))
    current = constant_current(0.25)
    simulations = {
        dt_ms: simulate_lif(parameters, current, duration_ms, dt_ms)
        for dt_ms in all_timesteps
    }
    reference = simulations[reference_dt_ms]
    metrics: list[TimestepMetrics] = []

    for dt_ms in timesteps_ms:
        simulation = simulations[dt_ms]
        reference_voltage = np.interp(
            simulation.time_ms, reference.time_ms, reference.voltage_mv
        )
        voltage_rmse_mv = float(
            np.sqrt(np.mean((simulation.voltage_mv - reference_voltage) ** 2))
        )

        matched_spikes = min(simulation.spike_count, reference.spike_count)
        if matched_spikes:
            spike_errors_ms = np.abs(
                simulation.spike_times_ms[:matched_spikes]
                - reference.spike_times_ms[:matched_spikes]
            )
            mean_spike_error_ms = float(np.mean(spike_errors_ms))
            max_spike_error_ms = float(np.max(spike_errors_ms))
        else:
            mean_spike_error_ms = float("nan")
            max_spike_error_ms = float("nan")

        metrics.append(
            TimestepMetrics(
                dt_ms=dt_ms,
                number_of_steps=simulation.time_ms.size - 1,
                spike_count=simulation.spike_count,
                spike_count_difference=simulation.spike_count - reference.spike_count,
                voltage_rmse_mv=voltage_rmse_mv,
                mean_spike_time_error_ms=mean_spike_error_ms,
                max_spike_time_error_ms=max_spike_error_ms,
                median_runtime_ms=_median_runtime_ms(
                    parameters, duration_ms, dt_ms, timing_repeats
                ),
            )
        )

    return TimestepStudy(
        simulations={dt: simulations[dt] for dt in timesteps_ms},
        metrics=tuple(metrics),
        reference_dt_ms=reference_dt_ms,
    )

