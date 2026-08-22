"""Numerical simulation of a current-driven Leaky Integrate-and-Fire neuron.

Units used by this module are milliseconds (ms), millivolts (mV),
megaohms (MOhm), nanofarads (nF), and nanoamps (nA). These units are
convenient because MOhm * nA = mV and MOhm * nF = ms.
"""

from dataclasses import dataclass
from typing import Callable

import numpy as np
from numpy.typing import NDArray


CurrentFunction = Callable[[NDArray[np.float64]], NDArray[np.float64]]


@dataclass(frozen=True)
class LIFParameters:
    """Biophysical and event parameters for a simplified LIF neuron."""

    membrane_resistance_mohm: float = 100.0
    membrane_capacitance_nf: float = 0.2
    resting_potential_mv: float = -65.0
    threshold_potential_mv: float = -50.0
    reset_potential_mv: float = -65.0
    refractory_period_ms: float = 2.0

    def __post_init__(self) -> None:
        if self.membrane_resistance_mohm <= 0:
            raise ValueError("membrane_resistance_mohm must be positive")
        if self.membrane_capacitance_nf <= 0:
            raise ValueError("membrane_capacitance_nf must be positive")
        if self.refractory_period_ms < 0:
            raise ValueError("refractory_period_ms cannot be negative")
        if self.reset_potential_mv >= self.threshold_potential_mv:
            raise ValueError("reset_potential_mv must be below threshold_potential_mv")

    @property
    def membrane_time_constant_ms(self) -> float:
        """Return tau_m = R_m C_m in milliseconds."""

        return self.membrane_resistance_mohm * self.membrane_capacitance_nf


@dataclass(frozen=True)
class SimulationResult:
    """Time series and event data produced by one simulation."""

    time_ms: NDArray[np.float64]
    voltage_mv: NDArray[np.float64]
    current_na: NDArray[np.float64]
    spike_times_ms: NDArray[np.float64]
    spike_indices: NDArray[np.int64]
    parameters: LIFParameters
    dt_ms: float

    @property
    def spike_count(self) -> int:
        return int(self.spike_times_ms.size)


def _time_axis(duration_ms: float, dt_ms: float) -> NDArray[np.float64]:
    if duration_ms <= 0:
        raise ValueError("duration_ms must be positive")
    if dt_ms <= 0:
        raise ValueError("dt_ms must be positive")

    number_of_steps = round(duration_ms / dt_ms)
    if not np.isclose(number_of_steps * dt_ms, duration_ms, rtol=0.0, atol=1e-10):
        raise ValueError("duration_ms must be an integer multiple of dt_ms")
    return np.linspace(0.0, duration_ms, number_of_steps + 1, dtype=float)


def simulate_lif(
    parameters: LIFParameters,
    current: CurrentFunction,
    duration_ms: float,
    dt_ms: float,
    initial_voltage_mv: float | None = None,
) -> SimulationResult:
    """Simulate a LIF neuron using the Forward Euler method.

    The current is sampled on the returned time grid. For each interval, the
    sample at its left endpoint is used in the Euler update. A threshold
    crossing is timestamped at the end of that interval, then the stored
    voltage is reset. During the absolute refractory period the voltage is
    clamped at the reset potential and no integration or spike detection occurs.
    """

    time_ms = _time_axis(duration_ms, dt_ms)
    current_na = np.asarray(current(time_ms), dtype=float)
    if current_na.shape != time_ms.shape:
        raise ValueError("current must return one value for every input time")
    if not np.all(np.isfinite(current_na)):
        raise ValueError("current must contain only finite values")

    start_voltage = (
        parameters.resting_potential_mv
        if initial_voltage_mv is None
        else float(initial_voltage_mv)
    )
    if not np.isfinite(start_voltage):
        raise ValueError("initial_voltage_mv must be finite")

    voltage_mv = np.empty_like(time_ms)
    voltage_mv[0] = start_voltage
    spike_indices: list[int] = []
    refractory_until_ms = -np.inf
    tau_ms = parameters.membrane_time_constant_ms

    for index in range(1, time_ms.size):
        interval_start_ms = time_ms[index - 1]

        if interval_start_ms < refractory_until_ms:
            voltage_mv[index] = parameters.reset_potential_mv
            continue

        previous_voltage_mv = voltage_mv[index - 1]
        voltage_derivative_mv_per_ms = (
            -(previous_voltage_mv - parameters.resting_potential_mv)
            + parameters.membrane_resistance_mohm * current_na[index - 1]
        ) / tau_ms
        candidate_voltage_mv = (
            previous_voltage_mv + dt_ms * voltage_derivative_mv_per_ms
        )

        if candidate_voltage_mv >= parameters.threshold_potential_mv:
            spike_indices.append(index)
            voltage_mv[index] = parameters.reset_potential_mv
            refractory_until_ms = (
                time_ms[index] + parameters.refractory_period_ms
            )
        else:
            voltage_mv[index] = candidate_voltage_mv

    spike_indices_array = np.asarray(spike_indices, dtype=np.int64)
    return SimulationResult(
        time_ms=time_ms,
        voltage_mv=voltage_mv,
        current_na=current_na,
        spike_times_ms=time_ms[spike_indices_array],
        spike_indices=spike_indices_array,
        parameters=parameters,
        dt_ms=dt_ms,
    )

