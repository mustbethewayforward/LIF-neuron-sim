"""Behavior-focused tests for the LIF simulation."""

import numpy as np
import pytest

from src.currents import constant_current, pulse_current
from src.lif_neuron import LIFParameters, simulate_lif


@pytest.fixture
def parameters() -> LIFParameters:
    return LIFParameters(
        membrane_resistance_mohm=100.0,
        membrane_capacitance_nf=0.2,
        resting_potential_mv=-65.0,
        threshold_potential_mv=-50.0,
        reset_potential_mv=-65.0,
        refractory_period_ms=2.0,
    )


def test_no_input_stays_at_rest_without_spikes(parameters: LIFParameters) -> None:
    result = simulate_lif(parameters, constant_current(0.0), 50.0, 0.1)

    assert result.spike_count == 0
    np.testing.assert_allclose(result.voltage_mv, parameters.resting_potential_mv)


def test_subthreshold_current_approaches_passive_equilibrium(
    parameters: LIFParameters,
) -> None:
    result = simulate_lif(parameters, constant_current(0.10), 200.0, 0.1)
    expected_equilibrium_mv = (
        parameters.resting_potential_mv
        + parameters.membrane_resistance_mohm * 0.10
    )

    assert result.spike_count == 0
    assert result.voltage_mv[-1] == pytest.approx(expected_equilibrium_mv, abs=0.001)


def test_suprathreshold_current_produces_spikes(parameters: LIFParameters) -> None:
    result = simulate_lif(parameters, constant_current(0.25), 100.0, 0.1)

    assert result.spike_count > 0


def test_voltage_is_reset_at_each_threshold_crossing(
    parameters: LIFParameters,
) -> None:
    result = simulate_lif(parameters, constant_current(0.25), 100.0, 0.1)

    assert result.spike_count > 0
    np.testing.assert_allclose(
        result.voltage_mv[result.spike_indices], parameters.reset_potential_mv
    )


def test_refractory_period_clamps_voltage_and_separates_spikes(
    parameters: LIFParameters,
) -> None:
    result = simulate_lif(parameters, constant_current(2.0), 30.0, 0.1)
    first_spike_index = result.spike_indices[0]
    refractory_samples = round(parameters.refractory_period_ms / result.dt_ms)

    np.testing.assert_allclose(
        result.voltage_mv[first_spike_index : first_spike_index + refractory_samples + 1],
        parameters.reset_potential_mv,
    )
    assert np.all(np.diff(result.spike_times_ms) > parameters.refractory_period_ms)


def test_simulation_dimensions_and_timestamps_are_consistent(
    parameters: LIFParameters,
) -> None:
    result = simulate_lif(parameters, pulse_current(0.1, 2.0, 5.0), 10.0, 0.5)

    assert result.time_ms.shape == (21,)
    assert result.voltage_mv.shape == result.time_ms.shape
    assert result.current_na.shape == result.time_ms.shape
    assert result.time_ms[0] == 0.0
    assert result.time_ms[-1] == 10.0
    np.testing.assert_allclose(np.diff(result.time_ms), 0.5)


@pytest.mark.parametrize("invalid_dt", [0.0, -0.1])
def test_non_positive_timestep_raises(
    parameters: LIFParameters, invalid_dt: float
) -> None:
    with pytest.raises(ValueError, match="dt_ms must be positive"):
        simulate_lif(parameters, constant_current(0.0), 10.0, invalid_dt)


def test_duration_must_be_an_integer_multiple_of_timestep(
    parameters: LIFParameters,
) -> None:
    with pytest.raises(ValueError, match="integer multiple"):
        simulate_lif(parameters, constant_current(0.0), 10.0, 0.3)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("membrane_resistance_mohm", 0.0),
        ("membrane_capacitance_nf", -0.2),
        ("refractory_period_ms", -1.0),
        ("reset_potential_mv", -45.0),
    ],
)
def test_invalid_neuron_parameters_raise(field: str, value: float) -> None:
    values = {
        "membrane_resistance_mohm": 100.0,
        "membrane_capacitance_nf": 0.2,
        "resting_potential_mv": -65.0,
        "threshold_potential_mv": -50.0,
        "reset_potential_mv": -65.0,
        "refractory_period_ms": 2.0,
    }
    values[field] = value

    with pytest.raises(ValueError):
        LIFParameters(**values)

