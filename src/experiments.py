"""Defined stimulation conditions used by scripts and documentation."""

from dataclasses import dataclass

from .currents import constant_current, piecewise_constant_current
from .lif_neuron import CurrentFunction, LIFParameters, SimulationResult, simulate_lif


DEFAULT_PARAMETERS = LIFParameters(
    membrane_resistance_mohm=100.0,
    membrane_capacitance_nf=0.2,
    resting_potential_mv=-65.0,
    threshold_potential_mv=-50.0,
    reset_potential_mv=-65.0,
    refractory_period_ms=2.0,
)


@dataclass(frozen=True)
class StimulationCondition:
    """A named, reproducible input-current experiment."""

    name: str
    description: str
    current: CurrentFunction
    duration_ms: float = 200.0


def stimulation_conditions() -> tuple[StimulationCondition, ...]:
    """Return the three demonstration conditions.

    The passive equilibrium under constant current is V_rest + R_m I. With
    the default parameters, 0.10 nA tends to -55 mV (below the -50 mV
    threshold), while 0.25 nA has a threshold-crossing equilibrium.
    """

    return (
        StimulationCondition(
            name="subthreshold",
            description="Constant 0.10 nA: approaches -55 mV without spiking.",
            current=constant_current(0.10),
        ),
        StimulationCondition(
            name="suprathreshold",
            description="Constant 0.25 nA: produces repeated threshold crossings.",
            current=constant_current(0.25),
        ),
        StimulationCondition(
            name="time_varying",
            description="Subthreshold and suprathreshold current pulses.",
            current=piecewise_constant_current(
                (
                    (20.0, 70.0, 0.10),
                    (90.0, 150.0, 0.25),
                    (165.0, 185.0, 0.18),
                )
            ),
        ),
    )


def run_stimulation_experiments(
    dt_ms: float = 0.1,
    parameters: LIFParameters = DEFAULT_PARAMETERS,
) -> dict[str, SimulationResult]:
    """Run all standard stimulation conditions with a shared timestep."""

    return {
        condition.name: simulate_lif(
            parameters=parameters,
            current=condition.current,
            duration_ms=condition.duration_ms,
            dt_ms=dt_ms,
        )
        for condition in stimulation_conditions()
    }

