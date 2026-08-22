"""Matplotlib visualisations for LIF simulations and timestep studies."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .lif_neuron import SimulationResult
from .timestep import TimestepStudy


def plot_simulation(
    result: SimulationResult, title: str, output_path: Path
) -> None:
    """Plot injected current and membrane voltage for one simulation."""

    figure, (voltage_axis, current_axis) = plt.subplots(
        2,
        1,
        figsize=(10, 6),
        sharex=True,
        height_ratios=(2.2, 1.0),
        constrained_layout=True,
    )
    voltage_axis.plot(result.time_ms, result.voltage_mv, color="#2455a4", lw=1.4)
    voltage_axis.axhline(
        result.parameters.threshold_potential_mv,
        color="#c43c39",
        ls="--",
        lw=1.2,
        label="Threshold",
    )
    if result.spike_count:
        voltage_axis.scatter(
            result.spike_times_ms,
            np.full(result.spike_count, result.parameters.threshold_potential_mv),
            marker="|",
            s=110,
            color="#111111",
            label="Spike event",
            zorder=3,
        )
    voltage_axis.set_ylabel("Membrane potential (mV)")
    voltage_axis.set_title(title)
    voltage_axis.legend(loc="best")
    voltage_axis.grid(alpha=0.25)

    current_axis.step(
        result.time_ms, result.current_na, where="post", color="#27864b", lw=1.4
    )
    current_axis.set_xlabel("Time (ms)")
    current_axis.set_ylabel("Current (nA)")
    current_axis.grid(alpha=0.25)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def plot_timestep_comparison(study: TimestepStudy, output_path: Path) -> None:
    """Plot voltage traces and a spike-event raster for every timestep."""

    figure, (voltage_axis, spike_axis) = plt.subplots(
        2,
        1,
        figsize=(11, 7),
        sharex=True,
        height_ratios=(2.4, 1.0),
        constrained_layout=True,
    )
    ordered_timesteps = sorted(study.simulations, reverse=True)
    colors = plt.cm.viridis(np.linspace(0.05, 0.9, len(ordered_timesteps)))
    for row, (dt_ms, color) in enumerate(zip(ordered_timesteps, colors)):
        simulation = study.simulations[dt_ms]
        voltage_axis.plot(
            simulation.time_ms,
            simulation.voltage_mv,
            lw=1.0,
            color=color,
            label=f"dt = {dt_ms:g} ms",
            alpha=0.9,
        )
        spike_axis.scatter(
            simulation.spike_times_ms,
            np.full(simulation.spike_count, row),
            marker="|",
            s=130,
            color=color,
        )

    example = next(iter(study.simulations.values()))
    voltage_axis.axhline(
        example.parameters.threshold_potential_mv,
        color="#c43c39",
        ls="--",
        lw=1.0,
        label="Threshold",
    )
    voltage_axis.set_ylabel("Membrane potential (mV)")
    voltage_axis.set_title("Forward Euler timestep comparison")
    voltage_axis.legend(ncol=2, fontsize=9)
    voltage_axis.grid(alpha=0.2)

    spike_axis.set_yticks(range(len(ordered_timesteps)))
    spike_axis.set_yticklabels([f"{dt:g} ms" for dt in ordered_timesteps])
    spike_axis.set_xlabel("Time (ms)")
    spike_axis.set_ylabel("Timestep")
    spike_axis.set_title("Detected spike times")
    spike_axis.grid(axis="x", alpha=0.2)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def plot_accuracy_cost(study: TimestepStudy, output_path: Path) -> None:
    """Show measured numerical differences and runtime against timestep."""

    dt_ms = np.array([metric.dt_ms for metric in study.metrics])
    rmse_mv = np.array([metric.voltage_rmse_mv for metric in study.metrics])
    spike_error_ms = np.array(
        [metric.mean_spike_time_error_ms for metric in study.metrics]
    )
    runtime_ms = np.array([metric.median_runtime_ms for metric in study.metrics])

    figure, (error_axis, runtime_axis) = plt.subplots(
        1, 2, figsize=(10, 4.2), constrained_layout=True
    )
    error_axis.plot(dt_ms, rmse_mv, "o-", label="Voltage RMSE (mV)")
    error_axis.plot(dt_ms, spike_error_ms, "s-", label="Mean spike error (ms)")
    error_axis.set_xscale("log")
    error_axis.invert_xaxis()
    error_axis.set_xlabel("Timestep (ms; finer to the right)")
    error_axis.set_ylabel("Difference from 0.01 ms reference")
    error_axis.set_title("Numerical sensitivity")
    error_axis.legend(fontsize=9)
    error_axis.grid(alpha=0.25)

    runtime_axis.plot(dt_ms, runtime_ms, "o-", color="#7c3f98")
    runtime_axis.set_xscale("log")
    runtime_axis.set_yscale("log")
    runtime_axis.invert_xaxis()
    runtime_axis.set_xlabel("Timestep (ms; finer to the right)")
    runtime_axis.set_ylabel("Median runtime (ms)")
    runtime_axis.set_title("Computational cost")
    runtime_axis.grid(alpha=0.25)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180)
    plt.close(figure)

