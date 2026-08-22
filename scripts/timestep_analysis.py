"""Run the timestep-sensitivity experiment and print its metrics."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.timestep import run_timestep_study  # noqa: E402


def main() -> None:
    study = run_timestep_study()
    print(f"Numerical reference: dt = {study.reference_dt_ms:g} ms")
    print(
        "dt (ms) | steps | spikes | count diff | voltage RMSE (mV) | "
        "mean spike error (ms) | runtime (ms)"
    )
    for metric in study.metrics:
        print(
            f"{metric.dt_ms:7.2f} | {metric.number_of_steps:5d} | "
            f"{metric.spike_count:6d} | {metric.spike_count_difference:10d} | "
            f"{metric.voltage_rmse_mv:17.4f} | "
            f"{metric.mean_spike_time_error_ms:21.4f} | "
            f"{metric.median_runtime_ms:12.3f}"
        )


if __name__ == "__main__":
    main()

