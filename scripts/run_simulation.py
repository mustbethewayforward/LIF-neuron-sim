"""Generate figures for the standard current-stimulation experiments."""

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.experiments import run_stimulation_experiments, stimulation_conditions  # noqa: E402
from src.plotting import plot_simulation  # noqa: E402


def main() -> None:
    output_directory = PROJECT_ROOT / "figures"
    results = run_stimulation_experiments(dt_ms=0.1)

    for condition in stimulation_conditions():
        result = results[condition.name]
        output_path = output_directory / f"{condition.name}.png"
        plot_simulation(result, condition.description, output_path)
        print(f"Saved {output_path} ({result.spike_count} spikes)")


if __name__ == "__main__":
    main()

