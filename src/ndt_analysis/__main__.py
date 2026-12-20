import json

from .core.config import RESULTS_PATH
from .core.data import load_measurements
from .output import plotting
from .steps import bayesian, exploratory, hypothesis_testing, maximum_likelihood

STEPS = {
    "exploratory_analysis": exploratory.run,
    "maximum_likelihood": maximum_likelihood.run,
    "bayesian_inference": bayesian.run,
    "hypothesis_tests": hypothesis_testing.run,
}


def main() -> None:
    plotting.apply_style()
    measurements = load_measurements()

    results = {}
    for name, step in STEPS.items():
        print(f"Running {name}...")
        results[name] = step(measurements)

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
    print(f"Done. Results written to {RESULTS_PATH.parent}")


if __name__ == "__main__":
    main()
