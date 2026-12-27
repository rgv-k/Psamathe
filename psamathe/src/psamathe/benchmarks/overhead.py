import argparse
import json
import statistics
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np

from psamathe.benchmarks.scenarios import get_scenario
from psamathe.core.config import SimulationConfig
from psamathe.core.state import SimulationState
from psamathe.integrators import RK4Integrator
from psamathe.physics.gravity import compute_accelerations
from psamathe.simulation.engine import SimulationEngine
from psamathe.telemetry import TelemetryConfig, TelemetryLogger


def create_engine(scenario):
    state = SimulationState(
        mass=scenario.masses.copy(),
        position=scenario.positions.copy(),
        velocity=scenario.velocities.copy(),
        time=0.0,
    )

    def acceleration_function(current_state):
        return compute_accelerations(
            current_state,
            gravitational_constant=scenario.gravitational_constant,
        )

    return SimulationEngine(
        state=state,
        integrator=RK4Integrator(),
        acceleration_function=acceleration_function,
        config=SimulationConfig(dt=scenario.dt),
    )


def execute_run(scenario, n_steps, telemetry_enabled, output_path=None):
    engine = create_engine(scenario)
    telemetry_config = None
    telemetry_logger = None

    if telemetry_enabled:
        telemetry_config = TelemetryConfig(
            sampling_interval_steps=2,
            safety_check_interval_steps=1,
        )
        telemetry_logger = TelemetryLogger(output_path)

    started = perf_counter()
    final_state = engine.run(
        n_steps=n_steps,
        telemetry_config=telemetry_config,
        telemetry_logger=telemetry_logger,
        scenario_id=scenario.scenario_id,
    )
    elapsed = perf_counter() - started

    return elapsed, final_state


def percentile(values, value):
    return float(np.percentile(np.asarray(values, dtype=np.float64), value))


def run_assessment(
    repetitions=30,
    warmups=3,
    scenario_id="N01",
    n_steps=None,
    output_path="results/telemetry/telemetry_overhead.json",
):
    scenario = get_scenario(scenario_id)
    steps = n_steps if n_steps is not None else round(scenario.duration / scenario.dt)

    if repetitions < 1 or warmups < 0 or steps < 1:
        raise ValueError("repetitions and steps must be positive; warmups cannot be negative")

    for _ in range(warmups):
        execute_run(scenario, steps, False)
        with tempfile.TemporaryDirectory() as directory:
            execute_run(
                scenario,
                steps,
                True,
                Path(directory) / "warmup.jsonl",
            )

    baseline_times = []
    monitored_times = []
    paired_overheads = []
    states_identical = True

    with tempfile.TemporaryDirectory() as directory:
        for index in range(repetitions):
            monitored_first = index % 2 == 1
            run_results = {}

            modes = ("monitored", "baseline") if monitored_first else ("baseline", "monitored")

            for mode in modes:
                enabled = mode == "monitored"
                log_path = Path(directory) / f"run_{index + 1}_{mode}.jsonl"
                elapsed, final_state = execute_run(
                    scenario,
                    steps,
                    enabled,
                    log_path if enabled else None,
                )
                run_results[mode] = (elapsed, final_state)

            baseline_elapsed, baseline_state = run_results["baseline"]
            monitored_elapsed, monitored_state = run_results["monitored"]

            baseline_times.append(baseline_elapsed)
            monitored_times.append(monitored_elapsed)
            paired_overheads.append(
                (monitored_elapsed - baseline_elapsed) / baseline_elapsed * 100.0
            )

            states_identical = states_identical and all((
                np.array_equal(baseline_state.position, monitored_state.position),
                np.array_equal(baseline_state.velocity, monitored_state.velocity),
                baseline_state.time == monitored_state.time,
            ))

    baseline_median = statistics.median(baseline_times)
    monitored_median = statistics.median(monitored_times)
    overhead = (monitored_median - baseline_median) / baseline_median * 100.0

    result = {
        "schema_version": 1,
        "assessment": "end_to_end_telemetry_overhead",
        "scenario": {
            "id": scenario.scenario_id,
            "name": scenario.name,
            "units": scenario.units,
            "integrator": "RK4Integrator",
            "dt": scenario.dt,
            "integration_steps": steps,
            "simulation_horizon": steps * scenario.dt,
        },
        "telemetry": {
            "sampling_interval_steps": 2,
            "safety_check_interval_steps": 1,
            "logging_included": True,
        },
        "method": {
            "warmup_pairs": warmups,
            "measured_pairs": repetitions,
            "order": "alternating_baseline_first_and_monitored_first",
        },
        "baseline": {
            "median_seconds": baseline_median,
            "p95_seconds": percentile(baseline_times, 95),
            "runs_seconds": baseline_times,
        },
        "monitored": {
            "median_seconds": monitored_median,
            "p95_seconds": percentile(monitored_times, 95),
            "runs_seconds": monitored_times,
        },
        "overhead": {
            "median_based_percent": overhead,
            "median_paired_percent": statistics.median(paired_overheads),
            "paired_percentages": paired_overheads,
        },
        "final_states_identical": states_identical,
    }

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", default="N01")
    parser.add_argument("--repetitions", type=int, default=30)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--output", default="results/telemetry/telemetry_overhead.json")
    args = parser.parse_args()

    result = run_assessment(
        repetitions=args.repetitions,
        warmups=args.warmups,
        scenario_id=args.scenario,
        n_steps=args.steps,
        output_path=args.output,
    )

    print(json.dumps({
        "scenario": result["scenario"],
        "baseline_median_seconds": result["baseline"]["median_seconds"],
        "monitored_median_seconds": result["monitored"]["median_seconds"],
        "overhead_percent": result["overhead"]["median_based_percent"],
        "final_states_identical": result["final_states_identical"],
        "output": args.output,
    }, indent=2))


if __name__ == "__main__":
    main()
