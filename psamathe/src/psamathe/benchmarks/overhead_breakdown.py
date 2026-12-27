import argparse
import json
import statistics
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np

from psamathe.benchmarks.overhead import create_engine
from psamathe.benchmarks.scenarios import get_scenario
from psamathe.telemetry import TelemetryCollector, TelemetryLogger


MODES = ("baseline", "safety_only", "collection_no_logging", "full_telemetry")


def percentile(values, value):
    return float(np.percentile(np.asarray(values, dtype=np.float64), value))


def execute_mode(scenario, steps, mode, output_path=None, sampling_interval=2):
    engine = create_engine(scenario)
    collector = None
    logger = None

    if mode != "baseline":
        collector = TelemetryCollector(engine, scenario_id=scenario.scenario_id)

    if mode == "full_telemetry":
        logger = TelemetryLogger(output_path)

    started = perf_counter()

    for step_index in range(1, steps + 1):
        step_started = perf_counter() if mode in ("collection_no_logging", "full_telemetry") else None
        engine.step()
        step_duration = perf_counter() - step_started if step_started is not None else None

        if mode != "baseline":
            safety = collector.check_safety()
            if not safety["safe"]:
                raise FloatingPointError(
                    f"Unsafe simulation state detected at step {step_index}: {safety}"
                )

        if mode in ("collection_no_logging", "full_telemetry") and step_index % sampling_interval == 0:
            record = collector.collect(step_index, step_duration)
            if logger is not None:
                logger.log(record)

    elapsed = perf_counter() - started
    return elapsed, engine.state


def states_identical(states):
    reference = states[0]
    return all(
        np.array_equal(reference.position, state.position)
        and np.array_equal(reference.velocity, state.velocity)
        and reference.time == state.time
        for state in states[1:]
    )


def run_breakdown(
    repetitions=30,
    warmups=3,
    scenario_id="N01",
    n_steps=None,
    sampling_interval=2,
    output_path="results/telemetry/overhead_breakdown.json",
):
    scenario = get_scenario(scenario_id)
    steps = n_steps if n_steps is not None else round(scenario.duration / scenario.dt)

    if repetitions < 1 or warmups < 0 or steps < 1 or sampling_interval < 1:
        raise ValueError("repetitions, steps, and sampling interval must be positive; warmups cannot be negative")

    with tempfile.TemporaryDirectory() as directory:
        for _ in range(warmups):
            for mode in MODES:
                path = Path(directory) / f"warmup_{mode}.jsonl" if mode == "full_telemetry" else None
                execute_mode(scenario, steps, mode, path, sampling_interval)

        timings = {mode: [] for mode in MODES}
        paired = {mode: [] for mode in MODES[1:]}
        all_states = []

        for repetition in range(repetitions):
            order = MODES if repetition % 2 == 0 else tuple(reversed(MODES))
            states = {}

            for mode in order:
                path = Path(directory) / f"run_{repetition + 1}_{mode}.jsonl" if mode == "full_telemetry" else None
                elapsed, state = execute_mode(
                    scenario,
                    steps,
                    mode,
                    path,
                    sampling_interval,
                )
                timings[mode].append(elapsed)
                states[mode] = state

            baseline = timings["baseline"][-1]
            for mode in MODES[1:]:
                paired[mode].append((timings[mode][-1] - baseline) / baseline * 100.0)
            all_states.extend(states[mode] for mode in MODES)

    baseline_median = statistics.median(timings["baseline"])
    mode_results = {}

    for mode in MODES:
        median = statistics.median(timings[mode])
        mode_results[mode] = {
            "median_seconds": median,
            "p95_seconds": percentile(timings[mode], 95),
            "median_over_baseline_percent": (median - baseline_median) / baseline_median * 100.0,
            "median_paired_overhead_percent": 0.0 if mode == "baseline" else statistics.median(paired[mode]),
            "runs_seconds": timings[mode],
        }

    result = {
        "schema_version": 1,
        "assessment": "telemetry_overhead_component_breakdown",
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
            "sampling_interval_steps": sampling_interval,
            "safety_check_interval_steps": 1,
            "logging_included_only_in_full_telemetry": True,
        },
        "method": {
            "warmup_repetitions_per_mode": warmups,
            "measured_repetitions_per_mode": repetitions,
            "order": "alternating_forward_and_reverse_mode_order",
            "timed_region": "integration loop and enabled monitoring operations; engine and collector initialization excluded",
        },
        "modes": mode_results,
        "final_states_identical_across_all_modes": states_identical(all_states),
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
    parser.add_argument("--sampling-interval", type=int, default=2)
    parser.add_argument("--output", default="results/telemetry/overhead_breakdown.json")
    args = parser.parse_args()

    result = run_breakdown(
        repetitions=args.repetitions,
        warmups=args.warmups,
        scenario_id=args.scenario,
        n_steps=args.steps,
        sampling_interval=args.sampling_interval,
        output_path=args.output,
    )

    print(json.dumps({
        "scenario": result["scenario"],
        "modes": {
            mode: {
                "median_seconds": values["median_seconds"],
                "median_over_baseline_percent": values["median_over_baseline_percent"],
            }
            for mode, values in result["modes"].items()
        },
        "final_states_identical": result["final_states_identical_across_all_modes"],
        "output": args.output,
    }, indent=2))


if __name__ == "__main__":
    main()
