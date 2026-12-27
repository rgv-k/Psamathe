import json
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np

from psamathe.benchmarks.scenarios import get_scenario
from psamathe.core.config import SimulationConfig
from psamathe.core.state import SimulationState
from psamathe.integrators import RK4Integrator
from psamathe.physics.gravity import compute_accelerations
from psamathe.simulation.engine import SimulationEngine
from psamathe.telemetry import TelemetryCollector, TelemetryConfig, TelemetryLogger, TelemetrySampler


def run_n01_timestep_calibration(output_dir="results/telemetry"):
    scenario = get_scenario("N01")
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    trace_path = output_path / "n01_fixed_timestep_calibration.jsonl"
    summary_path = output_path / "n01_timestep_calibration_summary.json"
    trace_path.write_text("", encoding="utf-8")

    state = SimulationState(
        mass=scenario.masses.copy(),
        position=scenario.positions.copy(),
        velocity=scenario.velocities.copy(),
        time=0.0,
    )
    acceleration = partial(
        compute_accelerations,
        gravitational_constant=scenario.gravitational_constant,
    )
    engine = SimulationEngine(
        state=state,
        integrator=RK4Integrator(),
        acceleration_function=acceleration,
        config=SimulationConfig(dt=scenario.dt),
    )

    telemetry_config = TelemetryConfig(
        sampling_interval_steps=2,
        safety_check_interval_steps=1,
    )
    sampler = TelemetrySampler(telemetry_config)
    collector = TelemetryCollector(engine, scenario_id=scenario.scenario_id)
    logger = TelemetryLogger(trace_path)
    initial_dt = scenario.dt
    min_dt = initial_dt / 16.0
    max_dt = initial_dt * 16.0
    n_steps_float = scenario.duration / initial_dt
    n_steps = int(round(n_steps_float))
    if not np.isclose(n_steps * initial_dt, scenario.duration, rtol=1e-10, atol=1e-12):
        raise ValueError("N01 duration must be divisible by its fixed benchmark timestep")

    scaled_errors = []
    maximum_accelerations = []
    minimum_separations = []
    started = perf_counter()

    for step_index in range(1, n_steps + 1):
        step_started = perf_counter()
        engine.step()
        step_duration = perf_counter() - step_started

        if sampler.should_check_safety(step_index):
            safety = collector.check_safety()
            if not safety["safe"]:
                raise FloatingPointError(
                    f"Unsafe N01 state detected at step {step_index}: {safety}"
                )

        if sampler.should_sample(step_index):
            record = collector.collect(step_index, step_duration)
            logger.log(record)
            error = record["physical"]["scaled_energy_error"]
            if error is not None and np.isfinite(error):
                scaled_errors.append(float(error))
            maximum_accelerations.append(record["physical"]["maximum_acceleration"])
            minimum_separations.append(record["physical"]["minimum_separation"])

    elapsed = perf_counter() - started
    errors = np.asarray(scaled_errors, dtype=np.float64)
    if errors.size == 0:
        raise RuntimeError("No valid scaled-energy-error observations were collected")

    summary = {
        "schema_version": 1,
        "assessment": "fixed_timestep_threshold_calibration",
        "scenario": {
            "id": scenario.scenario_id,
            "name": scenario.name,
            "units": scenario.units,
            "integrator": "RK4Integrator",
            "initial_dt": initial_dt,
            "simulation_duration": scenario.duration,
            "integration_steps": n_steps,
        },
        "telemetry": {
            "sampling_interval_steps": telemetry_config.sampling_interval_steps,
            "safety_check_interval_steps": telemetry_config.safety_check_interval_steps,
            "governance_interval_steps": 5,
            "governance_enabled": False,
        },
        "candidate_constraints": {
            "dt_min": min_dt,
            "dt_max": max_dt,
            "max_change_factor": 2.0,
        },
        "observations": {
            "count": int(errors.size),
            "scaled_energy_error_min": float(np.min(errors)),
            "scaled_energy_error_p50": float(np.percentile(errors, 50)),
            "scaled_energy_error_p90": float(np.percentile(errors, 90)),
            "scaled_energy_error_p95": float(np.percentile(errors, 95)),
            "scaled_energy_error_p99": float(np.percentile(errors, 99)),
            "scaled_energy_error_max": float(np.max(errors)),
            "maximum_acceleration_min": float(np.min(maximum_accelerations)),
            "maximum_acceleration_max": float(np.max(maximum_accelerations)),
            "minimum_separation_min": float(np.min(minimum_separations)),
        },
        "execution": {
            "elapsed_seconds": elapsed,
            "final_simulation_time": float(engine.state.time),
            "final_dt": engine.dt,
            "final_state_finite": bool(
                np.all(np.isfinite(engine.state.position))
                and np.all(np.isfinite(engine.state.velocity))
            ),
        },
        "artifacts": {
            "telemetry_trace": str(trace_path),
            "summary": str(summary_path),
        },
        "threshold_selection": {
            "automatic_threshold_selection": False,
            "note": "Use this fixed-timestep trace to select and justify policy thresholds; do not treat its error quantiles as universal accuracy limits.",
        },
    }
    temporary_path = summary_path.with_suffix(".json.tmp")
    temporary_path.write_text(
        json.dumps(summary, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    temporary_path.replace(summary_path)
    return summary


if __name__ == "__main__":
    result = run_n01_timestep_calibration()
    print(json.dumps(result, indent=2))
