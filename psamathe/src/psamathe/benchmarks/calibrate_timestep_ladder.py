import json
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np

from psamathe.benchmarks.references.kepler import _orbital_parameters, _reference_positions
from psamathe.benchmarks.scenarios import get_scenario
from psamathe.core.config import SimulationConfig
from psamathe.core.state import SimulationState
from psamathe.integrators import RK4Integrator
from psamathe.physics.gravity import compute_accelerations
from psamathe.simulation.engine import SimulationEngine
from psamathe.telemetry import TelemetryCollector, TelemetryLogger


def run_n01_timestep_ladder(output_dir="results/telemetry", multipliers=(0.5, 1.0, 2.0, 4.0)):
    scenario = get_scenario("N01")
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    parameters = _orbital_parameters(scenario)
    records = []

    for multiplier in multipliers:
        dt = scenario.dt * float(multiplier)
        n_steps_float = scenario.duration / dt
        n_steps = int(round(n_steps_float))
        if not np.isclose(n_steps * dt, scenario.duration, rtol=1e-10, atol=1e-12):
            raise ValueError(f"N01 duration is not divisible by dt={dt}")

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
            config=SimulationConfig(dt=dt),
        )
        collector = TelemetryCollector(engine, scenario_id="N01")
        trace_path = output_path / f"n01_fixed_dt_ladder_{multiplier:g}x.jsonl"
        logger = TelemetryLogger(trace_path)
        scaled_errors = []
        trajectory_errors = []
        started = perf_counter()

        for step_index in range(1, n_steps + 1):
            engine.step()
            safety = collector.check_safety()
            if not safety["safe"]:
                raise FloatingPointError(f"Unsafe state at multiplier={multiplier}, step={step_index}")

            reference = _reference_positions(scenario, engine.state.time, parameters)
            difference = engine.state.position - reference
            weighted_squared = np.sum(scenario.masses[:, None] * difference**2) / scenario.masses.sum()
            trajectory_errors.append(float(np.sqrt(weighted_squared) / parameters[1]))

            if step_index % 2 == 0:
                record = collector.collect(step_index)
                logger.log(record)
                scaled_errors.append(float(record["physical"]["scaled_energy_error"]))

        elapsed = perf_counter() - started
        energy_values = np.asarray(scaled_errors, dtype=np.float64)
        trajectory_values = np.asarray(trajectory_errors, dtype=np.float64)
        record = {
            "dt_multiplier": float(multiplier),
            "dt": dt,
            "integration_steps": n_steps,
            "simulation_duration": float(engine.state.time),
            "telemetry_observations": int(energy_values.size),
            "scaled_energy_error": {
                "p50": float(np.percentile(energy_values, 50)),
                "p90": float(np.percentile(energy_values, 90)),
                "p95": float(np.percentile(energy_values, 95)),
                "p99": float(np.percentile(energy_values, 99)),
                "max": float(np.max(energy_values)),
            },
            "normalized_trajectory_error": {
                "rms": float(np.sqrt(np.mean(trajectory_values**2))),
                "max": float(np.max(trajectory_values)),
            },
            "elapsed_seconds": elapsed,
            "final_state_finite": bool(
                np.all(np.isfinite(engine.state.position))
                and np.all(np.isfinite(engine.state.velocity))
            ),
            "telemetry_trace": str(trace_path),
        }
        records.append(record)

    summary = {
        "schema_version": 1,
        "assessment": "n01_fixed_timestep_ladder_for_adaptive_threshold_calibration",
        "scenario_id": "N01",
        "integrator": "RK4Integrator",
        "initial_benchmark_dt": scenario.dt,
        "simulation_duration": scenario.duration,
        "safety_check_frequency": "every integration step",
        "telemetry_sampling_frequency": "every 2 integration steps",
        "governance_enabled": False,
        "runs": records,
        "threshold_selection": {
            "automatic_threshold_selection": False,
            "note": "Use the joint scaled-energy and analytical trajectory-error response to choose policy thresholds. Do not treat energy-error quantiles as universal accuracy limits.",
        },
    }
    summary_path = output_path / "n01_fixed_timestep_ladder_summary.json"
    temporary_path = summary_path.with_suffix(".json.tmp")
    temporary_path.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    temporary_path.replace(summary_path)
    return summary


if __name__ == "__main__":
    print(json.dumps(run_n01_timestep_ladder(), indent=2))
