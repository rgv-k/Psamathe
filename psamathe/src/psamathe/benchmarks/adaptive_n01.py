import json
import time
from collections import Counter
from functools import partial
from pathlib import Path

import numpy as np

from psamathe.benchmarks.references.kepler import _orbital_parameters, _reference_positions
from psamathe.benchmarks.scenarios import get_scenario
from psamathe.core.config import SimulationConfig
from psamathe.core.state import SimulationState
from psamathe.governance import (
    AdaptiveSimulationRunner,
    GovernanceConfig,
    TimestepActionValidator,
    TimestepController,
    TimestepPolicyConfig,
)
from psamathe.integrators import RK4Integrator
from psamathe.physics.gravity import compute_accelerations
from psamathe.simulation.control import SimulationControl, TimestepConstraints
from psamathe.simulation.engine import SimulationEngine
from psamathe.telemetry import TelemetryCollector, TelemetryConfig, TelemetryLogger, TelemetrySampler


OUTPUT_DIR = Path("results/telemetry")
INCREASE_THRESHOLD = 1e-10
DECREASE_THRESHOLD = 1e-8
CUMULATIVE_ERROR_GUARD = 1e-7
RECOVERY_ERROR_THRESHOLD = 5e-8
RECOVERY_OBSERVATIONS = 3
GUARD_WORSENING_OBSERVATIONS = 3
GUARD_WORSENING_THRESHOLD = 1e-8
ADJUSTMENT_FACTOR = 2.0
DT_MIN_MULTIPLIER = 1.0 / 16.0
DT_MAX_MULTIPLIER = 16.0


def _new_engine(scenario, dt):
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
    return SimulationEngine(
        state=state,
        integrator=RK4Integrator(),
        acceleration_function=acceleration,
        config=SimulationConfig(dt=dt),
    )


def _trajectory_errors(scenario, history, orbital_parameters):
    errors = []
    for state in history:
        if isinstance(state, dict):
            state_time = state["time"]
            state_position = state["position"]
        else:
            state_time = state.time
            state_position = state.position
        reference = _reference_positions(scenario, state_time, orbital_parameters)
        difference = state_position - reference
        weighted_squared = np.sum(scenario.masses[:, None] * difference**2) / scenario.masses.sum()
        errors.append(float(np.sqrt(weighted_squared) / orbital_parameters[1]))
    return {
        "rms": float(np.sqrt(np.mean(np.square(errors)))),
        "max": float(np.max(errors)),
        "final": float(errors[-1]),
    }


def _energy_error(state, initial_energy, energy_scale):
    from psamathe.derived.physical import total_energy
    return float(abs(total_energy(state) - initial_energy) / energy_scale)


def _run_fixed(scenario, orbital_parameters, output_dir):
    engine = _new_engine(scenario, scenario.dt)
    initial_state = engine.state.copy()
    from psamathe.derived.physical import kinetic_energy, potential_energy, total_energy
    initial_energy = total_energy(initial_state)
    energy_scale = abs(kinetic_energy(initial_state)) + abs(potential_energy(initial_state))
    history = [initial_state]
    telemetry_path = Path(output_dir) / "n01_fixed_baseline_telemetry.jsonl"
    if telemetry_path.exists():
        telemetry_path.unlink()
    telemetry_logger = TelemetryLogger(telemetry_path)
    telemetry_config = TelemetryConfig(sampling_interval_steps=2, safety_check_interval_steps=1)
    sampler = TelemetrySampler(telemetry_config)
    collector = TelemetryCollector(engine, scenario_id=scenario.scenario_id)
    previous_sampled_energy = None
    started = time.perf_counter()
    n_steps = int(round(scenario.duration / scenario.dt))
    for step_index in range(1, n_steps + 1):
        step_started = time.perf_counter()
        engine.step()
        step_duration = time.perf_counter() - step_started
        history.append(engine.state.copy())
        if sampler.should_check_safety(step_index):
            safety = collector.check_safety()
            if not safety["safe"]:
                raise FloatingPointError(f"Unsafe fixed-baseline state at step {step_index}")
        if sampler.should_sample(step_index):
            record = collector.collect(step_index, step_duration)
            current_energy = record["physical"]["total_energy"]
            record["physical"]["scaled_energy_increment"] = (
                None if previous_sampled_energy is None
                else abs(current_energy - previous_sampled_energy) / collector.initial_energy_scale
            )
            previous_sampled_energy = current_energy
            telemetry_logger.log(record)
    elapsed = time.perf_counter() - started
    return {
        "state": engine.state,
        "history": history,
        "steps": n_steps,
        "elapsed_seconds": elapsed,
        "final_scaled_energy_error": _energy_error(engine.state, initial_energy, energy_scale),
        "trajectory_error": _trajectory_errors(scenario, history, orbital_parameters),
    }


def _write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def run_adaptive_n01(output_dir=OUTPUT_DIR):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    scenario = get_scenario("N01")
    orbital_parameters = _orbital_parameters(scenario)
    dt_min = scenario.dt * DT_MIN_MULTIPLIER
    dt_max = scenario.dt * DT_MAX_MULTIPLIER
    constraints = TimestepConstraints(dt_min, dt_max, ADJUSTMENT_FACTOR)

    fixed = _run_fixed(scenario, orbital_parameters, output_dir)

    telemetry_path = output_dir / "n01_adaptive_telemetry.jsonl"
    governance_path = output_dir / "n01_adaptive_governance.jsonl"
    for path in (telemetry_path, governance_path):
        if path.exists():
            path.unlink()

    engine = _new_engine(scenario, scenario.dt)
    control = SimulationControl(engine, constraints)
    controller = TimestepController(TimestepPolicyConfig(
        energy_error_increase_threshold=INCREASE_THRESHOLD,
        energy_error_decrease_threshold=DECREASE_THRESHOLD,
        adjustment_factor=ADJUSTMENT_FACTOR,
        cumulative_error_guard_threshold=CUMULATIVE_ERROR_GUARD,
        recovery_error_threshold=RECOVERY_ERROR_THRESHOLD,
        recovery_observations=RECOVERY_OBSERVATIONS,
        guard_worsening_observations=GUARD_WORSENING_OBSERVATIONS,
        guard_worsening_threshold=GUARD_WORSENING_THRESHOLD,
    ))
    runner = AdaptiveSimulationRunner(
        engine=engine,
        control=control,
        controller=controller,
        validator=TimestepActionValidator(),
        constraints=constraints,
        telemetry_config=TelemetryConfig(sampling_interval_steps=2, safety_check_interval_steps=1),
        governance_config=GovernanceConfig(governance_interval_steps=5),
        telemetry_logger=TelemetryLogger(telemetry_path),
        governance_logger=TelemetryLogger(governance_path),
        scenario_id=scenario.scenario_id,
    )

    from psamathe.derived.physical import kinetic_energy, potential_energy, total_energy
    initial_state = engine.state.copy()
    initial_energy = total_energy(initial_state)
    energy_scale = abs(kinetic_energy(initial_state)) + abs(potential_energy(initial_state))
    started = time.perf_counter()
    adaptive = runner.run(scenario.duration, record_history=True)
    adaptive_elapsed = time.perf_counter() - started

    decisions = adaptive["decisions"]
    action_counts = Counter(item["proposal"]["action"] for item in decisions)
    accepted_counts = Counter(item["proposal"]["action"] for item in decisions if item["validation"]["accepted"])
    rejected_count = sum(not item["validation"]["accepted"] for item in decisions)
    telemetry_records = [json.loads(line) for line in telemetry_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    errors = [item["physical"]["scaled_energy_error"] for item in telemetry_records]
    adaptive_final_energy_error = _energy_error(adaptive["state"], initial_energy, energy_scale)
    adaptive_trajectory = _trajectory_errors(scenario, adaptive["history"], orbital_parameters)
    dt_values = [item["observation"]["current_dt"] for item in decisions]

    summary = {
        "schema_version": 1,
        "assessment": "n01_adaptive_timestep_trend_guard_policy_evaluation",
        "scenario": {"id": scenario.scenario_id, "name": scenario.name, "duration": scenario.duration, "units": scenario.units},
        "policy": {
            "scaled_energy_increment_increase_threshold": INCREASE_THRESHOLD,
            "scaled_energy_increment_decrease_threshold": DECREASE_THRESHOLD,
            "cumulative_energy_error_guard_threshold": CUMULATIVE_ERROR_GUARD,
            "recovery_energy_error_threshold": RECOVERY_ERROR_THRESHOLD,
            "recovery_consecutive_observations": RECOVERY_OBSERVATIONS,
            "guard_worsening_consecutive_observations": GUARD_WORSENING_OBSERVATIONS,
            "guard_worsening_threshold": GUARD_WORSENING_THRESHOLD,
            "adjustment_factor": ADJUSTMENT_FACTOR,
            "dt_min": dt_min,
            "dt_max": dt_max,
            "telemetry_interval_steps": 2,
            "governance_interval_steps": 5,
        },
        "fixed_baseline": {
            "integrator": "RK4Integrator",
            "initial_dt": scenario.dt,
            "integration_steps": fixed["steps"],
            "elapsed_seconds": fixed["elapsed_seconds"],
            "telemetry_sampling_interval_steps": 2,
            "safety_check_interval_steps": 1,
            "final_scaled_energy_error": fixed["final_scaled_energy_error"],
            "trajectory_error": fixed["trajectory_error"],
        },
        "adaptive": {
            "integrator": "RK4Integrator",
            "initial_dt": scenario.dt,
            "final_dt": adaptive["final_dt"],
            "integration_steps": adaptive["integration_steps"],
            "elapsed_seconds": adaptive_elapsed,
            "telemetry_sampling_interval_steps": 2,
            "safety_check_interval_steps": 1,
            "final_scaled_energy_error": adaptive_final_energy_error,
            "telemetry_observations": len(telemetry_records),
            "scaled_energy_error_max_observed": float(max(errors)) if errors else None,
            "scaled_energy_error_p95_observed": float(np.percentile(errors, 95)) if errors else None,
            "scaled_energy_increment_max_observed": float(max(item["physical"]["scaled_energy_increment"] for item in telemetry_records if item["physical"]["scaled_energy_increment"] is not None)) if any(item["physical"]["scaled_energy_increment"] is not None for item in telemetry_records) else None,
            "trajectory_error": adaptive_trajectory,
            "governance_decisions": len(decisions),
            "proposed_action_counts": dict(action_counts),
            "accepted_action_counts": dict(accepted_counts),
            "validator_rejections": rejected_count,
            "dt_values_at_decisions": dt_values,
        },
        "comparison": {
            "integration_step_reduction_percent": float((1 - (adaptive["integration_steps"] / fixed["steps"])) * 100),
            "runtime_ratio_adaptive_to_fixed": float(adaptive_elapsed / fixed["elapsed_seconds"]),
            "final_position_arrays_identical": bool(np.array_equal(adaptive["state"].position, fixed["state"].position)),
            "final_time_difference": float(abs(adaptive["state"].time - fixed["state"].time)),
        },
        "artifacts": {
            "fixed_baseline_telemetry": str(output_dir / "n01_fixed_baseline_telemetry.jsonl").replace("/", "\\"),
            "telemetry": str(telemetry_path).replace("/", "\\"),
            "governance": str(governance_path).replace("/", "\\"),
        },
        "interpretation": "Trend-aware cumulative-error guard evaluated on N01 only. Do not generalize thresholds to other scenarios until all-scenario validation.",
    }
    _write_json(output_dir / "n01_adaptive_summary.json", summary)
    return summary


if __name__ == "__main__":
    result = run_adaptive_n01()
    print(json.dumps(result, indent=2))
