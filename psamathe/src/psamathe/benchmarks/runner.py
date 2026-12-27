import json
import time
from functools import partial
from pathlib import Path

import numpy as np

from psamathe.benchmarks.scenarios import get_all_scenarios
from psamathe.core.config import SimulationConfig
from psamathe.core.state import SimulationState
from psamathe.integrators import EulerIntegrator, RK4Integrator, VelocityVerletIntegrator
from psamathe.physics.gravity import compute_accelerations
from psamathe.simulation.engine import SimulationEngine


INTEGRATORS = {
    "Euler": EulerIntegrator,
    "RK4": RK4Integrator,
    "Velocity Verlet": VelocityVerletIntegrator,
}


def _state_metrics(state, gravitational_constant):
    masses = state.mass
    positions = state.position
    velocities = state.velocity
    kinetic = 0.5 * np.sum(masses[:, None] * velocities**2)
    potential = 0.0
    for i in range(len(masses)):
        for j in range(i + 1, len(masses)):
            distance = np.linalg.norm(positions[j] - positions[i])
            if distance == 0:
                potential = float("-inf")
                break
            potential -= gravitational_constant * masses[i] * masses[j] / distance
    momentum = np.sum(masses[:, None] * velocities, axis=0)
    angular_momentum = np.sum(
        masses * (positions[:, 0] * velocities[:, 1] - positions[:, 1] * velocities[:, 0])
    )
    def finite_or_none(value):
        value = float(value)
        return value if np.isfinite(value) else None

    return {
        "kinetic_energy": finite_or_none(kinetic),
        "potential_energy": finite_or_none(potential),
        "total_energy": finite_or_none(kinetic + potential),
        "momentum": momentum.tolist(),
        "angular_momentum": float(angular_momentum),
        "minimum_separation": float(min(
            np.linalg.norm(positions[i] - positions[j])
            for i in range(len(masses))
            for j in range(i + 1, len(masses))
        )),
        "finite_state": bool(
            np.all(np.isfinite(positions)) and np.all(np.isfinite(velocities))
        ),
    }


def run_one(scenario, integrator_name, dt, repetition):
    n_steps_float = scenario.duration / dt
    n_steps = int(round(n_steps_float))
    if not np.isclose(n_steps * dt, scenario.duration, rtol=1e-10, atol=1e-12):
        raise ValueError(
            f"{scenario.scenario_id}: duration is not divisible by timestep {dt}"
        )

    initial_state = SimulationState(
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
        state=initial_state,
        integrator=INTEGRATORS[integrator_name](),
        acceleration_function=acceleration,
        config=SimulationConfig(dt=dt),
    )
    initial_metrics = _state_metrics(initial_state, scenario.gravitational_constant)
    started = time.perf_counter()
    status = "completed"
    error = None
    try:
        final_state = engine.run(n_steps)
        if not np.all(np.isfinite(final_state.position)) or not np.all(np.isfinite(final_state.velocity)):
            status = "non_finite_state"
        final_metrics = _state_metrics(final_state, scenario.gravitational_constant)
    except Exception as exc:
        status = "failed"
        error = f"{type(exc).__name__}: {exc}"
        final_state = engine.state
        final_metrics = _state_metrics(final_state, scenario.gravitational_constant)
    elapsed = time.perf_counter() - started

    e0 = initial_metrics["total_energy"]
    e1 = final_metrics["total_energy"]
    relative_energy_error = (
        abs(e1 - e0) / abs(e0)
        if e0 is not None and e1 is not None and e0 != 0
        else None
    )
    p0 = np.asarray(initial_metrics["momentum"])
    p1 = np.asarray(final_metrics["momentum"])
    momentum_deviation = float(np.linalg.norm(p1 - p0))

    return {
        "scenario_id": scenario.scenario_id,
        "scenario_name": scenario.name,
        "units": scenario.units,
        "gravitational_constant": scenario.gravitational_constant,
        "integrator": integrator_name,
        "dt": dt,
        "resolution_level": (
            "base" if np.isclose(dt, scenario.dt)
            else "half" if np.isclose(dt, scenario.dt / 2)
            else "quarter" if np.isclose(dt, scenario.dt / 4)
            else "custom"
        ),
        "repetition": repetition,
        "requested_duration": scenario.duration,
        "final_time": float(final_state.time),
        "steps": n_steps,
        "wall_time_seconds": elapsed,
        "status": status,
        "error": error,
        "initial_metrics": initial_metrics,
        "final_metrics": final_metrics,
        "relative_energy_error": relative_energy_error,
        "momentum_deviation": momentum_deviation,
    }


def _write_json_atomic(path, data):
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, allow_nan=False)
    temporary_path.replace(path)


def run_benchmark(
    output_dir="results/raw",
    repetitions=3,
    resolutions=(1.0,),
    scenario_ids=None,
    integrator_names=None,
):
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    selected = get_all_scenarios()
    if scenario_ids is not None:
        selected = [s for s in selected if s.scenario_id in scenario_ids]
    integrator_names = integrator_names or list(INTEGRATORS)
    records = []
    output_file = output_path / "benchmark_runs.json"
    progress_file = output_path / "benchmark_progress.json"
    total_runs = len(selected) * len(resolutions) * len(integrator_names) * repetitions

    _write_json_atomic(progress_file, {
        "status": "running",
        "completed_records": 0,
        "total_runs": total_runs,
        "last_completed_run": None,
    })

    for scenario in selected:
        for scale in resolutions:
            dt = scenario.dt / float(scale)
            for integrator_name in integrator_names:
                for repetition in range(1, repetitions + 1):
                    record = run_one(scenario, integrator_name, dt, repetition)
                    records.append(record)
                    _write_json_atomic(output_file, records)
                    _write_json_atomic(progress_file, {
                        "status": "running",
                        "completed_records": len(records),
                        "total_runs": total_runs,
                        "last_completed_run": {
                            "scenario_id": scenario.scenario_id,
                            "integrator": integrator_name,
                            "dt": dt,
                            "repetition": repetition,
                            "run_status": record["status"],
                        },
                    })
                    print(
                        f"{scenario.scenario_id} | {integrator_name} | "
                        f"dt={dt:.6g} | rep={repetition} | {record['status']}"
                    )

    from psamathe.benchmarks.evaluation import evaluate_results
    evaluation = evaluate_results(output_file, output_path)

    summary = {
        "run_count": len(records),
        "completed": sum(r["status"] == "completed" for r in records),
        "failed": sum(r["status"] != "completed" for r in records),
        "scenarios": [s.scenario_id for s in selected],
        "integrators": integrator_names,
        "repetitions": repetitions,
        "timestep_divisors": list(resolutions),
        "results_file": str(output_file),
        "evaluation": evaluation,
    }
    _write_json_atomic(output_path / "benchmark_summary.json", summary)
    last_record = records[-1] if records else None
    _write_json_atomic(progress_file, {
        "status": "completed",
        "completed_records": len(records),
        "total_runs": total_runs,
        "last_completed_run": None if last_record is None else {
            "scenario_id": last_record["scenario_id"],
            "integrator": last_record["integrator"],
            "dt": last_record["dt"],
            "repetition": last_record["repetition"],
            "run_status": last_record["status"],
        },
    })
    return summary


if __name__ == "__main__":
    run_benchmark()
