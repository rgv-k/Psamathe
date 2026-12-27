import json
import time
from functools import partial
from pathlib import Path

import numpy as np

from psamathe.benchmarks.runner import INTEGRATORS
from psamathe.benchmarks.scenarios import get_all_scenarios
from psamathe.core.config import SimulationConfig
from psamathe.core.state import SimulationState
from psamathe.physics.gravity import compute_accelerations
from psamathe.simulation.engine import SimulationEngine


def _orbital_parameters(scenario):
    masses = scenario.masses
    relative_position = scenario.positions[1] - scenario.positions[0]
    relative_velocity = scenario.velocities[1] - scenario.velocities[0]
    mu = scenario.gravitational_constant * masses.sum()
    radius = np.linalg.norm(relative_position)
    speed_squared = float(relative_velocity @ relative_velocity)
    radial_velocity = float(relative_position @ relative_velocity)
    eccentricity_vector = (
        (speed_squared - mu / radius) * relative_position
        - radial_velocity * relative_velocity
    ) / mu
    eccentricity = float(np.linalg.norm(eccentricity_vector))
    semi_major_axis = 1.0 / (2.0 / radius - speed_squared / mu)
    if semi_major_axis <= 0 or eccentricity >= 1:
        raise ValueError(f"{scenario.scenario_id} is not a bound elliptical orbit")
    return mu, semi_major_axis, eccentricity


def _reference_relative_position(scenario, t, parameters):
    mu, a, eccentricity = parameters
    mean_motion = np.sqrt(mu / a**3)
    mean_anomaly = mean_motion * t
    eccentric_anomaly = mean_anomaly
    for _ in range(12):
        residual = eccentric_anomaly - eccentricity * np.sin(eccentric_anomaly) - mean_anomaly
        derivative = 1.0 - eccentricity * np.cos(eccentric_anomaly)
        eccentric_anomaly -= residual / derivative
    x_orbital = a * (np.cos(eccentric_anomaly) - eccentricity)
    y_orbital = a * np.sqrt(1.0 - eccentricity**2) * np.sin(eccentric_anomaly)
    initial_relative = scenario.positions[1] - scenario.positions[0]
    initial_angle = np.arctan2(initial_relative[1], initial_relative[0])
    rotation = np.array([
        [np.cos(initial_angle), -np.sin(initial_angle)],
        [np.sin(initial_angle), np.cos(initial_angle)],
    ])
    return rotation @ np.array([x_orbital, y_orbital])


def _reference_positions(scenario, t, parameters):
    relative = _reference_relative_position(scenario, t, parameters)
    total_mass = scenario.masses.sum()
    return np.array([
        -scenario.masses[1] / total_mass * relative,
        scenario.masses[0] / total_mass * relative,
    ])


def validate_analytical_two_body(
    output_dir="results/analytical",
    scenario_ids=("N01", "N02", "N03"),
    integrator_names=None,
    resolutions=(1, 2, 4),
):
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    integrator_names = integrator_names or list(INTEGRATORS)
    scenarios = [s for s in get_all_scenarios() if s.scenario_id in scenario_ids]
    records = []

    for scenario in scenarios:
        parameters = _orbital_parameters(scenario)
        for divisor in resolutions:
            dt = scenario.dt / float(divisor)
            n_steps = int(round(scenario.duration / dt))
            if not np.isclose(n_steps * dt, scenario.duration, rtol=1e-10, atol=1e-12):
                raise ValueError(f"{scenario.scenario_id}: duration is not divisible by dt={dt}")
            for integrator_name in integrator_names:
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
                    integrator=INTEGRATORS[integrator_name](),
                    acceleration_function=acceleration,
                    config=SimulationConfig(dt=dt),
                )
                errors = []
                started = time.perf_counter()
                for step in range(1, n_steps + 1):
                    current = engine.step()
                    reference = _reference_positions(scenario, step * dt, parameters)
                    difference = current.position - reference
                    weighted_squared = np.sum(
                        scenario.masses[:, None] * difference**2
                    ) / scenario.masses.sum()
                    errors.append(np.sqrt(weighted_squared) / parameters[1])
                records.append({
                    "scenario_id": scenario.scenario_id,
                    "integrator": integrator_name,
                    "dt": dt,
                    "timestep_divisor": divisor,
                    "steps": n_steps,
                    "duration": scenario.duration,
                    "normalized_position_error_rms": float(np.sqrt(np.mean(np.square(errors)))),
                    "normalized_position_error_max": float(np.max(errors)),
                    "wall_time_seconds": time.perf_counter() - started,
                    "status": "completed" if np.all(np.isfinite(errors)) else "non_finite_error",
                })
                print(
                    f"{scenario.scenario_id} | {integrator_name} | "
                    f"dt/{divisor} | max={records[-1]['normalized_position_error_max']:.6e}"
                )

    result_path = output_path / "analytical_trajectory_validation.json"
    temporary_path = result_path.with_suffix(".json.tmp")
    temporary_path.write_text(json.dumps(records, indent=2, allow_nan=False), encoding="utf-8")
    temporary_path.replace(result_path)
    return records


if __name__ == "__main__":
    validate_analytical_two_body()
