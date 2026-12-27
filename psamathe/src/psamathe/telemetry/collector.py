from time import perf_counter

import numpy as np

from psamathe.derived.physical import kinetic_energy, linear_momentum, potential_energy, total_energy
from psamathe.telemetry.metrics import (
    energy_metrics,
    is_finite_state,
    maximum_acceleration,
    minimum_separation,
    momentum_metrics,
)


class TelemetryCollector:
    def __init__(self, engine, scenario_id: str | None = None):
        self.engine = engine
        self.scenario_id = scenario_id
        self.initial_energy = total_energy(engine.state)
        self.initial_energy_scale = (
            abs(kinetic_energy(engine.state)) + abs(potential_energy(engine.state))
        )
        self.initial_momentum = linear_momentum(engine.state)
        self.started_at = perf_counter()

    def check_safety(self) -> dict:
        state = self.engine.state
        finite_state = is_finite_state(state)
        accelerations = self.engine.acceleration_function(state)
        finite_acceleration = bool(np.all(np.isfinite(accelerations)))

        return {
            "finite_state": finite_state,
            "finite_acceleration": finite_acceleration,
            "safe": finite_state and finite_acceleration,
        }

    def collect(
        self,
        step_index: int,
        step_duration: float | None = None,
    ) -> dict:
        state = self.engine.state
        accelerations = self.engine.acceleration_function(state)
        energy = energy_metrics(
            state,
            self.initial_energy,
            self.initial_energy_scale,
        )
        momentum = momentum_metrics(state, self.initial_momentum)

        return {
            "schema_version": 1,
            "context": {
                "scenario_id": self.scenario_id,
                "integrator": type(self.engine.integrator).__name__,
                "step": step_index,
                "simulation_time": float(state.time),
            },
            "physical": {
                **energy,
                **momentum,
                "minimum_separation": minimum_separation(state),
                "maximum_acceleration": maximum_acceleration(accelerations),
            },
            "numerical": {
                "dt": float(self.engine.dt),
                **self.check_safety(),
            },
            "computational": {
                "step_duration": step_duration,
                "elapsed_runtime": perf_counter() - self.started_at,
                "integration_steps": step_index,
            },
        }
