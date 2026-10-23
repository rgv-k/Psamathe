from typing import Callable

import numpy as np

from psamathe.core.state import SimulationState
from psamathe.integrators.base import Integrator
from psamathe.simulation.result import SimulationResult


class SimulationEngine:

    def __init__(
        self,
        state: SimulationState,
        integrator: Integrator,
        acceleration_function: Callable,
        dt: float,
    ):
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be a positive finite number")

        self.state = state.copy()
        self.integrator = integrator
        self.acceleration_function = acceleration_function
        self.dt = dt

    def step(self) -> SimulationState:
        self.state = self.integrator.step(
            self.state,
            self.dt,
            self.acceleration_function,
        )

        return self.state

    def run(self, n_steps: int, record_history: bool = False):
        """Run a fixed number of steps using the configured timestep."""
        if not isinstance(n_steps, int):
            raise TypeError("n_steps must be an integer")

        if n_steps < 0:
            raise ValueError("n_steps must be non-negative")

        if not record_history:
            for _ in range(n_steps):
                self.step()

            return self.state

        from psamathe.simulation.recorder import SimulationRecorder

        recorder = SimulationRecorder(self.state)

        for _ in range(n_steps):
            self.step()
            recorder.record(self.state)

        return recorder.result()

    def run_adaptive(
        self,
        final_time: float,
        record_history: bool = True,
        max_steps: int = 1_000_000,
    ):
        """
        Run to final_time using an AdaptiveRK4Integrator.

        The integrator's last_suggested_dt controls the next trial step.
        The final step is shortened when necessary to reach final_time.
        """
        from psamathe.integrators.adaptive_rk4 import AdaptiveRK4Integrator

        if not isinstance(self.integrator, AdaptiveRK4Integrator):
            raise TypeError(
                "run_adaptive() requires an AdaptiveRK4Integrator"
            )

        if not np.isfinite(final_time):
            raise ValueError("final_time must be finite")

        if final_time < self.state.time:
            raise ValueError("final_time must not precede the current time")

        if not isinstance(max_steps, int) or max_steps < 1:
            raise ValueError("max_steps must be a positive integer")

        if final_time == self.state.time:
            if record_history:
                from psamathe.simulation.recorder import SimulationRecorder
                return SimulationRecorder(self.state).result()
            return self.state

        from psamathe.simulation.recorder import SimulationRecorder

        recorder = SimulationRecorder(self.state) if record_history else None
        proposed_dt = min(self.dt, self.integrator.max_dt)
        steps = 0

        while self.state.time < final_time:
            if steps >= max_steps:
                raise RuntimeError("run_adaptive exceeded max_steps")

            remaining = final_time - self.state.time
            trial_dt = min(proposed_dt, remaining)

            next_state = self.integrator.step(
                self.state,
                trial_dt,
                self.acceleration_function,
            )

            if not np.isfinite(next_state.time):
                raise RuntimeError("Adaptive integrator produced non-finite time")

            if next_state.time <= self.state.time:
                raise RuntimeError("Adaptive integrator failed to advance time")

            if next_state.time > final_time:
                raise RuntimeError("Adaptive integrator advanced beyond final_time")

            self.state = next_state
            steps += 1

            if recorder is not None:
                recorder.record(self.state)

            proposed_dt = min(
                self.integrator.last_suggested_dt,
                self.integrator.max_dt,
                final_time - self.state.time,
            )

            if proposed_dt <= 0 and self.state.time < final_time:
                raise RuntimeError("Adaptive integrator suggested a non-positive timestep")

        if record_history:
            return recorder.result()

        return self.state
