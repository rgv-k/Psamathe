from dataclasses import dataclass

import numpy as np

from psamathe.core.state import SimulationState
from psamathe.integrators.rk4 import RK4Integrator


@dataclass
class AdaptiveRK4Integrator:
    """
    Adaptive RK4 using step-doubling error estimation.

    One full RK4 step is compared with two half-steps. The two-half-step
    result is accepted when the estimated normalized error is within
    tolerance. The timestep is then adjusted for the next trial.

    This is a conventional adaptive numerical baseline, not a learned
    reinforcement-learning timestep policy.
    """

    rtol: float = 1e-9
    atol: float = 1e-12
    min_dt: float = 1e-12
    max_dt: float = np.inf
    safety: float = 0.9
    max_rejections: int = 50

    def __post_init__(self):
        if not np.isfinite(self.rtol) or self.rtol <= 0:
            raise ValueError("rtol must be positive and finite")
        if not np.isfinite(self.atol) or self.atol <= 0:
            raise ValueError("atol must be positive and finite")
        if not np.isfinite(self.min_dt) or self.min_dt <= 0:
            raise ValueError("min_dt must be positive and finite")
        if self.max_dt <= 0 or np.isnan(self.max_dt):
            raise ValueError("max_dt must be positive")
        if self.max_dt < self.min_dt:
            raise ValueError("max_dt must be greater than or equal to min_dt")
        if not 0 < self.safety < 1:
            raise ValueError("safety must be between 0 and 1")
        if self.max_rejections < 1:
            raise ValueError("max_rejections must be at least 1")

        self._rk4 = RK4Integrator()
        self.last_suggested_dt = None
        self.last_error_norm = None
        self.last_rejections = 0

    def step(self, state, dt, acceleration_function) -> SimulationState:
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be a positive finite number")

        trial_dt = min(float(dt), self.max_dt)
        rejections = 0

        for _ in range(self.max_rejections):
            if trial_dt < self.min_dt:
                raise RuntimeError(
                    "Adaptive RK4 reached min_dt before meeting tolerance"
                )

            full_step = self._rk4.step(
                state, trial_dt, acceleration_function
            )
            half_step = self._rk4.step(
                state, trial_dt / 2.0, acceleration_function
            )
            two_half_steps = self._rk4.step(
                half_step, trial_dt / 2.0, acceleration_function
            )

            position_error = (
                two_half_steps.position - full_step.position
            ) / 15.0
            velocity_error = (
                two_half_steps.velocity - full_step.velocity
            ) / 15.0

            position_scale = self.atol + self.rtol * np.maximum(
                np.abs(state.position), np.abs(two_half_steps.position)
            )
            velocity_scale = self.atol + self.rtol * np.maximum(
                np.abs(state.velocity), np.abs(two_half_steps.velocity)
            )

            normalized_errors = np.concatenate(
                [
                    (position_error / position_scale).ravel(),
                    (velocity_error / velocity_scale).ravel(),
                ]
            )
            error_norm = float(
                np.sqrt(np.mean(normalized_errors**2))
            )

            if not np.isfinite(error_norm):
                error_norm = np.inf

            if error_norm <= 1.0:
                if error_norm == 0.0:
                    factor = 2.0
                else:
                    factor = self.safety * error_norm ** (-1.0 / 5.0)
                    factor = float(np.clip(factor, 0.2, 5.0))

                self.last_suggested_dt = min(
                    self.max_dt, max(self.min_dt, trial_dt * factor)
                )
                self.last_error_norm = error_norm
                self.last_rejections = rejections

                return SimulationState(
                    mass=state.mass.copy(),
                    position=two_half_steps.position.copy(),
                    velocity=two_half_steps.velocity.copy(),
                    time=state.time + trial_dt,
                )

            rejections += 1
            factor = self.safety * error_norm ** (-1.0 / 5.0)
            factor = float(np.clip(factor, 0.1, 0.5))
            trial_dt *= factor

        raise RuntimeError(
            "Adaptive RK4 exceeded the maximum number of rejected trials"
        )
