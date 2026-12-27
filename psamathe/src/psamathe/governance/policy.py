from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TimestepPolicyConfig:
    energy_error_increase_threshold: float
    energy_error_decrease_threshold: float
    adjustment_factor: float = 2.0
    cumulative_error_guard_threshold: float | None = None
    recovery_error_threshold: float = 5e-8
    recovery_observations: int = 3
    guard_worsening_observations: int = 3
    guard_worsening_threshold: float = 1e-8

    def __post_init__(self):
        values = (
            self.energy_error_increase_threshold,
            self.energy_error_decrease_threshold,
            self.adjustment_factor,
            self.recovery_error_threshold,
            self.guard_worsening_threshold,
        )
        if not all(np.isfinite(value) for value in values):
            raise ValueError("policy values must be finite")
        if self.energy_error_increase_threshold < 0:
            raise ValueError("increase threshold must be non-negative")
        if self.energy_error_decrease_threshold <= self.energy_error_increase_threshold:
            raise ValueError("decrease threshold must exceed increase threshold")
        if self.adjustment_factor <= 1:
            raise ValueError("adjustment_factor must be greater than 1")
        if self.cumulative_error_guard_threshold is not None:
            if not np.isfinite(self.cumulative_error_guard_threshold) or self.cumulative_error_guard_threshold <= 0:
                raise ValueError("cumulative error guard must be positive and finite")
            if not 0 <= self.recovery_error_threshold < self.cumulative_error_guard_threshold:
                raise ValueError("recovery threshold must be below the cumulative error guard")
        if not isinstance(self.recovery_observations, int) or self.recovery_observations < 1:
            raise ValueError("recovery_observations must be a positive integer")
        if not isinstance(self.guard_worsening_observations, int) or self.guard_worsening_observations < 1:
            raise ValueError("guard_worsening_observations must be a positive integer")
        if self.guard_worsening_threshold <= 0:
            raise ValueError("guard_worsening_threshold must be positive")


@dataclass(frozen=True)
class TimestepProposal:
    action: str
    current_dt: float
    proposed_dt: float
    observed_step: int
    reason: str
    scaled_energy_error: float | None
    scaled_energy_increment: float | None = None


class TimestepController:
    def __init__(self, config: TimestepPolicyConfig):
        self.config = config
        self._guard_active = False
        self._recovery_count = 0
        self._guard_worsening_count = 0
        self._guard_previous_error = None

    def propose(self, telemetry: dict, current_dt: float, constraints=None) -> TimestepProposal:
        if not np.isfinite(current_dt) or current_dt <= 0:
            raise ValueError("current_dt must be a positive finite number")

        context = telemetry.get("context", {})
        numerical = telemetry.get("numerical", {})
        physical = telemetry.get("physical", {})
        observed_step = context.get("step")
        if not isinstance(observed_step, int) or observed_step < 0:
            raise ValueError("telemetry must contain a valid context.step")

        safe = numerical.get("safe")
        error = physical.get("scaled_energy_error")
        increment = physical.get("scaled_energy_increment")
        control_value = increment if "scaled_energy_increment" in physical else error

        if safe is False:
            self._guard_active = True
            self._recovery_count = 0
            self._guard_worsening_count = 0
            self._guard_previous_error = error if error is not None and np.isfinite(error) else None
            return self._decrease(current_dt, observed_step, "safety_check_failed", error, increment, constraints)

        if error is not None and not np.isfinite(error):
            return self._proposal("maintain", current_dt, current_dt, observed_step, "cumulative_energy_error_unavailable", error, increment)

        if (
            self.config.cumulative_error_guard_threshold is not None
            and error is not None
            and error >= self.config.cumulative_error_guard_threshold
        ):
            if not self._guard_active:
                self._guard_active = True
                self._recovery_count = 0
                self._guard_worsening_count = 0
                self._guard_previous_error = float(error)
                return self._decrease(current_dt, observed_step, "cumulative_energy_error_guard_triggered", error, increment, constraints)
            previous_error = self._guard_previous_error
            error_increase = None if previous_error is None else float(error) - float(previous_error)
            threshold_reached = (
                error_increase is not None
                and (
                    error_increase >= self.config.guard_worsening_threshold
                    or np.isclose(
                        error_increase,
                        self.config.guard_worsening_threshold,
                        rtol=1e-12,
                        atol=0.0,
                    )
                )
            )
            if threshold_reached:
                self._guard_worsening_count += 1
            else:
                self._guard_worsening_count = 0
            self._guard_previous_error = float(error)
            self._recovery_count = 0
            if self._guard_worsening_count >= self.config.guard_worsening_observations:
                self._guard_worsening_count = 0
                return self._decrease(current_dt, observed_step, "cumulative_energy_error_worsening", error, increment, constraints)
            return self._proposal("maintain", current_dt, current_dt, observed_step, "cumulative_energy_error_guard_stable_or_improving", error, increment)

        if self._guard_active:
            if (
                error is not None
                and error <= self.config.recovery_error_threshold
                and control_value is not None
                and np.isfinite(control_value)
                and control_value <= self.config.energy_error_increase_threshold
            ):
                self._recovery_count += 1
            else:
                self._recovery_count = 0
            if self._recovery_count < self.config.recovery_observations:
                return self._proposal("maintain", current_dt, current_dt, observed_step, "recovery_hold", error, increment)
            self._guard_active = False
            self._recovery_count = 0
            self._guard_worsening_count = 0
            self._guard_previous_error = None

        if control_value is None or not np.isfinite(control_value):
            return self._proposal("maintain", current_dt, current_dt, observed_step, "energy_increment_unavailable", error, increment)

        if control_value >= self.config.energy_error_decrease_threshold:
            return self._decrease(current_dt, observed_step, "scaled_energy_increment_above_limit", error, increment, constraints)

        if control_value <= self.config.energy_error_increase_threshold:
            proposed = current_dt * self.config.adjustment_factor
            if constraints is not None:
                if current_dt >= constraints.dt_max:
                    return self._proposal("maintain", current_dt, current_dt, observed_step, "maximum_timestep_reached", error, increment)
                proposed = min(constraints.dt_max, proposed)
            return self._proposal("increase", current_dt, proposed, observed_step, "scaled_energy_increment_below_limit", error, increment)

        return self._proposal("maintain", current_dt, current_dt, observed_step, "scaled_energy_increment_within_band", error, increment)

    def _decrease(self, current_dt, observed_step, reason, error, increment, constraints):
        proposed = current_dt / self.config.adjustment_factor
        if constraints is not None:
            if current_dt <= constraints.dt_min:
                return self._proposal("maintain", current_dt, current_dt, observed_step, "minimum_timestep_reached", error, increment)
            proposed = max(constraints.dt_min, proposed)
        return self._proposal("decrease", current_dt, proposed, observed_step, reason, error, increment)

    @staticmethod
    def _proposal(action, current_dt, proposed_dt, observed_step, reason, error, increment=None):
        return TimestepProposal(
            action=action,
            current_dt=float(current_dt),
            proposed_dt=float(proposed_dt),
            observed_step=observed_step,
            reason=reason,
            scaled_energy_error=None if error is None else float(error),
            scaled_energy_increment=None if increment is None else float(increment),
        )
