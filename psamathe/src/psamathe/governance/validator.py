from dataclasses import dataclass

import numpy as np

from psamathe.simulation.control import TimestepConstraints
from psamathe.governance.policy import TimestepProposal


@dataclass(frozen=True)
class ValidationResult:
    accepted: bool
    validated_dt: float | None
    reason: str


class TimestepActionValidator:
    def validate(
        self,
        proposal: TimestepProposal,
        constraints: TimestepConstraints,
    ) -> ValidationResult:
        current_dt = proposal.current_dt
        proposed_dt = proposal.proposed_dt

        if not np.isfinite(current_dt) or current_dt <= 0:
            return ValidationResult(False, None, "invalid_current_timestep")

        if not np.isfinite(proposed_dt) or proposed_dt <= 0:
            return ValidationResult(False, None, "invalid_proposed_timestep")

        if not constraints.dt_min <= proposed_dt <= constraints.dt_max:
            return ValidationResult(False, None, "timestep_outside_constraints")

        ratio = max(proposed_dt / current_dt, current_dt / proposed_dt)
        if ratio > constraints.max_change_factor:
            return ValidationResult(False, None, "change_factor_exceeded")

        if proposal.action == "increase" and proposed_dt <= current_dt:
            return ValidationResult(False, None, "increase_action_not_increasing_timestep")

        if proposal.action == "decrease" and proposed_dt >= current_dt:
            return ValidationResult(False, None, "decrease_action_not_decreasing_timestep")

        if proposal.action == "maintain" and not np.isclose(proposed_dt, current_dt):
            return ValidationResult(False, None, "maintain_action_changed_timestep")

        if proposal.action not in {"increase", "decrease", "maintain"}:
            return ValidationResult(False, None, "unsupported_action")

        return ValidationResult(True, float(proposed_dt), "validated")
