from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class TimestepConstraints:
    dt_min: float
    dt_max: float
    max_change_factor: float = 2.0

    def __post_init__(self):
        if not np.isfinite(self.dt_min) or self.dt_min <= 0:
            raise ValueError("dt_min must be a positive finite number")

        if not np.isfinite(self.dt_max) or self.dt_max < self.dt_min:
            raise ValueError("dt_max must be finite and greater than or equal to dt_min")

        if not np.isfinite(self.max_change_factor) or self.max_change_factor < 1:
            raise ValueError("max_change_factor must be finite and at least 1")


class SimulationControl:
    def __init__(self, engine, constraints: TimestepConstraints):
        if not constraints.dt_min <= engine.dt <= constraints.dt_max:
            raise ValueError("initial timestep must satisfy the declared constraints")

        self._engine = engine
        self._constraints = constraints

    def get_parameters(self) -> dict[str, float]:
        return {"dt": self._engine.dt}

    def get_constraints(self) -> dict[str, Any]:
        return {
            "dt_min": self._constraints.dt_min,
            "dt_max": self._constraints.dt_max,
            "max_change_factor": self._constraints.max_change_factor,
        }

    def apply_validated_update(self, parameter: str, value: float) -> None:
        if parameter != "dt":
            raise ValueError(f"Unsupported runtime parameter: {parameter}")

        if not np.isfinite(value) or value <= 0:
            raise ValueError("dt must be a positive finite number")

        self._engine.set_timestep(float(value))
