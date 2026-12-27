from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SimulationConfig:
    dt: float

    def __post_init__(self):
        if not np.isfinite(self.dt) or self.dt <= 0:
            raise ValueError(
                "dt must be a positive finite number"
            )


@dataclass
class ExperimentConfiguration:
    name: str
    scenario: str
    n_bodies: int
    duration: float
    integrator: str
    dt: float
    bodies: list[dict[str, float]]

    @property
    def precision(self) -> str:
        return "float64"