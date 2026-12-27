from time import perf_counter
from typing import Callable

import numpy as np

from psamathe.core.config import SimulationConfig
from psamathe.core.state import SimulationState
from psamathe.integrators.base import Integrator


class SimulationEngine:
    def __init__(
        self,
        state: SimulationState,
        integrator: Integrator,
        acceleration_function: Callable,
        config: SimulationConfig,
    ):
        self.state = state.copy()
        self.integrator = integrator
        self.acceleration_function = acceleration_function
        self.config = config
        self._dt = float(config.dt)

    @property
    def dt(self) -> float:
        return self._dt

    def set_timestep(self, dt: float) -> None:
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be a positive finite number")
        self._dt = float(dt)

    def step(self, dt: float | None = None) -> SimulationState:
        step_dt = self.dt if dt is None else float(dt)
        if not np.isfinite(step_dt) or step_dt <= 0:
            raise ValueError("step dt must be a positive finite number")
        self.state = self.integrator.step(
            self.state,
            step_dt,
            self.acceleration_function,
        )
        return self.state

    def run(
        self,
        n_steps: int,
        record_history: bool = False,
        telemetry_config=None,
        telemetry_logger=None,
        scenario_id: str | None = None,
    ):
        if not isinstance(n_steps, int):
            raise TypeError("n_steps must be an integer")
        if n_steps < 0:
            raise ValueError("n_steps must be non-negative")

        telemetry_enabled = telemetry_config is not None or telemetry_logger is not None
        if telemetry_enabled:
            from psamathe.telemetry import TelemetryCollector, TelemetryConfig, TelemetryLogger, TelemetrySampler
            telemetry_config = telemetry_config or TelemetryConfig()
            sampler = TelemetrySampler(telemetry_config)
            collector = TelemetryCollector(self, scenario_id=scenario_id)
            telemetry_logger = telemetry_logger or TelemetryLogger("results/telemetry/runtime.jsonl")
        else:
            sampler = None
            collector = None

        recorder = None
        if record_history:
            from psamathe.simulation.recorder import SimulationRecorder
            recorder = SimulationRecorder(self.state)

        for step_index in range(1, n_steps + 1):
            step_started = perf_counter() if telemetry_enabled else None
            self.step()
            step_duration = perf_counter() - step_started if telemetry_enabled else None

            if recorder is not None:
                recorder.record(self.state)

            if telemetry_enabled and sampler.should_check_safety(step_index):
                safety = collector.check_safety()
                if not safety["safe"]:
                    raise FloatingPointError(
                        f"Unsafe simulation state detected at step {step_index}: {safety}"
                    )

            if telemetry_enabled and sampler.should_sample(step_index):
                record = collector.collect(step_index, step_duration)
                telemetry_logger.log(record)

        if recorder is not None:
            return recorder.result()
        return self.state
