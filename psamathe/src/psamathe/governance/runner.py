from dataclasses import asdict, dataclass
from time import perf_counter

import numpy as np

from psamathe.governance.policy import TimestepController
from psamathe.governance.validator import TimestepActionValidator
from psamathe.telemetry import TelemetryCollector, TelemetryConfig, TelemetryLogger, TelemetrySampler


@dataclass(frozen=True)
class GovernanceConfig:
    governance_interval_steps: int = 5

    def __post_init__(self):
        if not isinstance(self.governance_interval_steps, int) or self.governance_interval_steps < 1:
            raise ValueError("governance_interval_steps must be a positive integer")


class AdaptiveSimulationRunner:
    def __init__(
        self,
        engine,
        control,
        controller: TimestepController,
        validator: TimestepActionValidator,
        constraints,
        telemetry_config: TelemetryConfig | None = None,
        governance_config: GovernanceConfig | None = None,
        telemetry_logger: TelemetryLogger | None = None,
        governance_logger: TelemetryLogger | None = None,
        scenario_id: str | None = None,
    ):
        self.engine = engine
        self.control = control
        self.controller = controller
        self.validator = validator
        self.constraints = constraints
        if controller.config.adjustment_factor > constraints.max_change_factor:
            raise ValueError("controller adjustment factor exceeds the validator constraint")
        self.telemetry_config = telemetry_config or TelemetryConfig()
        self.governance_config = governance_config or GovernanceConfig()
        self.telemetry_logger = telemetry_logger or TelemetryLogger("results/telemetry/runtime.jsonl")
        self.governance_logger = governance_logger or TelemetryLogger("results/telemetry/governance.jsonl")
        self.scenario_id = scenario_id

    def run(self, duration: float, record_history: bool = False):
        if not np.isfinite(duration) or duration <= 0:
            raise ValueError("duration must be a positive finite number")

        end_time = self.engine.state.time + float(duration)
        sampler = TelemetrySampler(self.telemetry_config)
        collector = TelemetryCollector(self.engine, scenario_id=self.scenario_id)
        latest_telemetry = None
        previous_sampled_energy = None
        decisions = []
        history = []
        started_at = perf_counter()

        step_index = 0
        while self.engine.state.time < end_time:
            remaining = end_time - self.engine.state.time
            step_dt = min(self.control.get_parameters()["dt"], remaining)
            step_started = perf_counter()
            self.engine.step(dt=step_dt)
            step_duration = perf_counter() - step_started
            step_index += 1
            if record_history:
                history.append({
                    "step": step_index,
                    "time": float(self.engine.state.time),
                    "dt": float(step_dt),
                    "position": self.engine.state.position.copy(),
                })

            if sampler.should_check_safety(step_index):
                safety = collector.check_safety()
                if not safety["safe"]:
                    raise FloatingPointError(
                        f"Unsafe simulation state detected at step {step_index}: {safety}"
                    )

            if sampler.should_sample(step_index):
                latest_telemetry = collector.collect(step_index, step_duration)
                current_energy = latest_telemetry["physical"]["total_energy"]
                latest_telemetry["physical"]["scaled_energy_increment"] = (
                    None if previous_sampled_energy is None
                    else abs(current_energy - previous_sampled_energy) / collector.initial_energy_scale
                )
                previous_sampled_energy = current_energy
                self.telemetry_logger.log(latest_telemetry)

            if step_index % self.governance_config.governance_interval_steps == 0:
                if latest_telemetry is None:
                    latest_telemetry = collector.collect(step_index, step_duration)

                proposal = self.controller.propose(
                    latest_telemetry,
                    self.control.get_parameters()["dt"],
                    self.constraints,
                )
                validation = self.validator.validate(proposal, self.constraints)
                applied = False

                if validation.accepted and validation.validated_dt is not None:
                    self.control.apply_validated_update("dt", validation.validated_dt)
                    applied = proposal.action != "maintain"

                record = {
                    "schema_version": 1,
                    "context": {
                        "scenario_id": self.scenario_id,
                        "governance_step": step_index,
                        "observed_telemetry_step": proposal.observed_step,
                        "telemetry_age_steps": step_index - proposal.observed_step,
                    },
                    "observation": {
                        "scaled_energy_error": proposal.scaled_energy_error,
                        "current_dt": proposal.current_dt,
                    },
                    "proposal": asdict(proposal),
                    "validation": asdict(validation),
                    "applied": applied,
                    "resulting_dt": self.control.get_parameters()["dt"],
                }
                self.governance_logger.log(record)
                decisions.append(record)

        return {
            "state": self.engine.state,
            "decisions": decisions,
            "final_dt": self.control.get_parameters()["dt"],
            "integration_steps": step_index,
            "elapsed_seconds": perf_counter() - started_at,
            "history": history,
        }
