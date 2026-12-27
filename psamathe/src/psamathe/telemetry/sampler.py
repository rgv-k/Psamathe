from psamathe.telemetry.config import TelemetryConfig


class TelemetrySampler:
    def __init__(self, config: TelemetryConfig | None = None):
        self.config = config or TelemetryConfig()

    def should_sample(self, step_index: int) -> bool:
        self._validate_step_index(step_index)
        return step_index > 0 and step_index % self.config.sampling_interval_steps == 0

    def should_check_safety(self, step_index: int) -> bool:
        self._validate_step_index(step_index)
        return step_index > 0 and step_index % self.config.safety_check_interval_steps == 0

    @staticmethod
    def _validate_step_index(step_index: int) -> None:
        if not isinstance(step_index, int):
            raise TypeError("step_index must be an integer")

        if step_index < 0:
            raise ValueError("step_index must be non-negative")
