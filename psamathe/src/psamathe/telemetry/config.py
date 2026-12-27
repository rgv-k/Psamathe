from dataclasses import dataclass


@dataclass(frozen=True)
class TelemetryConfig:
    sampling_interval_steps: int = 2
    safety_check_interval_steps: int = 1

    def __post_init__(self):
        if not isinstance(self.sampling_interval_steps, int):
            raise TypeError("sampling_interval_steps must be an integer")

        if not isinstance(self.safety_check_interval_steps, int):
            raise TypeError("safety_check_interval_steps must be an integer")

        if self.sampling_interval_steps < 1:
            raise ValueError("sampling_interval_steps must be positive")

        if self.safety_check_interval_steps < 1:
            raise ValueError("safety_check_interval_steps must be positive")
