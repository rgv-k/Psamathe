from dataclasses import dataclass
from typing import Any

from psamathe.core.config import ExperimentConfiguration



@dataclass
class ExperimentSession:
    """GUI-level session state.

    This is deliberately separate from SimulationState. The GUI should
    not become the owner of the simulator's physical state.
    """

    configuration: ExperimentConfiguration | None = None
    result: Any = None
    adaptive_enabled: bool = True
    governance_summary: Any = None
