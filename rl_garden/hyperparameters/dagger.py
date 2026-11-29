"""DAgger policy-update hyperparameters."""
from dataclasses import dataclass

from rl_garden.hyperparameters.bc import BCParams
from rl_garden.hyperparameters.loop import loop_field


@dataclass
class DAggerParams(BCParams):
    """BC policy updates; collection rounds remain constructor keywords."""

    buffer_size: int = loop_field(1)
