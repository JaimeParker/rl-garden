"""DDPG learning settings shared by constructors and CLI Args."""
from __future__ import annotations

from dataclasses import dataclass

from rl_garden.hyperparameters.loop import OffPolicyParams, OffPolicyRun, loop_field
from rl_garden.hyperparameters.shared import OfflineOptimizationArgs


@dataclass
class DDPGParams(OffPolicyParams, OfflineOptimizationArgs):
    """Defaults matching DDPG construction."""

    batch_size: int = loop_field(256)
    gamma: float = loop_field(0.99)
    training_freq: int = loop_field(32)
    policy_lr: float = 0.0001
    q_lr: float = 0.0001
    feature_dim: int = 50
    hidden_dim: int = 1024
    nstep: int = 3
    stddev_schedule: str = 'linear(1.0,0.1,500000)'
    stddev_clip: float = 0.3
    num_expl_steps: int = 2000


@dataclass
class DDPGRun(OffPolicyRun):
    eval_freq: int = 10_000
