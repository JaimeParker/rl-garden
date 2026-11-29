"""Loop learning inputs and run settings, independent of algorithm imports."""
from dataclasses import dataclass, field, fields
from typing import Literal, Optional

import torch


def loop_field(default):
    """Re-declare a loop default in a subclass without making the field positional."""
    return field(default=default, kw_only=True)


@dataclass(kw_only=True)
class OffPolicyParams:
    buffer_size: int = 1_000_000
    batch_size: int = 512
    gamma: float = 0.8
    tau: float = 0.01
    learning_starts: int = 4_000
    training_freq: int = 64
    utd: float = 0.5
    bootstrap_at_done: Literal["always", "never", "truncated"] = "truncated"


@dataclass(kw_only=True)
class OfflineParams:
    buffer_size: int = 1_000_000
    batch_size: int = 256
    gamma: float = 0.99
    offline_sampling: Literal["with_replace", "without_replace"] = "with_replace"


@dataclass(kw_only=True)
class OnPolicyParams:
    num_steps: int = 50
    gamma: float = 0.8
    gae_lambda: float = 0.9
    finite_horizon_gae: bool = False
    bootstrap_at_done: Literal["always", "never", "truncated"] = "truncated"


@dataclass
class OffPolicyRun:
    seed: int = 1
    device: str | torch.device = "auto"
    buffer_device: str = "cuda"
    std_log: bool = True
    log_freq: int = 1_000
    eval_freq: int = 25
    num_eval_steps: int = 50
    checkpoint_dir: Optional[str] = None
    checkpoint_freq: int = 0
    save_replay_buffer: bool = False
    save_final_checkpoint: bool = True


@dataclass
class OfflineRun(OffPolicyRun):
    eval_freq: int = 0
    num_eval_steps: Optional[int] = 50
    num_eval_episodes: int = 100


@dataclass
class OnPolicyRun:
    seed: int = 1
    device: str | torch.device = "auto"
    std_log: bool = True
    log_freq: int = 1_000
    eval_freq: int = 25
    num_eval_steps: int = 50
    checkpoint_dir: Optional[str] = None
    checkpoint_freq: int = 0
    save_final_checkpoint: bool = True


def reject_shared_fields(agent, param_names, run_names):
    """A name is a hyperparameter or a run setting, never both."""
    shared = param_names & run_names
    if shared:
        raise TypeError(
            f"{type(agent).__name__}: params_class and run_class both declare "
            f"{', '.join(sorted(shared))}"
        )


def run_kwargs(args, run_class, **forced):
    """Flat run inputs; omit fields absent from Args and retain constructor defaults."""
    names = {field.name for field in fields(run_class)}
    unknown = forced.keys() - names
    if unknown:
        raise TypeError(f"unexpected run setting(s): {', '.join(sorted(unknown))}")
    return {**{name: getattr(args, name) for name in names if hasattr(args, name)}, **forced}
