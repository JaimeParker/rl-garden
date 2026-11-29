from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from rl_garden.training.offline.args import (
    OfflineBCArgs,
    OfflineCommonArgs,
    OfflineDeviceArgs,
)
from rl_garden.hyperparameters import params_kwargs
from rl_garden.hyperparameters.bc import BCParams
from rl_garden.hyperparameters.loop import OfflineRun, run_kwargs
from rl_garden.training.offline.registry import registry

if TYPE_CHECKING:
    from rl_garden.algorithms import OfflineEnvSpec
    from rl_garden.common import Logger


@dataclass
class BCArgs(OfflineBCArgs, OfflineCommonArgs, OfflineDeviceArgs):
    """Behavior cloning offline pretraining."""

    actor_use_layer_norm: bool = True


def _bc_kwargs(
    args: Any, env_spec: OfflineEnvSpec, logger: Logger, eval_env: Any = None
) -> dict:
    from rl_garden.common.cli_args import resolve_obs_groups_config
    kwargs = {
        **params_kwargs(args, BCParams),
        **run_kwargs(args, OfflineRun, checkpoint_dir=None, checkpoint_freq=0,
                     save_final_checkpoint=False,
                     eval_freq=args.eval_freq if eval_env is not None else 0),
        "env": env_spec,
        "logger": logger,
        "eval_env": eval_env,
        "encoder_config": args.encoder if args.obs.is_visual else None,
        "obs_groups": resolve_obs_groups_config(args),
    }
    return kwargs


def build_bc(args, env_spec, logger, eval_env=None):
    from rl_garden.algorithms import BC
    from rl_garden.training.inspection import construct_agent

    return construct_agent(BC, **_bc_kwargs(args, env_spec, logger, eval_env))


def run_bc(args: BCArgs) -> None:
    from rl_garden.training.offline.runner import run_offline

    run_offline(args, build_agent=build_bc)




def _bc_algorithm_cls() -> type:
    from rl_garden.algorithms import BC

    return BC

registry.register("bc", BCArgs, run_bc, algorithm_cls=_bc_algorithm_cls, build_agent=build_bc)
