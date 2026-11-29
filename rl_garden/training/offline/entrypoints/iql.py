from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional

from rl_garden.hyperparameters import params_kwargs
from rl_garden.hyperparameters.iql import IQLParams
from rl_garden.hyperparameters.loop import OfflineRun, run_kwargs
from rl_garden.training.offline.args import (
    OfflineIQLArgs,
    OfflineCommonArgs,
    OfflineDeviceArgs,
    OfflineDiscountArgs,
)
from rl_garden.training.offline.registry import registry

if TYPE_CHECKING:
    from rl_garden.algorithms import OfflineEnvSpec
    from rl_garden.common import Logger


@dataclass
class IQLArgs(
    OfflineIQLArgs,
    OfflineCommonArgs,
    OfflineDeviceArgs,
    OfflineDiscountArgs,
):
    """Implicit Q-learning offline pretraining."""

    n_critics: int = 10
    critic_subsample_size: Optional[int] = 2
    actor_use_layer_norm: bool = True
    critic_use_layer_norm: bool = True


def _iql_kwargs(
    args: Any, env_spec: OfflineEnvSpec, logger: Logger, eval_env: Any = None
) -> dict:
    from rl_garden.common.cli_args import resolve_critic_encoder_config, resolve_obs_groups_config

    kwargs = {
        **params_kwargs(args, IQLParams),
        **run_kwargs(args, OfflineRun, checkpoint_dir=None, checkpoint_freq=0,
                     save_final_checkpoint=False,
                     eval_freq=args.eval_freq if eval_env is not None else 0),
        "env": env_spec,
        "utd": args.utd,
        "logger": logger,
        "eval_env": eval_env,
        "encoder_config": args.encoder if args.obs.is_visual else None,
        "obs_groups": resolve_obs_groups_config(args),
        "critic_encoder_config": resolve_critic_encoder_config(args),
    }
    if args.encoder_sharing is not None:
        kwargs["encoder_sharing"] = args.encoder_sharing
    return kwargs


def build_iql(args, env_spec, logger, eval_env=None):
    from rl_garden.algorithms import IQL
    from rl_garden.training.inspection import construct_agent

    return construct_agent(IQL, **_iql_kwargs(args, env_spec, logger, eval_env))


def run_iql(args: IQLArgs) -> None:
    from rl_garden.training.offline.runner import run_offline

    run_offline(args, build_agent=build_iql)


def _iql_algorithm_cls() -> type:
    from rl_garden.algorithms import IQL

    return IQL


registry.register(
    "iql", IQLArgs, run_iql, algorithm_cls=_iql_algorithm_cls, build_agent=build_iql
)
