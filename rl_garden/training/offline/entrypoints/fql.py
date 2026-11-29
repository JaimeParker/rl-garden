"""FQL offline pretraining registration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional

from rl_garden.hyperparameters import params_kwargs
from rl_garden.hyperparameters.fql import FQLReferenceParams
from rl_garden.hyperparameters.loop import OfflineRun, run_kwargs
from rl_garden.training.offline.args import (
    OfflineCommonArgs,
    OfflineDeviceArgs,
    OfflineDiscountArgs,
    OfflineFQLArgs,
)
from rl_garden.training.offline.registry import registry

if TYPE_CHECKING:
    from rl_garden.algorithms import OfflineEnvSpec
    from rl_garden.common import Logger


@dataclass
class FQLArgs(
    OfflineFQLArgs,
    OfflineCommonArgs,
    OfflineDeviceArgs,
    OfflineDiscountArgs,
):
    """FQL offline pretraining. Box or Dict (vision) observations."""

    net_arch: Optional[tuple[int, ...]] = (512, 512, 512, 512)


def _fql_kwargs(
    args: Any, env_spec: OfflineEnvSpec, logger: Logger, eval_env: Any = None
) -> dict:
    from rl_garden.common.cli_args import resolve_critic_encoder_config, resolve_obs_groups_config

    kwargs = {
        **params_kwargs(args, FQLReferenceParams),
        **run_kwargs(args, OfflineRun, checkpoint_dir=None, checkpoint_freq=0,
                     save_final_checkpoint=False,
                     eval_freq=args.eval_freq if eval_env is not None else 0),
        "env": env_spec,
        "net_arch": list(args.net_arch) if args.net_arch is not None else None,
        "actor_use_group_norm": args.actor_use_group_norm,
        "logger": logger,
        "eval_env": eval_env,
        "encoder_config": args.encoder if args.obs.is_visual else None,
        "obs_groups": resolve_obs_groups_config(args),
        "critic_encoder_config": resolve_critic_encoder_config(args),
    }
    if args.encoder_sharing is not None:
        kwargs["encoder_sharing"] = args.encoder_sharing
    return kwargs


def build_fql(args, env_spec, logger, eval_env=None):
    import torch

    from rl_garden.algorithms import FQL
    from rl_garden.training.inspection import construct_agent

    if args.reference_compatible:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    return construct_agent(FQL, **_fql_kwargs(args, env_spec, logger, eval_env))


def run_fql(args: FQLArgs) -> None:
    from rl_garden.training.offline.runner import run_offline

    run_offline(args, build_agent=build_fql)




def _fql_algorithm_cls() -> type:
    from rl_garden.algorithms import FQL

    return FQL

registry.register(
    "fql", FQLArgs, run_fql, algorithm_cls=_fql_algorithm_cls, build_agent=build_fql
)
