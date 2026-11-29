"""PLAS offline pretraining registration.

Runs VAE pretraining (``agent.pretrain_vae()``) once, right after the
dataset is loaded and before the main actor/critic gradient loop starts --
identical hook mechanism to SPOT's registration
(``rl_garden/training/offline/entrypoints/spot.py``); ``_runner.py``'s
``hasattr(agent, "pretrain_vae")`` check finds it automatically.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional

from rl_garden.hyperparameters import params_kwargs
from rl_garden.hyperparameters.plas import PLASParams
from rl_garden.hyperparameters.loop import OfflineRun, run_kwargs
from rl_garden.training.offline.args import (
    OfflineCommonArgs,
    OfflineDeviceArgs,
    OfflineDiscountArgs,
    OfflinePLASArgs,
)
from rl_garden.training.offline.registry import registry

if TYPE_CHECKING:
    from rl_garden.algorithms import OfflineEnvSpec
    from rl_garden.common import Logger


@dataclass
class PLASArgs(
    OfflinePLASArgs,
    OfflineCommonArgs,
    OfflineDeviceArgs,
    OfflineDiscountArgs,
):
    """PLAS offline pretraining. Box or Dict (vision) observations."""

    net_arch: Optional[tuple[int, ...]] = (400, 300)


def _plas_kwargs(
    args: Any, env_spec: OfflineEnvSpec, logger: Logger, eval_env: Any = None
) -> dict:
    from rl_garden.common.cli_args import resolve_critic_encoder_config, resolve_obs_groups_config

    kwargs = {
        **params_kwargs(args, PLASParams),
        **run_kwargs(args, OfflineRun, checkpoint_dir=None, checkpoint_freq=0,
                     save_final_checkpoint=False,
                     eval_freq=args.eval_freq if eval_env is not None else 0),
        "env": env_spec,
        "net_arch": list(args.net_arch) if args.net_arch is not None else None,
        "logger": logger,
        "eval_env": eval_env,
        "encoder_config": args.encoder if args.obs.is_visual else None,
        "obs_groups": resolve_obs_groups_config(args),
        "critic_encoder_config": resolve_critic_encoder_config(args),
    }
    if args.encoder_sharing is not None:
        kwargs["encoder_sharing"] = args.encoder_sharing
    return kwargs


def build_plas(args, env_spec, logger, eval_env=None):
    from rl_garden.algorithms import PLAS
    from rl_garden.training.inspection import construct_agent

    return construct_agent(PLAS, **_plas_kwargs(args, env_spec, logger, eval_env))


def run_plas(args: PLASArgs) -> None:
    from rl_garden.training.offline.runner import run_offline

    run_offline(args, build_agent=build_plas)




def _plas_algorithm_cls() -> type:
    from rl_garden.algorithms import PLAS

    return PLAS

registry.register(
    "plas", PLASArgs, run_plas, algorithm_cls=_plas_algorithm_cls, build_agent=build_plas
)
