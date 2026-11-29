"""SPOT offline pretraining registration.

Runs VAE pretraining (``agent.pretrain_vae()``) once, right after the dataset
is loaded and before the main TD3 gradient loop starts -- mirroring
``fit_obs_normalizer()``'s existing one-time-setup hook in ``_runner.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from rl_garden.hyperparameters import params_kwargs
from rl_garden.hyperparameters.spot import SPOTParams
from rl_garden.hyperparameters.loop import OfflineRun, run_kwargs
from rl_garden.training.offline.args import (
    OfflineSPOTArgs,
    OfflineCommonArgs,
    OfflineDeviceArgs,
    OfflineDiscountArgs,
)
from rl_garden.training.offline.registry import registry

if TYPE_CHECKING:
    from rl_garden.algorithms import OfflineEnvSpec
    from rl_garden.common import Logger


@dataclass
class SPOTArgs(
    OfflineSPOTArgs,
    OfflineCommonArgs,
    OfflineDeviceArgs,
    OfflineDiscountArgs,
):
    """SPOT offline pretraining. Box or Dict (vision) observations."""


def _spot_kwargs(
    args: Any, env_spec: OfflineEnvSpec, logger: Logger, eval_env: Any = None
) -> dict:
    from rl_garden.common.cli_args import resolve_critic_encoder_config, resolve_obs_groups_config

    kwargs = {
        **params_kwargs(args, SPOTParams),
        **run_kwargs(args, OfflineRun, checkpoint_dir=None, checkpoint_freq=0,
                     save_final_checkpoint=False,
                     eval_freq=args.eval_freq if eval_env is not None else 0),
        "env": env_spec,
        "logger": logger,
        "eval_env": eval_env,
        "encoder_config": args.encoder if args.obs.is_visual else None,
        "obs_groups": resolve_obs_groups_config(args),
        "critic_encoder_config": resolve_critic_encoder_config(args),
    }
    if args.encoder_sharing is not None:
        kwargs["encoder_sharing"] = args.encoder_sharing
    return kwargs


def build_spot(args, env_spec, logger, eval_env=None):
    from rl_garden.algorithms import SPOT
    from rl_garden.training.inspection import construct_agent

    return construct_agent(SPOT, **_spot_kwargs(args, env_spec, logger, eval_env))


def run_spot(args: SPOTArgs) -> None:
    from rl_garden.training.offline.runner import run_offline

    run_offline(args, build_agent=build_spot)




def _spot_algorithm_cls() -> type:
    from rl_garden.algorithms import SPOT

    return SPOT

registry.register(
    "spot", SPOTArgs, run_spot, algorithm_cls=_spot_algorithm_cls, build_agent=build_spot
)
