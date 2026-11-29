"""AWAC offline-to-online training registration.

Builds ``Off2OnAWAC`` and reuses the same ``_runner.run_off2on`` orchestration
as ``iql``/``wsrl``/``calql``. AWAC needs no online-switch override, so this
preset mirrors ``Off2OnIQL``'s (no warmup, mixed replay retained by default).
"""

from dataclasses import dataclass
from typing import Literal

from rl_garden.common.cli_args import ObservationArgs
from rl_garden.common.env_args import EnvBackendArgs
from rl_garden.hyperparameters import params_kwargs
from rl_garden.hyperparameters.awac import Off2OnAWACParams
from rl_garden.hyperparameters.loop import OffPolicyRun, run_kwargs
from rl_garden.training.off2on.args import (
    Off2OnCommonArgs,
    initial_training_phase_from_args,
)
from rl_garden.training.off2on.registry import registry


@dataclass
class AWACOff2OnArgs(Off2OnAWACParams, Off2OnCommonArgs, ObservationArgs, EnvBackendArgs):
    """AWAC off2on args: no warmup, mixed replay, adaptive ratio.

    State-only observations by default; pass ``--obs.rgb <camera>`` for
    Dict/RGBD observations.
    """

    # The off2on family defaults (Off2OnCommonArgs): Off2OnAWACParams comes first in
    # the bases, so its own (2 critics, no layer norm) would win otherwise.
    n_critics: int = 10
    actor_use_layer_norm: bool = True
    critic_use_layer_norm: bool = True

    utd: float = 4.0

    warmup_steps: int = 0
    online_replay_mode: Literal["empty", "append", "mixed"] = "mixed"
    offline_data_ratio: float | str = "auto"


def build_awac(args: AWACOff2OnArgs, env, eval_env, logger, checkpoint_dir):
    from rl_garden.common.cli_args import (
        resolve_critic_encoder_config,
        resolve_obs_groups_config,
    )
    from rl_garden.algorithms import Off2OnAWAC
    from rl_garden.training.inspection import construct_agent

    # AWAC only supports state observations (no images) -- see
    # AWACCore._setup_model's own ObservationContractError guard. It does
    # support a distinct critic encoder/encoder_sharing (state_<name> keys
    # are STATE modality, not images, so an asymmetric privileged-critic
    # state key is still allowed).
    image_kwargs: dict = {
        "encoder_config": args.encoder if args.obs.is_visual else None,
        "obs_groups": resolve_obs_groups_config(args),
        "critic_encoder_config": resolve_critic_encoder_config(args),
    }
    if args.encoder_sharing is not None:
        image_kwargs["encoder_sharing"] = args.encoder_sharing

    agent = construct_agent(
        Off2OnAWAC,
        **params_kwargs(args, Off2OnAWACParams),
        **run_kwargs(args, OffPolicyRun, checkpoint_dir=checkpoint_dir),
        env=env,
        eval_env=eval_env,
        offline_sampling=args.offline_sampling,
        initial_training_phase=initial_training_phase_from_args(args),
        logger=logger,
        **image_kwargs,
    )
    if args.load_checkpoint is not None:
        agent.load(args.load_checkpoint, load_replay_buffer=args.load_replay_buffer)
    return agent


def run_awac(args: AWACOff2OnArgs) -> None:
    from rl_garden.training.off2on.runner import run_off2on

    run_off2on(args, build_agent=build_awac, algorithm="awac")




def _off2_on_awac_algorithm_cls() -> type:
    from rl_garden.algorithms import Off2OnAWAC

    return Off2OnAWAC

registry.register(
    "awac",
    AWACOff2OnArgs,
    run_awac,
    algorithm_cls=_off2_on_awac_algorithm_cls,
    build_agent=build_awac,
)
