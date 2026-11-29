"""IQL offline-to-online training registration.

Builds ``Off2OnIQL`` and reuses the same ``_runner.run_off2on`` orchestration
as ``wsrl``/``calql``. Confirmed against the reference WSRL/IQL JAX
implementation: IQL needs no online-switch override, so this preset mirrors
``Off2OnCalQL``'s (no warmup, mixed replay retained by default) rather than
WSRL's warmup-then-discard preset.
"""

from dataclasses import dataclass

from typing import Literal, Optional

from rl_garden.hyperparameters import params_kwargs
from rl_garden.hyperparameters.iql import Off2OnIQLParams, Off2OnIQLRun
from rl_garden.hyperparameters.loop import run_kwargs

from rl_garden.common.env_args import EnvBackendArgs
from rl_garden.training.off2on.args import (
    VisionIQLOff2OnTrainingArgs,
    initial_training_phase_from_args,
)
from rl_garden.training.off2on.registry import registry


@dataclass
class IQLOff2OnArgs(VisionIQLOff2OnTrainingArgs, EnvBackendArgs):
    """IQL off2on args: no warmup, mixed replay, adaptive ratio.

    State-only observations by default; pass ``--obs.rgb <camera>`` for
    Dict/RGBD observations.
    """

    n_critics: int = 10
    critic_subsample_size: Optional[int] = 2
    actor_use_layer_norm: bool = True
    critic_use_layer_norm: bool = True

    # Image-observation replay defaults of the IQL off2on recipe.
    buffer_size: int = 200_000
    batch_size: int = 512
    utd: float = 0.25

    warmup_steps: int = 0
    online_replay_mode: Literal["empty", "append", "mixed"] = "mixed"
    offline_data_ratio: float | str = "auto"
    bootstrap_at_done: Literal["always", "never", "truncated"] = "truncated"
    num_eval_episodes: int | None = None


def build_iql(args: IQLOff2OnArgs, env, eval_env, logger, checkpoint_dir):
    from rl_garden.common.cli_args import resolve_critic_encoder_config, resolve_obs_groups_config
    from rl_garden.algorithms import Off2OnIQL
    from rl_garden.training.inspection import construct_agent

    image_kwargs: dict = {
        "encoder_config": args.encoder if args.obs.is_visual else None,
        "obs_groups": resolve_obs_groups_config(args),
        "critic_encoder_config": resolve_critic_encoder_config(args),
    }
    if args.encoder_sharing is not None:
        image_kwargs["encoder_sharing"] = args.encoder_sharing

    agent = construct_agent(
        Off2OnIQL,
        **params_kwargs(args, Off2OnIQLParams),
        **run_kwargs(args, Off2OnIQLRun, checkpoint_dir=checkpoint_dir),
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


def run_iql(args: IQLOff2OnArgs) -> None:
    from rl_garden.training.off2on.runner import run_off2on

    run_off2on(args, build_agent=build_iql, algorithm="iql")




def _off2_on_iql_algorithm_cls() -> type:
    from rl_garden.algorithms import Off2OnIQL

    return Off2OnIQL

registry.register(
    "iql",
    IQLOff2OnArgs,
    run_iql,
    algorithm_cls=_off2_on_iql_algorithm_cls,
    build_agent=build_iql,
)
