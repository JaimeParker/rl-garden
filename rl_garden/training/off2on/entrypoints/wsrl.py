"""WSRL offline-to-online training registration."""

from dataclasses import dataclass, field
from typing import Literal, Optional

from rl_garden.common.cli_args import PolicyModuleArgs
from rl_garden.common.env_args import EnvBackendArgs
from rl_garden.hyperparameters import params_kwargs
from rl_garden.hyperparameters.cql import CalQLRolloutRun, WSRLParams
from rl_garden.hyperparameters.loop import run_kwargs
from rl_garden.training.off2on.args import (
    VisionWSRLTrainingArgs,
    initial_training_phase_from_args,
)
from rl_garden.training.off2on.registry import registry


@dataclass
class WSRLOff2OnArgs(VisionWSRLTrainingArgs, PolicyModuleArgs, EnvBackendArgs):
    """WSRL args. State-only observations by default; pass
    ``--obs.rgb <camera>`` for Dict/RGBD observations."""

    net_arch: Optional[tuple[int, ...] | dict[str, tuple[int, ...]]] = field(
        default_factory=lambda: {"pi": (256, 256, 256), "qf": (256, 256, 256)}
    )

    # Image-observation replay defaults of the WSRL off2on recipe.
    buffer_size: int = 200_000
    batch_size: int = 512
    utd: float = 0.25

    bootstrap_at_done: Literal["always", "never", "truncated"] = "truncated"


def build_wsrl(args: WSRLOff2OnArgs, env, eval_env, logger, checkpoint_dir):
    from rl_garden.algorithms import WSRL
    from rl_garden.common.cli_args import (
        policy_module_kwargs,
        resolve_critic_encoder_config,
        resolve_obs_groups_config,
    )
    from rl_garden.training.inspection import construct_agent

    image_kwargs: dict = {
        "encoder_config": args.encoder if args.obs.is_visual else None,
        "obs_groups": resolve_obs_groups_config(args),
        "critic_encoder_config": resolve_critic_encoder_config(args),
    }
    if args.encoder_sharing is not None:
        image_kwargs["encoder_sharing"] = args.encoder_sharing

    agent = construct_agent(
        WSRL,
        **params_kwargs(args, WSRLParams),
        **run_kwargs(args, CalQLRolloutRun, checkpoint_dir=checkpoint_dir),
        env=env,
        eval_env=eval_env,
        use_compile=args.use_compile,
        compile_mode=args.compile_mode,
        initial_training_phase=initial_training_phase_from_args(args),
        offline_sampling=args.offline_sampling,
        logger=logger,
        **image_kwargs,
        **policy_module_kwargs(args),
    )
    if args.load_checkpoint is not None:
        agent.load(args.load_checkpoint, load_replay_buffer=args.load_replay_buffer)
    return agent


def run_wsrl(args: WSRLOff2OnArgs) -> None:
    from rl_garden.training.off2on.runner import run_off2on

    run_off2on(args, build_agent=build_wsrl, algorithm="wsrl")




def _wsrl_algorithm_cls() -> type:
    from rl_garden.algorithms import WSRL

    return WSRL

registry.register(
    "wsrl", WSRLOff2OnArgs, run_wsrl, algorithm_cls=_wsrl_algorithm_cls, build_agent=build_wsrl
)
