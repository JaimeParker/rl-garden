"""TD-MPC2 run function."""

from __future__ import annotations


def _tdmpc2_env_request(args, run_name):
    from rl_garden.common.env_args import make_env_request

    if args.num_envs != 1 or args.num_eval_envs != 1:
        raise ValueError(
            "TDMPC2 requires --num_envs 1 --num_eval_envs 1 (vectorized rollout "
            f"is not supported in this port); got num_envs={args.num_envs}, "
            f"num_eval_envs={args.num_eval_envs}."
        )
    return make_env_request(args, run_name)


def build_tdmpc2(args, env, eval_env, logger, checkpoint_dir):
    from rl_garden.hyperparameters import params_kwargs
    from rl_garden.hyperparameters.loop import OffPolicyRun, run_kwargs
    from rl_garden.hyperparameters.tdmpc2 import TDMPC2Params
    from rl_garden.common.cli_args import resolve_obs_groups_config
    from rl_garden.algorithms.tdmpc2 import TDMPC2
    from rl_garden.training.inspection import construct_agent

    # TDMPC2 only accepts encoder_config/obs_groups/image_augmentation_seed
    # (no distinct critic encoder; encoder_sharing is a fixed "shared" class
    # attribute, not a constructor kwarg; asymmetric --obs-groups and
    # --critic-encoder are rejected at preflight).
    image_kwargs = {
        "encoder_config": args.encoder if args.obs.is_visual else None,
        "obs_groups": resolve_obs_groups_config(args),
        "image_augmentation_seed": args.seed + 1_000_003,
    }

    agent = construct_agent(
        TDMPC2,
        **params_kwargs(args, TDMPC2Params),
        **run_kwargs(args, OffPolicyRun, checkpoint_dir=checkpoint_dir),
        env=env,
        eval_env=eval_env,
        episode_length=args.episode_length,
        seed_steps=args.seed_steps,
        episodic=args.episodic,
        termination_coef=args.termination_coef,
        logger=logger,
        **image_kwargs,
    )
    if args.load_checkpoint is not None:
        agent.load(args.load_checkpoint, load_replay_buffer=args.load_replay_buffer)
    return agent


def run_tdmpc2(args: TDMPC2Args) -> None:
    from rl_garden.training.online.runner import run_online

    obs_tag = f"rgbd_{args.encoder.backbone}" if args.obs.is_visual else "state"
    run_online(
        args,
        obs_tag=obs_tag,
        make_env_request=_tdmpc2_env_request,
        build_agent=build_tdmpc2,
    )


# ---------------------------------------------------------------------------
# Args + registration
# ---------------------------------------------------------------------------

from dataclasses import dataclass

from rl_garden.common.env_args import EnvBackendArgs
from rl_garden.training.online.args import VisionTDMPC2TrainingArgs
from rl_garden.training.online.registry import registry


@dataclass
class TDMPC2Args(VisionTDMPC2TrainingArgs, EnvBackendArgs):
    """TD-MPC2 — implicit world model + CEM/MPPI planner (single-task,
    single-env only; see ``rl_garden.algorithms.tdmpc2`` module docstring).

    Env backend: ``--env_backend maniskill`` (default) or any other registered backend.
    State-only observations by default; pass ``--obs.rgb <camera>`` for
    Dict/RGBD observations.
    """

    buffer_size: int = 200_000


def _tdmpc2_algorithm_cls() -> type:
    from rl_garden.algorithms.tdmpc2 import TDMPC2

    return TDMPC2


registry.register(
    "tdmpc2",
    TDMPC2Args,
    run_tdmpc2,
    algorithm_cls=_tdmpc2_algorithm_cls,
    build_agent=build_tdmpc2,
)
