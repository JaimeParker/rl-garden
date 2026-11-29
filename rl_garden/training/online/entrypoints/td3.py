"""TD3 run function."""

from __future__ import annotations

from rl_garden.hyperparameters import params_kwargs
from rl_garden.hyperparameters.ddpg import DDPGRun
from rl_garden.hyperparameters.loop import run_kwargs
from rl_garden.hyperparameters.td3 import TD3Params

import warnings
from typing import Literal


def build_td3(args, env, eval_env, logger, checkpoint_dir):
    from rl_garden.common.cli_args import resolve_critic_encoder_config, resolve_obs_groups_config
    from rl_garden.algorithms.td3 import TD3
    from rl_garden.training.inspection import construct_agent

    if args.encoder.backbone != "drqv2_conv":
        warnings.warn(
            f"TD3's validated default encoder is 'drqv2_conv'; overriding "
            f"with --encoder.backbone {args.encoder.backbone!r} deviates from "
            "the DrQ-v2 paper architecture.",
            stacklevel=2,
        )
    # DDPG/TD3 requires image observations (see DDPG.__init__'s validated
    # default and _setup_model's "at least one image key" check) -- that
    # restriction is independent of critic_encoder_config/encoder_sharing,
    # which DDPG/TD3 does support (a distinct/differently-backboned critic
    # encoder over the same image+state keys).
    image_kwargs: dict = {
        "encoder_config": args.encoder if args.obs.is_visual else None,
        "obs_groups": resolve_obs_groups_config(args),
        "critic_encoder_config": resolve_critic_encoder_config(args),
    }
    if args.encoder_sharing is not None:
        image_kwargs["encoder_sharing"] = args.encoder_sharing

    agent = construct_agent(
        TD3,
        **params_kwargs(args, TD3Params),
        **run_kwargs(args, DDPGRun, checkpoint_dir=checkpoint_dir),
        env=env,
        eval_env=eval_env,
        mmap_dir=args.mmap_dir,
        mmap_mode=args.mmap_mode,
        replay_lazy_next_obs=args.replay_lazy_next_obs,
        replay_pin_sampled_batch=args.replay_pin_sampled_batch,
        image_augmentation_seed=args.seed + 1_000_003,
        logger=logger,
        **image_kwargs,
    )
    if args.load_checkpoint is not None:
        agent.load(args.load_checkpoint, load_replay_buffer=args.load_replay_buffer)
    return agent


def run_td3(args: TD3Args) -> None:
    from rl_garden.training.online.runner import run_online

    if args.mmap_dir is not None and args.load_replay_buffer:
        raise SystemExit(
            "--load-replay-buffer is not supported with --mmap-dir; "
            "use --mmap-mode open to resume the disk-backed buffer"
        )
    from rl_garden.common.env_args import make_env_request

    run_online(
        args,
        make_env_request=make_env_request,
        build_agent=build_td3,
        post_learn=lambda agent: agent.replay_buffer.flush(),
    )


# ---------------------------------------------------------------------------
# Args + registration
# ---------------------------------------------------------------------------

from dataclasses import dataclass

from rl_garden.common.cli_args import CheckpointArgs, ObservationArgs
from rl_garden.common.env_args import EnvBackendArgs, EnvRunArgs
from rl_garden.training.online.registry import registry


@dataclass
class TD3Args(TD3Params, EnvRunArgs, CheckpointArgs, ObservationArgs, EnvBackendArgs):
    """TD3 with multi-env backend support. Requires image observations
    (``DDPG``'s "at least one image observation key" check) -- pass
    ``--obs.rgb <camera>`` (optionally ``--obs.depth <camera>``).

    ManiSkill-specific: ``--maniskill.sim-backend``, ``--maniskill.render-backend``,
    ``--maniskill.reward-mode``.
    """

    # --- Env (overrides EnvRunArgs' defaults) ---

    control_mode: str = "pd_ee_delta_pose"

    # --- Training ---

    total_timesteps: int = 1_000_000
    buffer_device: str = "cuda"
    mmap_dir: str | None = None
    mmap_mode: Literal["create", "open"] = "create"

    # --- DDPG ---


    # --- TD3 ---


    # --- Checkpoint (overrides CheckpointArgs' default) ---

    load_replay_buffer: bool = False

    # --- Replay buffer (not part of CheckpointArgs) ---

    replay_lazy_next_obs: bool = False
    replay_pin_sampled_batch: bool = False


def _td3_algorithm_cls() -> type:
    from rl_garden.algorithms.td3 import TD3

    return TD3


registry.register(
    "td3", TD3Args, run_td3, algorithm_cls=_td3_algorithm_cls, build_agent=build_td3
)
