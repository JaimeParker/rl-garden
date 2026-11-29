"""FloQ (Farebrother et al., arXiv 2509.06863) offline-to-online run function.

Reuses the shared ``run_off2on`` runner (``rl_garden/training/off2on/runner.py``)
unmodified, matching ``acfql.py``'s shape: only a ``build_floq`` callback is
needed here.

State-only observations by default; pass ``--obs.rgb <camera>`` for
CNN-based Dict/RGBD observations. Mirrors ``ACFQLArgs``: fields inlined
against ``FQLTrainingArgs``, ``ObservationArgs``, ``EnvBackendArgs`` rather
than adding a new class to ``off2on/_args.py`` -- ``Off2OnFloQ`` has no
action chunking, so the chunking-only fields on ``ACFQLArgs``
(``horizon_length``, ``actor_type``, ``actor_num_samples``) are dropped and
the 13 floq fields are added instead.

Group-norm options reach the constructor; the flow actor does not consume
``actor_use_group_norm``. The replacement flow critic does not consume
``critic_use_group_norm`` or ``num_groups`` either.
``warmup_steps`` maps to ``initial_training_phase`` (default 0 means no
warmup). Inherited ``critic_subsample_size``, ``actor_dropout_rate`` and
``std_parameterization`` have no corresponding FQL constructor options and
remain unused.
"""

from __future__ import annotations

from rl_garden.hyperparameters import params_kwargs
from rl_garden.hyperparameters.fql import Off2OnFloQParams
from rl_garden.hyperparameters.loop import OffPolicyRun, run_kwargs


def build_floq(args, env, eval_env, logger, checkpoint_dir):
    from rl_garden.algorithms import Off2OnFloQ
    from rl_garden.training.inspection import construct_agent
    from rl_garden.training.off2on.args import initial_training_phase_from_args

    from rl_garden.common.cli_args import resolve_critic_encoder_config, resolve_obs_groups_config

    image_kwargs: dict = {
        "encoder_config": args.encoder if args.obs.is_visual else None,
        "obs_groups": resolve_obs_groups_config(args),
        "critic_encoder_config": resolve_critic_encoder_config(args),
    }
    if args.encoder_sharing is not None:
        image_kwargs["encoder_sharing"] = args.encoder_sharing

    learning_kwargs = params_kwargs(args, Off2OnFloQParams)
    learning_kwargs["net_arch"] = list(args.net_arch) if args.net_arch is not None else None

    agent = construct_agent(
        Off2OnFloQ,
        **learning_kwargs,
        # The agent's cadence is --online-eval-freq (0 when unset), not --eval-freq.
        **run_kwargs(args, OffPolicyRun, checkpoint_dir=checkpoint_dir,
                     eval_freq=args.online_eval_freq or 0),
        env=env,
        eval_env=eval_env,
        **image_kwargs,
        actor_use_group_norm=args.actor_use_group_norm,
        initial_training_phase=initial_training_phase_from_args(args),
        offline_sampling=args.offline_sampling,
        logger=logger,
    )
    if args.load_checkpoint is not None:
        agent.load(args.load_checkpoint, load_replay_buffer=args.load_replay_buffer)
    return agent


def run_floq(args: "FloQOff2OnArgs") -> None:
    from rl_garden.training.off2on.runner import run_off2on

    run_off2on(args, build_agent=build_floq, algorithm="floq")


# ---------------------------------------------------------------------------
# Args + registration
# ---------------------------------------------------------------------------

from dataclasses import dataclass  # noqa: E402
from typing import Literal

from rl_garden.common.cli_args import ObservationArgs  # noqa: E402
from rl_garden.common.env_args import EnvBackendArgs  # noqa: E402
from rl_garden.training.off2on.args import FQLTrainingArgs  # noqa: E402
from rl_garden.training.off2on.registry import registry  # noqa: E402


@dataclass
class FloQOff2OnArgs(Off2OnFloQParams, FQLTrainingArgs, ObservationArgs, EnvBackendArgs):
    """FloQ -- offline-to-online flow-matching-critic FQL (Farebrother et
    al. 2025, ``3rd_party/floq/agents/floq.py``). State-only observations by
    default; pass ``--obs.rgb <camera>`` for CNN-based Dict/RGBD observations.
    """

    online_replay_mode: Literal["empty", "append", "mixed"] = "append"
    warmup_steps: int = 0
    # The off2on family's update-to-data ratio; the class default is 1.0.
    utd: float = 4.0


def _off2_on_flo_q_algorithm_cls() -> type:
    from rl_garden.algorithms import Off2OnFloQ

    return Off2OnFloQ

registry.register(
    "floq",
    FloQOff2OnArgs,
    run_floq,
    algorithm_cls=_off2_on_flo_q_algorithm_cls,
    build_agent=build_floq,
)
