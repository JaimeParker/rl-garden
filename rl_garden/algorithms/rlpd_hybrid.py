"""RLPDHybrid: RLPD's continuous ee-pose actor/critic unchanged, plus an
independent discrete Double-DQN head for a hybrid continuous+discrete
gripper action space (HIL-SERL's ``sac_hybrid_single``). The last
``num_grippers`` action dims are the grippers (``RLPDHybridPolicy``'s layout);
the DQN head picks one of ``3 ** num_grippers`` joint gripper actions. No existing
algorithm in this repo adds a brand-new network+optimizer via subclassing
(RLPD-over-SAC and TD3-over-DDPG only add hooks/hyperparameters onto
networks the parent already owns), so this follows ``AGENTS.md``'s
explicit-optimizer-ownership rule directly: ``discrete_critic`` and
``dqn_optimizer`` are separate, explicit attributes, never folded into
``q_optimizer``.
"""
from __future__ import annotations

from typing import Any, Optional

import torch
import torch.nn.functional as F

from rl_garden.hyperparameters.loop import OffPolicyRun
from rl_garden.hyperparameters.sac import RLPDHybridParams
from rl_garden.algorithms.rlpd import RLPD
from rl_garden.buffers.demo_intervention import DemoInterventionMixin
from rl_garden.buffers.memory_efficient_buffer import MemoryEfficientReplayBuffer
from rl_garden.buffers.replay_buffer import ReplayBuffer
from rl_garden.common.optim import make_optimizer
from rl_garden.common.utils import polyak_update
from rl_garden.policies.rlpd_hybrid_policy import (
    RLPDHybridPolicy,
    encode_gripper_labels,
)


def _discrete_labels_from_actions(actions: torch.Tensor, num_grippers: int = 1) -> torch.Tensor:
    """The joint discrete index of the recorded gripper actions (the last
    ``num_grippers`` action dims); see ``encode_gripper_labels``."""
    return encode_gripper_labels(actions[..., -num_grippers:])


class RLPDHybrid(DemoInterventionMixin, RLPD):
    _compatible_checkpoint_algorithms = ("RLPDHybrid",)
    policy_class = RLPDHybridPolicy

    params_class = RLPDHybridParams

    def __init__(
        self,
        env: Any,
        eval_env: Optional[Any] = None,
        *,
        memory_efficient_buffer: bool = False,
        memory_efficient_frame_stack: int = 1,
        params: Optional[RLPDHybridParams] = None,
        run: Optional[OffPolicyRun] = None,
        **rlpd_kwargs: Any,
    ) -> None:
        input_names = (
            self.params_class.__dataclass_fields__.keys()
            | self.run_class.__dataclass_fields__.keys()
        )
        overrides = {name: rlpd_kwargs.pop(name) for name in tuple(rlpd_kwargs)
                     if name in input_names}
        params, run = self._resolve_inputs(params, run, overrides)
        discrete_hidden_dim = params.discrete_hidden_dim
        discrete_lr = params.discrete_lr
        discrete_tau = params.discrete_tau
        use_grasp_penalty = params.use_grasp_penalty
        num_grippers = params.num_grippers
        self.num_grippers = int(num_grippers)
        self.discrete_hidden_dim = discrete_hidden_dim
        self.discrete_lr = discrete_lr
        self._discrete_tau = discrete_tau
        self.use_grasp_penalty = use_grasp_penalty
        self.memory_efficient_buffer = memory_efficient_buffer
        self.memory_efficient_frame_stack = memory_efficient_frame_stack
        super().__init__(env, eval_env, params=params, run=run, **rlpd_kwargs)
        if self.use_grasp_penalty:
            self._extra_batch_slice_keys = (*self._extra_batch_slice_keys, "grasp_penalty")

    def _policy_kwargs(self, observation_space) -> dict[str, Any]:
        kwargs = {
            **super()._policy_kwargs(observation_space),
            "discrete_hidden_dims": (self.discrete_hidden_dim,),
        }
        # Single-gripper policies keep the policy's default and their keyword set.
        if self.num_grippers != 1:
            kwargs["num_grippers"] = self.num_grippers
        return kwargs

    def _build_replay_buffer(self):
        if not self.use_grasp_penalty and not self.memory_efficient_buffer:
            return super()._build_replay_buffer()
        # obs_space is always Dict (boundary normalization is unconditional),
        # so only nstep == 1 remains to check here.
        obs_space = self.env.single_observation_space
        if self.nstep > 1:
            raise ValueError(
                "use_grasp_penalty/memory_efficient_buffer require nstep == "
                "1 (no NStepReplayBuffer grasp_penalty column or dedup "
                "support this round)."
            )
        if self.memory_efficient_buffer:
            return MemoryEfficientReplayBuffer(
                observation_space=obs_space,
                action_space=self.env.single_action_space,
                num_envs=self.num_envs,
                buffer_size=self.buffer_size,
                image_keys=self.observation_encoders.schema.image_keys,
                frame_stack=self.memory_efficient_frame_stack,
                storage_device=self.buffer_device,
                sample_device=self.device,
                store_grasp_penalty=self.use_grasp_penalty,
                mmap_dir=self.mmap_dir,
                mmap_mode=self.mmap_mode,
            )
        return ReplayBuffer(
            observation_space=obs_space,
            action_space=self.env.single_action_space,
            num_envs=self.num_envs,
            buffer_size=self.buffer_size,
            storage_device=self.buffer_device,
            sample_device=self.device,
            mmap_dir=self.mmap_dir,
            mmap_mode=self.mmap_mode,
            store_grasp_penalty=True,
        )

    def _build_prior_data_buffer(self, buffer_size: int):
        # The online buffer samples ``GraspPenaltyReplayBufferSample`` under
        # ``use_grasp_penalty``; mixing needs the demo buffer to sample the
        # same dataclass (nstep == 1 is already enforced by the online buffer).
        if not self.use_grasp_penalty:
            return super()._build_prior_data_buffer(buffer_size)
        return ReplayBuffer(
            observation_space=self.env.single_observation_space,
            action_space=self.env.single_action_space,
            num_envs=1,
            buffer_size=buffer_size,
            storage_device=self.buffer_device,
            sample_device=self.device,
            store_grasp_penalty=True,
        )

    def _replay_buffer_add_kwargs(
        self, action_context, obs, next_obs, real_next_obs, infos, need_final_obs
    ) -> dict[str, Any]:
        kwargs = super()._replay_buffer_add_kwargs(
            action_context, obs, next_obs, real_next_obs, infos, need_final_obs
        )
        if self.use_grasp_penalty and "grasp_penalty" in infos:
            kwargs["grasp_penalty"] = infos["grasp_penalty"]
        return kwargs

    def _replay_buffer_step_kwargs(
        self,
        terminations: torch.Tensor,
        truncations: torch.Tensor,
    ) -> dict[str, Any]:
        kwargs = super()._replay_buffer_step_kwargs(terminations, truncations)
        if not self.memory_efficient_buffer:
            return kwargs
        # The stored `done` is the bootstrap flag (terminations only by
        # default); the frame-stack window needs every episode boundary.
        return {**kwargs, "episode_end": terminations | truncations}

    def _setup_model(self) -> None:
        super()._setup_model()
        self.dqn_optimizer = make_optimizer(
            list(self.policy.discrete_critic_parameters()),
            lr=self.discrete_lr,
        )

    def _critic_forward(self, obs, actions, target: bool = False):
        # The continuous critic was built for the non-gripper action dims
        # only (RLPDHybridPolicy strips the last num_grippers dims); ``actions`` here is
        # always a raw recorded action from the replay buffer (full env
        # action width), never an actor-generated sample -- SACCore only
        # calls this from `_critic_loss`, and the actor-loss path goes
        # through `policy.min_q_value` with the actor's own (already
        # correctly-shaped) continuous sample instead.
        return super()._critic_forward(obs, actions[..., : -self.num_grippers], target=target)

    @property
    def _discrete_tau_value(self) -> float:
        return self._discrete_tau if self._discrete_tau is not None else self.tau

    def _train_discrete_critic(self, gradient_steps: int) -> None:
        for _ in range(gradient_steps):
            data = self._sample_train_batch(self.batch_size)
            self.policy.prepare_batch_all(data.obs, data.next_obs)
            labels = _discrete_labels_from_actions(data.actions, self.num_grippers)

            features = self.policy.extract_critic_features(data.obs, stop_gradient=True)
            q_pred = self.policy.discrete_critic(features).gather(-1, labels.unsqueeze(-1)).squeeze(-1)

            with torch.no_grad():
                next_features = self.policy.extract_critic_features(data.next_obs, stop_gradient=True)
                next_online_q = self.policy.discrete_critic(next_features)
                next_action = next_online_q.argmax(dim=-1, keepdim=True)
                next_target_q = self.policy.discrete_target_critic(next_features)
                next_q = next_target_q.gather(-1, next_action).squeeze(-1)
                rewards = data.rewards + data.grasp_penalty if self.use_grasp_penalty else data.rewards
                target = rewards.reshape(-1) + self._target_discounts(data).reshape(-1) * next_q

            loss = F.mse_loss(q_pred, target)
            self.dqn_optimizer.zero_grad()
            loss.backward()
            self.dqn_optimizer.step()

            polyak_update(
                self.policy.discrete_critic.parameters(),
                self.policy.discrete_target_critic.parameters(),
                self._discrete_tau_value,
            )

    def train(self, gradient_steps: int, compute_info: bool = False) -> dict[str, float]:
        info = super().train(gradient_steps, compute_info)
        self._train_discrete_critic(gradient_steps)
        return info

    def _optimizer_names(self) -> tuple[str, ...]:
        return (*super()._optimizer_names(), "dqn_optimizer")

    def _checkpoint_metadata(self) -> dict[str, Any]:
        return {
            **super()._checkpoint_metadata(),
        }

    def _bind_params(self, params: RLPDHybridParams) -> None:
        super()._bind_params(params)
        self.num_grippers = int(params.num_grippers)
