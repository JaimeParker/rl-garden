"""``TDMPC2Multitask``: offline multitask training, ported from the
``cfg.multitask`` branches of ``3rd_party/tdmpc2/tdmpc2/{tdmpc2.py,
trainer/offline_trainer.py}``.

Scope for this port (see the brainstorming session this was planned from):

- **Offline only, matching upstream exactly.** Upstream's ``train.py:52``
  picks ``OfflineTrainer`` (never ``OnlineTrainer``) whenever
  ``cfg.multitask`` -- multitask training never touches a live env; data
  comes entirely from a pre-converted dataset (see
  ``rl_garden.buffers.tdmpc2_multitask_dataset``). This class therefore sits on
  ``OfflineModelBasedAlgorithm`` (``OfflineRLAlgorithm`` + the shared
  three-hook gradient step) with ``TDMPC2Core`` for the losses/optimizers
  it shares with the single-task ``TDMPC2``; the generic
  ``run_offline_pretraining`` loop drives its inherited ``train()``.
- **No CEM planner / no eval.** The planner (``act()``/``_plan()`` upstream)
  is only invoked for live rollout, which multitask training never does in
  this port -- evaluation (upstream's ``OfflineTrainer.eval()``, which needs
  a DMControl/MetaWorld-backed ``MultitaskWrapper``-equivalent env) is a
  deliberately deferred future extension, not attempted here.
- **No termination head / no episodic tasks.** Same reasoning as the
  single-task port: without a live rollout there is no notion of a "true"
  terminal transition distinct from a truncated one in this buffer's data,
  and upstream's own task sets default to non-episodic anyway.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, Optional, Sequence

import torch

from rl_garden.hyperparameters.loop import OfflineRun
from rl_garden.hyperparameters.tdmpc2 import TDMPC2MultitaskParams
from rl_garden.algorithms.offline import OfflineEnvSpec
from rl_garden.algorithms.offline_model_based import OfflineModelBasedAlgorithm
from rl_garden.algorithms.tdmpc2 import TDMPC2Core, _compute_discount
from rl_garden.buffers.mmap_multitask_episode_buffer import MmapMultitaskEpisodeBuffer
from rl_garden.buffers.mmap_storage import MmapMode
from rl_garden.common.logger import Logger
from rl_garden.policies.tdmpc2_multitask_policy import MultitaskTDMPC2Policy
from rl_garden.world_models.base import State
from rl_garden.world_models.batch import SequenceBatch
from rl_garden.world_models.multitask_latent_consistency import MultitaskWorldModel


class TDMPC2Multitask(TDMPC2Core, OfflineModelBasedAlgorithm):
    _compatible_checkpoint_algorithms = ("TDMPC2Multitask",)
    checkpoint_eval_unsupported_reason = (
        "multitask evaluation is not implemented (MultitaskTDMPC2Policy.predict "
        "raises NotImplementedError)"
    )

    params_class = TDMPC2MultitaskParams

    def __init__(
        self,
        env: OfflineEnvSpec,
        *,
        tasks: Sequence[str],
        obs_dims: Sequence[int],
        action_dims: Sequence[int],
        episode_lengths: Sequence[int],
        mmap_dir: str | Path,
        mmap_mode: MmapMode = "create",
        logger: Optional[Logger] = None,
        params: TDMPC2MultitaskParams | None = None,
        run: OfflineRun | None = None,
        **overrides: Any,
    ) -> None:
        params, run = self._resolve_inputs(params, run, overrides)
        if not (len(tasks) == len(obs_dims) == len(action_dims) == len(episode_lengths)):
            raise ValueError(
                "tasks/obs_dims/action_dims/episode_lengths must all have the "
                f"same length, got {len(tasks)}/{len(obs_dims)}/{len(action_dims)}/"
                f"{len(episode_lengths)}."
            )
        input_params = params
        # Per-task discounts come from the episode lengths (_setup_model); the episode
        # sampler does not read offline_sampling.
        params = dataclasses.replace(params, gamma=0.99, offline_sampling="with_replace")
        # MmapMultitaskEpisodeBuffer is always CPU-backed; v1 has no multitask eval path
        # (see module docstring).
        run = dataclasses.replace(
            run, buffer_device="cpu", eval_freq=0, num_eval_steps=50, num_eval_episodes=100
        )
        super().__init__(env, eval_env=None, logger=logger, params=params, run=run)
        self._bind_params(params)
        self.params = input_params
        self.tasks = list(tasks)
        self.obs_dims = list(obs_dims)
        self.action_dims = list(action_dims)
        self.episode_lengths = list(episode_lengths)
        self.mmap_dir = mmap_dir
        self.mmap_mode = mmap_mode
        self._init_tdmpc2_params(
            params=params,
        )

        self._setup_model()

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def _setup_model(self) -> None:
        # NOTE: no `.to(self.device)` here -- deferred to the single
        # `self.policy = MultitaskTDMPC2Policy(...).to(self.device)` call
        # below, mirroring TDMPC2._setup_model's ordering (see that
        # method's comment).
        world_model = MultitaskWorldModel(
            num_tasks=len(self.tasks),
            obs_dims=self.obs_dims,
            action_dims=self.action_dims,
            task_dim=self.task_dim,
            latent_dim=self.latent_dim,
            enc_dim=self.enc_dim,
            num_enc_layers=self.num_enc_layers,
            mlp_dim=self.mlp_dim,
            simnorm_dim=self.simnorm_dim,
            num_bins=self.num_bins,
            vmin=self.vmin,
            vmax=self.vmax,
            rho=self.rho,
        )

        self.discount = torch.tensor(
            [
                _compute_discount(ep_len, self.discount_denom, self.discount_min, self.discount_max)
                for ep_len in self.episode_lengths
            ],
            device=self.device,
        )

        self.policy = MultitaskTDMPC2Policy(
            world_model,
            mlp_dim=self.mlp_dim,
            num_q=self.num_q,
            dropout=self.dropout,
            log_std_min=self.log_std_min,
            log_std_max=self.log_std_max,
            tau=self.tau,
        ).to(self.device)
        world_model = self.policy.world_model  # now on self.device
        self._build_tdmpc2_optimizers()

        self.replay_buffer = MmapMultitaskEpisodeBuffer(
            obs_dim=world_model.obs_dim,
            action_dim=world_model.action_dim,
            buffer_size=self.buffer_size,
            horizon=self.horizon,
            mmap_dir=self.mmap_dir,
            mmap_mode=self.mmap_mode,
            storage_device="cpu",
            sample_device=self.device,
        )

    # ------------------------------------------------------------------
    # Gradient step: OfflineModelBasedAlgorithm's three hooks.
    # ------------------------------------------------------------------

    def _td_target(
        self,
        next_z: torch.Tensor,
        reward: torch.Tensor,
        discount: torch.Tensor,
        task: torch.Tensor,
    ) -> torch.Tensor:
        action, _ = self.policy.pi(next_z, task)
        return reward + discount * self.policy.Q(next_z, action, task, return_type="min", target=True)

    def _update_model(self, batch) -> tuple[dict[str, float], State]:
        """Consistency + reward + **value** losses in one joint
        ``world_optimizer`` backward, as ``TDMPC2._update_model`` (no
        termination head here); per-task discount in the TD target."""
        world_model = self.policy.world_model
        obs, action, reward, task = batch.obs, batch.action, batch.reward, batch.task
        reward = reward.unsqueeze(-1)
        discount = self.discount[task].unsqueeze(-1)

        with torch.no_grad():
            next_z = world_model.encode(obs[1:], task)
            td_targets = self._td_target(next_z, reward, discount, task)

        world_model.train()
        model_batch = SequenceBatch(obs=obs, action=action, reward=reward, task=task, next_z=next_z)
        losses, posterior = world_model.model_loss(model_batch)

        # posterior["z"] is live (graph-attached) -- the
        # critic's value loss reads it directly so its gradient reaches the
        # world model's dynamics/encoder too, matching upstream's single
        # shared graph, with no second rollout call needed.
        qs = self.policy.Q(posterior["z"][:-1], action, task, return_type="all")
        value_loss = self._value_loss(qs, td_targets)

        total_loss = (
            self.consistency_coef * losses["consistency_loss"]
            + self.reward_coef * losses["reward_loss"]
            + self.value_coef * value_loss
        )
        grad_norm = self._step_world_optimizer(total_loss)

        metrics = {
            "consistency_loss": float(losses["consistency_loss"].detach()),
            "reward_loss": float(losses["reward_loss"].detach()),
            "value_loss": float(value_loss.detach()),
            "total_loss": float(total_loss.detach()),
            "grad_norm": float(grad_norm),
        }
        return metrics, posterior

    def _update_actor_critic(self, batch, posterior: State) -> dict[str, float]:
        # .detach(): the world model was already stepped in _update_model --
        # see TDMPC2._update_actor_critic.
        return self._update_pi(posterior["z"].detach(), (batch.task,))

    def _update_targets(self) -> None:
        super()._update_targets()
        self.policy.world_model.eval()

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    def _checkpoint_metadata(self) -> dict[str, Any]:
        return {
            **super()._checkpoint_metadata(),
            "tasks": self.tasks,
            "obs_dims": self.obs_dims,
            "action_dims": self.action_dims,
            "episode_lengths": self.episode_lengths,
        }
