"""GAIL (Ho & Ermon 2016, https://arxiv.org/abs/1606.03476): PPO generator +
adversarial discriminator, ported from ``3rd_party/imitation``'s
``algorithms/adversarial/{gail,common}.py`` (``GAIL``/``AdversarialTrainer``).
Upstream is deeply coupled to Stable-Baselines3 (``VecEnv``, numpy
``ReplayBuffer``); only the algorithm is ported, not the code.

Each round: PPO's own rollout collects a window of environment transitions
under the *current* discriminator's reward (substituted by
``rl_garden.envs.wrappers.gail_reward.GAILRewardWrapper``, wrapped around
``self.env`` in ``_setup_model()`` -- no changes to ``on_policy.py``/
``ppo.py``), PPO's own clipped-surrogate update trains the policy against
that reward, then the discriminator is updated via BCE classification of
"expert vs generator" ``(obs, action)`` samples (matching upstream's
``compute_train_stats``/``train_disc``, labels: expert=1, generator=0).

Upstream's own default discriminator config is
``BasicRewardNet(use_state=True, use_action=True, use_next_state=False,
use_done=False)`` -- the discriminator only needs ``(obs, action)``, both
already stored by ``RolloutBuffer`` every step, so no buffer schema change
is needed either. The discriminator is a critic-role consumer of the
actor/critic extractor contract (see ``rl_garden.policies.base.BasePolicy``):
its ``obs`` input is ``self.policy.extract_critic_features(obs)``, not a raw
observation, so it is schema-agnostic (Box, Dict/image via
``CombinedExtractor``, or a ``state_<name>``-augmented ``obs_groups.critic``
all reduce to the same flat vector by the time they reach
``GAILDiscriminator``) -- see ``GAILDiscriminator``'s own docstring.
``build_gail`` (``rl_garden/training/online/entrypoints/gail.py``) forwards
``--obs.*``/``--obs-groups.*``/``--encoder.*``/``--critic-encoder.*`` the same
way the ``ppo`` entrypoint does.

Expert demonstrations are loaded once at construction time into a plain
``ReplayBuffer`` via the existing
``rl_garden.buffers.d4rl_legacy_dataset.load_d4rl_legacy_dataset_to_replay_buffer``
-- no new dataset-loading code. That loader only ever fills the buffer's
``"state"`` key (``rl_garden.buffers.dataset_common.match_obs_to_buffer``
wraps every flat loader output as ``{"state": ...}``), so the demo buffer
is allocated on the critic-role keys only. ``_build_demo_buffer``
checks the discriminator's critic-role schema (``obs_groups.critic``, or the
full schema when unset) against that ``{"state"}`` limit and raises
``ObservationContractError`` naming any other key (an image or
``state_<name>`` key) instead of silently leaving it zero-filled on the
expert side while the generator side has real data -- see
``_build_demo_buffer`` below.
"""
from __future__ import annotations

from typing import Any, Optional

import torch
import torch.nn.functional as F
from gymnasium import spaces

from rl_garden.hyperparameters.loop import OnPolicyRun
from rl_garden.hyperparameters.ppo import GAILParams
from rl_garden.algorithms.ppo import PPO
from rl_garden.buffers.replay_buffer import ReplayBuffer
from rl_garden.common.optim import make_optimizer
from rl_garden.common.types import Obs
from rl_garden.envs.wrappers.gail_reward import GAILRewardWrapper
from rl_garden.networks.discriminator import GAILDiscriminator


class GAIL(PPO):
    """GAIL: PPO generator with reward substituted by an adversarially
    trained discriminator.

    ``demo_env_id=None`` builds an agent without demonstrations, which can act
    and load a checkpoint but not train."""

    params_class = GAILParams

    _compatible_checkpoint_algorithms = ("GAIL",)
    _supports_decision_level = False

    def _bind_params(self, params: GAILParams) -> None:
        super()._bind_params(params)
        self.disc_net_arch = tuple(params.disc_net_arch)

    def __init__(
        self,
        env: Any,
        eval_env: Optional[Any] = None,
        *,
        demo_env_id: Optional[str],
        demo_dataset_backend: str = "d4rl_legacy",
        demo_buffer_size: int = 1_000_000,
        demo_batch_size: int = 1024,
        params: Optional[GAILParams] = None,
        run: Optional[OnPolicyRun] = None,
        **ppo_kwargs: Any,
    ) -> None:
        input_names = (
            self.params_class.__dataclass_fields__.keys()
            | self.run_class.__dataclass_fields__.keys()
        )
        overrides = {name: ppo_kwargs.pop(name) for name in tuple(ppo_kwargs)
                     if name in input_names}
        params, run = self._resolve_inputs(params, run, overrides)
        self.demo_env_id = demo_env_id
        self.demo_dataset_backend = demo_dataset_backend
        self.demo_buffer_size = demo_buffer_size
        self.demo_batch_size = demo_batch_size
        super().__init__(env, eval_env, params=params, run=run, **ppo_kwargs)

    def _setup_model(self) -> None:
        super()._setup_model()
        # GAILDiscriminator reads critic-role features (self.policy's
        # critic_features_dim), not a raw observation space -- see this
        # module's docstring and GAILDiscriminator's own.
        self.discriminator = GAILDiscriminator(
            self.policy.critic_features_dim,
            self.env.single_action_space,
            net_arch=self.disc_net_arch,
        ).to(self.device)
        self.disc_optimizer = make_optimizer(
            self.discriminator.parameters(),
            lr=self.disc_lr,
            use_adamw=self.disc_use_adamw,
        )
        self._demo_buffer: Optional[ReplayBuffer] = None
        if self.demo_env_id is not None:
            self._demo_buffer = self._build_demo_buffer()
            if self.demo_batch_size > self.rollout_buffer.buffer_size:
                raise ValueError(
                    f"demo_batch_size ({self.demo_batch_size}) must be <= "
                    f"num_steps * num_envs ({self.rollout_buffer.buffer_size})."
                )
        # Wrap only the training env -- eval_env stays unwrapped so
        # evaluation reports ground-truth env reward.
        self.env = GAILRewardWrapper(self.env, reward_fn=self._discriminator_reward)

    def _build_demo_buffer(self) -> ReplayBuffer:
        from rl_garden.buffers.d4rl_legacy_dataset import (
            load_d4rl_legacy_dataset_to_replay_buffer,
        )
        from rl_garden.observations import (
            ObservationContractError,
            ObservationSchema,
            resolve_obs_groups,
        )

        if not self.demo_env_id:
            raise ValueError("demo_env_id must be set to a D4RL dataset id.")
        if self.demo_dataset_backend != "d4rl_legacy":
            raise NotImplementedError(
                "GAIL currently only supports demo_dataset_backend="
                f"'d4rl_legacy', got {self.demo_dataset_backend!r}."
            )
        # d4rl_legacy only ever supplies a flat "state" observation (see
        # rl_garden.buffers.dataset_common.match_obs_to_buffer); honor the
        # discriminator's critic-role schema or raise, rather than silently
        # zero-filling any other key it asks for on the expert side while
        # the generator side has real data (this module's docstring's
        # formerly open question -- now resolved: no zero-fill).
        schema = ObservationSchema.from_space(self.env.single_observation_space)
        critic_keys = set(resolve_obs_groups(schema, self.obs_groups)["critic"].keys)
        unsupported = sorted(critic_keys - {"state"})
        if unsupported:
            raise ObservationContractError(
                "GAIL's demo_dataset_backend='d4rl_legacy' only provides a "
                f"'state' key; the discriminator's critic schema also needs "
                f"{unsupported}, which the demo dataset does not provide."
            )
        observation_space = self.env.single_observation_space
        if isinstance(observation_space, spaces.Dict):
            observation_space = spaces.Dict(
                {key: observation_space[key] for key in critic_keys}
            )
        buffer = ReplayBuffer(
            observation_space=observation_space,
            action_space=self.env.single_action_space,
            num_envs=1,
            buffer_size=self.demo_buffer_size,
            storage_device=self.device,
            sample_device=self.device,
        )
        load_d4rl_legacy_dataset_to_replay_buffer(buffer, self.demo_env_id)
        return buffer

    def _discriminator_reward(
        self, obs: Obs, action: torch.Tensor
    ) -> torch.Tensor:
        # CPU-backed env backends (e.g. d4rl_legacy's mujoco_py) hand obs/action
        # to the wrapper on CPU while the discriminator lives on self.device --
        # same CPU-env/GPU-training gap _obs_to_policy_device() exists for.
        # rollout_buffer.add() itself moves rewards to self.device, so
        # returning the reward on self.device (not the original obs device)
        # is fine.
        obs = self._obs_to_policy_device(obs)
        action = action if action.device == self.device else action.to(self.device)
        with torch.no_grad():
            features = self.policy.extract_critic_features(obs)
            logits = self.discriminator(features, action)
        # RewardNetFromDiscriminatorLogit (imitation gail.py): R = -log(sigmoid(-logit)).
        return -F.logsigmoid(-logits)

    def train(self) -> dict[str, float]:
        if self._demo_buffer is None:
            raise RuntimeError("GAIL cannot train without demonstrations; set demo_env_id.")
        losses = super().train()
        disc_losses = []
        disc_accs = []
        for _ in range(self.n_disc_updates_per_round):
            gen_sample = next(self.rollout_buffer.get(self.demo_batch_size))
            expert_sample = self._demo_buffer.sample(self.demo_batch_size)
            stats = self._train_discriminator_step(
                gen_sample.obs,
                gen_sample.actions,
                expert_sample.obs,
                expert_sample.actions,
            )
            disc_losses.append(stats["disc_loss"])
            disc_accs.append(stats["disc_acc"])
        losses["disc_loss"] = sum(disc_losses) / len(disc_losses)
        losses["disc_acc"] = sum(disc_accs) / len(disc_accs)
        return losses

    def _train_discriminator_step(
        self,
        gen_obs: Obs,
        gen_actions: torch.Tensor,
        expert_obs: Obs,
        expert_actions: torch.Tensor,
    ) -> dict[str, float]:
        # Expert=1, generator=0 -- matches imitation's compute_train_stats/train_disc.
        # extract_critic_features never detaches by default (BasePolicy):
        # under encoder_sharing="separate" this is exactly the discriminator's
        # own critic-role encoder; under the shared default it's the same
        # encoder the PPO value loss trains. disc_optimizer only holds
        # self.discriminator.parameters(), so the discriminator loss must not
        # backprop into critic_extractor at all -- extract under no_grad(),
        # matching _discriminator_reward's identical no-grad extraction.
        with torch.no_grad():
            gen_features = self.policy.extract_critic_features(gen_obs)
            expert_features = self.policy.extract_critic_features(expert_obs)
        features = torch.cat([expert_features, gen_features], dim=0)
        actions = torch.cat([expert_actions, gen_actions], dim=0)
        labels = torch.cat(
            [
                torch.ones(expert_features.shape[0], device=self.device),
                torch.zeros(gen_features.shape[0], device=self.device),
            ]
        )
        self.disc_optimizer.zero_grad()
        logits = self.discriminator(features, actions)
        loss = F.binary_cross_entropy_with_logits(logits, labels)
        loss.backward()
        self.disc_optimizer.step()
        with torch.no_grad():
            acc = ((logits > 0).float() == labels).float().mean()
        return {"disc_loss": loss.item(), "disc_acc": acc.item()}

    # --- Checkpoint extension points ---

    def _optimizer_names(self) -> tuple[str, ...]:
        return super()._optimizer_names() + ("disc_optimizer",)

    def _extra_checkpoint_state(self) -> dict[str, Any]:
        return {
            **super()._extra_checkpoint_state(),
            "discriminator": self.discriminator.state_dict(),
        }

    def _load_extra_checkpoint_state(self, state: dict[str, Any]) -> None:
        super()._load_extra_checkpoint_state(state)
        if "discriminator" in state:
            self.discriminator.load_state_dict(state["discriminator"])

    def _checkpoint_metadata(self) -> dict[str, Any]:
        return {
            **super()._checkpoint_metadata(),
            "demo_env_id": self.demo_env_id,
            "demo_dataset_backend": self.demo_dataset_backend,
            "demo_batch_size": self.demo_batch_size,
            "disc_net_arch": list(self.disc_net_arch),
        }
