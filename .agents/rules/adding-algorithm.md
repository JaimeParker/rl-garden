# Adding a New Algorithm

This document is the authoritative guide for adding a new RL/IL algorithm to
rl-garden. Read it before touching `rl_garden/algorithms/`, any
`rl_garden/training/{online,offline,off2on}/` file, or any phase `args.py`.

## Overview

An algorithm lives in two places:

```
rl_garden/algorithms/my_algo.py                 ← learning logic (networks, update rule)
rl_garden/training/<phase>/entrypoints/my_algo.py ← CLI wiring, env/dataset construction, registration
```

The training file is auto-discovered by the phase registry (`discover()` imports
every non-`_`-prefixed module in the `entrypoints` package); no other file needs to change to
get a working `--algorithm my_algo` CLI, beyond the files in "Checklist — files a
new algorithm touches" below.

| Phase | Runner | Registry package | Example file |
|---|---|---|---|
| online | `run_online(args, *, obs_tag, make_env_request, build_agent, post_learn=None)` | `rl_garden/training/online/` | `online/entrypoints/sac.py` |
| offline | `run_offline(args, *, build_agent)` | `rl_garden/training/offline/` | `offline/entrypoints/iql.py` |
| off2on | `run_off2on(args, *, build_agent, algorithm)` | `rl_garden/training/off2on/` | `off2on/entrypoints/iql.py` |

Algorithm families, by base class:

| Family | Base class(es) | Examples |
|---|---|---|
| Online RL (rollout + replay/buffer) | `OffPolicyAlgorithm` / `OnPolicyAlgorithm` | SAC, PPO, TD3 |
| Model-based online RL (world model + planner/policy) | `ModelBasedAlgorithm(OffPolicyAlgorithm)` | TD-MPC2, DreamerV3, NCRL (`NCRL(DreamerV3)`), SuperMimic |
| Model-based offline RL (dataset-driven world model) | `OfflineModelBasedAlgorithm(OfflineRLAlgorithm)` | TD-MPC2 multitask, PWM, RSSMPretrain |
| Offline RL with a replay buffer | `OfflineRLAlgorithm` (+ `run_offline`) | IQL, CQL, AWAC, BC, FlowBC |
| Off2on (offline pretrain, then online) | `<Algo>Core` / `<Algo>(Core, OfflineRLAlgorithm)` / `_<Algo>RolloutTrainingShell(Off2OnReplayMixin, Core, OffPolicyAlgorithm)` / `Off2On<Algo>(Shell)` | IQL, AWAC (canonical) |
| Chunked-dataset imitation (no replay buffer) | `OfflineRLAlgorithm`, own `train()` | DiffusionBC, ConsistencyDistillBC, A2ABC |

There is no `rl_garden/algorithms/components/` package; do not invent one.

An algorithm that lives in another package (a subclass registered through the
`rlgarden.algorithms` entry-point group, built with the in-tree builders) is
covered by the extension contract,
[`docs/guides/extending.md`](../../docs/guides/extending.md); its protected
methods and builders are part of that contract, so a change to them updates the
guide in the same commit.

---

## Part A — Algorithm implementation (`rl_garden/algorithms/`)

### 1. Choose a base class

| Base class | Use for | Abstract methods | Constructor env arg |
|---|---|---|---|
| `OffPolicyAlgorithm` | SAC, TD3, and variants | `_setup_model()`, `train(gradient_steps, compute_info=False) -> dict[str, float]` | live vectorized env |
| `ModelBasedAlgorithm(OffPolicyAlgorithm)` | TD-MPC2 and variants (world model + planner/amortized policy) | `_setup_model()`, `_update_model(batch) -> (metrics, posterior)`, `_update_actor_critic(batch, posterior) -> metrics`, `_update_targets()` | live vectorized env |
| `OnPolicyAlgorithm` | PPO and variants | `_setup_model()`, `train() -> dict[str, float]` | live vectorized env |
| `OfflineRLAlgorithm` | IQL, CQL, AWAC, and the chunked-dataset imitation family | `train(gradient_steps, compute_info=False) -> dict[str, float]` | `OfflineEnvSpec` (spaces + `num_envs`, no `reset`/`step`) |
| `BaseAlgorithm` | custom loops fitting none of the above | `_setup_model()`, `learn(total_timesteps)` | `(env, eval_env=None, seed=1, device="auto", logger=None)` |

`learn()` is already implemented on `OffPolicyAlgorithm` (GPU rollout + replay
loop), `OnPolicyAlgorithm` (rollout buffer + GAE), and `OfflineRLAlgorithm`
(`learn()` → `learn_offline()` → module-level `run_offline_pretraining()` in
`offline.py`) — only direct `BaseAlgorithm` subclasses implement `learn()`
themselves.

### 2. Minimal off-policy skeleton

The hyperparameters are the fields of one Params dataclass under
`rl_garden/hyperparameters/`, importable without `rl_garden.algorithms`; it
inherits the loop schema of its base (`OffPolicyParams`, `OfflineParams` or
`OnPolicyParams`), whose loop fields (`gamma`, `batch_size`, `buffer_size`,
`utd`, ...) are keyword-only. Run settings (seed, device, logging, evaluation
cadence, checkpointing) come from the base's run class (`OffPolicyRun`,
`OfflineRun`, `OnPolicyRun` in `rl_garden/hyperparameters/loop.py`). The rules
for both schemas are the contract, "Hyperparameter dataclasses" and "Loop
inputs" in [`docs/guides/extending.md`](../../docs/guides/extending.md).

```python
# rl_garden/hyperparameters/my_algo.py
from dataclasses import dataclass

from rl_garden.hyperparameters.loop import OffPolicyParams, loop_field


@dataclass
class MyAlgoParams(OffPolicyParams):
    """MyAlgo learning settings; the other loop fields keep the OffPolicyParams defaults."""

    batch_size: int = loop_field(256)  # a loop default MyAlgo changes: loop_field, never a plain default
    my_lr: float = 3e-4
```

```python
# rl_garden/algorithms/my_algo.py
from typing import Any, Optional

from rl_garden.algorithms.off_policy import OffPolicyAlgorithm
from rl_garden.common.logger import Logger
from rl_garden.hyperparameters.loop import OffPolicyRun
from rl_garden.hyperparameters.my_algo import MyAlgoParams

class MyAlgo(OffPolicyAlgorithm):
    params_class = MyAlgoParams  # run_class stays OffPolicyRun

    def __init__(
        self,
        env: Any,
        eval_env: Optional[Any] = None,
        *,
        logger: Optional[Logger] = None,
        params: Optional[MyAlgoParams] = None,
        run: Optional[OffPolicyRun] = None,
        **overrides: Any,
    ) -> None:
        params, run = self._resolve_inputs(params, run, overrides)
        # Validate inputs here, reading params.* / run.*.
        super().__init__(env, eval_env, logger=logger, params=params, run=run)
        # The base bound every MyAlgoParams field and run setting as an attribute
        # (self.my_lr, self.batch_size, self.eval_freq, ...).
        self._setup_model()

    def _setup_model(self) -> None:
        # Build networks, optimizers, replay buffer. Everything on self.device.
        self.policy = ...
        self.my_optimizer = ...

    def train(self, gradient_steps: int, compute_info: bool = False) -> dict[str, float]:
        batch = self.replay_buffer.sample(self.batch_size)
        ...
        return {"train/loss": loss.item()}

    def _optimizer_names(self) -> tuple[str, ...]:
        return ("my_optimizer",)
```

### 3. Minimal chunked-dataset imitation skeleton

For the no-replay-buffer imitation family (`DiffusionBC`, `A2ABC`,
`ConsistencyDistillBC`; `BC`, `FlowBC` and `MeanFlowBC` fill a replay buffer
and use the generic offline runner):
same class shape as `MyAlgo` above (Params class, `__init__` → `_setup_model()`
→ `train()`, `_optimizer_names()`), but on `OfflineRLAlgorithm` with an
`OfflineEnvSpec` (exposes only `single_observation_space`/`single_action_space`/`num_envs`, built
from dataset-inferred spaces via
`infer_specs_from_h5`/`infer_box_specs_from_h5`), and the dataset loads once
into dense tensors instead of a `replay_buffer`. Inputs that are not
hyperparameters, such as the dataset path, stay plain constructor arguments:

```python
# rl_garden/hyperparameters/my_bc.py
from dataclasses import dataclass

from rl_garden.hyperparameters.loop import OfflineParams, loop_field


@dataclass
class MyBCParams(OfflineParams):
    batch_size: int = loop_field(128)
    actor_lr: float = 3e-4
    horizon_steps: int = 4
    cond_steps: int = 1
```

```python
# rl_garden/algorithms/my_bc.py
from typing import Any, Optional

import torch

from rl_garden.algorithms.offline import OfflineEnvSpec, OfflineRLAlgorithm
from rl_garden.buffers.chunked_dataset import load_h5_dataset_as_chunks
from rl_garden.common.logger import Logger
from rl_garden.hyperparameters.loop import OfflineRun
from rl_garden.hyperparameters.my_bc import MyBCParams

class MyBC(OfflineRLAlgorithm):
    params_class = MyBCParams

    def __init__(
        self,
        env: OfflineEnvSpec,
        dataset_path: str,
        *,
        logger: Optional[Logger] = None,
        params: Optional[MyBCParams] = None,
        run: Optional[OfflineRun] = None,
        **overrides: Any,
    ) -> None:
        params, run = self._resolve_inputs(params, run, overrides)
        super().__init__(env=env, eval_env=None, logger=logger, params=params, run=run)
        self.dataset_path = dataset_path
        self._setup_model()
        self._load_dataset()  # sets self._obs_history, self._action_chunks, self._dataset_size

    def _load_dataset(self) -> None:
        self._obs_history, self._action_chunks = load_h5_dataset_as_chunks(
            self.dataset_path, horizon_steps=self.horizon_steps,
            cond_steps=self.cond_steps, device=self.device,
        )
        self._dataset_size = self._action_chunks.shape[0]

    def train(self, gradient_steps: int, compute_info: bool = False) -> dict[str, float]:
        idx = torch.randint(0, self._dataset_size, (self.batch_size,), device=self.device)
        ...  # index self._obs_history/self._action_chunks with idx
        return {"train/loss": loss.item()}
```

A class that fixes a loop or run input it does not use replaces it in visible
code between `_resolve_inputs` and the parent call, as `DiffusionBC` does
(`dataclasses.replace(run, buffer_device="cpu", eval_freq=0,
save_replay_buffer=False)`); the "Loop inputs" section of the contract says
what the bound attribute, the metadata and `self.params` then hold.

### 4. Checkpoint hooks

`save()`/`load()` are implemented once on `BaseAlgorithm` — never reimplement
them; extend only through these hooks:

| Hook | Default | Override for |
|---|---|---|
| `_optimizer_names()` | `("q_optimizer", "actor_optimizer", "alpha_optimizer", "cql_alpha_optimizer")` (`OnPolicyAlgorithm` → `("policy_optimizer",)`) | naming your optimizer attributes |
| `_checkpoint_metadata()` | `{"seed", "device"}`, plus the live value of every field of `params_class` when the class sets one | hyperparameters to validate a resume; always `{**super()._checkpoint_metadata(), ...}`, adding only derived or extra values |
| `_extra_checkpoint_state()` / `_load_extra_checkpoint_state()` | `{}` / no-op | LR scheduler state, EMA weights, etc. |
| `_training_state_dict()` / `_load_training_state_dict()` | `{}` / no-op | loop-level counters |
| `_checkpoint_includes_replay_buffer()` | `False` | `True` if a real replay buffer should persist |
| `_sidecar_buffers()` | `()` | another buffer saved beside the replay file and restored with it (`SidecarBuffer`; the off2on offline buffer, the demo buffer); extend with `(*super()._sidecar_buffers(), ...)` and write its slot as `None` in `_extra_checkpoint_state()` |
| `_on_checkpoint_read(checkpoint, *, replay_path)` | no-op | rejecting a checkpoint before any state is restored, whatever `strict` is (`FQLCore`), or filling in what an older checkpoint does not record; call `super()` first |
| `_ddp_extra_broadcast_modules()` | `[]` | state outside `self.policy` DDP must broadcast (e.g. `SAC`'s `alpha_tuner`) |
| class attr `_compatible_checkpoint_algorithms` | `()` | other class names a checkpoint may carry besides your own (e.g. `OfflineSAC` from `SAC`); `load()` always accepts `type(self).__name__`, so a bare subclass needs no entry |

`_checkpoint_metadata()` feeds `checkpoint["metadata"]["hyperparameters"]`.
On-disk layout (`checkpoint.py`, `checkpoint_dict()`): `metadata` =
`{algorithm_class, global_step, global_update, observation_space, action_space,
hyperparameters, replay_buffer_path}`; `state` = `{policy, optimizers,
global_step, global_update, training_state, extra}` (the last three from
`_optimizer_names()`/`_training_state_dict()`/`_extra_checkpoint_state()`).

All network tensors and replay buffers must stay on `self.device`; CPU-backed
env observations are moved by `_obs_to_policy_device()` before inference — no
ad-hoc `.cuda()` calls. Avoid NumPy in rollout/replay/update hot paths.

### 5. Observation encoding and policy contract

Every algorithm is observation-type agnostic: it never branches on
`isinstance(obs_space, spaces.Box/Dict)`. Observation space is always
`spaces.Dict` with keys `state`/`state_<name>`/`rgb_<cam>`/`depth_<cam>`
(`rl_garden.observations`); a state-only Box is normalized to
`Dict({"state": Box})` before an algorithm ever sees it.

**Policy contract** (`rl_garden/policies/base.py`):

A policy subclass inherits from `BasePolicy` and calls its `__init__` first
with the observation and action spaces plus extractor(s):

```python
class MyPolicy(BasePolicy):
    def __init__(self, observation_space, action_space, *,
                 actor_extractor: BaseFeaturesExtractor,
                 critic_extractor: BaseFeaturesExtractor | None = None,
                 encoder_sharing: EncoderSharing = "shared_critic_grad",
                 ...):
        super().__init__(
            observation_space, action_space,
            actor_extractor=actor_extractor,
            critic_extractor=critic_extractor,
            encoder_sharing=encoder_sharing,
        )
        # Now build heads with extracted features
```

`critic_extractor=None` means the critic reads through `actor_extractor`
(both `"shared_critic_grad"` and `"shared"` modes); a real `critic_extractor`
means `"separate"`.

Stop-gradient lives **only** in `BasePolicy.extract_actor_features()`, which
detaches iff `encoder_sharing == "shared_critic_grad"` and the two extractors
are the same object. Every policy consumer picks a role:

- **Actor heads** (policy nets, BC/flow/diffusion nets, distill heads,
  teacher/student actors): call `self.extract_actor_features(obs)` and read
  dims from `self.actor_features_dim`.
- **Critic heads** (Q-nets, V-nets, TD-target nets, discriminators,
  reward heads): call `self.extract_critic_features(obs)` and read dims from
  `self.critic_features_dim`. Pass `stop_gradient=True` only for genuinely
  unrelated reasons (frozen-encoder training, eval-only reads); never to
  express the encoder-sharing rule.

**Algorithm setup** (`rl_garden/algorithms/observation_encoders.py`):

`ObservationEncoderMixin` sits on `BaseAlgorithm`, so every algorithm gets it
for free. A concrete algorithm opts in by:

1. Accepting `encoder_config: EncoderConfig | None = None`,
   `obs_groups: ObsGroups | None = None`, `critic_encoder_config: EncoderConfig |
   None = None`, and `encoder_sharing: EncoderSharing | None = None` as
   constructor kwargs, and storing them as `self.encoder_config`/
   `self.obs_groups`/`self.critic_encoder_config`/`self.encoder_sharing`.
   Algorithms without a critic (BC-only) omit `critic_encoder_config` and
   `encoder_sharing`.

2. Calling `self._policy_extractor_kwargs(observation_space,
   augmentation_seed=...)` in `_setup_model()`. This returns a dict of
   `{"actor_extractor", "critic_extractor", "encoder_sharing"}` (or fewer keys
   for BC-only). Pass the dict unpacked into the policy constructor:
   ```python
   extractor_kwargs = self._policy_extractor_kwargs(observation_space)
   self.policy = MyPolicy(..., **extractor_kwargs)
   ```

3. **Required:** declaring a class attribute `encoder_sharing: Literal["shared_critic_grad", "shared", "separate"]`.
   `"shared"` is the class default for BC-only algorithms (no critic) and for IDQL/QGF;
   every other critic-bearing algorithm defaults to `"shared_critic_grad"` (the
   actor path is still stop-gradiented). `"separate"` is needed whenever
   asymmetric `obs_groups.actor != obs_groups.critic` or a distinct
   `critic_encoder_config` is provided by the user. Do NOT declare encoder_sharing
   as a constructor default; instead accept `encoder_sharing: EncoderSharing | None = None`
   and let the resolution logic infer the final value. Optionally restrict allowed
   values by defining a class attribute `encoder_sharing_choices: tuple[Literal[...], ...]`.
   Recurrent/transformer algorithms (RecurrentSAC, RecurrentPPO, TransformerSAC, TransformerPPO)
   must declare `encoder_sharing_choices = ("shared_critic_grad", "shared")` to prevent
   `separate` at preflight. Sharing/asymmetry violations raise `ObservationContractError`
   (a `ValueError` subclass). BC-only algorithms have no encoder-sharing attribute.

**Out-of-contract exceptions** (documented, plain `nn.Module`s):

The following policy classes do not follow the contract above:

- `HILPPolicy`, `FlashSACPolicy` — plain `nn.Module`s, no `BasePolicy`
  inheritance.
- `UniO4MixturePolicy` — plain `nn.Module`, wraps sub-policies.
- `RecedingHorizonPolicy` — inherits `BasePolicy` but does not accept
  `critic_extractor` (always `None`).
- `MultitaskTDMPC2Policy` — no observation/action space or rollout
  `actor_extractor` role to declare (multitask training never touches a live
  env; see `rl_garden/policies/tdmpc2_multitask_policy.py`'s docstring).
  `TDMPC2Policy` (single-task) follows the contract: it passes its world model
  as `actor_extractor` (see "Model-based algorithms" below).
- `PWMPolicy` — plain `nn.Module` (actor + `V(z)` critic ensemble + return
  normalizer) over frozen world-model latents: no observation space,
  `actor_extractor` or `encoder_sharing` (no observation encoder is trained);
  see `rl_garden/algorithms/pwm.py`'s docstring.
- `SuperMimicPolicy` — plain `nn.Module` (goal encoder + observation-history
  decoder + `V` critic + input normalizers, holding the world model): the
  critic reads the world model's explicit state features rather than an
  observation, the actor's imagined observations come from the world model's
  analytic or learned observation head, and no observation encoder is
  trained; see `rl_garden/algorithms/supermimic.py`'s docstring.

The FQL family (`FQLPolicy`, `FloQPolicy`, `ValueFlowsPolicy`, `FINOPolicy`)
is an in-contract exception: under `encoder_sharing="separate"`, it keeps an
extra actor-side `actor_bc_flow` encoder built separately by the algorithm
through `FQLCore`; the critic uses `critic_extractor` as normal.

**Model-based algorithms** (TD-MPC2, DreamerV3): the algorithm's
learned dynamics model IS the `actor_extractor` — `TDMPC2Policy`
(`rl_garden/policies/tdmpc2_policy.py`) passes its
`rl_garden.world_models.latent_consistency.LatentConsistencyModel` as
`actor_extractor`, `critic_extractor=None`, `encoder_sharing="shared"`.
`DreamerPolicy` (`rl_garden/policies/dreamer_policy.py`) does the same with
its `rl_garden.world_models.rssm.RSSM`. Both are `WorldModel` subclasses.
`WorldModel` (`rl_garden/world_models/base.py`) does not subclass
`BaseFeaturesExtractor` — its method surface (`encode`/`observe`/`step`/
`reward`/`continue_`/`model_loss`, all operating on a `State =
dict[str, Tensor]`) is much larger than a features extractor's single
encode-and-return-features contract — instead it duck-types the specific
attributes/methods `BasePolicy` actually touches on an extractor
(`features_dim`, `extract()`, `update_normalizer()`; see `WorldModel`'s own
docstring). A world-model-based policy's actor (policy prior / amortized
policy head) and critic (value function) are separate modules owned by the
policy, never by the world model — `rl_garden/networks/q_ensemble.py`,
`rl_garden/networks/running_scale.py`, and TD-MPC2's own actor helpers
(`rl_garden/common/tdmpc2_math.py`) are the reusable pieces. TD-MPC2 uses
decision-time planning (CEM/MPPI) injected into the policy; DreamerV3 uses
an amortized actor-critic trained within imagination and needs no planner.

**`ModelBasedAlgorithm`** (`rl_garden/algorithms/model_based.py`,
`OffPolicyAlgorithm` subclass) is the online base for this family;
**`OfflineModelBasedAlgorithm`** (`rl_garden/algorithms/offline_model_based.py`,
`OfflineRLAlgorithm` subclass) is the offline (dataset-driven) base. Both take
their gradient step from `ModelBasedStepMixin`
(`rl_garden/algorithms/model_based_step.py`): `_sample_train_batch()`
(default `self.replay_buffer.sample(self.batch_size)`), then the three hooks
below. Override exactly those three hooks, never `train()`/`_gradient_step()`
themselves (both are shared). TD-MPC2's shared losses and optimizers
(`_update_pi`, the soft-CE value loss, `world_optimizer`/`pi_optimizer`,
target-Q update, shared checkpoint metadata) live in `TDMPC2Core`
(`rl_garden/algorithms/tdmpc2.py`, injected via `_init_tdmpc2_params(...)`),
shared by `TDMPC2(TDMPC2Core, ModelBasedAlgorithm)` and
`TDMPC2Multitask(TDMPC2Core, OfflineModelBasedAlgorithm)`.

`PWM` (`PWM(PWMCore, OfflineModelBasedAlgorithm)`, `rl_garden/algorithms/pwm.py`)
and `RSSMPretrain` (`rl_garden/algorithms/rssm_pretrain.py`) are further offline
hosts of the same base; `NCRL(DreamerV3)` (`rl_garden/algorithms/ncrl.py`) is an
online subclass of `DreamerV3`; `SuperMimic(SuperMimicCore, ModelBasedAlgorithm)`
(`rl_garden/algorithms/supermimic.py`) is an online host over an explicit-state world
model. Registered names: `pwm` and `rssm_pretrain` (offline, bespoke runners,
`training/offline/entrypoints/{pwm,rssm_pretrain}.py`), `ncrl` (online,
`training/online/entrypoints/ncrl.py`) and `supermimic` (online,
`training/online/entrypoints/supermimic.py`). See `docs/guides/ncrl.md` and
`docs/guides/supermimic.md`.

- `_update_model(batch) -> (metrics, posterior)` — trains the world model
  (and, for TD-MPC2, the critic in the same backward — a TD-MPC2-specific
  choice, document it if your algorithm does the same). `posterior` is
  whatever LIVE (graph-attached, see `WorldModel.model_loss`'s docstring)
  `State` the world model's own `model_loss()` returned.
  `_update_actor_critic` reads it directly (own gradient path) or detaches it
  first (an already-stepped model, TD-MPC2's case) — that choice belongs to
  `_update_actor_critic`, not here.
- `_update_actor_critic(batch, posterior) -> metrics` — trains the actor (and
  the critic, if not already folded into `_update_model`).
  `TDMPC2._update_actor_critic` detaches `posterior["z"]` before calling
  `_update_pi` for exactly this reason.
- `_update_targets()` — Polyak/hard target-network update(s), run once per
  gradient step after the two above.

`_rollout_action` is decision-time action selection: TD-MPC2's planner
(`self.policy.planner.plan(...)`, threading its OWN `prev_mean`/`t0` state,
kept separate from `self.policy.predict()`'s eval-only state — see
`TDMPC2._rollout_action`'s docstring for why the two must not share state)
or, for an amortized-policy model-based algorithm with nothing decision-time
to plan, the inherited `OffPolicyAlgorithm` default (`self.policy.predict()`)
may be enough — don't override it unless your action selection genuinely
needs algorithm-owned state the policy doesn't already carry.

A `learning_starts`-sized pretrain burst (TD-MPC2's upstream `seed_steps`
semantics) is `_on_learning_starts()` (`OffPolicyAlgorithm` hook, default
no-op) — see that hook's docstring for exactly when it's called and why it
replaces, not adds to, that iteration's regular `train()` call.

**DreamerV3-specific wiring**: uses `SequenceReplayBuffer(cross_episode=True,
priority=False, carry_spec={"deter": ..., "stoch": ...})` to store and restore
the RSSM's recurrent state across training windows. The carry is stored on
rollout through `OffPolicyAlgorithm`'s `_replay_buffer_add_kwargs` hook, and
`DreamerV3._update_model` refreshes it after every model loss by calling
`self.replay_buffer.write_back_carry(batch.indices, carry)` with the detached
posterior. The policy
maintains eval-only state through `DreamerPolicy.predict()`, separate from the
buffer's training-time carry.

**SAC-family hooks.** A `SAC` subclass changes the model and the update
through these hooks rather than copying `_build_policy`, `_setup_model` or
`train` (full table: the SAC family seam table in
[`docs/guides/extending.md`](../../docs/guides/extending.md)):

| Hook | Default | Override for |
|---|---|---|
| class attr `policy_class` + `_policy_kwargs(observation_space)` | `SACPolicy` with SAC's keywords and the extractors | a `SACPolicy` subclass and its extra keywords: `{**super()._policy_kwargs(observation_space), ...}` |
| `SACPolicy._build_actor(features_dim, action_space, **actor_options)` | `SquashedGaussianActor`, or `actor_factory(...)` | a different actor module |
| `_check_actor_capabilities(capabilities)` | rejects `ent_coef="auto"` for a deterministic actor | an option needing an actor capability; call `super()` |
| `_target_policy_action(next_action)` | unchanged at `target_policy_noise=0` | target smoothing of the next action |
| `_actor_q_value(critic_features, action)` | ensemble reduced by `actor_q_agg` | the Q the actor loss maximizes |
| `_make_optimizers(*, exclude_bias_from_decay=False)` | `(q_optimizer, actor_optimizer)` over `critic_and_encoder_parameters()` / `actor_parameters()` | other critic/actor optimizer settings (RLPD excludes biases from weight decay); extra optimizers go in `_setup_model` + `_optimizer_names()` |
| `_critic_features(obs, *, target)` | the critic extractor's features, detached when the phase freezes the encoder | reading the critic latent (an auxiliary head); call `super()` |
| `_critic_loss(data)` | TD loss and its info dict | extra critic loss terms and metrics |
| `_critic_step(data)` / `_actor_step(data)` / `_alpha_step(log_prob)` | one optimizer step each, called by `train` and `train_high_utd` | wrapping a step; keep `super()` |
| `_post_critic_update(data, info)` / `_post_actor_update(data)` | no-op / `{}` | per-step side effects (priorities, a Lagrange multiplier) and actor-side metrics |

The rollout, replay-write, evaluation, sampling and demo-buffer hooks of the
off-policy loop (`_rollout_action`, `_replay_buffer_add_kwargs`,
`_build_replay_buffer`, `_sample_train_batch`, `_build_prior_data_buffer`, and
the rest) are in the "Off-policy loop and replay seams" table of the same guide;
they are contract points, so change one only together with that table and
`tests/test_off_policy_seams.py`.

See `SAC` and `PPO` (`rl_garden/algorithms/sac.py`, `ppo.py`) for the
reference implementations. There is no separate vision-specific wiring path
and no `Vision*` sibling class — a `Dict` observation with
`rgb_<cam>`/`depth_<cam>` keys is handled by the same code path as a
state-only one, driven entirely by `encoder_config`/`obs_groups` and the
schema derived from the observation space.

**PPO-family policy graphs.** A `PPO` subclass gets `--policy-graph` support
(`GraphPPOPolicy`, see [`docs/guides/policy-graphs.md`](../../docs/guides/policy-graphs.md))
through `ppo_common_kwargs` in `training/online/entrypoints/ppo.py`: build the
agent with it and the `policy_graph` constructor argument, the preflight, the
checkpoint metadata and the rollout-buffer extras are already wired. What a
subclass still decides:

- `stateful_policy` (class attribute, `False` on `PPO`, `True` on `SequencePPO`):
  whether its policy carries hidden state. A graph with `gru`/`lstm`/`gtrxl`
  nodes is accepted only when it matches.
- `configured_sequence_stage(cls, settings) -> (kind, setting that decides it)`
  and `_builtin_stage_params(self) -> dict`: only for a subclass that builds a
  sequence stage itself. They let `builtin:recurrent` resolve to that stage with
  the subclass's own sizes and let preflight reject a disagreeing
  `builtin:<kind>` (see `RecurrentPPO`, `TransformerPPO`). The defaults mean
  "no stage".
- A subclass that overrides `_build_policy` must return
  `self._build_graph_policy(observation_space)` when `self.policy_graph` is set,
  one that builds its own rollout buffer must pass
  `extra_specs=self.policy.rollout_extra_specs()`, and one that overrides
  `_evaluate_minibatch` must fill `MinibatchEval.outputs` through
  `self._evaluate_policy(...)` (all three as `SequencePPO` does). Keep calling
  `PPO.train()` (as `GAIL.train` does through `super()`) so the graph losses
  reach the loss.

**PPO training-loop hooks.** Override one of these instead of `learn()`,
`train()` or `_ppo_minibatch_update()` (contract and signatures:
[`docs/guides/extending.md`](../../docs/guides/extending.md), "PPO seam table"):

| Hook | Default | Override for |
|---|---|---|
| `_next_done(terminations, truncations, infos)` | `terminations \| truncations` | the episode cut GAE and the recurrent state see |
| `_after_env_step(rewards, terminations, truncations, infos)` | no-op | per-step state stashed right after `env.step()` |
| `_bootstrap_mask(...)` / `_compute_final_values(...)` | per `bootstrap_at_done` | which ended episodes bootstrap, and from what value |
| class attr `rollout_buffer_class` | `RolloutBuffer` (`RecurrentRolloutBuffer` on `SequencePPO`) | a buffer subclass (GAE, storage); built by `_build_rollout_buffer()` |
| `_rollout_extra_specs()` / `_rollout_extras()` | policy's `rollout_extra_specs()` / `{}` | a per-step tensor computed during the rollout, read as `data.extras[key]` |
| `_policy_loss(...)`, `_value_loss(...)`, `_entropy_term(terms)`, `_total_loss(...)` | clipped surrogate, `0.5 * mse` (clipped with `clip_vloss`), row mean, `pg - ent_coef * ent + vf_coef * v (+ aux)` | one term of the minibatch loss |
| `_aux_loss(data, evaluation, decision_mask)` | policy-graph losses | an auxiliary loss in the same `backward()` |
| `_extra_update_metrics(stats)` | `{}` | metrics reduced over the update's `UpdateStats` |

### 6. Export the class

Add one line to `rl_garden/algorithms/__init__.py` (flat eager import list +
`__all__`): `from rl_garden.algorithms.my_algo import MyAlgo`.

---

## Part B — Online training registration (`rl_garden/training/online/`)

Create `rl_garden/training/online/entrypoints/my_algo.py`. The hyperparameter
imports go at the top (`rl_garden.hyperparameters` does not import
`rl_garden.algorithms`, which stays a lazy import inside the functions;
`tests/test_hyperparameter_contract.py` checks this); functions come next; the
remaining imports, the `Args` dataclass and `registry.register(...)` go at the
**bottom** of the file, in that order — see `online/entrypoints/sac.py`. Ruff has E402
disabled repo-wide, so no `# noqa: E402` comments are needed there.

```python
from __future__ import annotations

from rl_garden.hyperparameters import params_kwargs
from rl_garden.hyperparameters.loop import OffPolicyRun, run_kwargs
from rl_garden.hyperparameters.my_algo import MyAlgoParams

# MUST go through construct_agent, not MyAlgo(...) directly -- it records the
# constructor call for --print-config/--dry-run; materialize_config raises if
# no build was recorded, on every run.
def build_my_algo(args, env, eval_env, logger, checkpoint_dir):
    from rl_garden.algorithms.my_algo import MyAlgo
    from rl_garden.common.cli_args import resolve_critic_encoder_config, resolve_obs_groups_config
    from rl_garden.training.inspection import construct_agent

    agent = construct_agent(
        MyAlgo,
        **params_kwargs(args, MyAlgoParams),  # every hyperparameter, loop fields included
        **run_kwargs(args, OffPolicyRun, checkpoint_dir=checkpoint_dir),  # run settings Args has
        env=env, eval_env=eval_env, logger=logger,
        encoder_config=args.encoder if args.obs.is_visual else None,
        obs_groups=resolve_obs_groups_config(args),
        critic_encoder_config=resolve_critic_encoder_config(args),
        encoder_sharing=args.encoder_sharing, ...
    )
    if args.load_checkpoint is not None:
        agent.load(args.load_checkpoint, load_replay_buffer=args.load_replay_buffer)
    return agent

def run_my_algo(args: "MyAlgoArgs") -> None:
    from rl_garden.common.env_args import make_env_request
    from rl_garden.training.online.runner import run_online
    run_online(args, obs_tag="rgbd" if args.obs.is_visual else "state",
               make_env_request=make_env_request, build_agent=build_my_algo)
               # post_learn=lambda agent: ...  # optional cleanup after learn()

# ---------------------------------------------------------------------------
# Args + registration (bottom of file, no # noqa: E402 -- ruff has it disabled)
# ---------------------------------------------------------------------------
from dataclasses import dataclass

from rl_garden.common.env_args import EnvBackendArgs
from rl_garden.training.online.args import MyAlgoTrainingArgs
from rl_garden.training.online.registry import registry

@dataclass
class MyAlgoArgs(MyAlgoTrainingArgs, EnvBackendArgs):
    """MyAlgo — brief description.

    Env backend: ``--env_backend maniskill`` (default) or another registered backend.
    """

def _my_algo_algorithm_cls() -> type:
    from rl_garden.algorithms.my_algo import MyAlgo

    return MyAlgo

registry.register(
    "my_algo", MyAlgoArgs, run_my_algo,
    algorithm_cls=_my_algo_algorithm_cls, build_agent=build_my_algo,
)
```

`build_agent=` is the builder checkpoint evaluation rebuilds the agent with
(`rl_garden/training/evaluation.py`); every in-tree entry with a `build_*`
function declares it (`tests/test_training_registry.py` checks this).

`registry.register` rejects both a duplicate `name` and a duplicate `args_cls` —
reusing another algorithm's `Args` dataclass fails at import time, so give
`MyAlgoArgs` its own class even with no new fields.

### `MyAlgoTrainingArgs` in `args.py`

Hyperparameters are declared once, in `MyAlgoParams`; the Args class inherits
it (Params class first) and adds only run settings and CLI-only fields, and
`tests/test_hyperparameter_contract.py` checks that every registered entry's
Args inherits its algorithm's `params_class`:

- `MyAlgoTrainingArgs(MyAlgoParams, EnvRunArgs, CheckpointArgs)` in
  `rl_garden/training/online/args.py` (see `SACTrainingArgs`). `EnvRunArgs`
  (through `LoggingArgs`) and `CheckpointArgs` carry the run settings
  `run_kwargs` reads (`seed`, `log_freq`, `eval_freq`, `num_eval_steps`,
  `std_log`, `checkpoint_dir`, `checkpoint_freq`, `save_replay_buffer`,
  `save_final_checkpoint`); an off-policy entry declares `buffer_device`
  itself, and a run field Args does not have (`device`) keeps the run class
  default. CLI-only fields (`total_timesteps`, diagnostics switches) go here too.
- A hyperparameter is re-declared on Args only where the entry's command-line
  default differs from the Params default, on the entry's leaf Args (e.g.
  `SACArgs` re-declares `buffer_size`/`batch_size`/`utd`);
  `tests/test_args_default_shadowing.py` and `tests/test_args_builder_drift.py`
  guard defaults and builder wiring.
- Any algorithm that accepts observations mixes in `ObservationArgs`
  (`rl_garden/common/cli_args.py`, adds
  `obs`/`encoder`/`obs_groups`/`critic_encoder`/`encoder_sharing`). `obs`
  defaults to state-only, so one class serves state and visual runs; add a
  `VisionMyAlgoTrainingArgs(MyAlgoTrainingArgs, ObservationArgs)` layer only
  when the algorithm needs a different resource budget for it (e.g.
  `VisionSACTrainingArgs` overriding `buffer_size`/`batch_size`/`utd`);
  otherwise mix `ObservationArgs` straight into `MyAlgoTrainingArgs`. Final
  composition: `MyAlgoArgs(VisionMyAlgoTrainingArgs, EnvBackendArgs)`.
- An algorithm with a single entry may compose its Args in the run module
  instead: `DrQv2Args(DDPGParams, EnvRunArgs, CheckpointArgs, ObservationArgs,
  EnvBackendArgs)` in `online/entrypoints/drqv2.py`.

A run default the algorithm changes goes in a run-class subclass
(`DDPGRun(OffPolicyRun)` with `eval_freq: int = 10_000`), set as the class's
`run_class` and passed to `run_kwargs` by the builder.

---

## Part C — Offline registration (`rl_garden/training/offline/`)

Two shapes. Pick generic unless the algorithm has no replay buffer (the
chunked-dataset imitation family).

### Generic-runner shape (`offline/entrypoints/iql.py`)

Imports and the `Args` dataclass go at the **top** of the file, functions after,
`registry.register(...)` last.

Here `MyAlgoParams` inherits `OfflineParams`, and `MyAlgoOfflineArgs(MyAlgoParams)`
in `offline/args.py` holds only the entry-wide command-line defaults that differ
(see `OfflineAWACArgs`).

```python
# rl_garden/training/offline/entrypoints/my_algo.py
from dataclasses import dataclass

from rl_garden.hyperparameters import params_kwargs
from rl_garden.hyperparameters.loop import OfflineRun, run_kwargs
from rl_garden.hyperparameters.my_algo import MyAlgoParams
from rl_garden.training.offline.args import MyAlgoOfflineArgs, OfflineCommonArgs
from rl_garden.training.offline.registry import registry

@dataclass
class MyAlgoArgs(MyAlgoOfflineArgs, OfflineCommonArgs):
    """MyAlgo offline pretraining."""

def build_my_algo(args, env_spec, logger, eval_env=None):
    from rl_garden.algorithms import MyAlgo
    from rl_garden.common.cli_args import resolve_critic_encoder_config, resolve_obs_groups_config
    from rl_garden.training.inspection import construct_agent

    return construct_agent(
        MyAlgo,
        **params_kwargs(args, MyAlgoParams),
        **run_kwargs(args, OfflineRun, checkpoint_dir=None, checkpoint_freq=0,
                     save_final_checkpoint=False,
                     eval_freq=args.eval_freq if eval_env is not None else 0),
        env=env_spec, eval_env=eval_env, logger=logger,
        encoder_config=args.encoder if args.obs.is_visual else None,
        obs_groups=resolve_obs_groups_config(args),
        critic_encoder_config=resolve_critic_encoder_config(args),
        encoder_sharing=args.encoder_sharing, ...
    )

def run_my_algo(args: MyAlgoArgs) -> None:
    from rl_garden.training.offline.runner import run_offline

    run_offline(args, build_agent=build_my_algo)

def _my_algo_algorithm_cls() -> type:
    from rl_garden.algorithms.my_algo import MyAlgo

    return MyAlgo

registry.register(
    "my_algo", MyAlgoArgs, run_my_algo,
    algorithm_cls=_my_algo_algorithm_cls, build_agent=build_my_algo,
)
```

`OfflineCommonArgs` (`offline/args.py`) already composes `LoggingArgs,
CheckpointArgs, EnvBackendArgs` plus the offline
eval/vision/dataset/replay/optimization mixins. `MyAlgoOfflineArgs` comes first
in the bases so the Params defaults win over the same-named fields of those
mixins (`OfflineReplayArgs.batch_size`, the `OfflineOptimizationArgs` fields).
`run_offline(args, *, build_agent)`
calls `build_agent(args, env_spec, logger, eval_env)`; it loads the dataset into
`agent.replay_buffer` via `load_offline_dataset` and, when `args.env_id is not
None and should_create_eval_env(args)`, builds an optional eval env.

### Bespoke-runner shape (`offline/entrypoints/diffusion_bc.py`)

For algorithms with **no replay buffer** — the chunked-dataset imitation family
(`diffusion_bc`, `consistency_distill_bc`, `a2a_bc`,
`hilp`, `opal`, `tdmpc2_multitask`, `pwm`, `rssm_pretrain`). `run_offline` assumes `agent.replay_buffer`
populated by `load_offline_dataset`, which these algorithms don't have, so the
run file inlines the same config-session and logging setup `run_offline` would
otherwise do, then calls `run_offline_pretraining` directly. Args compose the
Params class with `CheckpointArgs, LoggingArgs` (plus `ObservationArgs` when the
dataset may carry images, `OfflineRuntimeArgs` for the model-based entries) — no
`OfflineCommonArgs`; see
`DiffusionBCTrainingArgs(DiffusionBCParams, ObservationArgs, CheckpointArgs,
LoggingArgs)` in `offline/args.py`.

```python
# rl_garden/training/offline/entrypoints/my_bc.py — trimmed shape
def _run_my_bc(args, cleanup):
    from rl_garden.algorithms import MyBC, OfflineEnvSpec
    from rl_garden.algorithms.offline import run_offline_pretraining
    from rl_garden.training.inspection import (
        config_session, emit_materialized_config, has_config_session,
        is_dry_run, materialize_config, prepare_standalone,
    )
    from rl_garden.training.offline.registry import registry

    if not has_config_session():
        normalized_args, preflight = prepare_standalone(
            args, registry=registry, training_phase="offline", algorithm="my_bc",
        )
        with config_session(preflight, dry_run=False):
            return _run_my_bc(normalized_args, cleanup)

    # ... build Logger, checkpoint_dir; construct env via OfflineEnvSpec,
    # agent via build_my_bc(args, env, logger, checkpoint_dir=checkpoint_dir) ...
    if is_dry_run():
        emit_materialized_config(env_request=..., env=env, eval_env=None, agent=agent, derived=...)
        return
    materialize_config(env_request=..., env=env, eval_env=None, agent=agent, derived=...)  # then persist_effective_config + logger.update_config

    run_offline_pretraining(
        agent, num_steps=args.num_offline_steps, checkpoint_dir=checkpoint_dir,
        save_filename="my_bc_offline_pretrained.pt", save_replay_buffer=False,
        save_final_checkpoint=args.save_final_checkpoint, log_freq=args.log_freq,
    )

registry.register(
    "my_bc", MyBCArgs, run_my_bc,
    algorithm_cls=_my_bc_algorithm_cls, build_agent=build_my_bc,
)
```

The `has_config_session()`/`prepare_standalone`/`config_session` recursion and
the dry-run branch are copied from `run_offline` itself
(`rl_garden/common/effective_config.py` has `persist_effective_config`), since
there is no shared runner to call. The agent comes from a
`build_my_bc(args, env_spec, logger, eval_env=None, *, algorithm_cls=None,
**extra_kwargs)` that maps Args to constructor kwargs
(`**params_kwargs(args, MyBCParams)`, `**run_kwargs(args, OfflineRun,
checkpoint_dir=None, eval_freq=0, save_replay_buffer=False)`, `dataset_path`)
through `construct_agent`; `extra_kwargs` replace or extend them (the run passes its
`checkpoint_dir`, and a temporary `mmap_dir` in a dry run), so checkpoint
evaluation rebuilds the agent from the run's Args alone. A class whose policy
cannot act in the environment evaluation builds sets
`checkpoint_eval_unsupported_reason` (see `BaseAlgorithm`).

### Registry allowlist step (`dataset_path` algorithms only)

`_validate_config` (`algorithm_registry.py`) hardcodes which offline algorithms
require which CLI flag. `tdmpc2_multitask` has its own branch (`--dataset_dir` +
`--mmap_dir`). `pwm` has its own branch (`--dataset_dir`,
`--mmap_dir`, `--world_model_checkpoint`, `--task`) and `rssm_pretrain` has one
(`--dataset_dir`). On the online side `ncrl` has a branch requiring
`--pretrained_world_model` (and `--retrieval_db` when `--online_ratio < 1`).
A separate tuple — `("diffusion_bc",
"consistency_distill_bc", "a2a_bc", "hilp", "opal")` — requires
`--dataset_path`; everything else (the generic-runner shape) requires
`--offline_dataset`. If your new bespoke-runner algorithm uses `--dataset_path`,
add its name to that five-element tuple.

---

## Part D — Off2on registration (`rl_garden/training/off2on/`)

```python
def run_my_algo(args: "MyAlgoOff2OnArgs") -> None:
    from rl_garden.training.off2on.runner import run_off2on
    run_off2on(args, build_agent=build_my_algo, algorithm="my_algo")
```

`run_off2on(args, *, build_agent, algorithm)` calls `build_agent(args, env,
eval_env, logger, checkpoint_dir)`; `algorithm` is passed through for
config/logging and is **not** cross-checked against the registry name.
`Off2OnCommonArgs` (`off2on/args.py`) composes `Off2OnRunArgs` (the run
settings; `EnvRunArgs, CheckpointArgs`), `Off2OnLoopArgs` and the shared
optimization, critic and actor mixins of `rl_garden.hyperparameters.shared`,
which give the off2on family its defaults; compose it with the rollout Params
class of the off2on class (e.g. `IQLOff2OnTrainingArgs(Off2OnCommonArgs,
Off2OnIQLParams)`) and a `Vision...` layer, then `EnvBackendArgs` — see
`off2on/entrypoints/iql.py`, or `AWACOff2OnArgs(Off2OnAWACParams,
Off2OnCommonArgs, ObservationArgs, EnvBackendArgs)` in
`off2on/entrypoints/awac.py`. The builder passes
`**params_kwargs(args, Off2OnMyAlgoParams)` and
`**run_kwargs(args, OffPolicyRun, checkpoint_dir=checkpoint_dir)` (the class's
own run class when it has one, e.g. `Off2OnIQLRun`).

### The Core / Shell / Off2On class pattern

Off2on = an offline algorithm that also continues training online. Follow
`IQL`/`Off2OnIQL` (and `AWAC`/`Off2OnAWAC`) as the default template — most
algorithms fit this shape with no algorithm-specific overrides:

| # | Class | Role |
|---|---|---|
| 1 | `<Algo>Core` (mixin, no base class) | loss/network/optimizer logic, shared via an explicit `_init_<algo>_params(params=..., ...)` method (not `__init__`) that validates and binds the resolved Params object |
| 2 | `<Algo>(<Algo>Core, OfflineRLAlgorithm)` | the public, pure-offline class; `params_class = <Algo>Params` |
| 3 | `_<Algo>RolloutTrainingShell(Off2OnReplayMixin, <Algo>Core, OffPolicyAlgorithm)` (internal, do not instantiate) | wires the core into the rollout loop; `params_class = Off2On<Algo>Params` |
| 4 | `Off2On<Algo>(_<Algo>RolloutTrainingShell)` | the public off2on class: its default preset, as its own `params_class`/`run_class` (`Off2OnCalQL`, `Off2OnIQL`) or leaf Args defaults (`AWACOff2OnArgs`) |

The Params classes split the same way: `<Algo>CoreParams` holds the
algorithm's own fields, `<Algo>Params(<Algo>CoreParams, OfflineParams)` and
`Off2On<Algo>Params(<Algo>CoreParams, OffPolicyParams)` add each loop schema
(`rl_garden/hyperparameters/awac.py`; the AWAC and IQL paragraphs of the
contract's "Loop inputs").

`Off2OnReplayMixin` (`rl_garden/algorithms/off2on.py`) already provides every
offline→online transition mechanic that isn't algorithm-specific
(mixed/empty/append replay, adaptive ratio, the update-free warmup,
checkpoint/probe/logging). Leave its switch hooks
(`_apply_online_regularizer_override`, `_offline_probe_metrics`) at their no-op
defaults unless your algorithm genuinely needs to change something at the
online switch. Checkpoint behaviour goes through the base hooks of section 4
(`_extra_checkpoint_state` / `_load_extra_checkpoint_state`,
`_sidecar_buffers`, `_on_checkpoint_read`), never a `save`/`load` override;
state that depends on the online stage is also set in
`declare_online_replay_mode`, which states the stage of a checkpoint that does
not record it (Cal-QL does both for its replay buffer's class).

Reach for a non-canonical base only with a real literature-level subtyping
relationship to another algorithm — two known exceptions: Cal-QL's shell
builds on `_CQLRolloutTrainingShell`
(`_CalQLRolloutTrainingShell(Off2OnReplayMixin, CalQLCore,
_CQLRolloutTrainingShell)`) rather than `OffPolicyAlgorithm` directly;
`WSRL(_CalQLRolloutTrainingShell)` has no `WSRLCore` — it builds directly on
Cal-QL's shell.

Sanity-check the resulting MRO once — cooperative `super()` calls make
reordering base classes a silent behavior change, not an error:

```bash
python -c "from rl_garden.algorithms import Off2OnMyAlgo; print([c.__name__ for c in Off2OnMyAlgo.__mro__])"
```

---

## Checklist — files a new algorithm touches

1. `rl_garden/algorithms/my_algo.py` — the algorithm class(es), including
   `encoder_sharing` class attribute (required for all critic-bearing algorithms;
   use `"shared_critic_grad"` for most, `"shared"` for IDQL/QGF, restrict to
   `("shared_critic_grad", "shared")` for recurrent/transformer variants).
2. `rl_garden/algorithms/__init__.py` — one import line (+ `__all__` entry).
3. `rl_garden/hyperparameters/my_algo.py` — the Params class(es) (one per loop
   base the algorithm runs on), plus a run-class subclass only when a run
   default differs.
4. The phase `args.py` (`training/{online,offline,off2on}/args.py`) — the Args
   class inheriting the Params class (or compose it in the run module for a
   single entry, see Part B).
5. `rl_garden/training/<phase>/entrypoints/my_algo.py` — the run module (env/dataset
   request, `build_my_algo` passing `params_kwargs`/`run_kwargs`, `run_my_algo`,
   `Args`, `registry.register`).
   **Required:** pass `algorithm_cls=_my_algo_algorithm_cls` and
   `build_agent=build_my_algo` to `registry.register()` (see Part B/C for the
   pattern; a bespoke runner without a `build_*` function passes no builder).
6. `rl_garden/training/algorithm_registry.py`'s `_validate_config` allowlist
   tuple — **only** for a bespoke offline algorithm requiring `--dataset_path`
   (see Part C).
7. `tests/test_training_registry.py::test_phase_registries_discover_expected_algorithms`
   — add the new name to the hardcoded set for its phase.
8. `tests/test_hyperparameter_contract.py` — a `Family` row in `FAMILIES`
   (classes, a stub env factory, the registry entries, small and changed
   values) and the class in `LOOP_CLASSES` (see the `DDPG` and `TD3` rows).
9. A smoke test, `tests/test_<algo>_smoke.py` (see `test_diffusion_bc_smoke.py`,
   `test_sac_smoke.py`), and a CLI test, `tests/test_<algo>_cli.py` (see
   `test_diffusion_bc_cli.py`, `test_off2on_iql_cli.py`).

A class whose constructor needs a positional input besides `env`/`eval_env`
(a dataset path, an expert) also adds it to `POSITIONAL_INPUTS` in
`tests/test_hyperparameter_contract.py`.

---

## Verification

```bash
# Registry discovery (same pattern for rl_garden.training.{offline,off2on}.registry):
python -c "
from rl_garden.training.online.registry import registry
registry.discover()
print(sorted(registry.entries()))
"

# Config inspection (no env or agent created). Same two flags work for
# examples/pretrain_offline.py and examples/train_off2on.py in place of
# examples/train_online.py below:
python examples/train_online.py my_algo --print-config 2>/dev/null | python -m json.tool | head -20

# --dry-run exercises the same build_agent/construct_agent path without training:
python examples/train_online.py my_algo --dry-run
```

Run the smallest relevant test set first, then the full suite:

```bash
pytest tests/test_training_registry.py tests/test_hyperparameter_contract.py \
  tests/test_args_builder_drift.py tests/test_args_default_shadowing.py \
  tests/test_<algo>_smoke.py tests/test_<algo>_cli.py -q
scripts/test.sh all
```

Prefer running both on the remote box (see
`.agents/rules/remote-training-sop.md` and `.agents/runbooks/testing.md`) over
a local dev environment.
