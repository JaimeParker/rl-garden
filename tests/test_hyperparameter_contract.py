"""Flat Args, keyword constructors and checkpoint metadata share parameter fields."""
from __future__ import annotations

from functools import lru_cache
import dataclasses
import importlib
import inspect
import subprocess
import sys
from typing import Literal, get_args, get_origin, get_type_hints

import pytest
from test_args_builder_drift import capture_builder, registered_entries
from test_awac import _state_env

from rl_garden.algorithms.dreamer_v3 import DreamerV3
from rl_garden.algorithms.ncrl import NCRL
from rl_garden.algorithms.rssm_pretrain import RSSMPretrain
from rl_garden.algorithms.awac import AWAC, _AWACRolloutTrainingShell
from rl_garden.algorithms.base_algorithm import BaseAlgorithm
from rl_garden.algorithms.off2on_awac import Off2OnAWAC
from rl_garden.algorithms.iql import IQL, _IQLRolloutTrainingShell
from rl_garden.algorithms.off2on_iql import Off2OnIQL
from rl_garden.algorithms.td3_bc import TD3BC
from rl_garden.algorithms.rebrac import ReBRAC
from rl_garden.algorithms.spot import SPOT, _SPOTRolloutTrainingShell
from rl_garden.algorithms.off2on_spot import Off2OnSPOT
from rl_garden.algorithms.fql import FQL
from rl_garden.algorithms.off2on_fql import Off2OnFQL
from rl_garden.algorithms.floq import FloQ, _FloQRolloutTrainingShell, Off2OnFloQ
from rl_garden.algorithms.fino import FINO, _FINORolloutTrainingShell, Off2OnFINO
from rl_garden.algorithms.fac import FAC, _FACRolloutTrainingShell, Off2OnFAC
from rl_garden.algorithms.value_flows import (
    ValueFlows, _ValueFlowsRolloutTrainingShell, Off2OnValueFlows,
)
from rl_garden.algorithms.acfql import ACFQL, _ACFQLRolloutTrainingShell
from rl_garden.algorithms.chunked_rollout import ChunkedRolloutMixin
from rl_garden.hyperparameters.loop import OfflineParams, OnPolicyParams, OnPolicyRun
from rl_garden.hyperparameters.spot import SPOTParams
from rl_garden.algorithms.qam import QAM
from rl_garden.algorithms.qgf import QGF
from rl_garden.algorithms.bcq import BCQ
from rl_garden.algorithms.plas import PLAS
from rl_garden.algorithms.idql import IDQL
from rl_garden.algorithms.bc import BC
from rl_garden.algorithms.dagger import DAgger
from rl_garden.algorithms.flow_bc import FlowBC
from rl_garden.algorithms.mean_flow_bc import MeanFlowBC
from rl_garden.algorithms.diffusion_bc import DiffusionBC
from rl_garden.algorithms.a2a_bc import A2ABC
from rl_garden.algorithms.consistency_distill_bc import ConsistencyDistillBC
from rl_garden.algorithms.bppo import BPPO
from rl_garden.algorithms.unio4 import UniO4
from rl_garden.algorithms.unio4_ope import UniO4OPE
from test_bppo import _state_env as _bppo_env
from rl_garden.algorithms.hilp import HILP
from rl_garden.algorithms.opal import OPAL
from rl_garden.algorithms.ddpg import DDPG
from rl_garden.algorithms.td3 import TD3
from test_td3 import DummyDictVecEnv
from test_dagger import _FakeEnv, _ConstantExpert
from test_a2a_bc import _env_spec as _a2a_env
from rl_garden.algorithms import (
    PPO, RecurrentPPO, TransformerPPO, GAIL, DPPO, FlowPPO,
    DiffusionCMDistillOnline, PolicyDistillation,
)
from test_ppo_adaptive_kl import _FakeBoxEnv as _ppo_env
from test_dppo_smoke import _FakeEnv as _chain_env
from test_policy_distillation import _FakeDualObsEnv as _distill_env

from rl_garden.algorithms.tdmpc2 import TDMPC2
from rl_garden.algorithms.tdmpc2_multitask import TDMPC2Multitask
from rl_garden.algorithms.pwm import PWM
from rl_garden.algorithms.supermimic import SuperMimic
from test_tdmpc2_smoke import DummyVecEnv as _tdmpc_env
from test_tdmpc2_multitask_agent import _make_env_spec as _multitask_env
from test_pwm_smoke import env_spec as _pwm_env
from _supermimic_fakes import PointMassTrackingEnv
from rl_garden.algorithms import SAC, SACFlow, RecurrentSAC, TransformerSAC, RLPD, RLPDHybrid, ExPLORe, SUPE, ACRLPD
from rl_garden.algorithms.sac_ddp import SACDDP
from test_rlpd_hybrid import DummyVecEnv as _sac_env
from rl_garden.algorithms.flash_sac import FlashSAC
from rl_garden.algorithms.offline_sac import OfflineSAC
from rl_garden.algorithms.edac import EDAC
from rl_garden.algorithms.cql import CQL, _CQLRolloutTrainingShell
from rl_garden.algorithms.calql import CalQL, _CalQLRolloutTrainingShell
from rl_garden.algorithms.wsrl import WSRL
from rl_garden.algorithms.off2on_calql import Off2OnCalQL
from test_flash_sac import _FakeEnv as _flash_env
from test_offline_sac import _state_env as _offline_sac_env





class _ACFQLShellHost(ChunkedRolloutMixin, _ACFQLRolloutTrainingShell):
    """The internal shell requires the host's action-chunking methods."""


@dataclasses.dataclass(frozen=True)
class Family:
    classes: tuple
    env: object
    entries: tuple
    small: dict = dataclasses.field(default_factory=lambda: {"net_arch": (32, 32, 32)})
    values: dict = dataclasses.field(default_factory=dict)
    builder_net_arch_type: type = tuple


# Small replay and batch sizes for the classes whose loop inputs are Params fields.
OFFLINE_LOOP_SMALL = {"buffer_size": 32, "batch_size": 4}
OFFLINE_LOOP_VALUES = {"buffer_size": 64, "batch_size": 8, "gamma": 0.9,
                       "offline_sampling": "without_replace"}
# Off-policy loop values of the rollout shells, beside the offline ones of their family.
ROLLOUT_LOOP_VALUES = {"learning_starts": 5, "training_freq": 16, "utd": 2.0,
                       "bootstrap_at_done": "always"}

SPOT_SMALL = {"net_arch": (32, 32), "vae_hidden_dim": 16, "vae_iterations": 0,
              **OFFLINE_LOOP_SMALL}
SPOT_VALUES = {"vae_latent_dim": 4, "vae_hidden_dim": 24, "vae_iterations": 2,
               **OFFLINE_LOOP_VALUES, **ROLLOUT_LOOP_VALUES}


IQL_VALUES = {
    "expectile": 0.8,
    "kernel_init": "orthogonal_near_zero_output",
    "critic_subsample_size": 1,
    "actor_lr_warmup_steps": 2,
    "actor_lr_decay_steps": 20,
    "actor_lr_min_ratio": 0.1,
}


FQL_VALUES = {"net_arch": (32, 32), "kernel_init": "orthogonal", "activation_fn": "relu",
              **OFFLINE_LOOP_VALUES, **ROLLOUT_LOOP_VALUES}
FQL_SMALL = {"net_arch": (32, 32, 32), **OFFLINE_LOOP_SMALL}


CHUNK_BC_CLASSES = (DiffusionBC, A2ABC, ConsistencyDistillBC)
BC_CLASSES = (BC, DAgger, FlowBC, MeanFlowBC, *CHUNK_BC_CLASSES)


def _skill_env():
    from gymnasium import spaces
    from rl_garden.algorithms.offline import OfflineEnvSpec

    return OfflineEnvSpec(spaces.Box(-1.0, 1.0, (6,)), spaces.Box(-1.0, 1.0, (2,)))


SKILL_CLASSES = (HILP, OPAL)
IMAGE_ONLINE_CLASSES = (DDPG, TD3)


BPPO_CLASSES = (BPPO, UniO4, UniO4OPE)
BPPO_SMALL = {"value_hidden_dims": (32, 32), "q_hidden_dims": (32, 32),
              "actor_hidden_dims": (32, 32), **OFFLINE_LOOP_SMALL}
BPPO_VALUES = {"value_hidden_dims": (24, 24), "q_hidden_dims": (24, 24),
               "actor_hidden_dims": (24, 24), "omega": 0.6,
               "use_layer_norm": True, "use_group_norm": True, "dropout_rate": 0.2,
               **OFFLINE_LOOP_VALUES}


ON_POLICY_CLASSES = (PPO, RecurrentPPO, TransformerPPO, GAIL, DPPO, FlowPPO,
                     DiffusionCMDistillOnline, PolicyDistillation)
ON_POLICY_ENTRY_NAMES = ("ppo", "recurrent_ppo", "transformer_ppo", "gail", "dppo",
                         "diffusion_cm_distill_online", "flow_ppo", "policy_distillation")
# Short rollouts for the on-policy classes, whose loop inputs are Params fields; discounts
# below one (the generator would double the chain classes' 0.99).
ON_POLICY_LOOP_SMALL = {"num_steps": 4}
ON_POLICY_LOOP_VALUES = {"num_steps": 6, "gamma": 0.9, "gae_lambda": 0.85}
PPO_SMALL = {"net_arch": (32, 32, 32), "num_minibatches": 2,
             "lr_warmup_steps": 2, "lr_decay_steps": 20, **ON_POLICY_LOOP_SMALL}
PPO_VALUES = {"num_minibatches": 1, "log_std_init_per_dim": (-0.2, -0.3),
              "action_mean_bias_init": (0.1, 0.2), "net_arch": (32, 32, 32),
              **ON_POLICY_LOOP_VALUES}
CHAIN_SMALL = {"actor_mlp_dims": (32, 32, 32), "critic_mlp_dims": (32, 32, 32),
               "lr_warmup_steps": 2, "lr_decay_steps": 20, **ON_POLICY_LOOP_SMALL}
CHAIN_VALUES = {"actor_mlp_dims": (16, 16, 16), "critic_mlp_dims": (16, 16, 16),
                "clip_advantage_lower_quantile": 0.1,
                "clip_advantage_upper_quantile": 0.9, "reward_horizon": 2,
                "time_dim": 24, "gamma_denoising": 0.9, "sigma_safe_max": 0.8,
                **ON_POLICY_LOOP_VALUES}


CQL_CLASSES = (CQL, CalQL, _CQLRolloutTrainingShell, _CalQLRolloutTrainingShell,
               WSRL, Off2OnCalQL)
CQL_VALUES = {"net_arch": (32, 32, 32), "sarsa_hidden_dims": (32, 32),
              "kernel_init": "orthogonal", "ent_coef": 0.2,
              "target_entropy": -2.0, "critic_subsample_size": 1,
              "cql_action_sample_method": "normal", "cql_clip_diff_min": -5.0,
              "cql_clip_diff_max": 5.0, **OFFLINE_LOOP_VALUES, **ROLLOUT_LOOP_VALUES}
CQL_SMALL = {"net_arch": (32, 32, 32), "n_critics": 3, "cql_n_actions": 2, **OFFLINE_LOOP_SMALL}
CQL_ENTRIES = (("offline", "cql"), ("offline", "calql"), ("offline", "wsrl"),
               ("off2on", "calql"), ("off2on", "wsrl"))


FAMILIES = [
    Family((CQL, _CQLRolloutTrainingShell), _offline_sac_env, (("offline", "cql"),),
           small=CQL_SMALL, values=CQL_VALUES),
    Family((CalQL,), _offline_sac_env, (("offline", "calql"),),
           small=CQL_SMALL, values=CQL_VALUES),
    Family((WSRL, _CalQLRolloutTrainingShell), _offline_sac_env,
           (("offline", "wsrl"), ("off2on", "wsrl")), small=CQL_SMALL, values=CQL_VALUES),
    Family((Off2OnCalQL,), _offline_sac_env, (("off2on", "calql"),),
           small=CQL_SMALL, values=CQL_VALUES),
    Family((FlashSAC,), _flash_env, (("online", "flash_sac"),),
           small={"actor_hidden_dim": 16, "critic_hidden_dim": 16,
                  "actor_num_blocks": 1, "critic_num_blocks": 1, "num_bins": 11,
                  "buffer_size": 32, "batch_size": 4},
           values={"target_entropy": -2.0, "buffer_size": 64, "batch_size": 8, "gamma": 0.9,
                   "learning_starts": 5, "training_freq": 16, "utd": 2.0,
                   "bootstrap_at_done": "always"}),
    Family((OfflineSAC,), _offline_sac_env, (),
           small={"net_arch": (32, 32, 32), **OFFLINE_LOOP_SMALL},
           values={"ent_coef": 0.2, "target_entropy": -2.0,
                   "critic_subsample_size": 1, **OFFLINE_LOOP_VALUES}, builder_net_arch_type=list),
    Family((EDAC,), _offline_sac_env, (("offline", "edac"),),
           small={"net_arch": (16, 16), "n_critics": 3, **OFFLINE_LOOP_SMALL},
           # The edac entry's default widths are a tuple, not None: name a value here.
           values={"ent_coef": 0.2, "target_entropy": -2.0, "net_arch": (32, 32),
                   "critic_subsample_size": 1, **OFFLINE_LOOP_VALUES}, builder_net_arch_type=list),
    Family((PPO,), _ppo_env, (("online", "ppo"),), small=PPO_SMALL, values=PPO_VALUES),
    Family((RecurrentPPO,), _ppo_env, (("online", "recurrent_ppo"),),
           small={**PPO_SMALL, "rnn_hidden_size": 32}, values=PPO_VALUES),
    Family((TransformerPPO,), _ppo_env, (("online", "transformer_ppo"),),
           small={**PPO_SMALL, "embed_dim": 32, "head_dim": 8,
                  "num_transformer_layers": 1, "memory_len": 4},
           values={**PPO_VALUES, "embed_dim": 16}),
    Family((GAIL,), _ppo_env, (("online", "gail"),), small=PPO_SMALL,
           values={**PPO_VALUES, "disc_net_arch": (16, 16)}),
    Family((DPPO,), _chain_env, (("online", "dppo"),), small=CHAIN_SMALL,
           values={**CHAIN_VALUES, "act_steps": 2, "ft_denoising_steps": 2}),
    Family((FlowPPO,), _chain_env, (("online", "flow_ppo"),), small=CHAIN_SMALL,
           values=CHAIN_VALUES),
    Family((DiffusionCMDistillOnline,), _chain_env, (("online", "diffusion_cm_distill_online"),),
           small=CHAIN_SMALL,
           values={**CHAIN_VALUES, "act_steps": 2, "ft_denoising_steps": 2,
                   "cm_mlp_dims": (16, 16, 16), "cm_ema_decay": 0.9}),
    Family((PolicyDistillation,), _distill_env, (("online", "policy_distillation"),),
           small={"net_arch": (32, 32, 32), **ON_POLICY_LOOP_SMALL},
           values={"net_arch": (32, 32, 32), **ON_POLICY_LOOP_VALUES},
           builder_net_arch_type=list),
    Family((BPPO,), _bppo_env, (("offline", "bppo"),),
           small=BPPO_SMALL, values=BPPO_VALUES),
    Family((UniO4,), _bppo_env, (("offline", "unio4"),),
           small={**BPPO_SMALL, "num_policies": 2}, values=BPPO_VALUES),
    Family((UniO4OPE,), _bppo_env, (("offline", "unio4_ope"),),
           small={**BPPO_SMALL, "num_policies": 2, "dynamics_hidden_dims": (8, 8),
                  "dynamics_weight_decay": (1e-5, 1e-5, 1e-5),
                  "dynamics_n_ensemble": 2, "dynamics_n_elites": 1},
           values={**BPPO_VALUES, "dynamics_hidden_dims": (16, 16),
                   "dynamics_weight_decay": (2e-5, 2e-5, 2e-5),
                   "dynamics_n_ensemble": 3, "dynamics_n_elites": 2,
                   "dynamics_max_epochs": 2}),
    Family((HILP,), _skill_env, (("offline", "hilp"),),
           small={"skill_dim": 4, "value_hidden_dims": (16, 16),
                  "actor_hidden_dims": (16, 16), **OFFLINE_LOOP_SMALL},
           values={"value_hidden_dims": (24, 24), "actor_hidden_dims": (24, 24),
                   "expectile": 0.8, "skill_expectile": 0.7,
                   "discount": 0.9, "skill_discount": 0.9,
                   "p_currgoal": 0.1, "p_trajgoal": 0.5, "p_randomgoal": 0.4,
                   **OFFLINE_LOOP_VALUES}),
    Family((OPAL,), _skill_env, (("offline", "opal"),),
           small={"skill_dim": 4, "chunk_size": 2, "hidden_size": 8,
                  "vae_hidden_dims": (8, 8), **OFFLINE_LOOP_SMALL},
           values={"vae_hidden_dims": (16, 16), **OFFLINE_LOOP_VALUES}),
    Family((DDPG,), DummyDictVecEnv, (("online", "drqv2"),),
           small={"hidden_dim": 16, "feature_dim": 8, "buffer_size": 32, "batch_size": 4},
           values={"stddev_schedule": "linear(0.5,0.1,100)", "lr_min_ratio": 0.1, "buffer_size": 64}),
    Family((TD3,), DummyDictVecEnv, (("online", "td3"),),
           small={"hidden_dim": 16, "feature_dim": 8, "buffer_size": 32, "batch_size": 4},
           values={"stddev_schedule": "linear(0.5,0.1,100)", "lr_min_ratio": 0.1, "buffer_size": 64}),
    Family((BC,), _state_env, (("offline", "bc"),),
           small={"net_arch": (32, 32, 32), **OFFLINE_LOOP_SMALL}, values=OFFLINE_LOOP_VALUES),
    Family((DAgger,), _FakeEnv, (("online", "dagger"),),
           small={"net_arch": (32, 32, 32), **OFFLINE_LOOP_SMALL},
           values={"net_arch": (32, 32), **OFFLINE_LOOP_VALUES}, builder_net_arch_type=list),
    Family((FlowBC,), _state_env, (("offline", "flow_bc"),),
           small={"net_arch": (32, 32, 32), **OFFLINE_LOOP_SMALL},
           values={"net_arch": (32, 32), **OFFLINE_LOOP_VALUES}),
    Family((MeanFlowBC,), _state_env, (("offline", "mean_flow_bc"),),
           small={"net_arch": (32, 32, 32), **OFFLINE_LOOP_SMALL},
           values={"net_arch": (32, 32), **OFFLINE_LOOP_VALUES}),
    Family((DiffusionBC,), _state_env, (("offline", "diffusion_bc"),),
           small={"mlp_dims": (16, 16, 16), "horizon_steps": 2, "denoising_steps": 4,
                  **OFFLINE_LOOP_SMALL},
           values={"ema_decay": 0.9, "ema_start_step": 2, "time_dim": 24,
                   "mlp_dims": (24, 24, 24), "min_sampling_denoising_std": 0.2,
                   **OFFLINE_LOOP_VALUES}),
    Family((ConsistencyDistillBC,), _state_env, (("offline", "consistency_distill_bc"),),
           small={"mlp_dims": (16, 16, 16), "horizon_steps": 2, "denoising_steps": 4,
                  **OFFLINE_LOOP_SMALL},
           values={"cm_ema_decay": 0.9, "time_dim": 24, "mlp_dims": (24, 24, 24),
                   **OFFLINE_LOOP_VALUES}),
    Family((A2ABC,), lambda: _a2a_env(4, 2), (("offline", "a2a_bc"),),
           small={"horizon_steps": 2, "cond_steps": 2, "latent_dim": 16,
                  "cnn_num_layers": 1, "cnn_hidden_channels": 8,
                  "decoder_net_arch": (16, 16), "flow_hidden_dims": (16, 16),
                  **OFFLINE_LOOP_SMALL},
           values={"cnn_kernel_size": 3, "cnn_activation_fn": "gelu",
                   "decoder_net_arch": (24, 24), "flow_hidden_dims": (24, 24),
                   **OFFLINE_LOOP_VALUES}),
    Family((QAM,), _state_env, (("offline", "qam"),),
           small={"net_arch": (32, 32), "flow_steps": 2, **OFFLINE_LOOP_SMALL},
           values={"expectile": 0.8, "kernel_init": "orthogonal", "activation_fn": "relu",
                   **OFFLINE_LOOP_VALUES}),
    Family((QGF,), _state_env, (("offline", "qgf"),),
           small={"net_arch": (32, 32), "denoise_steps": 2, **OFFLINE_LOOP_SMALL},
           values={"expectile": 0.8, "robust_critic_t_emb_size": 24,
                   "kernel_init": "orthogonal", "activation_fn": "relu",
                   **OFFLINE_LOOP_VALUES}),
    Family((BCQ,), _state_env, (("offline", "bcq"),),
           small={"net_arch": (32, 32), "vae_hidden_dim": 16, **OFFLINE_LOOP_SMALL},
           values={"vae_latent_dim": 4, "vae_hidden_dim": 24, "soft_q_lambda": 0.6,
                   "net_arch": (32, 32), **OFFLINE_LOOP_VALUES},
           builder_net_arch_type=list),
    Family((PLAS,), _state_env, (("offline", "plas"),),
           small={"net_arch": (32, 32), "vae_hidden_dim": 16, "vae_iterations": 0,
                  **OFFLINE_LOOP_SMALL},
           values={"vae_latent_dim": 4, "vae_hidden_dim": 24, "soft_q_lambda": 0.6,
                   "net_arch": (32, 32), **OFFLINE_LOOP_VALUES},
           builder_net_arch_type=list),
    Family((IDQL,), _state_env, (("offline", "idql"),),
           small={"critic_hidden_dims": (16, 16), "value_hidden_dims": (16, 16),
                  "diffusion_mlp_dims": (16, 16), "denoising_steps": 2, "n_action_samples": 4,
                  **OFFLINE_LOOP_SMALL},
           values={"expectile": 0.8, "critic_subsample_size": 1,
                   "critic_hidden_dims": (24, 24), "value_hidden_dims": (24, 24),
                   "diffusion_mlp_dims": (24, 24), **OFFLINE_LOOP_VALUES}),
    Family((FQL, Off2OnFQL), _state_env,
           (("offline", "fql"), ("off2on", "fql")), small=FQL_SMALL, values=FQL_VALUES,
           builder_net_arch_type=list),
    Family((FloQ, _FloQRolloutTrainingShell, Off2OnFloQ), _state_env,
           (("offline", "floq"), ("off2on", "floq")), small=FQL_SMALL,
           values={**FQL_VALUES, "time_embed_dim": 32}, builder_net_arch_type=list),
    Family((FINO, _FINORolloutTrainingShell, Off2OnFINO), _state_env,
           (("offline", "fino"), ("off2on", "fino")), small=FQL_SMALL,
           values={**FQL_VALUES, "num_samples": 3}, builder_net_arch_type=list),
    Family((FAC, _FACRolloutTrainingShell, Off2OnFAC), _state_env,
           (("offline", "fac"), ("off2on", "fac")), small=FQL_SMALL,
           values={**FQL_VALUES, "bc_batch_size": 4, "bc_pretrain_steps": 0}, builder_net_arch_type=list),
    Family((ValueFlows, _ValueFlowsRolloutTrainingShell, Off2OnValueFlows), _state_env,
           (("offline", "value_flows"), ("off2on", "value_flows")), small=FQL_SMALL,
           values=FQL_VALUES, builder_net_arch_type=list),
    Family((_ACFQLShellHost, ACFQL), _state_env, (("off2on", "acfql"),), small=FQL_SMALL,
           values=FQL_VALUES, builder_net_arch_type=list),

    Family((IQL, _IQLRolloutTrainingShell, Off2OnIQL), _state_env,
           (("offline", "iql"), ("off2on", "iql")),
           small={"net_arch": (32, 32, 32), **OFFLINE_LOOP_SMALL},
           values={**IQL_VALUES, **OFFLINE_LOOP_VALUES, **ROLLOUT_LOOP_VALUES}),
    Family((AWAC,), _state_env, (("offline", "awac"),),
           small={"net_arch": (32, 32, 32), "buffer_size": 32, "batch_size": 4},
           values={"buffer_size": 64}),
    Family((_AWACRolloutTrainingShell, Off2OnAWAC), _state_env, (("off2on", "awac"),),
           small={"net_arch": (32, 32, 32), "buffer_size": 32, "batch_size": 4},
           values={"utd": 2.0, "buffer_size": 64}),
    Family((TD3BC,), _state_env, (("offline", "td3_bc"),),
           small={"net_arch": (32, 32, 32), **OFFLINE_LOOP_SMALL}, values=OFFLINE_LOOP_VALUES),
    Family((ReBRAC,), _state_env, (("offline", "rebrac"),),
           small={"net_arch": (32, 32, 32), **OFFLINE_LOOP_SMALL},
           values={"net_arch": [32, 32], **OFFLINE_LOOP_VALUES}, builder_net_arch_type=list),
    Family((SPOT, _SPOTRolloutTrainingShell, Off2OnSPOT), _state_env,
           (("offline", "spot"), ("off2on", "spot")), SPOT_SMALL, SPOT_VALUES),
]

MODEL_BASED_CLASSES = (TDMPC2, TDMPC2Multitask, PWM, SuperMimic)
MODEL_BASED_SMALL = {"horizon": 2, "latent_dim": 16, "mlp_dim": 16,
                     "num_q": 2, "num_bins": 11, "buffer_size": 32, "batch_size": 4}
# Loop values the generator cannot pick safely: capacities stay small, discounts below one.
MODEL_BASED_LOOP_VALUES = {"buffer_size": 64, "batch_size": 8, "gamma": 0.9}
MODEL_BASED_VALUES = {"latent_dim": 24, "simnorm_dim": 4, "num_samples": 12,
                      "num_elites": 3, "num_pi_trajs": 1, "horizon": 4,
                      "discount_min": 0.9, "discount_max": 0.999,
                      "discount_denom": 6.0, "tau": 0.02,
                      "log_std_min": -9.0, "log_std_max": 1.0, **MODEL_BASED_LOOP_VALUES}
FAMILIES += [
    Family((TDMPC2,), _tdmpc_env, (("online", "tdmpc2"),),
           small={**MODEL_BASED_SMALL, "num_samples": 8, "num_elites": 4,
                  "num_pi_trajs": 2, "iterations": 1}, values=MODEL_BASED_VALUES),
    Family((TDMPC2Multitask,), _multitask_env, (("offline", "tdmpc2_multitask"),),
           small={**MODEL_BASED_SMALL, "task_dim": 8, "enc_dim": 8}, values=MODEL_BASED_VALUES),
    Family((PWM,), _pwm_env, (("offline", "pwm"),),
           small={"horizon": 2, "actor_units": (16,), "critic_units": (16,),
                  "critic_iterations": 1, "critic_batches": 1, "buffer_size": 32, "batch_size": 4},
           values={"actor_units": (24,), "critic_units": (24,), "horizon": 4,
                   **MODEL_BASED_LOOP_VALUES}),
    Family((SuperMimic,), PointMassTrackingEnv, (("online", "supermimic"),),
           small={"wm_hidden_dims": (16,), "head_hidden_dims": (16,),
                  "goal_encoder_dims": (16,), "decoder_dims": (16,),
                  "critic_dims": (16,), "horizon": 2, "wm_window": 2,
                  "wm_batches": 1, "wm_batch_size": 4, "imagination_batch": 4,
                  "critic_epochs": 1, "critic_minibatches": 1,
                  "buffer_size": 32, "learning_starts": 16},
           values={"wm_hidden_dims": (24,), "head_hidden_dims": (24,),
                   "goal_encoder_dims": (24,), "decoder_dims": (24,),
                   "critic_dims": (24,), "actor_betas": (0.8, 0.9),
                   "lr_final_ratio": 0.5, "horizon": 4, "wm_window": 3, "replay_ratio": 8.0,
                   **MODEL_BASED_LOOP_VALUES, "learning_starts": 20}),
]


SAC_CLASSES = (SAC, SACDDP, SACFlow, RecurrentSAC, TransformerSAC, RLPD, RLPDHybrid, ExPLORe, SUPE, ACRLPD)
IQL_CLASSES = (IQL, _IQLRolloutTrainingShell, Off2OnIQL)
FQL_CLASSES = (FQL, Off2OnFQL, FloQ, _FloQRolloutTrainingShell, Off2OnFloQ,
               FINO, _FINORolloutTrainingShell, Off2OnFINO, FAC, _FACRolloutTrainingShell, Off2OnFAC,
               ValueFlows, _ValueFlowsRolloutTrainingShell, Off2OnValueFlows, _ACFQLShellHost, ACFQL)
TD3BC_FAMILY_CLASSES = (TD3BC, ReBRAC, SPOT, _SPOTRolloutTrainingShell, Off2OnSPOT)
INDEPENDENT_OFFLINE_CLASSES = (QAM, QGF, BCQ, PLAS, IDQL)
DREAMER_CLASSES = (DreamerV3, NCRL, RSSMPretrain)
# Classes whose learning loop inputs are Params fields and whose run settings come from run_class.
LOOP_CLASSES = (DDPG, TD3, AWAC, _AWACRolloutTrainingShell, Off2OnAWAC, *SAC_CLASSES, FlashSAC,
                *BC_CLASSES, *SKILL_CLASSES, *BPPO_CLASSES, *IQL_CLASSES, *TD3BC_FAMILY_CLASSES,
                OfflineSAC, EDAC, *CQL_CLASSES, *FQL_CLASSES, *INDEPENDENT_OFFLINE_CLASSES,
                *MODEL_BASED_CLASSES, *DREAMER_CLASSES, *ON_POLICY_CLASSES)

# Learning-loop and run inputs that a class fixes or derives itself: the caller's value is
# accepted, kept in agent.params, and not used.
STANDALONE_FIXED_LOOP = {"buffer_size": 1, "offline_sampling": "with_replace"}
FIXED_LOOP_VALUES = {
    BC: {"gamma": 0.99}, FlowBC: {"gamma": 0.99}, MeanFlowBC: {"gamma": 0.99},
    **{cls: {**STANDALONE_FIXED_LOOP, "gamma": 0.99} for cls in CHUNK_BC_CLASSES},
    HILP: STANDALONE_FIXED_LOOP, OPAL: {**STANDALONE_FIXED_LOOP, "gamma": 0.99},
    TDMPC2: {"training_freq": 1, "utd": 1, "bootstrap_at_done": "truncated"},
    DreamerV3: {"gamma": 0.8, "tau": 0.01, "bootstrap_at_done": "truncated"},
    SuperMimic: {"tau": 0.01, "bootstrap_at_done": "truncated"},
    TDMPC2Multitask: {"gamma": 0.99, "offline_sampling": "with_replace"},
    PWM: {"offline_sampling": "with_replace"},
    RSSMPretrain: {"gamma": 0.99, "offline_sampling": "with_replace"},
    PolicyDistillation: {"gamma": 1.0, "gae_lambda": 1.0, "finite_horizon_gae": False,
                         "bootstrap_at_done": "truncated"},
}
FIXED_RUN_VALUES = {
    **{cls: {"buffer_device": "cpu", "eval_freq": 0, "save_replay_buffer": False}
       for cls in (*CHUNK_BC_CLASSES, *SKILL_CLASSES)},
    TDMPC2Multitask: {"buffer_device": "cpu", "eval_freq": 0, "num_eval_steps": 50,
                      "num_eval_episodes": 100},
    PWM: {"buffer_device": "cpu"},
    RSSMPretrain: {"eval_freq": 0, "num_eval_steps": 50, "num_eval_episodes": 100,
                   "save_replay_buffer": False},
}
# Classes that derive their discount from another input.
GAMMA_DERIVING_CLASSES = (HILP, TDMPC2)


def derived_loop_value(agent, field, given):
    """The value a model-based class derives for a loop input, or ``given``."""
    if isinstance(agent, TDMPC2):
        if field == "gamma":
            return agent.discount
        if field == "learning_starts":
            return agent.seed_steps if agent.seed_steps is not None else max(1_000, 5 * agent.episode_length)
    if isinstance(agent, DreamerV3) and field in {"training_freq", "utd"}:
        utd = agent.train_ratio / (agent.batch_size * agent.batch_length)
        steps_per_env = max(1, round(1.0 / (agent.num_envs * utd)))
        return utd if field == "utd" else agent.num_envs * steps_per_env
    if isinstance(agent, NCRL) and field == "learning_starts" and given is None:
        return 10 * agent.episode_steps
    if isinstance(agent, SuperMimic):
        if field == "batch_size":
            return agent.wm_batch_size
        if field == "buffer_size" and given is None:
            return 1000 * agent.num_envs
        if field == "learning_starts" and given is None:
            return (agent.wm_window + 2) * agent.num_envs
        if field in {"training_freq", "utd"}:
            if agent.replay_ratio is not None:
                training_freq, utd = agent.num_envs, agent.updates_per_env_step / agent.num_envs
            else:
                training_freq = agent.num_envs * agent.sim_steps_per_iteration
                utd = agent.updates_per_iteration / training_freq
            return training_freq if field == "training_freq" else utd
    if isinstance(agent, RSSMPretrain) and field == "buffer_size":
        return agent.replay_buffer.num_steps  # the dataset decides the capacity
    return given


def bound_loop_value(agent, field, given):
    """The value a loop input is bound to when its class fixes or derives it."""
    for owner, fixed in FIXED_LOOP_VALUES.items():
        if isinstance(agent, owner) and field in fixed:
            return fixed[field]
    if isinstance(agent, HILP) and field == "gamma":
        return agent.discount
    if isinstance(agent, DAgger) and field == "buffer_size":
        return max(given, agent.num_envs)
    return derived_loop_value(agent, field, given)


def bound_run_value(agent, name, given):
    for owner, fixed in FIXED_RUN_VALUES.items():
        if isinstance(agent, owner) and name in fixed:
            return fixed[name]
    return given
SAC_SMALL = {"net_arch": (16, 16, 16), "n_critics": 3,
             "lr_warmup_steps": 2, "lr_decay_steps": 20,
             "buffer_size": 32, "batch_size": 4}
SAC_VALUES = {"net_arch": (24, 24, 24), "ent_coef": 0.1, "target_entropy": -3.0,
              "critic_subsample_size": 1, "lr_min_ratio": 0.1, "tau": 0.02,
              "flow_hidden_dims": (24, 24), "flow_use_layer_norm": True,
              "relabeler_hidden_dims": (24, 24), "rnd_hidden_dims": (24, 24),
              "actor_log_std_min": -4.0, "embed_dim": 24,
              "dropout_rate": 0.1, "prio_exponent": 0.8,
              "importance_sampling_exponent": 0.5, "burn_in_len": 8,
              "learning_len": 3, "forward_len": 3,
              "buffer_size": 64, "batch_size": 8, "gamma": 0.9, "learning_starts": 5,
              "training_freq": 16, "utd": 0.75, "bootstrap_at_done": "always"}
SAC_SEQUENCE_SMALL = {**SAC_SMALL, "burn_in_len": 4, "learning_len": 2, "forward_len": 2}
FAMILIES += [
    Family((SAC, SACDDP), _sac_env, (("online", "sac"),), small=SAC_SMALL, values=SAC_VALUES),
    Family((SACFlow,), _sac_env, (("online", "sac_flow"),),
           small={**SAC_SMALL, "flow_hidden_dims": (16, 16)}, values=SAC_VALUES),
    Family((RecurrentSAC,), _sac_env, (("online", "recurrent_sac"),),
           small={**SAC_SEQUENCE_SMALL, "rnn_hidden_size": 16}, values=SAC_VALUES),
    Family((TransformerSAC,), _sac_env, (("online", "transformer_sac"),),
           small={**SAC_SEQUENCE_SMALL, "embed_dim": 16, "head_dim": 4, "num_heads": 4,
                  "memory_len": 2, "num_transformer_layers": 1},
           values={**SAC_VALUES, "memory_len": 3}),
    Family((RLPD,), _sac_env, (("online", "rlpd"),), small=SAC_SMALL, values=SAC_VALUES),
    Family((RLPDHybrid,), _sac_env, (("online", "rlpd_hybrid"),),
           small={**SAC_SMALL, "discrete_hidden_dim": 16}, values=SAC_VALUES),
    Family((ExPLORe,), _sac_env, (("online", "explore"),),
           small={**SAC_SMALL, "offline_relabel_type": "gt", "relabeler_hidden_dims": (16, 16),
                  "rnd_hidden_dims": (16, 16), "rnd_feature_dim": 16}, values=SAC_VALUES),
    Family((SUPE,), _sac_env, (("online", "supe"),),
           small={**SAC_SMALL, "offline_relabel_type": "gt", "relabeler_hidden_dims": (16, 16),
                  "rnd_hidden_dims": (16, 16), "rnd_feature_dim": 16}, values=SAC_VALUES),
    Family((ACRLPD,), _sac_env, (("online", "acrlpd"),),
           small={**SAC_SMALL, "horizon_length": 2}, values=SAC_VALUES),
]


DREAMER_LOOP_SMALL = {"buffer_size": 32, "batch_size": 4, "learning_starts": 20}
DREAMER_VALUES = {
    "size": "25M", "blocks": 4, "batch_length": 4, "lam": 0.9,
    "discount_horizon": 100.0,
    "discount": 0.98, "online_ratio": 0.5,
    "guidance_schedule": ("linear", 0.8, 0.2, 20),
    "deter": 64, "hidden": 32, "classes": 8, "cnn_depth": 8,
    # Image replay stays small; NCRL's learning_starts defaults to None.
    "buffer_size": 64, "batch_size": 8, "learning_starts": 30,
}
FAMILIES += [
    Family((DreamerV3,), None, (("online", "dreamer_v3"),),
           small={"stoch": 4, "batch_length": 6, "imag_horizon": 3, **DREAMER_LOOP_SMALL},
           values=DREAMER_VALUES),
    Family((NCRL,), None, (("online", "ncrl"),),
           small={"batch_length": 6, "imag_horizon": 3, "ac_units": 32,
                  "reward_units": 32, "bc_train_steps": 2, **DREAMER_LOOP_SMALL},
           values=DREAMER_VALUES),
    Family((RSSMPretrain,), None, (("offline", "rssm_pretrain"),),
           small={"stoch": 4, "batch_length": 6, "batch_size": 4},
           values={**DREAMER_VALUES, "size": "size12M"}),
]



CLASSES = [(cls, family.env) for family in FAMILIES for cls in family.classes]
CLASS_FAMILY = {cls: family for family in FAMILIES for cls in family.classes}
ENTRIES = registered_entries()
ENTRY_KEYS = [key for family in FAMILIES for key in family.entries]
FIELDS = [(cls, env, field.name) for cls, env in CLASSES
          for field in dataclasses.fields(cls.params_class)]


# Dataset and expert inputs retain their original leading positional slots.
POSITIONAL_INPUTS = {
    CQL: ("env",),
    CalQL: ("env",),
    FlashSAC: ("env", "eval_env"),
    OfflineSAC: ("env",),
    EDAC: ("env",),
    SUPE: ("env", "opal_checkpoint", "eval_env"),
    DPPO: ("env", "bc_checkpoint", "eval_env"),
    PolicyDistillation: ("env", "teacher_policy", "teacher_obs_keys", "student_obs_keys", "eval_env"),
    A2ABC: ("env", "dataset_path"),
    DiffusionBC: ("env", "dataset_path"),
    ConsistencyDistillBC: ("env", "dataset_path", "bc_checkpoint"),
    DAgger: ("env", "expert", "eval_env"),
    HILP: ("env", "dataset_path"),
    OPAL: ("env", "dataset_path"),
}


@pytest.mark.parametrize("cls", [cls for cls, _ in CLASSES], ids=lambda cls: cls.__name__)
def test_constructor_positionals_are_only_leading_inputs(cls):
    allowed = POSITIONAL_INPUTS.get(cls, ("env", "eval_env"))
    # Forwarding wrappers such as ACFQL reach a concrete signature in the MRO.
    for owner in cls.__mro__:
        if "__init__" not in vars(owner):
            continue
        parameters = tuple(inspect.signature(owner.__init__).parameters.values())[1:]
        positional = tuple(p.name for p in parameters if p.kind in (
            inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ))
        assert positional == allowed[:len(positional)], (cls, owner, positional)
        if not any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in parameters):
            break
    else:
        raise AssertionError(f"No bounded constructor signature for {cls.__name__}")


def test_base_metadata_without_params_is_unchanged():
    from types import SimpleNamespace

    assert BaseAlgorithm.params_class is None
    agent = SimpleNamespace(params_class=BaseAlgorithm.params_class, seed=17, device="cpu")
    assert BaseAlgorithm._checkpoint_metadata(agent) == {"seed": 17, "device": "cpu"}


def field_value(family, field, default, hint):
    return family.values[field] if field in family.values else nondefault(default, hint)


def nondefault(value, hint):
    if value is not None and type(None) in get_args(hint):
        return nondefault(value, next(t for t in get_args(hint) if t is not type(None)))
    if get_origin(hint) is Literal:
        return next(item for item in get_args(hint) if item != value)
    if value is None:
        types = [t for t in get_args(hint) if t is not type(None)]
        hint = types[0]
        if get_origin(hint) is Literal:
            return get_args(hint)[0]
        return 0.1 if hint is float else (32, 32)
    if isinstance(value, bool):
        return not value
    if isinstance(value, int):
        return 16 if value == 32 else value + 1
    if isinstance(value, float):
        return value * 2 if value else 0.01
    raise AssertionError(f"No non-default value for {hint}: {value!r}")


@lru_cache(maxsize=1)
def _dreamer_contract_artifacts():
    import tempfile
    from pathlib import Path
    from _ncrl_online_synthetic import make_pretrain_artifacts

    directory = tempfile.TemporaryDirectory()
    artifacts = make_pretrain_artifacts(Path(directory.name))
    artifacts["temporary_directory"] = directory
    return artifacts


def _loop_operational_inputs(kwargs, loop=None):
    """Small CPU inputs for a loop class; an object the caller supplies owns its own fields.
    ``loop`` adds class-specific small loop inputs."""
    loop_inputs = dict(buffer_size=32, batch_size=4, **(loop or {}))
    run_inputs = dict(buffer_device="cpu", device="cpu", std_log=False)
    common = {}
    if kwargs.get("params") is None:
        common.update(loop_inputs)
    if kwargs.get("run") is None:
        common.update(run_inputs)
    common.update(kwargs)
    return common


def _on_policy_operational_inputs(kwargs):
    """Short CPU rollouts for an on-policy class; an object the caller supplies owns its own
    fields."""
    common = {}
    if kwargs.get("params") is None:
        common.update(ON_POLICY_LOOP_SMALL)
    if kwargs.get("run") is None:
        common.update(device="cpu", std_log=False)
    common.update(kwargs)
    return common


def construct(cls, env, **kwargs):
    if issubclass(cls, DREAMER_CLASSES):
        from unittest.mock import patch
        from _ncrl_online_synthetic import PixelVecEnv, TINY_SIZE
        from rl_garden.algorithms.rssm_pretrain import sequence_dataset_env_spec
        from rl_garden.world_models.rssm import RSSM_SIZES

        artifacts = _dreamer_contract_artifacts()
        plain = {"compute_dtype": "float32"}
        if issubclass(cls, RSSMPretrain):
            with patch.dict(RSSM_SIZES, {name: TINY_SIZE for name in RSSM_SIZES}):
                return cls(sequence_dataset_env_spec(artifacts["dataset_dir"]),
                           dataset_dir=artifacts["dataset_dir"],
                           **{**plain, **_loop_operational_inputs(kwargs)})
        if issubclass(cls, NCRL):
            plain.update(pretrained_world_model=str(artifacts["checkpoint"]),
                         retrieval_db=str(artifacts["retrieval_db"]),
                         episode_frames=10, action_repeat=1)
        else:
            plain["rssm_size"] = TINY_SIZE
        inputs = _loop_operational_inputs(kwargs, loop={"learning_starts": 20})
        return cls(PixelVecEnv(), **{**plain, **inputs})

    if issubclass(cls, SAC_CLASSES):
        instance = env()
        if issubclass(cls, SUPE):
            from rl_garden.networks.opal_vae import OPALVAE
            kwargs.update(opal_checkpoint="", opal_vae=OPALVAE(4, instance.single_action_space, 3, 2,
                          hidden_size=8, prior_hidden_dims=(8, 8), decoder_hidden_dims=(8, 8)))
        return cls(instance, **_loop_operational_inputs(kwargs))

    if issubclass(cls, MODEL_BASED_CLASSES):
        import tempfile
        from pathlib import Path

        if issubclass(cls, TDMPC2):
            return cls(env(), **{"episode_length": 8, "seed_steps": 16,
                                 **_loop_operational_inputs(kwargs)})
        if issubclass(cls, SuperMimic):
            return cls(env(4, extra_keys=True),
                       **_loop_operational_inputs(kwargs, loop={"learning_starts": 16}))
        directory = tempfile.TemporaryDirectory()
        path = Path(directory.name)
        if issubclass(cls, TDMPC2Multitask):
            from test_tdmpc2_multitask_agent import _TASKS, _OBS_DIMS, _ACTION_DIMS, _EPISODE_LENGTHS

            agent = cls(env(), tasks=_TASKS, obs_dims=_OBS_DIMS, action_dims=_ACTION_DIMS,
                        episode_lengths=_EPISODE_LENGTHS, mmap_dir=path / "buffer",
                        **_loop_operational_inputs(kwargs))
        else:
            from test_pwm_smoke import write_converted_world_model

            checkpoint = write_converted_world_model(path / "teacher")
            agent = cls(env(), world_model_checkpoint=str(checkpoint), task_idx=0,
                        mmap_dir=path / "buffer", **_loop_operational_inputs(kwargs))
        agent._contract_directory = directory
        return agent
    if issubclass(cls, ON_POLICY_CLASSES):
        from rl_garden.envs.wrappers import ActionChunkWrapper

        instance = env()
        if issubclass(cls, (DPPO, FlowPPO)):
            # Read only the chunk length the env wrapper needs; the inputs reach the
            # constructor unvalidated, so the rejection tests exercise the constructor.
            chunk_field = "horizon_length" if issubclass(cls, FlowPPO) else "act_steps"
            default = cls.params_class.__dataclass_fields__[chunk_field].default
            steps = kwargs.get(chunk_field, getattr(kwargs.get("params"), chunk_field, default))
            instance = ActionChunkWrapper(instance, act_steps=steps)
        if issubclass(cls, GAIL):
            kwargs["demo_env_id"] = None
        if issubclass(cls, PolicyDistillation):
            kwargs.update(teacher_policy=None, teacher_obs_keys=("privileged",),
                          student_obs_keys=("student_vec",))
        return cls(instance, **_on_policy_operational_inputs(kwargs))
    if issubclass(cls, UniO4OPE):
        kwargs["task"] = "halfcheetah-medium-v2"
    if issubclass(cls, SKILL_CLASSES):
        import tempfile
        from pathlib import Path
        from test_hilp import _write_h5

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.h5"
            _write_h5(path, num_traj=1, length=64)
            return cls(env(), dataset_path=str(path), **_loop_operational_inputs(kwargs))
    if issubclass(cls, DAgger):
        return cls(env(), expert=_ConstantExpert(), demo_buffer_size=64,
                   **_loop_operational_inputs(kwargs))
    if issubclass(cls, CHUNK_BC_CLASSES):
        import tempfile
        from pathlib import Path

        from rl_garden.hyperparameters import params_kwargs
        from test_diffusion_bc_smoke import _write_h5_dataset
        from test_a2a_bc import _write_vision_h5_dataset, _test_encoder_config

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.h5"
            if issubclass(cls, A2ABC):
                _write_vision_h5_dataset(path, num_traj=1, steps_per_traj=64,
                                         state_dim=4, action_dim=2)
                kwargs["encoder_config"] = _test_encoder_config
            else:
                _write_h5_dataset(path, num_traj=1, steps_per_traj=64,
                                  obs_dim=6, action_dim=3)
            if issubclass(cls, ConsistencyDistillBC):
                # The teacher gets the settings it shares with the student; the student's
                # inputs reach its constructor unvalidated, so rejection tests exercise it.
                teacher_fields = ({f.name for f in dataclasses.fields(DiffusionBC.params_class)}
                                  - {f.name for f in dataclasses.fields(OfflineParams)})
                given = kwargs.get("params")
                shared = params_kwargs(
                    given if isinstance(given, cls.params_class) else cls.params_class(),
                    cls.params_class)
                shared.update(kwargs)
                teacher_kwargs = {k: v for k, v in shared.items() if k in teacher_fields}
                teacher = DiffusionBC(env(), str(path), batch_size=4, device="cpu",
                                      std_log=False, **teacher_kwargs)
                kwargs["bc_checkpoint"] = str(teacher.save(Path(directory) / "teacher.pt"))
            return cls(env(), dataset_path=str(path), **_loop_operational_inputs(kwargs))
    if issubclass(cls, LOOP_CLASSES):
        return cls(env(), **_loop_operational_inputs(kwargs))
    common = dict(buffer_size=32, batch_size=4, buffer_device="cpu",
                  device="cpu", std_log=False)
    common.update(kwargs)
    return cls(env(), **common)


@pytest.mark.parametrize("cls,env,field", FIELDS, ids=[f"{c.__name__}-{f}" for c, _, f in FIELDS])
def test_parameter_construction_paths(cls, env, field):
    defaults = cls.params_class()
    hint = get_type_hints(cls.params_class)[field]
    family = CLASS_FAMILY[cls]
    value = field_value(family, field, getattr(defaults, field), hint)
    small = dict(family.small)
    params_fields = {f.name for f in dataclasses.fields(cls.params_class)}
    for mode, other in (("group", "layer"), ("layer", "group")):
        if field.endswith(f"_use_{mode}_norm") and value:
            partner = field.replace(f"_use_{mode}_norm", f"_use_{other}_norm")
            if partner in params_fields:
                small[partner] = False
    if cls is HILP and field in {"p_currgoal", "p_trajgoal", "p_randomgoal"}:
        probabilities = {name: getattr(defaults, name)
                         for name in ("p_currgoal", "p_trajgoal", "p_randomgoal")}
        probabilities[field] = value
        partner = "p_trajgoal" if field == "p_randomgoal" else "p_randomgoal"
        probabilities[partner] = 1.0 - sum(v for k, v in probabilities.items() if k != partner)
        small.update({name: probability for name, probability in probabilities.items()
                      if name != field})
    if cls in BPPO_CLASSES and field in {"use_layer_norm", "use_group_norm"} and value:
        small["use_group_norm" if field == "use_layer_norm" else "use_layer_norm"] = False
    if cls is FAC and field == "offline_sampling":
        # FAC's per-sample thresholds need indexed sampling; the dataset-wide one does not.
        small["fac_threshold"] = "dataset_wide_constant"
    values = {**small, field: value}
    params = cls.params_class(**values)
    if (cls in (RecurrentSAC, TransformerSAC) and field == "nstep") or (cls is ACRLPD and field == "actor_q_agg"):
        message = "uses forward_len" if field == "nstep" else "does not take actor_q_agg"
        for keywords in (values, {"params": params}, {"params": cls.params_class(**small), field: value}):
            with pytest.raises(ValueError, match=message):
                construct(cls, env, **keywords)
        return
    agents = (
        construct(cls, env, **values),
        construct(cls, env, params=params),
        construct(cls, env, params=cls.params_class(**small), **{field: value}),
    )
    for agent in agents:
        assert getattr(agent.params, field) == value
        expected = list(value) if field in {"net_arch", "critic_flow_net_arch", "mlp_dims", "decoder_net_arch", "flow_hidden_dims", "dynamics_hidden_dims", "dynamics_weight_decay", "actor_mlp_dims", "critic_mlp_dims", "cm_mlp_dims", "log_std_init_per_dim", "action_mean_bias_init"} else value
        expected = bound_loop_value(agent, field, expected)
        assert getattr(agent, field) == expected
        metadata = agent._checkpoint_metadata()
        if cls is GAIL and field == "disc_net_arch":
            expected = list(value)
        assert {f.name for f in dataclasses.fields(cls.params_class)} <= metadata.keys()
        if cls in (FAC, _FACRolloutTrainingShell, Off2OnFAC) and field == "bc_pretrain_steps":
            expected = None  # Metadata records the lazily resolved prelude budget.
        if cls is DiffusionBC and field == "ema_start_step" and value is None:
            expected = 20 * max(1, agent._dataset_size // agent.batch_size)
        if (cls is PWM and field in {"actor_units", "critic_units"}) or (cls is SuperMimic and field == "actor_betas"):
            expected = list(expected)
        if cls is NCRL and field == "guidance_schedule":
            expected = list(value)
        assert metadata[field] == expected
    assert getattr(params, field) == value


@pytest.mark.parametrize("cls,env", CLASSES, ids=[c.__name__ for c, _ in CLASSES])
def test_unknown_parameter_rejected(cls, env):
    with pytest.raises(TypeError, match="unknown_parameter"):
        construct(cls, env, unknown_parameter=1)


@pytest.mark.parametrize("key", ENTRY_KEYS, ids=["/".join(k) for k in ENTRY_KEYS])
def test_parameter_fields_reach_builder_and_defaults_are_explicit(key):
    entry = ENTRIES[key]
    params_class = entry.algorithm_cls().params_class
    args_fields = {f.name for f in dataclasses.fields(entry.args_cls)}
    defaults = params_class()
    hints = get_type_hints(params_class)
    for field in dataclasses.fields(params_class):
        assert field.name in args_fields
        args = entry.args_cls()
        default = getattr(args, field.name)
        assert (default == getattr(defaults, field.name)
                or field.name in vars(entry.args_cls).get("__annotations__", {}))
        family = CLASS_FAMILY[entry.algorithm_cls()]
        value = field_value(family, field.name, default, hints[field.name])
        setattr(args, field.name, value)
        if key == ("online", "acrlpd") and field.name == "nstep":
            with pytest.raises(ValueError, match="does not take nstep"):
                capture_builder(*key, entry, args=args)
            continue
        if key == ("offline", "pwm"):
            from unittest.mock import patch
            with patch("rl_garden.training.offline.entrypoints.pwm.pwm_task_layout") as layout:
                layout.return_value.task_idx = 0
                layout.return_value.buffer_size = 32
                layout.return_value.num_eval_steps = 8
                _, _, captured = capture_builder(*key, entry, args=args)
        else:
            _, _, captured = capture_builder(*key, entry, args=args)
        if key == ("online", "sac_flow") and field.name in {
            "actor_use_layer_norm", "actor_log_std_min", "actor_log_std_mode",
        }:
            assert field.name not in captured["kwargs"]
            continue
        expected = (family.builder_net_arch_type(value)
                    if field.name == "net_arch" and value is not None else value)
        if key == ("online", "sac_flow") and field.name == "flow_hidden_dims":
            expected = list(value)
        if key == ("offline", "pwm") and field.name == "buffer_size":
            expected = 32  # the task's episodes decide the capacity, whatever --buffer-size says
        assert captured["kwargs"][field.name] == expected
        if field.name == "net_arch":
            assert type(captured["kwargs"][field.name]) is type(expected)


@pytest.mark.parametrize("key", ENTRY_KEYS, ids=["/".join(k) for k in ENTRY_KEYS])
def test_entrypoint_import_keeps_algorithms_lazy(key):
    module = ENTRIES[key].args_cls.__module__
    code = (f"import {module}; import sys; "
            "assert 'rl_garden.algorithms' not in sys.modules")
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)


@pytest.mark.parametrize("key", [("offline", "awac"), ("off2on", "awac")])
def test_awac_optional_architecture_and_constructor_choices_parse(key):
    import importlib

    registry = importlib.import_module(f"rl_garden.training.{key[0]}.registry").registry
    args = registry.parse_args([key[1], "--net-arch", "None", "--grad-clip-norm", "None",
                                "--kernel-init", "orthogonal_near_zero_output"])
    assert args.net_arch is None
    assert args.grad_clip_norm is None
    assert args.kernel_init == "orthogonal_near_zero_output"
    args = registry.parse_args([key[1], "--net-arch", "32", "64",
                                "--std-parameterization", "uniform"])
    assert args.net_arch == (32, 64)
    assert args.std_parameterization == "uniform"


@pytest.mark.parametrize("key", ENTRY_KEYS, ids=["/".join(k) for k in ENTRY_KEYS])
def test_args_as_params_does_not_override_operational_keywords(key):
    entry = ENTRIES[key]
    params = entry.args_cls()
    params.buffer_size = 1000
    params.buffer_device = "cuda"
    family = next(family for family in FAMILIES if key in family.entries)
    for name, value in family.small.items():
        setattr(params, name, value)
    if hasattr(params, "net_arch"):
        params.net_arch = (32, 32)
    env = family.env
    explicit, given = {}, {}
    if issubclass(entry.algorithm_cls(), ON_POLICY_CLASSES):
        # num_steps is a Params field of these classes: the object and the keyword disagree.
        given["num_steps"], explicit["num_steps"] = 12, 4
    elif issubclass(entry.algorithm_cls(), LOOP_CLASSES):
        # buffer_size is a Params field of these classes: the object and the keyword disagree.
        given["buffer_size"], explicit["buffer_size"] = 1000, 32
    for name, value in given.items():
        setattr(params, name, value)
    agent = construct(entry.algorithm_cls(), env, params=params, **explicit)
    # The caller's object keeps its value.
    assert all(getattr(params, name) == value for name, value in given.items())
    if entry.algorithm_cls() is RSSMPretrain:
        assert agent.buffer_size == agent.replay_buffer.num_steps
        assert str(agent.buffer_device) == "cpu"
    elif entry.algorithm_cls() in ON_POLICY_CLASSES:
        assert agent.num_steps == 4
    else:
        assert agent.buffer_size == (1 if entry.algorithm_cls() in (*CHUNK_BC_CLASSES, *SKILL_CLASSES) else 32)
        assert str(agent.buffer_device) == "cpu"
    assert agent.device.type == "cpu"
    assert type(agent.params) is entry.algorithm_cls().params_class
    if hasattr(params, "net_arch"):
        assert tuple(agent.params.net_arch) == (32, 32)


@pytest.mark.parametrize("key", [("online", "sac"), ("online", "td3"), ("online", "flash_sac"),
                                 ("online", "supermimic"),
                                 ("off2on", "iql"), ("off2on", "spot"), ("off2on", "calql"),
                                 ("off2on", "wsrl"), ("offline", "wsrl"),
                                 *(("off2on", name) for name in ("fql", "fac", "fino", "floq",
                                                                 "value_flows", "acfql"))],
                         ids="/".join)
def test_args_as_params_carries_loop_hyperparameters_and_no_run_settings(key):
    entry = ENTRIES[key]
    cls = entry.algorithm_cls()
    family = next(family for family in FAMILIES if key in family.entries)
    params = entry.args_cls()
    for name, value in family.small.items():
        setattr(params, name, value)
    params.gamma = 0.91
    params.learning_starts = 7
    params.log_freq = 3
    params.seed = 5
    agent = construct(cls, family.env, params=params)
    assert (agent.gamma, agent.learning_starts) == (0.91, 7)
    assert (agent.buffer_size, agent.batch_size) == (32, 4)
    run_defaults = cls.run_class()
    assert (agent.log_freq, agent.seed) == (run_defaults.log_freq, run_defaults.seed)
    assert type(agent.params) is cls.params_class


@pytest.mark.parametrize("cls,env", CLASSES, ids=[c.__name__ for c, _ in CLASSES])
def test_params_of_another_class_rejected(cls, env):
    @dataclasses.dataclass
    class Unrelated:
        tau: float = 0.5

    with pytest.raises(TypeError, match="params must be a"):
        construct(cls, env, params=Unrelated())


@pytest.mark.parametrize("cls,env", [(c, e) for c, e in CLASSES if c is not IDQL and c not in (*BC_CLASSES, *SKILL_CLASSES, *IMAGE_ONLINE_CLASSES, *BPPO_CLASSES, *ON_POLICY_CLASSES, *MODEL_BASED_CLASSES, *SAC_CLASSES, *DREAMER_CLASSES, *CQL_CLASSES, FlashSAC, OfflineSAC, EDAC)],
                         ids=[c.__name__ for c, _ in CLASSES if c is not IDQL and c not in (*BC_CLASSES, *SKILL_CLASSES, *IMAGE_ONLINE_CLASSES, *BPPO_CLASSES, *ON_POLICY_CLASSES, *MODEL_BASED_CLASSES, *SAC_CLASSES, *DREAMER_CLASSES, *CQL_CLASSES, FlashSAC, OfflineSAC, EDAC)])
@pytest.mark.parametrize("field,value,message", [
    ("tau", 0.0, "tau must be in (0, 1], got 0.0."),
    ("grad_clip_norm", 0.0, "grad_clip_norm must be positive or None, got 0.0."),
])
def test_parameter_validation_stays_at_construction(cls, env, field, value, message):
    params = cls.params_class(**{**CLASS_FAMILY[cls].small, field: value})
    with pytest.raises(ValueError) as error:
        construct(cls, env, params=params)
    assert str(error.value) == message


@pytest.mark.parametrize("cls", [SPOT, _SPOTRolloutTrainingShell, Off2OnSPOT])
def test_spot_metadata_reads_live_values_without_mutating_params(cls):
    agent = construct(cls, _state_env, **SPOT_SMALL)
    snapshot = dataclasses.asdict(agent.params)
    agent.lambd = 0.37
    assert agent._checkpoint_metadata()["lambd"] == 0.37
    if cls is not SPOT:
        agent.switch_to_online_mode()
        agent.max_online_updates = 7
        agent.lambd_cool = True
        agent._global_update += 3
        assert agent.gamma == agent.online_discount
        assert agent._checkpoint_metadata()["gamma"] == agent.gamma
        assert agent._current_lambd() < agent.lambd
        if cls is Off2OnSPOT:
            state = agent._extra_checkpoint_state()
            assert state["spot_gamma"] == agent.gamma
            assert state["spot_max_online_updates"] == 7
    assert dataclasses.asdict(agent.params) == snapshot


def test_td3bc_parameter_subclasses_state_their_defaults():
    from rl_garden.hyperparameters.loop import OffPolicyParams
    from rl_garden.hyperparameters.rebrac import ReBRACParams
    from rl_garden.hyperparameters.spot import Off2OnSPOTParams, SPOTCoreParams
    from rl_garden.hyperparameters.td3_bc import TD3BCParams, TD3CoreParams

    for child, parent in ((TD3BCParams, TD3CoreParams),
                          (ReBRACParams, TD3CoreParams), (SPOTCoreParams, TD3CoreParams),
                          (SPOTParams, SPOTCoreParams), (Off2OnSPOTParams, SPOTCoreParams),
                          (TD3BCParams, OfflineParams), (ReBRACParams, OfflineParams),
                          (SPOTParams, OfflineParams), (Off2OnSPOTParams, OffPolicyParams)):
        assert issubclass(child, parent)
        for field in dataclasses.fields(parent):
            if getattr(child(), field.name) != getattr(parent(), field.name):
                assert field.name in child.__annotations__


@pytest.mark.parametrize("cls", [ReBRAC, SPOT, _SPOTRolloutTrainingShell, Off2OnSPOT])
def test_td3bc_only_alpha_is_absent_from_other_family_members(cls):
    assert "alpha" not in {field.name for field in dataclasses.fields(cls.params_class)}
    with pytest.raises(TypeError, match="unexpected keyword argument.*alpha"):
        cls(None, alpha=2.5)
    agent = construct(cls, _state_env, **CLASS_FAMILY[cls].small)
    assert not hasattr(agent, "alpha")
    assert "alpha" not in agent._checkpoint_metadata()


@pytest.mark.parametrize("key", [("offline", "rebrac"), ("offline", "spot"),
                                 ("off2on", "spot")])
def test_unused_alpha_is_absent_from_args_and_builder(key):
    import importlib

    entry = ENTRIES[key]
    assert "alpha" not in {field.name for field in dataclasses.fields(entry.args_cls)}
    _, _, captured = capture_builder(*key, entry)
    assert "alpha" not in captured["kwargs"]
    registry = importlib.import_module(f"rl_garden.training.{key[0]}.registry").registry
    with pytest.raises(SystemExit):
        registry.parse_args([key[1], "--alpha", "2.5"])


@pytest.mark.parametrize("key", [("offline", "td3_bc"), ("offline", "rebrac"),
                                 ("offline", "spot"), ("off2on", "spot")])
def test_td3bc_family_optional_architecture_and_initializer_parse(key):
    import importlib

    registry = importlib.import_module(f"rl_garden.training.{key[0]}.registry").registry
    args = registry.parse_args([key[1], "--net-arch", "None", "--grad-clip-norm", "None",
                                "--kernel-init", "orthogonal_near_zero_output"])
    assert args.net_arch is None
    assert args.grad_clip_norm is None
    assert args.kernel_init == "orthogonal_near_zero_output"
    args = registry.parse_args([key[1], "--net-arch", "32", "64"])
    assert args.net_arch == (32, 64)


@pytest.mark.parametrize("key", ENTRY_KEYS, ids=["/".join(k) for k in ENTRY_KEYS])
@pytest.mark.parametrize("flags,code", [(["--help"], 0),
                                       (["--definitely-not-a-flag", "1"], 2)])
def test_entry_help_and_unknown_flag_exit_codes(key, flags, code, capsys):
    registry = importlib.import_module(f"rl_garden.training.{key[0]}.registry").registry
    with pytest.raises(SystemExit) as error:
        registry.parse_args([key[1], *flags])
    assert error.value.code == code
    output = capsys.readouterr()
    assert output.out or output.err


@pytest.mark.parametrize("phase", ["online", "offline", "off2on"])
def test_registry_unknown_flag_exits_two(phase, capsys):
    registry = importlib.import_module(f"rl_garden.training.{phase}.registry").registry
    registry.discover()
    name = next(iter(registry.entries()))
    with pytest.raises(SystemExit) as error:
        registry.parse_args([name, "--definitely-not-a-flag", "1"])
    assert error.value.code == 2
    output = capsys.readouterr()
    assert output.out or output.err


@pytest.mark.parametrize("key", [("offline", "iql"), ("off2on", "iql")])
@pytest.mark.parametrize("field", ["net_arch"])
def test_iql_net_arch_flag_parses_widths_and_none(key, field):
    registry = importlib.import_module(f"rl_garden.training.{key[0]}.registry").registry
    flag = "--" + field.replace("_", "-")
    args = registry.parse_args([key[1], flag, "32", "64"])
    assert getattr(args, field) == (32, 64)
    args = registry.parse_args([key[1], flag, "None"])
    assert getattr(args, field) is None


@pytest.mark.parametrize("cls", [IQL, _IQLRolloutTrainingShell, Off2OnIQL])
def test_iql_metadata_reads_live_values_without_mutating_params(cls):
    agent = construct(cls, _state_env, net_arch=(32, 32))
    snapshot = dataclasses.asdict(agent.params)
    agent.temperature = 1.7
    agent.expectile = 0.6
    if cls is not IQL:
        agent.switch_to_online_mode(online_replay_mode="mixed", offline_data_ratio=0.5)
        state = agent._extra_checkpoint_state()
        agent._load_extra_checkpoint_state(state)
    assert agent._checkpoint_metadata()["temperature"] == 1.7
    assert agent._checkpoint_metadata()["expectile"] == 0.6
    assert dataclasses.asdict(agent.params) == snapshot


@pytest.mark.parametrize("cls", [IQL, _IQLRolloutTrainingShell, Off2OnIQL])
@pytest.mark.parametrize("overrides,message", [
    ({"expectile": 1.0}, "expectile must be in (0, 1), got 1.0."),
    ({"temperature": 0.0}, "temperature must be positive, got 0.0."),
    ({"adv_clip_max": 0.0}, "adv_clip_max must be positive, got 0.0."),
    ({"actor_lr_schedule": "warmup_cosine"},
     "warmup_cosine requires a positive decay step count for the actor "
     "schedule; set actor_lr_decay_steps (or lr_decay_steps, which the "
     "actor schedule falls back to), got 0."),
])
def test_iql_parameter_validation(cls, overrides, message):
    with pytest.raises(ValueError) as error:
        construct(cls, _state_env, params=cls.params_class(**overrides))
    assert str(error.value) == message


@pytest.mark.parametrize("key", [("offline", "iql"), ("off2on", "iql")])
@pytest.mark.parametrize("field", ["actor_hidden_dims", "critic_hidden_dims", "value_hidden_dims"])
def test_iql_deprecated_architecture_flags_rejected(key, field):
    registry = importlib.import_module(f"rl_garden.training.{key[0]}.registry").registry
    assert field not in {f.name for f in dataclasses.fields(ENTRIES[key].args_cls)}
    with pytest.raises(SystemExit) as error:
        registry.parse_args([key[1], "--" + field.replace("_", "-"), "32", "64"])
    assert error.value.code == 2


@pytest.mark.parametrize("cls", [IQL, _IQLRolloutTrainingShell, Off2OnIQL])
@pytest.mark.parametrize("net_arch", [None, (32, 32)])
def test_iql_deprecated_architecture_keywords_keep_resolution_and_precedence(cls, net_arch):
    aliases = {"actor_hidden_dims": (16, 16), "critic_hidden_dims": (24, 24),
               "value_hidden_dims": (32, 32)}
    with pytest.warns(DeprecationWarning, match="actor_hidden_dims"):
        agent = construct(cls, _state_env, net_arch=net_arch, **aliases)
    expected = ({"pi": [16, 16], "qf": [24, 24], "vf": [32, 32]}
                if net_arch is None else [32, 32])
    assert agent.net_arch == expected
    for field in aliases:
        assert field not in {f.name for f in dataclasses.fields(cls.params_class)}
        assert not hasattr(agent, field)
        assert field not in agent._checkpoint_metadata()


@pytest.mark.parametrize("key", [("offline", "iql"), ("off2on", "iql")])
def test_iql_leaf_overrides_only_defaults_and_uses_supported_initializer_type(key):
    from rl_garden.hyperparameters.iql import IQLCoreParams
    from rl_garden.networks.mlp import KernelInit

    # IQL's own fields; the loop fields an off2on leaf re-declares are pinned by
    # tests/test_args_default_shadowing.py's leaf-default table.
    assert get_type_hints(IQLCoreParams)["kernel_init"] == KernelInit | None
    assert get_type_hints(ENTRIES[key].algorithm_cls().params_class)["kernel_init"] == KernelInit | None
    leaf = ENTRIES[key].args_cls
    fields = {f.name for f in dataclasses.fields(IQLCoreParams)}
    declared = fields & leaf.__annotations__.keys()
    assert declared == {"n_critics", "critic_subsample_size", "actor_use_layer_norm",
                        "critic_use_layer_norm"}
    assert all(getattr(leaf(), name) != getattr(IQLCoreParams(), name) for name in declared)
    assert get_type_hints(leaf)["critic_subsample_size"] == get_type_hints(IQLCoreParams)["critic_subsample_size"]


@pytest.mark.parametrize("cls", [FQL, Off2OnFQL, FloQ, Off2OnFloQ, FINO, Off2OnFINO,
                                 FAC, Off2OnFAC, ValueFlows, Off2OnValueFlows, ACFQL])
def test_fql_family_params_exclude_ineffective_compatibility_keywords(cls):
    fields = {field.name for field in dataclasses.fields(cls.params_class)}
    assert "actor_use_group_norm" not in fields
    if cls in (FAC, Off2OnFAC):
        assert "alpha" not in fields
    if cls in (ValueFlows, Off2OnValueFlows):
        assert not fields & {"critic_use_group_norm", "num_groups", "critic_dropout_rate"}
    agent = construct(cls, _state_env, **CLASS_FAMILY[cls].small)
    assert agent.actor_use_group_norm is False
    assert agent._checkpoint_metadata()["alpha"] == agent.alpha


@pytest.mark.parametrize("cls", [FINO, Off2OnFINO, FAC, Off2OnFAC,
                                 ValueFlows, Off2OnValueFlows, FQL, Off2OnFQL])
def test_fql_family_metadata_reads_live_values(cls):
    agent = construct(cls, _state_env, **CLASS_FAMILY[cls].small)
    snapshot = dataclasses.asdict(agent.params)
    if cls in (FINO, Off2OnFINO):
        assert agent.params.num_samples is None
        agent.policy.beta = 2.5
        assert agent._checkpoint_metadata()["beta"] == 2.5
        assert isinstance(agent.num_samples, int)
    elif cls in (FAC, Off2OnFAC):
        agent.fac_lambda = 0.37
        assert agent._checkpoint_metadata()["fac_lambda"] == 0.37
        if cls is Off2OnFAC:
            agent.switch_to_online_mode()
            assert agent._online_finetuning
            agent._load_extra_checkpoint_state(agent._extra_checkpoint_state())
    elif cls in (ValueFlows, Off2OnValueFlows):
        if cls is Off2OnValueFlows:
            agent.switch_to_online_mode()
            assert agent.policy_extraction == "rpg"
        assert agent._checkpoint_metadata()["policy_extraction"] == agent.policy_extraction
    else:
        agent.reference_compatible = True
        assert agent._checkpoint_metadata()["reference_compatible"] is True
    assert dataclasses.asdict(agent.params) == snapshot


@pytest.mark.parametrize("key", [(phase, name) for phase in ("offline", "off2on")
                                  for name in ("fql", "floq", "fino", "fac", "value_flows", "acfql")
                                  if (phase, name) in ENTRIES])
def test_fql_family_optional_architecture_and_initializer_flags_parse(key):
    registry = importlib.import_module(f"rl_garden.training.{key[0]}.registry").registry
    args = registry.parse_args([key[1], "--net-arch", "32", "64",
                                "--kernel-init", "orthogonal_near_zero_output"])
    assert args.net_arch == (32, 64)
    assert args.kernel_init == "orthogonal_near_zero_output"
    args = registry.parse_args([key[1], "--net-arch", "None", "--grad-clip-norm", "None"])
    assert args.net_arch is None
    assert args.grad_clip_norm is None
    if key[1] == "floq":
        args = registry.parse_args([key[1], "--critic-flow-net-arch", "32", "64"])
        assert args.critic_flow_net_arch == (32, 64)
        assert registry.parse_args([key[1], "--critic-flow-net-arch", "None"]).critic_flow_net_arch is None


def test_fql_parameter_hierarchy_keeps_omitted_fields_out_of_children():
    from rl_garden.hyperparameters import fql
    from rl_garden.hyperparameters.fql import FQLParams
    from rl_garden.hyperparameters.loop import OffPolicyParams

    cores = [getattr(fql, f"{name}CoreParams") for name in ("FQLReference", "FloQ", "FINO", "FAC", "ValueFlows")]
    schemas = [getattr(fql, name) for name in (
        "FQLReferenceParams", "Off2OnFQLParams", "FloQParams", "Off2OnFloQParams", "FINOParams",
        "Off2OnFINOParams", "FACParams", "Off2OnFACParams", "ValueFlowsParams", "Off2OnValueFlowsParams",
        "ACFQLParams")]
    for child in (fql.FQLCriticParams, fql.FQLDistillationParams, *cores, *schemas):
        assert issubclass(child, FQLParams)
        for parent in child.__bases__:
            for field in dataclasses.fields(parent):
                if getattr(child(), field.name) != getattr(parent(), field.name):
                    assert field.name in child.__annotations__
    # Each concrete schema has exactly one loop base; the cores have none.
    for schema in schemas:
        assert issubclass(schema, OfflineParams) != issubclass(schema, OffPolicyParams)
    for core in cores:
        assert not issubclass(core, (OfflineParams, OffPolicyParams))
    for schema in (fql.FQLParams, fql.FACCoreParams, fql.FACParams, fql.Off2OnFACParams):
        assert "alpha" not in {field.name for field in dataclasses.fields(schema)}
    for schema in (fql.FloQParams, fql.Off2OnFloQParams):
        assert "reference_compatible" not in {field.name for field in dataclasses.fields(schema)}


@pytest.mark.parametrize("name", ["qam", "qgf", "bcq", "plas", "idql"])
def test_independent_offline_architecture_flags_parse(name):
    registry = importlib.import_module("rl_garden.training.offline.registry").registry
    if name == "idql":
        args = registry.parse_args([name, "--critic-hidden-dims", "16", "32",
                                    "--value-hidden-dims", "24", "32",
                                    "--critic-subsample-size", "None"])
        assert args.critic_hidden_dims == (16, 32)
        assert args.value_hidden_dims == (24, 32)
        assert args.critic_subsample_size is None
    else:
        args = registry.parse_args([name, "--net-arch", "None",
                                    "--kernel-init", "orthogonal_near_zero_output"])
        assert args.net_arch is None
        assert args.kernel_init == "orthogonal_near_zero_output"
        assert registry.parse_args([name, "--net-arch", "16", "32"]).net_arch == (16, 32)
    if name in ("qam", "qgf"):
        assert registry.parse_args([name, "--activation-fn", "mish"]).activation_fn == "mish"


@pytest.mark.parametrize("cls", [QAM, QGF, BCQ, PLAS, IDQL])
def test_independent_offline_metadata_reads_live_values(cls):
    agent = construct(cls, _state_env, **CLASS_FAMILY[cls].small)
    snapshot = dataclasses.asdict(agent.params)
    agent.actor_lr = 0.00017
    assert agent._checkpoint_metadata()["actor_lr"] == 0.00017
    assert dataclasses.asdict(agent.params) == snapshot
    assert "horizon_length" not in snapshot
    if cls is BCQ:
        assert agent._checkpoint_metadata()["num_target_candidates"] == 10
        assert "num_target_candidates" not in snapshot


HEAD_OFFLINE_LOOP_DEFAULTS = {"buffer_size": 1_000_000, "batch_size": 256, "gamma": 0.99,
                              "offline_sampling": "with_replace"}
HEAD_OFFLINE_RUN_DEFAULTS = {"seed": 1, "device": "auto", "buffer_device": "cuda", "std_log": True,
                             "log_freq": 1_000, "eval_freq": 0, "num_eval_steps": 50,
                             "num_eval_episodes": 100, "checkpoint_dir": None, "checkpoint_freq": 0,
                             "save_replay_buffer": False, "save_final_checkpoint": True}


@pytest.mark.parametrize("cls", INDEPENDENT_OFFLINE_CLASSES, ids=lambda cls: cls.__name__)
def test_independent_offline_classes_take_loop_and_run_inputs_from_their_schemas(cls):
    from rl_garden.hyperparameters.loop import OfflineRun

    loop_names = {f.name for f in dataclasses.fields(OfflineParams)}
    run_names = {f.name for f in dataclasses.fields(OfflineRun)}
    assert issubclass(cls.params_class, OfflineParams) and cls.run_class is OfflineRun
    assert not {f.name for f in dataclasses.fields(cls.params_class)} & run_names
    assert not inspect.signature(cls).parameters.keys() & (loop_names | run_names)
    assert {name: getattr(cls.params_class(), name) for name in loop_names} == HEAD_OFFLINE_LOOP_DEFAULTS
    assert {name: getattr(OfflineRun(), name) for name in run_names} == HEAD_OFFLINE_RUN_DEFAULTS
    family = CLASS_FAMILY[cls]
    agent = construct(cls, family.env, **family.small)
    for name, value in {**HEAD_OFFLINE_LOOP_DEFAULTS, **HEAD_OFFLINE_RUN_DEFAULTS}.items():
        if name not in {"buffer_size", "batch_size", "device", "buffer_device", "std_log"}:
            assert getattr(agent, name) == value
    # The evaluation episode count was not a constructor input before the run schema.
    assert construct(cls, family.env, **family.small, num_eval_episodes=4).num_eval_episodes == 4


@pytest.mark.parametrize("core", ["QAMCore", "QGFCore", "BCQCore", "PLASCore"])
def test_independent_offline_cores_resolve_no_inputs(core):
    module = importlib.import_module(f"rl_garden.algorithms.{core[:-4].lower()}")
    mixin = getattr(module, core)
    assert "__init__" not in vars(mixin)
    assert not hasattr(mixin, "params_class") and not hasattr(mixin, "run_class")


@pytest.mark.parametrize("cls", [QAM, QGF])
@pytest.mark.parametrize("style", ["keyword", "params"])
def test_chunked_offline_classes_keep_the_horizon_plain_and_read_the_live_discount(cls, style):
    family = CLASS_FAMILY[cls]
    assert "horizon_length" not in {f.name for f in dataclasses.fields(cls.params_class)}
    assert "horizon_length" in inspect.signature(cls).parameters
    given = ({"gamma": 0.9} if style == "keyword"
             else {"params": cls.params_class(**{**family.small, "gamma": 0.9})})
    agent = construct(cls, family.env, **({} if style == "params" else family.small),
                      horizon_length=2, **given)
    assert (agent.horizon_length, agent.gamma, agent.replay_buffer.gamma) == (2, 0.9, 0.9)
    assert agent._checkpoint_metadata()["horizon_length"] == 2
    assert "horizon_length" not in dataclasses.asdict(agent.params)


@pytest.mark.parametrize("name", ["qam", "qgf", "bcq", "plas", "idql"])
def test_independent_offline_builders_force_checkpointing_off_and_gate_evaluation_on_the_environment(name):
    from unittest.mock import patch

    from gymnasium import spaces

    from rl_garden.algorithms.offline import OfflineEnvSpec

    entry = ENTRIES["offline", name]
    env_spec = OfflineEnvSpec(spaces.Box(-1.0, 1.0, (4,)), spaces.Box(-1.0, 1.0, (2,)))
    for eval_env, expected_eval_freq in ((None, 0), (object(), 9)):
        args = entry.args_cls()
        args.checkpoint_dir, args.checkpoint_freq = "elsewhere", 5
        args.save_final_checkpoint, args.eval_freq, args.num_eval_episodes = True, 9, 7
        captured = {}
        with patch("rl_garden.training.inspection.construct_agent",
                   lambda target, **kwargs: captured.update(kwargs)):
            entry.build_agent(args, env_spec, None, eval_env)
        assert (captured["checkpoint_dir"], captured["checkpoint_freq"],
                captured["save_final_checkpoint"]) == (None, 0, False)
        assert captured["eval_freq"] == expected_eval_freq
        assert captured["eval_env"] is eval_env
        assert captured["num_eval_episodes"] == 7


@pytest.mark.parametrize("cls", BC_CLASSES)
def test_bc_metadata_stays_live(cls):
    family = CLASS_FAMILY[cls]
    agent = construct(cls, family.env, **family.small)
    snapshot = dataclasses.asdict(agent.params)
    field = "cm_lr" if cls is ConsistencyDistillBC else "actor_lr"
    setattr(agent, field, 0.00017)
    assert agent._checkpoint_metadata()[field] == 0.00017
    assert dataclasses.asdict(agent.params) == snapshot


@pytest.mark.parametrize("cls", BC_CLASSES)
def test_bc_clip_validation_is_unchanged(cls):
    family = CLASS_FAMILY[cls]
    field = "cm_grad_clip_norm" if cls is ConsistencyDistillBC else "grad_clip_norm"
    with pytest.raises(ValueError, match=f"{field} must be positive or None, got 0.0."):
        construct(cls, family.env, **{**family.small, field: 0.0})


BC_NEW_FLAGS = [
    ((phase, name), field)
    for phase, name, fields in (
        ("offline", "bc", ("net_arch",)),
        ("online", "dagger", (
            "actor_dropout_rate", "actor_use_group_norm", "actor_use_layer_norm",
            "backbone_type", "grad_clip_norm", "kernel_init", "lr_decay_steps",
            "lr_min_ratio", "lr_schedule", "lr_warmup_steps", "num_groups",
            "std_parameterization", "use_adamw")),
        ("offline", "diffusion_bc", ("mlp_dims",)),
        ("offline", "consistency_distill_bc", ("mlp_dims",)),
        ("offline", "a2a_bc", (
            "cnn_activation_fn", "decoder_activation_fn", "decoder_kernel_init",
            "flow_activation_fn", "flow_kernel_init", "flow_use_layer_norm")),
    )
    for field in fields
]


ON_POLICY_NEW_FLAGS = [
    (("online", name), field)
    for name, fields in (
        ("ppo", ("net_arch",)),
        ("recurrent_ppo", ("net_arch",)),
        ("transformer_ppo", ("net_arch",)),
        ("gail", ("net_arch", "disc_use_adamw")),
        ("dppo", ("actor_mlp_dims", "critic_mlp_dims")),
        ("flow_ppo", ("actor_mlp_dims", "critic_mlp_dims")),
        ("diffusion_cm_distill_online", ("actor_mlp_dims", "critic_mlp_dims")),
        ("policy_distillation", ("use_adamw", "actor_use_layer_norm", "actor_use_group_norm",
                                 "num_groups", "actor_dropout_rate", "kernel_init",
                                 "backbone_type", "std_parameterization")),
    )
    for field in fields
]


@pytest.mark.parametrize("key,field", BC_NEW_FLAGS + ON_POLICY_NEW_FLAGS)
def test_imitation_and_on_policy_params_flags_parse(key, field):
    entry = ENTRIES[key]
    params_class = entry.algorithm_cls().params_class
    hint = get_type_hints(params_class)[field]
    family = CLASS_FAMILY[entry.algorithm_cls()]
    value = field_value(family, field, getattr(params_class(), field), hint)
    flag = "--" + field.replace("_", "-")
    if isinstance(value, bool):
        flags = [flag if value else "--no-" + field.replace("_", "-")]
    else:
        flags = [flag, *(str(v) for v in value)] if isinstance(value, tuple) else [flag, str(value)]
    registry = importlib.import_module(f"rl_garden.training.{key[0]}.registry").registry
    assert getattr(registry.parse_args([key[1], *flags]), field) == value
    if type(None) in get_args(hint):
        assert getattr(registry.parse_args([key[1], flag, "None"]), field) is None




@pytest.mark.parametrize("cls", (*IMAGE_ONLINE_CLASSES, *BPPO_CLASSES))
def test_ddpg_params_gradient_clip_validation(cls):
    with pytest.raises(ValueError, match="grad_clip_norm must be positive or None, got 0.0."):
        construct(cls, CLASS_FAMILY[cls].env, **CLASS_FAMILY[cls].small, grad_clip_norm=0.0)


@pytest.mark.parametrize("key", [("online", "drqv2"), ("online", "td3")])
def test_ddpg_lr_schedule_flags_parse(key):
    registry = importlib.import_module(f"rl_garden.training.{key[0]}.registry").registry
    args = registry.parse_args([key[1], "--lr-schedule", "warmup_cosine",
                                "--lr-warmup-steps", "2", "--lr-decay-steps", "20",
                                "--lr-min-ratio", "0.1"])
    assert (args.lr_schedule, args.lr_warmup_steps, args.lr_decay_steps, args.lr_min_ratio) == (
        "warmup_cosine", 2, 20, 0.1)


@pytest.mark.parametrize("cls,env", [(HILP, _skill_env), (OPAL, _skill_env),
                                    (DDPG, DummyDictVecEnv), (TD3, DummyDictVecEnv)])
def test_skill_and_ddpg_metadata_uses_live_values(cls, env):
    agent = construct(cls, env, **CLASS_FAMILY[cls].small)
    snapshot = dataclasses.asdict(agent.params)
    field = "lr" if cls in SKILL_CLASSES else "policy_lr"
    setattr(agent, field, 0.002)
    assert agent._checkpoint_metadata()[field] == 0.002
    assert dataclasses.asdict(agent.params) == snapshot


def test_td3_params_inherit_ddpg_settings():
    from rl_garden.hyperparameters.ddpg import DDPGParams
    from rl_garden.hyperparameters.td3 import TD3Params

    assert issubclass(TD3Params, DDPGParams)
    assert set(TD3Params.__annotations__) == {"policy_freq", "target_noise_std", "target_noise_clip"}
    assert all(getattr(TD3Params(), f.name) == getattr(DDPGParams(), f.name)
               for f in dataclasses.fields(DDPGParams))




def test_bppo_params_follow_the_shared_critic_hierarchy():
    from rl_garden.hyperparameters.bppo import BPPOCriticParams, BPPOParams
    from rl_garden.hyperparameters.unio4 import UniO4Params
    from rl_garden.hyperparameters.unio4_ope import UniO4OPEParams

    assert issubclass(BPPOParams, BPPOCriticParams)
    assert issubclass(UniO4Params, BPPOCriticParams)
    assert issubclass(UniO4OPEParams, UniO4Params)
    for params in (BPPOParams, UniO4Params):
        assert not set(params.__annotations__) & set(BPPOCriticParams.__annotations__)


@pytest.mark.parametrize("name", ["bppo", "unio4", "unio4_ope"])
def test_bppo_actor_flags_parse(name):
    registry = importlib.import_module("rl_garden.training.offline.registry").registry
    args = registry.parse_args([name, "--use-layer-norm", "--use-group-norm",
                                "--dropout-rate", "0.2",
                                "--kernel-init", "orthogonal_near_zero_output"])
    assert args.use_layer_norm is True and args.use_group_norm is True
    assert args.dropout_rate == 0.2
    assert args.kernel_init == "orthogonal_near_zero_output"
    assert registry.parse_args([name, "--dropout-rate", "None"]).dropout_rate is None


@pytest.mark.parametrize("cls", ON_POLICY_CLASSES)
def test_on_policy_metadata_reads_live_values(cls):
    family = CLASS_FAMILY[cls]
    agent = construct(cls, family.env, **family.small)
    snapshot = dataclasses.asdict(agent.params)
    name = "learning_rate" if issubclass(cls, PPO) else "actor_lr"
    setattr(agent, name, 0.00017)
    assert agent._checkpoint_metadata()[name] == 0.00017
    assert dataclasses.asdict(agent.params) == snapshot


@pytest.mark.parametrize("key", [("online", name) for name in (
    "ppo", "recurrent_ppo", "transformer_ppo", "gail", "dppo", "flow_ppo",
    "diffusion_cm_distill_online", "policy_distillation")])
def test_on_policy_optional_architecture_and_initializer_flags_parse(key):
    registry = importlib.import_module("rl_garden.training.online.registry").registry
    field = "actor_mlp_dims" if key[1] in ("dppo", "flow_ppo", "diffusion_cm_distill_online") else "net_arch"
    flag = "--" + field.replace("_", "-")
    args = registry.parse_args([key[1], flag, "32", "32", "32",
                                "--kernel-init", "orthogonal_near_zero_output"])
    assert getattr(args, field) == (32, 32, 32)
    assert args.kernel_init == "orthogonal_near_zero_output"
    assert getattr(registry.parse_args([key[1], flag, "None"]), field) is None


@pytest.mark.parametrize("cls", MODEL_BASED_CLASSES)
def test_model_based_metadata_uses_live_values(cls):
    family = CLASS_FAMILY[cls]
    agent = construct(cls, family.env, **family.small)
    snapshot = dataclasses.asdict(agent.params)
    agent.horizon = 7
    assert agent._checkpoint_metadata()["horizon"] == 7
    assert dataclasses.asdict(agent.params) == snapshot


@pytest.mark.parametrize("cls", SAC_CLASSES)
def test_sac_metadata_collisions_and_live_values(cls):
    family = CLASS_FAMILY[cls]
    agent = construct(cls, family.env, **family.small)
    snapshot = dataclasses.asdict(agent.params)
    assert agent.alpha_lr == agent.q_lr
    metadata = agent._checkpoint_metadata()
    assert metadata["ent_coef"] == agent.ent_coef_init
    assert metadata["target_entropy"] == agent.target_entropy_arg
    assert metadata["target_entropy_value"] == agent.target_entropy
    agent.policy_lr = 0.0007
    agent.utd = 0.25
    assert agent._checkpoint_metadata()["policy_lr"] == 0.0007
    assert agent._checkpoint_metadata()["utd"] == 0.25
    assert dataclasses.asdict(agent.params) == snapshot


@pytest.mark.parametrize("cls", (RLPD, RLPDHybrid, ExPLORe, SUPE, ACRLPD))
def test_sac_child_defaults_do_not_replace_caller_overrides(cls):
    family = CLASS_FAMILY[cls]
    values = {**family.small, "n_critics": 4, "critic_subsample_size": 1,
              "critic_use_layer_norm": False, "backup_entropy": True}
    for kwargs in (values, {"params": cls.params_class(**values)}):
        agent = construct(cls, family.env, **kwargs)
        for name in ("n_critics", "critic_subsample_size", "critic_use_layer_norm", "backup_entropy"):
            assert getattr(agent, name) == values[name]
            assert getattr(agent.params, name) == values[name]


SAC_NEW_FLAGS = [
    ('acrlpd', 'net_arch', ['--net-arch', '24', '24', '24'], (24, 24, 24)),
    ('acrlpd', 'net_arch', ['--net-arch', 'None'], None),
    ('acrlpd', 'policy_frequency', ['--policy-frequency', '2'], 2),
    ('acrlpd', 'std_parameterization', ['--std-parameterization', 'uniform'], 'uniform'),
    ('acrlpd', 'target_network_frequency', ['--target-network-frequency', '2'], 2),
    ('rlpd', 'backup_entropy', ['--no-backup-entropy'], False),
    ('rlpd', 'net_arch', ['--net-arch', '24', '24', '24'], (24, 24, 24)),
    ('rlpd', 'net_arch', ['--net-arch', 'None'], None),
    ('rlpd', 'policy_frequency', ['--policy-frequency', '2'], 2),
    ('rlpd', 'target_network_frequency', ['--target-network-frequency', '2'], 2),
    ('explore', 'backup_entropy', ['--no-backup-entropy'], False),
    ('explore', 'net_arch', ['--net-arch', '24', '24', '24'], (24, 24, 24)),
    ('explore', 'net_arch', ['--net-arch', 'None'], None),
    ('explore', 'policy_frequency', ['--policy-frequency', '2'], 2),
    ('explore', 'relabeler_activation_fn', ['--relabeler-activation-fn', 'relu'], 'relu'),
    ('explore', 'relabeler_activation_fn', ['--relabeler-activation-fn', 'None'], None),
    ('explore', 'relabeler_kernel_init', ['--relabeler-kernel-init', 'xavier_uniform'], 'xavier_uniform'),
    ('explore', 'relabeler_kernel_init', ['--relabeler-kernel-init', 'None'], None),
    ('explore', 'rnd_activation_fn', ['--rnd-activation-fn', 'relu'], 'relu'),
    ('explore', 'rnd_activation_fn', ['--rnd-activation-fn', 'None'], None),
    ('explore', 'rnd_kernel_init', ['--rnd-kernel-init', 'xavier_uniform'], 'xavier_uniform'),
    ('explore', 'rnd_kernel_init', ['--rnd-kernel-init', 'None'], None),
    ('explore', 'target_network_frequency', ['--target-network-frequency', '2'], 2),
    ('sac', 'backup_entropy', ['--no-backup-entropy'], False),
    ('sac', 'grad_clip_norm', ['--grad-clip-norm', '0.1'], 0.1),
    ('sac', 'grad_clip_norm', ['--grad-clip-norm', 'None'], None),
    ('sac', 'lr_decay_steps', ['--lr-decay-steps', '1'], 1),
    ('sac', 'lr_min_ratio', ['--lr-min-ratio', '0.1'], 0.1),
    ('sac', 'lr_schedule', ['--lr-schedule', 'linear_warmup'], 'linear_warmup'),
    ('sac', 'lr_warmup_steps', ['--lr-warmup-steps', '1'], 1),
    ('sac', 'net_arch', ['--net-arch', '24', '24', '24'], (24, 24, 24)),
    ('sac', 'net_arch', ['--net-arch', 'None'], None),
    ('sac', 'policy_frequency', ['--policy-frequency', '2'], 2),
    ('sac', 'target_network_frequency', ['--target-network-frequency', '2'], 2),
    ('sac', 'use_adamw', ['--use-adamw'], True),
    ('sac', 'weight_decay', ['--weight-decay', '0.01'], 0.01),
    ('recurrent_sac', 'backup_entropy', ['--no-backup-entropy'], False),
    ('recurrent_sac', 'grad_clip_norm', ['--grad-clip-norm', '0.1'], 0.1),
    ('recurrent_sac', 'grad_clip_norm', ['--grad-clip-norm', 'None'], None),
    ('recurrent_sac', 'lr_decay_steps', ['--lr-decay-steps', '1'], 1),
    ('recurrent_sac', 'lr_min_ratio', ['--lr-min-ratio', '0.1'], 0.1),
    ('recurrent_sac', 'lr_schedule', ['--lr-schedule', 'linear_warmup'], 'linear_warmup'),
    ('recurrent_sac', 'lr_warmup_steps', ['--lr-warmup-steps', '1'], 1),
    ('recurrent_sac', 'net_arch', ['--net-arch', '24', '24', '24'], (24, 24, 24)),
    ('recurrent_sac', 'net_arch', ['--net-arch', 'None'], None),
    ('recurrent_sac', 'policy_frequency', ['--policy-frequency', '2'], 2),
    ('recurrent_sac', 'target_network_frequency', ['--target-network-frequency', '2'], 2),
    ('recurrent_sac', 'use_adamw', ['--use-adamw'], True),
    ('recurrent_sac', 'weight_decay', ['--weight-decay', '0.01'], 0.01),
    ('rlpd_hybrid', 'discrete_tau', ['--discrete-tau', '0.1'], 0.1),
    ('rlpd_hybrid', 'discrete_tau', ['--discrete-tau', 'None'], None),
    ('rlpd_hybrid', 'net_arch', ['--net-arch', '24', '24', '24'], (24, 24, 24)),
    ('rlpd_hybrid', 'net_arch', ['--net-arch', 'None'], None),
    ('rlpd_hybrid', 'num_grippers', ['--num-grippers', '2'], 2),
    ('rlpd_hybrid', 'policy_frequency', ['--policy-frequency', '2'], 2),
    ('rlpd_hybrid', 'std_parameterization', ['--std-parameterization', 'uniform'], 'uniform'),
    ('rlpd_hybrid', 'target_network_frequency', ['--target-network-frequency', '2'], 2),
    ('rlpd_hybrid', 'use_grasp_penalty', ['--use-grasp-penalty'], True),
    ('sac_flow', 'backup_entropy', ['--no-backup-entropy'], False),
    ('sac_flow', 'flow_hidden_dims', ['--flow-hidden-dims', '24', '24'], (24, 24)),
    ('sac_flow', 'flow_hidden_dims', ['--flow-hidden-dims', 'None'], None),
    ('sac_flow', 'grad_clip_norm', ['--grad-clip-norm', '0.1'], 0.1),
    ('sac_flow', 'grad_clip_norm', ['--grad-clip-norm', 'None'], None),
    ('sac_flow', 'lr_decay_steps', ['--lr-decay-steps', '1'], 1),
    ('sac_flow', 'lr_min_ratio', ['--lr-min-ratio', '0.1'], 0.1),
    ('sac_flow', 'lr_schedule', ['--lr-schedule', 'linear_warmup'], 'linear_warmup'),
    ('sac_flow', 'lr_warmup_steps', ['--lr-warmup-steps', '1'], 1),
    ('sac_flow', 'net_arch', ['--net-arch', '24', '24', '24'], (24, 24, 24)),
    ('sac_flow', 'net_arch', ['--net-arch', 'None'], None),
    ('sac_flow', 'policy_frequency', ['--policy-frequency', '2'], 2),
    ('sac_flow', 'target_network_frequency', ['--target-network-frequency', '2'], 2),
    ('sac_flow', 'use_adamw', ['--use-adamw'], True),
    ('sac_flow', 'weight_decay', ['--weight-decay', '0.01'], 0.01),
    ('supe', 'backup_entropy', ['--no-backup-entropy'], False),
    ('supe', 'net_arch', ['--net-arch', '24', '24', '24'], (24, 24, 24)),
    ('supe', 'net_arch', ['--net-arch', 'None'], None),
    ('supe', 'policy_frequency', ['--policy-frequency', '2'], 2),
    ('supe', 'relabeler_activation_fn', ['--relabeler-activation-fn', 'relu'], 'relu'),
    ('supe', 'relabeler_activation_fn', ['--relabeler-activation-fn', 'None'], None),
    ('supe', 'relabeler_kernel_init', ['--relabeler-kernel-init', 'xavier_uniform'], 'xavier_uniform'),
    ('supe', 'relabeler_kernel_init', ['--relabeler-kernel-init', 'None'], None),
    ('supe', 'rnd_activation_fn', ['--rnd-activation-fn', 'relu'], 'relu'),
    ('supe', 'rnd_activation_fn', ['--rnd-activation-fn', 'None'], None),
    ('supe', 'rnd_kernel_init', ['--rnd-kernel-init', 'xavier_uniform'], 'xavier_uniform'),
    ('supe', 'rnd_kernel_init', ['--rnd-kernel-init', 'None'], None),
    ('supe', 'target_network_frequency', ['--target-network-frequency', '2'], 2),
    ('transformer_sac', 'backup_entropy', ['--no-backup-entropy'], False),
    ('transformer_sac', 'grad_clip_norm', ['--grad-clip-norm', '0.1'], 0.1),
    ('transformer_sac', 'grad_clip_norm', ['--grad-clip-norm', 'None'], None),
    ('transformer_sac', 'lr_decay_steps', ['--lr-decay-steps', '1'], 1),
    ('transformer_sac', 'lr_min_ratio', ['--lr-min-ratio', '0.1'], 0.1),
    ('transformer_sac', 'lr_schedule', ['--lr-schedule', 'linear_warmup'], 'linear_warmup'),
    ('transformer_sac', 'lr_warmup_steps', ['--lr-warmup-steps', '1'], 1),
    ('transformer_sac', 'net_arch', ['--net-arch', '24', '24', '24'], (24, 24, 24)),
    ('transformer_sac', 'net_arch', ['--net-arch', 'None'], None),
    ('transformer_sac', 'policy_frequency', ['--policy-frequency', '2'], 2),
    ('transformer_sac', 'target_network_frequency', ['--target-network-frequency', '2'], 2),
    ('transformer_sac', 'use_adamw', ['--use-adamw'], True),
    ('transformer_sac', 'weight_decay', ['--weight-decay', '0.01'], 0.01),
]

@pytest.mark.parametrize("name,field,flags,expected", SAC_NEW_FLAGS)
def test_sac_family_params_flags_parse(name, field, flags, expected):
    from rl_garden.training.online.registry import registry

    args = registry.parse_args([name, *flags])
    assert getattr(args, field) == expected




def test_sac_flow_without_widths_keeps_three_layers_of_256():
    assert SACFlow.params_class().flow_hidden_dims is None
    assert SACFlow._flow_hidden_dims(None) == [256, 256, 256]
    assert SACFlow._flow_hidden_dims((8, 8)) == [8, 8]


@pytest.mark.parametrize("cls", DREAMER_CLASSES)
def test_dreamer_metadata_uses_live_values(cls):
    agent = construct(cls, None, **CLASS_FAMILY[cls].small)
    original = agent.params.kl_free
    agent.kl_free = 0.7
    assert agent._checkpoint_metadata()["kl_free"] == 0.7
    assert agent.params.kl_free == original


def test_ncrl_params_snapshot_excludes_parent_only_inputs():
    from rl_garden.hyperparameters.dreamer import DreamerV3Params, NCRLParams

    agent = construct(NCRL, None, **CLASS_FAMILY[NCRL].small, actor_ent=0.003, discount=0.98)
    assert type(agent.params) is NCRLParams
    assert not issubclass(NCRLParams, DreamerV3Params)
    assert agent.act_entropy == agent.params.actor_ent == 0.003
    assert agent.discount_horizon == 1 / (1 - 0.98)
    names = {field.name for field in dataclasses.fields(NCRLParams)}
    assert not names & {"size", "rssm_size", "stoch", "unimix", "blocks", "lr", "warmup",
                        "discount_horizon", "act_entropy", "contdisc", "rew_scale", "con_scale",
                        "policy_scale", "value_scale", "repval_scale"}
    for overrides, message in (
        ({"params": DreamerV3Params()}, "params must be a NCRLParams, got DreamerV3Params"),
        ({"lr": 0.001}, "unexpected keyword argument(s): lr"),
    ):
        with pytest.raises(TypeError) as error:
            construct(NCRL, None, **overrides)
        assert str(error.value) == message
    with pytest.raises(TypeError) as error:
        construct(DreamerV3, None, params=NCRLParams())
    assert str(error.value) == "params must be a DreamerV3Params, got NCRLParams"




def test_rssm_builder_extra_parameter_wins():
    from rl_garden.training.offline.entrypoints.rssm_pretrain import build_rssm_pretrain

    class Record:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    args = ENTRIES["offline", "rssm_pretrain"].args_cls()
    agent = build_rssm_pretrain(args, None, None, algorithm_cls=Record, kl_free=0.25)
    assert agent.kwargs["kl_free"] == 0.25


DREAMER_NEW_FLAGS = [
    ("online", "dreamer_v3", "discount_horizon", "100", 100.0),
    ("online", "ncrl", "reward_layers", "4", 4),
    ("online", "ncrl", "reward_units", "32", 32),
    ("offline", "rssm_pretrain", "unimix", "0.02", 0.02),
    ("offline", "rssm_pretrain", "obs_layers", "2", 2),
    ("offline", "rssm_pretrain", "img_layers", "3", 3),
    ("offline", "rssm_pretrain", "dyn_layers", "2", 2),
    ("offline", "rssm_pretrain", "decoder_layers", "4", 4),
]


@pytest.mark.parametrize("phase,name,field,text,expected", DREAMER_NEW_FLAGS)
def test_dreamer_family_params_flags_parse(phase, name, field, text, expected):
    registry = importlib.import_module(f"rl_garden.training.{phase}.registry").registry
    args = registry.parse_args([name, "--" + field.replace("_", "-"), text])
    assert getattr(args, field) == expected


@pytest.mark.parametrize("cls", DREAMER_CLASSES, ids=lambda cls: cls.__name__)
@pytest.mark.parametrize("style", ["defaults", "params", "keyword"])
def test_dreamer_extended_params_construct(cls, style):
    @dataclasses.dataclass
    class Extended(cls.params_class):
        kl_free: float = 0.75
        extra: int = 7

    class ExtendedAlgorithm(cls):
        params_class = Extended

    small = CLASS_FAMILY[cls].small
    keywords = (dict(params=Extended(**small, extra=9)) if style == "params"
                else {**small, **({"extra": 9} if style == "keyword" else {})})
    agent = construct(ExtendedAlgorithm, None, **keywords)
    assert type(agent.params) is Extended
    assert agent.kl_free == agent.params.kl_free == 0.75
    assert agent.extra == agent.params.extra == (7 if style == "defaults" else 9)
    assert agent._checkpoint_metadata()["extra"] == agent.extra


@pytest.mark.parametrize("cls", DREAMER_CLASSES, ids=lambda cls: cls.__name__)
def test_dreamer_unknown_keyword_message(cls):
    with pytest.raises(TypeError) as error:
        construct(cls, None, unknown_parameter=1)
    assert str(error.value) == "unexpected keyword argument(s): unknown_parameter"


@pytest.mark.parametrize("extended", [False, True], ids=["ncrl", "subclass"])
def test_ncrl_parent_handover_preserves_snapshot(monkeypatch, extended):
    from rl_garden.hyperparameters.dreamer import DreamerV3Params, NCRLParams

    @dataclasses.dataclass
    class Extended(NCRLParams):
        extra: int = 7
        kl_free: float = 0.75

    class ExtendedNCRL(NCRL):
        params_class = Extended

    original = DreamerV3.__init__
    snapshots = []
    parent_attributes = {}

    def record(self, *args, **kwargs):
        snapshot = self.params
        assert type(snapshot) is (Extended if extended else NCRLParams)
        hyper = self._pretrained_checkpoint["metadata"]["hyperparameters"]
        from rl_garden.hyperparameters.loop import OffPolicyParams

        loop_names = {field.name for field in dataclasses.fields(OffPolicyParams)}
        expected = {name: value for name, value in dataclasses.asdict(DreamerV3Params()).items()
                    if name not in loop_names}
        expected.update({name: getattr(snapshot, name) for name in (
            "reward_bins", "kl_free", "batch_length", "train_ratio", "imag_horizon",
            "lam", "dyn_scale", "rep_scale", "recon_scale", "slow_target_fraction",
            "buffer_size", "batch_size", "learning_starts")})
        # The parent fixes the loop values Dreamer does not read and derives the update cadence.
        utd = snapshot.train_ratio / (snapshot.batch_size * snapshot.batch_length)
        expected.update(gamma=0.8, tau=0.01, bootstrap_at_done="truncated", utd=utd,
                        training_freq=max(1, round(1.0 / utd)))
        expected.update(stoch=int(hyper["stoch"]), unimix=float(hyper["unimix"]),
                        blocks=int(hyper["blocks"]), obs_layers=int(hyper["obs_layers"]),
                        img_layers=int(hyper["img_layers"]), dyn_layers=int(hyper["dyn_layers"]),
                        decoder_layers=int(hyper["decoder_layers"]), size="12M",
                        act_entropy=0.003, discount_horizon=1 / (1 - 0.98))
        original(self, *args, **kwargs)
        assert self.params is snapshot
        for name, value in expected.items():
            assert getattr(self, name) == value, name
        parent_attributes.update(expected)
        snapshots.append((snapshot, str(hyper["size"])))

    monkeypatch.setattr(DreamerV3, "__init__", record)
    cls = ExtendedNCRL if extended else NCRL
    agent = construct(cls, None, **CLASS_FAMILY[NCRL].small, actor_ent=0.003, discount=0.98)
    assert agent.params is snapshots[0][0]
    assert type(agent.params) is (Extended if extended else NCRLParams)
    for name, value in parent_attributes.items():
        if name != "size":
            assert getattr(agent, name) == value, name
    assert agent.size == snapshots[0][1]


@pytest.mark.parametrize("cls,env", [(FlashSAC, _flash_env),
                                     (OfflineSAC, _offline_sac_env),
                                     (EDAC, _offline_sac_env)])
@pytest.mark.parametrize("mode", ["defaults", "params", "keyword"])
def test_sac_independent_branch_extended_params(cls, env, mode):
    @dataclasses.dataclass
    class ExtendedParams(cls.params_class):
        tau: float = 0.02
        extra: int = 7

    class ExtendedAlgorithm(cls):
        params_class = ExtendedParams

    values = CLASS_FAMILY[cls].small
    if mode == "params":
        kwargs = {"params": ExtendedParams(**values, extra=9)}
    else:
        kwargs = dict(values)
        if mode == "keyword":
            kwargs["extra"] = 9
    agent = construct(ExtendedAlgorithm, env, **kwargs)
    assert type(agent.params) is ExtendedParams
    assert agent.tau == agent.params.tau == 0.02
    assert agent.extra == (7 if mode == "defaults" else 9)
    assert agent._checkpoint_metadata()["extra"] == agent.extra


@pytest.mark.parametrize("mode", ["keyword", "params", "override"])
def test_edac_critic_default_override_survives_parent(mode):
    from rl_garden.hyperparameters.offline_sac import EDACParams

    values = {"n_critics": 4, "net_arch": (16, 16)}
    kwargs = (values if mode == "keyword" else
              {"params": EDACParams(**values)} if mode == "params" else
              {"params": EDACParams(net_arch=(16, 16)), "n_critics": 4})
    agent = construct(EDAC, _offline_sac_env, **kwargs)
    assert agent.n_critics == agent.params.n_critics == 4
    assert agent._checkpoint_metadata()["n_critics"] == 4


@pytest.mark.parametrize("flags,field,value", [
    (["--policy-frequency", "2"], "policy_frequency", 2),
    (["--target-network-frequency", "3"], "target_network_frequency", 3),
    (["--no-backup-entropy"], "backup_entropy", False),
    (["--net-arch", "None"], "net_arch", None),
    (["--ent-coef", "0.2"], "ent_coef", 0.2),
    (["--target-entropy", "-2.0"], "target_entropy", -2.0),
])
def test_edac_flags_reach_builder(flags, field, value):
    from rl_garden.training.offline.registry import registry

    args = registry.parse_args(["edac", *flags])
    assert getattr(args, field) == value
    _, _, captured = capture_builder("offline", "edac", ENTRIES["offline", "edac"], args=args)
    assert captured["kwargs"][field] == value


@pytest.mark.parametrize("cls", [OfflineSAC, EDAC])
@pytest.mark.parametrize("style", ["keyword", "params"])
def test_offline_sac_gradient_clip_validation(cls, style):
    values = {"grad_clip_norm": 0.0, "net_arch": (16, 16)}
    kwargs = values if style == "keyword" else {"params": cls.params_class(**values)}
    with pytest.raises(ValueError, match="grad_clip_norm must be positive or None, got 0.0."):
        construct(cls, _offline_sac_env, **kwargs)


@pytest.mark.parametrize("style", ["keyword", "params"])
def test_edac_eta_validation(style):
    values = {"eta": -1.0}
    kwargs = values if style == "keyword" else {"params": EDAC.params_class(**values)}
    with pytest.raises(ValueError, match="eta must be >= 0, got -1.0."):
        construct(EDAC, _offline_sac_env, **kwargs)


@pytest.mark.parametrize("cls,env", [(FlashSAC, _flash_env),
                                     (OfflineSAC, _offline_sac_env),
                                     (EDAC, _offline_sac_env)])
def test_sac_independent_branch_defaults_and_live_metadata(cls, env):
    agent = construct(cls, env)
    assert agent.params == cls.params_class(buffer_size=32, batch_size=4)
    snapshot = dataclasses.asdict(agent.params)
    agent.tau = 0.03
    metadata = agent._checkpoint_metadata()
    assert metadata["tau"] == 0.03
    if cls is FlashSAC:
        assert metadata["target_entropy"] == agent.target_entropy
        assert not hasattr(agent, "q_mc_diagnostics")
    else:
        assert agent.alpha_lr == agent.q_lr
        assert agent.net_arch == [256, 256, 256]
        assert agent.ent_coef_init == "auto"
        assert metadata["target_entropy"] == "auto"
        assert metadata["target_entropy_value"] == agent.target_entropy
        assert agent.utd == 1.0
    assert dataclasses.asdict(agent.params) == snapshot


@pytest.mark.parametrize("net_arch", [None, (256, 256, 256)])
def test_offline_sac_deprecated_widths_keep_caller_and_precedence(net_arch):
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        agent = OfflineSAC(
            _offline_sac_env(), buffer_size=32, buffer_device="cpu", batch_size=4,
            device="cpu", std_log=False, net_arch=net_arch,
            actor_hidden_dims=(16, 16), critic_hidden_dims=(24, 24),
        )
    assert caught and all(w.category is DeprecationWarning for w in caught)
    assert all(w.filename == __file__ for w in caught)
    assert agent.net_arch == ({"pi": [16, 16], "qf": [24, 24]} if net_arch is None
                              else [256, 256, 256])


def test_flash_sac_numeric_entropy_cli_input():
    from rl_garden.training.online.registry import registry

    args = registry.parse_args(["flash_sac", "--target-entropy", "-2.0"])
    assert args.target_entropy == -2.0
    _, _, captured = capture_builder("online", "flash_sac", ENTRIES["online", "flash_sac"], args=args)
    assert captured["kwargs"]["target_entropy"] == -2.0


# Every registered entry declares and inherits its learning schema.
PARAMS_REGISTRY_ALLOWANCES = {}


@pytest.mark.parametrize("key", sorted(ENTRIES))
def test_every_registered_entry_inherits_algorithm_params(key):
    entry = ENTRIES[key]
    schema = entry.algorithm_cls().params_class
    valid = dataclasses.is_dataclass(schema) and issubclass(entry.args_cls, schema)
    if key in PARAMS_REGISTRY_ALLOWANCES:
        assert PARAMS_REGISTRY_ALLOWANCES[key].strip()
        assert not valid, "stale registry Params allowance"
    else:
        assert valid, key


@pytest.mark.parametrize("cls", (CQL, CalQL, WSRL, Off2OnCalQL))
@pytest.mark.parametrize("style", ("default", "params", "keyword"))
def test_cql_extended_params_schema(cls, style):
    @dataclasses.dataclass
    class ExtendedParams(cls.params_class):
        tau: float = 0.02
        extra_weight: float = 7.0

    class Extended(cls):
        params_class = ExtendedParams

    kwargs = dict(CQL_SMALL)
    if style == "params":
        kwargs = {"params": ExtendedParams(**kwargs, extra_weight=9.0)}
    elif style == "keyword":
        kwargs["extra_weight"] = 9.0
    agent = construct(Extended, _offline_sac_env, **kwargs)
    assert agent.tau == agent.params.tau == 0.02
    expected = 7.0 if style == "default" else 9.0
    assert agent.extra_weight == agent.params.extra_weight == expected
    assert agent._checkpoint_metadata()["extra_weight"] == expected


@pytest.mark.parametrize("cls", (CQL, CalQL, WSRL, Off2OnCalQL))
@pytest.mark.parametrize("as_params", (False, True))
def test_cql_gradient_clip_validation_reaches_constructor(cls, as_params):
    values = {**CQL_SMALL, "grad_clip_norm": 0.0}
    kwargs = {"params": cls.params_class(**values)} if as_params else values
    with pytest.raises(ValueError, match="grad_clip_norm must be positive"):
        construct(cls, _offline_sac_env, **kwargs)


def test_plain_cql_rejects_calql_keyword():
    with pytest.raises(TypeError, match="use_calql"):
        construct(CQL, _offline_sac_env, use_calql=True)


@pytest.mark.parametrize("cls", (CalQL, WSRL, Off2OnCalQL))
def test_calql_tuple_input_and_setup_use_calql_order(cls):
    class Observed(cls):
        def _setup_model(self):
            self.use_calql_at_setup = self.use_calql
            super()._setup_model()

    agent = construct(Observed, _offline_sac_env, **CQL_SMALL,
                      sarsa_hidden_dims=[32, 32], use_calql=True)
    assert agent.use_calql_at_setup is False
    assert agent.use_calql is True
    assert agent.sarsa_hidden_dims == (32, 32)
    assert agent.params.sarsa_hidden_dims == [32, 32]


@pytest.mark.parametrize("cls", (WSRL, Off2OnCalQL))
@pytest.mark.parametrize("as_params", (False, True))
def test_cql_online_override_and_live_metadata(cls, as_params):
    values = {**CQL_SMALL, "online_cql_alpha": 0.7, "online_use_cql_loss": False}
    kwargs = {"params": cls.params_class(**values)} if as_params else values
    agent = construct(cls, _offline_sac_env, **kwargs)
    snapshot = dataclasses.asdict(agent.params)
    agent.switch_to_online_mode("append")
    agent.use_td_loss = False
    assert agent.cql_alpha == 0.7 and agent.use_cql_loss is False
    metadata = agent._checkpoint_metadata()
    assert metadata["cql_alpha"] == 0.7
    assert metadata["use_cql_loss"] is False and metadata["use_td_loss"] is False
    assert dataclasses.asdict(agent.params) == snapshot




@pytest.mark.parametrize("cls", (CQL, CalQL, WSRL, Off2OnCalQL))
def test_cql_default_params_snapshot_and_entropy_metadata(cls):
    agent = construct(cls, _offline_sac_env)
    # construct() passes the small replay inputs, which are Params fields.
    assert dataclasses.asdict(agent.params) == dataclasses.asdict(
        cls.params_class(buffer_size=32, batch_size=4))
    assert agent.ent_coef_init == "auto" and agent.target_entropy_arg == "auto"
    metadata = agent._checkpoint_metadata()
    assert metadata["target_entropy"] == "auto"
    assert metadata["target_entropy_value"] == agent.target_entropy


@pytest.mark.parametrize("key", CQL_ENTRIES)
def test_cql_architecture_and_entropy_flags_parse(key):
    registry = importlib.import_module(f"rl_garden.training.{key[0]}.registry").registry
    args = registry.parse_args([key[1], "--net-arch", "32", "32", "--ent-coef", "0.2",
                                "--target-entropy", "-2.0", "--critic-subsample-size", "None"])
    assert args.net_arch == (32, 32) and args.ent_coef == 0.2
    assert args.target_entropy == -2.0 and args.critic_subsample_size is None
    assert registry.parse_args([key[1], "--net-arch", "None"]).net_arch is None


@pytest.mark.parametrize("cls", (CQL, CalQL, WSRL, Off2OnCalQL))
@pytest.mark.parametrize("net_arch", (None, (256, 256)))
def test_cql_deprecated_widths_keep_precedence_and_warning_frame(cls, net_arch):
    from pathlib import Path
    import rl_garden.algorithms.cql as module

    with pytest.warns(DeprecationWarning) as warnings:
        agent = construct(cls, _offline_sac_env, net_arch=net_arch,
                          actor_hidden_dims=(16, 16), critic_hidden_dims=(32, 32),
                          n_critics=3)
    expected = {"pi": [16, 16], "qf": [32, 32]} if net_arch is None else [256, 256]
    assert agent.net_arch == expected
    assert agent._checkpoint_metadata()["net_arch"] == expected
    # stacklevel=3 points from the resolver through the core helper to its constructor.
    assert Path(warnings[0].filename).resolve() == Path(module.__file__).resolve()


@pytest.mark.parametrize("key", CQL_ENTRIES)
@pytest.mark.parametrize("flag", ["--cql-action-sample-method", "--kernel-init"])
def test_cql_choice_flags_reject_unsupported_values(key, flag, capsys):
    registry = importlib.import_module(f"rl_garden.training.{key[0]}.registry").registry
    with pytest.raises(SystemExit) as error:
        registry.parse_args([key[1], flag, "bogus"])
    assert error.value.code == 2
    capsys.readouterr()


@pytest.mark.parametrize("key", CQL_ENTRIES)
def test_cql_entropy_flags_reach_the_constructor(key):
    entry = ENTRIES[key]
    _, _, captured = capture_builder(*key, entry)
    assert captured["kwargs"]["ent_coef"] == "auto"
    assert captured["kwargs"]["target_entropy"] == "auto"
    args = entry.args_cls()
    args.ent_coef, args.target_entropy = 0.2, -2.0
    _, _, captured = capture_builder(*key, entry, args=args)
    assert captured["kwargs"]["ent_coef"] == 0.2
    assert captured["kwargs"]["target_entropy"] == -2.0



RETIRED_ALIASES = [
    ("offline", name, old, new, value)
    for name in ("bppo", "unio4", "unio4_ope")
    for old, new, value in (
        ("actor_use_layer_norm", "use_layer_norm", True),
        ("actor_use_group_norm", "use_group_norm", False),
        ("actor_dropout_rate", "dropout_rate", None),
    )
] + [
    ("offline", "a2a_bc", "activation_fn", "cnn_activation_fn", "relu"),
    ("online", "dreamer_v3", "horizon", "discount_horizon", 333.0),
]


@pytest.mark.parametrize("phase,name,old,new,expected", RETIRED_ALIASES)
def test_retired_alias_is_not_a_flag(phase, name, old, new, expected):
    entry = ENTRIES[phase, name]
    assert old not in {f.name for f in dataclasses.fields(entry.args_cls)}
    registry = importlib.import_module(f"rl_garden.training.{phase}.registry").registry
    with pytest.raises(SystemExit) as error:
        registry.parse_args([name, "--" + old.replace("_", "-"), "1"])
    assert error.value.code == 2


@pytest.mark.parametrize("phase,name,old,new,expected", RETIRED_ALIASES)
def test_canonical_alias_default_reaches_builder(phase, name, old, new, expected):
    _, _, captured = capture_builder(phase, name, ENTRIES[phase, name])
    assert captured["kwargs"][new] == expected


@pytest.mark.parametrize("name", ["bppo", "unio4", "unio4_ope"])
def test_canonical_actor_flags_reach_builder(name):
    from rl_garden.training.offline.registry import registry

    args = registry.parse_args([name, "--no-use-layer-norm", "--use-group-norm",
                                "--dropout-rate", "0.2"])
    _, _, captured = capture_builder("offline", name, ENTRIES["offline", name], args=args)
    assert captured["kwargs"]["use_layer_norm"] is False
    assert captured["kwargs"]["use_group_norm"] is True
    assert captured["kwargs"]["dropout_rate"] == 0.2


@pytest.mark.parametrize("value", [None, "relu", "gelu", "mish"])
def test_canonical_cnn_activation_reaches_builder(value):
    from rl_garden.training.offline.registry import registry

    args = registry.parse_args(["a2a_bc", "--cnn-activation-fn", str(value)])
    _, _, captured = capture_builder("offline", "a2a_bc", ENTRIES["offline", "a2a_bc"], args=args)
    assert captured["kwargs"]["cnn_activation_fn"] == value


WIDTH_ENTRIES = [
    ("online", name, 3, 3) for name in (
        "sac", "sac_flow", "recurrent_sac", "transformer_sac", "rlpd",
        "rlpd_hybrid", "explore", "supe", "acrlpd",
    )
] + [("offline", name, 2, 4) for name in ("cql", "calql", "wsrl")] + [
    ("off2on", "calql", 2, 2), ("off2on", "wsrl", 3, 3),
]
FLOW_WIDTH_ENTRIES = ["fql", "acfql", "fac", "fino", "floq", "value_flows"]
RETIRED_WIDTHS = [
    (phase, name, field)
    for phase, name, _, _ in WIDTH_ENTRIES
    for field in ("hidden_dim", "actor_hidden_layers", "critic_hidden_layers")
] + [("off2on", name, field) for name in FLOW_WIDTH_ENTRIES
     for field in ("hidden_dim", "hidden_layers")] + [
    ("online", "sac_flow", field) for field in ("flow_hidden_dim", "flow_hidden_layers")
]


@pytest.mark.parametrize("phase,name,field", RETIRED_WIDTHS)
def test_retired_width_flags_rejected(phase, name, field):
    registry = importlib.import_module(f"rl_garden.training.{phase}.registry").registry
    assert field not in {f.name for f in dataclasses.fields(ENTRIES[phase, name].args_cls)}
    with pytest.raises(SystemExit) as error:
        registry.parse_args([name, "--" + field.replace("_", "-"), "16"])
    assert error.value.code == 2


@pytest.mark.parametrize("phase,name,actor_layers,critic_layers", WIDTH_ENTRIES)
def test_canonical_width_default_reaches_constructor(phase, name, actor_layers, critic_layers):
    entry = ENTRIES[phase, name]
    _, _, captured = capture_builder(phase, name, entry)
    raw = captured["kwargs"]["net_arch"]
    expected = {"pi": [256] * actor_layers, "qf": [256] * critic_layers}
    resolved = entry.algorithm_cls()._resolve_net_arch(raw, None, None)
    if not isinstance(resolved, dict):
        resolved = {"pi": list(resolved), "qf": list(resolved)}
    assert resolved == expected
    if phase == "offline" or (phase, name) == ("off2on", "wsrl"):
        assert raw == {key: tuple(widths) for key, widths in expected.items()}
    else:
        assert raw is None


@pytest.mark.parametrize("name", FLOW_WIDTH_ENTRIES)
def test_flow_width_default_is_constructor_owned(name):
    entry = ENTRIES["off2on", name]
    _, _, captured = capture_builder("off2on", name, entry)
    assert captured["kwargs"]["net_arch"] is None
    agent = construct(entry.algorithm_cls(), CLASS_FAMILY[entry.algorithm_cls()].env)
    assert agent.net_arch == [512, 512, 512, 512]


@pytest.mark.parametrize("phase,name,actor_layers,critic_layers", WIDTH_ENTRIES)
def test_canonical_width_dict_parses_and_reaches_builder(phase, name, actor_layers, critic_layers):
    registry = importlib.import_module(f"rl_garden.training.{phase}.registry").registry
    args = registry.parse_args([name, "--net-arch", "pi", "17", "19", "qf", "23"])
    _, _, captured = capture_builder(phase, name, ENTRIES[phase, name], args=args)
    assert captured["kwargs"]["net_arch"] == {"pi": (17, 19), "qf": (23,)}


@pytest.mark.parametrize("flags,expected", [
    ([], None), (["--flow-hidden-dims", "64", "64"], [64, 64]),
    (["--flow-hidden-dims", "None"], None),
])
def test_canonical_flow_width_reaches_builder(flags, expected):
    from rl_garden.training.online.registry import registry

    args = registry.parse_args(["sac_flow", *flags])
    _, _, captured = capture_builder("online", "sac_flow", ENTRIES["online", "sac_flow"], args=args)
    assert captured["kwargs"]["flow_hidden_dims"] == expected


@pytest.mark.parametrize("cls,extra,networks", [
    (SAC, (None, None), ("pi", "qf")),
    (CQL, (None, None), ("pi", "qf")),
    (PPO, (None, None), ("pi", "vf")),
    (IQL, (None, None, None), ("pi", "qf", "vf")),
])
def test_net_arch_dict_rejects_a_network_the_class_does_not_have(cls, extra, networks):
    widths = {name: (8, 8) for name in networks}
    assert cls._resolve_net_arch(widths, *extra) == {name: [8, 8] for name in networks}
    with pytest.raises(ValueError, match="takes only"):
        cls._resolve_net_arch({**widths, "actor": (8, 8)}, *extra)


def test_preset_net_arch_with_an_unknown_network_is_not_silently_dropped():
    from rl_garden.common.effective_config import apply_strict_mapping
    from rl_garden.training.online.registry import registry

    registry.discover()
    args = registry.entries()["sac"].args_cls()
    apply_strict_mapping(args, {"net_arch": {"pi": [16], "qf": [16], "vf": [64, 64]}})
    with pytest.raises(ValueError, match="takes only"):
        SAC._resolve_net_arch(args.net_arch, None, None)


RUN_VALUES = dict(seed=7, device="cpu", buffer_device="cpu", std_log=False,
                  log_freq=7, eval_freq=9, num_eval_steps=13, num_eval_episodes=3,
                  checkpoint_dir="checkpoints", checkpoint_freq=11,
                  save_replay_buffer=True, save_final_checkpoint=False)
# Run values a class rejects (NCRL does not checkpoint its replay buffer).
ACCEPTED_RUN_VALUES = {NCRL: {"save_replay_buffer": False}}
# A field each class reads, redefined by the extended schema when the class fixes gamma.
REDEFINED_FIELDS = {HILP: "lr", TDMPC2: "rho", TDMPC2Multitask: "rho", DreamerV3: "lam",
                    RSSMPretrain: "kl_free"}


@pytest.mark.parametrize("cls", LOOP_CLASSES, ids=lambda cls: cls.__name__)
def test_loop_run_construction_paths_and_extended_schemas(cls):
    family = CLASS_FAMILY[cls]
    values = {f.name: RUN_VALUES[f.name] for f in dataclasses.fields(cls.run_class)}
    for owner, accepted in ACCEPTED_RUN_VALUES.items():
        if issubclass(cls, owner):
            values.update(accepted)
    common = dict(family.small)
    if cls in (DDPG, TD3):
        common["nstep"] = 1
    run = cls.run_class(**values)
    for keywords in (values, {"run": run}, {"run": cls.run_class(), **values}):
        agent = construct(cls, family.env, **common, **keywords)
        for name, value in values.items():
            actual = str(agent.device) if name == "device" else getattr(agent, name)
            assert actual == bound_run_value(agent, name, value)
        agent.eval_freq = 123
        assert agent.eval_freq == 123
        agent.gamma = 0.7
        assert agent._checkpoint_metadata()["gamma"] == 0.7
    with pytest.raises(TypeError, match="unknown_run_setting"):
        construct(cls, family.env, **common, unknown_run_setting=1)

    # A class that fixes its discount shows the changed default on a field it does read.
    gamma_fixed = issubclass(cls, GAMMA_DERIVING_CLASSES) or any(
        issubclass(cls, owner) and "gamma" in fixed for owner, fixed in FIXED_LOOP_VALUES.items())
    redefined = (next((name for owner, name in REDEFINED_FIELDS.items() if issubclass(cls, owner)),
                      "weight_decay")
                 if gamma_fixed else "gamma")
    redefined_default = 0.9
    ExtendedParams = dataclasses.make_dataclass(
        "ExtendedParams", [("extra_learning", int, 17),
                           (redefined, type(redefined_default), redefined_default)],
        bases=(cls.params_class,))

    @dataclasses.dataclass
    class ExtendedRun(cls.run_class):
        extra_run: int = 19
        eval_freq: int = 21

    class Extended(cls):
        params_class = ExtendedParams
        run_class = ExtendedRun

    agent = construct(Extended, family.env, **common, extra_learning=23, extra_run=29)
    assert (agent.extra_learning, agent.extra_run) == (23, 29)
    assert getattr(agent, redefined) == bound_loop_value(agent, redefined, redefined_default)
    assert agent.eval_freq == bound_run_value(agent, "eval_freq", 21)
    assert agent._checkpoint_metadata()["extra_learning"] == 23


def test_ncrl_schema_with_a_required_field_survives_the_handover_to_its_parent():
    from rl_garden.hyperparameters.dreamer import NCRLParams

    @dataclasses.dataclass(kw_only=True)
    class RequiredParams(NCRLParams):
        required_learning: int

    class RequiredNCRL(NCRL):
        params_class = RequiredParams

    small = CLASS_FAMILY[NCRL].small
    for inputs in ({"required_learning": 7},
                   {"params": RequiredParams(required_learning=7, **small)}):
        agent = construct(RequiredNCRL, None, **({} if "params" in inputs else small), **inputs)
        assert type(agent.params) is RequiredParams
        assert (agent.required_learning, agent.params.required_learning) == (7, 7)
        assert agent._checkpoint_metadata()["required_learning"] == 7
        # The parent still fixes what it fixes and the snapshot keeps the caller's input.
        assert (agent.gamma, agent.tau) == (0.8, 0.01)
        assert agent.learning_starts == agent.params.learning_starts


FQL_OFF2ON_NAMES = ("fql", "fac", "fino", "floq", "value_flows", "acfql")
LOOP_ENTRIES = [("online", name) for name in (
    "drqv2", "td3", "sac", "sac_flow", "recurrent_sac", "transformer_sac", "rlpd",
    "rlpd_hybrid", "explore", "supe", "acrlpd", "flash_sac", "dagger",
    "tdmpc2", "dreamer_v3", "ncrl", "supermimic")] + [
    ("offline", name) for name in (
        "awac", "bc", "flow_bc", "mean_flow_bc", "diffusion_bc", "consistency_distill_bc",
        "a2a_bc", "hilp", "opal", "bppo", "unio4", "unio4_ope",
        "iql", "td3_bc", "rebrac", "spot", "edac", "cql", "calql", "wsrl",
        "fql", "fac", "fino", "floq", "value_flows", "qam", "qgf", "bcq", "plas", "idql",
        "tdmpc2_multitask", "pwm", "rssm_pretrain")] + [
    ("off2on", name) for name in ("awac", "iql", "spot", "calql", "wsrl")] + [
    ("off2on", name) for name in FQL_OFF2ON_NAMES] + [
    ("online", name) for name in ON_POLICY_ENTRY_NAMES]
#: The task layout PWM's builder otherwise reads from the dataset manifest.
PWM_LAYOUT = {"task_idx": 0, "buffer_size": 32, "num_eval_steps": 8}
# Run settings the builder fixes instead of forwarding, per entry.
BUILDER_FIXED_RUN_SETTINGS = {
    **{("offline", name): {"checkpoint_dir": None, "eval_freq": 0, "save_replay_buffer": False}
       for name in ("diffusion_bc", "consistency_distill_bc", "a2a_bc", "hilp", "opal")},
    ("online", "dagger"): {"checkpoint_dir": None, "eval_freq": 0},
    # These builders take the cadence from --online-eval-freq (unset: 0), never from --eval-freq.
    **{("off2on", name): {"eval_freq": 0} for name in FQL_OFF2ON_NAMES},
    # Bespoke offline runners pass their own checkpoint directory; the task layout sizes PWM's
    # evaluation.
    ("offline", "tdmpc2_multitask"): {"checkpoint_dir": None, "eval_freq": 0},
    ("offline", "rssm_pretrain"): {"checkpoint_dir": None, "eval_freq": 0, "save_replay_buffer": False},
    ("offline", "pwm"): {"checkpoint_dir": None, "num_eval_steps": PWM_LAYOUT["num_eval_steps"]},
}


def capture_entry_builder(key, entry, args):
    """``capture_builder``, with the PWM task layout its builder otherwise reads from the dataset."""
    if key != ("offline", "pwm"):
        return capture_builder(*key, entry, args=args)
    from unittest.mock import patch

    with patch("rl_garden.training.offline.entrypoints.pwm.pwm_task_layout") as layout:
        for name, value in PWM_LAYOUT.items():
            setattr(layout.return_value, name, value)
        return capture_builder(*key, entry, args=args)


@pytest.mark.parametrize("key", LOOP_ENTRIES, ids=["/".join(key) for key in LOOP_ENTRIES])
def test_loop_run_settings_reach_flat_builder_inputs(key):
    entry = ENTRIES[key]
    cls = entry.algorithm_cls()
    for field in dataclasses.fields(cls.run_class):
        args = entry.args_cls()
        if not hasattr(args, field.name):
            continue
        value = RUN_VALUES[field.name]
        setattr(args, field.name, value)
        _, _, captured = capture_entry_builder(key, entry, args)
        expected = value
        if field.name == "checkpoint_dir":
            # The runner supplies its resolved checkpoint directory separately.
            expected = None
        if key in BUILDER_FIXED_RUN_SETTINGS:
            expected = BUILDER_FIXED_RUN_SETTINGS[key].get(field.name, expected)
        elif key[0] == "offline":
            expected = {"checkpoint_dir": None, "checkpoint_freq": 0,
                        "save_final_checkpoint": False, "eval_freq": 0}.get(field.name, expected)
        assert captured["kwargs"][field.name] == expected
        assert "run" not in captured["kwargs"]
        assert "params" not in captured["kwargs"]


def _loop_and_run_samples(cls):
    """A capacity-like loop input and a run setting of the class's loop base, with values."""
    if issubclass(cls.params_class, OnPolicyParams):
        return {"num_steps": 6}, {"log_freq": 7}
    return {"buffer_size": 64, "batch_size": 4}, {"buffer_device": "cpu"}


@pytest.mark.parametrize("cls", LOOP_CLASSES, ids=lambda cls: cls.__name__)
def test_args_params_loop_and_run_are_independent(cls):
    family = CLASS_FAMILY[cls]
    loop, run_sample = _loop_and_run_samples(cls)
    params = cls.params_class(**{**family.small, **loop})
    run = cls.run_class(device="cpu", std_log=False, **run_sample)
    agent = construct(cls, family.env, params=params, run=run)
    name, value = next(iter(loop.items()))
    run_name, run_value = next(iter(run_sample.items()))
    assert getattr(agent, name) == bound_loop_value(agent, name, value)
    assert getattr(agent, run_name) == run_value
    assert getattr(params, name) == value
    assert not hasattr(agent.params, run_name)


def test_rollout_awac_rejects_the_offline_schema():
    from rl_garden.hyperparameters.awac import AWACParams

    with pytest.raises(TypeError, match="params must be a Off2OnAWACParams, got AWACParams"):
        Off2OnAWAC(_state_env(), params=AWACParams(net_arch=(32, 32)), device="cpu",
                   buffer_device="cpu", std_log=False)


def _offline_and_rollout_schemas():
    from rl_garden.hyperparameters.cql import (
        CalQLParams, CQLParams, CQLRolloutParams, Off2OnCalQLParams, WSRLParams,
    )
    from rl_garden.hyperparameters import fql
    from rl_garden.hyperparameters.iql import IQLParams, Off2OnIQLParams
    from rl_garden.hyperparameters.spot import Off2OnSPOTParams

    return [(cls, IQLParams, Off2OnIQLParams) for cls in IQL_CLASSES] + [
        (cls, SPOTParams, Off2OnSPOTParams) for cls in (SPOT, _SPOTRolloutTrainingShell, Off2OnSPOT)] + [
        (cls, CQLParams, CQLRolloutParams) for cls in (CQL, _CQLRolloutTrainingShell)] + [
        (cls, CalQLParams, WSRLParams) for cls in (CalQL, _CalQLRolloutTrainingShell, WSRL)] + [
        (Off2OnCalQL, CalQLParams, Off2OnCalQLParams)] + [
        (cls, getattr(fql, offline), getattr(fql, rollout))
        for offline, rollout, classes in (
            ("FQLReferenceParams", "Off2OnFQLParams", (FQL, Off2OnFQL)),
            ("FloQParams", "Off2OnFloQParams", (FloQ, _FloQRolloutTrainingShell, Off2OnFloQ)),
            ("FINOParams", "Off2OnFINOParams", (FINO, _FINORolloutTrainingShell, Off2OnFINO)),
            ("FACParams", "Off2OnFACParams", (FAC, _FACRolloutTrainingShell, Off2OnFAC)),
            ("ValueFlowsParams", "Off2OnValueFlowsParams",
             (ValueFlows, _ValueFlowsRolloutTrainingShell, Off2OnValueFlows)),
            # ACFQL has no offline class; it refuses the offline schema of the core it builds on.
            ("FQLReferenceParams", "ACFQLParams", (ACFQL,)))
        for cls in classes]


@pytest.mark.parametrize("cls,offline_params,rollout_params", _offline_and_rollout_schemas(),
                         ids=lambda value: getattr(value, "__name__", None))
def test_rollout_and_offline_classes_reject_each_others_schema(cls, offline_params, rollout_params):
    """No adapter between the two loop bases: each class takes only its own schema."""
    own, other = ((offline_params, rollout_params) if issubclass(cls.params_class, OfflineParams)
                  else (rollout_params, offline_params))
    assert cls.params_class is own
    with pytest.raises(TypeError, match=f"params must be a {own.__name__}, got {other.__name__}"):
        cls(_state_env(), params=other(net_arch=(32, 32)), device="cpu",
            buffer_device="cpu", std_log=False)


@pytest.mark.parametrize("cls", (RecurrentSAC, TransformerSAC), ids=lambda cls: cls.__name__)
@pytest.mark.parametrize("style", ["keyword", "params", "override"])
def test_sequence_sac_rejects_integer_utd_for_every_construction_style(cls, style):
    small = dict(CLASS_FAMILY[cls].small)
    kwargs = {
        "keyword": {**small, "utd": 2.0},
        "params": {"params": cls.params_class(**small, utd=2.0)},
        "override": {"params": cls.params_class(**small), "utd": 2.0},
    }[style]
    with pytest.raises(ValueError, match="does not support integer-valued utd > 1"):
        construct(cls, _sac_env, **kwargs)
    agent = construct(cls, _sac_env, **small, utd=1.5)
    assert agent.utd == 1.5


@pytest.mark.parametrize("style", ["keyword", "run"])
def test_sac_mmap_dir_is_checked_against_the_run_setting(style, tmp_path):
    kwargs = ({"save_replay_buffer": True} if style == "keyword"
              else {"run": SAC.run_class(save_replay_buffer=True)})
    with pytest.raises(ValueError, match="mmap replay buffers cannot be embedded"):
        construct(SAC, _sac_env, mmap_dir=tmp_path / "buffer", **CLASS_FAMILY[SAC].small, **kwargs)


def test_acrlpd_keeps_the_input_snapshot_after_deriving_the_entropy_target():
    small = CLASS_FAMILY[ACRLPD].small
    params = ACRLPD.params_class(**small)
    agent = construct(ACRLPD, _sac_env, params=params)
    assert agent.params == params and agent.params.target_entropy == "auto"
    assert agent.target_entropy_arg != "auto"
    assert agent._checkpoint_metadata()["target_entropy"] == agent.target_entropy_arg


def test_a_name_cannot_be_a_hyperparameter_and_a_run_setting():
    from types import SimpleNamespace

    from rl_garden.algorithms.base_algorithm import BaseAlgorithm
    from rl_garden.algorithms.off_policy import OffPolicyAlgorithm
    from rl_garden.algorithms.offline import OfflineRLAlgorithm
    from rl_garden.hyperparameters.loop import OffPolicyParams, OffPolicyRun

    @dataclasses.dataclass
    class RunWithGamma(OffPolicyRun):
        gamma: float = 0.4

    agent = SimpleNamespace(params_class=OffPolicyParams, run_class=RunWithGamma)
    with pytest.raises(TypeError, match="both declare gamma"):
        BaseAlgorithm._resolve_inputs(agent, None, None, {})
    # The loop base constructors resolve through the same check.
    for base in (OffPolicyAlgorithm, OfflineRLAlgorithm):
        class Shared(_bare_loop_class(base)):
            run_class = RunWithGamma

        with pytest.raises(TypeError, match="both declare gamma"):
            Shared(_state_env(), device="cpu")


FIXING_CLASSES = (BC, DAgger, FlowBC, MeanFlowBC, *CHUNK_BC_CLASSES, *SKILL_CLASSES)


@pytest.mark.parametrize("key", [("offline", "bc"), ("offline", "bppo"), ("offline", "opal"),
                                 ("offline", "hilp"), ("offline", "diffusion_bc"),
                                 ("online", "dagger"), ("offline", "iql"), ("offline", "rebrac"),
                                 ("offline", "spot"), ("offline", "edac"), ("offline", "cql"),
                                 ("offline", "calql"), ("offline", "fql"), ("offline", "fino"),
                                 ("offline", "floq"), ("offline", "value_flows"),
                                 *(("offline", name) for name in ("qam", "qgf", "bcq", "plas", "idql")),
                                 *(("offline", name) for name in ("tdmpc2_multitask", "pwm", "rssm_pretrain"))],
                         ids="/".join)
def test_offline_shaped_args_as_params_carry_loop_values_and_no_run_settings(key):
    entry = ENTRIES[key]
    cls = entry.algorithm_cls()
    family = CLASS_FAMILY[cls]
    params = entry.args_cls()
    for name, value in family.small.items():
        setattr(params, name, value)
    params.gamma = 0.91
    params.offline_sampling = "without_replace"
    params.log_freq = 3
    params.seed = 5
    agent = construct(cls, family.env, params=params)
    assert agent.gamma == bound_loop_value(agent, "gamma", 0.91)
    assert agent.offline_sampling == bound_loop_value(agent, "offline_sampling", "without_replace")
    assert (agent.params.gamma, agent.params.offline_sampling) == (0.91, "without_replace")
    run_defaults = cls.run_class()
    assert (agent.log_freq, agent.seed) == (run_defaults.log_freq, run_defaults.seed)
    assert type(agent.params) is cls.params_class


@pytest.mark.parametrize("style", ["keyword", "params", "override"])
@pytest.mark.parametrize("cls", FIXING_CLASSES, ids=lambda cls: cls.__name__)
def test_fixed_loop_and_run_inputs_are_accepted_and_bound_to_the_fixed_value(cls, style):
    family = CLASS_FAMILY[cls]
    # Every value differs from the one a fixing class binds (the buffer device is only a name
    # here: a class that fixes it never builds a device from the caller's value).
    given = dict(gamma=0.5, offline_sampling="without_replace", buffer_size=7,
                 eval_freq=9, save_replay_buffer=True,
                 buffer_device="cuda" if cls in FIXED_RUN_VALUES else "cpu")
    loop = {name: given[name] for name in ("gamma", "offline_sampling", "buffer_size")}
    run = {name: given[name] for name in given if name not in loop}
    small = dict(family.small)
    operational = dict(device="cpu", std_log=False)
    kwargs = {
        "keyword": {**small, **given},
        "params": {"params": cls.params_class(**{**small, **loop}),
                   "run": cls.run_class(**operational, **run)},
        "override": {"params": cls.params_class(**small),
                     "run": cls.run_class(**operational), **given},
    }[style]
    agent = construct(cls, family.env, **kwargs)
    for name, value in loop.items():
        assert getattr(agent, name) == bound_loop_value(agent, name, value)
        assert agent._checkpoint_metadata()[name] == getattr(agent, name)
        assert getattr(agent.params, name) == value
    for name, value in run.items():
        actual = str(agent.buffer_device) if name == "buffer_device" else getattr(agent, name)
        assert actual == bound_run_value(agent, name, value)
    if issubclass(cls, HILP):
        assert agent.gamma == agent.discount


@pytest.mark.parametrize("cls", CHUNK_BC_CLASSES + SKILL_CLASSES, ids=lambda cls: cls.__name__)
def test_standalone_classes_do_not_build_or_save_a_replay_buffer(cls):
    agent = construct(cls, CLASS_FAMILY[cls].env, **CLASS_FAMILY[cls].small)
    assert (agent.buffer_size, str(agent.buffer_device), agent.offline_sampling) == (
        1, "cpu", "with_replace")
    assert (agent.eval_freq, agent.save_replay_buffer) == (0, False)
    assert getattr(agent, "replay_buffer", None) is None
    assert agent._checkpoint_includes_replay_buffer() is False
    assert agent._sidecar_buffers() == ()


def test_dagger_floors_its_unused_replay_buffer_at_the_environment_count():
    small = CLASS_FAMILY[DAgger].small
    for given, expected in ((1, 3), (0, 3), (2, 3), (32, 32)):
        agent = construct(DAgger, _FakeEnv, **{**small, "buffer_size": given})
        assert agent.buffer_size == expected
        assert agent.params.buffer_size == given
        assert agent._checkpoint_metadata()["buffer_size"] == expected
    assert DAgger.params_class().buffer_size == 1


def test_bppo_family_evaluates_ten_episodes_unless_told_otherwise():
    from rl_garden.hyperparameters.bppo import BPPORun
    from rl_garden.hyperparameters.loop import OfflineRun

    assert OfflineRun().num_eval_episodes == 100
    assert {cls.run_class for cls in BPPO_CLASSES} == {BPPORun}
    assert BPPORun().num_eval_episodes == 10
    assert {f.name: getattr(BPPORun(), f.name) for f in dataclasses.fields(OfflineRun)
            if f.name != "num_eval_episodes"} == {
        f.name: getattr(OfflineRun(), f.name) for f in dataclasses.fields(OfflineRun)
        if f.name != "num_eval_episodes"}
    for cls in BPPO_CLASSES:
        small = CLASS_FAMILY[cls].small
        assert construct(cls, CLASS_FAMILY[cls].env, **small).num_eval_episodes == 10
        assert construct(cls, CLASS_FAMILY[cls].env, **small,
                         num_eval_episodes=4).num_eval_episodes == 4
    # The entries keep their command-line value, which reaches the constructor as before.
    for name in ("bppo", "unio4", "unio4_ope"):
        entry = ENTRIES["offline", name]
        _, _, captured = capture_builder("offline", name, entry)
        assert captured["kwargs"]["num_eval_episodes"] == entry.args_cls().num_eval_episodes == 100


GAINED_LOOP_FLAGS = [
    *(("offline", name, ("gamma",)) for name in ("bc", "flow_bc", "mean_flow_bc")),
    *(("offline", name, ("buffer_size", "gamma", "offline_sampling"))
      for name in ("diffusion_bc", "consistency_distill_bc", "a2a_bc", "hilp", "opal")),
    ("online", "dagger", ("buffer_size", "gamma", "offline_sampling")),
    ("off2on", "spot", ("bootstrap_at_done",)),
    ("offline", "wsrl", ("bootstrap_at_done",)),
    *(("off2on", name, ("bootstrap_at_done",)) for name in FQL_OFF2ON_NAMES if name != "fql"),
]


@pytest.mark.parametrize("phase,name,fields", GAINED_LOOP_FLAGS,
                         ids=[f"{phase}/{name}" for phase, name, _ in GAINED_LOOP_FLAGS])
def test_gained_loop_flags_parse_default_to_the_class_value_and_reach_the_builder(phase, name, fields):
    entry = ENTRIES[phase, name]
    defaults = entry.algorithm_cls().params_class()
    registry = importlib.import_module(f"rl_garden.training.{phase}.registry").registry
    samples = {"buffer_size": ("7", 7), "gamma": ("0.5", 0.5),
               "offline_sampling": ("without_replace", "without_replace"),
               "bootstrap_at_done": ("always", "always")}
    for field in fields:
        flag = "--" + field.replace("_", "-")
        text, expected = samples[field]
        assert getattr(entry.args_cls(), field) == getattr(defaults, field)
        assert getattr(registry.parse_args([name, flag, text]), field) == expected
        args = entry.args_cls()
        setattr(args, field, expected)
        _, _, captured = capture_builder(phase, name, entry, args=args)
        assert captured["kwargs"][field] == expected
    with pytest.raises(SystemExit) as error:
        registry.parse_args([name, "--gamma", "not-a-number"])
    assert error.value.code == 2


def test_off2on_spot_gained_bootstrap_flag_rejects_an_unknown_mode():
    from rl_garden.training.off2on.registry import registry

    assert ENTRIES["off2on", "spot"].args_cls().bootstrap_at_done == "truncated"
    assert registry.parse_args(["spot"]).bootstrap_at_done == "truncated"
    with pytest.raises(SystemExit) as error:
        registry.parse_args(["spot", "--bootstrap-at-done", "bogus"])
    assert error.value.code == 2


def test_offline_wsrl_gained_learning_starts_defaults_to_the_value_its_builder_forced():
    from rl_garden.training.offline.registry import registry

    entry = ENTRIES["offline", "wsrl"]
    assert WSRL.params_class().learning_starts == 4_000
    assert entry.args_cls().learning_starts == 0
    _, _, captured = capture_builder("offline", "wsrl", entry)
    assert captured["kwargs"]["learning_starts"] == 0
    args = registry.parse_args(["wsrl", "--learning-starts", "7"])
    assert args.learning_starts == 7
    _, _, captured = capture_builder("offline", "wsrl", entry, args=args)
    assert captured["kwargs"]["learning_starts"] == 7
    with pytest.raises(SystemExit) as error:
        registry.parse_args(["wsrl", "--bootstrap-at-done", "bogus"])
    assert error.value.code == 2


def test_calql_rollout_classes_take_the_evaluation_episode_count_as_a_run_setting():
    from rl_garden.hyperparameters.cql import CalQLRolloutRun
    from rl_garden.hyperparameters.loop import OffPolicyRun

    assert _CQLRolloutTrainingShell.run_class is OffPolicyRun
    assert {cls.run_class for cls in (_CalQLRolloutTrainingShell, WSRL, Off2OnCalQL)} == {
        CalQLRolloutRun}
    assert CalQLRolloutRun().num_eval_episodes is None
    assert {f.name: getattr(CalQLRolloutRun(), f.name) for f in dataclasses.fields(OffPolicyRun)} == {
        f.name: getattr(OffPolicyRun(), f.name) for f in dataclasses.fields(OffPolicyRun)}
    for cls in (_CalQLRolloutTrainingShell, WSRL, Off2OnCalQL):
        assert "num_eval_episodes" not in inspect.signature(cls).parameters
        assert construct(cls, _offline_sac_env, **CQL_SMALL).num_eval_episodes is None
        assert construct(cls, _offline_sac_env, **CQL_SMALL,
                         num_eval_episodes=4).num_eval_episodes == 4
    with pytest.raises(TypeError, match="unexpected keyword argument.*num_eval_episodes"):
        construct(_CQLRolloutTrainingShell, _offline_sac_env, **CQL_SMALL, num_eval_episodes=4)


@pytest.mark.parametrize("name", ["diffusion_bc", "consistency_distill_bc", "a2a_bc", "hilp", "opal"])
def test_standalone_builder_extras_win_over_a_params_field(name):
    from unittest.mock import patch

    from gymnasium import spaces

    from rl_garden.algorithms.offline import OfflineEnvSpec

    entry = ENTRIES["offline", name]
    env_spec = OfflineEnvSpec(spaces.Box(-1.0, 1.0, (4,)), spaces.Box(-1.0, 1.0, (2,)))
    if name == "a2a_bc":
        env_spec = _a2a_env(4, 2)
    captured = {}
    with patch("rl_garden.training.inspection.construct_agent",
               lambda target, **kwargs: captured.update(kwargs)):
        entry.build_agent(entry.args_cls(), env_spec, None, None, algorithm_cls=object,
                          batch_size=3, checkpoint_dir="elsewhere")
    assert captured["batch_size"] == 3 and captured["checkpoint_dir"] == "elsewhere"


@pytest.mark.parametrize("name", FQL_OFF2ON_NAMES)
def test_fql_family_off2on_builders_take_the_online_evaluation_cadence(name):
    from rl_garden.training.off2on.registry import registry

    entry = ENTRIES["off2on", name]
    for flags, expected in (([], 0), (["--online-eval-freq", "17", "--eval-freq", "9"], 17)):
        args = registry.parse_args([name, *flags])
        _, _, captured = capture_builder("off2on", name, entry, args=args)
        assert captured["kwargs"]["eval_freq"] == expected


@pytest.mark.parametrize("name", [name for name in FQL_OFF2ON_NAMES if name != "fql"])
def test_fql_family_gained_bootstrap_flag_rejects_an_unknown_mode(name):
    from rl_garden.training.off2on.registry import registry

    assert ENTRIES["off2on", name].args_cls().bootstrap_at_done == "truncated"
    assert registry.parse_args([name]).bootstrap_at_done == "truncated"
    with pytest.raises(SystemExit) as error:
        registry.parse_args([name, "--bootstrap-at-done", "bogus"])
    assert error.value.code == 2


def test_off2on_fql_takes_its_evaluation_cadence_and_episode_count_as_run_settings():
    from rl_garden.hyperparameters.fql import Off2OnFQLRun
    from rl_garden.hyperparameters.loop import OffPolicyParams, OffPolicyRun

    assert Off2OnFQL.run_class is Off2OnFQLRun and issubclass(Off2OnFQLRun, OffPolicyRun)
    assert (Off2OnFQLRun().eval_freq, Off2OnFQLRun().num_eval_episodes) == (0, None)
    assert {f.name: getattr(Off2OnFQLRun(), f.name) for f in dataclasses.fields(OffPolicyRun)
            if f.name != "eval_freq"} == {
        f.name: getattr(OffPolicyRun(), f.name) for f in dataclasses.fields(OffPolicyRun)
        if f.name != "eval_freq"}
    assert not {"eval_freq", "num_eval_episodes"} & inspect.signature(Off2OnFQL).parameters.keys()
    agent = construct(Off2OnFQL, _state_env, **FQL_SMALL)
    assert (agent.eval_freq, agent.num_eval_episodes) == (0, None)
    agent = construct(Off2OnFQL, _state_env, **FQL_SMALL, num_eval_episodes=4, eval_freq=6)
    assert (agent.eval_freq, agent.num_eval_episodes) == (6, 4)
    # The other rollout classes of the family keep the off-policy run settings.
    assert {cls.run_class for cls in FQL_CLASSES if issubclass(cls.params_class, OffPolicyParams)
            and cls is not Off2OnFQL} == {OffPolicyRun}
    with pytest.raises(TypeError, match="unexpected keyword argument.*num_eval_episodes"):
        construct(Off2OnFloQ, _state_env, **FQL_SMALL, num_eval_episodes=4)


def _params_classes_with_a_loop_schema():
    from rl_garden.hyperparameters.loop import OffPolicyParams

    algorithm_classes = [entry.algorithm_cls() for entry in ENTRIES.values()] + list(CLASS_FAMILY)
    params_classes = {cls.params_class for cls in algorithm_classes if cls.params_class is not None}
    # Every schema on the way up counts: an intermediate schema and the loop bases themselves
    # are public classes too.
    loop_schemas = {base for cls in params_classes for base in cls.__mro__
                    if dataclasses.is_dataclass(base)
                    and issubclass(base, (OffPolicyParams, OfflineParams, OnPolicyParams))}
    return sorted(loop_schemas, key=lambda cls: cls.__name__)


LOOP_PARAMS_CLASSES = _params_classes_with_a_loop_schema()


def _loop_field_names(params_class):
    from rl_garden.hyperparameters.loop import OffPolicyParams

    return {f.name for base in (OffPolicyParams, OfflineParams, OnPolicyParams)
            if issubclass(params_class, base) for f in dataclasses.fields(base)}


def test_every_loop_schema_is_covered_by_the_keyword_only_contract():
    assert len(LOOP_PARAMS_CLASSES) > 40
    assert {"SACParams", "QAMParams", "IQLParams", "Off2OnFQLParams", "WSRLParams",
            "DAggerParams", "FlashSACParams", "SequenceSACParams", "CQLRolloutParams",
            "TDMPC2Params", "TDMPC2MultitaskParams", "DreamerV3Params", "NCRLParams",
            "SuperMimicParams", "PWMParams", "RSSMPretrainParams",
            "PPOParams", "RecurrentPPOParams", "TransformerPPOParams", "GAILParams",
            "ChainPPOCoreParams", "DPPOParams", "FlowPPOParams", "DiffusionCMDistillOnlineParams",
            "PolicyDistillationParams",
            "OffPolicyParams", "OfflineParams", "OnPolicyParams"} <= {
        cls.__name__ for cls in LOOP_PARAMS_CLASSES}


@pytest.mark.parametrize("params_class", LOOP_PARAMS_CLASSES, ids=lambda cls: cls.__name__)
def test_loop_fields_are_keyword_only_and_positional_arguments_bind_the_classes_own_fields(params_class):
    loop_names = _loop_field_names(params_class)
    parameters = inspect.signature(params_class).parameters
    keyword_only = {name for name, p in parameters.items() if p.kind is inspect.Parameter.KEYWORD_ONLY}
    assert loop_names <= keyword_only
    assert keyword_only == loop_names
    own_names = [f.name for f in dataclasses.fields(params_class) if f.name not in loop_names]
    assert [name for name, p in parameters.items()
            if p.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD] == own_names
    marker = object()
    if not own_names:  # a loop base: nothing can be given by position
        with pytest.raises(TypeError):
            params_class(marker)
        return
    built = params_class(marker)
    assert getattr(built, own_names[0]) is marker
    defaults = params_class()
    assert all(getattr(built, f.name) == getattr(defaults, f.name)
               for f in dataclasses.fields(params_class) if f.name != own_names[0])


def test_positional_binding_of_classes_whose_loop_fields_were_inherited_ahead_of_their_own():
    from rl_garden.hyperparameters.iql import IQLParams
    from rl_garden.hyperparameters.qam import QAMParams
    from rl_garden.hyperparameters.sac import SACParams

    qam = QAMParams(0.02, 0.001, 0.002)
    assert (qam.tau, qam.actor_lr, qam.critic_lr) == (0.02, 0.001, 0.002)
    assert (qam.buffer_size, qam.batch_size) == (QAMParams().buffer_size, QAMParams().batch_size)
    iql = IQLParams(0.1, True, "cosine")
    assert (iql.weight_decay, iql.use_adamw, iql.lr_schedule) == (0.1, True, "cosine")
    assert iql.gamma == IQLParams().gamma
    sac = SACParams(0.1, True, "cosine", 10, 20, 0.5, 1.0, 3)
    assert (sac.weight_decay, sac.use_adamw, sac.lr_schedule, sac.lr_warmup_steps, sac.lr_decay_steps,
            sac.lr_min_ratio, sac.grad_clip_norm, sac.nstep) == (0.1, True, "cosine", 10, 20, 0.5, 1.0, 3)
    assert (sac.buffer_size, sac.batch_size) == (SACParams().buffer_size, SACParams().batch_size)
    with pytest.raises(TypeError):
        SACParams(*range(40))


def test_tdmpc2_params_positional_arguments_after_the_loop_owned_tau_bind_one_field_earlier():
    from rl_garden.hyperparameters.tdmpc2 import TDMPC2CoreParams, TDMPC2MultitaskParams, TDMPC2Params

    core = [f.name for f in dataclasses.fields(TDMPC2CoreParams)]
    before_tau = [getattr(TDMPC2CoreParams(), name) for name in core[:core.index("tau")]]
    single_task = TDMPC2Params(*before_tau, 0.7)
    assert (single_task.rho, single_task.tau) == (0.7, TDMPC2Params().tau)
    # The offline loop schema has no tau: the multitask schema keeps the core's positional slot.
    multitask = TDMPC2MultitaskParams(*before_tau, 0.07)
    assert (multitask.tau, multitask.rho) == (0.07, TDMPC2MultitaskParams().rho)


# The inputs a caller could change at the commit before the model-based classes took their loop
# inputs from Params and run objects, with that commit's constructor defaults.
MODEL_BASED_CHANGEABLE_DEFAULTS = {
    TDMPC2: ({"buffer_size": 1_000_000, "batch_size": 256, "tau": 0.01}, {}),
    DreamerV3: ({"buffer_size": 1_000_000, "batch_size": 16, "learning_starts": 1_024}, {}),
    NCRL: ({"buffer_size": 250_000, "batch_size": 16, "learning_starts": None},
           {"eval_freq": 5_000, "num_eval_steps": 500}),
    SuperMimic: ({"buffer_size": None, "learning_starts": None, "gamma": 0.99},
                 {"eval_freq": 0, "num_eval_steps": 1_000}),
    TDMPC2Multitask: ({"buffer_size": 1_000_000, "batch_size": 256, "tau": 0.01}, {}),
    PWM: ({"buffer_size": 1_000_000, "batch_size": 512, "gamma": 0.99},
          {"eval_freq": 0, "num_eval_steps": 1_000, "num_eval_episodes": 10}),
    RSSMPretrain: ({"batch_size": 32}, {"buffer_device": "cuda"}),
}
BASE_RUN_DEFAULTS = {"seed": 1, "device": "auto", "buffer_device": "cuda", "std_log": True,
                     "log_freq": 1_000, "eval_freq": 25, "num_eval_steps": 50, "checkpoint_dir": None,
                     "checkpoint_freq": 0, "save_replay_buffer": False, "save_final_checkpoint": True}


@pytest.mark.parametrize("cls", list(MODEL_BASED_CHANGEABLE_DEFAULTS), ids=lambda cls: cls.__name__)
def test_model_based_classes_take_loop_and_run_inputs_from_their_schemas(cls):
    from rl_garden.hyperparameters.loop import OffPolicyParams, OffPolicyRun

    loop_base = OfflineParams if issubclass(cls.params_class, OfflineParams) else OffPolicyParams
    assert issubclass(cls.params_class, loop_base) and issubclass(cls.run_class, OffPolicyRun)
    loop_names = {f.name for f in dataclasses.fields(loop_base)}
    run_names = {f.name for f in dataclasses.fields(cls.run_class)}
    assert not inspect.signature(cls).parameters.keys() & (loop_names | run_names)
    loop_defaults, run_defaults = MODEL_BASED_CHANGEABLE_DEFAULTS[cls]
    params, run = cls.params_class(), cls.run_class()
    assert {name: getattr(params, name) for name in loop_defaults} == loop_defaults
    expected_run = {**BASE_RUN_DEFAULTS, **({"eval_freq": 0} if loop_base is OfflineParams else {}),
                    **run_defaults}
    assert {name: getattr(run, name) for name in expected_run} == expected_run


def _bound(agent, value):
    return value(agent) if callable(value) else value


# Per class: (loop inputs the class fixes or derives, the values it binds instead,
#             run settings it fixes, the values it binds instead, (steps_per_env, gradient steps)).
FIXED_AND_DERIVED_INPUTS = {
    # episode_length 8 and seed_steps 16 (construct): discount clamped at discount_min.
    TDMPC2: (dict(gamma=0.5, learning_starts=7, training_freq=24, utd=0.75, bootstrap_at_done="always"),
             dict(gamma=0.95, learning_starts=16, training_freq=1, utd=1, bootstrap_at_done="truncated"),
             {}, {}, (1, 1)),
    # train_ratio 512 over batch_size 4 x batch_length 6, one environment.
    DreamerV3: (dict(gamma=0.5, tau=0.5, training_freq=24, utd=0.75, bootstrap_at_done="always"),
                dict(gamma=0.8, tau=0.01, training_freq=1, utd=512.0 / 24, bootstrap_at_done="truncated"),
                {}, {}, (1, 21)),
    # train_ratio 256; learning_starts None waits ten 10-step episodes.
    NCRL: (dict(gamma=0.5, tau=0.5, training_freq=24, utd=0.75, bootstrap_at_done="always",
                learning_starts=None),
           dict(gamma=0.8, tau=0.01, training_freq=1, utd=256.0 / 24, bootstrap_at_done="truncated",
                learning_starts=100),
           {}, {}, (1, 11)),
    # Four environments, wm_batch_size 4, wm_window 2, one world-model batch, replay_ratio 16.
    SuperMimic: (dict(batch_size=24, tau=0.5, training_freq=24, utd=0.75, bootstrap_at_done="always",
                      buffer_size=None, learning_starts=None),
                 dict(batch_size=4, tau=0.01, training_freq=4, utd=(4 * 16.0 / (1 * 4 * 3)) / 4,
                      bootstrap_at_done="truncated", buffer_size=4_000, learning_starts=16),
                 {}, {}, (1, 1)),
    TDMPC2Multitask: (dict(gamma=0.5, offline_sampling="without_replace"),
                      dict(gamma=0.99, offline_sampling="with_replace"),
                      dict(buffer_device="cuda", eval_freq=9, num_eval_steps=13, num_eval_episodes=3),
                      dict(buffer_device="cpu", eval_freq=0, num_eval_steps=50, num_eval_episodes=100),
                      None),
    PWM: (dict(offline_sampling="without_replace"), dict(offline_sampling="with_replace"),
          dict(buffer_device="cuda"), dict(buffer_device="cpu"), None),
    RSSMPretrain: (dict(buffer_size=7, gamma=0.5, offline_sampling="without_replace"),
                   dict(buffer_size=lambda agent: agent.replay_buffer.num_steps, gamma=0.99,
                        offline_sampling="with_replace"),
                   dict(eval_freq=9, num_eval_steps=13, num_eval_episodes=3, save_replay_buffer=True),
                   dict(eval_freq=0, num_eval_steps=50, num_eval_episodes=100, save_replay_buffer=False),
                   None),
}


@pytest.mark.parametrize("style", ["keyword", "params", "override"])
@pytest.mark.parametrize("cls", list(FIXED_AND_DERIVED_INPUTS), ids=lambda cls: cls.__name__)
def test_model_based_fixed_and_derived_inputs_are_accepted_and_bound_to_the_class_value(cls, style):
    given_loop, bound_loop, given_run, bound_run, cadence = FIXED_AND_DERIVED_INPUTS[cls]
    family = CLASS_FAMILY[cls]
    small = dict(family.small)
    operational = {"device": "cpu", "std_log": False, "buffer_device": "cpu", **given_run}
    kwargs = {
        "keyword": {**small, **given_loop, **operational},
        "params": {"params": cls.params_class(**{**small, **given_loop}),
                   "run": cls.run_class(**operational)},
        "override": {"params": cls.params_class(**small),
                     "run": cls.run_class(device="cpu", std_log=False, buffer_device="cpu"),
                     **given_loop, **given_run},
    }[style]
    agent = construct(cls, family.env, **kwargs)
    metadata = agent._checkpoint_metadata()
    for name, value in bound_loop.items():
        expected, actual = _bound(agent, value), getattr(agent, name)
        assert actual == (pytest.approx(expected) if isinstance(expected, float) else expected), name
        assert type(actual) is type(expected), name
        assert metadata[name] == actual
        assert getattr(agent.params, name) == given_loop[name]
    for name, value in bound_run.items():
        assert getattr(agent, name) == value, name
    if cadence is not None:
        assert (agent.steps_per_env, agent.grad_steps_per_iteration) == cadence


@pytest.mark.parametrize("style", ["keyword", "run"])
def test_ncrl_rejects_replay_checkpointing_from_either_input(style):
    kwargs = ({"save_replay_buffer": True} if style == "keyword"
              else {"run": NCRL.run_class(save_replay_buffer=True, device="cpu", buffer_device="cpu",
                                          std_log=False)})
    with pytest.raises(NotImplementedError, match="does not checkpoint its replay buffer"):
        construct(NCRL, None, **CLASS_FAMILY[NCRL].small, **kwargs)


def test_supermimic_builder_extra_parameter_wins():
    from rl_garden.training.online.entrypoints.supermimic import build_supermimic

    class Record:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    args = ENTRIES["online", "supermimic"].args_cls()
    agent = build_supermimic(args, None, None, None, None, algorithm_cls=Record,
                             gamma=0.5, buffer_size=64, eval_freq=3)
    assert (agent.kwargs["gamma"], agent.kwargs["buffer_size"], agent.kwargs["eval_freq"]) == (0.5, 64, 3)


def test_pwm_builder_sizes_the_buffer_from_the_task_layout():
    entry = ENTRIES["offline", "pwm"]
    args = entry.args_cls()
    args.buffer_size = 999
    _, _, captured = capture_entry_builder(("offline", "pwm"), entry, args)
    assert captured["kwargs"]["buffer_size"] == PWM_LAYOUT["buffer_size"]


# The on-policy base constructor's defaults at the commit before its loop inputs became
# Params and run objects.
HEAD_ON_POLICY_LOOP_DEFAULTS = {"num_steps": 50, "gamma": 0.8, "gae_lambda": 0.9,
                                "finite_horizon_gae": False, "bootstrap_at_done": "truncated"}
HEAD_ON_POLICY_RUN_DEFAULTS = {"seed": 1, "device": "auto", "std_log": True, "log_freq": 1_000,
                               "eval_freq": 25, "num_eval_steps": 50, "checkpoint_dir": None,
                               "checkpoint_freq": 0, "save_final_checkpoint": True}


def test_on_policy_loop_schemas_keep_the_base_constructor_defaults():
    from rl_garden.algorithms.on_policy import OnPolicyAlgorithm
    from rl_garden.hyperparameters.loop import OffPolicyRun

    assert dataclasses.asdict(OnPolicyParams()) == HEAD_ON_POLICY_LOOP_DEFAULTS
    assert dataclasses.asdict(OnPolicyRun()) == HEAD_ON_POLICY_RUN_DEFAULTS
    assert get_type_hints(OnPolicyParams)["bootstrap_at_done"] == Literal["always", "never", "truncated"]
    assert not issubclass(OnPolicyRun, OffPolicyRun)
    assert (OnPolicyAlgorithm.params_class, OnPolicyAlgorithm.run_class) == (OnPolicyParams, OnPolicyRun)
    parameters = inspect.signature(OnPolicyAlgorithm).parameters
    assert list(parameters) == ["env", "eval_env", "logger", "params", "run", "overrides"]
    assert [name for name, p in parameters.items() if p.kind is p.POSITIONAL_OR_KEYWORD] == [
        "env", "eval_env"]


def _bare_on_policy_class():
    from rl_garden.algorithms.on_policy import OnPolicyAlgorithm

    class BareOnPolicy(OnPolicyAlgorithm):
        """A stand-in subclass with neither a constructor nor a schema of its own."""

        def _setup_model(self):
            pass

        def train(self):
            return {}

    return BareOnPolicy


def test_bare_on_policy_subclass_takes_flat_keywords_and_objects():
    bare = _bare_on_policy_class()
    env = _ppo_env()
    agent = bare(env, num_steps=4, device="cpu")
    assert (agent.num_steps, agent.batch_size, str(agent.device)) == (4, 4 * env.num_envs, "cpu")
    assert {name: getattr(agent, name) for name in HEAD_ON_POLICY_LOOP_DEFAULTS if name != "num_steps"} == {
        name: value for name, value in HEAD_ON_POLICY_LOOP_DEFAULTS.items() if name != "num_steps"}
    assert {name: getattr(agent, name) for name in HEAD_ON_POLICY_RUN_DEFAULTS
            if name not in ("seed", "device")} == {
        name: value for name, value in HEAD_ON_POLICY_RUN_DEFAULTS.items()
        if name not in ("seed", "device")}
    assert agent.seed == 1
    params = OnPolicyParams(num_steps=6, gamma=0.7, bootstrap_at_done="always")
    run = OnPolicyRun(seed=3, device="cpu", eval_freq=9, std_log=False)
    for agent in (bare(env, params=params, run=run),
                  bare(env, params=OnPolicyParams(), run=OnPolicyRun(), num_steps=6, gamma=0.7,
                       bootstrap_at_done="always", seed=3, device="cpu", eval_freq=9, std_log=False)):
        assert (agent.num_steps, agent.gamma, agent.bootstrap_at_done) == (6, 0.7, "always")
        assert (agent.seed, str(agent.device), agent.eval_freq, agent.std_log) == (3, "cpu", 9, False)
        assert agent._checkpoint_metadata() == {
            "seed": 3, "device": "cpu", "num_steps": 6, "gamma": 0.7, "gae_lambda": 0.9,
            "finite_horizon_gae": False, "bootstrap_at_done": "always"}
    # A keyword wins over the object it conflicts with; the caller's objects stay as they were.
    agent = bare(env, params=params, run=run, num_steps=8, eval_freq=4)
    assert (agent.num_steps, agent.eval_freq) == (8, 4)
    assert (params.num_steps, run.eval_freq) == (6, 9)


def test_bare_on_policy_subclass_rejects_unknown_and_positional_inputs_and_validates():
    bare = _bare_on_policy_class()
    with pytest.raises(TypeError) as error:
        bare(_ppo_env(), device="cpu", unknown_input=1, buffer_size=3)
    assert str(error.value) == "unexpected keyword argument(s): buffer_size, unknown_input"
    with pytest.raises(TypeError):
        bare(_ppo_env(), None, 4)
    with pytest.raises(TypeError, match="params must be a OnPolicyParams"):
        bare(_ppo_env(), params=dataclasses.make_dataclass("Other", [("num_steps", int, 4)])())
    for kwargs in ({"num_steps": 0}, {"params": OnPolicyParams(num_steps=0)}):
        with pytest.raises(ValueError, match=r"^num_steps must be positive, got 0\.$"):
            bare(_ppo_env(), device="cpu", **kwargs)
    with pytest.raises(AssertionError):
        bare(_ppo_env(), device="cpu", bootstrap_at_done="sometimes")


def test_bare_on_policy_subclass_with_extended_schemas():
    from rl_garden.hyperparameters.loop import loop_field

    @dataclasses.dataclass(kw_only=True)
    class ExtendedParams(OnPolicyParams):
        gamma: float = loop_field(0.95)
        required_learning: int

    @dataclasses.dataclass
    class ExtendedRun(OnPolicyRun):
        eval_freq: int = 21
        extra_run: int = 19

    class Extended(_bare_on_policy_class()):
        params_class = ExtendedParams
        run_class = ExtendedRun

    for inputs in ({"required_learning": 7}, {"params": ExtendedParams(required_learning=7)}):
        agent = Extended(_ppo_env(), device="cpu", extra_run=29, **inputs)
        assert (agent.gamma, agent.num_steps, agent.eval_freq, agent.extra_run) == (0.95, 50, 21, 29)
        # The base binds the schema of a class that has no constructor of its own.
        assert type(agent.params) is ExtendedParams
        assert (agent.required_learning, agent.params.required_learning) == (7, 7)
        metadata = agent._checkpoint_metadata()
        assert (metadata["required_learning"], metadata["gamma"]) == (7, 0.95)
    with pytest.raises(TypeError, match="required_learning"):
        Extended(_ppo_env(), device="cpu")


# The off-policy base constructor's defaults at the commit before its loop inputs became
# Params and run objects (the offline ones are HEAD_OFFLINE_LOOP_DEFAULTS and
# HEAD_OFFLINE_RUN_DEFAULTS above).
HEAD_OFF_POLICY_LOOP_DEFAULTS = {"buffer_size": 1_000_000, "batch_size": 512, "gamma": 0.8,
                                 "tau": 0.01, "learning_starts": 4_000, "training_freq": 64,
                                 "utd": 0.5, "bootstrap_at_done": "truncated"}
HEAD_OFF_POLICY_RUN_DEFAULTS = {"seed": 1, "device": "auto", "buffer_device": "cuda",
                                "std_log": True, "log_freq": 1_000, "eval_freq": 25,
                                "num_eval_steps": 50, "checkpoint_dir": None,
                                "checkpoint_freq": 0, "save_replay_buffer": False,
                                "save_final_checkpoint": True}


def _loop_bases():
    """(base, loop schema, run class, HEAD loop defaults, HEAD run defaults, constructor parameters)."""
    from rl_garden.algorithms.off_policy import OffPolicyAlgorithm
    from rl_garden.algorithms.offline import OfflineRLAlgorithm
    from rl_garden.hyperparameters.loop import OffPolicyParams, OffPolicyRun, OfflineRun

    return {
        "off_policy": (OffPolicyAlgorithm, OffPolicyParams, OffPolicyRun,
                       HEAD_OFF_POLICY_LOOP_DEFAULTS, HEAD_OFF_POLICY_RUN_DEFAULTS,
                       ["env", "eval_env", "logger", "initial_training_phase",
                        "online_episodes_per_iteration", "stats_window_size", "params", "run",
                        "overrides"]),
        "offline": (OfflineRLAlgorithm, OfflineParams, OfflineRun,
                    HEAD_OFFLINE_LOOP_DEFAULTS, HEAD_OFFLINE_RUN_DEFAULTS,
                    ["env", "eval_env", "logger", "params", "run", "overrides"]),
    }


def _bare_loop_class(base):
    class BareLoopAlgorithm(base):
        """A stand-in subclass with neither a constructor nor a schema of its own."""

        def _setup_model(self):
            pass

        def train(self, gradient_steps, compute_info=False):
            return {}

    return BareLoopAlgorithm


LOOP_BASE_NAMES = ("off_policy", "offline")


@pytest.mark.parametrize("name", LOOP_BASE_NAMES)
def test_loop_base_schemas_keep_the_base_constructor_defaults(name):
    base, schema, run_class, loop_defaults, run_defaults, parameter_names = _loop_bases()[name]
    assert dataclasses.asdict(schema()) == loop_defaults
    assert dataclasses.asdict(run_class()) == run_defaults
    assert (base.params_class, base.run_class) == (schema, run_class)
    parameters = inspect.signature(base).parameters
    assert list(parameters) == parameter_names
    # The off-policy base keeps eval_env in its second slot, the offline base by keyword.
    assert [name for name, p in parameters.items() if p.kind is p.POSITIONAL_OR_KEYWORD] == (
        ["env", "eval_env"] if name == "off_policy" else ["env"])


@pytest.mark.parametrize("name", LOOP_BASE_NAMES)
def test_bare_loop_subclass_takes_flat_keywords_and_objects(name):
    base, schema, run_class, loop_defaults, run_defaults, _ = _loop_bases()[name]
    bare = _bare_loop_class(base)
    env = _state_env(2)
    agent = bare(env, buffer_size=32, device="cpu")
    assert (agent.buffer_size, str(agent.device), agent.num_envs) == (32, "cpu", 2)
    assert {n: getattr(agent, n) for n in loop_defaults if n != "buffer_size"} == {
        n: v for n, v in loop_defaults.items() if n != "buffer_size"}
    assert {n: getattr(agent, n) for n in run_defaults if n != "device"} == {
        n: v for n, v in run_defaults.items() if n != "device"}
    # The base binds the schema of a class that has no constructor of its own.
    assert type(agent.params) is schema and agent.params == schema(buffer_size=32)
    if name == "off_policy":
        # 64 // 2 environments and int(64 * 0.5), from the defaults.
        assert (agent.steps_per_env, agent.grad_steps_per_iteration) == (32, 32)
        changed_loop = {"gamma": 0.7, "learning_starts": 5, "training_freq": 8, "utd": 2.0,
                        "bootstrap_at_done": "always"}
        changed_run = {"seed": 3, "device": "cpu", "eval_freq": 9, "std_log": False,
                       "save_replay_buffer": True}
        expected_metadata = {"seed": 3, "device": "cpu", "buffer_size": 1_000_000,
                             "batch_size": 512, "gamma": 0.7, "tau": 0.01, "learning_starts": 5,
                             "training_freq": 8, "utd": 2.0, "bootstrap_at_done": "always",
                             "buffer_device": "cuda"}
    else:
        assert (agent.num_eval_steps, agent.num_eval_episodes) == (50, 100)
        changed_loop = {"gamma": 0.7, "batch_size": 8, "offline_sampling": "without_replace"}
        changed_run = {"seed": 3, "device": "cpu", "eval_freq": 9, "std_log": False,
                       "num_eval_episodes": 4}
        expected_metadata = {"seed": 3, "device": "cpu", "buffer_size": 1_000_000,
                             "batch_size": 8, "gamma": 0.7, "offline_sampling": "without_replace",
                             "buffer_device": "cuda"}
    params, run = schema(**changed_loop), run_class(**changed_run)
    for agent in (bare(env, params=params, run=run),
                  bare(env, params=schema(), run=run_class(), **changed_loop, **changed_run)):
        assert {n: getattr(agent, n) for n in changed_loop} == changed_loop
        assert {n: getattr(agent, n) for n in changed_run if n != "device"} == {
            n: v for n, v in changed_run.items() if n != "device"}
        assert agent.params == params
        assert agent._checkpoint_metadata() == expected_metadata
    if name == "off_policy":
        assert (agent.steps_per_env, agent.grad_steps_per_iteration) == (4, 16)
    # A keyword wins over the object it conflicts with; the caller's objects stay as they were.
    agent = bare(env, params=params, run=run, gamma=0.5, eval_freq=4)
    assert (agent.gamma, agent.eval_freq, agent.params.gamma) == (0.5, 4, 0.5)
    assert (params.gamma, run.eval_freq) == (0.7, 9)


def test_bare_off_policy_subclass_takes_the_plain_base_keywords():
    from rl_garden.algorithms.off_policy import OffPolicyAlgorithm
    from rl_garden.common.training_phase import InitialTrainingPhase

    phase = InitialTrainingPhase(duration_steps=5, update_actor=False, update_critic=False,
                                 update_encoder=False, random_action_prob=0.0)
    bare = _bare_loop_class(OffPolicyAlgorithm)
    agent = bare(_state_env(2), None, device="cpu", initial_training_phase=phase,
                 online_episodes_per_iteration=3, stats_window_size=5)
    assert (agent.initial_training_phase, agent.online_episodes_per_iteration,
            agent.stats_window_size) == (phase, 3, 5)
    assert agent._checkpoint_metadata()["initial_training_phase"] == phase.to_dict()


def test_bare_offline_subclass_derives_the_evaluation_length():
    from rl_garden.algorithms.offline import OfflineRLAlgorithm
    from rl_garden.hyperparameters.loop import OfflineRun

    bare = _bare_loop_class(OfflineRLAlgorithm)
    for inputs in ({"num_eval_steps": None}, {"run": OfflineRun(num_eval_steps=None)}):
        assert bare(_state_env(), device="cpu", **inputs).num_eval_steps == 50
    agent = bare(_state_env(), eval_env="evaluation env", device="cpu", num_eval_steps=7.0,
                 num_eval_episodes=3.0)
    assert agent.eval_env == "evaluation env"
    assert (agent.num_eval_steps, agent.num_eval_episodes) == (7, 3)
    assert (type(agent.num_eval_steps), type(agent.num_eval_episodes)) == (int, int)


@pytest.mark.parametrize("name", LOOP_BASE_NAMES)
def test_bare_loop_subclass_rejects_unknown_and_positional_inputs_and_validates(name):
    base, schema, *_ = _loop_bases()[name]
    bare = _bare_loop_class(base)
    with pytest.raises(TypeError) as error:
        bare(_state_env(), device="cpu", unknown_input=1, num_steps=3)
    assert str(error.value) == "unexpected keyword argument(s): num_steps, unknown_input"
    with pytest.raises(TypeError):
        bare(_state_env(), None, 32) if name == "off_policy" else bare(_state_env(), None)
    with pytest.raises(TypeError, match=f"params must be a {schema.__name__}"):
        bare(_state_env(), params=dataclasses.make_dataclass("Other", [("gamma", float, 0.5)])())
    if name == "off_policy":
        for kwargs in ({"bootstrap_at_done": "sometimes"},
                       {"params": schema(bootstrap_at_done="sometimes")},
                       {"online_episodes_per_iteration": 0}):
            with pytest.raises(AssertionError):
                bare(_state_env(), device="cpu", **kwargs)


@pytest.mark.parametrize("name", LOOP_BASE_NAMES)
def test_bare_loop_subclass_with_extended_schemas(name):
    from rl_garden.hyperparameters.loop import loop_field

    base, schema, run_class, loop_defaults, *_ = _loop_bases()[name]

    @dataclasses.dataclass(kw_only=True)
    class ExtendedParams(schema):
        gamma: float = loop_field(0.95)
        required_learning: int

    @dataclasses.dataclass
    class ExtendedRun(run_class):
        eval_freq: int = 21
        extra_run: int = 19

    class Extended(_bare_loop_class(base)):
        params_class = ExtendedParams
        run_class = ExtendedRun

    for inputs in ({"required_learning": 7}, {"params": ExtendedParams(required_learning=7)}):
        agent = Extended(_state_env(), device="cpu", extra_run=29, **inputs)
        assert (agent.gamma, agent.batch_size, agent.eval_freq, agent.extra_run) == (
            0.95, loop_defaults["batch_size"], 21, 29)
        # The base binds the schema of a class that has no constructor of its own.
        assert type(agent.params) is ExtendedParams
        assert (agent.required_learning, agent.params.required_learning) == (7, 7)
        metadata = agent._checkpoint_metadata()
        assert (metadata["required_learning"], metadata["gamma"]) == (7, 0.95)
    with pytest.raises(TypeError, match="required_learning"):
        Extended(_state_env(), device="cpu")


# The loop inputs a caller could change at the commit before the on-policy classes took them
# from Params and run objects, with that commit's constructor defaults; every class kept the
# base's run settings.
ON_POLICY_CHANGEABLE_DEFAULTS = {
    **{cls: {"num_steps": 50, "gamma": 0.8, "gae_lambda": 0.9, "finite_horizon_gae": False,
             "bootstrap_at_done": "truncated"}
       for cls in (PPO, RecurrentPPO, TransformerPPO, GAIL)},
    **{cls: {"num_steps": 50, "gamma": 0.99, "gae_lambda": 0.95, "finite_horizon_gae": False,
             "bootstrap_at_done": "truncated"}
       for cls in (DPPO, FlowPPO, DiffusionCMDistillOnline)},
    PolicyDistillation: {"num_steps": 50},
}


@pytest.mark.parametrize("cls", ON_POLICY_CLASSES, ids=lambda cls: cls.__name__)
def test_on_policy_classes_take_loop_and_run_inputs_from_their_schemas(cls):
    assert issubclass(cls.params_class, OnPolicyParams) and cls.run_class is OnPolicyRun
    names = {f.name for f in dataclasses.fields(OnPolicyParams)} | {
        f.name for f in dataclasses.fields(OnPolicyRun)}
    assert not inspect.signature(cls).parameters.keys() & names
    params = cls.params_class()
    expected = ON_POLICY_CHANGEABLE_DEFAULTS[cls]
    assert {name: getattr(params, name) for name in expected} == expected
    # Every input left out: the bound values are the class defaults (and the values it fixes).
    small = {name: value for name, value in CLASS_FAMILY[cls].small.items()
             if name not in HEAD_ON_POLICY_LOOP_DEFAULTS}
    agent = construct(cls, CLASS_FAMILY[cls].env, params=cls.params_class(**small),
                      run=OnPolicyRun(device="cpu"))
    assert {name: getattr(agent, name) for name in HEAD_ON_POLICY_LOOP_DEFAULTS} == {
        **HEAD_ON_POLICY_LOOP_DEFAULTS, **FIXED_LOOP_VALUES.get(cls, {}), **expected}
    assert {name: getattr(agent, name) for name in HEAD_ON_POLICY_RUN_DEFAULTS if name != "device"} == {
        name: value for name, value in HEAD_ON_POLICY_RUN_DEFAULTS.items() if name != "device"}


@pytest.mark.parametrize("cls", ON_POLICY_CLASSES, ids=lambda cls: cls.__name__)
def test_on_policy_schema_with_a_required_field_reaches_every_constructor(cls):
    @dataclasses.dataclass(kw_only=True)
    class RequiredParams(cls.params_class):
        required_learning: int

    class Required(cls):
        params_class = RequiredParams

    family = CLASS_FAMILY[cls]
    for inputs in ({**family.small, "required_learning": 7},
                   {"params": RequiredParams(required_learning=7, **family.small)}):
        agent = construct(Required, family.env, **inputs)
        assert type(agent.params) is RequiredParams
        assert (agent.required_learning, agent.params.required_learning) == (7, 7)
        assert agent._checkpoint_metadata()["required_learning"] == 7
        assert agent.num_steps == 4


@pytest.mark.parametrize("style", ["keyword", "params", "override"])
def test_policy_distillation_fixed_loop_inputs_are_accepted_and_bound_to_the_fixed_value(style):
    family = CLASS_FAMILY[PolicyDistillation]
    # Every value differs from the one the class binds.
    given = dict(gamma=0.5, gae_lambda=0.6, finite_horizon_gae=True, bootstrap_at_done="always")
    small = dict(family.small)
    kwargs = {
        "keyword": {**small, **given},
        "params": {"params": PolicyDistillation.params_class(**small, **given)},
        "override": {"params": PolicyDistillation.params_class(**small), **given},
    }[style]
    agent = construct(PolicyDistillation, family.env, **kwargs)
    metadata = agent._checkpoint_metadata()
    for name, value in given.items():
        assert getattr(agent, name) == FIXED_LOOP_VALUES[PolicyDistillation][name]
        assert metadata[name] == getattr(agent, name)
        assert getattr(agent.params, name) == value
    assert (agent.gamma, agent.gae_lambda, agent.finite_horizon_gae, agent.bootstrap_at_done) == (
        1.0, 1.0, False, "truncated")
    assert agent.num_steps == 4


def test_policy_distillation_gained_loop_flags_parse_reach_the_builder_and_default_to_the_schema():
    from rl_garden.training.online.registry import registry

    entry = ENTRIES["online", "policy_distillation"]
    names = ("gamma", "gae_lambda", "finite_horizon_gae", "bootstrap_at_done")
    defaults = PolicyDistillation.params_class()
    assert {name: getattr(entry.args_cls(), name) for name in names} == {
        name: getattr(defaults, name) for name in names} == {
        "gamma": 0.8, "gae_lambda": 0.9, "finite_horizon_gae": False, "bootstrap_at_done": "truncated"}
    args = registry.parse_args(["policy_distillation", "--gamma", "0.5", "--gae-lambda", "0.6",
                                "--finite-horizon-gae", "--bootstrap-at-done", "always"])
    expected = {"gamma": 0.5, "gae_lambda": 0.6, "finite_horizon_gae": True, "bootstrap_at_done": "always"}
    assert {name: getattr(args, name) for name in names} == expected
    _, _, captured = capture_builder("online", "policy_distillation", entry, args=args)
    assert {name: captured["kwargs"][name] for name in names} == expected
    with pytest.raises(SystemExit) as error:
        registry.parse_args(["policy_distillation", "--bootstrap-at-done", "bogus"])
    assert error.value.code == 2


@pytest.mark.parametrize("key", [("online", name) for name in ON_POLICY_ENTRY_NAMES], ids="/".join)
def test_on_policy_args_as_params_carry_loop_values_and_no_run_settings(key):
    entry = ENTRIES[key]
    cls = entry.algorithm_cls()
    family = CLASS_FAMILY[cls]
    params = entry.args_cls()
    for name, value in family.small.items():
        setattr(params, name, value)
    params.num_steps, params.gamma, params.gae_lambda = 6, 0.91, 0.82
    params.log_freq, params.seed, params.eval_freq = 3, 5, 9
    agent = construct(cls, family.env, params=params)
    assert agent.num_steps == 6
    assert (agent.gamma, agent.gae_lambda) == (bound_loop_value(agent, "gamma", 0.91),
                                               bound_loop_value(agent, "gae_lambda", 0.82))
    assert (agent.params.num_steps, agent.params.gamma, agent.params.gae_lambda) == (6, 0.91, 0.82)
    run_defaults = cls.run_class()
    assert (agent.log_freq, agent.seed, agent.eval_freq) == (
        run_defaults.log_freq, run_defaults.seed, run_defaults.eval_freq)
    assert type(agent.params) is cls.params_class


@pytest.mark.parametrize("style", ["keyword", "params", "override"])
@pytest.mark.parametrize("cls", ON_POLICY_CLASSES, ids=lambda cls: cls.__name__)
def test_on_policy_rollout_length_is_checked_on_the_resolved_value(cls, style):
    family = CLASS_FAMILY[cls]
    small = {name: value for name, value in family.small.items() if name != "num_steps"}
    kwargs = {
        "keyword": {**small, "num_steps": 0},
        "params": {"params": cls.params_class(**small, num_steps=0)},
        "override": {"params": cls.params_class(**small), "num_steps": 0},
    }[style]
    with pytest.raises(ValueError, match=r"^num_steps must be positive, got 0\.$"):
        construct(cls, family.env, **kwargs)


@pytest.mark.parametrize("style", ["keyword", "params", "override"])
@pytest.mark.parametrize("cls", (PPO, GAIL), ids=lambda cls: cls.__name__)
def test_ppo_rollout_size_check_reads_the_resolved_rollout_length(cls, style):
    family = CLASS_FAMILY[cls]
    small = {name: value for name, value in family.small.items() if name != "num_steps"}
    kwargs = {
        "keyword": {**small, "num_steps": 1},
        "params": {"params": cls.params_class(**small, num_steps=1)},
        "override": {"params": cls.params_class(**small), "num_steps": 1},
    }[style]
    with pytest.raises(ValueError, match=r"num_steps \* num_envs must be > 1 when norm_adv=True\."):
        construct(cls, lambda: _ppo_env(num_envs=1), **kwargs)
