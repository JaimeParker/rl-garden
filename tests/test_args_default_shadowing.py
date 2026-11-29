"""Sibling Args defaults need an explicit override or a documented decision."""
from __future__ import annotations

import dataclasses

import pytest
from test_args_builder_drift import capture_builder, registered_entries

from rl_garden.common.cli_args import LoggingArgs
from rl_garden.hyperparameters.bppo import BPPOCriticParams, BPPOParams
from rl_garden.hyperparameters.unio4 import UniO4Params
from rl_garden.hyperparameters.shared import OfflineOptimizationArgs
from rl_garden.hyperparameters.awac import AWACCoreParams, Off2OnAWACParams
from rl_garden.hyperparameters.cql import CQLRolloutParams
from rl_garden.hyperparameters.loop import OfflineParams, OffPolicyParams
from rl_garden.hyperparameters.shared import OfflineReplayArgs, Off2OnLoopArgs
from rl_garden.hyperparameters.qam import QAMParams
from rl_garden.hyperparameters.qgf import QGFParams
from rl_garden.hyperparameters.bcq import BCQParams
from rl_garden.hyperparameters.plas import PLASParams
from rl_garden.hyperparameters.idql import IDQLParams

from rl_garden.hyperparameters.iql import IQLCoreParams
from rl_garden.hyperparameters.fql import (
    ACFQLParams, FQLParams, Off2OnFACParams, Off2OnFINOParams, Off2OnFloQParams, Off2OnFQLParams,
    Off2OnValueFlowsParams,
)
from rl_garden.hyperparameters.spot import Off2OnSPOTParams
from rl_garden.hyperparameters.td3_bc import TD3CoreParams
from rl_garden.hyperparameters.shared import (
    OfflineDeterministicActorCriticArgs,
    OfflineActorArgs,
    OfflineCriticArgs,
)
from rl_garden.training.offline.args import OfflineDiscountArgs, OfflineValueArgs
from rl_garden.training.offline.args import OfflineEvalArgs
from rl_garden.training.offline.entrypoints.qam import QAMArgs

ENTRIES = registered_entries()
ALLOWED_SHADOWS = {
    ("num_eval_steps", OfflineEvalArgs, LoggingArgs): (
        "Offline evaluation intentionally uses None to derive its length instead of 50."
    ),
}


def _default(field):
    if field.default_factory is not dataclasses.MISSING:
        return field.default_factory()
    return field.default


def unresolved_shadows(args_cls):
    for field in dataclasses.fields(args_cls):
        declarations = [
            cls for cls in args_cls.__mro__
            if field.name in vars(cls).get("__annotations__", {})
        ]
        winner = declarations[0]
        winning_default = _default(winner.__dataclass_fields__[field.name])
        for shadowed in declarations[1:]:
            shadowed_default = _default(shadowed.__dataclass_fields__[field.name])
            if winning_default != shadowed_default and not issubclass(winner, shadowed):
                yield (field.name, winner, shadowed), (winning_default, shadowed_default)


@pytest.mark.parametrize("key", sorted(ENTRIES), ids=["/".join(key) for key in sorted(ENTRIES)])
def test_args_defaults_have_no_unresolved_shadow(key):
    unexpected = [
        f"{field}: {winner.__name__}={values[0]!r} shadows {shadowed.__name__}={values[1]!r}"
        for (field, winner, shadowed), values in unresolved_shadows(ENTRIES[key].args_cls)
        if (field, winner, shadowed) not in ALLOWED_SHADOWS
    ]
    assert not unexpected, "\n".join(unexpected)


def test_shadow_allow_table_is_current():
    observed = {
        rule for entry in ENTRIES.values()
        for rule, _ in unresolved_shadows(entry.args_cls)
    }
    assert not (ALLOWED_SHADOWS.keys() - observed), "stale shadow allowances"
    assert all(reason.strip() for reason in ALLOWED_SHADOWS.values())


def test_qam_default_gradient_clip_reaches_constructor():
    args = QAMArgs()
    assert args.grad_clip_norm == 1.0
    _, _, captured = capture_builder("offline", "qam", ENTRIES["offline", "qam"], args=args)
    assert captured["kwargs"]["grad_clip_norm"] == 1.0


# Equal-valued duplicates need their own table: they are not unresolved shadows.
# Explicit subclass overrides (including the leaf's family presets) are intentional.

ALLOWED_PARAM_DUPLICATES = {
    ("tau", BPPOCriticParams, OfflineDiscountArgs):
        "The shared critic owns tau; the discount mixin also supplies gamma and utd.",
    **{
        (name, BPPOCriticParams, OfflineOptimizationArgs):
        "The shared critic owns optimizer settings also present in the legacy run mixin."
        for name in ("weight_decay", "use_adamw")
    },
    **{
        ("grad_clip_norm", params, OfflineOptimizationArgs):
        "The actor owns gradient clipping also present in the legacy run mixin."
        for params in (BPPOParams, UniO4Params)
    },
    ("value_use_layer_norm", IDQLParams, OfflineValueArgs):
        "IDQL owns its value normalization; the legacy mixin also supplies unused CLI flags.",
    **{
        ("tau", params, OfflineDiscountArgs):
        "The algorithm owns its target update rate; the loop mixin also supplies gamma and utd."
        for params in (QAMParams, QGFParams, BCQParams, PLASParams, IDQLParams)
    },
    ("tau", FQLParams, OfflineDiscountArgs):
        "FQL owns its target update rate; the loop mixin also supplies gamma and utd.",
    ("tau", IQLCoreParams, OfflineDiscountArgs):
        "IQL owns its target update rate; the discount mixin also supplies gamma and utd.",
    ("kernel_init", IQLCoreParams, OfflineActorArgs):
        "IQL owns the supported initializer type; the off2on actor mixin shares its default.",
    ("std_parameterization", IQLCoreParams, OfflineActorArgs):
        "IQL and the off2on actor mixin share the Gaussian scale parameterization.",
    ("tau", TD3CoreParams, OfflineDiscountArgs):
        "TD3-BC owns its target update rate; the discount mixin also supplies gamma and utd.",
    ("kernel_init", TD3CoreParams, OfflineActorArgs):
        "TD3-BC owns its initializer choices; off2on also inherits the shared actor mixin.",
    ("tau", AWACCoreParams, OfflineDiscountArgs):
        "AWAC owns its target update rate; the shared discount mixin also supplies gamma and utd.",
    **{
        (name, OfflineDeterministicActorCriticArgs, OfflineActorArgs):
        "The deterministic network mixin and the off2on Gaussian actor mixin share these toggles."
        for name in ("actor_use_group_norm", "num_groups", "actor_dropout_rate", "backbone_type")
    },
    **{
        (name, OfflineDeterministicActorCriticArgs, OfflineCriticArgs):
        "The fixed-critic network mixin and the off2on ensemble mixin share these toggles."
        for name in ("critic_use_group_norm", "critic_dropout_rate")
    },
    **{
        (name, AWACCoreParams, OfflineActorArgs):
        "AWAC owns its Gaussian actor choices; off2on also inherits the shared actor mixin."
        for name in ("kernel_init", "std_parameterization")
    },
}


ALLOWED_PARAM_DUPLICATES.update({
    ("batch_size", Off2OnAWACParams, OfflineReplayArgs): "AWAC owns its rollout batch default.",
    ("batch_size", Off2OnSPOTParams, OfflineReplayArgs): "SPOT owns its rollout batch default.",
    ("gamma", Off2OnSPOTParams, OfflineDiscountArgs): "SPOT owns its rollout discount default.",
    ("tau", Off2OnSPOTParams, OfflineDiscountArgs): "SPOT owns its rollout Polyak coefficient.",
    ("batch_size", OfflineParams, OfflineReplayArgs): "Offline loop owns the replay batch default.",
    ("buffer_size", OfflineParams, OfflineReplayArgs): "Offline loop owns replay capacity.",
    ("buffer_size", OfflineReplayArgs, OffPolicyParams): "The off2on replay mixin retains its CLI declaration.",
    ("gamma", Off2OnAWACParams, OfflineDiscountArgs): "AWAC owns its rollout discount default.",
    ("gamma", OfflineParams, OfflineDiscountArgs): "Offline loop owns the discount default.",
    ("learning_starts", Off2OnLoopArgs, OffPolicyParams): "The off2on loop mixin retains its CLI declaration.",
    ("offline_sampling", OfflineParams, OfflineReplayArgs): "Offline loop owns dataset sampling.",
    ("tau", Off2OnAWACParams, OfflineDiscountArgs): "AWAC owns its rollout Polyak coefficient.",
    ("training_freq", Off2OnLoopArgs, OffPolicyParams): "The off2on loop mixin retains its CLI declaration.",
    ("batch_size", OfflineReplayArgs, OfflineParams): "The offline replay mixin retains its CLI declaration.",
    ("buffer_size", OfflineReplayArgs, OfflineParams): "The offline replay mixin retains its CLI declaration.",
    ("offline_sampling", OfflineReplayArgs, OfflineParams):
        "The offline replay mixin retains its CLI declaration.",
    ("batch_size", CQLRolloutParams, OfflineReplayArgs):
        "Rollout CQL owns the batch default of the offline WSRL entry; the replay mixin agrees.",
    ("batch_size", CQLRolloutParams, OfflineParams):
        "Rollout CQL owns the batch default of the offline WSRL entry; the offline loop agrees.",
    **{
        (name, params, mixin): "The FQL family's rollout schema owns its loop default; the off2on mixin agrees."
        for params in (Off2OnFQLParams, Off2OnFACParams, Off2OnFINOParams, Off2OnFloQParams,
                       Off2OnValueFlowsParams, ACFQLParams)
        for name, mixin in (("batch_size", OfflineReplayArgs), ("gamma", OfflineDiscountArgs),
                            ("tau", OfflineDiscountArgs))
        if (name, params) != ("gamma", Off2OnFACParams)
    },
    ("buffer_size", OffPolicyParams, OfflineReplayArgs):
        "The off-policy loop owns replay capacity of the FQL rollout entries; the replay mixin agrees.",
    **{
        (name, OffPolicyParams, Off2OnLoopArgs):
        "The off-policy loop owns this default of the FQL rollout entries; the off2on mixin agrees."
        for name in ("learning_starts", "training_freq")
    },
})


def test_parameter_duplicate_allowances_are_exact():
    observed = set()
    for key in (("online", "flash_sac"), ("offline", "edac"),
    ("offline", "cql"), ("offline", "calql"), ("offline", "wsrl"),
    ("off2on", "calql"), ("off2on", "wsrl"),
                ("online", "dreamer_v3"), ("online", "ncrl"), ("offline", "rssm_pretrain"),
                *(("online", name) for name in (
                    "sac", "sac_flow", "recurrent_sac", "transformer_sac",
                    "rlpd", "rlpd_hybrid", "explore", "supe", "acrlpd")),
                ("online", "tdmpc2"), ("online", "supermimic"),
                ("offline", "tdmpc2_multitask"), ("offline", "pwm"),
                *(("online", name) for name in (
                    "ppo", "recurrent_ppo", "transformer_ppo", "gail", "dppo", "flow_ppo",
                    "diffusion_cm_distill_online", "policy_distillation")),
                ("online", "dagger"), ("online", "drqv2"), ("online", "td3"),
                ("offline", "hilp"), ("offline", "opal"),
                *(("offline", name) for name in ("bppo", "unio4", "unio4_ope")),
                *(("offline", name) for name in
                  ("bc", "flow_bc", "mean_flow_bc", "diffusion_bc", "a2a_bc", "consistency_distill_bc")),
                *(("offline", name) for name in ("qam", "qgf", "bcq", "plas", "idql")),
                ("offline", "iql"), ("off2on", "iql"),
                ("offline", "awac"), ("off2on", "awac"),
                ("offline", "td3_bc"), ("offline", "rebrac"),
                ("offline", "spot"), ("off2on", "spot"),
                *((phase, name) for phase in ("offline", "off2on")
                  for name in ("fql", "floq", "fino", "fac", "value_flows", "acfql")
                  if (phase, name) in ENTRIES)):
        entry = ENTRIES[key]
        for field in dataclasses.fields(entry.algorithm_cls().params_class):
            declarations = [cls for cls in entry.args_cls.__mro__
                            if field.name in vars(cls).get("__annotations__", {})]
            winner = declarations[0]
            observed.update((field.name, winner, shadowed) for shadowed in declarations[1:]
                            if not issubclass(winner, shadowed))
    assert observed == ALLOWED_PARAM_DUPLICATES.keys()
    assert all(reason.strip() for reason in ALLOWED_PARAM_DUPLICATES.values())


# Canonical input defaults that preserve the entry's established recipe.
ALLOWED_CANONICAL_LEAF_DEFAULTS = {
    ("offline", name, "use_layer_norm"): "The entry's actor uses layer normalization by default."
    for name in ("bppo", "unio4", "unio4_ope")
}
ALLOWED_CANONICAL_LEAF_DEFAULTS.update({
    ("off2on", "awac", "utd"): "Keep CLI 4.0 until rollout defaults are unified.",
    ("off2on", "spot", "utd"): "Keep the off2on family's CLI 4.0 until rollout defaults are unified.",
    **{("off2on", "iql", field): "IQL off2on keeps its image-observation replay defaults."
       for field in ("buffer_size", "batch_size", "utd")},
    ("offline", "rebrac", "batch_size"): "The entry keeps the shared offline minibatch of 256.",
    **{("online", name, field): "Visual SAC entries keep their image-observation replay defaults."
       for name in ("sac", "recurrent_sac", "transformer_sac")
       for field in ("buffer_size", "batch_size", "utd")},
    **{("online", name, field): "RLPD-family entries keep the image-observation replay size and a 4.0 update-to-data ratio."
       for name in ("rlpd", "rlpd_hybrid", "explore", "supe")
       for field in ("buffer_size", "batch_size", "utd")},
    ("online", "acrlpd", "utd"): "Q-chunking keeps the RLPD update-to-data ratio of 4.0.",
    **{("online", "flash_sac", field): "FlashSAC's CLI keeps its large-batch GPU-parallel replay recipe."
       for field in ("buffer_size", "batch_size")},
    **{("offline", name, "net_arch"): "Two actor and four critic layers of 256."
       for name in ("cql", "calql", "wsrl")},
    ("off2on", "wsrl", "net_arch"): "Three actor and critic layers of 256.",
    ("offline", "wsrl", "learning_starts"): "Offline WSRL pretraining updates from the first step.",
    **{("off2on", name, field): "Cal-QL off2on entries keep their image-observation replay defaults."
       for name in ("calql", "wsrl") for field in ("buffer_size", "batch_size", "utd")},
    **{("off2on", name, "utd"): "The FQL-family off2on entries keep the off2on CLI 4.0."
       for name in ("fac", "fino", "floq", "value_flows", "acfql")},
    **{(phase, "fac", "gamma"): "FAC keeps the reference discount of 0.995." for phase in ("offline", "off2on")},
    ("online", "tdmpc2", "buffer_size"): "TD-MPC2's CLI keeps its image-observation replay size.",
})


def test_canonical_leaf_default_allowance_is_exact():
    watched = {
        ("offline", name): ("use_layer_norm", "use_group_norm", "dropout_rate")
        for name in ("bppo", "unio4", "unio4_ope")
    }
    watched["offline", "a2a_bc"] = ("cnn_activation_fn",)
    watched["online", "dreamer_v3"] = ("discount_horizon",)
    for phase, names in {
        "online": ("sac", "sac_flow", "recurrent_sac", "transformer_sac", "rlpd",
                   "rlpd_hybrid", "explore", "supe", "acrlpd"),
        "offline": ("cql", "calql", "wsrl"),
        "off2on": ("calql", "wsrl", "fql", "acfql", "fac", "fino", "floq", "value_flows"),
    }.items():
        for name in names:
            watched[phase, name] = ("net_arch",)
    watched["off2on", "awac"] = ("utd",)
    watched["off2on", "spot"] = ("utd", "buffer_size", "batch_size", "gamma", "tau")
    watched["off2on", "iql"] = ("utd", "buffer_size", "batch_size", "gamma", "tau")
    watched["offline", "rebrac"] = ("batch_size", "buffer_size", "gamma")
    loop_fields = ("buffer_size", "batch_size", "gamma", "tau", "utd")
    for name in ("cql", "calql"):
        watched["offline", name] += ("buffer_size", "batch_size", "gamma")
    watched["offline", "wsrl"] += (*loop_fields, "learning_starts", "training_freq")
    for name in ("calql", "wsrl"):
        watched["off2on", name] += (*loop_fields, "learning_starts", "training_freq")
    watched["online", "sac_flow"] = ("net_arch", "flow_hidden_dims")
    for name in ("sac", "sac_flow", "recurrent_sac", "transformer_sac", "rlpd",
                 "rlpd_hybrid", "explore", "supe", "acrlpd"):
        watched["online", name] += ("buffer_size", "batch_size", "utd")
    watched["online", "flash_sac"] = ("buffer_size", "batch_size")
    for name in ("fql", "fac", "fino", "floq", "value_flows"):
        watched["offline", name] = ("buffer_size", "batch_size", "gamma")
    for name in ("fql", "acfql", "fac", "fino", "floq", "value_flows"):
        watched["off2on", name] += (*loop_fields, "learning_starts", "training_freq")
    watched["online", "tdmpc2"] = ("buffer_size", "batch_size", "tau")
    watched["online", "dreamer_v3"] += ("buffer_size", "batch_size", "learning_starts")
    watched["online", "ncrl"] = ("buffer_size", "batch_size", "learning_starts")
    watched["online", "supermimic"] = ("buffer_size", "learning_starts", "gamma")
    watched["offline", "tdmpc2_multitask"] = ("buffer_size", "batch_size", "tau")
    watched["offline", "pwm"] = ("batch_size", "gamma")
    watched["offline", "rssm_pretrain"] = ("batch_size",)
    for name in ("ppo", "recurrent_ppo", "transformer_ppo", "gail", "dppo",
                 "diffusion_cm_distill_online", "flow_ppo", "policy_distillation"):
        watched["online", name] = ("num_steps", "gamma", "gae_lambda", "finite_horizon_gae",
                                   "bootstrap_at_done")
    observed = set()
    for (phase, name), names in watched.items():
        entry = ENTRIES[phase, name]
        args, params = entry.args_cls(), entry.algorithm_cls().params_class()
        for field in names:
            if getattr(args, field) != getattr(params, field):
                observed.add((phase, name, field))
                assert field in entry.args_cls.__annotations__
    assert observed == ALLOWED_CANONICAL_LEAF_DEFAULTS.keys()
    assert all(ALLOWED_CANONICAL_LEAF_DEFAULTS.values())
