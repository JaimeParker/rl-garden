"""Retired flags are readable only in saved run configurations."""
import json

import pytest

from rl_garden.common.effective_config import ConfigError, apply_strict_mapping
from rl_garden.training.evaluation import EvalCheckpointArgs, _load_training_args


ALIASES = [
    ("offline", name, old, new, legacy, canonical)
    for name in ("bppo", "unio4", "unio4_ope")
    for old, new, legacy, canonical in (
        ("actor_use_layer_norm", "use_layer_norm", False, True),
        ("actor_use_group_norm", "use_group_norm", True, False),
        ("actor_dropout_rate", "dropout_rate", 0.2, 0.0),
    )
] + [
    ("offline", "a2a_bc", "activation_fn", "cnn_activation_fn", "gelu", "relu"),
    ("online", "dreamer_v3", "horizon", "discount_horizon", 27.0, 333.0),
]


@pytest.mark.parametrize("phase,name,old,new,legacy,canonical", ALIASES)
@pytest.mark.parametrize("source", ["embedded", "file"])
@pytest.mark.parametrize("case", ["old-only", "both", "canonical-none"])
def test_evaluation_reads_retired_aliases(
    tmp_path, phase, name, old, new, legacy, canonical, source, case,
):
    values = {old: legacy}
    if case != "old-only":
        values[new] = None if case == "canonical-none" else canonical
    config = {"inputs": values}
    checkpoint = {"metadata": {"hyperparameters": {}}, "state": {"extra": {}}}
    options = EvalCheckpointArgs(checkpoint_path=str(tmp_path / "weights.pt"))
    if source == "embedded":
        checkpoint["metadata"]["run_config"] = config
    else:
        path = tmp_path / "config.json"
        path.write_text(json.dumps(config))
        options.config_path = str(path)
    args = _load_training_args(phase, name, options, checkpoint)
    assert getattr(args, new) == (canonical if case == "both" else legacy)
    assert not hasattr(args, old)


@pytest.mark.parametrize("phase,name,old,new,legacy,canonical", ALIASES)
def test_presets_reject_retired_aliases(phase, name, old, new, legacy, canonical):
    from importlib import import_module

    registry = import_module(f"rl_garden.training.{phase}.registry").registry
    registry.discover()
    args = registry.entries()[name].args_cls()
    with pytest.raises(ConfigError, match=old):
        apply_strict_mapping(args, {old: legacy})


WIDTH_CASES = [
    ("online", name, {"hidden_dim": 17, "actor_hidden_layers": 2, "critic_hidden_layers": 1},
     "net_arch", {"pi": [17, 17], "qf": [17]})
    for name in ("sac", "sac_flow", "recurrent_sac", "transformer_sac", "rlpd",
                 "rlpd_hybrid", "explore", "supe", "acrlpd")
] + [
    (phase, name, {"hidden_dim": 19, "actor_hidden_layers": 1, "critic_hidden_layers": 2},
     "net_arch", {"pi": [19], "qf": [19, 19]})
    for phase, name in (("offline", "cql"), ("offline", "calql"), ("offline", "wsrl"),
                        ("off2on", "calql"), ("off2on", "wsrl"))
] + [
    ("off2on", name, {"hidden_dim": 23, "hidden_layers": 2}, "net_arch", [23, 23])
    for name in ("fql", "acfql", "fac", "fino", "floq", "value_flows")
] + [("online", "sac_flow", {"flow_hidden_dim": 29, "flow_hidden_layers": 2},
      "flow_hidden_dims", [29, 29])]


@pytest.mark.parametrize("phase,name,legacy,field,expected", WIDTH_CASES)
@pytest.mark.parametrize("source", ["embedded", "file"])
@pytest.mark.parametrize("case", ["old-only", "both", "canonical-none"])
def test_evaluation_translates_retired_widths(tmp_path, phase, name, legacy, field, expected, source, case):
    values = dict(legacy)
    canonical = [31, 37]
    if case != "old-only":
        values[field] = canonical if case == "both" else None
    config = {"inputs": values}
    checkpoint = {"metadata": {"hyperparameters": {}}, "state": {"extra": {}}}
    options = EvalCheckpointArgs(checkpoint_path=str(tmp_path / "weights.pt"))
    if source == "embedded":
        checkpoint["metadata"]["run_config"] = config
    else:
        path = tmp_path / "config.json"
        path.write_text(json.dumps(config))
        options.config_path = str(path)
    args = _load_training_args(phase, name, options, checkpoint)
    assert getattr(args, field) == (canonical if case == "both" else expected)
    assert all(not hasattr(args, old) for old in legacy)


@pytest.mark.parametrize("phase,name,legacy,field,expected", WIDTH_CASES)
def test_presets_reject_retired_widths(phase, name, legacy, field, expected):
    from importlib import import_module

    registry = import_module(f"rl_garden.training.{phase}.registry").registry
    registry.discover()
    for old, value in legacy.items():
        with pytest.raises(ConfigError, match=old):
            apply_strict_mapping(registry.entries()[name].args_cls(), {old: value})
