"""Translate retired input names when reading a stored run configuration.

CLI arguments and YAML presets deliberately do not use this translation.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def translate_stored_inputs(
    values: Mapping[str, Any], *, phase: str, algorithm: str,
) -> dict[str, Any]:
    """Copy recorded inputs, preserving an explicitly recorded canonical value."""
    result = dict(values)
    aliases: dict[str, str] = {}
    if phase == "offline" and algorithm in {"bppo", "unio4", "unio4_ope"}:
        aliases = {
            "actor_use_layer_norm": "use_layer_norm",
            "actor_use_group_norm": "use_group_norm",
            "actor_dropout_rate": "dropout_rate",
        }
    elif (phase, algorithm) == ("offline", "a2a_bc"):
        aliases = {"activation_fn": "cnn_activation_fn"}
    elif (phase, algorithm) == ("online", "dreamer_v3"):
        aliases = {"horizon": "discount_horizon"}
    for old, new in aliases.items():
        if old in result:
            value = result.pop(old)
            if result.get(new) is None:
                result[new] = value
    _translate_widths(result, phase, algorithm)
    return result


def _translate_widths(result: dict[str, Any], phase: str, algorithm: str) -> None:
    """Consume width aliases using the defaults of the saving entry."""
    sac_entries = {
        "sac", "sac_flow", "recurrent_sac", "transformer_sac", "rlpd",
        "rlpd_hybrid", "explore", "supe", "acrlpd",
    }
    cql_entries = {"cql", "calql", "wsrl"}
    flow_entries = {"fql", "acfql", "fac", "fino", "floq", "value_flows"}
    if ((phase == "online" and algorithm in sac_entries)
            or (phase == "offline" and algorithm in cql_entries)
            or (phase == "off2on" and algorithm in {"calql", "wsrl"})):
        names = ("hidden_dim", "actor_hidden_layers", "critic_hidden_layers")
        if any(name in result for name in names):
            actor_layers, critic_layers = (2, 4) if phase == "offline" else (
                (2, 2) if (phase, algorithm) == ("off2on", "calql") else (3, 3)
            )
            width = result.pop("hidden_dim", 256)
            actor_layers = result.pop("actor_hidden_layers", actor_layers)
            critic_layers = result.pop("critic_hidden_layers", critic_layers)
            if result.get("net_arch") is None:
                result["net_arch"] = {"pi": [width] * actor_layers, "qf": [width] * critic_layers}
    elif phase == "off2on" and algorithm in flow_entries:
        if "hidden_dim" in result or "hidden_layers" in result:
            width = result.pop("hidden_dim", 512)
            layers = result.pop("hidden_layers", 4)
            if result.get("net_arch") is None:
                result["net_arch"] = [width] * layers
    if (phase, algorithm) == ("online", "sac_flow"):
        if "flow_hidden_dim" in result or "flow_hidden_layers" in result:
            width = result.pop("flow_hidden_dim", 256)
            layers = result.pop("flow_hidden_layers", 3)
            if result.get("flow_hidden_dims") is None:
                result["flow_hidden_dims"] = [width] * layers
