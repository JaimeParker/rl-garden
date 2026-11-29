"""SACFlow: SAC with a flow-matching actor instead of a Gaussian actor.

Ports RLinf's SACFlow (`RLinf/rlinf/models/embodiment/flow_policy/`)
into rl-garden's SAC hierarchy. RLinf's actor loss is verified identical to
plain SAC's -- `alpha*log_pi - Q`, unmodified
(`RLinf/rlinf/workers/actor/fsdp_sac_policy_worker.py:524`) -- so
this subclass only swaps the actor network (`FlowMatchingActor`, see
`rl_garden/networks/flow_actor.py`) via `policy_class` / `_policy_kwargs`. `SACCore` (critic
loss, target Q, actor loss, alpha tuning, train loop) is inherited from `SAC`
unmodified, same shape as `SequenceSAC` swapping in a recurrent actor.

Box observations, and Dict/RGBD observations via a CNN-based (non-ViT)
``CombinedExtractor`` (`SAC`'s own vision pipeline, inherited unmodified), are
supported. A raw ViT token extractor is rejected below -- it installs a
structured features extractor (`structured_feature_config() is not None`)
that `FlowMatchingActor` (a plain features_dim-generic MLP trunk) has not
been verified against; that combination is out of scope for this port,
mirroring `SequenceSAC._policy_kwargs`'s own guard shape.
"""
from __future__ import annotations

from typing import Any, Optional, Sequence

from rl_garden.hyperparameters.loop import OffPolicyRun
from rl_garden.hyperparameters.sac import SACFlowParams
from rl_garden.algorithms.sac import SAC
from rl_garden.policies.sac_flow_policy import SACFlowPolicy


class SACFlow(SAC):
    _compatible_checkpoint_algorithms = ("SACFlow",)
    policy_class = SACFlowPolicy

    params_class = SACFlowParams

    def __init__(
        self,
        env: Any,
        eval_env: Optional[Any] = None,
        *,
        params: Optional[SACFlowParams] = None,
        run: Optional[OffPolicyRun] = None,
        **sac_kwargs: Any,
    ) -> None:
        input_names = (
            self.params_class.__dataclass_fields__.keys()
            | self.run_class.__dataclass_fields__.keys()
        )
        overrides = {name: sac_kwargs.pop(name) for name in tuple(sac_kwargs)
                     if name in input_names}
        params, run = self._resolve_inputs(params, run, overrides)
        denoising_steps = params.denoising_steps
        noise_std = params.noise_std
        flow_hidden_dims = params.flow_hidden_dims
        flow_use_layer_norm = params.flow_use_layer_norm
        # Must be set before super().__init__(), which ends by calling
        # self._setup_model() -- our _policy_kwargs override below reads
        # these attributes.
        self.denoising_steps = denoising_steps
        self.noise_std = noise_std
        self.flow_hidden_dims = self._flow_hidden_dims(flow_hidden_dims)
        self.flow_use_layer_norm = flow_use_layer_norm
        super().__init__(env, eval_env, params=params, run=run, **sac_kwargs)

    def _policy_kwargs(self, observation_space) -> dict[str, Any]:
        # SACFlowPolicy accepts every SAC keyword; its flow actor ignores the
        # Gaussian-actor ones (log_std_*, actor_use_layer_norm).
        kwargs = super()._policy_kwargs(observation_space)
        if kwargs["actor_extractor"].structured_feature_config() is not None:
            raise NotImplementedError(
                f"{type(self).__name__} only supports flat-latent feature "
                "extractors (Box, or Dict/RGBD via CombinedExtractor); a "
                "structured (ViT token) extractor is untested against "
                "FlowMatchingActor and not supported this round."
            )
        return {
            **kwargs,
            "flow_hidden_dims": self.flow_hidden_dims,
            "denoising_steps": self.denoising_steps,
            "noise_std": self.noise_std,
            "flow_use_layer_norm": self.flow_use_layer_norm,
        }

    def _bind_params(self, params: SACFlowParams) -> None:
        super()._bind_params(params)
        self.flow_hidden_dims = self._flow_hidden_dims(params.flow_hidden_dims)

    @staticmethod
    def _flow_hidden_dims(flow_hidden_dims: Optional[Sequence[int]]) -> list[int]:
        return list(flow_hidden_dims) if flow_hidden_dims is not None else [256, 256, 256]
