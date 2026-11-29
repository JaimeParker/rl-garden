from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional

from rl_garden.hyperparameters.cql import CalQLRolloutRun, WSRLParams

from rl_garden.training.offline.args import OfflineWSRLArgs
from rl_garden.training.offline.entrypoints.calql import CalQLArgs
from rl_garden.training.offline.entrypoints.cql import _cql_kwargs
from rl_garden.training.offline.registry import registry

if TYPE_CHECKING:
    from rl_garden.algorithms import OfflineEnvSpec
    from rl_garden.common import Logger


@dataclass
class WSRLOfflineArgs(CalQLArgs, OfflineWSRLArgs):
    """WSRL-compatible offline checkpoint pretraining."""

    net_arch: Optional[tuple[int, ...] | dict[str, tuple[int, ...]]] = field(
        default_factory=lambda: {"pi": (256, 256), "qf": (256, 256, 256, 256)}
    )

    # Offline pretraining updates from the first step; the rollout schema waits 4000.
    learning_starts: int = 0
    # The offline CQL entry and the rollout schema both declare these, with other defaults.
    gamma: float = 0.99
    utd: float = 1.0


def _wsrl_kwargs(
    args: Any, env_spec: OfflineEnvSpec, logger: Logger, eval_env: Any = None
) -> dict:
    return _cql_kwargs(args, env_spec, logger, eval_env,
                       params_class=WSRLParams, run_class=CalQLRolloutRun)


def build_wsrl(args, env_spec, logger, eval_env=None):
    from rl_garden.algorithms import WSRL
    from rl_garden.training.inspection import construct_agent

    return construct_agent(
        WSRL,
        **_wsrl_kwargs(args, env_spec, logger, eval_env),
    )


def run_wsrl(args: WSRLOfflineArgs) -> None:
    from rl_garden.training.offline.runner import run_offline

    run_offline(args, build_agent=build_wsrl)




def _wsrl_algorithm_cls() -> type:
    from rl_garden.algorithms import WSRL

    return WSRL

registry.register(
    "wsrl", WSRLOfflineArgs, run_wsrl, algorithm_cls=_wsrl_algorithm_cls, build_agent=build_wsrl
)
