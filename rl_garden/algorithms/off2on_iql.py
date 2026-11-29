"""IQL offline-to-online, built on the shared shell.

Confirmed against the reference WSRL/IQL JAX implementation
(``3rd_party/wsrl/wsrl/agents/iql.py`` + ``finetune.py``): IQL needs no
algorithm-specific override at the offline->online switch (unlike Cal-QL's
CQL-alpha swap) and uses a plain (non-MC) replay buffer, so ``Off2OnIQL``
adds no behavior on top of ``_IQLRolloutTrainingShell`` beyond a
construction-time preset matching ``Off2OnCalQL``: no warmup, offline data
retained and mixed throughout online fine-tuning by default.
"""
from __future__ import annotations

from rl_garden.algorithms.iql import _IQLRolloutTrainingShell
from rl_garden.hyperparameters.iql import Off2OnIQLRun


class Off2OnIQL(_IQLRolloutTrainingShell):
    """IQL offline pretraining + online fine-tuning, no warmup."""

    _compatible_checkpoint_algorithms = ("Off2OnIQL", "IQL")

    run_class = Off2OnIQLRun

    def _evaluate(self) -> dict[str, float]:
        if self.num_eval_episodes is None:
            return super()._evaluate()
        from rl_garden.algorithms.offline import run_exact_episode_eval

        return run_exact_episode_eval(
            self,
            num_eval_episodes=self.num_eval_episodes,
            num_eval_steps=self.num_eval_steps,
        )
