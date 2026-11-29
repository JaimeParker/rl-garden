# AGENTS.md

Operating guide for coding agents working on `rl-garden`.

## Required Context

- Before changing training entrypoints, argument ownership, algorithm registration,
  environment backends, or replay/device behavior, read
  [`.agents/rules/training-development.md`](.agents/rules/training-development.md).
- Before adding a new environment backend, read
  [`.agents/rules/adding-env-backend.md`](.agents/rules/adding-env-backend.md).
- Before adding a new algorithm or training entrypoint, read
  [`.agents/rules/adding-algorithm.md`](.agents/rules/adding-algorithm.md).
- Before changing algorithm registration, the in-tree builders, checkpoint
  evaluation, or any protected method a subclass overrides, read the extension
  contract, [`docs/guides/extending.md`](docs/guides/extending.md).
- Before launching training or evaluation, read
  [`.agents/runbooks/training.md`](.agents/runbooks/training.md).
- Before saving, loading, or resuming checkpoints, read
  [`.agents/runbooks/checkpoint.md`](.agents/runbooks/checkpoint.md).
- Before remote training, evaluation, or debugging, read
  [`.agents/rules/remote-training-sop.md`](.agents/rules/remote-training-sop.md).
- Before changing or repairing Mutagen sync, read
  [`.agents/rules/mutagen-sync-sop.md`](.agents/rules/mutagen-sync-sop.md).
- Before navigating an unfamiliar area of the codebase, read
  [`.agents/rules/repository-map.md`](.agents/rules/repository-map.md).

Machine-specific server, Docker, path, Python environment, and Mutagen bindings
belong in ignored `.agents/local/personal_config.md`. Before any remote command,
read that file.

## Project Constraints

`rl-garden` is a PyTorch-native robot-learning (especially for RL) framework for simulation,
offline datasets, and real-robot systems. Its environment backend architecture is
designed to support additional platforms without coupling algorithms or training
entrypoints to a specific simulator.

- Training is GPU-first. Normal rollouts, replay buffers, sampled batches,
  inference, and updates should stay on CUDA tensors.
- Avoid NumPy handoffs in rollout, replay, and update hot paths.
- Replay buffers use torch tensors with `(T, N, ...)` layout. Keep storage and
  sample devices explicit.
- Keep device transfers explicit for every environment backend.
- Keep optional environment and hardware dependencies lazy so core package imports,
  registry discovery, and configuration inspection work without every backend
  installed.
- Hyperparameters are defined once, in a Params dataclass under
  `rl_garden/hyperparameters/`; run settings (seed, device, logging, evaluation,
  checkpointing) live in run classes; real experiment values come from YAML
  presets under `configs/`.

## Development Rules

- Maximize reuse via subclassing: inspect existing patterns with `rg` first,
  then override in a subclass rather than editing a shared parent. Add a parent
  hook only if ≥2 *existing* consumers need genuinely different behavior there
  (never a hypothetical future one), with a no-op/trivial default for the rest
  -- otherwise implement it in that one subclass. A consumer is an in-tree
  subclass or a downstream extension point recorded in the extension contract,
  `docs/guides/extending.md`: downstream packages extend rl-garden by
  subclassing and registration, so a hook that the contract names counts, and
  must be documented there in the same commit.
- Keep algorithm-specific fields in subclasses. If parent-side variability is
  unavoidable, prefer an overridable class attribute over `hasattr` branches.
- Keep optimizer ownership explicit for actor, critic, encoder, entropy coefficient,
  and value networks.
- Add focused tests for changed behavior and relevant edge cases.
- Comments and documentation state what the code does now: no history of a
  change ("now", "no longer", "gains") and no promise of a later step ("until X
  is split").
- A change that makes a statement in `.agents/rules/` or `docs/guides/` false
  updates that statement in the same commit.

## Verification

Before finishing code changes:

1. Match the test scope to the change. A small fix runs only the affected test
   files (`python -m pytest <files>`; `scripts/test.sh` takes a lane, not files).
   A large change (a refactor across many files, a family migration, code never
   executed before) gets one `scripts/test.sh all` on remote, and the final tree
   gets one more before pushing. See
   [`.agents/runbooks/testing.md`](.agents/runbooks/testing.md).
2. For environment or training changes, run a tiny smoke test where dependencies
   and hardware permit it.
3. Report exact commands and results.
4. If an accelerator, renderer, or optional backend dependency is unavailable,
   report the traceback and device status instead of silently changing execution
   semantics.
5. Run `git status --short` before and after changes and preserve unrelated work.
