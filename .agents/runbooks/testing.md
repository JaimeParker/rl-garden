# Testing Runbook

Run tests through `scripts/test.sh <lane> [extra pytest args]`. Plain
`pytest tests` still runs everything: nothing is excluded implicitly. It does so
in one process and is several times slower than the script, so full runs go
through `scripts/test.sh all`.

## Lanes

| lane | selection | execution |
|---|---|---|
| `fast` | `not gpu and not sim and not slow` | xdist, `--dist worksteal`, `PYTEST_WORKERS` workers (default 8) |
| `sim` | `sim and not gpu and not slow` | serial |
| `gpu` | `gpu and not slow` | serial, one card |
| `slow` | `slow` | xdist, `--dist loadgroup`, `PYTEST_SLOW_WORKERS` workers (default 4) |
| `all` | fast, sim, gpu, slow and docs | concurrent streams, see below; exits non-zero if any lane failed |

Environment knobs: `PYTEST_WORKERS` (fast lane, default 8), `PYTEST_SLOW_WORKERS`
(slow lane, default 4), `PYTEST_TIMEOUT` (default 600 s), `PYTEST_MAXFAIL`
(default 20), `PYTEST_CACHE_DIR` (base directory, default
`/tmp/rl_garden_pytest_cache`; each lane uses its own `<base>/<lane>`),
`PYTEST_JUNIT_DIR` (writes `<lane>.xml`), `PYTEST_TIME_SUMMARY` (default 10),
`TEST_LOG_DIR` and `TEST_ALL_SERIAL` (both `all` only). The script does not set
`CUDA_VISIBLE_DEVICES` or `MUJOCO_GL`; pass them from the caller.

After each pytest lane, `PYTEST_TIME_SUMMARY=N` prints the N test files and the
N test functions with the largest total duration (setup, call and teardown of
all their cases; summed over workers, so it can exceed the wall time). `0` turns it
off.

## `scripts/test.sh all`

`all` starts three streams at once: the fast lane, the slow lane, and one stream
that runs sim, then gpu, then docs. A failing lane does not stop the others.
The fast and slow workers run beside the serial stream, so about 13 test
processes are alive, and several of them hold a CUDA context on the selected
card.

Each lane writes its full output to `<lane>.log` in `TEST_LOG_DIR`, or in a new
`mktemp -d` directory whose path is printed at the start and is kept. A log
directory belongs to one invocation at a time: a run deletes the lane logs it
finds there. The terminal shows one line when a lane starts and one when it
ends; after all lanes end, it shows each log from the failure section on (from
the time summary on for a passing lane), then the lane summary with exit codes
and wall seconds. Ctrl-C or SIGTERM stops the lanes' process groups; a process
that a test starts in its own session is outside them and is not stopped.

`TEST_ALL_SERIAL=1` runs the lanes one after another (fast, sim, gpu, slow,
docs) with live output and no log directory.

## Keeping the suite short

- A check that runs for every registered entry or every algorithm class is cheap
  per case: introspection, a normal parse, `--help`.
- A check that is expensive per case runs once per phase or on named
  representatives, unless the behaviour differs per entry. Expensive means a
  rejected flag (tyro builds the parser of every subcommand of the phase to
  suggest a similar name, a few seconds), a fresh interpreter, or a training run.
  To check that a command line does not have a flag, use
  `offered_flags(phase, name)` from `tests/_cli.py`.
- After a full run, read the time summary: a file or function that newly appears
  near the top needs a reason.

## Markers

Registered in `pyproject.toml` with `--strict-markers`: `gpu`, `sim`, `smoke`, `slow`.
`tests/conftest.py` adds them automatically from the file name; explicit
`pytest.mark.*` inside a file is kept and the auto rules only add.

| marker | auto rule |
|---|---|
| `smoke` | `test_*_smoke*.py` |
| `sim` | name contains `maniskill`, `dm_control`, `mujoco`, `ogbench`, `robomimic`, `d4rl`, `metaworld`, `isaaclab`, `gym_env`, `vector_env` |
| `gpu` | files listed in `GPU_FILES` in `tests/conftest.py` (those that skip without CUDA) |
| `slow` | explicit only |

Tests that bind a fixed port or spawn several processes (gloo, NCCL) must share one
`xdist_group`, for example `pytest.mark.xdist_group("ddp")`, so the slow lane runs them serially on one worker.
A new test file that needs CUDA must be added to `GPU_FILES`. Mark `slow`
explicitly (module `pytestmark` or a decorator) for multi-process spawn tests,
`torch.compile` tests, and real training loops that take more than a few seconds.
`conftest.py` also restores TF32 / matmul precision and `sys.path` after each
test, and pins torch threads to 1 inside xdist workers.

## Remote runs

- Run on a remote server (see the remote training SOP), never locally.
- Point `PYTEST_CACHE_DIR` outside the Mutagen-synced tree (for example
  `/workspace/_outputs/...`); a root-owned `.pytest_cache` in the synced tree stalls sync.
- The fast lane uses `worksteal`: cases of one file can run on different
  workers. A module-scoped fixture is built once in each worker that receives
  cases of that module, and a test must not depend on another test of its file
  having run in the same process.
- The slow lane uses `loadgroup`.
  `tests/test_ddp.py` and `tests/test_sac_ddp.py` carry `xdist_group("ddp")`, so they run
  serially on one worker. Their spawned ranks rendezvous through a `file://` store in a
  per-test temp dir (no TCP port), and pause briefly before `destroy_process_group` to
  avoid a torch gloo teardown deadlock.
  Use `PYTEST_SLOW_WORKERS=1` to debug serially.
- GPU and sim lanes are serial and use one card; choose a free card
  with `CUDA_VISIBLE_DEVICES`. Set `MUJOCO_GL=egl` for dm_control/mujoco.

## Downstream: real-world-rl

`real-world-rl` is a separate repository that carries rl-garden as a
submodule under `rl-garden/`; none of its tests run from this repository or
through `scripts/test.sh`. All downstream tests live under `tests/`, including
device tests under `tests/devices/`. The remote gate runs from its root:

```bash
cd /workspace/rl-garden/real_world && PYTHONPATH=/workspace/rl-garden:/workspace/rl-garden/real_world python -m pytest tests -q
```

A change to a
contract point it uses (see [`docs/guides/extending.md`](../../docs/guides/extending.md))
should be checked against that suite as well.

## Useful variations

- Re-run only failures: `scripts/test.sh fast --lf`. The cache is per lane
  (`<base>/fast` here), so `--lf` re-runs that lane's last failures; it needs the
  same `PYTEST_CACHE_DIR` as the run that failed.
- Order dependence check (occasional, needs `pytest-randomly`):
  `scripts/test.sh fast -p randomly --randomly-seed=1`. Compare a failing file
  against a single-file run to tell ordering from real failures.
- One file: `python -m pytest tests/test_x.py -q -o cache_dir=/tmp/rl_garden_pytest_cache`.
