"""In-process driver for the ``examples/*.py`` training entrypoints.

Each entrypoint is just ``registry.run_cli()`` for one phase registry, so tests
can call that registry directly instead of paying a fresh interpreter plus
import of torch/gymnasium per case.

Process-global state touched by ``registry.run_cli`` on the print-config /
error paths: ``registry.discover()`` imports the phase's
algorithm modules (idempotent, cached in ``sys.modules``), and
``runtime_metadata`` records ``sys.argv[0]`` (not restored; only echoed into the
printed config). ``--dry-run`` and real runs additionally enter
``config_session``; do not route those through this helper.

``offered_flags`` answers "does this command line have the flag" from the
``--help`` output. Use it instead of parsing a flag that does not exist: on an
unrecognised flag tyro builds the parser of every subcommand of the phase to
suggest a similar name, which takes a few seconds per call.
"""

from __future__ import annotations

import contextlib
import importlib
import io
import os
import re
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Literal
from unittest import mock

Entry = Literal["train_online", "train_off2on", "pretrain_offline"]

_ENTRY_REGISTRY_MODULE: dict[str, str] = {
    "train_online": "rl_garden.training.online",
    "train_off2on": "rl_garden.training.off2on",
    "pretrain_offline": "rl_garden.training.offline",
}


@dataclass(frozen=True)
class CliResult:
    returncode: int
    stdout: str
    stderr: str


@cache
def offered_flags(phase: str, name: str | None = None) -> frozenset[str]:
    """Flags in the ``--help`` output of one entry of a phase registry.

    ``name=None`` reads the phase's own parser (the one that picks the entry).
    """
    registry = importlib.import_module(f"rl_garden.training.{phase}.registry").registry
    # tyro draws the boxes _flags_in_help reads only on a UTF-8 stdout.
    stdout = io.TextIOWrapper(io.BytesIO(), encoding="utf-8")
    # tyro lays option boxes out in several columns from 130 characters on.
    with mock.patch.dict(os.environ, {"COLUMNS": "129"}), contextlib.redirect_stdout(stdout):
        try:
            registry.parse_args(["--help"] if name is None else [name, "--help"])
        except SystemExit as exc:
            assert exc.code == 0, f"--help of {phase}:{name} exited {exc.code}"
    stdout.flush()
    flags = _flags_in_help(stdout.buffer.getvalue().decode("utf-8"))
    # An empty or partial reading would make every "not offered" check pass.
    assert "--help" in flags, f"no option lines in the help of {phase}:{name}"
    return flags


def _flags_in_help(text: str) -> frozenset[str]:
    """Flags at the start of the option lines of tyro's boxed help.

    An option line is ``│ <flags and metavar>  <help>│``; wrapped help and
    descriptions are indented further or sit above a ``├`` rule in their box.
    """
    flags: set[str] = set()
    box: set[str] = set()
    for line in re.sub(r"\x1b\[[0-9;]*m", "", text).splitlines():
        if line.startswith("├"):
            box.clear()  # what precedes the rule is the group's description
        elif line.startswith("╰"):
            flags |= box
            box = set()
        elif line.startswith("│ -"):
            invocation = re.split(r"\s{2,}|│", line[2:], maxsplit=1)[0]
            box.update(re.findall(r"(?<![\w-])--?[A-Za-z][\w.-]*", invocation))
    return frozenset(flags)


def run_entry(
    entry: Entry,
    argv: list[str],
    *,
    env: dict[str, str] | None = None,
    cwd: Path | None = None,
) -> CliResult:
    """Run ``examples/<entry>.py`` in-process and mimic its process exit status."""
    registry = importlib.import_module(_ENTRY_REGISTRY_MODULE[entry]).registry
    stdout, stderr = io.StringIO(), io.StringIO()
    returncode = 0
    previous_cwd = Path.cwd()
    try:
        with (
            mock.patch.dict(os.environ, env or {}),
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
        ):
            if cwd is not None:
                os.chdir(cwd)
            try:
                registry.run_cli(list(argv))
            except SystemExit as exc:
                returncode = _exit_status(exc.code, stderr)
    finally:
        os.chdir(previous_cwd)
    return CliResult(returncode, stdout.getvalue(), stderr.getvalue())


def _exit_status(code: object, stderr: io.StringIO) -> int:
    # The interpreter prints a non-int SystemExit payload to stderr and exits 1.
    if code is None:
        return 0
    if isinstance(code, int):
        return code
    print(code, file=stderr)
    return 1
