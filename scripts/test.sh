#!/usr/bin/env bash
# Usage: scripts/test.sh <fast|gpu|sim|slow|docs|linkcheck|all> [extra pytest args]
# Caller sets CUDA_VISIBLE_DEVICES / MUJOCO_GL as needed.
# `all` runs fast, slow and sim+gpu+docs concurrently; TEST_ALL_SERIAL=1 runs
# the lanes one after another, TEST_LOG_DIR keeps the concurrent lanes' logs.
set -euo pipefail
cd "$(dirname "$0")/.."

lane="${1:-}"
[[ -n "$lane" ]] || { echo "usage: $0 <fast|gpu|sim|slow|docs|linkcheck|all> [pytest args]" >&2; exit 2; }
shift

run_lane() {
  local name="$1"; shift
  case "$name" in
    docs) sphinx-build -W -n --keep-going -b html docs docs/_build/html; return $? ;;
    linkcheck) sphinx-build -b linkcheck docs docs/_build/linkcheck; return $? ;;
  esac
  export PYTEST_TIME_SUMMARY="${PYTEST_TIME_SUMMARY:-10}"
  local args=(-q -o cache_dir="${PYTEST_CACHE_DIR:-/tmp/rl_garden_pytest_cache}/$name"
              --timeout="${PYTEST_TIMEOUT:-600}" --durations=25 --maxfail="${PYTEST_MAXFAIL:-20}")
  if [[ -n "${PYTEST_JUNIT_DIR:-}" ]]; then
    mkdir -p "$PYTEST_JUNIT_DIR"
    args+=(--junitxml="$PYTEST_JUNIT_DIR/$name.xml")
  fi
  case "$name" in
    fast) args+=(-m "not gpu and not sim and not slow" -n "${PYTEST_WORKERS:-8}" --dist worksteal) ;;
    gpu)  args+=(-m "gpu and not slow") ;;
    sim)  args+=(-m "sim and not gpu and not slow") ;;
    slow) args+=(-m slow -n "${PYTEST_SLOW_WORKERS:-4}" --dist loadgroup) ;;
  esac
  python -m pytest "${args[@]}" "$@" tests
}

if [[ "$lane" != "all" ]]; then
  case "$lane" in fast|gpu|sim|slow|docs|linkcheck) ;; *) echo "unknown lane: $lane" >&2; exit 2 ;; esac
  run_lane "$lane" "$@"
  exit $?
fi

# --- all -----------------------------------------------------------------------

all_lanes=(fast sim gpu slow docs)  # report order, and run order when serial

# Last line of a lane log that states its result.
result_line() {
  grep -E '^(=+ )?[0-9]+ (passed|failed|skipped|error|deselected)|passed|failed|build succeeded|build finished' "$1" | tail -1 || true
}

run_all_serial() {
  local name log rc t0 start=$SECONDS status=0
  local summaries=()
  for name in "${all_lanes[@]}"; do
    log="$(mktemp)"
    t0=$SECONDS
    set +e
    run_lane "$name" "$@" 2>&1 | tee "$log"
    rc=${PIPESTATUS[0]}
    set -e
    summaries+=("[$name] rc=$rc wall=$((SECONDS - t0))s $(result_line "$log")")
    rm -f "$log"
    [[ $rc -eq 0 ]] || status=1
  done
  echo "==== lane summary ===="
  printf '%s\n' "${summaries[@]}"
  echo "total wall=$((SECONDS - start))s"
  exit $status
}

# Lanes of one stream, in turn: output to $log_dir/<lane>.log, exit code and
# wall seconds to $log_dir/<lane>.rc.
run_stream() {
  local log_dir="$1"; shift
  local names=() name rc t0 failed=0
  while [[ "$1" != "--" ]]; do names+=("$1"); shift; done
  shift
  for name in "${names[@]}"; do
    rc=0
    t0=$SECONDS
    echo "[$name] started"
    run_lane "$name" "$@" >"$log_dir/$name.log" 2>&1 || rc=$?
    echo "$rc $((SECONDS - t0))" >"$log_dir/$name.rc"
    echo "[$name] finished rc=$rc wall=$((SECONDS - t0))s"
    [[ $rc -eq 0 ]] || failed=1
  done
  return $failed
}

# Process group ids of the streams; each is a child of this script. A process
# that a test starts in its own session leaves these groups.
stream_pids=()

stop_streams() {
  local pid alive
  trap '' INT TERM HUP
  for pid in "${stream_pids[@]}"; do kill -TERM -- "-$pid" 2>/dev/null || true; done
  for _ in {1..50}; do  # up to 5 s before SIGKILL
    alive=0
    for pid in "${stream_pids[@]}"; do ! kill -0 -- "-$pid" 2>/dev/null || alive=1; done
    [[ $alive == 1 ]] || break
    sleep 0.1
  done
  for pid in "${stream_pids[@]}"; do kill -KILL -- "-$pid" 2>/dev/null || true; done
  exit "$1"
}

# A failed lane's log from the failure section on, a passing lane's from the
# time summary on; the tail of the log when it has neither.
log_excerpt() {
  local log="$1" rc="$2" first="" pattern='^-+ slowest [0-9]+ test files -+' fallback=40
  if [[ $rc != 0 ]]; then
    pattern='^=+ (FAILURES|ERRORS) =+|short test summary info'
    fallback=100
  fi
  first="$(grep -n -m1 -E "$pattern" "$log" | cut -d: -f1 || true)"
  if [[ -n "$first" ]]; then tail -n "+$first" "$log"; else tail -n "$fallback" "$log"; fi
}

run_all_concurrent() {
  local log_dir name pid rc seconds start=$SECONDS status=0
  local summaries=()
  log_dir="${TEST_LOG_DIR:-$(mktemp -d)}"
  mkdir -p "$log_dir"
  echo "lane logs: $log_dir"
  for name in "${all_lanes[@]}"; do rm -f "$log_dir/$name.log" "$log_dir/$name.rc"; done

  trap 'stop_streams 130' INT
  trap 'stop_streams 143' TERM
  trap 'stop_streams 129' HUP
  # Job control gives each stream its own process group, so that stop_streams
  # reaches its pytest workers and spawned processes and nothing else.
  set -m
  run_stream "$log_dir" fast -- "$@" </dev/null &
  stream_pids+=($!)
  run_stream "$log_dir" slow -- "$@" </dev/null &
  stream_pids+=($!)
  run_stream "$log_dir" sim gpu docs -- "$@" </dev/null &
  stream_pids+=($!)
  set +m
  for pid in "${stream_pids[@]}"; do wait "$pid" || status=1; done
  trap - INT TERM HUP

  for name in "${all_lanes[@]}"; do
    rc="?"
    seconds="?"
    if [[ -f "$log_dir/$name.rc" ]]; then read -r rc seconds <"$log_dir/$name.rc" || true; fi
    [[ "$rc" == 0 ]] || status=1
    echo
    echo "==== $name: $log_dir/$name.log ===="
    [[ ! -f "$log_dir/$name.log" ]] || log_excerpt "$log_dir/$name.log" "$rc"
    summaries+=("[$name] rc=$rc wall=${seconds}s $([[ ! -f "$log_dir/$name.log" ]] || result_line "$log_dir/$name.log")")
  done
  echo "==== lane summary ===="
  printf '%s\n' "${summaries[@]}"
  echo "total wall=$((SECONDS - start))s"
  exit $status
}

if [[ "${TEST_ALL_SERIAL:-0}" == 1 ]]; then
  run_all_serial "$@"
else
  run_all_concurrent "$@"
fi
