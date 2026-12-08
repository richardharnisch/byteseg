#!/usr/bin/env bash
# run_all_tests.sh - the FULL sat-cascade test suite, one pytest process
# per environment, in the environments the repository intends.
#
# Usage:
#   scripts/run_all_tests.sh            # .venv (whole tests/) + envs/corpus
#   scripts/run_all_tests.sh --reverse  # same, but files in reverse order
#                                       # (order-independence check)
#   scripts/run_all_tests.sh --venv-only | --corpus-only
#
# Environments (see docs/TESTING.md):
#   .venv       every file under tests/ (the corpus-env-only zstandard
#               tests skip here - they are marked @requires_zstd /
#               pytest.importorskip("zstandard"));
#   envs/corpus tests/test_build_p1_corpus.py, tests/test_corpus.py,
#               tests/test_devsets.py (their headers: "Run under
#               envs/corpus", which has zstandard + xxhash installed).
#   The tool environments (envs/ersatz, nnsplit, trankit, fullpunct) are
#   exercised as SUBPROCESSES by tests/test_final_eval_tools.py inside
#   the .venv run (one worker per tool in the tool's own interpreter);
#   envs/sateval has no pytest and no test file targets it.
#
# Machine rule (codeserver co-runs an evaluation job): every pytest
# process runs at 2 BLAS threads, lowest CPU priority and an 8 GiB
# address-space cap, one pytest process at a time.  The env assignments
# come BEFORE prlimit.  Heavy model tests create their ONNX Runtime
# sessions with the CPU memory arena disabled for exactly this reason
# (tests/test_fastinfer.py; microsplit.fastinfer.FastSat(arena=False)).
#
# Exit status: 0 iff every environment passed; non-zero otherwise.
# The per-environment summary is printed at the end; each environment's
# full log is kept and its path printed.
#
# tests/test_q26_corruption.py is EXCLUDED while the q26 corruption job
# owns it (it may appear or disappear mid-run and is not part of this
# suite); remove the exclusion below once q26 is accepted.
set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

VENV_PY="$ROOT/.venv/bin/python"
CORPUS_PY="$ROOT/envs/corpus/bin/python"

REVERSE=0
ONLY=""
for arg in "$@"; do
  case "$arg" in
    --reverse) REVERSE=1 ;;
    --venv-only) ONLY="venv" ;;
    --corpus-only) ONLY="corpus" ;;
    *) echo "usage: $0 [--reverse] [--venv-only|--corpus-only]" >&2; exit 2 ;;
  esac
done

# the test files of each environment, in the run order for this invocation
sort_cmd="sort"        # default: ascending file order (pytest's own)
[ "$REVERSE" = 1 ] && sort_cmd="sort -r"
venv_files="$(ls tests/test_*.py | $sort_cmd | grep -v 'test_q26_corruption.py')"
corpus_files="$(printf '%s\n' \
  tests/test_build_p1_corpus.py tests/test_corpus.py tests/test_devsets.py \
  | $sort_cmd)"
if [ -f tests/test_q26_corruption.py ]; then
  echo "note: excluding tests/test_q26_corruption.py (owned by the q26 job)" >&2
fi

# the mandated resource prefix; env assignments BEFORE prlimit (via
# `env`, because words from an array expansion are not parsed as
# assignments by bash)
PREFIX=(env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 nice -n 19 prlimit --as=8589934592)
PYTEST_ARGS=(-q --tb=short -rf -rs)

LOGDIR="${TMPDIR:-/tmp}/sat-cascade-run-all-tests/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$LOGDIR"

declare -a SUMMARY_NAME=() SUMMARY_RC=() SUMMARY_TIME=() SUMMARY_LINE=()

run_env() {  # run_env <name> <python> <logbase> <files...>
  local name="$1" py="$2" logbase="$3"; shift 3
  local log="$LOGDIR/$logbase.log"
  local t0=$SECONDS
  echo "=== [$name] $py -m pytest $*"
  if [ ! -x "$py" ]; then
    echo "[$name] FATAL: $py missing (run scripts/setup/make_envs.sh)" >&2
    SUMMARY_NAME+=("$name"); SUMMARY_RC+=("127")
    SUMMARY_TIME+=("-"); SUMMARY_LINE+=("interpreter missing")
    return
  fi
  "${PREFIX[@]}" "$py" -m pytest "${PYTEST_ARGS[@]}" "$@" >"$log" 2>&1
  local rc=$?
  local dt=$((SECONDS - t0))
  local line
  line="$(grep -E '[0-9]+ (passed|failed|error)' "$log" | tail -1)"
  # surface every failure and skip of this environment
  grep -E '^(FAILED|ERROR)' "$log" || true
  if [ "$rc" -ne 0 ]; then
    echo "[$name] FAILED (rc=$rc, ${dt}s) - full log: $log"
    tail -40 "$log" | grep -E 'FAILED|ERROR|failed|error' || true
  else
    echo "[$name] ok (${dt}s): $line"
  fi
  SUMMARY_NAME+=("$name"); SUMMARY_RC+=("$rc")
  SUMMARY_TIME+=("${dt}s"); SUMMARY_LINE+=("${line:-no summary line}")
}

if [ -z "$ONLY" ] || [ "$ONLY" = "venv" ]; then
  # shellcheck disable=SC2086  # venv_files is a plain word list
  run_env "main .venv (tests/)" "$VENV_PY" "venv" $venv_files
fi
if [ -z "$ONLY" ] || [ "$ONLY" = "corpus" ]; then
  # shellcheck disable=SC2086
  run_env "envs/corpus (corpus files)" "$CORPUS_PY" "corpus" $corpus_files
fi

echo
echo "per-environment summary (logs in $LOGDIR):"
overall=0
for i in "${!SUMMARY_NAME[@]}"; do
  status="PASS"; [ "${SUMMARY_RC[$i]}" -ne 0 ] && { status="FAIL"; overall=1; }
  printf '  %-32s %-4s %-7s %s\n' "${SUMMARY_NAME[$i]}" "$status" \
    "${SUMMARY_TIME[$i]}" "${SUMMARY_LINE[$i]}"
done
[ "$overall" -eq 0 ] && echo "overall: PASS" || echo "overall: FAIL"
exit "$overall"
