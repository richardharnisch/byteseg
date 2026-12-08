#!/usr/bin/env bash
# Release check D: run every release gate and print one summary line each.
#
#   A  scripts/release/check_secrets.py     secrets in ANY commit, sizes,
#                                          corpus text under data/corpus/
#   B  scripts/release/check_anonymity.py   paper/ anonymity (tex/bib/sty
#                                          + main.pdf metadata and text)
#   C  scripts/release/check_private.py     the repository stays private
#      scripts/paper/check_numbers.py       paper numbers vs result files
#
# Each check prints its own report (JSON on stdout, human summary on
# stderr); this script shows one summary line per check and the log
# file of anything that failed.  Heavy commands run under nice -n 19.
# Exit status: 0 all pass, 1 at least one check failed.
set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PY="$ROOT/.venv/bin/python"
[ -x "$PY" ] || PY="$(command -v python3 || true)"
if [ -z "${PY:-}" ]; then
  echo "check_all: no python interpreter found" >&2
  exit 2
fi

overall=0

run() {
  local name="$1"
  shift
  local log
  log="$(mktemp "${TMPDIR:-/tmp}/release_check_${name}_XXXXXX.log")"
  local status
  if nice -n 19 "$@" >"$log" 2>&1; then
    status=PASS
  else
    status=FAIL
    overall=1
  fi
  local summary
  summary="$(grep -m1 '^RESULT:' "$log" || true)"
  if [ -z "$summary" ]; then
    summary="$(tail -n 1 "$log" || true)"
  else
    # the RESULT line repeats the verdict; the bracket already has it
    summary="${summary#RESULT: }"
    summary="${summary#PASS }"
    summary="${summary#FAIL }"
  fi
  printf '[%s] %s %s\n' "$name" "$status" "${summary#RESULT: }"
  if [ "$status" = FAIL ]; then
    printf '       details: %s\n' "$log"
  else
    rm -f "$log"
  fi
}

run check_secrets   "$PY" "$ROOT/scripts/release/check_secrets.py" \
    --repo "$ROOT" --allowlist "$ROOT/scripts/release/secrets_allowlist.json"
run check_anonymity "$PY" "$ROOT/scripts/release/check_anonymity.py" \
    --paper-dir "$ROOT/paper"
run check_private   "$PY" "$ROOT/scripts/release/check_private.py"
run check_numbers   "$PY" "$ROOT/scripts/paper/check_numbers.py"

if [ "$overall" -ne 0 ]; then
  echo "RESULT: FAIL at least one release check failed"
else
  echo "RESULT: PASS all release checks passed"
fi
exit "$overall"
