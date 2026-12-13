#!/usr/bin/env bash
# par_eval.sh (D29): N parallel run_eval.py workers over disjoint language
# shards, systems in order. Stops starting new languages when STOP exists
# (a timing block needs the machine). Daytime/any time; accuracy only.
# usage: par_eval.sh <split test|dev> <variants "clean corrupted"> <N> <tag> <system>...
set -uo pipefail
cd "$(dirname "$0")/../.."
SPLIT=$1; VARIANTS=$2; N=$3; TAG=$4; shift 4
LOG=results/final/par_eval_${TAG}.log
STOP="${STOP_ACCURACY_FILE:-${TMPDIR:-/tmp}/sat-cascade-stop-accuracy}"
ROOT=results/final/$SPLIT
LANGS=$(PYTHONPATH=src .venv/bin/python -c "from microsplit import final_eval as fe; print(' '.join(fe.MAIN_TABLE_LANGS))")
echo "=== par_eval $TAG queued $(date -u +%FT%TZ) commit $(git rev-parse HEAD) split $SPLIT variants '$VARIANTS' workers $N systems: $*" >> "$LOG"
run_worker() {
  local k=$1; shift
  local i=0 SYS L rc
  for SYS in "$@"; do
    i=0
    for L in $LANGS; do
      i=$((i+1))
      [ $(( (i-1) % N )) -eq "$k" ] || continue
      if [ -e "$STOP" ]; then echo "=== w$k stop file present before $SYS $L $(date -u +%FT%TZ)" >> "$LOG"; return 0; fi
      if [ -d "$ROOT/$SYS/$L" ] && [ "$(ls "$ROOT/$SYS/$L"/*.json 2>/dev/null | wc -l)" -gt 0 ] && grep -q "\"$SYS $L done\"" "$LOG.done" 2>/dev/null; then continue; fi
      HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 10 \
        .venv/bin/python scripts/final_eval/run_eval.py --system "$SYS" \
        --langs "$L" --datasets ud opus100 ersatz --variants $VARIANTS \
        --split "$SPLIT" --threads 1 --worker-tag "${TAG}w$k" >> "$LOG" 2>&1
      rc=$?
      if [ $rc -ne 0 ]; then echo "=== w$k $SYS $L exit $rc $(date -u +%FT%TZ)" >> "$LOG"; else echo "\"$SYS $L done\"" >> "$LOG.done"; fi
    done
    echo "=== w$k $SYS shard done $(date -u +%FT%TZ)" >> "$LOG"
  done
}
for k in $(seq 0 $((N-1))); do run_worker "$k" "$@" & done
wait
echo "=== par_eval $TAG all workers ended $(date -u +%FT%TZ)" >> "$LOG"
