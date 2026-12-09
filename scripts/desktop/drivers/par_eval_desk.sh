#!/usr/bin/env bash
# par_eval_desk.sh (D29): dev-only accuracy runs on the desktop's spare CPU
# cores while its GPU trains. N workers over a language list; stops starting
# new languages when ~/STOP_ACCURACY exists or available RAM < 1500 MiB.
# usage: par_eval_desk.sh <N> <tag> "<langs>" "<variants>" <system>...
set -uo pipefail
cd /home/richard/sat-cascade-src
N=$1; TAG=$2; LANGS=$3; VARIANTS=$4; shift 4
LOG=results/final/par_eval_desk_${TAG}.log
mkdir -p results/final
echo "=== $TAG queued $(date -u +%FT%TZ) commit $(git rev-parse HEAD) workers $N systems: $* langs: $LANGS" >> "$LOG"
run_worker() {
  local k=$1; shift
  local i SYS L rc avail
  for SYS in "$@"; do
    i=0
    for L in $LANGS; do
      i=$((i+1)); [ $(( (i-1) % N )) -eq "$k" ] || continue
      [ -e /home/richard/STOP_ACCURACY ] && { echo "=== w$k stop file before $SYS $L $(date -u +%FT%TZ)" >> "$LOG"; return 0; }
      while :; do avail=$(free -m | awk 'NR==2{print $7}'); [ "$avail" -ge 1500 ] && break; echo "=== w$k waits: available RAM ${avail} MiB $(date -u +%T)" >> "$LOG"; sleep 60; done
      HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 15 \
        .venv/bin/python scripts/final_eval/run_eval.py --system "$SYS" \
        --langs "$L" --datasets ud opus100 ersatz --variants $VARIANTS \
        --split dev --threads 1 --worker-tag "${TAG}w$k" >> "$LOG" 2>&1
      rc=$?; [ $rc -eq 0 ] || echo "=== w$k $SYS $L exit $rc $(date -u +%FT%TZ)" >> "$LOG"
    done
    echo "=== w$k $SYS shard done $(date -u +%FT%TZ)" >> "$LOG"
  done
}
for k in $(seq 0 $((N-1))); do run_worker "$k" "$@" & done
wait
echo "=== $TAG all workers ended $(date -u +%FT%TZ)" >> "$LOG"
