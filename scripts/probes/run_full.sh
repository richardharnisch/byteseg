#!/usr/bin/env bash
# Full probe-ladder run (sequential; one process at a time, 3 threads,
# nice -n 5), resumable at every step.  PROTOCOL v2 (2026-11-25): all probe
# encoders run at block 512 / STRIDE 256 (src/microsplit/probes.py).  The
# full-model SaT numbers (pilot, stride 64) stay an external reference; the
# stride effect is measured by eval_fullref.py (sat-3l-sm's own classifier
# on the cached stride-256 hidden states).
#
# Order: nopunct_all_lower: (a) xlmr-3l -> (b) sat-3l -> (c) sat-3l-sm
#        + own-head stride reference -> analysis milestone -> clean for
#        a, b, c (+ reference) -> final analysis -> optional (d) xlmr-12l
#        nopunct_all_lower only if everything else is done.
#
# Launch (from sat-cascade/):
#   setsid nohup nice -n 5 bash scripts/probes/run_full.sh \
#       > results/probes/logs/run_full.log 2>&1 &
#   echo $! > results/probes/run.pid
set -u
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
LOGS=results/probes/logs
STATUS=results/probes/run.status
mkdir -p "$LOGS"
: > "$STATUS"

step () {  # step <marker> <cmd...>
  local marker="$1"; shift
  echo "[$(date +%F\ %T)] START $marker" >> "$STATUS"
  if ! nice -n 5 "$@" > "$LOGS/$marker.log" 2>&1; then
    echo "[$(date +%F\ %T)] FAILED $marker (log $LOGS/$marker.log)" >> "$STATUS"
    exit 1
  fi
  echo "[$(date +%F\ %T)] DONE $marker" >> "$STATUS"
}

# ---- stage 0: machinery verification against wtpsplit (both strides) ------
step verify_adapter "$PY" scripts/probes/verify_adapter.py

# ---- stage 1: nopunct_all_lower, (a) then (b) then (c) ---------------------
for enc in xlmr-3l sat-3l sat-3l-sm; do
  step extract_${enc}_nopunct "$PY" scripts/probes/extract_features.py \
      --encoder "$enc" --variants nopunct_all_lower --splits train,dev,test
  step head_${enc}_nopunct "$PY" scripts/probes/train_heads.py \
      --encoder "$enc" --variant nopunct_all_lower
  step eval_${enc}_nopunct "$PY" scripts/probes/eval_probes.py \
      --encoder "$enc" --variant nopunct_all_lower
done
step fullref_sat-3l-sm_nopunct "$PY" scripts/probes/eval_fullref.py \
    --variant nopunct_all_lower
step analyze_nopunct "$PY" scripts/probes/analyze_probes.py
touch results/probes/MILESTONE_nopunct.done
echo "[$(date +%F\ %T)] MILESTONE: (a)+(b)+(c) nopunct_all_lower in" >> "$STATUS"

# ---- stage 2: clean condition, same order ---------------------------------
for enc in xlmr-3l sat-3l sat-3l-sm; do
  step extract_${enc}_clean "$PY" scripts/probes/extract_features.py \
      --encoder "$enc" --variants clean --splits train,dev,test
  step head_${enc}_clean "$PY" scripts/probes/train_heads.py \
      --encoder "$enc" --variant clean
  step eval_${enc}_clean "$PY" scripts/probes/eval_probes.py \
      --encoder "$enc" --variant clean
done
step fullref_sat-3l-sm_clean "$PY" scripts/probes/eval_fullref.py \
    --variant clean
step analyze_final "$PY" scripts/probes/analyze_probes.py
touch results/probes/ALL.done
echo "[$(date +%F\ %T)] ALL DONE (a,b,c both variants)" >> "$STATUS"

# ---- stage 3 (optional, only reached if everything above succeeded):
#      (d) xlmr-12l, nopunct_all_lower only ---------------------------------
step extract_xlmr-12l_nopunct "$PY" scripts/probes/extract_features.py \
    --encoder xlmr-12l --variants nopunct_all_lower --splits train,dev,test
step head_xlmr-12l_nopunct "$PY" scripts/probes/train_heads.py \
    --encoder xlmr-12l --variant nopunct_all_lower
step eval_xlmr-12l_nopunct "$PY" scripts/probes/eval_probes.py \
    --encoder xlmr-12l --variant nopunct_all_lower
step analyze_xlmr12l "$PY" scripts/probes/analyze_probes.py
touch results/probes/D12.done
echo "[$(date +%F\ %T)] (d) xlmr-12l nopunct DONE" >> "$STATUS"
