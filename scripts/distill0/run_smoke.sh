#!/usr/bin/env bash
# Smoke run of the whole distill0 pipeline (tiny data, 20 training steps).
# Validates every phase end to end and measures wall time per phase for the
# full-run estimate. Writes results/distill0/smoke/SMOKE_LOG.txt.
set -u -o pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"          # sat-cascade/
# Output locations are overridable (D0_SMOKE_OUT / D0_SMOKE_DATA) so a
# smoke run on another machine, or a second variant on the same machine
# (e.g. GPU), never overwrites the committed smoke artifacts. The defaults
# are the original locations.
OUT="${D0_SMOKE_OUT:-$ROOT/results/distill0/smoke}"
DATA="${D0_SMOKE_DATA:-$ROOT/data/distill_pilot/smoke}"
STATE="$OUT/state"
LOG="$OUT/SMOKE_LOG.txt"
mkdir -p "$OUT" "$STATE"

PY="$ROOT/.venv/bin/python"
PYDATA="$HERE/.venv_data/bin/python"

# D0_DEVICE: torch device for the training phases (default cpu, as before;
# training is fp32 on every device). The teacher/export/eval phases run
# sat-3l-sm / sat-1l-sm through ONNX Runtime on the CPU and take no device.
D0_DEVICE="${D0_DEVICE:-cpu}"

LANGS="en ru ko"
TRAIN_CHARS=200000
DEV_CHARS=40000

cd "$ROOT"
echo "smoke start $(date -Is)" | tee "$LOG"

mark() { [ -f "$STATE/$1.done" ]; }
done_phase() { echo "$2" > "$STATE/$1.done"; echo "PHASE $1 done: $2" | tee -a "$LOG"; }

# ---------------------------------------------------------------- phases --
if ! mark prep_decontam; then
  "$PY" scripts/distill0/prep_decontam.py --out "$DATA/decontam" 2>&1 | tee -a "$LOG" \
    && done_phase prep_decontam "ok"
else echo "skip prep_decontam" | tee -a "$LOG"; fi

if ! mark fetch; then
  t0=$(date +%s)
  "$PYDATA" -I scripts/distill0/fetch_data.py --langs $LANGS \
    --train-chars $TRAIN_CHARS --dev-chars $DEV_CHARS \
    --out "$DATA/raw" --decontam "$DATA/decontam" 2>&1 | tee -a "$LOG" \
    && done_phase fetch "fetch_s=$(( $(date +%s) - t0 ))"
else echo "skip fetch" | tee -a "$LOG"; fi

if ! mark assemble; then
  "$PY" scripts/distill0/assemble.py --data-root "$DATA" --langs $LANGS \
    --train-chars $TRAIN_CHARS --dev-chars $DEV_CHARS 2>&1 | tee -a "$LOG" \
    && done_phase assemble "ok"
else echo "skip assemble" | tee -a "$LOG"; fi

if ! mark teacher_clean; then
  t0=$(date +%s)
  "$PY" scripts/distill0/teacher.py --view clean --data-root "$DATA" \
    --langs $LANGS 2>&1 | tee -a "$LOG" \
    && done_phase teacher_clean "teacher_clean_s=$(( $(date +%s) - t0 ))"
else echo "skip teacher_clean" | tee -a "$LOG"; fi

if ! mark blocks; then
  "$PY" scripts/distill0/blocks.py --data-root "$DATA" --langs $LANGS \
    2>&1 | tee -a "$LOG" && done_phase blocks "ok"
else echo "skip blocks" | tee -a "$LOG"; fi

if ! mark train_A1; then
  t0=$(date +%s)
  "$PY" scripts/distill0/train.py --arm A1 --data-root "$DATA" \
    --out "$OUT/A1" --langs $LANGS --max-steps 20 --eval-every 10 \
    --device "$D0_DEVICE" \
    2>&1 | tee -a "$LOG" && done_phase train_A1 "train_A1_s=$(( $(date +%s) - t0 ))"
else echo "skip train_A1" | tee -a "$LOG"; fi

if ! mark teacher_corr; then
  t0=$(date +%s)
  "$PY" scripts/distill0/teacher.py --view corr --data-root "$DATA" \
    --langs $LANGS 2>&1 | tee -a "$LOG" \
    && done_phase teacher_corr "teacher_corr_s=$(( $(date +%s) - t0 ))"
else echo "skip teacher_corr" | tee -a "$LOG"; fi

if ! mark blocks_a2; then
  "$PY" scripts/distill0/blocks.py --data-root "$DATA" --langs $LANGS \
    --a2 2>&1 | tee -a "$LOG" && done_phase blocks_a2 "ok"
else echo "skip blocks_a2" | tee -a "$LOG"; fi

if ! mark train_A2; then
  t0=$(date +%s)
  "$PY" scripts/distill0/train.py --arm A2 --data-root "$DATA" \
    --out "$OUT/A2" --langs $LANGS --max-steps 20 --eval-every 10 \
    --device "$D0_DEVICE" \
    2>&1 | tee -a "$LOG" && done_phase train_A2 "train_A2_s=$(( $(date +%s) - t0 ))"
else echo "skip train_A2" | tee -a "$LOG"; fi

if ! mark export; then
  t0=$(date +%s)
  "$PY" scripts/distill0/export_student.py --ckpt "$OUT/A1/best.pt" \
    --out "$OUT/A1/onnx" 2>&1 | tee -a "$LOG" \
    && done_phase export "export_s=$(( $(date +%s) - t0 ))"
else echo "skip export" | tee -a "$LOG"; fi

if ! mark eval; then
  t0=$(date +%s)
  "$PY" scripts/distill0/eval_arm.py --arm A0 --model sat-1l-sm \
    --cut bench --stride 256 --out-dir "$OUT/eval" 2>&1 | tee -a "$LOG"
  "$PY" scripts/distill0/eval_arm.py --arm A1 --model "$OUT/A1/onnx" \
    --cut bench --stride 256 --out-dir "$OUT/eval" 2>&1 | tee -a "$LOG" \
    && done_phase eval "eval_s=$(( $(date +%s) - t0 ))"
else echo "skip eval" | tee -a "$LOG"; fi

echo "smoke end $(date -Is)" | tee -a "$LOG"
