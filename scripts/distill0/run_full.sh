#!/usr/bin/env bash
# Full distill0 experiment (gate G0c). Resumable: every phase writes a
# marker file to results/distill0/state/ and is skipped when done; the
# heavy phases (teacher, train) are additionally resumable per language /
# per checkpoint. The driver writes its own PID to results/distill0/driver.pid
# and removes it at the end. Logs: results/distill0/logs/<phase>.log.
# Decision D1 (docs/STATUS.md): the arms are evaluated on the UD 2.19
# DEV splits of the ten benchmark treebanks; the test splits overlap the
# final benchmark's test sets and must not steer the claim. The test-split
# evaluation is reachable only through D0_EVAL_TEST=1 (diagnostics with a
# warning; not part of G0c).
set -u -o pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"          # sat-cascade/
RES="$ROOT/results/distill0"
STATE="$RES/state"
LOGS="$RES/logs"
mkdir -p "$STATE" "$LOGS"
echo $$ > "$RES/driver.pid"
trap 'rm -f "$RES/driver.pid"' EXIT

PY="$ROOT/.venv/bin/python"
PYDATA="$HERE/.venv_data/bin/python"
DATA="$ROOT/data/distill_pilot"
LANGS="en de fr es ru pl it tr hi ko"

# Thread override: D0_THREADS (default 10 = original behaviour). Passed to
# every phase script that accepts --threads (teacher.py, train.py,
# eval_arm.py, export_student.py); the other phase scripts have no
# --threads argument and thread-pin internally via _common.set_thread_env.
D0_THREADS="${D0_THREADS:-10}"

# Device override: D0_DEVICE (default cpu = original behaviour). Passed to
# the train.py phases only (torch training, fp32 on every device; the
# teacher runs sat-3l-sm through ONNX Runtime on the CPU and has no
# --device flag; export/eval are ONNX on the CPU as well).
D0_DEVICE="${D0_DEVICE:-cpu}"

cd "$ROOT"
echo "driver start $(date -Is) pid $$ threads $D0_THREADS"

mark() { [ -f "$STATE/$1.done" ]; }
run_phase() {  # name cmd...
  local name="$1"; shift
  if mark "$name"; then echo "[$name] skip (done)"; return 0; fi
  echo "[$name] start $(date -Is)"
  local t0=$(date +%s)
  if "$@" > "$LOGS/$name.log" 2>&1; then
    echo "$(( $(date +%s) - t0 ))" > "$STATE/$name.done"
    echo "[$name] done in $(( $(date +%s) - t0 ))s"
    return 0
  else
    echo "[$name] FAILED (log: $LOGS/$name.log)"
    return 1
  fi
}

# ------------------------------------------------------------------ data --
run_phase prep_decontam "$PY" scripts/distill0/prep_decontam.py --out "$DATA/decontam" || exit 1
run_phase fetch "$PYDATA" -I scripts/distill0/fetch_data.py --langs $LANGS \
  --train-chars 5000000 --dev-chars 500000 \
  --out "$DATA/raw" --decontam "$DATA/decontam" || exit 1
run_phase assemble "$PY" scripts/distill0/assemble.py --data-root "$DATA" || exit 1
run_phase teacher_clean "$PY" scripts/distill0/teacher.py --view clean --data-root "$DATA" --threads "$D0_THREADS" || exit 1
run_phase blocks "$PY" scripts/distill0/blocks.py --data-root "$DATA" || exit 1

# --------------------------------------------------------------- arm A1 --
run_phase train_A1 "$PY" scripts/distill0/train.py --arm A1 --data-root "$DATA" \
  --threads "$D0_THREADS" --device "$D0_DEVICE" --out "$RES/A1" || exit 1

# --------------------------------------------------------------- arm A2 --
run_phase teacher_corr "$PY" scripts/distill0/teacher.py --view corr --data-root "$DATA" --threads "$D0_THREADS" || exit 1
run_phase blocks_a2 "$PY" scripts/distill0/blocks.py --data-root "$DATA" --a2 || exit 1
run_phase train_A2 "$PY" scripts/distill0/train.py --arm A2 --data-root "$DATA" \
  --threads "$D0_THREADS" --device "$D0_DEVICE" --out "$RES/A2" || exit 1

# ----------------------------------------------------------- export/eval --
run_phase export_A1 "$PY" scripts/distill0/export_student.py \
  --threads "$D0_THREADS" --ckpt "$RES/A1/best.pt" --out "$RES/A1/onnx" || exit 1
run_phase export_A2 "$PY" scripts/distill0/export_student.py \
  --threads "$D0_THREADS" --ckpt "$RES/A2/best.pt" --out "$RES/A2/onnx" || exit 1

# ----------------------------------------------------------- arm eval (dev)
# D1: G0c is judged on the UD 2.19 dev splits. The phase names carry the
# split, so no done marker of an earlier layout is ever reused.
for ARM_MODEL in "A0:sat-1l-sm" "A1:$RES/A1/onnx" "A2:$RES/A2/onnx"; do
  ARM="${ARM_MODEL%%:*}"; MODEL="${ARM_MODEL#*:}"
  run_phase "eval_${ARM}_dev_bench_s256" "$PY" scripts/distill0/eval_arm.py \
    --arm "$ARM" --model "$MODEL" --threads "$D0_THREADS" --split dev --cut bench --stride 256 --oracle || exit 1
  run_phase "eval_${ARM}_dev_bench_s64" "$PY" scripts/distill0/eval_arm.py \
    --arm "$ARM" --model "$MODEL" --threads "$D0_THREADS" --split dev --cut bench --stride 64 || exit 1
  run_phase "eval_${ARM}_dev_full_s256" "$PY" scripts/distill0/eval_arm.py \
    --arm "$ARM" --model "$MODEL" --threads "$D0_THREADS" --split dev --cut full --stride 256 || exit 1
  run_phase "eval_${ARM}_dev_full_s64" "$PY" scripts/distill0/eval_arm.py \
    --arm "$ARM" --model "$MODEL" --threads "$D0_THREADS" --split dev --cut full --stride 64 || exit 1
done

# ------------------------------------- arm eval (test; opt-in diagnostics)
# D1: these runs are NOT part of G0c. Any later test evaluation of the
# arms goes through the logged final evaluation.
if [ "${D0_EVAL_TEST:-0}" = "1" ]; then
  echo "WARNING: D0_EVAL_TEST=1 - evaluating the arms on the UD 2.19 TEST splits."
  echo "WARNING: decision D1 judges G0c on the dev splits only; treat these"
  echo "WARNING: runs as diagnostics that must not steer the claim."
  for ARM_MODEL in "A0:sat-1l-sm" "A1:$RES/A1/onnx" "A2:$RES/A2/onnx"; do
    ARM="${ARM_MODEL%%:*}"; MODEL="${ARM_MODEL#*:}"
    run_phase "eval_${ARM}_test_bench_s256" "$PY" scripts/distill0/eval_arm.py \
      --arm "$ARM" --model "$MODEL" --threads "$D0_THREADS" --split test --cut bench --stride 256 --oracle || exit 1
    run_phase "eval_${ARM}_test_bench_s64" "$PY" scripts/distill0/eval_arm.py \
      --arm "$ARM" --model "$MODEL" --threads "$D0_THREADS" --split test --cut bench --stride 64 || exit 1
    run_phase "eval_${ARM}_test_full_s256" "$PY" scripts/distill0/eval_arm.py \
      --arm "$ARM" --model "$MODEL" --threads "$D0_THREADS" --split test --cut full --stride 256 || exit 1
    run_phase "eval_${ARM}_test_full_s64" "$PY" scripts/distill0/eval_arm.py \
      --arm "$ARM" --model "$MODEL" --threads "$D0_THREADS" --split test --cut full --stride 64 || exit 1
  done
fi

run_phase analyze "$PY" scripts/distill0/analyze.py || exit 1

echo "driver end $(date -Is)"
