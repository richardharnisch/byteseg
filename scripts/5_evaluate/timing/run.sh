#!/usr/bin/env bash
# Every timing record the paper reads, on an otherwise idle machine.
#
#   bash scripts/5_evaluate/timing/run.sh [--out DIR] [--sweep] [--smoke]
#
# Writes (default DIR: results/speed2/rerun):
#   DIR/timing_d31/    the records of results/speed2/timing_d31: SaT
#                      (wtpsplit library default; fastsat sat-3l-sm s256
#                      fp32/int8pc at 1 and 4 threads and int8pc latency;
#                      sat-1l-sm and sat-3l s256 int8pc at 1 and 4
#                      threads), the XLM-R tokenizer and the S1 subword
#                      student, the 14 tools, the general student
#                      p2-hash-t3l-s0 (fp32 and int8, 1 and 4 threads,
#                      latency) and, when their exports exist, the
#                      phase-1 students byte-4x-t3l and byte-4x-hash-t3l
#                      (results/phase1/runs/<name>/export);
#   DIR/timing_punct/  the records of results/speed2/timing_punct: the
#                      released routed pair final-cleanonly48k-s0 and the
#                      general student, timed in the same session;
#   DIR/timing_machine.json  the machine record (record_hardware.py).
# --reps 3 for timing_d31 and 5 for timing_punct, as in the paper.  Each
# configuration is one run_timing.py worker; finished records are kept,
# so the script resumes after an interruption.  To use new records for the
# paper, copy them over results/speed2/timing_d31 / timing_punct and
# results/hardware/timing_machine.json.
#
# ONNX batches of the fastsat configurations: by default the batches the
# paper's sweeps chose (sat-3l-sm: 4 fp32 and 1 int8pc at 1 thread, 4 and
# 4 at 4 threads; sat-1l-sm and sat-3l int8pc: 1 at 1 and 4 threads), so
# the record ids match the paper's.  --sweep reruns the batch sweeps
# (paper-t4sweep, frontier-t1sweep, frontier-t4sweep, frontier-t4sweep-edge)
# first and takes each configuration's batch from them instead (int8pc
# sweeps only; fp32 takes the int8pc optimum).
#
# Setup (skipped when present): int8 SaT models (quantize_sat.py), the S1
# subword student ONNX (students_prep.py, random weights), and
# DIR/models/<student>/ with links to the export plus model.int8.onnx
# (dynamic per-channel int8 quantization of model.onnx, the variant
# scripts/4_export/export_byte_student.py --int8 keeps).
#
# --smoke: a few seconds per configuration (shortened preheat and
# repetitions, no idle gate; recorded as "not a paper measurement") for
# the general student, the routed pair and one tool, into DIR/smoke;
# tests the harness.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
PY="${PYTHON:-$ROOT/.venv/bin/python}"
T=scripts/5_evaluate/timing
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}

OUT=results/speed2/rerun; SWEEP=0; SMOKE=0
while [ $# -gt 0 ]; do
  case "$1" in
    --out) OUT=$2; shift 2 ;;
    --sweep) SWEEP=1; shift ;;
    --smoke) SMOKE=1; shift ;;
    -h|--help) sed -n '2,45p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "run.sh: unknown argument $1" >&2; exit 2 ;;
  esac
done
for d in results/speed2/timing_d31 results/speed2/timing_punct; do
  case "$(realpath -m "$OUT")/" in "$(realpath "$d")"/*|"$(realpath "$d")/")
    echo "run.sh: --out must not be the committed $d" >&2; exit 2 ;; esac
done
mkdir -p "$OUT"

STUDENT=results/phase2/exports/p2-hash-t3l-s0
ROUTED=results/punct/final_models/final-cleanonly48k-s0/routed
PAPER_BATCHES=(--batch sat-3l-sm:1:fp32=4 --batch sat-3l-sm:1:int8pc=1
               --batch sat-3l-sm:4:fp32=4 --batch sat-3l-sm:4:int8pc=4
               --batch sat-1l-sm:1:int8pc=1 --batch sat-1l-sm:4:int8pc=1
               --batch sat-3l:1:int8pc=1 --batch sat-3l:4:int8pc=1)

timing() { nice -n 10 "$PY" $T/run_timing.py "$@"; }

if [ "$SMOKE" = 1 ]; then
  short=(--reps 1 --latency-reps 2 --preheat-s 1 --min-rep-s 0.5
         --load-gate 1000 --timing-dir "$OUT/smoke")
  timing --preset paper --bytestudent "$STUDENT" --routed "$ROUTED" "${short[@]}"
  timing --preset tools --tool pysbd:default "${short[@]}"
  echo "smoke records: $OUT/smoke"
  exit 0
fi

# ---- setup -----------------------------------------------------------------
for m in sat-1l-sm sat-3l-sm sat-3l; do
  if [ ! -f "results/speed2/int8/$m.perchannel.onnx" ]; then
    "$PY" $T/quantize_sat.py
    break
  fi
done
[ -f results/speed2/students/s1_4L_d256_w128.int8.onnx ] || "$PY" $T/students_prep.py

stage() {  # stage <export dir> <name> [int8]: DIR/models/<name>
  local src=$1 dst=$OUT/models/$2
  mkdir -p "$dst"
  ln -sfn "$(realpath "$src/model.onnx")" "$dst/model.onnx"
  ln -sfn "$(realpath "$src/student.json")" "$dst/student.json"
  if [ "${3:-}" = int8 ] && [ ! -f "$dst/model.int8.onnx" ]; then
    "$PY" -c 'import sys
from onnxruntime.quantization import QuantType, quantize_dynamic
quantize_dynamic(sys.argv[1], sys.argv[2], weight_type=QuantType.QInt8, per_channel=True)' \
      "$dst/model.onnx" "$dst/model.int8.onnx.tmp" >&2 && mv "$dst/model.int8.onnx.tmp" "$dst/model.int8.onnx"
  fi
  echo "$dst"
}
STUDENTS=(--bytestudent "$(stage "$STUDENT" p2-hash-t3l-s0 int8)")
for name in byte-4x-t3l byte-4x-hash-t3l; do
  e=results/phase1/runs/$name/export
  if [ -f "$e/model.onnx" ]; then
    STUDENTS+=(--bytestudent "$(stage "$e" "$name")")
  else
    echo "[skip] $name: no $e/model.onnx (export the phase-1 student first)"
  fi
done
"$PY" $T/record_hardware.py --out "$OUT/timing_machine.json"

# ---- timing_d31 --------------------------------------------------------------
MAIN=(--timing-dir "$OUT/timing_d31" --reps 3)
if [ "$SWEEP" = 1 ]; then
  BATCHES=()
  for p in paper-t4sweep frontier-t1sweep frontier-t4sweep frontier-t4sweep-edge; do
    timing --preset $p "${MAIN[@]}"
  done
else
  BATCHES=("${PAPER_BATCHES[@]}")
fi
timing --preset paper "${MAIN[@]}" "${BATCHES[@]}"
timing --preset frontier-t1 "${MAIN[@]}" "${BATCHES[@]}"
timing --preset frontier-t4 "${MAIN[@]}" "${BATCHES[@]}"
timing --preset tools "${MAIN[@]}"
timing --preset paper "${MAIN[@]}" "${STUDENTS[@]}"

# ---- timing_punct --------------------------------------------------------------
timing --preset paper --timing-dir "$OUT/timing_punct" --reps 5 \
  --bytestudent "$STUDENT" --routed "$ROUTED"
echo "timing records: $OUT/timing_d31 $OUT/timing_punct"
