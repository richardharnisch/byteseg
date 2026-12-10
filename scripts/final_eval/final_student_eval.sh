#!/usr/bin/env bash
# final_student_eval.sh - the ONE logged test evaluation of each final
# student seed and everything the paper's tables need from it. Codeserver.
#
#   bash scripts/final_eval/final_student_eval.sh <variant> <seed>...
#
# For each seed N = p2-<variant>-t3l-s<seed>:
#  1. copies the desktop export (results/phase2/runs/N/export, with the D35
#     threshold written by apply_threshold.py) to results/phase2/exports/N
#     (model.onnx gitignored; sha256 recorded) and refuses an export
#     without the D35 threshold record;
#  2. run_eval on test: every benchmark language, ud/opus100/ersatz, clean
#     and corrupted, two workers over language shards (par_eval.sh), each
#     cell logged in results/final/TEST_LOG.jsonl (refused if already run);
#  3. run_secondary on test: SEPP surprise test, tweets, sentence pairs;
#  4. compare.py against fastsat sat-3l-sm s256 fp32 (the claim's margins
#     -0.5 clean / -1.0 corrupted) and against every tool (tools_gate.py
#     --split test), into results/final/compare/.
# Waits for the timing stop file between steps; never selects anything
# (the threshold was fixed on dev before this runs).
set -euo pipefail
cd "$(dirname "$0")/../.."
V=$1; shift
S=/home/richard/.hermes-sat-cascade/cache/scratch
DESK=/home/richard/sat-cascade-src/results/phase2/runs
LANGS=$(PYTHONPATH=src .venv/bin/python -c "from microsplit import final_eval as fe; print(' '.join(fe.MAIN_TABLE_LANGS))")
SLANGS=$(.venv/bin/python scripts/student/benchmark_langs.py --what all --devsets-root data/sateval/devsets)
L=results/final/final_student_eval.log
mkdir -p results/phase2/exports results/final/compare
# number of languages with a done line for this export (0 if none; set -e
# safe: grep -c exits 1 on no match, sort exits 2 on a missing file)
done_count() { { sort -u results/final/par_eval_final$1.log.done 2>/dev/null || true; } | grep -c "\"bytestudent:$2 " || true; }
pause() { while [ -f $S/STOP_ACCURACY ] || pgrep -f '[c]ache/scratch/paper_timing.sh' >/dev/null; do sleep 60; done; }
for s in "$@"; do
  N=p2-$V-t3l-s$s
  E=$PWD/results/phase2/exports/$N
  echo "=== $N start $(date -u +%FT%TZ) commit $(git rev-parse HEAD)" >> $L
  if [ ! -f "$E/student.json" ]; then
    mkdir -p "$E" && dpull "$DESK/$N/export" "$E" >> $L 2>&1
  fi
  .venv/bin/python - "$E/student.json" <<'EOF' >> $L
import json, sys
d = json.load(open(sys.argv[1]))
rec = d.get("threshold_selection") or {}
if "threshold_exported" not in d or not rec:
    sys.exit(f"REFUSING: {sys.argv[1]} has no D35 threshold record "
             "(apply_threshold.py); not a final export")
print("threshold", d["threshold"], "exported", d["threshold_exported"], rec.get("rule"))
EOF
  (cd results/phase2/exports && sha256sum $N/* ) > results/phase2/exports/$N.sha256
  # main cells: re-run the par_eval shards until all 81 languages have their
  # done line (a timing block's stop file makes par_eval return early)
  NL=$(echo $LANGS | wc -w)
  for attempt in 1 2 3 4 5 6; do
    have=$(done_count "$s" "$E")
    [ "$have" -ge "$NL" ] && break
    pause
    bash scripts/final_eval/par_eval.sh test "clean corrupted" 2 final$s "bytestudent:$E" >> $L 2>&1
  done
  have=$(done_count "$s" "$E")
  [ "$have" -ge "$NL" ] || { echo "=== $N main cells incomplete ($have/$NL); stop" >> $L; exit 1; }
  for task in sepp tweets; do
    pause
    HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 nice -n 5 .venv/bin/python scripts/final_eval/run_secondary.py \
      --system "bytestudent:$E" --task $task --split test --threads 1 >> $L 2>&1
  done
  for l in $SLANGS; do
    pause
    HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 nice -n 5 .venv/bin/python scripts/final_eval/run_secondary.py \
      --system "bytestudent:$E" --task pairs --split test --langs $l --threads 1 >> $L 2>&1
  done
  OMP_NUM_THREADS=1 nice -n 5 .venv/bin/python scripts/final_eval/compare.py \
    --a "bytestudent:$E" --b fastsat:sat-3l-sm:s256:fp32 --split test \
    --langs $LANGS --datasets ud opus100 ersatz --variants clean corrupted \
    --margin-clean -0.5 --margin-corrupted -1.0 \
    --out results/final/compare/${N}__vs__sat-3l-sm_fp32.json >> $L 2>&1
  OMP_NUM_THREADS=1 nice -n 5 .venv/bin/python scripts/final_eval/tools_gate.py \
    --student "bytestudent:$E" --tag $N --split test --results-root results/final/test \
    --tools-root results/final/test --langs $LANGS --variants clean corrupted \
    --out-dir results/final/compare/tools >> $L 2>&1
  echo "=== $N done $(date -u +%FT%TZ)" >> $L
done
