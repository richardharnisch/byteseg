#!/usr/bin/env bash
# Phase C: wide-C lex-LR campaign + downstream regeneration.
# Waits for any running run_lexical.py to exit (single-writer
# discipline for results.json), then:
# 1. wide-C lex-LR per condition (parallel): C in {10,30,100,300,1000}
#    with the C=10 point seeded from the lex_lr_cgrid10 records;
# 2. merge all part result files into results.json;
# 3. regenerate every downstream table with the wide-C models:
#    ablation (left/right), learning curve, residual symbols (24 sets),
#    pilot comparison (truncated pilot texts), report.
set -euo pipefail
cd "$(dirname "$0")/../.."

PY=".venv/bin/python"
NICE="nice -n 5 env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2"
LOG=results/lexical

echo "== phase C: wait for other run_lexical processes"
while pgrep -f "run_lexical.py --part onefeat" > /dev/null 2>&1; do
  sleep 20
done

echo "== phase C: wide-C lex-LR x3 (parallel)"
for c in clean nopunct_all nopunct_all_lower; do
  $NICE $PY scripts/lexical/run_lexical.py --part lexlr \
      --condition $c --cgrid 10,30,100,300,1000 \
      --seed-model lex_lr_cgrid10 \
      --results-suffix __lexlr_wideC_$c \
      > $LOG/run_lexlr_wideC__$c.log 2>&1 &
done
wait

echo "== phase C: merge"
$NICE $PY scripts/lexical/merge_results.py | tee -a $LOG/phase_c.log

echo "== phase C: ablation left then right"
$NICE $PY scripts/lexical/ablation.py --side left \
    > $LOG/ablation_left.log 2>&1
$NICE $PY scripts/lexical/ablation.py --side right \
    > $LOG/ablation_right.log 2>&1

echo "== phase C: learning curve"
$NICE $PY scripts/lexical/learning_curve.py \
    > $LOG/learning_curve.log 2>&1

echo "== phase C: residual symbols (24 sets)"
$NICE $PY scripts/lexical/residual_symbols.py \
    > $LOG/residual_symbols.log 2>&1

echo "== phase C: pilot comparison (wide-C models)"
$NICE $PY scripts/lexical/pilot_compare.py \
    > $LOG/pilot_compare.log 2>&1

echo "== phase C: report"
$NICE $PY scripts/lexical/report.py > $LOG/report.log 2>&1
tail -2 $LOG/report.log
echo "PHASE C DONE"
