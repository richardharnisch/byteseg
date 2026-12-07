#!/usr/bin/env bash
# Phase B orchestration for the lexical baselines.
# Assumes the three per-condition lex-LR runs (run_lexlr --part lexlr
# --condition X --results-suffix __lexlr_X) are DONE.
# Runs: merge -> multi x3 (parallel, SGD) + ablation (sequential sides)
# -> learning curve -> final merge -> pilot comparison -> report.
# All under nice 5; at most 4 concurrent single-threaded processes.
set -euo pipefail
cd "$(dirname "$0")/../.."          # sat-cascade/

PY=".venv/bin/python"
NICE="nice -n 5 env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2"

echo "== phase B: merge results"
$NICE $PY scripts/lexical/merge_results.py

echo "== phase B: multilingual lex-LR x3 (parallel)"
for c in clean nopunct_all nopunct_all_lower; do
  $NICE $PY scripts/lexical/run_lexical.py --part multi --condition $c \
      --results-suffix __multi_$c \
      > results/lexical/run_multi__$c.log 2>&1 &
done
wait

echo "== phase B: ablation left then right (sequential)"
$NICE $PY scripts/lexical/ablation.py --side left \
    > results/lexical/ablation_left.log 2>&1
$NICE $PY scripts/lexical/ablation.py --side right \
    > results/lexical/ablation_right.log 2>&1
echo "== phase B: learning curve (parallel with ablation would be fine;"
echo "   kept sequential-here for a <=4-process cap)"
$NICE $PY scripts/lexical/learning_curve.py \
    > results/lexical/learning_curve.log 2>&1

echo "== phase B: final merge"
$NICE $PY scripts/lexical/merge_results.py

echo "== phase B: pilot comparison"
$NICE $PY scripts/lexical/pilot_compare.py \
    > results/lexical/pilot_compare.log 2>&1

echo "== phase B: report"
$NICE $PY scripts/lexical/report.py > results/lexical/report.log 2>&1
cat results/lexical/report.log
echo "PHASE B DONE"
