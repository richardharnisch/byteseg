#!/usr/bin/env bash
# SaT smoke runs: all 6 wtpsplit SaT models + one ONNX check.
# Sequential single process, capped at 4 threads (machine rule).
set -u
cd "$(dirname "$0")"
PY=../../.venv/bin/python
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
for v in sat-1l sat-3l sat-12l sat-1l-sm sat-3l-sm sat-12l-sm sat-3l-sm-onnx; do
  echo "#### SMOKE sat variant=$v ($(date +%H:%M:%S))"
  $PY run_smoke.py adapter_sat --variant "$v" || echo "#### VARIANT $v FAILED ($(date +%H:%M:%S))"
done
echo "#### ALL SAT DONE ($(date +%H:%M:%S))"
