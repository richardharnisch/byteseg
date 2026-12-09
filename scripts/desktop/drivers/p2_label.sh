#!/usr/bin/env bash
# p2_label.sh (D26): sat-3l-sm GPU labels for every benchmark training
# language into results/phase2 (the 20 Phase-1 languages are symlinked
# from results/phase1 and skipped as done). Same label command as
# phase1.sh's label phase (engine onnxgpu, pip CUDA libs, stride 256,
# 20M chars per language); resumable per unit. usage: p2_label.sh <ort-batch>
set -uo pipefail
cd /home/richard/sat-cascade-src
OB=${1:-32}
W=results/phase2
P=results/distill0/ortgpu_probe/.venv_ortgpu/bin/python
SITE=$($P -c "import site; print(site.getsitepackages()[0])")
NV=$(ls -d $SITE/nvidia/*/lib | tr '\n' ':')
TRAIN=$(.venv/bin/python scripts/student/benchmark_langs.py --what train --devsets-root data/sateval/devsets)
# all training languages: Phase 1's 20 are symlinked and done (skipped);
# label_plan.json then lists all of them for the data phase
echo "=== p2 labels start $(date -u +%FT%TZ) commit $(git rev-parse HEAD) ort-batch $OB langs $(echo $TRAIN | wc -w)" >> $W/logs/label.log
env "LD_LIBRARY_PATH=${NV}${LD_LIBRARY_PATH:-}" $P scripts/student/phase1_label.py \
  --p1-view data/corpus/p2_view/p2_view.json --work $W \
  --teachers sat-3l-sm --langs $TRAIN \
  --label-chars 20000000 --engine onnxgpu \
  --ort-batch "sat-3l-sm=$OB" --tok-workers 0 --stride 256 >> $W/logs/label.log 2>&1
rc=$?
echo "=== p2 labels exit $rc $(date -u +%FT%TZ)" >> $W/logs/label.log
exit $rc
