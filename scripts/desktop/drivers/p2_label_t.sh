#!/usr/bin/env bash
# p2_label_t.sh (D26/D34): GPU labels of one teacher for every benchmark
# training language into results/phase2 (own cut dirs, p2_fixcuts.sh).
# A P1 language reuses Phase 1's targets only if Phase 1's targets dir
# says (meta.json "teacher") it holds THIS teacher's labels and its done
# marker exists; otherwise it is labelled here. Same label command as
# phase1.sh's label phase (engine onnxgpu, pip CUDA libs, stride 256, 20M
# chars per language); resumable per unit.
# Runs in the main clone (phase1_label.py runs its label subprocesses with
# cwd = its own repo, so code and data must share the checkout); update the
# clone to the commit with the ORT cap only after leg 2's driver has ended.
# Optional 3rd argument: ORT CUDA arena cap in MiB
# (SATC_ORT_GPU_MEM_MB), to share the card with a training run.
# usage: p2_label_t.sh <teacher> <ort-batch> [gpu-mem-MiB]
set -uo pipefail
cd /home/richard/sat-cascade-src
WT=/home/richard/sat-cascade-src
T=${1:?teacher}; OB=${2:-32}; CAP=${3:-}
W=/home/richard/sat-cascade-src/results/phase2
mkdir -p "$W/state/label/$T" "$W/logs"
reused=0
for d in results/phase1/state/label/$T/*; do
  [ -e "$d" ] || continue
  l=$(basename "$d")
  ok=1
  for tg in results/phase1/cuts/$l/*.jsonl.targets; do
    [ -f "$tg/meta.json" ] || { ok=0; break; }
    t=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('teacher'))" "$tg/meta.json")
    [ "$t" = "$T" ] || { ok=0; break; }
  done
  [ $ok = 1 ] || continue
  for tg in results/phase1/cuts/$l/*.jsonl.targets; do
    [ -e "$W/cuts/$l/$(basename "$tg")" ] || ln -s "../../../phase1/cuts/$l/$(basename "$tg")" "$W/cuts/$l/$(basename "$tg")"
  done
  [ -e "$W/state/label/$T/$l" ] || ln -s "../../../../phase1/state/label/$T/$l" "$W/state/label/$T/$l"
  reused=$((reused+1))
done
P=results/distill0/ortgpu_probe/.venv_ortgpu/bin/python
SITE=$($P -c "import site; print(site.getsitepackages()[0])")
NV=$(ls -d $SITE/nvidia/*/lib | tr '\n' ':')
TRAIN=$(.venv/bin/python $WT/scripts/student/benchmark_langs.py --what train --devsets-root data/sateval/devsets)
echo "=== p2 labels $T start $(date -u +%FT%TZ) commit $(git -C $WT rev-parse HEAD) cap ${CAP:-none} ort-batch $OB langs $(echo $TRAIN | wc -w) P1 reused $reused" >> $W/logs/label.log
env "LD_LIBRARY_PATH=${NV}${LD_LIBRARY_PATH:-}" ${CAP:+SATC_ORT_GPU_MEM_MB=$CAP} $P $WT/scripts/student/phase1_label.py \
  --p1-view data/corpus/p2_view/p2_view.json --work $W \
  --teachers $T --langs $TRAIN \
  --label-chars 20000000 --engine onnxgpu \
  --ort-batch "$T=$OB" --tok-workers 0 --stride 256 >> $W/logs/label.log 2>&1
rc=$?
echo "=== p2 labels $T exit $rc $(date -u +%FT%TZ)" >> $W/logs/label.log
exit $rc
