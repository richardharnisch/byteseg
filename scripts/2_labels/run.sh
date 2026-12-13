#!/usr/bin/env bash
# Step 2: teacher labels and the training data file.
#
#   bash scripts/2_labels/run.sh [--root DIR] [--view FILE] [--langs "L ..."]
#       [--label-chars N] [--engine onnxgpu|onnx] [--ort-batch N]
#       [--ud-root DIR] [--python PY]
#
# 1. label_corpus.py: for every language, the first --label-chars characters
#    (whole documents) of the prefix view are cut into a new shard under
#    ROOT/labels/cuts/<lang>/ and labelled by the SaT teacher sat-3l-sm
#    (label_shard.py, one subprocess per unit, stride 256, batch 32); each
#    unit gets a done marker after its target store verifies, so an
#    interrupted run resumes.  The plan is ROOT/labels/label_plan.json
#    (the committed results/phase2/label_plan.json is this file for the
#    paper's run).
# 2. build_training_data.py: ROOT/labels/data/sat-3l-sm.data.json (the
#    trainer's --data: labelled cut shards + their targets per language,
#    UD v2.13 train files as gold) and a sha256 manifest of every input.
# 3. the frozen copy ROOT/labels/data/sat-3l-sm.data.p2_hash.json, the
#    file both students train on (step 3 reads it; a later rerun of 2.
#    does not change it).
#
# The paper's run: --engine onnxgpu --ort-batch 16 over the 81 training
# languages at 20,000,000 characters each.  --engine onnx (CPU) runs the
# same teacher pipeline on the CPU and gives the same labels up to fp32
# accumulation order (see src/byteseg/research/fastinfer_gpu.py).
#
# Options (defaults in brackets):
#   --root DIR         output root shared by steps 2-4 [build]
#   --view FILE        prefix view JSON written by step 1
#                      [data/corpus/p2_view/p2_view.json]
#   --langs "L ..."    languages to label [the 81 training languages:
#                      scripts/3_train/benchmark_langs.py --what train]
#   --label-chars N    characters labelled per language [20000000]
#   --engine E         onnxgpu (CUDA) or onnx (CPU) [onnxgpu]
#   --ort-batch N      chunk rows per ONNX Runtime call [16]
#   --ud-root DIR      UD v2.13 root [data/sateval/external/ud/v2.13]
#   --python PY        interpreter for labelling; onnxgpu needs one with
#                      onnxruntime-gpu and the pip nvidia-*-cu12 wheels
#                      [.venv/bin/python]
#   -h, --help         this text
#
# The teacher model comes from the Hugging Face cache
# (segment-any-text/sat-3l-sm); set HF_HUB_OFFLINE=1 once it is cached.
set -euo pipefail
cd "$(dirname "$0")/../.."

usage() { sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'; }

ROOT=build
VIEW=data/corpus/p2_view/p2_view.json
LANGS=""
LABEL_CHARS=20000000
ENGINE=onnxgpu
ORT_BATCH=16
UD=data/sateval/external/ud/v2.13
PY=.venv/bin/python
TEACHER=sat-3l-sm

while [ $# -gt 0 ]; do
  case $1 in
    --root) ROOT=$2; shift 2 ;;
    --view) VIEW=$2; shift 2 ;;
    --langs) LANGS=$2; shift 2 ;;
    --label-chars) LABEL_CHARS=$2; shift 2 ;;
    --engine) ENGINE=$2; shift 2 ;;
    --ort-batch) ORT_BATCH=$2; shift 2 ;;
    --ud-root) UD=$2; shift 2 ;;
    --python) PY=$2; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option $1 (see --help)" >&2; exit 2 ;;
  esac
done
case $ENGINE in onnx|onnxgpu) ;; *) echo "--engine must be onnx or onnxgpu" >&2; exit 2 ;; esac
[ -n "$LANGS" ] || LANGS=$(.venv/bin/python scripts/3_train/benchmark_langs.py --what train)

W=$ROOT/labels
mkdir -p "$W/logs"
# onnxgpu: put the pip CUDA libraries of the labelling interpreter on the
# loader path (onnxruntime-gpu's CUDA provider dlopens them)
if [ "$ENGINE" = onnxgpu ]; then
  NV=$("$PY" -c "import glob,site; print(':'.join(g for s in site.getsitepackages() for g in glob.glob(s+'/nvidia/*/lib')))")
  [ -z "$NV" ] || export LD_LIBRARY_PATH="$NV${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

echo "== labels: $(echo $LANGS | wc -w) languages, $LABEL_CHARS chars each, engine $ENGINE -> $W"
# shellcheck disable=SC2086
"$PY" scripts/2_labels/label_corpus.py --view "$VIEW" --work "$W" \
  --teachers $TEACHER --langs $LANGS \
  --label-chars "$LABEL_CHARS" --engine "$ENGINE" \
  --ort-batch "$TEACHER=$ORT_BATCH" --tok-workers 0 --stride 256

echo "== training data file"
"$PY" scripts/2_labels/build_training_data.py --work "$W" --teachers $TEACHER \
  --ud-root "$UD"
D=$W/data/$TEACHER.data.p2_hash.json
if [ -f "$D" ]; then
  cmp -s "$W/data/$TEACHER.data.json" "$D" \
    || echo "note: $D exists and differs from the new data file; kept (delete it to refreeze)"
else
  cp "$W/data/$TEACHER.data.json" "$D"
fi
echo "== done: $D"
