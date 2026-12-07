#!/usr/bin/env bash
# Environment setup for the corpus pipeline on Snellius (Phase 0 item 4).
# Run ONCE on a login node (module loading only; the pip install takes a
# few minutes and must NOT run on the login node if it takes long - then
# submit it as a short staging/cbuild job instead; login-node commands
# are killed after ~15 minutes per SURF docs).
#
# Layout (see README.md for the data placement rationale):
#   $PROJECT/sat-cascade/            project space (persistent, 500 GB)
#     ├─ venvs/corpus/              this environment
#     ├─ corpus/samples/            sampled jsonl.zst shards
#     ├─ corpus/decontam/           decontamination index
#     ├─ hf-cache/                  pre-downloaded models/datasets
#     └─ corpus/targets/            teacher uint8 targets (or scratch)
#   $ScratchShared/sat-cascade/     fast staging for active jobs (14-day purge)
set -euo pipefail

module load 2025
module load Python/3.13.1-GCCcore-14.2.0

PROJECT="${PROJECT:-$(pwd)}"
VENV="$PROJECT/sat-cascade/venvs/corpus"
python -m venv "$VENV"
"$VENV/bin/pip" install --upgrade pip
"$VENV/bin/pip" install -r "$(dirname "$0")/requirements.corpus.txt"

# Teacher labelling needs the model runtime. Use the EasyBuild PyTorch
# module for CUDA (documented path) plus pip onnxruntime-gpu, OR a plain
# pip install; pick one and record versions with pip freeze.
# module load PyTorch/2.9.1-foss-2025a-CUDA-12.8.0   # then:
# "$VENV/bin/pip" install onnxruntime-gpu           # CUDA 12.x builds

"$VENV/bin/pip" freeze > "$PROJECT/sat-cascade/venvs/corpus-freeze.txt"
echo "corpus venv ready at $VENV"
