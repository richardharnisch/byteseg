#!/usr/bin/env bash
# Pre-download teacher models + eval data metadata into the project HF
# cache so every compute job can run with HF_HUB_OFFLINE=1 (recommended
# pattern from the SURF ML team; compute-node egress is "available but not
# guaranteed" per research_notes/.../snellius_compute.md section 6).
#
# Submit as a staging job (staging = bulk-transfer partition, 2 SBU per
# thread-hour, 1/4 node max):
#   sbatch --partition=staging --time=01:00:00 --ntasks=1 \
#       --cpus-per-task=1 scripts/corpus/snellius/download_assets.sh
#SBATCH --job-name=corpus-download
#SBATCH --partition=staging
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=01:00:00
#SBATCH --mem=16G

set -euo pipefail
module load 2025
module load Python/3.13.1-GCCcore-14.2.0

PROJECT="${PROJECT:-$HOME/project}"
HF_HOME="$PROJECT/sat-cascade/hf-cache"
mkdir -p "$HF_HOME"
export HF_HOME

VENV="$PROJECT/sat-cascade/venvs/corpus"
"$VENV/bin/python" - <<'EOF'
from huggingface_hub import snapshot_download

# Teachers (sat-12l-sm is the distillation teacher; sat-3l-sm the
# label-noise comparison; both ~0.3-1.2 GB with fp16 ONNX files).
for repo in (
    "segment-any-text/sat-12l-sm",
    "segment-any-text/sat-3l-sm",
):
    p = snapshot_download(
        repo,
        allow_patterns=["*.json", "*.txt", "*.onnx", "*.bin", "tokenizer*"],
    )
    print("downloaded", repo, "->", p)
EOF

du -sh "$HF_HOME"
echo "done - run all jobs with HF_HUB_OFFLINE=1 and HF_HOME=$HF_HOME"
