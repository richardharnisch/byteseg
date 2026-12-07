#!/usr/bin/env bash
# Teacher labelling job array: sat-12l-sm probabilities (uint8/char) for
# every sampled shard, in <= 1 h resumable chunks. One GPU per task; the
# array is over shard batches; a shard is skipped when its .targets dir
# already verifies, so re-running a failed array task costs nothing.
# HF_HUB_OFFLINE=1: models come from the project HF cache pre-downloaded
# by download_assets.sh (never from the network inside a GPU job).
#
# Submit (gpu_h100 = 192 SBU/GPU-hour, gpu_a100 = 128 SBU/GPU-hour):
#   sbatch --partition=gpu_h100 --gpus-per-node=1 --cpus-per-task=16 \
#       --mem=150G --time=00:59:00 \
#       --array=0-19%4 scripts/corpus/snellius/teacher_label_array.sh
#
# Sizing (see README.md): sat-12l-sm at stride 128 ~ 212 MFLOPs/char;
# one 100M-char shard ~ 3-6 min on one H100 at realistic MFU, so each task
# processes ~8-10 shards; 10B chars -> ~100 shards -> ~10-20 array tasks.
#SBATCH --job-name=corpus-teacher
#SBATCH --partition=gpu_h100
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=150G
#SBATCH --time=00:59:00
#SBATCH --array=0-19%4

set -euo pipefail
module load 2025
module load Python/3.13.1-GCCcore-14.2.0
module load PyTorch/2.9.1-foss-2025a-CUDA-12.8.0

export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
PROJECT="${PROJECT:-$HOME/project}"
export HF_HOME="$PROJECT/sat-cascade/hf-cache"
export HF_HUB_OFFLINE=1          # models pre-downloaded to $HF_HOME
export TOKENIZERS_PARALLELISM=false

REPO="$PROJECT/sat-cascade"
VENV="$REPO/venvs/corpus"
SAMPLES="$REPO/corpus/samples"
TARGETS="$REPO/corpus/targets"
mkdir -p "$TARGETS" "$REPO/logs"
echo $$ > "$REPO/logs/teacher.$SLURM_ARRAY_TASK_ID.pid"

# shard -> task assignment: round-robin by index, resumable per shard
mapfile -t SHARDS < <(find "$SAMPLES" -name '*.jsonl.zst' ! -name '*.dedup*' \
    | grep -v '\.targets' | sort)
NTASK_MAX=${SLURM_ARRAY_TASK_COUNT:-20}

label_shard () {
    local shard="$1" rel out
    rel="${shard#"$SAMPLES"/}"
    out="$TARGETS/${rel}.targets"
    if [ -f "$out/meta.json" ] && \
       "$VENV/bin/python" "$REPO/scripts/corpus/label_shard.py" \
           --verify "$out" >/dev/null 2>&1; then
        echo "skip (done): $rel"
        return 0
    fi
    nice -n 10 "$VENV/bin/python" "$REPO/scripts/corpus/label_shard.py" \
        --shard "$shard" --engine onnx --model sat-12l-sm \
        --stride 128 --batch 32 --out "$out" \
        2>&1 | tee -a "$REPO/logs/teacher.$rel.log"
}

# simple round-robin over array tasks, stop before the walltime cliff
START=$SECONDS
for i in "${!SHARDS[@]}"; do
    if [ $(( i % NTASK_MAX )) -ne "$SLURM_ARRAY_TASK_ID" ]; then
        continue
    fi
    if [ $(( SECONDS - START )) -gt 3000 ]; then
        echo "walltime guard hit; resubmit the array to continue"
        break
    fi
    label_shard "${SHARDS[$i]}"
done
