#!/usr/bin/env bash
# Sampling job array: one FineWeb-2/HPLT language per array task.
# Resumable: state files + dedup logs make a re-run of a task idempotent
# (already-accepted documents are skipped; a torn trailing shard restarts).
# Each task uses ONE core (streaming is network-bound; measured rate on
# the laptop: ~230k chars/s incl. download; 200M chars <~ 20 min).
#
# Submit:
#   sbatch --array=0-84%8 scripts/corpus/snellius/sample_corpus_array.sh
# (85 tasks, <= 8 concurrent; %N throttles our own footprint.)
#SBATCH --job-name=corpus-sample
#SBATCH --partition=rome
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=00:59:00
#SBATCH --mem=8G
#SBATCH --array=0-84%8

set -euo pipefail
module load 2025
module load Python/3.13.1-GCCcore-14.2.0

PROJECT="${PROJECT:-$HOME/project}"
export HF_HOME="$PROJECT/sat-cascade/hf-cache"
export HF_HUB_ENABLE_HF_TRANSFER=0
# sampling needs egress; keep offline=0 here. If compute nodes turn out
# to be blocked (test: curl -sI https://huggingface.co), move this script
# to --partition=staging (2 SBU/thread-hour instead of 1 SBU/core-hour).

REPO="$PROJECT/sat-cascade"
VENV="$REPO/venvs/corpus"
OUT="$REPO/corpus/samples"
DECONTAM="$REPO/corpus/decontam"
mkdir -p "$OUT" "$REPO/logs"
echo $$ > "$REPO/logs/sample.$SLURM_ARRAY_TASK_ID.pid"

mapfile -t LANGS < "$REPO/scripts/corpus/snellius/langs.txt"
LANG="${LANGS[$SLURM_ARRAY_TASK_ID]}"

nice -n 10 "$VENV/bin/python" "$REPO/scripts/corpus/sample.py" \
    --lang "$LANG" \
    --out "$OUT" \
    --decontam-index "$DECONTAM" \
    --on-contaminated drop \
    --shard-chars 100000000 \
    2>&1 | tee -a "$REPO/logs/sample.$LANG.log"

# NOTE: the decontamination index must exist BEFORE the array starts
# (sample.py applies it inline; measured cost 0.6 ms/doc, and the merged
# memmap cache loads in <0.1 s per task). Build it once with:
#   "$VENV/bin/python" "$REPO/scripts/corpus/build_decontam_index.py"
# and rebuild whenever data/sateval/evalsets changes.
