#!/usr/bin/env bash
# Step 3: train the two byte-level students on the step-2 data file.
#
#   bash scripts/3_train/run.sh [--root DIR] [--student general|clean|both]
#       [--seeds "0 1 2"] [--device cuda|cpu] [--threads N] [--steps N]
#       [--dev-langs "L ..."] [--data FILE] [--ud-root DIR]
#
# Both students share one architecture: hash variant, 7 dilated residual
# convolution blocks (dilations 1..64) of width 96 over 16-dim byte
# embeddings, plus hashed byte n-gram embeddings (orders 3,4,6,8; 2^20
# buckets of dim 16).  Both train on windows of 4,096 bytes, batch 16,
# AdamW lr 1e-3 with warm-up and cosine decay, evaluate on the UD dev
# splits every 500 steps and keep best.pt by the clean dev macro F1.
#
#   general student  run p2-hash-t3l-s<seed>: 12,000 steps over the
#       default view mix (clean 0.34, moses_lower 0.33, nopunct_lower 0.17,
#       lower 0.08, moses_nopunct 0.08; Moses views by sacremoses), gold
#       sentences decontaminated against data/corpus/decontam.
#   clean-text student  run p5-cleanonly48k-s<seed>: 48,000 steps; the
#       corpus is built with the view mix clean 0.75 / lower 0.25 and
#       sampling is restricted to the clean view (--view-filter clean);
#       web documents and gold sentences are also filtered against the
#       development-set index data/corpus/decontam_dev
#       (--web-decontam-index); snapshots step_<n>.pt at 12k/24k/36k/48k
#       (seed 0) or 48k.  It reads the same data file as the general
#       student.
#
# Every run lives in ROOT/runs/<run name>/ (best.pt, last.pt, logs, the
# corpus cache).  A run resumes from last.pt when restarted; a finished run
# (train_summary.json present) is skipped.  Seeds run one after another.
#
# Options (defaults in brackets):
#   --root DIR          output root shared by steps 2-4 [build]
#   --student S         general, clean or both [both]
#   --seeds "S ..."     seeds [0 1 2]
#   --device D          cuda or cpu [cuda]
#   --threads N         torch CPU threads [3]
#   --steps N           schedule length (smoke tests only; the paper's run:
#                       12000 general, 48000 clean) [per student]
#   --dev-langs "L ..." UD dev languages for checkpoint selection [the 48
#                       training languages with a UD dev split:
#                       benchmark_langs.py --what uddev]
#   --data FILE         training data file
#                       [ROOT/labels/data/sat-3l-sm.data.p2_hash.json]
#   --ud-root DIR       UD v2.13 root [data/sateval/external/ud/v2.13]
#   -h, --help          this text
set -euo pipefail
cd "$(dirname "$0")/../.."

usage() { sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'; }

ROOT=build
STUDENT=both
SEEDS="0 1 2"
DEVICE=cuda
THREADS=3
STEPS=""
DEVL=""
DATA=""
UD=data/sateval/external/ud/v2.13
PY=.venv/bin/python

while [ $# -gt 0 ]; do
  case $1 in
    --root) ROOT=$2; shift 2 ;;
    --student) STUDENT=$2; shift 2 ;;
    --seeds) SEEDS=$2; shift 2 ;;
    --device) DEVICE=$2; shift 2 ;;
    --threads) THREADS=$2; shift 2 ;;
    --steps) STEPS=$2; shift 2 ;;
    --dev-langs) DEVL=$2; shift 2 ;;
    --data) DATA=$2; shift 2 ;;
    --ud-root) UD=$2; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option $1 (see --help)" >&2; exit 2 ;;
  esac
done
case $STUDENT in general|clean|both) ;; *) echo "--student must be general, clean or both" >&2; exit 2 ;; esac
[ -n "$DATA" ] || DATA=$ROOT/labels/data/sat-3l-sm.data.p2_hash.json
[ -f "$DATA" ] || { echo "no data file $DATA (run scripts/2_labels/run.sh first)" >&2; exit 1; }
[ -n "$DEVL" ] || DEVL=$($PY scripts/3_train/benchmark_langs.py --what uddev --ud-root "$UD")
RUNS=$ROOT/runs
mkdir -p "$RUNS"

ARCH=(--dim 16 --width 96 --variant hash --hash-orders 3,4,6,8
      --hash-buckets 1048576 --hash-dim 16)
COMMON=(--data "$DATA" --device "$DEVICE" --threads "$THREADS"
        --batch 16 --window 4096 --lr 1e-3
        --eval-every 500 --save-every 500
        --ud-root "$UD" --moses-backend sacre
        --decontam-index data/corpus/decontam
        --dev-criterion clean --out "$RUNS")

finished() { [ -f "$RUNS/$1/train_summary.json" ] && [ -f "$RUNS/$1/best.pt" ]; }

for s in $SEEDS; do
  if [ "$STUDENT" != clean ]; then
    n=p2-hash-t3l-s$s
    if finished "$n"; then
      echo "== $n finished already"
    else
      echo "== train $n"
      # shellcheck disable=SC2086
      $PY scripts/3_train/train_byte_student.py "${ARCH[@]}" --name "$n" \
        "${COMMON[@]}" --steps "${STEPS:-12000}" --seed "$s" \
        --dev-langs $DEVL --dev-views clean nopunct_lower moses_lower
    fi
  fi
  if [ "$STUDENT" != general ]; then
    n=p5-cleanonly48k-s$s
    snaps="48000"; [ "$s" = 0 ] && snaps="12000 24000 36000 48000"
    if finished "$n"; then
      echo "== $n finished already"
    else
      echo "== train $n"
      # shellcheck disable=SC2086
      $PY scripts/3_train/train_byte_student.py "${ARCH[@]}" --name "$n" \
        "${COMMON[@]}" --steps "${STEPS:-48000}" --seed "$s" \
        --snapshot-steps $snaps \
        --web-decontam-index data/corpus/decontam_dev \
        --views clean:0.75,lower:0.25 --view-filter clean \
        --dev-langs $DEVL --dev-views clean
    fi
  fi
done
echo "== done: $RUNS"
