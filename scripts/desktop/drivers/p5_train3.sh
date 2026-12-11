#!/usr/bin/env bash
# p5_train3.sh (D45 leads 4+5): 81-language clean-text specialists with the
# dev index, run as p5-<variant>-s<seed>:
#   clean48k  width 96, 7 blocks (the current student's shape)
#   deep48k   width 76, 11 blocks (dilations 1..64,1,2,4,8): the abl-deep
#             cycle with the hashed table at the current computation
#             (193,116 vs 196,704 MACs/byte)
# Both: views clean 0.75 / lower 0.25, 48,000 steps, dev views clean,
# checkpoint by clean dev; snapshots at 12k/24k/36k/48k for seed 0, at 48k
# for other seeds; exports export_best and export_<step>.
# The corpus cache is shared per seed (its identity has no architecture):
# $W/runs/p5-clean48k-s<seed>/corpus_cache, built by whichever run comes
# first (seed 0: already built by p5_train.sh).
# usage: p5_train3.sh <commit> <variant>:<seed>...
set -uo pipefail
C=$1; shift
cd /home/richard/sat-cascade-src
[ "$(git rev-parse HEAD)" = "$C" ] || { echo "REFUSING: HEAD $(git rev-parse HEAD) != $C"; exit 1; }
W=/home/richard/sat-cascade-src/results/p5
PY=.venv/bin/python
LOG=$W/logs/p5_train.log; mkdir -p $W/logs $W/state $W/runs
D=/home/richard/sat-cascade-src/results/phase2/data/sat-3l-sm.data.p2_hash.json
DEVIDX=/home/richard/p5_data/decontam_dev
UD=/home/richard/sat-cascade-src/data/sateval/external/ud/v2.13
DEVL=$($PY scripts/student/benchmark_langs.py --what uddev --devsets-root data/sateval/devsets --ud-root $UD)
echo "=== p5_train3 $(date -u +%FT%TZ) commit $C runs $* dev-langs $(echo $DEVL | wc -w)" >> $LOG
(cd $DEVIDX && sha256sum -c --quiet PINS.local) >> $LOG 2>&1 || { echo "=== REFUSING: dev index pins" >> $LOG; exit 1; }
for spec in "$@"; do
  var=${spec%%:*}; seed=${spec#*:}
  case $var in
    clean48k) ARCH=(--dim 16 --width 96 --variant hash --hash-orders 3,4,6,8 --hash-buckets 1048576 --hash-dim 16) ;;
    deep48k)  ARCH=(--dim 16 --width 76 --dilations 1,2,4,8,16,32,64,1,2,4,8 --variant hash --hash-orders 3,4,6,8 --hash-buckets 1048576 --hash-dim 16) ;;
    *) echo "=== unknown variant $var" >> $LOG; continue ;;
  esac
  name=p5-$var-s$seed
  SNAPS="48000"; [ "$seed" = 0 ] && SNAPS="12000 24000 36000 48000"
  CACHE=$W/runs/p5-clean48k-s$seed/corpus_cache
  [ -f "$W/state/$name.done" ] && { echo "=== $name done already" >> $LOG; continue; }
  echo "=== $name train start $(date -u +%FT%TZ) cache $CACHE" >> $LOG
  HF_HUB_OFFLINE=1 $PY scripts/student/train_byte_student.py "${ARCH[@]}" --name $name \
    --data $D --device cuda --threads 3 \
    --steps 48000 --batch 16 --window 4096 --lr 1e-3 --seed $seed \
    --eval-every 500 --save-every 500 --snapshot-steps $SNAPS \
    --ud-root $UD --dev-langs $DEVL --moses-backend sacre \
    --decontam-index /home/richard/sat-cascade-src/data/corpus/decontam \
    --web-decontam-index $DEVIDX \
    --views clean:0.75,lower:0.25 --dev-views clean --dev-criterion clean \
    --corpus-cache $CACHE \
    --out $W/runs >> $W/logs/train_$name.log 2>&1 \
    || { echo "=== $name train FAILED rc=$? $(date -u +%FT%TZ)" >> $LOG; continue; }
  ok=1
  HF_HUB_OFFLINE=1 $PY scripts/student/export_byte_student.py $W/runs/$name/best.pt $W/runs/$name/export_best --threads 3 \
    >> $W/logs/train_$name.log 2>&1 || ok=0
  for s in $SNAPS; do
    HF_HUB_OFFLINE=1 $PY scripts/student/export_byte_student.py $W/runs/$name/step_$s.pt $W/runs/$name/export_$s --threads 3 \
      >> $W/logs/train_$name.log 2>&1 || ok=0
  done
  [ $ok = 1 ] || { echo "=== $name export FAILED $(date -u +%FT%TZ)" >> $LOG; continue; }
  date -Is > "$W/state/$name.done"
  echo "=== $name trained + exported $(date -u +%FT%TZ)" >> $LOG
done
echo "=== p5_train3 ended $(date -u +%FT%TZ) ($*)" >> $LOG
