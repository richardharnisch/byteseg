#!/usr/bin/env bash
# hash2_train.sh (D36): byte-4x-hash2-t3l = byte-4x-hash-t3l with more
# lookup memory: byte n-gram orders 2,3,4,5,6,8,12 (7 lookups per byte),
# 2^21 buckets x 16 (33.6M table parameters, 134 MB fp32); everything else
# as byte-4x-t3l (dim 16, width 96, dilations 1..64, sat-3l-sm labels from
# the 4x's corpus cache, identity-checked, no rebuild fallback; 12,000 x 16
# x 4,096, lr 1e-3, seed 0, same views, dev languages, selection rule).
# Starts when byte-w120-t3l is trained (GPU memory beside the labeller).
# Then export, the same dev cells and compares as g1_fast.sh, main clone.
set -uo pipefail
R=/home/richard/sat-cascade-src
cd $R
W=$R/results/phase1
N=byte-4x-hash2-t3l
LOG=$W/logs/train_$N.log
PY=$R/.venv/bin/python
LANGS="en de fr es ru pl it tr hi ko zh ja th ar fa he el vi fi ta"
D=$W/data/sat-3l-sm.data.d34copy.json
echo "=== $N queued $(date -u +%FT%TZ)" >> $LOG
while [ ! -f $W/state/train/byte-w120-t3l.done ]; do
  grep -q -E 'train FAILED|export FAILED|REFUSING' $W/logs/train_byte-w120-t3l.log 2>/dev/null && break
  sleep 60
done
echo "=== $N starts $(date -u +%FT%TZ) commit $(git rev-parse HEAD)" >> $LOG
if [ ! -f "$W/state/train/$N.done" ]; then
  want=$(sha256sum $D | cut -c1-64)
  have=$($PY -c "import json,sys; print(json.load(open(sys.argv[1]))['identity']['data_sha256'])" $W/runs/byte-4x-t3l/corpus_cache/manifest.json)
  [ "$want" = "$have" ] || { echo "=== REFUSING: cache data_sha256 $have != spec $want $(date -u +%FT%TZ)" >> $LOG; exit 1; }
  HF_HUB_OFFLINE=1 $PY scripts/student/train_byte_student.py \
    --dim 16 --width 96 --variant hash --hash-orders 2,3,4,5,6,8,12 \
    --hash-buckets 2097152 --hash-dim 16 --name $N \
    --data $D --device cuda --threads 4 \
    --steps 12000 --batch 16 --window 4096 --lr 1e-3 --seed 0 \
    --eval-every 500 --save-every 500 \
    --ud-root data/sateval/external/ud/v2.13 \
    --dev-langs en de fr es ru pl it tr hi ko zh ja ar fa he el vi fi ta \
    --decontam-index $R/data/corpus/decontam --moses-backend sacre \
    --dev-views clean nopunct_lower moses_lower --dev-criterion clean \
    --corpus-cache $W/runs/byte-4x-t3l/corpus_cache --out $W/runs >> $LOG 2>&1 \
    || { echo "=== $N train FAILED rc=$? $(date -u +%FT%TZ)" >> $LOG; exit 1; }
  HF_HUB_OFFLINE=1 $PY scripts/student/export_byte_student.py $W/runs/$N/best.pt $W/runs/$N/export --threads 4 >> $LOG 2>&1 \
    || { echo "=== $N export FAILED $(date -u +%FT%TZ)" >> $LOG; exit 1; }
  mkdir -p $W/state/train; date -Is > $W/state/train/$N.done
fi
echo "=== $N trained + exported $(date -u +%FT%TZ)" >> $LOG
bash /home/richard/g1_fast.sh $N
