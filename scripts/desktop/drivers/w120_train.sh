#!/usr/bin/env bash
# w120_train.sh (D33): the size lever at its admissible maximum. After the
# leg-2 driver ends (GPU free), train byte-w120-t3l (ByteFC width 120 =
# 1.56x the 4x's MACs/byte, sat-3l-sm targets, leg 1's recipe and dev
# languages, the 4x's corpus cache), export, done marker; G1 via
# g1_fast.sh. Resumable (the trainer resumes from last.pt).
set -uo pipefail
cd /home/richard/sat-cascade-src
W=results/phase1
N=byte-w120-t3l
LOG=$W/logs/train_$N.log
echo "=== $N queued $(date -u +%FT%TZ) commit $(git rev-parse HEAD)" >> $LOG
while :; do
  e=$(awk '/^=== leg2 attempt/{e=""} /^EXIT:/{e=$0} END{print e}' $W/leg2_launcher.log)
  [ -n "$e" ] && break
  sleep 60
done
echo "=== leg 2 ended ($e); $N starts $(date -u +%FT%TZ)" >> $LOG
if [ ! -f "$W/state/train/$N.done" ]; then
  .venv/bin/python scripts/student/train_byte_student.py \
    --dim 16 --width 120 --variant res --name $N \
    --data $W/data/sat-3l-sm.data.json --device cuda --threads 6 \
    --steps 12000 --batch 16 --window 4096 --lr 1e-3 --seed 0 \
    --eval-every 500 --save-every 500 \
    --ud-root data/sateval/external/ud/v2.13 \
    --dev-langs en de fr es ru pl it tr hi ko zh ja ar fa he el vi fi ta \
    --decontam-index data/corpus/decontam --moses-backend sacre \
    --dev-views clean nopunct_lower moses_lower --dev-criterion clean \
    --corpus-cache $W/runs/byte-4x-t3l/corpus_cache \
    --out $W/runs >> $LOG 2>&1 || { echo "=== $N train FAILED rc=$? $(date -u +%FT%TZ)" >> $LOG; exit 1; }
  .venv/bin/python scripts/student/export_byte_student.py $W/runs/$N/best.pt $W/runs/$N/export --threads 6 >> $LOG 2>&1 \
    || { echo "=== $N export FAILED $(date -u +%FT%TZ)" >> $LOG; exit 1; }
  mkdir -p $W/state/train; date -Is > $W/state/train/$N.done
fi
echo "=== $N trained + exported $(date -u +%FT%TZ)" >> $LOG
