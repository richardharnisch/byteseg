#!/usr/bin/env bash
# p2_train.sh (D26/D30, 9 Dec): the all-language student, seeds in parallel
# on the one GPU (byte-4x trains in about 2.35 GB of GPU memory and about
# 2.4 GB RSS, measured in leg 1). Same trainer command as phase1.sh's train
# phase (teacher sat-3l-sm, its recipe), work dir results/phase2. Each seed:
# train -> export -> done marker (phase1.sh's layout, so its dev phase and
# g1_run-style compares find it). usage: p2_train.sh <size> <steps> <lr> <seed>...
set -uo pipefail
cd /home/richard/sat-cascade-src
SIZE=$1; STEPS=$2; LR=$3; shift 3
W=/home/richard/sat-cascade-src/results/phase2
PY=.venv/bin/python
LOG=$W/logs/p2_train.log; mkdir -p $W/logs $W/state/train $W/runs
DEVL=$($PY scripts/student/benchmark_langs.py --what uddev --devsets-root data/sateval/devsets --ud-root data/sateval/external/ud/v2.13)
echo "=== p2_train $(date -u +%FT%TZ) commit $(git rev-parse HEAD) size $SIZE steps $STEPS lr $LR seeds $* dev-langs $(echo $DEVL | wc -w)" >> $LOG
if [ ! -f $W/state/phase_data.done ]; then
  $PY scripts/student/phase1_data.py --work $W --teachers sat-3l-sm --ud-root data/sateval/external/ud/v2.13 >> $W/logs/data.log 2>&1 \
    || { echo "=== data phase FAILED $(date -u +%FT%TZ)" >> $LOG; exit 1; }
  date -Is > $W/state/phase_data.done
  echo "=== data phase done $(date -u +%FT%TZ)" >> $LOG
fi
one() {
  local seed=$1 name="p2-${SIZE}-t3l-s$1"
  [ -f "$W/state/train/$name.done" ] && { echo "=== $name done already" >> $LOG; return 0; }
  echo "=== $name train start $(date -u +%FT%TZ)" >> $LOG
  $PY scripts/student/train_byte_student.py --size $SIZE --variant res --name $name \
    --data $W/data/sat-3l-sm.data.json --device cuda --threads 3 \
    --steps $STEPS --batch 16 --window 4096 --lr $LR --seed $seed \
    --eval-every 500 --save-every 500 --ud-root data/sateval/external/ud/v2.13 \
    --dev-langs $DEVL --decontam-index data/corpus/decontam --moses-backend sacre \
    --dev-views clean nopunct_lower moses_lower --dev-criterion clean \
    --out $W/runs >> $W/logs/train_$name.log 2>&1 \
    || { echo "=== $name train FAILED rc=$? $(date -u +%FT%TZ)" >> $LOG; return 1; }
  $PY scripts/student/export_byte_student.py $W/runs/$name/best.pt $W/runs/$name/export --threads 3 \
    >> $W/logs/train_$name.log 2>&1 || { echo "=== $name export FAILED $(date -u +%FT%TZ)" >> $LOG; return 1; }
  date -Is > "$W/state/train/$name.done"
  echo "=== $name trained + exported $(date -u +%FT%TZ)" >> $LOG
}
for s in "$@"; do one "$s" & sleep 20; done
wait
echo "=== p2_train all seeds ended $(date -u +%FT%TZ)" >> $LOG
