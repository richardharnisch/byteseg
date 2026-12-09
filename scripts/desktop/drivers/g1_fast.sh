#!/usr/bin/env bash
# g1_fast.sh (D17 G1, accuracy half, 9 Dec): as soon as ONE leg-1 student is
# trained and exported, evaluate it on the Phase-1 dev cells (clean +
# sacrene, the driver's own run_eval call and out-root, so the driver's dev
# phase later reuses the cells) and run compare.py against fastsat sat-3l-sm
# s256 fp32 (gated, clean margin -0.5) and int8pc (reported). The refs61b
# accuracy worker is paused (stop file) for the duration to keep RAM free.
# usage: g1_fast.sh <run name>
set -uo pipefail
NAME=$1
cd /home/richard/sat-cascade-src
W=/home/richard/sat-cascade-src/results/phase1
LOG=$W/g1/g1_fast_$NAME.log; mkdir -p $W/g1
LANGS="en de fr es ru pl it tr hi ko zh ja th ar fa he el vi fi ta"
echo "=== g1_fast $NAME queued $(date -u +%FT%TZ) commit $(git rev-parse HEAD)" >> $LOG
while [ ! -f "$W/state/train/$NAME.done" ] || [ ! -f "$W/runs/$NAME/export/student.json" ]; do sleep 30; done
echo "=== $NAME exported $(date -u +%FT%TZ)" >> $LOG
touch /home/richard/STOP_ACCURACY
while pgrep -f 'par_eval_desk.sh' >/dev/null; do sleep 10; done
echo "=== refs61b paused $(date -u +%FT%TZ)" >> $LOG
EXP=$W/runs/$NAME/export
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 nice -n 5 .venv/bin/python scripts/final_eval/run_eval.py \
  --system "bytestudent:$EXP" --langs $LANGS --datasets ud opus100 ersatz \
  --variants clean sacrene --split dev --evalsets-root data/sateval/devsets \
  --out-root $W/dev/cells --threads 4 >> $LOG 2>&1
echo "=== dev eval exit $? $(date -u +%FT%TZ)" >> $LOG
R=$W/g1root_$NAME; rm -rf "$R"; mkdir -p "$R"
for s in fastsat:sat-3l-sm:s256:fp32 fastsat:sat-3l-sm:s256:int8pc; do
  ln -s /home/richard/sat-cascade-src/results/final/dev/$s "$R/$s"
done
ln -s "$W/dev/cells/bytestudent:" "$R/bytestudent:"
for ref in fastsat:sat-3l-sm:s256:fp32 fastsat:sat-3l-sm:s256:int8pc; do
  tag=$(echo "$ref" | cut -d: -f2,4 | tr ':' '_')
  out="$W/g1/${NAME}__vs__${tag}.json"
  OMP_NUM_THREADS=4 nice -n 5 .venv/bin/python scripts/final_eval/compare.py \
    --a "bytestudent:$EXP" --b "$ref" --split dev --results-root "$R" \
    --langs $LANGS --datasets ud opus100 ersatz --variants clean sacrene \
    --n 10000 --seed 0 --out "$out" > "$out.log" 2>&1
  echo "=== $NAME vs $ref: exit $? $(date -u +%FT%TZ)" >> $LOG
  tail -15 "$out.log" >> $LOG
done
rm -f /home/richard/STOP_ACCURACY
L61=$(cat /home/richard/l61.txt 2>/dev/null)
if [ -n "$L61" ]; then
  (setsid nohup bash /home/richard/par_eval_desk.sh 1 refs61c "$L61" "clean sacrene" fastsat:sat-3l-sm:s256:fp32 > /home/richard/par_eval_desk_refs61c.out 2>&1 &)
  echo "=== refs61 resumed as refs61c $(date -u +%FT%TZ)" >> $LOG
fi
echo "=== g1_fast $NAME done $(date -u +%FT%TZ)" >> $LOG
