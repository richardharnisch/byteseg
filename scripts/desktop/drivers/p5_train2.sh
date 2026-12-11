#!/usr/bin/env bash
# p5_train.sh (D45 leads 3 and 4): 81-language students, seed 0, 48,000
# steps (4x the final recipe), snapshots at 12k/24k/36k/48k, web documents
# and gold also filtered by the dev index (D45 item 1). Two runs at most on
# the 6 GB GPU (about 2.4 GB each); the second starts once the first has
# its corpus loaded. Resumable (last.pt every 500 steps, done markers).
# usage: p5_train2.sh <commit> <run>...   runs: base48k clean48k clean12k
# (p5_train2: adds clean12k, 12,000 steps, clean views only, best.pt by clean dev)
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
HASH=(--dim 16 --width 96 --variant hash --hash-orders 3,4,6,8 --hash-buckets 1048576 --hash-dim 16)
echo "=== p5_train $(date -u +%FT%TZ) commit $C runs $* dev-langs $(echo $DEVL | wc -w)" >> $LOG
(cd $DEVIDX && sha256sum -c --quiet PINS.local) >> $LOG 2>&1 || { echo "=== REFUSING: dev index pins" >> $LOG; exit 1; }
one() {
  local run=$1 name="p5-$1-s0" extra
  case $run in
    base48k)  extra=(--dev-views clean nopunct_lower moses_lower --dev-criterion clean) ;;
    clean48k) extra=(--views clean:0.75,lower:0.25 --dev-views clean --dev-criterion clean) ;;
    clean12k) extra=(--views clean:1.0 --dev-views clean --dev-criterion clean) ;;
    *) echo "=== unknown run $run" >> $LOG; return 2 ;;
  esac
  local STEPS=48000 SNAPS="12000 24000 36000 48000"
  [ $run = clean12k ] && { STEPS=12000; SNAPS="12000"; }
  [ -f "$W/state/$name.done" ] && { echo "=== $name done already" >> $LOG; return 0; }
  echo "=== $name train start $(date -u +%FT%TZ)" >> $LOG
  HF_HUB_OFFLINE=1 $PY scripts/student/train_byte_student.py "${HASH[@]}" --name $name \
    --data $D --device cuda --threads 3 \
    --steps $STEPS --batch 16 --window 4096 --lr 1e-3 --seed 0 \
    --eval-every 500 --save-every 500 --snapshot-steps $SNAPS \
    --ud-root $UD --dev-langs $DEVL --moses-backend sacre \
    --decontam-index /home/richard/sat-cascade-src/data/corpus/decontam \
    --web-decontam-index $DEVIDX "${extra[@]}" \
    --out $W/runs >> $W/logs/train_$name.log 2>&1 \
    || { echo "=== $name train FAILED rc=$? $(date -u +%FT%TZ)" >> $LOG; return 1; }
  HF_HUB_OFFLINE=1 $PY scripts/student/export_byte_student.py $W/runs/$name/best.pt $W/runs/$name/export_best --threads 3 \
    >> $W/logs/train_$name.log 2>&1 || { echo "=== $name export best FAILED $(date -u +%FT%TZ)" >> $LOG; return 1; }
  for s in $SNAPS; do
    HF_HUB_OFFLINE=1 $PY scripts/student/export_byte_student.py $W/runs/$name/step_$s.pt $W/runs/$name/export_$s --threads 3 \
      >> $W/logs/train_$name.log 2>&1 || { echo "=== $name export $s FAILED $(date -u +%FT%TZ)" >> $LOG; return 1; }
  done
  date -Is > "$W/state/$name.done"
  echo "=== $name trained + exported $(date -u +%FT%TZ)" >> $LOG
}
first=1
for r in "$@"; do
  if [ $first -eq 0 ]; then
    # start the next run once the previous one has loaded its corpus and
    # the desktop has room (measured free GPU memory and RAM)
    for i in $(seq 1 360); do
      grep -q "corpus: " $W/logs/train_p5-$prev-s0.log 2>/dev/null && \
        [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')" -gt 3000 ] && \
        [ "$(free -m | awk 'NR==2{print $7}')" -gt 3000 ] && break
      sleep 30
    done
  fi
  one "$r" & sleep 20
  first=0; prev=$r
done
wait
echo "=== p5_train all runs ended $(date -u +%FT%TZ)" >> $LOG
