#!/usr/bin/env bash
# p5_train4.sh (D47/D48): p5_train3.sh plus the cleanonly48k variant
# (the clean48k recipe with --view-filter clean: sampling restricted to the
# clean views of the shared corpus cache, D40; cache and identity unchanged).
# Variants: clean48k (7x96), deep48k (11x76), cleanonly48k (7x96, clean views).
# Snapshots 12k/24k/36k/48k for seed 0, 48k otherwise; exports export_best and
# export_<step>; done marker after the exports. Cache shared per seed:
# $W/runs/p5-clean48k-s<seed>/corpus_cache.
# usage: p5_train4.sh <commit> <variant>:<seed>...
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
echo "=== p5_train4 $(date -u +%FT%TZ) commit $C runs $* dev-langs $(echo $DEVL | wc -w)" >> $LOG
(cd $DEVIDX && sha256sum -c --quiet PINS.local) >> $LOG 2>&1 || { echo "=== REFUSING: dev index pins" >> $LOG; exit 1; }
HASH=(--variant hash --hash-orders 3,4,6,8 --hash-buckets 1048576 --hash-dim 16)
for spec in "$@"; do
  var=${spec%%:*}; seed=${spec#*:}
  VF=()
  case $var in
    clean48k)     ARCH=(--dim 16 --width 96 "${HASH[@]}") ;;
    deep48k)      ARCH=(--dim 16 --width 76 --dilations 1,2,4,8,16,32,64,1,2,4,8 "${HASH[@]}") ;;
    cleanonly48k) ARCH=(--dim 16 --width 96 "${HASH[@]}"); VF=(--view-filter clean) ;;
    *) echo "=== unknown variant $var" >> $LOG; continue ;;
  esac
  name=p5-$var-s$seed
  SNAPS="48000"; [ "$seed" = 0 ] && SNAPS="12000 24000 36000 48000"
  CACHE=$W/runs/p5-clean48k-s$seed/corpus_cache
  [ -f "$W/state/$name.done" ] && { echo "=== $name done already" >> $LOG; continue; }
  echo "=== $name train start $(date -u +%FT%TZ) cache $CACHE ${VF[*]}" >> $LOG
  HF_HUB_OFFLINE=1 $PY scripts/student/train_byte_student.py "${ARCH[@]}" --name $name \
    --data $D --device cuda --threads 3 \
    --steps 48000 --batch 16 --window 4096 --lr 1e-3 --seed $seed \
    --eval-every 500 --save-every 500 --snapshot-steps $SNAPS \
    --ud-root $UD --dev-langs $DEVL --moses-backend sacre \
    --decontam-index /home/richard/sat-cascade-src/data/corpus/decontam \
    --web-decontam-index $DEVIDX \
    --views clean:0.75,lower:0.25 "${VF[@]}" --dev-views clean --dev-criterion clean \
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
echo "=== p5_train4 ended $(date -u +%FT%TZ) ($*)" >> $LOG
