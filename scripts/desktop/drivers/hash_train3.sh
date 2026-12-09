#!/usr/bin/env bash
# hash_train3.sh (= hash_train2.sh with the ABSOLUTE decontam index path, as leg 1 passed it: the path is part of the cache identity) (D34, the owner's decisive run (c)): byte-4x-hash-t3l =
# byte-4x-t3l (ByteFC res, dim 16, width 96, dilations 1..64, sat-3l-sm
# targets, 12,000 x 16 x 4,096, lr 1e-3, seed 0, same views, dev languages
# and selection rule) PLUS hashed byte n-gram embeddings (orders 3,4,6,8;
# one shared table of 2^20 x 16 = 16.8M parameters, 67 MB fp32). Code from
# the worktree /home/richard/sat-cascade-hash (commit given), data and
# results in the main clone. Starts when leg 2's label phase is done (GPU
# memory), so it trains beside leg 2's byte-4x-t12l. Then export, dev cells
# (same run_eval call as g1_fast.sh), compare against fastsat sat-3l-sm s256
# fp32 and int8pc. Resumable (trainer resumes from last.pt; done markers).
set -uo pipefail
WT=/home/richard/sat-cascade-hash
cd /home/richard/sat-cascade-src
W=/home/richard/sat-cascade-src/results/phase1
N=byte-4x-hash-t3l
LOG=$W/logs/train_$N.log
PY=/home/richard/sat-cascade-src/.venv/bin/python
LANGS="en de fr es ru pl it tr hi ko zh ja th ar fa he el vi fi ta"
echo "=== $N queued $(date -u +%FT%TZ) worktree commit $(git -C $WT rev-parse HEAD)" >> $LOG
# a frozen copy of the sat-3l-sm data spec (leg 2's data phase rewrites the
# original); identical content -> the 4x's corpus cache identity matches
D=$W/data/sat-3l-sm.data.d34copy.json
[ -f $D ] || cp $W/data/sat-3l-sm.data.json $D
while [ ! -f $W/state/phase_label.done ]; do sleep 60; done
echo "=== leg-2 labels done; $N starts $(date -u +%FT%TZ)" >> $LOG
if [ ! -f "$W/state/train/$N.done" ]; then
  # D34 fix: no fallback. Since leg 2 the cut targets hold sat-12l-sm
  # labels (the label path has no teacher in it); only the 4x's cache
  # (built 10:58 UTC, before leg 2) still holds the sat-3l-sm labels.
  # Refuse unless the cache's identity matches the frozen data spec.
  want=$(sha256sum $D | cut -c1-64)
  have=$($PY -c "import json,sys; print(json.load(open(sys.argv[1]))['identity']['data_sha256'])" $W/runs/byte-4x-t3l/corpus_cache/manifest.json)
  [ "$want" = "$have" ] || { echo "=== REFUSING: cache data_sha256 $have != spec $want $(date -u +%FT%TZ)" >> $LOG; exit 1; }
  CC=(--corpus-cache $W/runs/byte-4x-t3l/corpus_cache)
  for attempt in 1; do
    HF_HUB_OFFLINE=1 $PY $WT/scripts/student/train_byte_student.py \
      --dim 16 --width 96 --variant hash --hash-orders 3,4,6,8 \
      --hash-buckets 1048576 --hash-dim 16 --name $N \
      --data $D --device cuda --threads 4 \
      --steps 12000 --batch 16 --window 4096 --lr 1e-3 --seed 0 \
      --eval-every 500 --save-every 500 \
      --ud-root data/sateval/external/ud/v2.13 \
      --dev-langs en de fr es ru pl it tr hi ko zh ja ar fa he el vi fi ta \
      --decontam-index /home/richard/sat-cascade-src/data/corpus/decontam --moses-backend sacre \
      --dev-views clean nopunct_lower moses_lower --dev-criterion clean \
      "${CC[@]}" --out $W/runs >> $LOG 2>&1 && break
    rc=$?
    echo "=== $N train FAILED rc=$rc $(date -u +%FT%TZ) (no fallback: the cut targets are sat-12l-sm now)" >> $LOG
    exit 1
  done
  HF_HUB_OFFLINE=1 $PY $WT/scripts/student/export_byte_student.py $W/runs/$N/best.pt $W/runs/$N/export --threads 4 >> $LOG 2>&1 \
    || { echo "=== $N export FAILED $(date -u +%FT%TZ)" >> $LOG; exit 1; }
  mkdir -p $W/state/train; date -Is > $W/state/train/$N.done
fi
echo "=== $N trained + exported $(date -u +%FT%TZ)" >> $LOG
EXP=$W/runs/$N/export
GL=$W/g1/g1_fast_$N.log
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 nice -n 5 $PY $WT/scripts/final_eval/run_eval.py \
  --system "bytestudent:$EXP" --langs $LANGS --datasets ud opus100 ersatz \
  --variants clean sacrene --split dev --evalsets-root data/sateval/devsets \
  --out-root $W/dev/cells --threads 4 >> $GL 2>&1
echo "=== dev eval exit $? $(date -u +%FT%TZ)" >> $GL
R=$W/g1root_$N; rm -rf "$R"; mkdir -p "$R"
for s in fastsat:sat-3l-sm:s256:fp32 fastsat:sat-3l-sm:s256:int8pc; do
  ln -s /home/richard/sat-cascade-src/results/final/dev/$s "$R/$s"
done
ln -s "$W/dev/cells/bytestudent:" "$R/bytestudent:"
for ref in fastsat:sat-3l-sm:s256:fp32 fastsat:sat-3l-sm:s256:int8pc; do
  tag=$(echo "$ref" | cut -d: -f2,4 | tr ':' '_')
  out="$W/g1/${N}__vs__${tag}.json"
  OMP_NUM_THREADS=4 nice -n 5 $PY $WT/scripts/final_eval/compare.py \
    --a "bytestudent:$EXP" --b "$ref" --split dev --results-root "$R" \
    --langs $LANGS --datasets ud opus100 ersatz --variants clean sacrene \
    --n 10000 --seed 0 --out "$out" > "$out.log" 2>&1
  echo "=== $N vs $ref: exit $? $(date -u +%FT%TZ)" >> $GL
  tail -15 "$out.log" >> $GL
done
echo "=== g1_fast $N done $(date -u +%FT%TZ)" >> $GL
