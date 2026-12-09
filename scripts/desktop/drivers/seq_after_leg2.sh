#!/usr/bin/env bash
# seq_after_leg2.sh (D34, rule in STATUS): after leg 2's driver ends:
#  1. fast-forward the main clone to the bundle's main (bd1564a: ORT cap);
#  2. byte-w120-t3l (the w120_train.sh recipe; sat-3l-sm labels from the
#     4x's corpus cache, identity-checked, no rebuild fallback);
#  3. teacher for the 81-language labels from byte-4x-t12l's G1 compare
#     (sat-12l-sm only if its clean macro beats byte-4x-t3l's by >= 1.0);
#  4. p2_label_t.sh <teacher> 16 3000 once the GPU has >= 3300 MiB free and
#     RAM >= 3000 MiB available.
# Every step logs to results/phase1/logs/seq_after_leg2.log; resumable
# pieces (trainer, labeller) keep their own markers.
set -uo pipefail
R=/home/richard/sat-cascade-src
W=$R/results/phase1
L=$W/logs/seq_after_leg2.log
log() { echo "$(date -u +%FT%TZ) $*" >> $L; }
log "queued"
while :; do
  e=$(awk '/^=== leg2 attempt/{e=""} /^EXIT:/{e=$0} END{print e}' $W/leg2_launcher.log)
  [ -n "$e" ] && break; sleep 60
done
log "leg 2 ended: $e"
cd $R
if git merge-base --is-ancestor HEAD refs/remotes/bundle/main; then
  git merge -q --ff-only refs/remotes/bundle/main && log "clone fast-forwarded to $(git rev-parse --short HEAD)"
else
  log "clone NOT fast-forwarded (HEAD $(git rev-parse --short HEAD) not an ancestor)"
fi

# ---- 2. byte-w120-t3l -------------------------------------------------
(
  N=byte-w120-t3l; TL=$W/logs/train_$N.log; PY=$R/.venv/bin/python
  D=$W/data/sat-3l-sm.data.d34copy.json
  echo "=== $N starts $(date -u +%FT%TZ) commit $(git rev-parse HEAD) (seq_after_leg2.sh)" >> $TL
  if [ ! -f "$W/state/train/$N.done" ]; then
    want=$(sha256sum $D | cut -c1-64)
    have=$($PY -c "import json,sys; print(json.load(open(sys.argv[1]))['identity']['data_sha256'])" $W/runs/byte-4x-t3l/corpus_cache/manifest.json)
    [ "$want" = "$have" ] || { echo "=== REFUSING: cache identity mismatch $(date -u +%FT%TZ)" >> $TL; exit 1; }
    $PY scripts/student/train_byte_student.py \
      --dim 16 --width 120 --variant res --name $N \
      --data $D --device cuda --threads 4 \
      --steps 12000 --batch 16 --window 4096 --lr 1e-3 --seed 0 \
      --eval-every 500 --save-every 500 \
      --ud-root data/sateval/external/ud/v2.13 \
      --dev-langs en de fr es ru pl it tr hi ko zh ja ar fa he el vi fi ta \
      --decontam-index /home/richard/sat-cascade-src/data/corpus/decontam --moses-backend sacre \
      --dev-views clean nopunct_lower moses_lower --dev-criterion clean \
      --corpus-cache $W/runs/byte-4x-t3l/corpus_cache \
      --out $W/runs >> $TL 2>&1 || { echo "=== $N train FAILED rc=$? $(date -u +%FT%TZ)" >> $TL; exit 1; }
    $PY scripts/student/export_byte_student.py $W/runs/$N/best.pt $W/runs/$N/export --threads 4 >> $TL 2>&1 \
      || { echo "=== $N export FAILED $(date -u +%FT%TZ)" >> $TL; exit 1; }
    mkdir -p $W/state/train; date -Is > $W/state/train/$N.done
  fi
  echo "=== $N trained + exported $(date -u +%FT%TZ)" >> $TL
) &
log "w120 started (pid $!)"

# ---- 3. teacher rule ---------------------------------------------------
G=$W/g1/byte-4x-t12l__vs__sat-3l-sm_fp32.json
for i in $(seq 1 240); do [ -s "$G" ] && break; sleep 60; done
if [ -s "$G" ]; then
  T=$(python3 - "$G" <<'EOF'
import json, sys
a = json.load(open(sys.argv[1]))["variants"]["clean"]["macro_a"]
print("sat-12l-sm" if 100 * a - 82.74 >= 1.0 else "sat-3l-sm", round(100 * a, 2))
EOF
)
  log "teacher rule: byte-4x-t12l clean macro ${T#* } vs 82.74 -> ${T%% *}"
  T=${T%% *}
else
  T=sat-3l-sm; log "teacher rule: no t12l compare after 4 h -> sat-3l-sm (default)"
fi

# ---- 4. labels once GPU and RAM allow ----------------------------------
while :; do
  free_gpu=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
  avail=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
  [ "$free_gpu" -ge 3300 ] && [ "$avail" -ge 3000 ] && break
  sleep 60
done
log "labels $T start (gpu free ${free_gpu} MiB, ram avail ${avail} MiB)"
bash /home/richard/p2_label_t.sh "$T" 16 3000
log "labels $T exit $?"
