#!/usr/bin/env bash
# p2_train2.sh (D26/D34): the all-language (81) student, given variant
# preset, teacher and seeds; at most 2 seeds at a time on the 6 GB GPU
# (about 2.4 GB each). Recipe as Phase 1 (12,000 x 16 x 4,096, lr 1e-3,
# views, sacremoses, decontamination, checkpoint by clean UD dev), dev
# languages = every benchmark language with a UD dev treebank. Each seed
# builds its own corpus cache (the seed is in the cache identity). Each
# seed: train -> export -> done marker. Resumable (trainer resumes from
# last.pt; done markers). usage: p2_train2.sh <4x|hash|hash2|w120> <teacher> <seed>...
set -uo pipefail
cd /home/richard/sat-cascade-src
PRESET=$1; T=$2; shift 2
case $PRESET in
  4x)   ARCH=(--dim 16 --width 96 --variant res) ;;
  w120) ARCH=(--dim 16 --width 120 --variant res) ;;
  hash) ARCH=(--dim 16 --width 96 --variant hash --hash-orders 3,4,6,8 --hash-buckets 1048576 --hash-dim 16) ;;
  hash2) ARCH=(--dim 16 --width 96 --variant hash --hash-orders 2,3,4,5,6,8,12 --hash-buckets 2097152 --hash-dim 16) ;;  # D36
  *) echo "unknown preset $PRESET" >&2; exit 2 ;;
esac
case $T in sat-3l-sm) TS=t3l ;; sat-12l-sm) TS=t12l ;; *) echo "unknown teacher $T" >&2; exit 2 ;; esac
W=/home/richard/sat-cascade-src/results/phase2
PY=.venv/bin/python
LOG=$W/logs/p2_train.log; mkdir -p $W/logs $W/state/train $W/runs
DEVL=$($PY scripts/student/benchmark_langs.py --what uddev --devsets-root data/sateval/devsets --ud-root data/sateval/external/ud/v2.13)
echo "=== p2_train2 $(date -u +%FT%TZ) commit $(git rev-parse HEAD) preset $PRESET teacher $T seeds $* dev-langs $(echo $DEVL | wc -w)" >> $LOG
DS=$W/state/phase_data.$T.done
if [ ! -f $DS ]; then
  $PY scripts/student/phase1_data.py --work $W --teachers $T --ud-root data/sateval/external/ud/v2.13 >> $W/logs/data.log 2>&1 \
    || { echo "=== data phase $T FAILED $(date -u +%FT%TZ)" >> $LOG; exit 1; }
  date -Is > $DS
  echo "=== data phase $T done $(date -u +%FT%TZ)" >> $LOG
fi
# freeze the spec this run trains on (a later data phase may rewrite it)
D=$W/data/$T.data.p2_$PRESET.json
[ -f $D ] || cp $W/data/$T.data.json $D
# D34 guard: every targets dir of the spec must hold THIS teacher's labels
# (the cut targets path has no teacher in it; see the leg-2 collision)
bad=$($PY - "$D" "$T" <<'EOF'
import json, sys
spec, t = json.load(open(sys.argv[1])), sys.argv[2]
bad = []
for src in spec.get("web", []):
    for sh in src["shards"]:
        m = json.load(open(sh["targets_dir"] + "/meta.json"))
        if m.get("teacher") != t:
            bad.append(f"{src['lang']}:{m.get('teacher')}")
print(" ".join(bad))
EOF
)
[ -z "$bad" ] || { echo "=== REFUSING: targets of another teacher in $D: $bad" >> $LOG; exit 1; }
echo "=== teacher guard ok: every targets dir in $D says $T" >> $LOG
one() {
  local seed=$1 name="p2-${PRESET}-${TS}-s$1"
  [ -f "$W/state/train/$name.done" ] && { echo "=== $name done already" >> $LOG; return 0; }
  echo "=== $name train start $(date -u +%FT%TZ)" >> $LOG
  $PY scripts/student/train_byte_student.py "${ARCH[@]}" --name $name \
    --data $D --device cuda --threads 3 \
    --steps 12000 --batch 16 --window 4096 --lr 1e-3 --seed $seed \
    --eval-every 500 --save-every 500 --ud-root data/sateval/external/ud/v2.13 \
    --dev-langs $DEVL --decontam-index /home/richard/sat-cascade-src/data/corpus/decontam --moses-backend sacre \
    --dev-views clean nopunct_lower moses_lower --dev-criterion clean \
    --out $W/runs >> $W/logs/train_$name.log 2>&1 \
    || { echo "=== $name train FAILED rc=$? $(date -u +%FT%TZ)" >> $LOG; return 1; }
  $PY scripts/student/export_byte_student.py $W/runs/$name/best.pt $W/runs/$name/export --threads 3 \
    >> $W/logs/train_$name.log 2>&1 || { echo "=== $name export FAILED $(date -u +%FT%TZ)" >> $LOG; return 1; }
  date -Is > "$W/state/train/$name.done"
  echo "=== $name trained + exported $(date -u +%FT%TZ)" >> $LOG
}
# at most 2 seeds at a time; the next seed starts only after the running
# one has its corpus loaded ("corpus: " in its log) and the desktop has
# >= 3,000 MiB RAM available (else it waits for a seed to finish)
running=0
for s in "$@"; do
  if [ $running -ge 2 ]; then wait -n; running=$((running-1)); fi
  if [ $running -ge 1 ]; then
    while ! grep -q '^corpus: ' "$W/logs/train_p2-${PRESET}-${TS}-s$prev.log" 2>/dev/null; do
      sleep 30; kill -0 $prev_pid 2>/dev/null || break
    done
    while [ "$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)" -lt 3000 ] && [ $running -ge 1 ]; do
      if ! kill -0 $prev_pid 2>/dev/null; then wait $prev_pid; running=$((running-1)); break; fi
      sleep 60
    done
  fi
  one "$s" & prev_pid=$!; prev=$s; running=$((running+1)); sleep 30
done
wait
echo "=== p2_train2 $PRESET $T all seeds ended $(date -u +%FT%TZ)" >> $LOG
