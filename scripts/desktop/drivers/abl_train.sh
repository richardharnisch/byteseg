#!/usr/bin/env bash
# abl_train.sh (D40, D41): the D18 ablations and the seed replicates on the 20 Phase-1 languages, seed 0,
# the byte-4x-hash-t3l recipe and its corpus cache (byte-4x-t3l's cache: the
# only copy of the sat-3l-sm Phase-1 targets, D34), code from the worktree
# /home/richard/sat-cascade-abl (reviewed commit, given as $1, full hash).
# Never delays a final seed: a run starts only after seq_p2.sh has started
# seed 2 (or every seed is done), with fewer than 2 trainers on the GPU,
# >= 3,000 MiB free GPU memory and >= 3,000 MiB RAM available. Each run:
# train -> export -> threshold sweep + D35 threshold (D41) -> dev cells
# (clean, sacrene) -> compare.py against fastsat sat-3l-sm s256 fp32; the
# comparison with the reference student runs on codeserver.
# Resumable (trainer resumes from last.pt; done markers per run).
# usage: abl_train.sh <worktree commit (40 hex)>
set -uo pipefail
WANT=$1
WT=/home/richard/sat-cascade-abl
R=/home/richard/sat-cascade-src
cd $R
W=$R/results/phase1
P2=$R/results/phase2
L=$W/logs/abl_train.log
PY=$R/.venv/bin/python
LANGS="en de fr es ru pl it tr hi ko zh ja th ar fa he el vi fi ta"
DEVL="en de fr es ru pl it tr hi ko zh ja ar fa he el vi fi ta"
D=$W/data/sat-3l-sm.data.d34copy.json
CC=$W/runs/byte-4x-t3l/corpus_cache
mkdir -p $W/logs $W/state/train $W/g1
log() { echo "$(date -u +%FT%TZ) $*" >> $L; }
have=$(git -C $WT rev-parse HEAD 2>/dev/null)
[ "$have" = "$WANT" ] || { log "REFUSING: worktree at $have, want $WANT"; exit 1; }
git -C $WT diff --quiet HEAD -- src scripts || { log "REFUSING: worktree has local changes"; exit 1; }
want=$(sha256sum $D | cut -c1-64)
cache=$($PY -c "import json,sys; print(json.load(open(sys.argv[1]))['identity']['data_sha256'])" $CC/manifest.json)
[ "$want" = "$cache" ] || { log "REFUSING: cache data_sha256 $cache != spec $want"; exit 1; }
log "queued at worktree $WANT"

HASH=(--dim 16 --width 96 --variant hash --hash-orders 3,4,6,8 --hash-buckets 1048576 --hash-dim 16)
# name | reference student | extra flags
BASE=(--size 4x --variant res)   # as byte-4x-t3l was trained
# D41 order; seed replicates vary init + sampling only (--train-seed)
RUNS=(
  "abl-views-clean|byte-4x-hash-t3l|${HASH[*]} --view-filter clean"
  "abl-deep|byte-w120-t3l|--dim 16 --width 96 --variant res --dilations 1,2,4,8,16,32,64,1,2,4,8"
  "rep-base-s1|byte-4x-t3l|${BASE[*]} --train-seed 1"
  "rep-hash-s1|byte-4x-hash-t3l|${HASH[*]} --train-seed 1"
  "abl-data25|byte-4x-hash-t3l|${HASH[*]} --data-fraction 0.25"
  "abl-hard|byte-4x-hash-t3l|${HASH[*]} --target-mode hard --hard-threshold 0.25"
  "rep-base-s2|byte-4x-t3l|${BASE[*]} --train-seed 2"
  "rep-hash-s2|byte-4x-hash-t3l|${HASH[*]} --train-seed 2"
  "abl-data50|byte-4x-hash-t3l|${HASH[*]} --data-fraction 0.5"
)

seeds_cleared() {  # seed 2 started, or all seeds done
  grep -q 'p2-hash-t3l-s2 train start' $P2/logs/p2_train.log 2>/dev/null && return 0
  [ -f $P2/state/train/p2-hash-t3l-s0.done ] && [ -f $P2/state/train/p2-hash-t3l-s1.done ] && [ -f $P2/state/train/p2-hash-t3l-s2.done ]
}
slot_free() {
  local n free avail
  n=$(pgrep -fc 'scripts/student/train_byte_student.py' || true)
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
  avail=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
  # 10 Dec: an ablation trainer peaks at about 4.2 GB resident while it
  # builds its dev packs (abl-views-clean beside seed 2 left 600 MiB of
  # 7.8 GB), so a new run needs 4,600 MiB available; and nothing starts
  # in the desktop's quiet window, 22:00-07:00 UTC (BRIEF Section 3)
  local hm; hm=$(date -u +%H%M)
  [ "$hm" -ge 700 ] && [ "$hm" -lt 2130 ] || return 1
  [ "${n:-0}" -lt 2 ] && [ "${free:-0}" -ge 3000 ] && [ "${avail:-0}" -ge 4600 ]
}

one() {  # name ref flags...
  local N=$1 REF=$2; shift 2
  # an ablation, not a final seed, is the OOM killer's first choice
  echo 1000 > /proc/$BASHPID/oom_score_adj 2>/dev/null || true
  local TL=$W/logs/train_$N.log EXP=$W/runs/$N/export GL=$W/g1/abl_$N.log
  if [ ! -f $W/state/train/$N.done ]; then
    echo "=== $N train start $(date -u +%FT%TZ) worktree $WANT flags: $*" >> $TL
    HF_HUB_OFFLINE=1 $PY $WT/scripts/student/train_byte_student.py "$@" --name $N \
      --data $D --corpus-cache $CC --device cuda --threads 3 \
      --steps 12000 --batch 16 --window 4096 --lr 1e-3 --seed 0 \
      --eval-every 500 --save-every 500 --ud-root data/sateval/external/ud/v2.13 \
      --dev-langs $DEVL --decontam-index $R/data/corpus/decontam --moses-backend sacre \
      --dev-views clean nopunct_lower moses_lower --dev-criterion clean \
      --out $W/runs >> $TL 2>&1 || { log "$N train FAILED rc=$?"; return 1; }
    HF_HUB_OFFLINE=1 $PY $WT/scripts/student/export_byte_student.py $W/runs/$N/best.pt $EXP --threads 3 >> $TL 2>&1 \
      || { log "$N export FAILED"; return 1; }
    date -Is > $W/state/train/$N.done
    log "$N trained + exported"
  fi
  # D41: every Phase-1 comparison at the student's D35-rule threshold
  local SW=$W/diag/threshold_sweep_$N.json
  if [ ! -f $SW ]; then
    (cd $WT && OMP_NUM_THREADS=2 nice -n 5 $PY scripts/final_eval/threshold_sweep.py \
      --export $EXP --langs $LANGS --evalsets-root $R/data/sateval/devsets --threads 2 \
      --out $SW >> $W/logs/sweep_$N.log 2>&1) || { log "$N sweep FAILED"; return 1; }
  fi
  (cd $WT && $PY scripts/final_eval/apply_threshold.py --export $EXP --sweep $SW >> $L 2>&1) \
    || { log "$N apply_threshold FAILED"; return 1; }
  HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 nice -n 5 $PY $WT/scripts/final_eval/run_eval.py \
    --system "bytestudent:$EXP" --langs $LANGS --datasets ud opus100 ersatz \
    --variants clean sacrene --split dev --evalsets-root data/sateval/devsets \
    --out-root $W/dev/cells --threads 2 >> $GL 2>&1
  log "$N dev eval exit $?"
  local RT=$W/g1root_$N; rm -rf "$RT"; mkdir -p "$RT"
  ln -s $R/results/final/dev/fastsat:sat-3l-sm:s256:fp32 "$RT/fastsat:sat-3l-sm:s256:fp32"
  ln -s "$W/dev/cells/bytestudent:" "$RT/bytestudent:"
  # vs SaT here; vs the reference student (at its D35 threshold) on codeserver
  for B in fastsat:sat-3l-sm:s256:fp32; do
    tag=sat-3l-sm_fp32
    out=$W/g1/${N}__vs__${tag}.json
    OMP_NUM_THREADS=2 nice -n 5 $PY $WT/scripts/final_eval/compare.py \
      --a "bytestudent:$EXP" --b "$B" --split dev --results-root "$RT" \
      --langs $LANGS --datasets ud opus100 ersatz --variants clean sacrene \
      --n 10000 --seed 0 --out "$out" > "$out.log" 2>&1
    log "$N vs $tag compare exit $?"
  done
  log "$N done"
}

# D41: byte-4x-t12l at its D35-rule threshold (its export exists only here):
# sweep the original export (read-only), apply the threshold to a copy,
# dev cells of the copy, compare with SaT fp32. CPU only, 2 threads.
T=byte-4x-t12l; TC=$W/diag/exports/$T-d35; SW=$W/diag/threshold_sweep_$T.json
if [ ! -f $W/g1/${T}-d35__vs__sat-3l-sm_fp32.json ]; then
  until [ "$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)" -ge 2500 ]; do sleep 60; done
  [ -f $SW ] || (cd $WT && OMP_NUM_THREADS=2 nice -n 10 $PY scripts/final_eval/threshold_sweep.py \
    --export $W/runs/$T/export --langs $LANGS --evalsets-root $R/data/sateval/devsets --threads 2 \
    --check-root $W/dev/cells --out $SW >> $W/logs/sweep_$T.log 2>&1)
  log "$T sweep exit $?"
  if ! $PY $WT/scripts/final_eval/rethreshold_copy.py --source $W/runs/$T/export --sweep $SW --out $TC >> $L 2>&1; then
  log "$T rethreshold_copy FAILED; t12l part skipped"
 else
  log "$T rethreshold_copy done: $(grep -o '"threshold": [0-9.]*' $TC/student.json | head -1)"
  HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 nice -n 10 $PY $WT/scripts/final_eval/run_eval.py \
    --system "bytestudent:$TC" --langs $LANGS --datasets ud opus100 ersatz \
    --variants clean sacrene --split dev --evalsets-root data/sateval/devsets \
    --out-root $W/dev/cells --threads 2 >> $W/logs/dev_eval_$T-d35.log 2>&1
  log "$T-d35 dev eval exit $?"
  RT=$W/g1root_$T-d35; rm -rf "$RT"; mkdir -p "$RT"
  ln -s $R/results/final/dev/fastsat:sat-3l-sm:s256:fp32 "$RT/fastsat:sat-3l-sm:s256:fp32"
  ln -s "$W/dev/cells/bytestudent:" "$RT/bytestudent:"
  OMP_NUM_THREADS=2 nice -n 10 $PY $WT/scripts/final_eval/compare.py \
    --a "bytestudent:$TC" --b fastsat:sat-3l-sm:s256:fp32 --split dev --results-root "$RT" \
    --langs $LANGS --datasets ud opus100 ersatz --variants clean sacrene \
    --n 10000 --seed 0 --out $W/g1/${T}-d35__vs__sat-3l-sm_fp32.json > $W/g1/${T}-d35__vs__sat-3l-sm_fp32.json.log 2>&1
  log "$T-d35 compare exit $?"
 fi
fi

log "waiting for seed 2 to start"
until seeds_cleared; do sleep 120; done
log "seed 2 started (or all seeds done); ablations may take free slots"
for spec in "${RUNS[@]}"; do
  IFS='|' read -r N REF FLAGS <<< "$spec"
  if [ -f $W/g1/${N}__vs__sat-3l-sm_fp32.json ]; then log "$N complete already"; continue; fi
  # a run still handled by an earlier loop (relaunch of 10 Dec) is skipped
  if pgrep -f -- "--name $N " >/dev/null; then log "$N in progress under an earlier loop; skipped here"; continue; fi
  until slot_free; do sleep 60; done
  log "$N start (slot free)"
  # shellcheck disable=SC2086
  one $N $REF $FLAGS &
  # let the trainer load its corpus and claim GPU memory before the next check
  for i in $(seq 1 30); do grep -q '^corpus: ' $W/logs/train_$N.log 2>/dev/null && break; sleep 30; done
  sleep 120
done
wait
log "all ablations finished"
