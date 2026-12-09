#!/usr/bin/env bash
# seq_p2.sh (D26/D34/D35): the final 81-language students, then their
# thresholds and dev cells.
#  1. waits for the sat-3l-sm labels of all benchmark languages
#     (seq_after_leg2.sh logs "labels sat-3l-sm exit 0");
#  2. variant from /home/richard/p2_variant.txt (written by the lead from
#     the P1 dev results; default hash), seeds 0 1 2 (p2_train2.sh);
#  3. per seed, in the D35 worktree (/home/richard/sat-cascade-hash):
#     threshold_sweep.py over the dev cells of all benchmark languages,
#     apply_threshold.py, then run_eval on those dev cells at the selected
#     threshold (results/phase2/dev/cells).
# Logs to results/phase2/logs/seq_p2.log. Test data is never read here.
set -uo pipefail
R=/home/richard/sat-cascade-src
WT=/home/richard/sat-cascade-hash
W=$R/results/phase2
L=$W/logs/seq_p2.log
log() { echo "$(date -u +%FT%TZ) $*" >> $L; }
log "queued"
until grep -q 'labels sat-3l-sm exit 0' $R/results/phase1/logs/seq_after_leg2.log; do
  grep -q -E 'labels sat-3l-sm exit [1-9]' $R/results/phase1/logs/seq_after_leg2.log && { log "labels FAILED; stop"; exit 1; }
  sleep 120
done
V=$(cat /home/richard/p2_variant.txt 2>/dev/null || echo hash)
log "labels done; training variant $V teacher sat-3l-sm seeds 0 1 2"
bash /home/richard/p2_train2.sh "$V" sat-3l-sm 0 1 2
log "p2_train2 exit $?"
LANGS=$($R/.venv/bin/python $R/scripts/student/benchmark_langs.py --what all --devsets-root $R/data/sateval/devsets)
mkdir -p $W/diag $W/dev/cells
for s in 0 1 2; do
  N=p2-$V-t3l-s$s; E=$W/runs/$N/export
  [ -f $W/state/train/$N.done ] || { log "$N not trained; skipped"; continue; }
  SW=$W/diag/threshold_sweep_$N.json
  if [ ! -f $SW ]; then
    (cd $WT && OMP_NUM_THREADS=4 nice -n 5 $R/.venv/bin/python scripts/final_eval/threshold_sweep.py \
      --export $E --langs $LANGS --evalsets-root $R/data/sateval/devsets --threads 4 \
      --out $SW >> $W/logs/sweep_$N.log 2>&1) || { log "$N sweep FAILED"; continue; }
  fi
  (cd $WT && $R/.venv/bin/python scripts/final_eval/apply_threshold.py --export $E --sweep $SW >> $L 2>&1) \
    || { log "$N apply_threshold FAILED"; continue; }
  (cd $WT && HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 nice -n 5 $R/.venv/bin/python scripts/final_eval/run_eval.py \
    --system "bytestudent:$E" --langs $LANGS --datasets ud opus100 ersatz \
    --variants clean sacrene --split dev --evalsets-root $R/data/sateval/devsets \
    --out-root $W/dev/cells --threads 4 >> $W/logs/dev_eval_$N.log 2>&1)
  log "$N dev eval exit $?"
done
log "done"
