#!/usr/bin/env bash
# p5_snap_watch3.sh ITEM... : ITEM = run:seed:file (a checkpoint of
# results/p5/runs/p5-<run>-s<seed> on the desktop); watch2 with seeds. A step_<n>.pt is taken once
# it has been unchanged for 3 minutes; best.pt only once the run's done
# marker exists. Each: copy (fpull, sha256 checked), export here, sweep on
# devsets2 (81 languages), summarize against the tools. Dev only.
# Bounded at 20 hours. Log: results/punct/logs/p5_snap_watch.log
set -uo pipefail
cd /home/richard/sat-cascade
S=/home/richard/.hermes-sat-cascade/cache/scratch
LOG=results/punct/logs/p5_snap_watch.log
LANGS=$(PYTHONPATH=src .venv/bin/python -c "from microsplit import final_eval as fe; print(' '.join(fe.MAIN_TABLE_LANGS))")
log() { echo "$(date -u +%FT%TZ) $*" >> $LOG; }
log "watch3 start items $* commit $(git rev-parse HEAD)"
END=$(( $(date +%s) + 20*3600 ))
declare -A done_
pending=$#
for it in "$@"; do done_[$it]=0; done
while [ $pending -gt 0 ] && [ $(date +%s) -lt $END ]; do
  for it in "$@"; do
    [ "${done_[$it]}" = 1 ] && continue
    r=${it%%:*}; rest=${it#*:}; sd=${rest%%:*}; f=${rest#*:}
    RD=/home/richard/sat-cascade-src/results/p5/runs/p5-$r-s$sd
    DONE=/home/richard/sat-cascade-src/results/p5/state/p5-$r-s$sd.done
    age=$(timeout 60 dsh 2>/dev/null <<EOS | grep -E '^[0-9]+$' | tail -1
p=$RD/$f
if [ "$f" = best.pt ]; then [ -f $DONE ] && [ -f \$p ] && echo 99999
else [ -f \$p ] && echo \$(( \$(date +%s) - \$(stat -c %Y \$p) )); fi
EOS
)
    [ -n "$age" ] && [ "$age" -ge 180 ] || continue
    tag=${f%.pt}; tag=${tag#step_}
    name=p5-$r-s$sd-$tag
    D=$S/snaps/$name; mkdir -p $D
    FPULL_TIMEOUT=900 bash $S/fpull.sh $D $RD $f >> $LOG 2>&1 || { log "$name pull failed; retry later"; continue; }
    X=results/punct/exports/$name
    OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python scripts/student/export_byte_student.py $D/$f $X --threads 2 >> results/punct/logs/export_$name.log 2>&1 \
      || { log "$name export FAILED"; done_[$it]=1; pending=$((pending-1)); continue; }
    rm -f $D/$f
    log "$name exported"
    OMP_NUM_THREADS=2 nice -n 10 prlimit --as=6442450944 .venv/bin/python scripts/final_eval/threshold_sweep.py \
      --export $X --langs $LANGS --evalsets-root data/sateval/devsets2 --threads 2 \
      --out results/punct/sweeps/$name.json >> results/punct/logs/sweep_$name.log 2>&1 \
      || { log "$name sweep FAILED"; done_[$it]=1; pending=$((pending-1)); continue; }
    .venv/bin/python $S/p5_summ.py results/punct/sweeps/$name.json >> $LOG 2>&1
    log "$name swept"
    done_[$it]=1; pending=$((pending-1))
  done
  [ $pending -gt 0 ] && sleep 300
done
log "watch3 end (pending $pending)"