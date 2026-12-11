#!/usr/bin/env bash
# p5_d47_chain.sh: for each D47 candidate (clean48k, deep48k; seed 0,
# best.pt), wait until p5_snap_watch2 has swept its export, run the routed
# dev gate (punct_gate.sh), and when both summaries exist apply the D47
# rule (punct_decide.py pilot). Dev only. Bounded at 10 hours.
set -uo pipefail
cd /home/richard/sat-cascade
LOG=results/punct/logs/p5_d47_chain.log
log() { echo "$(date -u +%FT%TZ) $*" >> $LOG; }
log "chain start commit $(git rev-parse HEAD)"
END=$(( $(date +%s) + 10*3600 ))
declare -A G=( [clean48k]=c48k+s0 [deep48k]=deep48k+s0 )
declare -A done_=( [clean48k]=0 [deep48k]=0 )
while [ $(date +%s) -lt $END ]; do
  for r in clean48k deep48k; do
    [ "${done_[$r]}" = 1 ] && continue
    n=p5-$r-s0-best
    grep -q "Z $n swept" results/punct/logs/p5_snap_watch.log 2>/dev/null || continue
    log "$n swept; gate ${G[$r]}"
    nice -n 10 bash scripts/final_eval/punct_gate.sh "${G[$r]}" results/punct/exports/$n \
      results/punct/sweeps/$n.json 0 2 >> $LOG 2>&1
    log "gate ${G[$r]} exit $?"
    done_[$r]=1
  done
  if [ "${done_[clean48k]}" = 1 ] && [ "${done_[deep48k]}" = 1 ]; then
    .venv/bin/python scripts/final_eval/punct_decide.py pilot \
      --gates results/punct/gate/c48k+s0/summary.json results/punct/gate/deep48k+s0/summary.json \
      --out results/punct/gate/d47_decision.json >> $LOG 2>&1
    log "decision exit $?"
    exit 0
  fi
  sleep 120
done
log "chain timed out"
exit 1
