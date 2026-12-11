#!/usr/bin/env bash
# p5_d48_chain.sh: D48. Wait until p5_snap_watch2 has swept cleanonly48k's
# best.pt export, run its routed dev gate (punct_gate.sh), then, once the
# summaries of all three candidates exist (clean48k and deep48k come from
# p5_d47_chain.sh), apply the D47 rule (punct_decide.py pilot) to the three.
# Dev only. Bounded at 14 hours.
set -uo pipefail
cd /home/richard/sat-cascade
LOG=results/punct/logs/p5_d48_chain.log
log() { echo "$(date -u +%FT%TZ) $*" >> $LOG; }
log "chain start commit $(git rev-parse HEAD)"
END=$(( $(date +%s) + 14*3600 ))
n=p5-cleanonly48k-s0-best
G=results/punct/gate
gated=0
while [ $(date +%s) -lt $END ]; do
  if [ $gated = 0 ] && grep -q "Z $n swept" results/punct/logs/p5_snap_watch.log 2>/dev/null; then
    log "$n swept; gate cleanonly48k+s0"
    nice -n 10 bash scripts/final_eval/punct_gate.sh cleanonly48k+s0 results/punct/exports/$n \
      results/punct/sweeps/$n.json 0 2 >> $LOG 2>&1
    log "gate cleanonly48k+s0 exit $?"
    gated=1
  fi
  if [ $gated = 1 ] && [ -f $G/c48k+s0/summary.json ] && [ -f $G/deep48k+s0/summary.json ] \
     && [ -f $G/cleanonly48k+s0/summary.json ]; then
    .venv/bin/python scripts/final_eval/punct_decide.py pilot \
      --gates $G/c48k+s0/summary.json $G/deep48k+s0/summary.json $G/cleanonly48k+s0/summary.json \
      --out $G/d48_decision.json >> $LOG 2>&1
    log "decision exit $?"
    exit 0
  fi
  sleep 120
done
log "chain timed out"
exit 1
