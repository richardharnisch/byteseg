#!/usr/bin/env bash
# p5_seed_chain.sh (D45 items 3 and 6, D48): after the D48 decision.
# 1. Wait for results/punct/gate/d48_decision.json; refuse unless it says
#    "seeds"; the winner (c48k+s0 | deep48k+s0 | cleanonly48k+s0) names the
#    variant.
# 2. Pull, export and sweep the winner's seeds 1 and 2 (best.pt, once the
#    desktop's done marker exists) with p5_snap_watch3.sh.
# 3. Gate every seed s in 0 1 2: the routed system final-<var>-s<s> (the
#    seed's best.pt + the current student of seed s), built into the
#    repository (P5_MODELS=results/punct/final_models, ONNX ignored), with
#    punct_gate.sh (devsets2, every faster tool, sacrene vs the current
#    student of the same seed).
# 4. punct_decide.py pretest over the three seeds -> results/punct/final_config.json
#    (the lead reviews and commits it; final_routed_eval.sh refuses until
#    it is committed and records PASS).
# Dev only. Bounded at 16 hours.
set -uo pipefail
cd /home/richard/sat-cascade
S=/home/richard/.hermes-sat-cascade/cache/scratch
LOG=results/punct/logs/p5_seed_chain.log
WLOG=results/punct/logs/p5_snap_watch.log
G=results/punct/gate
export P5_MODELS=/home/richard/sat-cascade/results/punct/final_models
log() { echo "$(date -u +%FT%TZ) $*" >> $LOG; }
log "seed chain start commit $(git rev-parse HEAD)"
END=$(( $(date +%s) + 16*3600 ))
until [ -f $G/d48_decision.json ]; do
  [ $(date +%s) -lt $END ] || { log "timed out waiting for d48_decision.json"; exit 1; }
  sleep 120
done
read -r DEC WIN < <(.venv/bin/python -c "import json; d=json.load(open('$G/d48_decision.json')); print(d['decision'], d['winner'])")
log "d48 decision: $DEC $WIN"
[ "$DEC" = seeds ] || { log "REFUSING: d48 decision is $DEC, not seeds"; exit 1; }
case $WIN in
  c48k+s0) VAR=clean48k ;; deep48k+s0) VAR=deep48k ;; cleanonly48k+s0) VAR=cleanonly48k ;;
  *) log "REFUSING: unknown winner $WIN"; exit 1 ;;
esac
log "variant $VAR"
bash $S/p5_snap_watch3.sh $VAR:1:best.pt $VAR:2:best.pt &
WPID=$!
gate() {  # seed
  local s=$1 n=final-$VAR-s$1
  log "gate $n"
  nice -n 10 bash scripts/final_eval/punct_gate.sh $n results/punct/exports/p5-$VAR-s$s-best \
    results/punct/sweeps/p5-$VAR-s$s-best.json $s 2 >> $LOG 2>&1
  log "gate $n exit $?"
}
declare -A gated=([0]=0 [1]=0 [2]=0)
while [ $(date +%s) -lt $END ]; do
  for s in 0 1 2; do
    [ "${gated[$s]}" = 1 ] && continue
    grep -q "Z p5-$VAR-s$s-best swept" $WLOG 2>/dev/null || continue
    gate $s; gated[$s]=1
  done
  [ "${gated[0]}${gated[1]}${gated[2]}" = 111 ] && break
  sleep 120
done
[ "${gated[0]}${gated[1]}${gated[2]}" = 111 ] || { log "timed out with gates ${gated[*]}"; exit 1; }
args=()
for s in 0 1 2; do
  n=final-$VAR-s$s
  args+=(--seed "$s:$(readlink -f $P5_MODELS/$n/routed):$G/$n/summary.json:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s$s")
done
.venv/bin/python scripts/final_eval/punct_decide.py pretest --name final-$VAR "${args[@]}" \
  --out results/punct/final_config.json >> $LOG 2>&1
log "pretest exit $?"
wait $WPID 2>/dev/null
exit 0
