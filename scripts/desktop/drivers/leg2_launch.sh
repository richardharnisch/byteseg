#!/usr/bin/env bash
# leg2_launch.sh (D32): stop the all-language sat-3l-sm labels and the
# refs61c dev worker (both started by the lead), then launch Phase-1 leg 2
# (sat-12l-sm targets for the 20 languages, byte-4x-t12l) on the clone's
# current commit, restart the dev worker, and queue G1 for byte-4x-t12l.
set -uo pipefail
cd /home/richard/sat-cascade-src || exit 1
W=results/phase1
NOTE() { echo "=== lead $(date -u +%FT%TZ): $*"; }
HEAD=$(git rev-parse HEAD)
git diff --quiet HEAD -- src scripts || { echo "REFUSING: src/scripts differ from HEAD"; exit 1; }
tmux has-session -t phase1 2>/dev/null && { echo "REFUSING: tmux session phase1 exists"; exit 1; }
# 1. p2 labels (p2_switch.sh -> p2_label.sh -> phase1_label.py)
for p in $(pgrep -f 'bash /home/richard/p2_switch.sh'); do
  for c in $(pgrep -P "$p"); do pkill -TERM -P "$c"; kill -TERM "$c"; done; kill -TERM "$p"
done
sleep 8
pgrep -af 'phase1_label.py|p2_label|p2_switch' && { echo "REFUSING: p2 labeller still running"; exit 1; }
NOTE "p2 all-language labels stopped (D32: the sat-3l-sm recipe failed G1); units done so far kept" >> results/phase2/logs/label.log
# 2. dev worker
touch /home/richard/STOP_ACCURACY
for p in $(pgrep -f 'par_eval_desk.sh'); do pkill -TERM -P "$p" -f run_eval.py; done
sleep 5; for p in $(pgrep -f 'par_eval_desk.sh'); do pkill -KILL -P "$p" -f run_eval.py; done
sleep 3
pgrep -af 'run_eval.py' && { echo "REFUSING: run_eval still running"; exit 1; }
NOTE "refs61c stopped for the leg-2 launch preflight; resumes as refs61d" >> results/final/par_eval_desk_refs61c.log
rm -f /home/richard/STOP_ACCURACY
# 3. phase markers of leg 1 aside (not per teacher in phase1.sh)
for m in label data; do
  [ -f $W/state/phase_$m.done ] && mv $W/state/phase_$m.done $W/state/phase_$m.done.leg1
done
cat > $W/runs_leg2_t12l.txt <<'EOF'
# Phase-1 leg 2 (D17/D32): the teacher lever at the 4x size.
# name size teacher steps batch window lr seed variant
byte-4x-t12l 4x sat-12l-sm 12000 16 4096 1e-3   0 res
EOF
cat > $W/launch_leg2.sh <<'EOS'
cd /home/richard/sat-cascade-src
L=results/phase1/leg2_launcher.log
M=results/phase1/leg2_mem.log
echo "=== leg2 attempt $ATTEMPT commit $EXPECT_COMMIT start $(date -u +%FT%TZ)" >> "$L"
bash scripts/desktop/phase1.sh results/phase1 \
  --commit "$EXPECT_COMMIT" \
  --teachers "sat-3l-sm sat-12l-sm" \
  --ort-batch "sat-3l-sm=32,sat-12l-sm=32" \
  --label-chars 20000000 \
  --runs-file results/phase1/runs_leg2_t12l.txt \
  --threads 6 --corrupt-variant sacrene >> "$L" 2>&1 &
DRV=$!
echo "$DRV" > results/phase1/leg2.pid
while kill -0 "$DRV" 2>/dev/null; do
  echo "$(date -u +%H:%M:%S) $(free -m | awk 'NR==2{printf "%s %s ", $3, $7} NR==3{printf "%s", $3}') $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ' ')" >> "$M"
  sleep 30
done
wait "$DRV"; echo "EXIT: $? at $(date -u +%FT%TZ)" >> "$L"
EOS
free -m | sed -n 2p
tmux new -d -s phase1 "ATTEMPT=1 EXPECT_COMMIT=$HEAD bash $W/launch_leg2.sh"
sleep 45
tmux ls; cat $W/leg2.pid; tail -12 $W/driver.log | cut -c1-200
# 4. dev worker back (one worker, as before)
L61=$(cat /home/richard/l61.txt)
(setsid nohup bash /home/richard/par_eval_desk.sh 1 refs61d "$L61" "clean sacrene" fastsat:sat-3l-sm:s256:fp32 > /home/richard/par_eval_desk_refs61d.out 2>&1 &)
# 5. G1 for the leg-2 student
(setsid nohup bash /home/richard/g1_fast.sh byte-4x-t12l > /home/richard/g1_fast_t12l.out 2>&1 &)
sleep 2; pgrep -af 'g1_fast|par_eval_desk' | cut -c1-90
