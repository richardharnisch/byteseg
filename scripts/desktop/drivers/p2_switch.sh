#!/usr/bin/env bash
# p2_switch.sh (D30): when byte-4x-t3l is trained and exported, stop the
# leg-1 driver before byte-2x-t3l uses the GPU (2x becomes optional), then
# start the all-language GPU labels (p2_label.sh, ORT batch 32).
set -uo pipefail
cd /home/richard/sat-cascade-src
W=results/phase1
LOG=/home/richard/sat-cascade-src/results/phase2/logs/p2_switch.log; mkdir -p "$(dirname $LOG)"
echo "=== p2_switch queued $(date -u +%FT%TZ)" >> $LOG
while [ ! -f "$W/state/train/byte-4x-t3l.done" ]; do
  # the driver ended without the marker: do not switch
  if ! kill -0 "$(cat $W/leg1.pid)" 2>/dev/null; then echo "=== leg-1 driver gone without byte-4x-t3l.done $(date -u +%FT%TZ); no switch" >> $LOG; exit 1; fi
  sleep 15
done
DRV=$(cat $W/leg1.pid)
echo "=== byte-4x-t3l done; stopping leg-1 driver $DRV and its children $(date -u +%FT%TZ)" >> $LOG
for c in $(pgrep -P "$DRV"); do pkill -TERM -P "$c"; kill -TERM "$c"; done
kill -TERM "$DRV"; sleep 10
for c in $(pgrep -P "$DRV" 2>/dev/null); do kill -KILL "$c"; done
kill -0 "$DRV" 2>/dev/null && kill -KILL "$DRV"
pgrep -af 'train_byte_student|phase1.sh' >> $LOG
echo "=== leg-1 driver stopped $(date -u +%FT%TZ); starting p2_label.sh" >> $LOG
bash /home/richard/p2_label.sh 32
echo "=== p2_label.sh exit $? $(date -u +%FT%TZ)" >> $LOG
