#!/usr/bin/env bash
# p5_queue.sh <commit> <run>... : run p5_train2.sh runs ONE AT A TIME on the
# desktop (two trainers do not fit its 7.8 GB RAM + 2 GB swap with the D45
# recipe: one trainer peaks at 4.9 GB resident and holds ~5.4 GB). Waits
# until no train_byte_student.py runs, then starts the next run and waits
# for it. A run whose done marker exists is skipped by p5_train2.sh.
# Night of 11-12 Dec: owner waiver (BRIEF 6), no window check here; do not
# reuse this script after 12 Dec 23:00 CET without adding the 08-23 window.
set -uo pipefail
C=$1; shift
W=/home/richard/sat-cascade-src/results/p5
LOG=$W/logs/p5_train.log
for r in "$@"; do
  while pgrep -f 'train_byte_student.py' >/dev/null; do sleep 60; done
  sleep 30
  echo "=== p5_queue $(date -u +%FT%TZ): starting $r (free MiB $(free -m | awk 'NR==2{print $7}'), swap used $(free -m | awk 'NR==3{print $3}'))" >> $LOG
  bash /home/richard/desk_p5b/p5_train2.sh "$C" "$r" > /home/richard/desk_p5b/p5_train2_$r.out 2>&1
  echo "=== p5_queue $(date -u +%FT%TZ): $r ended" >> $LOG
done
echo "=== p5_queue $(date -u +%FT%TZ): queue empty ($*)" >> $LOG
