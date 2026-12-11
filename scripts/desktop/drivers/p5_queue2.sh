#!/usr/bin/env bash
# p5_queue2.sh <commit> <variant>:<seed>... : run p5_train3.sh runs ONE AT A
# TIME on the desktop (one trainer peaks at 4.9 GB resident on a 7.8 GB
# host). Waits until no train_byte_student.py runs, then runs the next spec.
# Night of 11-12 Dec: owner waiver (BRIEF 6), no window check; do not reuse
# after 12 Dec 23:00 CET without adding the 08-23 window.
set -uo pipefail
C=$1; shift
LOG=/home/richard/sat-cascade-src/results/p5/logs/p5_train.log
for spec in "$@"; do
  while pgrep -f '[t]rain_byte_student.py' >/dev/null; do sleep 60; done
  sleep 30
  echo "=== p5_queue2 $(date -u +%FT%TZ): starting $spec (available MiB $(free -m | awk 'NR==2{print $7}'), swap used $(free -m | awk 'NR==3{print $3}'))" >> $LOG
  bash /home/richard/desk_p5c/p5_train3.sh "$C" "$spec" > /home/richard/desk_p5c/p5_train3_${spec/:/_}.out 2>&1
  echo "=== p5_queue2 $(date -u +%FT%TZ): $spec ended" >> $LOG
done
echo "=== p5_queue2 $(date -u +%FT%TZ): queue empty ($*)" >> $LOG
