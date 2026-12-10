#!/usr/bin/env bash
# desk_night_guard.sh (BRIEF Section 3 "Availability", owner rule of
# 10 Dec): nothing may start on the desktop between 23:00 and 08:00 CET
# (22:00-07:00 UTC). At 21:50 UTC this stops the MAIN loops of the desktop
# launchers that would start new steps (seq_p2.sh, p2_train2.sh,
# abl_train.sh) if they still run; a step already running (a trainer, a
# sweep, a dev evaluation, in its own subshell) is left alone and freezes
# with the machine at 23:00 CET. The lead relaunches whatever remains
# after 07:00 UTC (each launcher is resumable). Only the lead's own
# launcher PIDs are signalled. Log: $S/desk_night_guard.log
set -uo pipefail
S=/home/richard/.hermes-sat-cascade/cache/scratch
LOG=$S/desk_night_guard.log
echo "$(date -u +%FT%TZ) queued; acts at 21:50 UTC" >> $LOG
while [ "$(date -u +%H%M)" -lt 2150 ]; do sleep 60; done
out=$(timeout 60 dsh 2>&1 <<'EOS' | grep -v '^logout'
ps -eo pid,ppid,args > /tmp/ps.$$
for name in seq_p2.sh p2_train2.sh abl_train.sh; do
  awk -v n="$name" '
    { cmd=""; for (i=3;i<=NF;i++) cmd=cmd" "$i; c[$1]=cmd; p[$1]=$2 }
    END { for (k in c) if (index(c[k], n) && c[k] ~ /^ bash / && !index(c[p[k]], n)) print k }' /tmp/ps.$$ |
  while read -r pid; do
    echo "stopping $name main loop pid $pid: $(ps -o args= -p $pid | cut -c1-100)"
    kill "$pid"
  done
done
rm -f /tmp/ps.$$
echo "after: $(ps -eo pid,args | grep -E 'seq_p2|p2_train2|abl_train|train_byte_student|run_eval|threshold_sweep' | grep -v grep | cut -c1-90 | tr '\n' ';')"
date
EOS
)
echo "$(date -u +%FT%TZ) $out" >> $LOG
echo "$out"
