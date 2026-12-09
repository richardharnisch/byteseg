#!/usr/bin/env bash
# kills the lead's accuracy workers (run_eval.py under par_eval_desk.sh) when
# available RAM drops below 700 MiB, so GPU training never swaps (D29)
L=/home/richard/sat-cascade-src/results/final/mem_watchdog.log
while :; do
  a=$(free -m | awk 'NR==2{print $7}')
  if [ "$a" -lt 700 ]; then
    for p in $(pgrep -f 'par_eval_desk.sh'); do pkill -KILL -P "$p" -f run_eval.py; done
    touch /home/richard/STOP_ACCURACY
    echo "$(date -u +%FT%TZ) available ${a} MiB: accuracy workers killed, STOP_ACCURACY set" >> "$L"
  fi
  sleep 5
done
