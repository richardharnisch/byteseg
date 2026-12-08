#!/usr/bin/env bash
# GPU smoke run of the whole distill0 pipeline on the desktop.
#
# Runs the existing smoke driver (scripts/distill0/run_smoke.sh) with its
# new output overrides, so NOTHING in results/distill0/ or
# data/distill_pilot/ is overwritten: outputs go to
# results/distill0/smoke_gpu/ and its private data root
# results/distill0/smoke_gpu/data. Training phases run on the GPU
# (D0_DEVICE=cuda, fp32); teacher/export/eval stay on the CPU (ONNX
# Runtime), as in the committed smoke.
#
# While the smoke runs, a monitor samples every 2 s into monitor.tsv:
# the summed RSS of the driver's process tree (host RAM) and GPU memory
# used. The end summary reports per-phase wall times, per-step training
# rates and the peaks (the monitor is a separate process: its findings
# are read back from the file, not from shell variables).
#
# Usage (on the desktop, in the clone):
#   bash scripts/desktop/smoke_gpu.sh          # refuses if OUT already exists
# Typical launch (detached):
#   tmux new-session -d -s q15smoke \
#     'bash ~/sat-cascade-src/scripts/desktop/smoke_gpu.sh'
#   tail -f ~/sat-cascade-src/results/distill0/smoke_gpu/smoke_gpu.log
set -u -o pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
OUT="$ROOT/results/distill0/smoke_gpu"
DATA="$OUT/data"

[ -e "$OUT" ] && { echo "refusing to run: $OUT already exists" >&2; exit 1; }
mkdir -p "$OUT"
LOG="$OUT/smoke_gpu.log"
MONLOG="$OUT/monitor.tsv"
exec > >(tee -a "$LOG") 2>&1

# idle check (the desktop is shared): 1-min loadavg must be low unless
# SMOKE_GPU_FORCE=1
read -r LOAD1 LOAD5 LOAD15 _ < /proc/loadavg
echo "loadavg at start: $LOAD1 $LOAD5 $LOAD15 (nproc $(nproc))"
if awk -v l="$LOAD1" 'BEGIN{exit !(l > 4)}' && [ "${SMOKE_GPU_FORCE:-0}" != 1 ]; then
  echo "machine not idle (load $LOAD1); set SMOKE_GPU_FORCE=1 to override" >&2
  exit 1
fi

GPU_BASE=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits \
  | head -1 | tr -d ' ')
echo "GPU memory used before the run: ${GPU_BASE} MiB"
echo "smoke_gpu start $(date -Is)"

# ---------------------------------------------------------------- monitor --
# One line per 2 s sample: unix_ts <tab> tree_rss_kib <tab> top_comm
# <tab> top_rss_kib <tab> gpu_mib. The parent reads the file afterwards.
: > "$MONLOG"
monitor () {  # monitor <driver pid>
  local drv="$1"
  while kill -0 "$drv" 2>/dev/null; do
    local rss gpu
    rss=$(ps -eo pid=,ppid=,rss=,comm= | awk -v root="$drv" '
      { par[$1] = $2; rss[$1] = $3; comm[$1] = $4; ids[$1] = $1;
        desc[$1] = ($1 == root) ? 1 : 0 }
      END {
        for (i = 0; i < 25; i++)
          for (j in ids)
            if (desc[par[j]]) desc[j] = 1
        s = 0; t = 0; tc = ""
        for (k in ids)
          if (desc[k]) { s += rss[k]
                         if (rss[k] > t) { t = rss[k]; tc = comm[k] } }
        print s "\t" tc "\t" t }')
    gpu=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits \
      2>/dev/null | head -1 | tr -d ' ')
    [ -n "$gpu" ] || gpu=0
    if [ -n "$rss" ]; then
      local sum rest top_comm top_rss
      sum=${rss%%$'\t'*}
      rest=${rss#*$'\t'}
      top_comm=${rest%%$'\t'*}
      top_rss=${rest#*$'\t'}
      printf '%s\t%s\t%s\t%s\t%s\n' "$(date +%s)" "$sum" "$top_comm" \
        "$top_rss" "$gpu" >> "$MONLOG"
    else
      printf '%s\t0\t(no monitor)\t0\t%s\n' "$(date +%s)" "$gpu" >> "$MONLOG"
    fi
    sleep 2
  done
}

# ------------------------------------------------------------------ smoke --
D0_SMOKE_OUT="$OUT" D0_SMOKE_DATA="$DATA" D0_DEVICE=cuda \
  bash scripts/distill0/run_smoke.sh &
DRIVER=$!
echo "run_smoke.sh pid $DRIVER"
monitor $DRIVER &
MON=$!
wait $DRIVER
RC=$?
wait $MON
echo "smoke exit code $RC; smoke_gpu end $(date -Is)"

# ---------------------------------------------------------------- summary --
echo
echo "==================== SMOKE GPU SUMMARY ===================="
echo "-- per-phase wall times (state markers) --"
for f in "$OUT"/state/*.done; do
  echo "$(basename "$f" .done): $(cat "$f")"
done
echo "-- training (train_summary.json) --"
.venv/bin/python - "$OUT" <<'EOF'
import json
import sys
out = sys.argv[1]
for arm in ("A1", "A2"):
    s = json.load(open(f"{out}/{arm}/train_summary.json"))
    dev = [json.loads(l) for l in open(f"{out}/{arm}/dev_scores.jsonl")]
    print(f"{arm}: device {s['device']}, {s['steps']} steps, "
          f"{s['s_per_step']:.2f} s/step train, dev evals {s['dev_s']:.1f}s "
          f"over {len(dev)} evals; best step {s['best']['step']} "
          f"criterion {s['best']['score']:.4f}")
EOF
echo "-- peaks (from monitor.tsv, every 2 s) --"
awk -F'\t' -v base="$GPU_BASE" '
  { n++
    if ($2 + 0 > peak_rss) { peak_rss = $2 + 0; at = $3; top = $4 }
    if ($5 + 0 > peak_gpu) peak_gpu = $5 + 0 }
  END {
    printf "samples: %d\n", n
    printf "peak host RSS of the driver tree: %.0f MiB (top process: %s)\n", \
           peak_rss / 1024, at
    printf "peak GPU memory used: %d MiB (baseline %d MiB, run delta %d MiB)\n", \
           peak_gpu, base, peak_gpu - base }' "$MONLOG"
echo "============================================================"
exit $RC
