#!/usr/bin/env bash
# Q17b GPU bench: teacher parity + throughput and student training
# throughput on the desktop GPU, as ONE script the lead runs when the
# machine is idle (after gate G0c has ended).  Total budget: at most
# 20 minutes; every measured variant is deadline-guarded and skipped
# variants are recorded, so the run never exceeds the cap.
#
# Usage (desktop, inside WSL; the staged inputs are results/gpu/
# dpushed from codeserver, the repo tree with src/ and scripts/
# dpushed next to it):
#
#     bash <tree>/scripts/desktop/bench_gpu.sh <results_dir> \
#         [--inputs <staged-inputs-dir>] [--smoke]
#
#   <results_dir>      created; gets exactly two files:
#                      bench_gpu.json (ONE results JSON) and
#                      bench_gpu.log (progress + the MON monitor
#                      series appended at the end).  Refuses to
#                      overwrite an existing bench_gpu.json.
#   --inputs DIR       default <tree>/gpu_inputs: the dpushed
#                      results/gpu/ (parity/, bench_text.txt,
#                      student_blocks/).
#   --smoke            tiny inputs (a bench mechanics test; smoke
#                      numbers are NOT measurements).
#
# Environment (all optional): Q17B_CLONE (default
# /home/richard/sat-cascade-src, used READ-ONLY: .venv = torch cu126 +
# onnx, the ortgpu probe venv = onnxruntime-gpu 1.26.0 + pip CUDA 12
# libs, HF cache), Q17B_TORCH_PY, Q17B_ORTGPU_PY (venv overrides),
# Q17B_FORCE=1 (skip the idle checks - NOT recommended),
# MICROSPLIT_FP32_CACHE (fp32 model cache, default
# ~/.cache/microsplit-fp32; persists across runs, ~2 GB for both
# models).
#
# Steps (the MON monitor samples the bench tree RSS, system RAM in
# use, GPU memory and GPU utilisation; PHASE markers in the log bound
# every bench step, and bench_gpu.json reports the peaks per step):
#   0 environment + idle checks: refuses if more than 1.5 GB of RAM
#     is in use, the GPU already holds > 500 MiB, or a tmux session
#     other than this run's own exists (shared machine: another
#     session is another job); records versions, GPU name/driver,
#     torch/CUDA, onnxruntime/providers.
#   1 model prep: HF model_optimized.onnx for both teachers (download
#     if missing), then the fp16 -> fp32 conversion
#     (microsplit.fastinfer_gpu.convert_fp16_to_fp32: initializers
#     AND fp16 tensors inside node attributes AND graph IO) with the
#     clone's python (has onnx); cached, so a rerun skips it.
#   2 parity: FastSatGPU on the CUDA EP (fp32-converted model) vs
#     the CPU references prepared on codeserver (wtpsplit SaT fp16,
#     the distill0 targets pipeline) over the staged 6-script slices
#     (scripts/desktop/parity_teacher_gpu.py; thresholds: max|diff|
#     < 5e-3, boundary agreement >= 99.9% at 0.25).
#   3 teacher throughput on the fixed staged text: sat-3l-sm and
#     sat-12l-sm, stride 256, naive fp16 (wtpsplit CUDA EP) vs
#     fp32-converted (FastSatGPU), per-variant stage profile + GPU
#     utilisation (scripts/desktop/bench_teacher_gpu.py).
#   4 student training steps/s on CUDA for the point-A config
#     s1_8L_d192_w128 (train_student.py --device cuda on the staged
#     bench blocks; per-step records incl. the data-wait starvation
#     metric; scripts/desktop/bench_student_gpu.py).
#   5 merge: bench_gpu.json (scripts/desktop/bench_merge.py) with the
#     per-step peaks and the wall-time estimates derived from the
#     measured numbers.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
Q17B_ROOT="$(cd "$HERE/../.." && pwd)"
SCRIPTS="$Q17B_ROOT/scripts/desktop"
CLONE="${Q17B_CLONE:-/home/richard/sat-cascade-src}"
TORCH_PY="${Q17B_TORCH_PY:-$CLONE/.venv/bin/python}"
ORTGPU_PY="${Q17B_ORTGPU_PY:-$CLONE/results/distill0/ortgpu_probe/.venv_ortgpu/bin/python}"
FP32_CACHE="${MICROSPLIT_FP32_CACHE:-$HOME/.cache/microsplit-fp32}"
MON_INTERVAL="${Q17B_MON_INTERVAL:-2}"
BUDGET_S=1200            # the 20-minute cap (variants see BUDGET_S-120)
RAM_MAX_USED_MIB=1500    # refuse if more than 1.5 GB of RAM is in use
GPU_MAX_BASE_MIB=500     # refuse if the GPU already holds memory

RESULTS=""
SMOKE=0
INPUTS="${Q17B_INPUTS:-$Q17B_ROOT/gpu_inputs}"
while [ $# -gt 0 ]; do
  case "$1" in
    --smoke) SMOKE=1 ;;
    --inputs) INPUTS="$2"; shift ;;
    -*) echo "unknown option $1" >&2; exit 2 ;;
    *) if [ -n "$RESULTS" ]; then
         echo "unexpected extra argument $1" >&2; exit 2
       fi
       RESULTS="$1" ;;
  esac
  shift
done
[ -n "$RESULTS" ] || { echo "usage: bench_gpu.sh <results_dir> [--inputs DIR] [--smoke]" >&2; exit 2; }
mkdir -p "$RESULTS"
LOG="$RESULTS/bench_gpu.log"
JSON="$RESULTS/bench_gpu.json"
[ -e "$JSON" ] && { echo "refusing to overwrite $JSON; pick a new results dir" >&2; exit 1; }
TMP="$(mktemp -d /tmp/q17b_bench.XXXXXX)"
export PYTHONPATH="$Q17B_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export MICROSPLIT_FP32_CACHE="$FP32_CACHE"
T0=$(date +%s)
DEADLINE=$(( T0 + BUDGET_S - 120 ))
FAILED=0
declare -A PHASE_T0

exec > >(tee -a "$LOG") 2>&1
echo "== Q17b GPU bench start $(date -Is) (smoke: $SMOKE) =="
echo "tree      : $Q17B_ROOT"
echo "clone     : $CLONE (read-only: venvs + HF cache)"
echo "torch py  : $TORCH_PY"
echo "ortgpu py : $ORTGPU_PY"
echo "inputs    : $INPUTS"
echo "results   : $RESULTS (bench_gpu.json + this log)"
echo "tmp       : $TMP (partials + monitor.tsv; kept for debugging)"
echo "fp32 cache: $FP32_CACHE"
echo "budget    : ${BUDGET_S}s (variant deadline $(date -Is -d "@$DEADLINE"))"

# ---------------------------------------------------------------- monitor --
# One line every interval in $TMP/monitor.tsv (appended to the log at
# the end): unix_ts, bench-tree RSS KiB, system RAM in use MiB, GPU
# memory MiB, GPU util %.  PHASE markers below bound every bench step.
BENCH_PID=$$
MON_TSV="$TMP/monitor.tsv"
: > "$MON_TSV"
monitor() {
  while kill -0 "$BENCH_PID" 2>/dev/null; do
    local rss gpu util
    rss=$(ps -eo pid=,ppid=,rss= | awk -v root="$BENCH_PID" '
      { par[$1]=$2; rss[$1]=$3; ids[$1]=$1;
        desc[$1]=($1==root)?1:0 }
      END { for (i=0;i<25;i++) for (j in ids)
              if (desc[par[j]]) desc[j]=1
            s=0; for (k in ids) if (desc[k]) s+=rss[k]
            print s }')
    read -r MT MA _ <<< "$(grep -E '^(MemTotal|MemAvailable):' /proc/meminfo | awk '{print $2}' | tr '\n' ' ')"
    if command -v nvidia-smi >/dev/null 2>&1; then
      gpu=$(nvidia-smi --query-gpu=memory.used,utilization.gpu \
            --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
    else
      gpu="0,0"
    fi
    util=${gpu#*,}; gpu=${gpu%%,*}
    [ -n "$rss" ] || rss=0
    printf '%s\t%s\t%s\t%s\t%s\n' "$(date +%s)" "$rss" \
      "$(( (MT - MA) / 1024 ))" "${gpu:-0}" "${util:-0}" >> "$MON_TSV"
    sleep "$MON_INTERVAL"
  done
}
monitor &
MON_PID=$!

phase()     { PHASE_T0[$1]=$(date +%s); printf 'PHASE\t%s\tstart\t%s\n' "$1" "${PHASE_T0[$1]}" >&2; }
phase_end() {  # phase_end <status> <name>
  local status="$1" name="$2"
  printf 'PHASE\t%s\tend\t%s\t%s\n' "$name" "$(date +%s)" "$status" >&2
  echo "-- [$name] $status ($(( $(date +%s) - T0 ))s of ${BUDGET_S}s budget) --" >&2
  [ "$status" = ok ] || FAILED=1
  return 0
}

# --------------------------------------------------- 0. env + idle checks --
phase env
echo "-- [0] environment and idle checks --"
read -r MEM_TOTAL MEM_AVAIL _ <<< "$(grep -E '^(MemTotal|MemAvailable):' /proc/meminfo | awk '{print $2}' | tr '\n' ' ')"
RAM_USED=$(( (MEM_TOTAL - MEM_AVAIL) / 1024 ))
LOAD1=$(awk '{print $1}' /proc/loadavg)
echo "RAM: total $(( MEM_TOTAL / 1024 )) MiB, in use $RAM_USED MiB (refuses above ${RAM_MAX_USED_MIB} MiB); loadavg $LOAD1 (nproc $(nproc))"
refuse() {  # refuse <reason>
  echo "REFUSING: $1 (set Q17B_FORCE=1 to override - NOT recommended)" >&2
  kill "$MON_PID" 2>/dev/null || true
  phase_end refused env
  exit 1
}
[ "${Q17B_FORCE:-0}" = 1 ] || {
  [ "$RAM_USED" -le "$RAM_MAX_USED_MIB" ] || refuse "$RAM_USED MiB of RAM in use (> ${RAM_MAX_USED_MIB} MiB): another heavy job runs here"
}
[ -x "$TORCH_PY" ]   || { echo "no torch python at $TORCH_PY (set Q17B_TORCH_PY)" >&2; kill "$MON_PID" 2>/dev/null || true; phase_end fail env; exit 1; }
[ -x "$ORTGPU_PY" ]  || { echo "no ortgpu python at $ORTGPU_PY (set Q17B_ORTGPU_PY)" >&2; kill "$MON_PID" 2>/dev/null || true; phase_end fail env; exit 1; }
command -v nvidia-smi >/dev/null 2>&1 || { echo "no nvidia-smi" >&2; kill "$MON_PID" 2>/dev/null || true; phase_end fail env; exit 1; }
GPU_BASE=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
GPU_NAME=$(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader | head -1)
echo "GPU: $GPU_NAME; memory in use at start: ${GPU_BASE} MiB (refuses above ${GPU_MAX_BASE_MIB} MiB)"
[ "${Q17B_FORCE:-0}" = 1 ] || {
  [ "$GPU_BASE" -le "$GPU_MAX_BASE_MIB" ] || refuse "the GPU already holds ${GPU_BASE} MiB (> ${GPU_MAX_BASE_MIB} MiB): another job runs on the GPU"
}
# tmux sessions: refuse if any session other than the one this bench
# runs in exists (the lead may run the bench inside its own session;
# any other session is another job on this shared machine).  No tmux
# binary = no sessions possible.
TMUX_COUNT=0; OWN_TMUX=""; OTHER_TMUX_CSV=""
if command -v tmux >/dev/null 2>&1; then
  TMUX_COUNT=$(tmux ls -F '#S' 2>/dev/null | wc -l || true)
  if [ -n "${TMUX:-}" ]; then
    OWN_TMUX="$(tmux display-message -p '#S' 2>/dev/null || true)"
  fi
  OTHER_TMUX_CSV=$(tmux ls -F '#S' 2>/dev/null \
    | grep -vxF -- "${OWN_TMUX:-__no_session__}" | paste -sd, - || true)
  echo "tmux: ${TMUX_COUNT} session(s)${OWN_TMUX:+, this bench runs in '$OWN_TMUX'}${OTHER_TMUX_CSV:+; other session(s): $OTHER_TMUX_CSV}"
  [ "${Q17B_FORCE:-0}" = 1 ] || {
    [ -z "$OTHER_TMUX_CSV" ] || refuse "tmux session(s) besides this run's own: $OTHER_TMUX_CSV"
  }
else
  echo "tmux: not installed (no sessions possible)"
fi
for f in "parity/meta.json" "bench_text.txt" "student_blocks/manifest.json"; do
  [ -e "$INPUTS/$f" ] || { echo "missing staged input $INPUTS/$f (dpush results/gpu -> $INPUTS)" >&2; kill "$MON_PID" 2>/dev/null || true; phase_end fail env; exit 1; }
done

# The CUDA EP needs the pip CUDA 12 libraries (site-packages/nvidia/*/lib);
# FastSatGPU also preloads them in-process (load_pip_cuda_libs); this
# covers the naive wtpsplit path and every DT_NEEDED resolution.
ORTGPU_SITE=$("$ORTGPU_PY" -c "import site; print(site.getsitepackages()[0])")
NV_LIBS=$(ls -d "$ORTGPU_SITE"/nvidia/*/lib 2>/dev/null | tr '\n' ':')
export LD_LIBRARY_PATH="${NV_LIBS}${LD_LIBRARY_PATH:-}"
echo "LD_LIBRARY_PATH (pip CUDA libs): ${NV_LIBS//:/$'\n'  }"

TORCH_INFO=$("$TORCH_PY" - <<'EOF'
import json, sys, torch
print(json.dumps({"python": sys.version.split()[0],
                  "torch": torch.__version__,
                  "torch_cuda": torch.version.cuda,
                  "cuda_available": torch.cuda.is_available(),
                  "gpu_name": (torch.cuda.get_device_name(0)
                               if torch.cuda.is_available() else None)}))
EOF
) || { echo "torch probe failed" >&2; kill "$MON_PID" 2>/dev/null || true; phase_end fail env; exit 1; }
echo "torch: $TORCH_INFO"
ORT_INFO=$("$ORTGPU_PY" - <<'EOF'
import json, sys, onnxruntime as ort
print(json.dumps({"python": sys.version.split()[0],
                  "onnxruntime": ort.__version__,
                  "providers": ort.get_available_providers()}))
EOF
) || { echo "onnxruntime probe failed" >&2; kill "$MON_PID" 2>/dev/null || true; phase_end fail env; exit 1; }
echo "onnxruntime: $ORT_INFO"
case "$ORT_INFO" in *CUDAExecutionProvider*) ;; *)
  echo "REFUSING: onnxruntime at $ORTGPU_PY has no CUDAExecutionProvider (need onnxruntime-gpu 1.26.0 with the pip CUDA 12 libs)" >&2
  kill "$MON_PID" 2>/dev/null || true; phase_end refused env; exit 1 ;; esac
case "$TORCH_INFO" in *'"cuda_available": true'*) ;; *)
  echo "REFUSING: torch.cuda.is_available() is false at $TORCH_PY" >&2
  kill "$MON_PID" 2>/dev/null || true; phase_end refused env; exit 1 ;; esac
CPU_MODEL=$(grep -m1 "model name" /proc/cpuinfo | cut -d: -f2 | sed 's/^ //')
SWAP_TOTAL_MIB=$(( $(grep -m1 '^SwapTotal:' /proc/meminfo | awk '{print $2}') / 1024 ))
DISK_FREE=$(df -Pm "$RESULTS" | awk 'NR==2 {print $4}')
export Q17B_ROOT Q17B_CLONE Q17B_TORCH_PY="$TORCH_PY" Q17B_ORTGPU_PY="$ORTGPU_PY" Q17B_INPUTS="$INPUTS" Q17B_RESULTS="$RESULTS" Q17B_MON_INTERVAL="$MON_INTERVAL" Q17B_BUDGET_S="$BUDGET_S" Q17B_SMOKE="$SMOKE"
"$TORCH_PY" - "$TMP/env.json" "$MEM_TOTAL" "$RAM_USED" "$GPU_BASE" \
    "$CPU_MODEL" "$GPU_NAME" "$LOAD1" "$SWAP_TOTAL_MIB" "$DISK_FREE" \
    "$TMUX_COUNT" "$OWN_TMUX" "$OTHER_TMUX_CSV" \
    <<'EOF'
import json, os, socket, sys
out = sys.argv[1]
(mem_total_kib, ram_used, gpu_base, cpu_model, gpu_name, load1,
 swap_mib, disk_free, tmux_count, own_tmux, other_tmux) = sys.argv[2:13]
doc = {
  "machine": {"hostname": socket.gethostname(), "cpu": cpu_model,
              "nproc": os.cpu_count(),
              "mem_total_mib": int(mem_total_kib) // 1024,
              "mem_used_mib_at_start": int(ram_used),
              "ram_refusal_threshold_mib": 1500,
              "swap_total_mib": int(swap_mib),
              "loadavg1_at_start": float(load1),
              "disk_free_results_mib": int(disk_free)},
  "tmux": {"sessions_at_start": int(tmux_count),
           "own_session": own_tmux or None,
           "other_sessions": [s for s in other_tmux.split(",") if s],
           "note": "the bench refuses if any session other than "
                   "the one it runs in exists (Q17B_FORCE skips)"},
  "gpu": {"smi_line": gpu_name,
          "mem_used_mib_at_start": int(gpu_base),
          "mem_refusal_threshold_mib": 500},
  "paths": {"tree": os.environ.get("Q17B_ROOT", ""),
             "clone": os.environ.get("Q17B_CLONE", ""),
             "torch_py": os.environ.get("Q17B_TORCH_PY", ""),
             "ortgpu_py": os.environ.get("Q17B_ORTGPU_PY", ""),
             "inputs": os.environ.get("Q17B_INPUTS", ""),
             "results": os.environ.get("Q17B_RESULTS", ""),
             "fp32_cache": os.environ.get("MICROSPLIT_FP32_CACHE", "")},
  "monitor_interval_s": float(os.environ.get("Q17B_MON_INTERVAL", "2")),
  "budget_s": int(os.environ.get("Q17B_BUDGET_S", "1200")),
  "smoke": os.environ.get("Q17B_SMOKE", "0") == "1",
}
open(out, "w").write(json.dumps(doc, indent=1))
EOF
# torch/onnxruntime probe results + pip CUDA libs into env.json
"$TORCH_PY" - "$TMP/env.json" "$TORCH_INFO" "$ORT_INFO" "$NV_LIBS" <<'EOF'
import json, sys
p = sys.argv[1]
doc = json.load(open(p)) if __import__("os").path.exists(p) else {}
doc["torch"] = json.loads(sys.argv[2])
doc["onnxruntime"] = json.loads(sys.argv[3])
doc["pip_cuda_libs"] = [x for x in sys.argv[4].split(":") if x]
json.dump(doc, open(p, "w"), indent=1)
EOF
phase_end ok env

# ------------------------------------------------------------ 1. models --
phase models
echo "-- [1] model files + fp16 -> fp32 conversion --"
if "$TORCH_PY" - "$TMP" "$DEADLINE" "$Q17B_ROOT/src" <<'EOF'
import json, sys, time
from pathlib import Path
sys.path.insert(0, sys.argv[3])
from huggingface_hub import hf_hub_download
from microsplit.fastinfer_gpu import fp32_model_path

tmp, deadline = sys.argv[1], float(sys.argv[2])
doc = {}
for model in ("sat-3l-sm", "sat-12l-sm"):
    if deadline and time.time() > deadline:
        doc[model] = {"skipped": "deadline"}
        print(f"  {model}: skipped (past the variant deadline)",
              flush=True)
        continue
    m = {}
    t0 = time.time()
    p = hf_hub_download(f"segment-any-text/{model}",
                        "model_optimized.onnx")
    m["fp16_optimized"] = {
        "path": p,
        "size_mb": round(Path(p).stat().st_size / 1e6, 1),
        "download_or_cache_s": round(time.time() - t0, 1)}
    t0 = time.time()
    f32 = fp32_model_path(model, None)   # converts on first use (cached)
    m["fp32_converted"] = {
        "path": str(f32),
        "size_mb": round(f32.stat().st_size / 1e6, 1),
        "convert_or_cache_s": round(time.time() - t0, 1)}
    print(f"  {model}: fp16 {m['fp16_optimized']['size_mb']} MB; "
          f"fp32 converted {m['fp32_converted']['size_mb']} MB in "
          f"{m['fp32_converted']['convert_or_cache_s']}s "
          f"({f32})", flush=True)
    doc[model] = m
Path(tmp, "models.json").write_text(json.dumps(doc, indent=1))
EOF
then phase_end ok models; else phase_end fail models; fi

# ----------------------------------------------------------- 2. parity --
phase parity
echo "-- [2] teacher parity: fp32 CUDA engine vs the codeserver CPU references --"
if [ "$SMOKE" = 1 ]; then PB=32; else PB=128; fi
if "$ORTGPU_PY" "$SCRIPTS/parity_teacher_gpu.py" \
    --stage "$INPUTS/parity" --ort-batch "$PB" --out "$TMP/parity.json"; then
  phase_end ok parity
else
  rc=$?
  echo "parity exit $rc (recorded in the JSON; the bench continues)"
  phase_end "fail_rc=$rc" parity
fi

# -------------------------------------------------- 3. teacher throughput --
phase teacher
echo "-- [3] teacher throughput (stride 256, fixed staged text) --"
if [ "$SMOKE" = 1 ]; then
  T_ARGS=(--chars 40000 --batches 64 --warmup-chars 5000 --smoke)
else
  T_ARGS=(--batches 64 128 256 --warmup-chars 30000)
fi
if "$ORTGPU_PY" "$SCRIPTS/bench_teacher_gpu.py" \
    --text "$INPUTS/bench_text.txt" --models sat-3l-sm sat-12l-sm \
    "${T_ARGS[@]}" --deadline "$DEADLINE" --out "$TMP/teacher.json"; then
  phase_end ok teacher
else
  phase_end fail teacher
fi

# -------------------------------------------------- 4. student training --
phase student
echo "-- [4] student training steps/s on CUDA (point-A config s1_8L_d192_w128) --"
if [ "$SMOKE" = 1 ]; then
  S_ARGS=(--batches 16 --steps 6 --smoke)
else
  S_ARGS=(--batches 16 64 --steps 60)
fi
if "$TORCH_PY" "$SCRIPTS/bench_student_gpu.py" \
    --blocks "$INPUTS/student_blocks" --config s1_8L_d192_w128 \
    "${S_ARGS[@]}" --device cuda --tmpdir "$TMP/student_runs" \
    --deadline "$DEADLINE" --out "$TMP/student.json"; then
  phase_end ok student
else
  phase_end fail student
fi

# ------------------------------------------------------------- 5. merge --
phase merge
echo "-- [5] merge -> $JSON --"
kill "$MON_PID" 2>/dev/null || true
sleep 1                       # let the last MON sample land
if "$TORCH_PY" "$SCRIPTS/bench_merge.py" --results "$RESULTS" \
    --log "$LOG" --monitor "$MON_TSV" --tmp "$TMP" --start "$T0" \
    $([ "$SMOKE" = 1 ] && echo --smoke); then
  phase_end ok merge
else
  phase_end fail merge
fi

echo "-- MON series (ts, tree_rss_kib, sys_ram_used_mib, gpu_mib, gpu_util) --"
cat "$MON_TSV"
echo "== bench done $(date -Is): rc $FAILED; results: $JSON + $LOG =="
exit $FAILED
