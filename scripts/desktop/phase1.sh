#!/usr/bin/env bash
# Phase-1 driver (Q24): ONE resumable job for the desktop - GPU teacher
# labels on the Phase-1 prefix view, byte-student training (Q23 trainer),
# dev evaluation of the exported students, candidate recall, staging.
#
# Usage (desktop, inside tmux; see results/student/PHASE1.md):
#   bash scripts/desktop/phase1.sh <work_dir> --commit <sha> [options]
#
# Phases (each with a done marker under <work>/state/, skipped when done;
# the label phase is resumable per (teacher, language, shard) unit):
#   0 preflight  refuses when more than 1.5 GB of RAM is in use, another
#                tmux session exists, the GPU already holds > 500 MiB, the
#                clone is not at --commit, or src/ or scripts/ have local
#                changes (shared machine, one heavy job: D11).
#   1 label      scripts/student/phase1_label.py: per teacher and language,
#                label the prefix view up to --label-chars chars with
#                label_shard.py --engine onnxgpu --ort-batch <per-teacher>,
#                ONE process per (teacher, shard) (GPU memory is not
#                released between ONNX sessions inside one process);
#                document-aligned cuts are written next to the labels,
#                never modifying corpus shards; per-unit done marker =
#                a verified target store.
#   2 data       scripts/student/phase1_data.py: the trainer's --data JSON
#                per teacher + a manifest of every input with sha256.
#   3 train      per line of the runs file (name size teacher steps batch
#                window lr seed variant): train_byte_student.py --device
#                cuda (resume automatic from last.pt), then
#                export_byte_student.py; per-run done marker.
#   4 dev        run_eval.py --system bytestudent:<dir> --split dev per
#                exported student (Phase-1 languages, all dev datasets,
#                clean + the corrupted variant given by --corrupt-variant,
#                CPU, --threads), plus the candidate-recall record
#                (phase1_candidate_recall.py, counts only).
#   5 stage      scripts/student/phase1_stage.py: everything the lead
#                pulls back in ONE directory (no corpus text, no
#                checkpoints except best.pt).
#
# Logs are APPENDED (driver.log holds everything, logs/<phase>.log the
# phase stdout), the monitor writes a memory line every MON_INTERVAL
# seconds to mem.log, and an EXIT line closes driver.log.
#
# Languages (D26, Phase 2 - benchmark_langs.py is the one source):
#   --langs all expands to the devsets tree's benchmark languages; the
#   label phase (and the data phase through its plan) runs on the
#   TRAINING languages (code-switching pairs like es-en/tr-de are
#   evaluation-only: no corpus, no labels), the train phase passes
#   --dev-langs = the training languages with a UD v2.13 dev split
#   (computed over --ud-root, never hard-coded: the trainer's default,
#   the data spec's languages, would build dev packs for languages
#   without one), and the dev phase evaluates EVERY language including
#   the pairs.  --label-chars-file <tsv> caps the label budget per
#   language (languages not in the file keep --label-chars).
#
#   --dry-run    print every command, run nothing (no markers written)
#   --smoke      tiny inputs, whole chain in minutes on CPU (mock labels,
#                --device cpu, relaxed preflight: a mechanics test)
#   --force      skip the preflight refusals (logged; NOT recommended)
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
PY="${PHASE1_PY:-$ROOT/.venv/bin/python}"

# ---- defaults ------------------------------------------------------------
P1_LANGS="en de fr es ru pl it tr hi ko zh ja th ar fa he el vi fi ta"
WORK=""
COMMIT=""
TEACHERS="sat-3l-sm"
LABEL_CHARS=20000000
LABEL_CHARS_FILE=""
ORT_BATCH_SPEC="sat-3l-sm=64"
TOK_WORKERS=0
LABEL_STRIDE=256   # D21: the accuracy reference's stride (fastsat sat-3l-sm s256)
LABEL_ENGINE="onnxgpu"
LANGS="$P1_LANGS"
P1_VIEW="$ROOT/data/corpus/p1_view/p1_view.json"
UD_ROOT="$ROOT/data/sateval/external/ud/v2.13"
DEVSETS_ROOT="$ROOT/data/sateval/devsets"
# gold UD sentences are checked against the benchmark (R3 issue 1): the
# frozen decontamination index; "none" disables it (logged; ablations only)
DECONTAM_INDEX="$ROOT/data/corpus/decontam"
DECONTAM_SET=0
CORRUPT_VARIANT="sacrene"   # D19 (was mosesne, D16)
THREADS=4
DEVICE="cuda"
RUNS_FILE=""
EVAL_EVERY=500
SAVE_EVERY=500
STEPS_OVERRIDE=""
DEV_VIEWS="clean nopunct_lower moses_lower"
DEV_CRITERION="clean"
DEV_TREEBANK_ARGS=()
DATASETS="ud opus100 ersatz"
DRY_RUN=0
SMOKE=0
FORCE=0
MON_INTERVAL=30
LABEL_CHARS_SET=0
THREADS_SET=0
DATASETS_SET=0

while [ $# -gt 0 ]; do
  case "$1" in
    --commit) COMMIT="$2"; shift ;;
    --teachers) TEACHERS="$2"; shift ;;
    --label-chars) LABEL_CHARS="$2"; LABEL_CHARS_SET=1; shift ;;
    --label-chars-file) LABEL_CHARS_FILE="$2"; shift ;;
    --ort-batch) ORT_BATCH_SPEC="$2"; shift ;;
    --tok-workers) TOK_WORKERS="$2"; shift ;;
    --label-engine) LABEL_ENGINE="$2"; shift ;;
    --label-stride) LABEL_STRIDE="$2"; shift ;;
    --langs) LANGS="$2"; shift ;;
    --p1-view) P1_VIEW="$2"; shift ;;
    --ud-root) UD_ROOT="$2"; shift ;;
    --devsets-root) DEVSETS_ROOT="$2"; shift ;;
    --decontam-index) DECONTAM_INDEX="$2"; DECONTAM_SET=1; shift ;;
    --corrupt-variant) CORRUPT_VARIANT="$2"; shift ;;
    --threads) THREADS="$2"; THREADS_SET=1; shift ;;
    --device) DEVICE="$2"; shift ;;
    --runs-file) RUNS_FILE="$2"; shift ;;
    --eval-every) EVAL_EVERY="$2"; shift ;;
    --save-every) SAVE_EVERY="$2"; shift ;;
    --steps-override) STEPS_OVERRIDE="$2"; shift ;;
    --dev-views) DEV_VIEWS="$2"; shift ;;
    --dev-criterion) DEV_CRITERION="$2"; shift ;;
    --dev-treebank) DEV_TREEBANK_ARGS+=("$2"); shift ;;
    --datasets) DATASETS="$2"; DATASETS_SET=1; shift ;;
    --dry-run) DRY_RUN=1 ;;
    --smoke) SMOKE=1 ;;
    --force) FORCE=1 ;;
    -*) echo "unknown option $1" >&2; exit 2 ;;
    *) if [ -n "$WORK" ]; then echo "unexpected extra argument $1" >&2; exit 2; fi
       WORK="$1" ;;
  esac
  shift
done
[ -n "$WORK" ] || { echo "usage: phase1.sh <work_dir> [options]" >&2; exit 2; }
case "$CORRUPT_VARIANT" in mosesne|moses|sacrene) ;; *) echo "--corrupt-variant must be mosesne, moses or sacrene" >&2; exit 2 ;; esac
# the training views' Moses implementation follows the corrupted benchmark
# build (D19): sacrene = sacremoses without escaping; mosesne/moses = the
# Perl wrapper (views never escape)
case "$CORRUPT_VARIANT" in sacrene) MOSES_BACKEND=sacre ;; *) MOSES_BACKEND=perl ;; esac
case "$LABEL_ENGINE" in mock|onnx|onnxgpu) ;; *) echo "--label-engine must be mock, onnx or onnxgpu" >&2; exit 2 ;; esac

# ---- smoke scales everything down ----------------------------------------
if [ "$SMOKE" = 1 ]; then
  # scale down what was not given explicitly (the smoke must run in
  # minutes on CPU; explicit flags win over the smoke defaults)
  LABEL_ENGINE="${PHASE1_SMOKE_ENGINE:-mock}"
  DEVICE="cpu"
  [ "$THREADS_SET" = 1 ] || THREADS="${PHASE1_SMOKE_THREADS:-2}"
  [ "$LABEL_CHARS_SET" = 1 ] || LABEL_CHARS="${PHASE1_SMOKE_LABEL_CHARS:-4000}"
  STEPS_OVERRIDE="${PHASE1_SMOKE_STEPS:-30}"
  EVAL_EVERY="${PHASE1_SMOKE_EVAL_EVERY:-10}"
  SAVE_EVERY="${PHASE1_SMOKE_SAVE_EVERY:-10}"
  [ "$DATASETS_SET" = 1 ] || DATASETS="ud opus100"
  MON_INTERVAL="${PHASE1_SMOKE_MON_INTERVAL:-5}"
  [ -n "$RUNS_FILE" ] || RUNS_FILE="$WORK/runs.txt"
fi

mkdir -p "$WORK" "$WORK/logs" "$WORK/state"
WORK="$(cd "$WORK" && pwd)"
DRIVER_LOG="$WORK/driver.log"
MEM_LOG="$WORK/mem.log"
PID_FILE="$WORK/driver.pid"
LOGS="$WORK/logs"

log() { printf '[%s] %s\n' "$(date -Is)" "$*" | tee -a "$DRIVER_LOG" >&2; }

# ---- EXIT line + pid file -------------------------------------------------
RC=0
PHASE_STATUS="preflight"
cleanup() {
  rc=$?
  kill "$MON_PID" 2>/dev/null || true
  wait "$MON_PID" 2>/dev/null || true
  printf 'EXIT rc=%s %s phases=%s\n' "$rc" "$(date -Is)" "$PHASE_STATUS" \
      >> "$DRIVER_LOG"
  rm -f "$PID_FILE"
}
trap cleanup EXIT
if [ -e "$PID_FILE" ]; then
  OLD="$(cat "$PID_FILE" 2>/dev/null || true)"
  if [ -n "$OLD" ] && [ -e "/proc/$OLD" ]; then
    log "REFUSING: $PID_FILE names a live driver (pid $OLD); one Phase-1 job per clone"
    exit 1
  fi
  log "stale driver pid file (pid $OLD gone) - replacing"
fi
echo $$ > "$PID_FILE"
log "Phase-1 driver start pid=$$ root=$ROOT work=$WORK smoke=$SMOKE dry_run=$DRY_RUN force=$FORCE"
log "options: teachers='$TEACHERS' label_chars=$LABEL_CHARS engine=$LABEL_ENGINE ort_batch='$ORT_BATCH_SPEC' label_stride=$LABEL_STRIDE device=$DEVICE threads=$THREADS corrupt_variant=$CORRUPT_VARIANT moses_backend=$MOSES_BACKEND"
# smoke runs are hermetic: no index unless one is passed explicitly
if [ "$SMOKE" = 1 ] && [ "$DECONTAM_SET" = 0 ]; then DECONTAM_INDEX="none"; fi
log "data roots: p1_view=$P1_VIEW ud_root=$UD_ROOT devsets=$DEVSETS_ROOT decontam_index=$DECONTAM_INDEX"

# ---- memory monitor (one line every MON_INTERVAL s) ----------------------
BENCH_PID=$$
monitor() {
  while kill -0 "$BENCH_PID" 2>/dev/null; do
    local rss ram gpu util
    rss=$(ps -eo pid=,ppid=,rss= | awk -v root="$BENCH_PID" '
      { par[$1]=$2; r[$1]=$3; ids[$1]=$1; d[$1]=($1==root)?1:0 }
      END { for (i=0;i<25;i++) for (j in ids) if (d[par[j]]) d[j]=1
            s=0; for (k in ids) if (d[k]) s+=r[k]; print s }')
    read -r MT MA _ <<< "$(grep -E '^(MemTotal|MemAvailable):' /proc/meminfo | awk '{print $2}' | tr '\n' ' ')"
    if command -v nvidia-smi >/dev/null 2>&1; then
      gpu=$(nvidia-smi --query-gpu=memory.used,utilization.gpu \
            --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
    else
      gpu="0,0"
    fi
    util=${gpu#*,}; gpu=${gpu%%,*}
    [ -n "$rss" ] || rss=0
    printf '%s\t%s\t%s\t%s\t%s\n' "$(date -Is)" "${rss}" \
      "$(( (MT - MA) / 1024 ))" "${gpu:-0}" "${util:-0}" >> "$MEM_LOG"
    sleep "$MON_INTERVAL"
  done
}
monitor & MON_PID=$!

# ---- preflight -----------------------------------------------------------
refuse() { log "REFUSING: $1 (use --force to override - NOT recommended)"; RC=1; exit 1; }
preflight_relaxed=0
if [ "$SMOKE" = 1 ] || [ "$FORCE" = 1 ]; then preflight_relaxed=1; fi
if [ "$preflight_relaxed" = 1 ]; then
  log "preflight RELAXED ($([ "$SMOKE" = 1 ] && echo smoke || echo --force))"
fi
read -r MEM_TOTAL MEM_AVAIL _ <<< "$(grep -E '^(MemTotal|MemAvailable):' /proc/meminfo | awk '{print $2}' | tr '\n' ' ')"
RAM_USED=$(( (MEM_TOTAL - MEM_AVAIL) / 1024 ))
LOAD1=$(awk '{print $1}' /proc/loadavg)
log "preflight: RAM in use $RAM_USED MiB (refuses above 1500), loadavg $LOAD1, nproc $(nproc)"
if [ "$preflight_relaxed" = 0 ]; then
  [ "$RAM_USED" -le 1500 ] || refuse "$RAM_USED MiB of RAM in use (> 1500 MiB): another heavy job runs here (D11)"
fi
[ -x "$PY" ] || { log "no python at $PY (set PHASE1_PY)"; RC=1; exit 1; }
if command -v tmux >/dev/null 2>&1; then
  OWN_TMUX=""
  [ -n "${TMUX:-}" ] && OWN_TMUX="$(tmux display-message -p '#S' 2>/dev/null || true)"
  OTHER_TMUX=$(tmux ls -F '#S' 2>/dev/null | grep -vxF -- "${OWN_TMUX:-__none__}" | paste -sd, - || true)
  log "preflight: tmux sessions: $(tmux ls -F '#S' 2>/dev/null | wc -l)$([ -n "$OWN_TMUX" ] && echo ", this job runs in '$OWN_TMUX'")${OTHER_TMUX:+; other: $OTHER_TMUX}"
  if [ "$preflight_relaxed" = 0 ] && [ -n "$OTHER_TMUX" ]; then
    refuse "tmux session(s) besides this job's own: $OTHER_TMUX"
  fi
else
  log "preflight: tmux not installed (no sessions possible)"
fi
if command -v nvidia-smi >/dev/null 2>&1; then
  GPU_BASE=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
  log "preflight: GPU memory in use ${GPU_BASE} MiB (refuses above 500)"
  if [ "$preflight_relaxed" = 0 ] && [ "${GPU_BASE:-0}" -gt 500 ]; then
    refuse "the GPU already holds ${GPU_BASE} MiB (> 500 MiB)"
  fi
else
  GPU_BASE=0
  log "preflight: no nvidia-smi (CPU-only machine; fine for --smoke)"
fi
if [ "$preflight_relaxed" = 0 ]; then
  [ -n "$COMMIT" ] || { log "REFUSING: --commit is required (the clone must be at the reviewed commit)"; RC=1; exit 1; }
  HEAD_COMMIT=$(git -C "$ROOT" rev-parse HEAD)
  [ "$HEAD_COMMIT" = "$COMMIT" ] || refuse "clone is at $HEAD_COMMIT, not --commit $COMMIT"
  DIRTY=$(git -C "$ROOT" status --porcelain -- src scripts | head -5)
  [ -z "$DIRTY" ] || refuse "local changes under src/ or scripts/: $(git -C "$ROOT" status --porcelain -- src scripts | head -3 | paste -sd' ' -)"
else
  log "preflight: clone at $(git -C "$ROOT" rev-parse HEAD 2>/dev/null || echo 'not a git tree') (not checked)"
fi
[ -f "$P1_VIEW" ] || { log "REFUSING: no prefix view at $P1_VIEW (the corpus build writes it; pass --p1-view)"; RC=1; exit 1; }
[ -d "$DEVSETS_ROOT" ] || { log "REFUSING: no devsets tree at $DEVSETS_ROOT (run Q25 builds it; pass --devsets-root)"; RC=1; exit 1; }
if [ -n "$LABEL_CHARS_FILE" ]; then
  [ -f "$LABEL_CHARS_FILE" ] || { log "REFUSING: no --label-chars-file at $LABEL_CHARS_FILE"; RC=1; exit 1; }
fi
if [ "$DECONTAM_INDEX" = "none" ]; then
  log "WARNING: gold UD sentences are NOT decontaminated (--decontam-index none$([ "$SMOKE" = 1 ] && echo ', smoke'))"
else
  [ -f "$DECONTAM_INDEX/index.json" ] || { log "REFUSING: no decontamination index at $DECONTAM_INDEX (gold UD sentences must be checked against the benchmark; pass --decontam-index DIR, or none for an ablation)"; RC=1; exit 1; }
fi
log "preflight ok"

# ---- languages (D26: Phase 2 covers every benchmark language) ------------
# --langs all expands to the devsets tree's languages (benchmark_langs.py,
# the one source); the label phase (and through its plan the data phase)
# runs on the TRAINING languages (code-switching pairs are evaluation-only),
# the train phase selects on the UD-dev languages, and the dev phase
# evaluates every language including the pairs.
BL=("$PY" scripts/student/benchmark_langs.py)
if ! ALL_LANGS=$("${BL[@]}" --what all --devsets-root "$DEVSETS_ROOT"); then
  log "REFUSING: benchmark_langs.py cannot list $DEVSETS_ROOT"; RC=1; exit 1
fi
if [ "$LANGS" = "all" ]; then LANGS="$ALL_LANGS"; fi
if ! TRAIN_LANGS=$("${BL[@]}" --what train --devsets-root "$DEVSETS_ROOT" --langs $LANGS); then
  log "REFUSING: benchmark_langs.py cannot derive the training languages of '$LANGS'"; RC=1; exit 1
fi
if ! DEV_LANGS=$("${BL[@]}" --what uddev --devsets-root "$DEVSETS_ROOT" --langs $LANGS --ud-root "$UD_ROOT"); then
  log "REFUSING: benchmark_langs.py cannot derive the UD-dev languages of '$LANGS' under $UD_ROOT"; RC=1; exit 1
fi
N_ALL=$(printf '%s\n' $LANGS | wc -w | tr -d ' ')
N_TRAIN=$(printf '%s\n' $TRAIN_LANGS | wc -w | tr -d ' ')
N_DEV=$(printf '%s\n' $DEV_LANGS | wc -w | tr -d ' ')
log "languages (D26): $N_ALL benchmark, $N_TRAIN training (pairs excluded), $N_DEV UD-dev selection: $DEV_LANGS"
if [ "$N_TRAIN" = "0" ]; then
  log "REFUSING: no training language in '$LANGS' (only code-switching pairs? they are evaluation-only)"; RC=1; exit 1
fi
if [ "$N_DEV" = "0" ]; then
  log "REFUSING: no training language has a UD v2.13 dev split under $UD_ROOT - the train phase could not select best.pt"; RC=1; exit 1
fi

mark() { [ -f "$WORK/state/phase_$1.done" ]; }
run_phase() {  # run_phase <name> <cmd...>
  local name="$1"; shift
  PHASE_STATUS="$name"
  if mark "$name"; then log "[$name] skip (done)"; return 0; fi
  log "[$name] start"
  local t0=$(date +%s)
  local rc=0
  "$@" || rc=$?
  if [ "$rc" = 0 ]; then
    echo "$(( $(date +%s) - t0 ))" > "$WORK/state/phase_$name.done"
    log "[$name] done in $(( $(date +%s) - t0 ))s"
  else
    log "[$name] FAILED rc=$rc (log: $LOGS/$name.log; resume by re-running)"
  fi
  return "$rc"
}

LABEL_ALLOW_MISSING=()
[ "$SMOKE" = 1 ] && LABEL_ALLOW_MISSING=(--allow-missing)

# ---- 1. label ------------------------------------------------------------
# The GPU labeller needs onnxruntime-gpu with the pip CUDA 12 libraries,
# which live in the desktop's ortgpu venv (the one bench_gpu.sh measured,
# D15), not in .venv (CPU onnxruntime): PHASE1_LABEL_PY overrides; the
# library path is set as in bench_gpu.sh. Lead fix after the 8 Dec smoke.
LABEL_PY="${PHASE1_LABEL_PY:-}"
ORTGPU_DEFAULT="$ROOT/results/distill0/ortgpu_probe/.venv_ortgpu/bin/python"
if [ -z "$LABEL_PY" ]; then
  if [ "$LABEL_ENGINE" = onnxgpu ] && [ -x "$ORTGPU_DEFAULT" ]; then
    LABEL_PY="$ORTGPU_DEFAULT"
  else
    LABEL_PY="$PY"
  fi
fi
LABEL_ENV=()
if [ "$LABEL_ENGINE" = onnxgpu ]; then
  _site=$("$LABEL_PY" -c "import site; print(site.getsitepackages()[0])" 2>/dev/null || true)
  _nv=$(ls -d "$_site"/nvidia/*/lib 2>/dev/null | tr '\n' ':' || true)
  LABEL_ENV=(env "LD_LIBRARY_PATH=${_nv}${LD_LIBRARY_PATH:-}")
  if [ "$DRY_RUN" != 1 ] && ! "${LABEL_ENV[@]}" "$LABEL_PY" -c "import onnxruntime as o, sys; sys.exit(0 if 'CUDAExecutionProvider' in o.get_available_providers() else 1)" 2>/dev/null; then
    log "REFUSING: --label-engine onnxgpu but $LABEL_PY has no CUDAExecutionProvider (set PHASE1_LABEL_PY to the onnxruntime-gpu venv)"
    exit 2
  fi
fi
log "label python: $LABEL_PY ($([ ${#LABEL_ENV[@]} -gt 0 ] && echo 'pip CUDA libs on LD_LIBRARY_PATH' || echo 'default env'))"

label_phase() {
  local lcf=()
  if [ -n "$LABEL_CHARS_FILE" ]; then
    lcf=(--label-chars-file "$LABEL_CHARS_FILE")
  fi
  "${LABEL_ENV[@]}" "$LABEL_PY" scripts/student/phase1_label.py \
    --p1-view "$P1_VIEW" --work "$WORK" \
    --teachers $TEACHERS --langs $TRAIN_LANGS \
    --label-chars "$LABEL_CHARS" "${lcf[@]}" --engine "$LABEL_ENGINE" \
    --ort-batch "$ORT_BATCH_SPEC" --tok-workers "$TOK_WORKERS" \
    --stride "$LABEL_STRIDE" \
    "${LABEL_ALLOW_MISSING[@]}" \
    >> "$LOGS/label.log" 2>&1
}

# ---- 2. data -------------------------------------------------------------
data_phase() {
  "$PY" scripts/student/phase1_data.py --work "$WORK" \
    --teachers $TEACHERS --ud-root "$UD_ROOT" \
    >> "$LOGS/data.log" 2>&1
}

# ---- 3. train ------------------------------------------------------------
train_phase() {
  if [ ! -f "$RUNS_FILE" ]; then
    if [ "$SMOKE" = 1 ]; then
      cat > "$RUNS_FILE" <<EOF
# Phase-1 smoke run (written by --smoke): name size teacher steps batch window lr seed variant
smoke pilot ${TEACHERS%% *} 30 4 2048 1.5e-3 0 res
EOF
      log "[train] smoke: wrote a default runs file $RUNS_FILE"
    else
      log "REFUSING: no runs file (pass --runs-file; lines: name size teacher steps batch window lr seed variant)"
      return 1
    fi
  fi
  local rc=0
  local rname rsize rteacher rsteps rbatch rwindow rlr rseed rvariant rextra
  while read -r rname rsize rteacher rsteps rbatch rwindow rlr rseed rvariant rextra; do
    case "$rname" in ""|\#*) continue ;; esac
    if [ -n "$rextra" ]; then
      log "[train] ignoring malformed runs line: $rname $rsize $rteacher ..." >&2
      continue
    fi
    local marker="$WORK/state/train/$rname.done"
    local export_json="$WORK/runs/$rname/export/student.json"
    if [ -f "$marker" ] && [ -f "$export_json" ]; then
      log "[train] $rname: skip (done)"
      continue
    fi
    local train_steps="${STEPS_OVERRIDE:-$rsteps}"
    local treebank_args=()
    local decontam_args=()
    [ "$DECONTAM_INDEX" = "none" ] || decontam_args=(--decontam-index "$DECONTAM_INDEX")
    local tb
    for tb in "${DEV_TREEBANK_ARGS[@]}"; do treebank_args+=(--dev-treebank "$tb"); done
    log "[train] $rname: size=$rsize teacher=$rteacher steps=$train_steps batch=$rbatch window=$rwindow lr=$rlr seed=$rseed variant=$rvariant"
    {
      echo "== train $rname (teacher $rteacher) $(date -Is)"
      "$PY" scripts/student/train_byte_student.py \
        --size "$rsize" --variant "$rvariant" --name "$rname" \
        --data "$WORK/data/$rteacher.data.json" \
        --device "$DEVICE" --threads "$THREADS" \
        --steps "$train_steps" --batch "$rbatch" --window "$rwindow" \
        --lr "$rlr" --seed "$rseed" \
        --eval-every "$EVAL_EVERY" --save-every "$SAVE_EVERY" \
        --ud-root "$UD_ROOT" \
        --dev-langs $DEV_LANGS \
        "${decontam_args[@]}" \
        --moses-backend "$MOSES_BACKEND" \
        --dev-views $DEV_VIEWS --dev-criterion "$DEV_CRITERION" \
        "${treebank_args[@]}" \
        --out "$WORK/runs"
    } >> "$LOGS/train.log" 2>&1 || { rc=$?; log "[train] $rname FAILED rc=$rc (see $LOGS/train.log)"; return "$rc"; }
    {
      echo "== export $rname $(date -Is)"
      "$PY" scripts/student/export_byte_student.py \
        "$WORK/runs/$rname/best.pt" "$WORK/runs/$rname/export" \
        --threads "$THREADS"
    } >> "$LOGS/train.log" 2>&1 || { rc=$?; log "[train] export $rname FAILED rc=$rc"; return "$rc"; }
    mkdir -p "$WORK/state/train"
    echo "$(date -Is)" > "$marker"
    log "[train] $rname: trained + exported"
  done < "$RUNS_FILE"
  return "$rc"
}

# ---- 4. dev --------------------------------------------------------------
dev_phase() {
  local rc=0
  {
    echo "== candidate recall $(date -Is)"
    "$PY" scripts/student/phase1_candidate_recall.py \
      --devsets-root "$DEVSETS_ROOT" --langs $LANGS \
      --datasets $DATASETS --variants clean "$CORRUPT_VARIANT" \
      --out "$WORK/dev/candidate_recall.json"
  } >> "$LOGS/dev.log" 2>&1 || { rc=$?; log "[dev] candidate recall FAILED rc=$rc"; return "$rc"; }
  local any=0
  for marker in "$WORK"/state/train/*.done; do
    [ -e "$marker" ] || continue
    local name
    name="$(basename "$marker" .done)"
    local export_dir="$WORK/runs/$name/export"
    [ -f "$export_dir/student.json" ] || continue
    any=1
    {
      echo "== dev eval $name $(date -Is)"
      "$PY" scripts/final_eval/run_eval.py \
        --system "bytestudent:$export_dir" \
        --langs $LANGS --datasets $DATASETS \
        --variants clean "$CORRUPT_VARIANT" \
        --split dev --evalsets-root "$DEVSETS_ROOT" \
        --out-root "$WORK/dev/cells" --threads "$THREADS"
    } >> "$LOGS/dev.log" 2>&1 || { rc=$?; log "[dev] $name FAILED rc=$rc (see $LOGS/dev.log)"; return "$rc"; }
    log "[dev] $name evaluated"
  done
  [ "$any" = 1 ] || log "[dev] no exported runs found - only the candidate recall ran"
  return "$rc"
}

# ---- 5. stage ------------------------------------------------------------
stage_phase() {
  "$PY" scripts/student/phase1_stage.py --work "$WORK" \
    >> "$LOGS/stage.log" 2>&1
}

if [ "$DRY_RUN" = 1 ]; then
  dry_lcf=()
  if [ -n "$LABEL_CHARS_FILE" ]; then
    dry_lcf=(--label-chars-file "$LABEL_CHARS_FILE")
  fi
  log "[dry-run] label:"
  "$PY" scripts/student/phase1_label.py --p1-view "$P1_VIEW" \
    --work "$WORK" --teachers $TEACHERS --langs $TRAIN_LANGS \
    --label-chars "$LABEL_CHARS" "${dry_lcf[@]}" --engine "$LABEL_ENGINE" \
    --ort-batch "$ORT_BATCH_SPEC" --stride "$LABEL_STRIDE" --allow-missing --dry-run 2>&1 | tee -a "$DRIVER_LOG" | sed 's/^/  /' || true
  log "[dry-run] data:"
  echo "  $PY scripts/student/phase1_data.py --work $WORK --teachers $TEACHERS --ud-root $UD_ROOT" | tee -a "$DRIVER_LOG"
  log "[dry-run] train + dev (per runs-file line):"
  while read -r name size teacher steps batch window lr seed variant extra; do
    case "$name" in ""|\#*) continue ;; esac
    echo "  $PY scripts/student/train_byte_student.py --size $size --variant $variant --name $name --data $WORK/data/$teacher.data.json --device $DEVICE --threads $THREADS --steps ${STEPS_OVERRIDE:-$steps} --batch $batch --window $window --lr $lr --seed $seed --eval-every $EVAL_EVERY --save-every $SAVE_EVERY --ud-root $UD_ROOT --dev-langs $DEV_LANGS --decontam-index $DECONTAM_INDEX --moses-backend $MOSES_BACKEND --dev-views $DEV_VIEWS --dev-criterion $DEV_CRITERION --out $WORK/runs" | tee -a "$DRIVER_LOG"
    echo "  $PY scripts/student/export_byte_student.py $WORK/runs/$name/best.pt $WORK/runs/$name/export" | tee -a "$DRIVER_LOG"
    echo "  $PY scripts/final_eval/run_eval.py --system bytestudent:$WORK/runs/$name/export --langs $LANGS --datasets $DATASETS --variants clean $CORRUPT_VARIANT --split dev --evalsets-root $DEVSETS_ROOT --out-root $WORK/dev/cells --threads $THREADS" | tee -a "$DRIVER_LOG"
  done < "${RUNS_FILE:-/dev/null}"
  echo "  $PY scripts/student/phase1_candidate_recall.py --devsets-root $DEVSETS_ROOT --langs $LANGS --datasets $DATASETS --variants clean $CORRUPT_VARIANT --out $WORK/dev/candidate_recall.json" | tee -a "$DRIVER_LOG"
  log "[dry-run] stage:"
  echo "  $PY scripts/student/phase1_stage.py --work $WORK" | tee -a "$DRIVER_LOG"
  exit 0
fi

run_phase label label_phase || { RC=$?; exit "$RC"; }
run_phase data data_phase || { RC=$?; exit "$RC"; }
run_phase train train_phase || { RC=$?; exit "$RC"; }
run_phase dev dev_phase || { RC=$?; exit "$RC"; }
run_phase stage stage_phase || { RC=$?; exit "$RC"; }

log "Phase-1 driver complete (stage dir: $WORK/stage/phase1)"
exit 0
