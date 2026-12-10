#!/usr/bin/env bash
# reproduce.sh - ONE command that reproduces the paper's main table and
# speed table from a RELEASED model directory (the output of
# scripts/release/package_model.py --byte-student-dir), with no access to
# training data or checkpoints.  Q38, BRIEF section 8 ("one command that
# reproduces the main table and the speed table from the released
# checkpoints").
#
#   bash scripts/release/reproduce.sh MODEL_DIR \
#       [--out DIR] [--langs all | en de ...] [--threads-list 1 4] \
#       [--evalsets-root PATH] [--split test|dev] [--skip-speed]
#
# Steps (each one is a committed tool; this script only wires them):
#  1. evaluate the released model on the benchmark (run_eval.py): all 81
#     main-table languages by default, ud/opus100/ersatz, clean and
#     corrupted, into <out>/cells.  The test split evaluates through a
#     per-file symlink alias of --evalsets-root (<out>/evalsets), so the
#     run keeps its OWN test-access log at <out>/TEST_LOG.jsonl and never
#     appends to the repository's one real log results/final/TEST_LOG.jsonl
#     (same files, same sha256 - run_eval refuses --test-log only for the
#     real tree itself).  --split dev reads the devsets tree instead (no
#     test data, no log; the dev split's corrupted build is named
#     "sacrene", like the committed dev cells).
#  2. compare the reproduced cells with the committed cells of the same
#     student (looked up by the packaged model.onnx's sha256 among the
#     committed exports): per-cell F1 difference, cells identical to 4
#     decimals, macro difference - or says so honestly when no committed
#     export matches.
#  3. compare.py against the committed fastsat sat-3l-sm s256 fp32 cells
#     of results/final/<split> (claim margins -0.5 clean / -1.0
#     corrupted) and print the clean and corrupted main-table rows
#     (student, SaT, difference with 95% CI).
#  4. unless --skip-speed: run_timing.py --preset paper --bytestudent at
#     each thread count into <out>/timing, and print the speed-table rows
#     (student chars/s and the speed-up over the committed optimized SaT
#     records of results/speed2/timing_d31 at the same thread counts,
#     with both records' machine fields side by side - the SaT records
#     were measured on the paper's machine).
#  5. write <out>/REPRODUCTION.md with all of the above; exit 0 only if
#     every step ran.
#
# Guards (reproduce_report.py preflight): --out is refused inside
# results/final (a reproduction must not write into the committed results
# tree) and inside the real test tree; --split dev refuses an evalsets
# root inside data/sateval/evalsets.
#
# The evaluation runs single-threaded (OMP_NUM_THREADS=1, run_eval
# --threads 1) for determinism and politeness on a shared machine; the
# timing step (run_timing.py) is the ONLY part that wants an idle machine
# - run it without --skip-speed only then, or expect its own load gate
# to wait.
set -uo pipefail

REPO=$(cd "$(dirname "$0")/../.." && pwd)
PY=${PYTHON:-$REPO/.venv/bin/python}
[ -x "$PY" ] || PY=$(command -v python3)
REPORT=$REPO/scripts/release/reproduce_report.py

usage() {
    sed -n '2,51p' "$0" | sed 's/^# \{0,1\}//'
}

MODEL_DIR=""
OUT=""
LANGS="all"
THREADS_LIST="1 4"
EVALSETS_ROOT=""
SPLIT="test"
SKIP_SPEED=0
# consume every following value that does not start with "-" (run_eval's
# --langs is nargs="+": "reproduce.sh ... --langs en de" must work)
while [ $# -gt 0 ]; do
    case "$1" in
        --out) OUT=$2; shift 2 ;;
        --evalsets-root) EVALSETS_ROOT=$2; shift 2 ;;
        --split) SPLIT=$2; shift 2 ;;
        --skip-speed) SKIP_SPEED=1; shift ;;
        -h|--help) usage; exit 0 ;;
        --langs|--threads-list)
            flag=$1; shift
            vals=""
            while [ $# -gt 0 ] && [ "${1:0:1}" != "-" ]; do
                vals="$vals${vals:+ }$1"
                shift
            done
            if [ -z "$vals" ]; then
                echo "reproduce.sh: $flag needs at least one value" >&2
                exit 2
            fi
            case "$flag" in
                --langs) LANGS=$vals ;;
                --threads-list) THREADS_LIST=$vals ;;
            esac
            ;;
        --*) echo "reproduce.sh: unknown option $1" >&2; exit 2 ;;
        *)  if [ -n "$MODEL_DIR" ]; then
                echo "reproduce.sh: unexpected argument $1" >&2; exit 2
            fi
            MODEL_DIR=$1; shift ;;
    esac
done
if [ -z "$MODEL_DIR" ]; then
    usage >&2
    exit 2
fi

echo "== reproduce.sh: released model $MODEL_DIR (split $SPLIT) =="
# ---- preflight: validation + canonical parameters (no side effects) ----
PREFLIGHT=$("$PY" "$REPORT" preflight \
    --model-dir "$MODEL_DIR" --out "$OUT" --split "$SPLIT" \
    --langs "$LANGS" --evalsets-root "$EVALSETS_ROOT" \
    --threads-list "$THREADS_LIST") || exit 2
eval "$PREFLIGHT"

mkdir -p "$OUT"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
echo "model $MODEL_NAME  sha256 ${MODEL_SHA:0:16}...  threshold from its student.json"
echo "out $OUT  evalsets $EVALSETS  langs $LANGS_ARG  variants $VARIANTS"

# ---- step 1: evaluate the released model -------------------------------
if [ "$SPLIT" = "test" ]; then
    "$PY" "$REPORT" make-alias --root "$EVALSETS" --alias "$ALIAS"
    EVALSETS_ARG=$ALIAS
    LOG_ARGS=(--test-log "$TEST_LOG")
    echo "== step 1: run_eval.py on the benchmark test sets via the alias" \
         "$ALIAS (own test-access log $TEST_LOG) =="
else
    EVALSETS_ARG=$EVALSETS
    LOG_ARGS=()
    echo "== step 1: run_eval.py on the dev split ($EVALSETS; no test data) =="
fi
mkdir -p "$OUT/cells"
"$PY" "$REPO/scripts/final_eval/run_eval.py" \
    --system "bytestudent:$MODEL_DIR" \
    --langs $LANGS_ARG \
    --datasets $DATASETS \
    --variants $VARIANTS \
    --split "$SPLIT" \
    --evalsets-root "$EVALSETS_ARG" \
    --out-root "$OUT/cells" \
    --threads 1 \
    "${LOG_ARGS[@]}" 2>&1 | tee "$OUT/run_eval.log"
EVAL_STATUS=${PIPESTATUS[0]}

# ---- step 3 (comparison needs the reproduced cells): main table -------
echo "== step 3: compare.py against the committed SaT reference $SAT_CELLS_DIR =="
mkdir -p "$OUT/cells" "$OUT/compare"
if [ -d "$SAT_CELLS_DIR" ]; then
    ln -sfn "$SAT_CELLS_DIR" "$OUT/cells/$SAT_REFERENCE"
fi
if [ -e "$OUT/cells/$SAT_REFERENCE" ]; then
    "$PY" "$REPO/scripts/final_eval/compare.py" \
        --a "bytestudent:$MODEL_DIR" \
        --b "$SAT_REFERENCE" \
        --split "$SPLIT" \
        --results-root "$OUT/cells" \
        --langs $LANGS_ARG \
        --datasets $DATASETS \
        --variants $VARIANTS \
        --margin-clean -0.5 \
        --margin-corrupted -1.0 \
        --out "$OUT/compare/student_vs_sat.json" 2>&1 | tee "$OUT/compare.log"
    COMPARE_STATUS=${PIPESTATUS[0]}
else
    echo "reproduce.sh: the committed SaT reference cells $SAT_CELLS_DIR" \
         "do not exist; the main-table comparison cannot run" \
        | tee "$OUT/compare.log"
    COMPARE_STATUS=1
fi
[ "$COMPARE_STATUS" = "0" ] && COMPARE_STATUS=ok || COMPARE_STATUS=failed
[ "$EVAL_STATUS" = "0" ] && EVAL_STATUS=ok || EVAL_STATUS=failed

# ---- step 4: the speed table (idle machine only) ------------------------
if [ "$SKIP_SPEED" = "1" ]; then
    echo "== step 4: speed skipped (--skip-speed) =="
    SPEED_STATUS=skipped
else
    echo "== step 4: run_timing.py --preset paper --bytestudent" \
         "(threads $THREADS_LIST; timing wants an idle machine) =="
    "$PY" "$REPO/scripts/speed2/run_timing.py" \
        --preset paper \
        --bytestudent "$MODEL_DIR" \
        --timing-dir "$OUT/timing" \
        --threads $THREADS_LIST 2>&1 | tee "$OUT/timing.log"
    SPEED_STATUS=${PIPESTATUS[0]}
    [ "$SPEED_STATUS" = "0" ] && SPEED_STATUS=ok || SPEED_STATUS=failed
fi

# ---- steps 2 + 5: the committed-cell comparison and REPRODUCTION.md ----
echo "== steps 2 + 5: committed-cell comparison and REPRODUCTION.md =="
exec "$PY" "$REPORT" report \
    --model-dir "$MODEL_DIR" \
    --out "$OUT" \
    --split "$SPLIT" \
    --langs "$LANGS_ARG" \
    --datasets "$DATASETS" \
    --variants "$VARIANTS" \
    --threads-list "$THREADS_LIST" \
    --evalsets "$EVALSETS" \
    --eval-status "$EVAL_STATUS" \
    --compare-status "$COMPARE_STATUS" \
    --speed-status "$SPEED_STATUS"
