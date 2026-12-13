#!/usr/bin/env bash
# Step 4: export the students, choose their thresholds on development
# data and build the routed pair.
#
#   bash scripts/4_export/run.sh [--root DIR] [--seeds "0 1 2"]
#       [--student general|both] [--langs "L ..."] [--threads N]
#       [--devsets DIR] [--devsets2 DIR]
#
# Per seed S, with G = p2-hash-t3l-sS (general student) and
# C = p5-cleanonly48k-sS (clean-text student), reading ROOT/runs/*/best.pt:
#  1. export_byte_student.py: G -> ROOT/exports/G (ONNX + student.json,
#     threshold = the best dev threshold recorded in best.pt).
#  2. threshold_sweep.py on --devsets -> ROOT/sweeps/devsets/G.json, then
#     apply_threshold.py (joint rule: the grid threshold maximizing the
#     mean of the clean and sacrene dev macro F1; ties -> higher).  This
#     sets the general student's own threshold in ROOT/exports/G (paper:
#     0.20, 0.15, 0.20 for seeds 0, 1, 2).  --student general stops here.
#  3. threshold_sweep.py of G and of C (exported best.pt -> ROOT/exports/
#     C-best) on --devsets2 -> ROOT/sweeps/devsets2/{G,C-best}.json.
#  4. the routed pair in ROOT/final_models/final-cleanonly48k-sS/:
#     rethreshold_copy.py --rule clean on C-best -> clean-thr (the clean
#     dev macro's argmax; paper: 0.30) and --rule sacrene on G ->
#     unpunct-thr (the sacrene argmax; paper: 0.15); package_model.py of
#     each -> clean-model, unpunct-model; router_select.py over the two
#     devsets2 sweeps -> router_select.json (punctuation-density cutoff and
#     uppercase minimum maximizing the mean of the routed clean and
#     sacrene macros; paper: cutoff 0.013, 0.013, 0.03 for seeds 0, 1, 2,
#     uppercase minimum 0.001); make_routed.py -> routed/.
#     routed/ is what byteseg.load() reads; it holds relative symlinks into
#     clean-model/ and unpunct-model/, so move the seed directory as a whole.
# Finished outputs are kept and their step skipped on a rerun.  Only
# development data is read.
#
# Options (defaults in brackets):
#   --root DIR       output root shared by steps 2-4 [build]
#   --seeds "S ..."  seeds [0 1 2]
#   --student S      general (steps 1-2 only) or both [both]
#   --langs "L ..."  sweep languages [the 81 benchmark languages:
#                    scripts/3_train/benchmark_langs.py --what all]
#   --threads N      ONNX Runtime threads [4]
#   --devsets DIR    dev cells for the general student's own threshold
#                    [data/sateval/devsets]
#   --devsets2 DIR   dev cells for the routed pair's thresholds and router
#                    [data/sateval/devsets2]
#   -h, --help       this text
set -euo pipefail
cd "$(dirname "$0")/../.."

usage() { sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'; }

ROOT=build
SEEDS="0 1 2"
STUDENT=both
LANGS=""
THREADS=4
DEV1=data/sateval/devsets
DEV2=data/sateval/devsets2
PY=.venv/bin/python

while [ $# -gt 0 ]; do
  case $1 in
    --root) ROOT=$2; shift 2 ;;
    --seeds) SEEDS=$2; shift 2 ;;
    --student) STUDENT=$2; shift 2 ;;
    --langs) LANGS=$2; shift 2 ;;
    --threads) THREADS=$2; shift 2 ;;
    --devsets) DEV1=$2; shift 2 ;;
    --devsets2) DEV2=$2; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option $1 (see --help)" >&2; exit 2 ;;
  esac
done
case $STUDENT in general|both) ;; *) echo "--student must be general or both" >&2; exit 2 ;; esac
[ -n "$LANGS" ] || LANGS=$($PY scripts/3_train/benchmark_langs.py --what all)
export OMP_NUM_THREADS=$THREADS

X=$ROOT/exports
SW1=$ROOT/sweeps/devsets
SW2=$ROOT/sweeps/devsets2
mkdir -p "$X" "$SW1" "$SW2" "$ROOT/final_models"

export_run() {  # best.pt out_dir
  [ -f "$1" ] || { echo "missing $1 (run scripts/3_train/run.sh first)" >&2; exit 1; }
  [ -f "$2/student.json" ] && return 0
  $PY scripts/4_export/export_byte_student.py "$1" "$2" --threads "$THREADS"
}
sweep() {  # export evalsets_root out_json
  [ -f "$3" ] && return 0
  # shellcheck disable=SC2086
  $PY scripts/4_export/threshold_sweep.py --export "$1" --langs $LANGS \
    --evalsets-root "$2" --threads "$THREADS" --out "$3"
}
json_get() {  # file python-expression-over-d
  $PY -c "import json,sys; d=json.load(open(sys.argv[1])); print($2)" "$1"
}

for s in $SEEDS; do
  G=p2-hash-t3l-s$s
  C=p5-cleanonly48k-s$s
  echo "== seed $s: general student $G"
  export_run "$ROOT/runs/$G/best.pt" "$X/$G"
  sweep "$X/$G" "$DEV1" "$SW1/$G.json"
  $PY scripts/4_export/apply_threshold.py --export "$X/$G" --sweep "$SW1/$G.json"
  [ "$STUDENT" = both ] || continue

  echo "== seed $s: clean-text student $C"
  export_run "$ROOT/runs/$C/best.pt" "$X/$C-best"
  sweep "$X/$G" "$DEV2" "$SW2/$G.json"
  sweep "$X/$C-best" "$DEV2" "$SW2/$C-best.json"

  M=$ROOT/final_models/final-cleanonly48k-s$s
  echo "== seed $s: routed pair $M"
  if [ -f "$M/routed/routed.json" ]; then
    echo "exists: $M/routed"
  else
    mkdir -p "$M"
    $PY scripts/4_export/rethreshold_copy.py --source "$X/$C-best" \
      --sweep "$SW2/$C-best.json" --rule clean --out "$M/clean-thr"
    $PY scripts/4_export/rethreshold_copy.py --source "$X/$G" \
      --sweep "$SW2/$G.json" --rule sacrene --out "$M/unpunct-thr"
    for kind in clean unpunct; do
      [ -f "$M/$kind-model/config.json" ] || \
        $PY scripts/4_export/package_model.py --byte-student-dir "$M/$kind-thr" \
          --out "$M/$kind-model" > "$M/package_$kind.log"
    done
    TC=$(json_get "$M/clean-thr/student.json" "d['threshold']")
    TU=$(json_get "$M/unpunct-thr/student.json" "d['threshold']")
    SEL=$M/router_select.json
    $PY scripts/4_export/router_select.py --clean-sweep "$SW2/$C-best.json" \
      --unpunct-sweep "$SW2/$G.json" --clean-threshold "$TC" \
      --unpunct-threshold "$TU" --evalsets-root "$DEV2" --out "$SEL"
    CUT=$(json_get "$SEL" "d['best']['cutoff']")
    UMIN=$(json_get "$SEL" "d['best']['upper_min']")
    UARG=(); [ "$UMIN" != None ] && UARG=(--upper-min "$UMIN")
    rm -rf "$M/routed"   # an interrupted build (symlinks only, no routed.json)
    $PY scripts/4_export/make_routed.py --clean "$M/clean-model" \
      --unpunct "$M/unpunct-model" --cutoff "$CUT" "${UARG[@]}" \
      --selection "$SEL" --out "$M/routed"
  fi
  PYTHONPATH=src $PY -c "import byteseg, sys; seg = byteseg.load(sys.argv[1]); print('loads:', sys.argv[1], seg.split('Hello there. How are you?'))" "$M/routed"
done
echo "== done: $ROOT/exports, $ROOT/sweeps, $ROOT/final_models"
