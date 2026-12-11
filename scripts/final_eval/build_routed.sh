#!/usr/bin/env bash
# build_routed.sh (D45/D46): a routed system from two byte-student exports
# and their devsets2 threshold sweeps, every choice made on dev:
#   1. per-kind thresholds (D45 item 5): rethreshold_copy --rule clean for
#      the clean model, --rule sacrene for the unpunctuated model (copies;
#      the source exports are not touched)
#   2. package both copies (package_model --byte-student-dir)
#   3. the router (D46): router_select over the two sweeps
#   4. make_routed with the selected cutoff and upper_min
# usage: build_routed.sh NAME CLEAN_EXPORT CLEAN_SWEEP UNPUNCT_EXPORT UNPUNCT_SWEEP
# Writes: $P5_MODELS/NAME/{clean-model,unpunct-model,routed} (default
# P5_MODELS=~/sat-cascade-staging/p5_models, outside the repository: the
# ONNX files are large) and results/punct/routed/NAME.router_select.json.
set -euo pipefail
NAME=$1; CX=$2; CS=$3; UX=$4; US=$5
cd "$(dirname "$0")/../.."
PY=${PYTHON:-.venv/bin/python}
M=${P5_MODELS:-$HOME/sat-cascade-staging/p5_models}/$NAME
[ -e "$M/routed" ] && { echo "exists: $M/routed"; exit 1; }
mkdir -p "$M" results/punct/routed
$PY scripts/final_eval/rethreshold_copy.py --source "$CX" --sweep "$CS" --rule clean --out "$M/clean-thr"
$PY scripts/final_eval/rethreshold_copy.py --source "$UX" --sweep "$US" --rule sacrene --out "$M/unpunct-thr"
$PY scripts/release/package_model.py --byte-student-dir "$M/clean-thr" --out "$M/clean-model" > "$M/package_clean.log"
$PY scripts/release/package_model.py --byte-student-dir "$M/unpunct-thr" --out "$M/unpunct-model" > "$M/package_unpunct.log"
TC=$($PY -c "import json,sys; print(json.load(open(sys.argv[1]))['threshold'])" "$M/clean-thr/student.json")
TU=$($PY -c "import json,sys; print(json.load(open(sys.argv[1]))['threshold'])" "$M/unpunct-thr/student.json")
SEL=results/punct/routed/$NAME.router_select.json
$PY scripts/final_eval/router_select.py --clean-sweep "$CS" --unpunct-sweep "$US" \
  --clean-threshold "$TC" --unpunct-threshold "$TU" \
  --evalsets-root data/sateval/devsets2 --out "$SEL"
read -r CUT UMIN < <($PY -c "import json,sys; b=json.load(open(sys.argv[1]))['best']; print(b['cutoff'], 'none' if b['upper_min'] is None else b['upper_min'])" "$SEL")
UARG=(); [ "$UMIN" != none ] && UARG=(--upper-min "$UMIN")
$PY scripts/release/make_routed.py --clean "$M/clean-model" --unpunct "$M/unpunct-model" \
  --cutoff "$CUT" "${UARG[@]}" --selection "$SEL" --out "$M/routed"
echo "routed: $M/routed (clean thr $TC, unpunct thr $TU, cutoff $CUT, upper_min $UMIN)"
