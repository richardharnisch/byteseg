#!/usr/bin/env bash
# final_routed_eval.sh (D45 item 6) - the ONE logged test evaluation of each
# seed of the final routed configuration. Codeserver. Selects nothing.
#
#   bash scripts/final_eval/final_routed_eval.sh <seed>...
#   CHECK_ONLY=1 bash ...   (all refusals, then print the plan; reads no test text)
#
# Refuses unless results/punct/final_config.json is committed, unmodified,
# and for the seed names a routed dir whose routed.json sha256 matches and
# whose dev gate summary (results/punct/gate/...) exists with the recorded
# sha256; and unless the config records the pre-test rule as PASS.
# Then, per seed (system routed:<dir>):
#  1. run_eval on test: 81 languages, ud/opus100/ersatz, clean + corrupted
#     (the sacrene build), two workers over language shards (par_eval.sh);
#     every cell is logged in results/final/TEST_LOG.jsonl
#  2. run_secondary on test (sepp, tweets, sentence pairs), as for the student
#  3. compare.py against fastsat sat-3l-sm s256 fp32 and against the current
#     student of the same seed (both variants); tools_gate.py --split test
#     against every tool, into results/final/compare/.
# Waits for the timing stop file between steps.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
CFG=results/punct/final_config.json
S=/home/richard/.hermes-sat-cascade/cache/scratch
L=results/final/final_routed_eval.log
git ls-files --error-unmatch "$CFG" > /dev/null 2>&1 || { echo "REFUSING: $CFG is not committed"; exit 1; }
git diff --quiet HEAD -- "$CFG" || { echo "REFUSING: $CFG differs from HEAD"; exit 1; }
LANGS=$(PYTHONPATH=src $PY -c "from microsplit import final_eval as fe; print(' '.join(fe.MAIN_TABLE_LANGS))")
SLANGS=$($PY scripts/student/benchmark_langs.py --what all --devsets-root data/sateval/devsets)
pause() { while [ -f $S/STOP_ACCURACY ] || pgrep -f '[c]ache/scratch/paper_timing.sh' >/dev/null; do sleep 60; done; }
mkdir -p results/final/compare/tools
for s in "$@"; do
  read -r NAME RT UX < <($PY - "$CFG" "$s" <<'EOF'
import hashlib, json, sys, os
cfg = json.load(open(sys.argv[1])); s = sys.argv[2]
if cfg.get("pretest_rule") != "PASS":
    sys.exit(f"REFUSING: {sys.argv[1]} records pretest_rule {cfg.get('pretest_rule')!r}, not PASS")
e = cfg["seeds"].get(s) or sys.exit(f"REFUSING: no seed {s} in {sys.argv[1]}")
rj = os.path.join(e["routed"], "routed.json")
got = hashlib.sha256(open(rj, "rb").read()).hexdigest()
if got != e["routed_json_sha256"]:
    sys.exit(f"REFUSING: {rj} sha256 {got} != recorded {e['routed_json_sha256']}")
g = e["gate"]
if hashlib.sha256(open(g, "rb").read()).hexdigest() != e["gate_sha256"]:
    sys.exit(f"REFUSING: gate summary {g} changed since the config was recorded")
doc = json.load(open(rj))
if not (doc.get("selection") or {}).get("file"):
    sys.exit(f"REFUSING: {rj} has no router selection record")
print(cfg["name"], os.path.realpath(e["routed"]), os.path.realpath(e["unpunct_reference"]))
EOF
)
  N=$NAME-s$s
  echo "=== $N routed:$RT checked $(date -u +%FT%TZ) commit $(git rev-parse HEAD)" | tee -a $L
  if [ "${CHECK_ONLY:-0}" = 1 ]; then
    echo "plan: par_eval test clean+corrupted routed:$RT; secondary sepp/tweets/pairs; compare vs fastsat:sat-3l-sm:s256:fp32 and bytestudent:$UX; tools_gate"
    continue
  fi
  NL=$(echo $LANGS | wc -w)
  done_count() { { sort -u results/final/par_eval_routed$s.log.done 2>/dev/null || true; } | grep -c "\"routed:$RT " || true; }
  for attempt in 1 2 3 4 5 6; do
    [ "$(done_count)" -ge "$NL" ] && break
    pause
    bash scripts/final_eval/par_eval.sh test "clean corrupted" 2 routed$s "routed:$RT" >> $L 2>&1
  done
  [ "$(done_count)" -ge "$NL" ] || { echo "=== $N main cells incomplete; stop" >> $L; exit 1; }
  for task in sepp tweets; do
    pause
    HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 nice -n 5 $PY scripts/final_eval/run_secondary.py \
      --system "routed:$RT" --task $task --split test --threads 1 >> $L 2>&1
  done
  for l in $SLANGS; do
    pause
    HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 nice -n 5 $PY scripts/final_eval/run_secondary.py \
      --system "routed:$RT" --task pairs --split test --langs $l --threads 1 >> $L 2>&1
  done
  OMP_NUM_THREADS=1 nice -n 5 $PY scripts/final_eval/compare.py \
    --a "routed:$RT" --b fastsat:sat-3l-sm:s256:fp32 --split test \
    --langs $LANGS --datasets ud opus100 ersatz --variants clean corrupted \
    --margin-clean -0.5 --margin-corrupted -1.0 \
    --out results/final/compare/${N}__vs__sat-3l-sm_fp32.json >> $L 2>&1
  OMP_NUM_THREADS=1 nice -n 5 $PY scripts/final_eval/compare.py \
    --a "routed:$RT" --b "bytestudent:$UX" --split test \
    --langs $LANGS --datasets ud opus100 ersatz --variants clean corrupted \
    --out results/final/compare/${N}__vs__current_student.json >> $L 2>&1
  OMP_NUM_THREADS=1 nice -n 5 $PY scripts/final_eval/tools_gate.py \
    --student "routed:$RT" --tag $N --split test --results-root results/final/test \
    --tools-root results/final/test --langs $LANGS --variants clean corrupted \
    --out-dir results/final/compare/tools >> $L 2>&1
  echo "=== $N done $(date -u +%FT%TZ)" >> $L
done
