#!/usr/bin/env bash
# punct_gate.sh (D45 item 3, dev only): a candidate routed system against
# the D45 dev rule.
#   1. build_routed.sh NAME (clean model + its devsets2 sweep, the current
#      student of seed S + its devsets2 sweep as the unpunctuated model)
#   2. run_eval routed:<dir> on devsets2, 81 languages, clean + sacrene
#   3. tools_gate against every tool's devsets2 cells (paired bootstrap)
#   4. compare.py routed vs the current student of seed S (its D35
#      threshold, the paper's system) on sacrene, all 81 languages
# usage: punct_gate.sh NAME CLEAN_EXPORT CLEAN_SWEEP SEED [THREADS]
# Writes results/punct/dev/routed:<dir>/..., results/punct/gate/NAME/.
set -euo pipefail
NAME=$1; CX=$2; CS=$3; SEED=$4; TH=${5:-2}
cd "$(dirname "$0")/../.."
PY=${PYTHON:-.venv/bin/python}
UX=results/phase2/exports/p2-hash-t3l-s$SEED
US=results/punct/sweeps/p2-hash-t3l-s$SEED.json
M=${P5_MODELS:-$HOME/sat-cascade-staging/p5_models}/$NAME
LANGS=$(PYTHONPATH=src $PY -c "from microsplit import final_eval as fe; print(' '.join(fe.MAIN_TABLE_LANGS))")
G=results/punct/gate/$NAME; mkdir -p $G
[ -e "$M/routed/routed.json" ] || bash scripts/final_eval/build_routed.sh "$NAME" "$CX" "$CS" "$UX" "$US" > $G/build_routed.log 2>&1
RT=$(readlink -f "$M/routed")
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=$TH $PY scripts/final_eval/run_eval.py --system "routed:$RT" \
  --langs $LANGS --datasets ud opus100 ersatz --variants clean sacrene --split dev \
  --evalsets-root data/sateval/devsets2 --out-root results/punct/dev --threads $TH > $G/run_eval.log 2>&1
$PY scripts/final_eval/tools_gate.py --student "routed:$RT" --tag "$NAME" \
  --results-root results/punct/dev --tools-root results/punct/dev --langs $LANGS \
  --out-dir $G > $G/tools_gate.log 2>&1
$PY scripts/final_eval/compare.py --a "routed:$RT" \
  --b "bytestudent:$(readlink -f $UX)" --results-root results/punct/dev --split dev \
  --langs $LANGS --datasets ud opus100 ersatz --variants clean sacrene \
  --n 10000 --seed 0 --out $G/vs_current_student.json > $G/vs_current_student.log 2>&1
$PY - "$G" "$NAME" <<'EOF'
import json, sys, glob, os
G, name = sys.argv[1], sys.argv[2]
FASTER = ["anyseg", "razdel", "blingfire", "punkt", "xx_sent_ud", "sentencizer",
          "segtok", "syntok", "senter"]   # faster than the student (pareto_clean.json)
gate = json.load(open(f"{G}/{name}__tools_gate.json"))
rows, ok, seen = [], True, set()
for r in gate["rows"]:
    t = r["tool"]
    k = next((k for k in FASTER if f":{k}:" in t or t.split(":")[1] == k), None)
    if k is None:
        continue
    seen.add(k)
    if "clean" not in r:
        rows.append({"tool": t, "error": r.get("error", "")[:200], "pass": False})
        ok = False; continue
    c = r["clean"]
    row = {"tool": t, "n_langs": r["n_langs"], "point": 100 * c["point"],
           "ci_low": 100 * c["ci_low"], "ci_high": 100 * c["ci_high"]}
    row["pass"] = row["point"] >= 1.0 and row["ci_low"] > 0
    ok &= row["pass"]
    rows.append(row)
missing = sorted(set(FASTER) - seen)
if missing:
    ok = False
vs = json.load(open(f"{G}/vs_current_student.json"))
sac = vs["variants"]["sacrene"]; cle = vs["variants"]["clean"]
out = {"name": name, "tools": rows, "missing_tools": missing,
       "vs_current_student": {v: {k: vs["variants"][v][k] for k in
                                  ("macro_a", "macro_b", "point", "ci_low", "ci_high")}
                              for v in ("clean", "sacrene")}}
sac_ok = 100 * sac["point"] >= -0.2
out["tools_rule"] = bool(ok); out["sacrene_rule"] = bool(sac_ok)
json.dump(out, open(f"{G}/summary.json", "w"), indent=1, default=str)
print(f"== {name}: clean vs faster tools (point [95% CI], need >= +1.0 and low > 0)")
for r in rows:
    if "error" in r:
        print(f"  {r['tool']:45s} ERROR {r['error'][:80]}"); continue
    print(f"  {r['tool']:45s} {r['point']:+.2f} [{r['ci_low']:+.2f}, {r['ci_high']:+.2f}] L={r['n_langs']:<3d} {'PASS' if r['pass'] else 'fail'}")
if missing: print(f"  MISSING faster tools: {missing}")
for v, x in (("clean", cle), ("sacrene", sac)):
    print(f"  vs current student {v:8s}: {100*x['macro_a']:.2f} vs {100*x['macro_b']:.2f}, "
          f"{100*x['point']:+.2f} [{100*x['ci_low']:+.2f}, {100*x['ci_high']:+.2f}]")
print(f"  sacrene rule (>= -0.2 vs current student): {'PASS' if sac_ok else 'FAIL'}")
print(f"  tools rule: {'PASS' if ok else 'FAIL'}")
EOF
