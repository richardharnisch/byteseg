#!/usr/bin/env bash
# p2_setup.sh (D26, 9 Dec): prepare Phase 2 (every benchmark training
# language) on the desktop, beside the running leg-1 driver:
#  1. the all-language prefix view data/corpus/p2_view/p2_view.json, written
#     by the corpus builder's own view tool (extracted from
#     scripts/desktop/build_p1_corpus.sh; only its Phase-1-only language
#     check is relaxed to "a SaT language"), same --chars as Phase 1, so the
#     20 Phase-1 languages get identical entries;
#  2. results/phase2 reuses Phase 1's sat-3l-sm cuts and label units of the
#     20 Phase-1 languages (symlinks; their done markers come along).
# It labels nothing; p2_label.sh does.
set -euo pipefail
cd /home/richard/sat-cascade-src
T=/home/richard/p2_tools; rm -rf "$T"; mkdir -p "$T"
S=scripts/desktop/build_p1_corpus.sh
awk '/^cat > "\$TOOLS\/plan.py" <<.PYEOF.$/{f=1;next} f&&/^PYEOF$/{exit} f' "$S" > "$T/plan.py"
awk '/^cat > "\$TOOLS\/p1_view.py" <<.PYEOF.$/{f=1;next} f&&/^PYEOF$/{exit} f' "$S" > "$T/p1_view.py"
grep -q 'if lang not in plan.P1_LANGS:' "$T/p1_view.py"
sed -i 's/if lang not in plan.P1_LANGS:/if lang not in plan.corpus.SAT_LANGUAGES:/; s/is not a Phase-1 language/is not a SaT language/' "$T/p1_view.py"
grep -q 'plan.corpus.SAT_LANGUAGES' "$T/p1_view.py"
grep -n '^import\|^from' "$T/plan.py" | head -5
PY=.venv/bin/python
TRAIN=$($PY scripts/student/benchmark_langs.py --what train --devsets-root data/sateval/devsets)
echo "training languages: $(echo $TRAIN | wc -w)"
P1=$($PY -c "import json;print(json.load(open('data/corpus/p1_view/p1_view.json'))['requested_chars'])")
PYTHONPATH=src:$T $PY "$T/p1_view.py" --corpus data/corpus/full --out data/corpus/p2_view/p2_view.json --chars "$P1" --langs "$TRAIN"
# the 20 Phase-1 languages: identical view entries?
$PY - <<'EOF'
import json
a=json.load(open('data/corpus/p1_view/p1_view.json'))['languages']
b=json.load(open('data/corpus/p2_view/p2_view.json'))['languages']
diff=[l for l in a if json.dumps(a[l],sort_keys=True)!=json.dumps(b.get(l),sort_keys=True)]
print("p1 languages with a different entry in p2_view:", diff or "none")
short=[(l,e['chars_view']) for l,e in b.items() if e['chars_view']<20_000_000]
print("languages under 20M view chars:", short)
print("total languages in p2_view:", len(b))
EOF
W=results/phase2; mkdir -p "$W/cuts" "$W/state/label/sat-3l-sm" "$W/logs"
for l in $($PY -c "import json;print(' '.join(json.load(open('data/corpus/p1_view/p1_view.json'))['languages']))"); do
  [ -e "$W/cuts/$l" ] || ln -s "../../phase1/cuts/$l" "$W/cuts/$l"
  [ -e "$W/state/label/sat-3l-sm/$l" ] || ln -s "../../../../phase1/state/label/sat-3l-sm/$l" "$W/state/label/sat-3l-sm/$l"
done
ls "$W/cuts" | wc -l; ls "$W/state/label/sat-3l-sm" | wc -l
