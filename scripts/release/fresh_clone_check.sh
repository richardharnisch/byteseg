#!/usr/bin/env bash
# fresh_clone_check.sh - `pip install .` in a fresh
# clone, then the installed `microsplit split` CLI on a packaged model must
# return exactly the offsets the in-tree segmenter returns.
#
#   bash scripts/release/fresh_clone_check.sh MODEL_DIR [REF]
#
# MODEL_DIR  a packaged model (scripts/release/package_model.py output,
#            kept OUTSIDE the repository)
# REF        what to clone (default: origin/main of this repository)
#
# Works in a new directory under ${TMPDIR:-/tmp}; the clone gets its own
# venv with only the package's own dependencies (no research extras), so a
# missing runtime dependency fails here. Prints PASS/FAIL; exit 0 = PASS.
# Needs network access to PyPI for the dependencies (or a pip cache).
set -euo pipefail
MODEL=$(cd "$1" && pwd)
if [ -f "$MODEL/routed.json" ]; then
  echo "model $MODEL is a ROUTED system (routed.json: two byte students behind the punct_density rule); the CLI handles it like a single byte model"
fi
REPO=$(cd "$(dirname "$0")/../.." && pwd)
REF=${2:-origin/main}
W=$(mktemp -d "${TMPDIR:-/tmp}/fresh_clone.XXXXXX")
echo "work dir $W"
URL=$(git -C "$REPO" remote get-url origin)
SHA=$(git -C "$REPO" rev-parse "$REF")
git clone -q "$URL" "$W/clone"
git -C "$W/clone" checkout -q --detach "$SHA"
echo "clone $(git -C "$W/clone" rev-parse HEAD) of $URL"
python3 -m venv "$W/venv"
"$W/venv/bin/pip" install -q --upgrade pip >/dev/null
"$W/venv/bin/pip" install -q "$W/clone"
"$W/venv/bin/pip" show microsplit | sed -n '1,2p'
# multilingual sample (Latin, Cyrillic, CJK, Thai, Arabic, no punctuation)
cat > "$W/sample.txt" <<'EOF'
The meeting ended at 5 p.m. on Friday. Dr. Smith left early. Was it worth it? We think so.
Москва — столица России. Это крупнейший город страны.
今日は晴れです。明日は雨が降るでしょう。
วันนี้อากาศดีมาก พรุ่งนี้ฝนจะตก
ذهبت إلى السوق. اشتريت بعض الفاكهة.
this text has no punctuation at all it just goes on and on we still want sentences here
EOF
cd "$W"   # not inside the clone: the installed package must be used
"$W/venv/bin/microsplit" split --model "$MODEL" --offsets sample.txt > cli.jsonl
"$W/venv/bin/python" -I - "$MODEL" sample.txt cli.jsonl <<'EOF'
import json, sys
import microsplit
model, sample, cli = sys.argv[1:4]
print("installed from", microsplit.__file__)
assert "/venv/" in microsplit.__file__, "not the installed package"
EOF
PYTHONPATH="$REPO/src" "$REPO/.venv/bin/python" - "$MODEL" "$W/sample.txt" "$W/intree.jsonl" <<'EOF'
import json, sys
from microsplit.cli import main
model, sample, out = sys.argv[1:4]
import contextlib, io
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    rc = main(["split", "--model", model, "--offsets", sample])
assert rc in (0, None), rc
open(out, "w", encoding="utf-8").write(buf.getvalue())
EOF
n=$(wc -l < cli.jsonl)
if [ "$n" -gt 0 ] && cmp -s cli.jsonl intree.jsonl; then
  echo "PASS: installed CLI == in-tree segmenter ($n output lines; model $MODEL)"
  head -c 300 cli.jsonl; echo
else
  echo "FAIL: installed CLI output differs from the in-tree segmenter or is empty ($n lines)"
  diff cli.jsonl intree.jsonl | head -20 || true
  exit 1
fi
