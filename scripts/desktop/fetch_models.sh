#!/usr/bin/env bash
# Pin-verified Hugging Face models for G0c on the desktop, into the
# desktop's own default HF cache (~/.cache/huggingface).
#
# Mirrors scripts/setup/fetch_assets.sh's 'hf' section for exactly the
# models gate G0c reads (nothing else): the student sat-1l-sm and the
# teacher sat-3l-sm, plus the xlm-roberta-base tokenizer files that
# wtpsplit's extract pipeline loads by name. Revisions are parsed from
# fetch_assets.sh itself (single source of truth). As in fetch_assets.sh,
# refs/main is written only while the Hub's main equals the pin, so
# HF_HUB_OFFLINE=1 loads that resolve 'main' work.
#
# Usage (on the desktop, in the clone):
#   bash scripts/desktop/fetch_models.sh
# Idempotent; prints sha256 of every snapshot file for cross-machine
# comparison (results/desktop_g0c/model_sha256.txt).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
PY=.venv/bin/python
OUT=results/desktop_g0c
pin () {  # pin <repo id as in fetch_assets.sh>
  awk -v m="$1" '$1 == "hf_snapshot" && $2 == m {print $3; exit}' \
    scripts/setup/fetch_assets.sh
}

SAT1LSM=$(pin segment-any-text/sat-1l-sm)
SAT3LSM=$(pin segment-any-text/sat-3l-sm)
XLMR=$(pin facebookAI/xlm-roberta-base)
echo "pins: sat-1l-sm ${SAT1LSM:0:12}  sat-3l-sm ${SAT3LSM:0:12}  xlm-roberta-base ${XLMR:0:12}"
[ -n "$SAT1LSM" ] && [ -n "$SAT3LSM" ] && [ -n "$XLMR" ] \
  || { echo "could not parse pins from scripts/setup/fetch_assets.sh" >&2; exit 1; }

mkdir -p "$OUT"
"$PY" - "$SAT1LSM" "$SAT3LSM" "$XLMR" <<'EOF' | tee "$OUT/fetch_models.log"
import os
import sys
import hashlib
from huggingface_hub import HfApi, snapshot_download
from huggingface_hub import constants

sat1lsm, sat3lsm, xlmr = sys.argv[1:4]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def refs_main(repo, pinned):
    """fetch_assets.sh hf_refs_main: write refs/main only while the Hub's
    main IS the pin; otherwise warn and write nothing."""
    ref_path = os.path.join(
        constants.HF_HUB_CACHE, "models--" + repo.replace("/", "--"),
        "refs", "main")
    main_sha = HfApi().model_info(repo_id=repo, revision="main").sha
    if main_sha != pinned:
        print(f"[hf-refs] WARNING {repo}: Hub main is {main_sha} but the "
              f"pinned snapshot is {pinned}; refs/main NOT written")
        return
    if os.path.exists(ref_path) and open(ref_path).read() == pinned:
        print(f"[hf-refs] {repo}: refs/main already -> {pinned}")
        return
    os.makedirs(os.path.dirname(ref_path), exist_ok=True)
    with open(ref_path, "w") as f:
        f.write(pinned)
    print(f"[hf-refs] {repo}: refs/main -> {pinned}")


for repo, rev, patterns in (
        ("segment-any-text/sat-1l-sm", sat1lsm, None),
        ("segment-any-text/sat-3l-sm", sat3lsm, None),
        ("facebookAI/xlm-roberta-base", xlmr,
         ["config.json", "sentencepiece.bpe.model", "tokenizer_config.json",
          "tokenizer.json"])):
    print(f"[hf] {repo}@{rev[:12]}")
    path = snapshot_download(repo_id=repo, revision=rev,
                             allow_patterns=patterns)
    for f in sorted(os.listdir(path)):
        p = os.path.join(path, f)
        if os.path.isfile(p):
            print(f"[sha256] {sha256(p)}  {repo}/{f}")
    refs_main(repo, rev)
EOF

grep "\[sha256\]" "$OUT/fetch_models.log" | awk '{print $2, $3}' \
  > "$OUT/model_sha256.txt"
echo "wrote $OUT/model_sha256.txt"
