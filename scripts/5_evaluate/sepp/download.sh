#!/usr/bin/env bash
# SEPP-NLG 2021 (subtask 1) data for run_secondary.py --task sepp:
# downloads the official data zip from the organisers' public SWITCHdrive
# share (WebDAV, no registration; sha256 in scripts/0_setup/assets.sha256),
# extracts it into its own directory and converts the dev, test and
# surprise_test splits of en/de/fr/it into data/sepp/<lang>/<split>/
# (convert.py).  The official scorer is committed unchanged in
# scripts/5_evaluate/sepp/official/.  Idempotent.
#
#   bash scripts/5_evaluate/sepp/download.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
PY="$ROOT/.venv/bin/python"

ZIP=data/sepp/raw/sepp_nlg_2021_data_v5.zip
TOKEN=g3fMhMZU2uo32mf   # public share token, used as the WebDAV user name
URL=https://drive.switch.ch/public.php/webdav/sepp_nlg_2021_data_v5.zip
EXTRACTED=data/sepp/extracted/sepp_nlg_2021_data_v5

mkdir -p data/sepp/raw
if [ -f "$ZIP" ]; then
  echo "[skip] $ZIP"
else
  echo "[get] $URL (482 MB)"
  curl -fsS --retry 3 --retry-delay 5 -u "$TOKEN:" -o "$ZIP.part" "$URL"
  mv "$ZIP.part" "$ZIP"
fi
grep " $ZIP\$" scripts/0_setup/assets.sha256 | sha256sum -c -

# untrusted archive: extract into its own new directory
if [ ! -d "$EXTRACTED/sepp_nlg_2021_data" ]; then
  mkdir -p "$EXTRACTED"
  (cd "$EXTRACTED" && unzip -oq "$ROOT/$ZIP")
fi
"$PY" -I scripts/5_evaluate/sepp/convert.py \
  --indir "$EXTRACTED/sepp_nlg_2021_data" --outdir data/sepp \
  --statsdir data/sepp/extracted/stats --splits dev test surprise_test
