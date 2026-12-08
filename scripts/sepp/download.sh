#!/usr/bin/env bash
# Download the SEPP-NLG 2021 official data from SWITCHdrive (WebDAV).
# Public share, no registration needed. Sizes verified 2026-11-24.
# Run from sat-cascade/: bash scripts/sepp/download.sh
set -euo pipefail

RAW=data/sepp/raw
mkdir -p "$RAW"
cd "$RAW"

TOKEN=g3fMhMZU2uo32mf   # public share token, used as WebDAV user name
BASE=https://drive.switch.ch/public.php/webdav

download () {  # $1 = URL-encoded name
  local out
  out=$(python3 -c "import urllib.parse,sys;print(urllib.parse.unquote(sys.argv[1]))" "$1")
  [ -f "$out" ] && { echo "exists: $out"; return; }
  echo "downloading $out ..."
  curl -s --retry 3 --retry-delay 5 -u "$TOKEN:" -o "$out" "$BASE/$1"
}

download "sepp_nlg_2021_data_v5.zip"                                       # 482,242,207 B  all data, all labels
download "evaluate_sepp_nlg_2021_subtask1.py"                              # official scorer (subtask 1)
download "evaluate_sepp_nlg_2021_subtask2.py"                             # official scorer (subtask 2)
download "baseline_bert_sepp_nlg_2021.py"                                 # organizer baselines
download "baseline_spacy_sepp_nlg_2021_subtask1.py"
download "SEPP-NLG%202021%20Evaluation%20results.ods"                     # official results spreadsheet
download "sepp-nlg-2021-classification_reports.zip"                       # official per-system reports

# Not downloaded (superseded by sepp_nlg_2021_data_v5.zip):
#   sepp_nlg_2021_train_dev_data_v5.zip     371,785,792 B  train+dev only
#   sepp_nlg_2021_test_data_unlabeled_v5.zip 106,563,087 B unlabeled test used during the eval phase
#   sepp-nlg-2021-submissions.zip           1,495,150,051 B participant submissions
#   sepp-nlg-2021-system-comparisions.zip   14,896 B

# Record checksums of everything in raw/ (the original `sha256sum .` was a
# directory operand: error + exit 1, which aborted this script under `set -e`
# before the extraction below). The record excludes itself so re-runs are
# stable; failures are reported but do not abort the extraction.
find . -maxdepth 1 -type f ! -name dl_files.sha256 -print0 \
  | xargs -0 -r sha256sum | sed "s#  \./#  #" > dl_files.sha256 || true
echo "checksums recorded in $(pwd)/dl_files.sha256"

# Untrusted archives: extract each into its own new empty directory
# (unzip -o: overwrite without an interactive prompt, so a re-run over a
# partially extracted tree cannot hang waiting for input)
mkdir -p ../extracted/sepp_nlg_2021_data_v5
(cd ../extracted/sepp_nlg_2021_data_v5 && unzip -oq ../../raw/sepp_nlg_2021_data_v5.zip)
mkdir -p ../extracted/sepp-nlg-2021-classification_reports
(cd ../extracted/sepp-nlg-2021-classification_reports && unzip -oq ../../raw/sepp-nlg-2021-classification_reports.zip)
