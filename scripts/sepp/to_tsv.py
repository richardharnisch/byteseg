"""Inverse of convert.py: predicted char offsets -> official SEPP-NLG TSVs.

Usage:
  <venv>/python -I to_tsv.py --split-dir data/sepp/en/test \
      --offsets-json pred_offsets.json --out-dir preds/en/test
  <venv>/python -I to_tsv.py --help

Reads text.txt, tokens.json (validity) and docs.json (file names) of the
split and writes one 'token<TAB>0/1' TSV per document, named exactly as the
official files, so the official scorer can be run on --out-dir's parent:

  python evaluate_sepp_nlg_2021_subtask1.py <official zip> <lang> <split> <preds root>

A token is labelled 1 exactly when its token-end offset (start + len) is
in the predicted offsets. Offsets that match no token end are reported as
'unmatched' (they are lost for scoring, exactly as in the word-level task).
Standard library only; run with -I.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sepp_io  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split-dir", required=True, help="converted split dir (text.txt, docs.json, ...)")
    ap.add_argument("--offsets-json", required=True, help="JSON list of predicted char offsets for the split")
    ap.add_argument("--out-dir", required=True, help="directory to write the prediction TSVs into")
    args = ap.parse_args()

    offsets = json.loads(Path(args.offsets_json).read_text(encoding="utf-8"))
    if not isinstance(offsets, list):
        raise SystemExit("offsets JSON must be a list of ints")
    diag = sepp_io.offsets_to_tsv(Path(args.split_dir), offsets, Path(args.out_dir))
    print(json.dumps(diag))
    if diag["n_unmatched_offsets"]:
        print(
            f"WARNING: {diag['n_unmatched_offsets']} predicted offsets did not "
            "coincide with any token end and are ignored by the token labels.",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
