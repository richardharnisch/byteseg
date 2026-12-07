"""Score already-written SEPP prediction TSVs with the OFFICIAL scorer.

Use case: a model run (e.g. deepmultilingualpunctuation) finished and wrote
predictions, but the scorer step must run in the main .venv (it needs
scikit-learn, which dedicated envs may lack). This script:
  - runs the official evaluate_sepp_nlg_2021_subtask1.py (verbatim copy)
    against the official zip,
  - extracts the official classification-report row for label '1'
    (the per-file progress lines are ignored),
  - recomputes exact P/R/F1 from the same aggregated label lists,
  - appends/creates a run.json summary.

Usage:
  .venv/bin/python -I scripts/sepp/score_saved_preds.py \
      --preds-root results/sepp/fullpunct_en_ted/preds \
      --run-json results/sepp/fullpunct_en_ted/run.json \
      --extra '{"model_load_s": "..."}'   # optional, merged into run.json
      en surprise_test [en surprise_test ...]
"""

import argparse
import io
import json
import re
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sepp_io  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OFFICIAL_ZIP = ROOT / "data" / "sepp" / "raw" / "sepp_nlg_2021_data_v5.zip"
REPORT_ROW = re.compile(r"^\s*1\s+([01](?:\.\d+)?)\s+([01](?:\.\d+)?)\s+([01](?:\.\d+)?)\s+\d+\s*$")


def gt_labels_from_zip(zf, lang, split):
    prefix = f"sepp_nlg_2021_data/{lang}/{split}/"
    out = {}
    for fname in zf.namelist():
        if fname.startswith(prefix) and fname.endswith(".tsv"):
            with io.TextIOWrapper(zf.open(fname), encoding="utf-8") as f:
                out[fname] = [r.split("\t")[1] for r in f.read().strip().split("\n")]
    return out


def score(lang, split, preds_root):
    preds_dir = Path(preds_root) / lang / split
    out = subprocess.run(
        [sys.executable, "-I",
         str(Path(__file__).resolve().parent / "official" / "evaluate_sepp_nlg_2021_subtask1.py"),
         str(OFFICIAL_ZIP), lang, split, str(Path(preds_root).resolve())],
        capture_output=True, text=True, check=True, cwd=str(OFFICIAL_ZIP.parent), timeout=3600,
    )
    m = None
    for line in out.stdout.splitlines():
        mm = REPORT_ROW.match(line)
        if mm:
            m = mm
    if m is None:
        raise SystemExit(f"no classification-report row for label 1 in scorer output:\n{out.stdout[-2000:]}")
    official = {
        "precision": float(m.group(1)),
        "recall": float(m.group(2)),
        "f1": float(m.group(3)),
    }
    with ZipFile(OFFICIAL_ZIP) as zf:
        gt = gt_labels_from_zip(zf, lang, split)
    gt_all, pred_all = [], []
    for fname, gt_labels in gt.items():
        p = (preds_dir / Path(fname).name).read_text(encoding="utf-8").strip().split("\n")
        pred_labels = [r.split("\t")[1] for r in p]
        assert len(gt_labels) == len(pred_labels), fname
        gt_all.extend(gt_labels)
        pred_all.extend(pred_labels)
    exact = sepp_io.f1_positive(gt_all, pred_all)
    return {"official_report": official, "exact": exact, "official_stdout_tail": "\n".join(out.stdout.splitlines()[-15:])}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preds-root", required=True)
    ap.add_argument("--run-json", required=True, help="run.json to update (created if missing)")
    ap.add_argument("--extra", default="{}", help="JSON dict merged into the run.json")
    ap.add_argument("sets", nargs="+", help="pairs: <lang> <split> ...")
    args = ap.parse_args()
    if len(args.sets) % 2:
        raise SystemExit("sets must be <lang> <split> pairs")
    results = {}
    run_json = Path(args.run_json)
    if run_json.exists():
        results = json.loads(run_json.read_text(encoding="utf-8"))
    pairs = [(args.sets[i], args.sets[i + 1]) for i in range(0, len(args.sets), 2)]
    for lang, split in pairs:
        r = score(lang, split, args.preds_root)
        print(f"{lang}/{split}: official report row {r['official_report']} exact {r['exact']['f1']:.6f}")
        results.setdefault("official_scoring", {})[f"{lang}/{split}"] = r
    if args.extra.strip():
        results.update(json.loads(args.extra))
    run_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"wrote {run_json}")


if __name__ == "__main__":
    main()
