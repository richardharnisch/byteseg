"""Round-trip verification: gold offsets -> TSVs -> official scorer -> F1 1.0.

For every language and split it
  1. loads gold.json of the converted split (sorted char offsets),
  2. writes prediction TSVs via the inverse function (to_tsv/sepp_io),
  3. runs the OFFICIAL evaluation script (verbatim copy) on the official
     data zip against those predictions,
  4. additionally recomputes token labels from the zip directly and
     checks exact equality plus exact F1 (not the scorer's rounded print),
  5. records the official scorer output in the log dir.

Usage:
  <venv>/python -I roundtrip.py --data-root data/sepp \
      --official-zip data/sepp/raw/sepp_nlg_2021_data_v5.zip \
      --log-dir results/sepp/roundtrip [--langs en de fr it]
      [--splits train dev test surprise_test]

Standard library only; run with -I.
"""

import argparse
import io
import json
import subprocess
import sys
import time
from pathlib import Path
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sepp_io  # noqa: E402

SCRIPTS = Path(__file__).resolve().parent


def labels_from_zip(zf, lang, split):
    """GT subtask-1 labels, file selection identical to the official scorer."""
    prefix = str(Path("sepp_nlg_2021_data") / lang / split)
    per_file = {}
    for fname in zf.namelist():
        if fname.startswith(prefix) and fname.endswith(".tsv"):
            with io.TextIOWrapper(zf.open(fname), encoding="utf-8") as f:
                lines = f.read().strip().split("\n")
            per_file[fname] = [row.split("\t")[1] for row in lines]
    return per_file


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--official-zip", required=True)
    ap.add_argument("--log-dir", required=True)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--langs", nargs="+", default=["en", "de", "fr", "it"])
    ap.add_argument("--splits", nargs="+", default=["train", "dev", "test", "surprise_test"])
    args = ap.parse_args()

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    converters_dir = None
    rows = []
    all_ok = True
    for lang in args.langs:
        for split in args.splits:
            split_dir = Path(args.data_root) / lang / split
            gold = sepp_io.load_offsets(split_dir / "gold.json")
            preds_dir = log_dir / "preds" / lang / split
            t0 = time.perf_counter()
            diag = sepp_io.offsets_to_tsv(split_dir, gold, preds_dir)
            t_tsv = time.perf_counter() - t0

            # exact check against the official zip labels
            with ZipFile(args.official_zip) as zf:
                gt = labels_from_zip(zf, lang, split)
            gt_all, pred_all = [], []
            for fname, gt_labels in gt.items():
                pred_file = preds_dir / Path(fname).name
                pred_labels = [
                    row.split("\t")[1]
                    for row in Path(pred_file).read_text(encoding="utf-8").strip().split("\n")
                ]
                assert len(gt_labels) == len(pred_labels), fname
                gt_all.extend(gt_labels)
                pred_all.extend(pred_labels)
            exact = sepp_io.f1_positive(gt_all, pred_all)
            equal = gt_all == pred_all

            # official scorer (verbatim, on the official zip)
            t0 = time.perf_counter()
            proc = subprocess.run(
                [
                    args.python, "-I",
                    str(SCRIPTS / "official" / "evaluate_sepp_nlg_2021_subtask1.py"),
                    str(Path(args.official_zip).resolve()), lang, split,
                    str((log_dir / "preds").resolve()),
                ],
                capture_output=True, text=True, check=True,
                cwd=str(Path(args.official_zip).resolve().parent), timeout=3600,
            )
            t_scorer = time.perf_counter() - t0
            (log_dir / f"official_{lang}_{split}.txt").write_text(
                proc.stdout + "\n=== STDERR ===\n" + proc.stderr, encoding="utf-8"
            )
            # parse the classification-report row for label '1' (the scorer
            # also prints "<i> <fname>" progress lines which must be ignored)
            import re as _re
            _row = _re.compile(r"^\s*1\s+([01](?:\.\d+)?)\s+([01](?:\.\d+)?)\s+([01](?:\.\d+)?)\s+\d+\s*$")
            m = None
            for line in proc.stdout.splitlines():
                mm = _row.match(line)
                if mm:
                    m = mm
            if m is None:
                raise SystemExit(f"no F1 row for label 1 in official scorer output for {lang}/{split}")
            official_f1 = float(m.group(3))
            ok = equal and exact["f1"] == 1.0 and official_f1 == 1.0
            all_ok &= ok
            rows.append((lang, split, diag["n_tokens"], len(gold), exact["f1"],
                         official_f1, equal, t_tsv, t_scorer, ok))
            print(rows[-1], flush=True)

    print()
    print(f"{'lang':4} {'split':14} {'tokens':>10} {'gold':>8} {'exactF1':>8} "
          f"{'officialF1':>11} {'identical':>10} {'ok':>4}")
    summary = []
    for lang, split, ntok, ngold, f1, off, eq, t1, t2, ok in rows:
        print(f"{lang:4} {split:14} {ntok:10} {ngold:8} {f1:8.6f} {off:>11} {str(eq):>10} "
              f"{str(ok):>4}")
        summary.append(
            {"lang": lang, "split": split, "tokens": ntok, "gold_offsets": ngold,
             "exact_f1": f1, "official_scoring_f1": off, "labels_identical": eq,
             "t_tsv_s": round(t1, 2), "t_official_scorer_s": round(t2, 2), "ok": ok}
        )
    (log_dir / "roundtrip_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    raise SystemExit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
