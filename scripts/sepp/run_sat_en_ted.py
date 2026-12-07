"""Smoke test: wtpsplit SaT("sat-3l-sm") on the SEPP-NLG English TED surprise set.

Protocol:
- 2 threads per process (task rule; other heavy jobs run on this machine).
- feed data/sepp/en/surprise_test/text.txt document by document (one
  document per line; the full file is covered, all 500 documents);
- map predicted segments to char offsets with
  src/microsplit/ud_text.py::segments_to_offsets (strict, whitespace-tolerant;
  offset semantics = position after the segment's last non-whitespace char);
- convert offsets to official TSVs with the inverse function (sepp_io);
- score with the OFFICIAL SEPP-NLG subtask-1 script on the official zip;
- also report the exact F1 computed from the same label lists.

SaT uses its default threshold (project rule). This is a smoke test, not the
final speed benchmark: wall times are single-shot on a possibly loaded
machine.

Usage: .venv/bin/python scripts/sepp/run_sat_en_ted.py
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import argparse

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--threshold", type=float, default=None,
                help="boundary threshold; default = wtpsplit's fallback (0.01 for plain split()). "
                     "The SaT paper's SEPP protocol (wtpsplit/evaluation/intrinsic_ted.py) used 0.025.")
ap.add_argument("--out-dir", default=None,
                help="results dir; default results/sepp/sat_en_ted")
ap.add_argument("--note", default="", help="free-text note recorded in run.json")
args, _ = ap.parse_known_args()

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "2")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from microsplit.ud_text import segments_to_offsets  # noqa: E402
import sepp_io  # noqa: E402

import torch  # noqa: E402
torch.set_num_threads(2)

LANG = "en"
SPLIT = "surprise_test"
MODEL = "sat-3l-sm"
OUT = Path(args.out_dir) if args.out_dir else ROOT / "results" / "sepp" / "sat_en_ted"
THRESHOLD = args.threshold
OFFICIAL_ZIP = ROOT / "data" / "sepp" / "raw" / "sepp_nlg_2021_data_v5.zip"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    split_dir = ROOT / "data" / "sepp" / LANG / SPLIT

    import wtpsplit
    t0 = time.perf_counter()
    from wtpsplit import SaT
    model = SaT(MODEL)
    t_load = time.perf_counter() - t0
    src = wtpsplit.__name__
    import importlib.metadata as im
    ver = im.version("wtpsplit")

    t0 = time.perf_counter()
    # inference, document by document (streaming; offsets are global)
    pred_offsets = set()
    n_docs = 0
    n_segments = 0
    for _name, base, content in sepp_io.iter_docs(split_dir):
        segments = list(model.split(content, threshold=THRESHOLD) if THRESHOLD is not None else model.split(content))
        offs = segments_to_offsets(content, segments)
        n_segments += len(segments)
        n_docs += 1
        for o in offs:
            pred_offsets.add(base + o)
    t_infer = time.perf_counter() - t0
    pred_offsets = sorted(pred_offsets)

    (OUT / "pred_offsets.json").write_text(json.dumps(pred_offsets), encoding="utf-8")

    diag = sepp_io.offsets_to_tsv(split_dir, pred_offsets, OUT / "preds" / LANG / SPLIT)
    print("tsv diag:", json.dumps(diag))

    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-I", str(ROOT / "scripts" / "sepp" / "official" / "evaluate_sepp_nlg_2021_subtask1.py"),
         str(OFFICIAL_ZIP), LANG, SPLIT, str(OUT / "preds")],
        capture_output=True, text=True, check=True, cwd=str(OFFICIAL_ZIP.parent),
    )
    t_score = time.perf_counter() - t0
    (OUT / "official_scorer.txt").write_text(proc.stdout, encoding="utf-8")
    import re as _re
    _row = _re.compile(r"^\s*1\s+([01](?:\.\d+)?)\s+([01](?:\.\d+)?)\s+([01](?:\.\d+)?)\s+\d+\s*$")
    m = None
    for line in proc.stdout.splitlines():
        mm = _row.match(line)
        if mm:
            m = mm
    if m is None:
        raise SystemExit("no classification-report row for label 1 in scorer output (see official_scorer.txt)")
    official_f1 = float(m.group(3))

    # exact F1 from the same label lists the scorer aggregated
    from zipfile import ZipFile
    import io as _io
    with ZipFile(OFFICIAL_ZIP) as zf:
        prefix = f"sepp_nlg_2021_data/{LANG}/{SPLIT}/"
        gt, pred = [], []
        for fname in zf.namelist():
            if fname.startswith(prefix) and fname.endswith(".tsv"):
                with _io.TextIOWrapper(zf.open(fname), encoding="utf-8") as f:
                    gt.extend(r.split("\t")[1] for r in f.read().strip().split("\n"))
                p = (OUT / "preds" / LANG / SPLIT / Path(fname).name).read_text(encoding="utf-8")
                pred.extend(r.split("\t")[1] for r in p.strip().split("\n"))
    exact = sepp_io.f1_positive(gt, pred)

    report = {
        "model": MODEL, "wtpsplit": ver,
        "torch_threads": torch.get_num_threads(),
        "threshold": THRESHOLD,
        "note": args.note,
        "docs": n_docs, "segments": n_segments,
        "gold_offsets": len(json.loads((split_dir / "gold.json").read_text())),
        "pred_offsets": len(pred_offsets),
        "t_model_load_s": round(t_load, 2),
        "t_inference_s": round(t_infer, 2),
        "t_official_scorer_s": round(t_score, 2),
        "official_f1": official_f1,
        "exact": {k: (round(v, 6) if isinstance(v, float) else v) for k, v in exact.items()},
    }
    (OUT / "run.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
