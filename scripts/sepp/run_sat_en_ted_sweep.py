"""SaT sat-3l-sm on the SEPP-NLG en TED surprise set: one inference pass,
boundary-probability sweep over several thresholds, official scoring each.

Motivation: the task plan fixes 'SaT uses its default threshold'. Naive
`model.split(text)` in wtpsplit 2.2.2 falls back to threshold 0.01 for
stylesless SaT models (a paragraph-era default), which over-segments badly.
The SaT paper's own SEPP evaluation (wtpsplit/evaluation/intrinsic_ted.py)
used 0.025. To make the smoke test informative, we compute boundary
probabilities ONCE per document and evaluate the identical segmentation code
path (`indices_to_sentences(text, np.where(probs > t)[0])`, mirroring
SaT._split) for t in {0.01, 0.025, 0.25, 0.5}, scoring each with the
OFFICIAL scorer.

Same input pipeline as run_sat_en_ted.py: feed text.txt document by
document, map segments to offsets with microsplit.ud_text.segments_to_offsets,
convert to labels via sepp_io.offsets_to_tsv (token end in predicted set).

Usage: .venv/bin/python scripts/sepp/run_sat_en_ted_sweep.py
"""

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import argparse

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--thresholds", nargs="+", type=float,
                default=[0.01, 0.025, 0.25, 0.5])
ap.add_argument("--out-dir", default="results/sepp/sat_en_ted_sweep")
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

import numpy as np  # noqa: E402
import torch  # noqa: E402
torch.set_num_threads(2)

from wtpsplit.utils import indices_to_sentences  # noqa: E402

LANG = "en"
SPLIT = "surprise_test"
MODEL = "sat-3l-sm"
OUT = Path(args.out_dir) if Path(args.out_dir).is_absolute() else ROOT / args.out_dir
OFFICIAL_ZIP = ROOT / "data" / "sepp" / "raw" / "sepp_nlg_2021_data_v5.zip"
REPORT_ROW = re.compile(r"^\s*1\s+([01](?:\.\d+)?)\s+([01](?:\.\d+)?)\s+([01](?:\.\d+)?)\s+\d+\s*$")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    split_dir = ROOT / "data" / "sepp" / LANG / SPLIT

    import importlib.metadata as im
    from wtpsplit import SaT
    t0 = time.perf_counter()
    model = SaT(MODEL)
    t_load = time.perf_counter() - t0

    thrs = {t: set() for t in args.thresholds}
    t0 = time.perf_counter()
    n_docs = 0
    n_seg = {t: 0 for t in args.thresholds}
    n_unmatched = {t: 0 for t in args.thresholds}
    for _name, base, content in sepp_io.iter_docs(split_dir):
        # stride=64 mirrors SaT.split's default (predict_proba alone defaults
        # to stride=256, which produces different probabilities)
        probs = model.predict_proba(content, stride=64, block_size=512,
                                    batch_size=32, pad_last_batch=False,
                                    weighting="uniform",
                                    remove_whitespace_before_inference=False,
                                    outer_batch_size=1000)
        for t in args.thresholds:
            segments = indices_to_sentences(content, np.where(probs > t)[0])
            offs = segments_to_offsets(content, segments)
            n_seg[t] += len(segments)
            for o in offs:
                thrs[t].add(base + o)
        n_docs += 1
    t_infer = time.perf_counter() - t0

    import io as _io
    from zipfile import ZipFile
    with ZipFile(OFFICIAL_ZIP) as zf:
        prefix = f"sepp_nlg_2021_data/{LANG}/{SPLIT}/"
        gt = {}
        for fname in zf.namelist():
            if fname.startswith(prefix) and fname.endswith(".tsv"):
                with _io.TextIOWrapper(zf.open(fname), encoding="utf-8") as f:
                    gt[fname] = [r.split("\t")[1] for r in f.read().strip().split("\n")]

    results = {}
    for t in args.thresholds:
        offs = sorted(thrs[t])
        preds_dir = OUT / ("thr_%g" % t) / "preds" / LANG / SPLIT
        diag = sepp_io.offsets_to_tsv(split_dir, offs, preds_dir)
        (OUT / ("thr_%g" % t) / "pred_offsets.json").write_text(json.dumps(offs), encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, "-I",
             str(Path(__file__).resolve().parent / "official" / "evaluate_sepp_nlg_2021_subtask1.py"),
             str(OFFICIAL_ZIP), LANG, SPLIT, str(OUT / ("thr_%g" % t) / "preds")],
            capture_output=True, text=True, check=True, cwd=str(OFFICIAL_ZIP.parent), timeout=3600,
        )
        (OUT / ("thr_%g" % t) / "official_scorer.txt").write_text(proc.stdout, encoding="utf-8")
        m = None
        for line in proc.stdout.splitlines():
            mm = REPORT_ROW.match(line)
            if mm:
                m = mm
        official = {k: None for k in "prf"}
        if m:
            official = {"p": float(m.group(1)), "r": float(m.group(2)), "f1": float(m.group(3))}
        # exact values from the same aggregated lists
        gt_all, pred_all = [], []
        for fname, gt_labels in gt.items():
            p = (preds_dir / Path(fname).name).read_text(encoding="utf-8").strip().split("\n")
            pred_labels = [r.split("\t")[1] for r in p]
            assert len(gt_labels) == len(pred_labels), fname
            gt_all.extend(gt_labels)
            pred_all.extend(pred_labels)
        exact = sepp_io.f1_positive(gt_all, pred_all)
        results["%g" % t] = {
            "threshold": t,
            "segments": n_seg[t],
            "pred_offsets": len(offs),
            "n_tokens": diag["n_tokens"],
            "n_unmatched_offsets": diag["n_unmatched_offsets"],
            "official_report": official,
            "exact": {k: (round(v, 6) if isinstance(v, float) else v) for k, v in exact.items()},
        }
        print("thr", t, json.dumps(results["%g" % t]), flush=True)

    report = {
        "model": MODEL,
        "wtpsplit": im.version("wtpsplit"),
        "torch_threads": torch.get_num_threads(),
        "docs": n_docs,
        "t_model_load_s": round(t_load, 2),
        "t_one_pass_inference_s": round(t_infer, 2),
        "timed_out_threshold_sweep": sorted(args.thresholds),
        "thresholds": results,
    }
    (OUT / "run.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["thresholds"], indent=2))


if __name__ == "__main__":
    main()
