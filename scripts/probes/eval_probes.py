#!/usr/bin/env python
"""Evaluate a trained probe head on the pilot's test sets.

Per (encoder, variant, treebank): features from the cache -> probabilities,
predictions at the DEV-TUNED threshold (from the head meta), union paragraph
ends (pilot protocol), counts via metrics2.counts_per_unit in "standard" and
"nonpara" modes, plus average precision (AP) over all non-paragraph
candidates.  Results are re-serialized ONLY from the pilot's test cuts, so
the records pair with the pilot's sat-3l-sm / sat-3l / aug numbers
(same units, same paragraph protocol).

Output: results/probes/eval/<enc>__<variant>.json (resumable per set).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "3")

sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from microsplit import metrics2, probes  # noqa: E402

DATA = ROOT / "data" / "v219"
OUT = ROOT / "results" / "probes"
PILOT = ROOT / "results" / "pilot"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", required=True, choices=list(probes.ENCODERS))
    ap.add_argument("--variant", required=True)
    ap.add_argument("--features-dir", default=None)
    ap.add_argument("--treebanks", default=None,
                    help="comma list to restrict sets (smoke runs)")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    enc, var = args.encoder, args.variant
    fdir = Path(args.features_dir) if args.features_dir else (
        OUT / ("features_smoke" if args.smoke else "features"))
    tag = "__smoke" if args.smoke else ""
    head, meta = probes.load_head(OUT / "heads" / f"{enc}__{var}{tag}.npz")
    thr = meta["threshold"]
    print(f"head {enc}__{var} C={meta['chosen_C']} thr={thr}")

    cuts = json.loads((PILOT / "test_cuts.json").read_text(encoding="utf-8"))
    keys = sorted(k for k in cuts if k.endswith(f"__{var}"))
    if args.treebanks:
        want = set(args.treebanks.split(","))
        keys = [k for k in keys if cuts[k]["treebank"] in want]

    out_path = OUT / "eval" / f"{enc}__{var}{tag}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    records = {}
    if out_path.exists():
        doc = json.loads(out_path.read_text(encoding="utf-8"))
        records = doc["records"]
        print(f"resuming: {len(records)} records")

    for key in keys:
        tb = cuts[key]["treebank"]
        if key in records:
            print(f"skip {key} (done)")
            continue
        cut = cuts[key]["cut"]
        text, gold, para, units = probes.load_set(
            DATA, tb, "test", var, cut)
        cand, X, y, fmeta = probes.load_features(
            fdir / enc / f"{tb}__test__{var}.npz")
        assert fmeta["cut"] == cut and fmeta["chars"] == len(text), \
            "feature cache does not match the pilot cut protocol"
        t0 = time.perf_counter()
        prob = probes.probe_scores(head, X)
        t_score = time.perf_counter() - t0
        pred = probes.threshold_predictions(cand, prob, thr, para)
        rec = {
            "treebank": tb, "variant": var, "cut": cut,
            "chars": len(text), "gold_n": len(gold), "para_n": len(para),
            "units_n": len(units), "pred_n": len(pred),
            "score_wall_s": t_score,
            "ap": probes.average_precision(y, prob),
            "n_cand": len(cand),
            "exact": fmeta.get("exact"), "nonexact_covered":
                fmeta.get("nonexact_covered"),
            "gap_prev": fmeta.get("gap_prev"),
            "gap_first": fmeta.get("gap_first"),
            "head": {"C": meta["chosen_C"], "threshold": thr},
            "cand": [int(c) for c in cand],
            "probs": [round(float(q), 6) for q in prob],
            "counts": probes.per_set_counts(pred, gold, para, units,
                                            metrics2),
        }
        records[key] = rec
        out_path.write_text(
            json.dumps({"meta": {"encoder": enc, "variant": var,
                                 "threshold": thr, "head": meta},
                        "records": records}, indent=1), encoding="utf-8")
        print(f"{key}: nonpara F1 "
              f"{rec['counts']['nonpara']['f1']:.4f} AP {rec['ap']:.4f}",
              flush=True)
    print(f"done: {len(records)} records -> {out_path}")


if __name__ == "__main__":
    main()
