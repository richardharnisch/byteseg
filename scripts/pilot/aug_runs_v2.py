#!/usr/bin/env python
"""pilot-aug probability runs for the advisor-review follow-up.

Fast (one MicroSplit pass per text, ~80k chars/s at the pilot's 4 threads;
capped at 3 here). Phases:
- dev: 13 dev splits x 3 conditions (clean, nopunct_all_lower,
  nopunct_all), texts capped per results/pilot/dev_cuts.json ->
  results/pilot/dev_aug_probs.json  (cand char offsets + probabilities,
  one entry per set; resumable by set key; atomic rewrite).
- case: 17 test splits, variant nopunct_all, cut per
  results/pilot/cuts_nopunct_all.json -> results/pilot/aug_case_probs.json
  (cand/probs + per-unit counts at the default threshold 0.5, pilot format).

Timing uses time.perf_counter (predict only).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import lib_v2 as L  # noqa: E402

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "3")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["dev", "case"])
    args = ap.parse_args()

    import torch
    torch.set_num_threads(3)
    from microsplit.model import MicroSplit

    ms = MicroSplit.load(L.ROOT / "results/runs/pilot-aug/best.pt",
                        threshold=L.AUG_DEFAULT)
    print(f"loaded pilot-aug (rf {ms.receptive_field}, "
          f"threads {torch.get_num_threads()})", flush=True)

    if args.phase == "dev":
        cuts = json.loads((L.OUT / "dev_cuts.json").read_text(encoding="utf-8"))
        out_path = L.OUT / "dev_aug_probs.json"
        jobs = sorted(cuts.keys())
    else:
        cuts = json.loads((L.OUT / "cuts_nopunct_all.json").read_text(
            encoding="utf-8"))
        out_path = L.OUT / "aug_case_probs.json"
        jobs = sorted(cuts.keys())

    doc = {"meta": {"system": "pilot-aug",
                    "checkpoint": "results/runs/pilot-aug/best.pt",
                    "threshold_default": L.AUG_DEFAULT},
           "records": {}}
    if out_path.exists():
        doc = json.loads(out_path.read_text(encoding="utf-8"))
        print(f"resuming: {len(doc['records'])} set records present",
              flush=True)

    for key in jobs:
        if key in doc["records"]:
            print(f"skip {key} (done)", flush=True)
            continue
        rec, text, gold, para, units = L.load_split_set(cuts, key)
        t0 = time.perf_counter()
        cand, probs = ms.predict_proba(text, batch_windows=8)
        dt = time.perf_counter() - t0
        entry = {
            "treebank": rec["treebank"], "variant": rec["variant"],
            "cut": rec["cut"], "chars": len(text),
            "gold_n": len(gold), "para_n": len(para),
            "units_n": len(units),
            "wall_s": dt,
            "cand": [int(c) for c in cand],
            "probs": [float(q) for q in probs],
        }
        # per-unit counts at the default threshold 0.5 (both phases; the
        # dev-tuned thresholds are applied later from cand/probs)
        pred = {p for p, q in zip(cand, probs) if q >= L.AUG_DEFAULT}
        entry["counts_default"] = L.counts_record(pred | para, gold, para,
                                                  units)
        doc["records"][key] = entry
        L.atomic_json(out_path, doc)
        print(f"{key}: chars {len(text)} cand {len(cand)} "
              f"nonpara F1@0.5 {entry['counts_default']['nonpara']['f1']:.4f} "
              f"wall {dt:.2f}s", flush=True)

    print(f"done: {len(doc['records'])} records -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
