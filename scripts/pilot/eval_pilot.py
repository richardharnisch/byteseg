#!/usr/bin/env python
"""Pilot go/no-go evaluation of one system over 17 test sets x 2 variants.

Usage:
  .venv/bin/python scripts/pilot/eval_pilot.py --system <name> [--sets a,b,..]
                                               [--check-split]

Systems:
- aug        MicroSplit results/runs/pilot-aug/best.pt, threshold 0.5
- micro_cnn  MicroSplit results/micro_cnn.pt (old clean-only), threshold 0.45
- sat-3l-sm  wtpsplit SaT("sat-3l-sm"), default threshold (see below)
- sat-3l     wtpsplit SaT("sat-3l"),  default threshold
- trivial    paragraph breaks only

Protocol (per set, per variant, para layout, test split):
- text truncated per results/pilot/test_cuts.json (first ~150k chars cut at
  a paragraph/sentence boundary); gold/para/units restricted accordingly;
- predictions: system output UNION paragraph-end offsets (hard boundaries for
  every system; the trivial system IS the paragraph breaks);
- counts via microsplit.metrics2.counts_per_unit in "standard" and "nonpara"
  modes (identical units for all systems -> paired bootstrapping works);
- wall time: time.perf_counter around the full prediction call (one pass,
  no warmup; NOT the idle-machine speed protocol - the machine is shared and this
  is a cost record, not a benchmark);
- learned systems additionally dump probabilities for the oracle-threshold
  sweep (results/pilot/probs/<sys>/<treebank>__<variant>.npy for SaT: one
  probability per char position, boundary offset = pos+1, the same convention
  wtpsplit's np.where(probs > t) uses; or cand/probs lists for MicroSplit).

For SaT (wtpsplit 2.2.2, class SaT in wtpsplit/__init__.py): the library
default threshold is model-dependent (SaT._split.get_default_threshold):
0.25 for "sm" models (sat-3l-sm), 0.025 otherwise (sat-3l). split() also
applies split_on_input_newlines=True by default (segments are additionally
split at "\n"). We run predict_proba with split()'s default parameters
(stride=64, block_size=512, batch_size=32) and derive the default-threshold
sentences by replicating split()'s own two steps: indices_to_sentences on
np.where(probs > default_threshold), then the same input-newline split loop.
--check-split asserts that SaT.split(text) (the plain library call) returns
the exact same sentence list, so the recorded metrics equal a split()-based
run on the checked sets.

Output: results/pilot/eval/<system>.json  {"meta": ..., "records": {key: ...}}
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
    os.environ.setdefault(_v, "4")

sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from microsplit import metrics2  # noqa: E402
from microsplit.ud_text import segments_to_offsets  # noqa: E402

DATA = ROOT / "data" / "v219"
OUT = ROOT / "results" / "pilot"
PROBS_DIR = OUT / "probs"
# wtpsplit 2.2.2, class SaT._split.get_default_threshold: "sm" in the model
# name -> 0.25, otherwise 0.025 (style=None path).
SAT_DEFAULT_THRESHOLD = {"sat-3l-sm": 0.25, "sat-3l": 0.025}
SAT_KWARGS = {"stride": 64, "block_size": 512, "batch_size": 32}  # split() defaults


def load_case(cuts: dict, key: str):
    rec = cuts[key]
    tb, var = rec["treebank"], rec["variant"]
    d = DATA / tb / "test" / var
    text = (d / "text.txt").read_text(encoding="utf-8")
    gold = set(json.loads((d / "gold.json").read_text(encoding="utf-8")))
    para = set(json.loads((d / "para.json").read_text(encoding="utf-8")))
    units = json.loads(
        (DATA / tb / "test" / "meta.json").read_text(encoding="utf-8")
    )["units"][var]
    cut = rec["cut"]
    if cut is not None:
        text = text[:cut]
        gold = {g for g in gold if g < cut}
        para = {p for p in para if p < cut}
        units = [u for u in units if u[1] <= cut]
        units += [[u[0], cut] for u in units if u[0] < cut < u[1]]
        units.sort()
    return rec, text, gold, para, units


def counts_record(pred, gold, para, units):
    """standard + nonpara per-unit counts and point F1s."""
    out = {}
    for mode in ("standard", "nonpara"):
        m = metrics2.STANDARD if mode == "standard" else metrics2.NONPARA
        tp, fp, fn = metrics2.counts_per_unit(
            pred, gold, para, units, mode=m)
        out[mode] = {
            "f1": metrics2.f1_from_counts(tp, fp, fn),
            "tp": [int(x) for x in tp],
            "fp": [int(x) for x in fp],
            "fn": [int(x) for x in fn],
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True,
                    choices=["aug", "micro_cnn", "sat-3l-sm", "sat-3l",
                             "trivial"])
    ap.add_argument("--sets", default=None,
                    help="comma-separated treebank__variant keys (subset)")
    ap.add_argument("--check-split", action="store_true",
                    help="SaT only: assert predict_proba(0.01) == split()")
    args = ap.parse_args()

    cuts = json.loads((OUT / "test_cuts.json").read_text(encoding="utf-8"))
    keys = sorted(cuts.keys())
    if args.sets:
        wanted = set(args.sets.split(","))
        unknown = wanted - set(keys)
        assert not unknown, f"unknown set keys: {sorted(unknown)}"
        keys = [k for k in keys if k in wanted]

    sys_dir = OUT / "eval"
    sys_dir.mkdir(parents=True, exist_ok=True)
    out_path = sys_dir / f"{args.system}.json"
    meta: dict = {"system": args.system, "protocol": {}, "truncated_texts": True}
    records: dict = {}
    if out_path.exists():  # resume support
        doc = json.loads(out_path.read_text(encoding="utf-8"))
        records = doc.get("records", doc)
        meta = doc.get("meta", meta)
        print(f"resuming: {len(records)} set records already present")

    system = args.system
    predictor = None

    if system in ("aug", "micro_cnn"):
        import torch
        torch.set_num_threads(4)
        from microsplit.model import MicroSplit
        if system == "aug":
            path, thr = ROOT / "results/runs/pilot-aug/best.pt", 0.5
        else:
            path, thr = ROOT / "results/micro_cnn.pt", 0.45
        ms = MicroSplit.load(path, threshold=thr)
        meta["protocol"] = {"checkpoint": str(path), "threshold": thr,
                            "receptive_field": ms.receptive_field}
        print(f"loaded {path} (rf {ms.receptive_field}, thr {thr})")

        def predictor(text):
            t0 = time.perf_counter()
            cand, probs = ms.predict_proba(text, batch_windows=8)
            dt = time.perf_counter() - t0
            pred = {p for p, q in zip(cand, probs) if q >= thr}
            return pred, dt, {"cand": [int(c) for c in cand],
                              "probs": [float(q) for q in probs]}

    elif system in ("sat-3l-sm", "sat-3l"):
        import torch
        torch.set_num_threads(4)
        from wtpsplit import SaT
        from wtpsplit.utils import indices_to_sentences
        sat = SaT(system)
        sat_default_thr = SAT_DEFAULT_THRESHOLD[system]
        meta["protocol"] = {
            "model": f"segment-any-text/{system}",
            "threshold": sat_default_thr,
            "threshold_source": (
                "wtpsplit 2.2.2 SaT._split.get_default_threshold: "
                "'sm' models 0.25, else 0.025"),
            "predict_proba_kwargs": SAT_KWARGS,
            "split_on_input_newlines": True,
        }
        print(f"loaded SaT {system} (threads {torch.get_num_threads()}, "
              f"default threshold {sat_default_thr})")

        def sat_sentences(text, arr, thr):
            """Replicate SaT.split(text)'s own default path from probs."""
            idx = np.where(arr > thr)[0]
            sents = indices_to_sentences(text, idx)
            # split_on_input_newlines=True step, mirroring SaT._split:
            new_sents = []
            for i, s in enumerate(sents):
                if i < len(sents) - 1 and s.endswith("\n"):
                    s = s[:-1]
                new_sents.extend(s.split("\n"))
            return new_sents

        def predictor(text):
            t0 = time.perf_counter()
            probs = sat.predict_proba(text, **SAT_KWARGS)
            arr = (probs if isinstance(probs, np.ndarray)
                   else np.asarray(list(probs)[0]))
            dt = time.perf_counter() - t0
            sents = sat_sentences(text, arr, sat_default_thr)
            if args.check_split:
                ref = list(sat.split(text))  # plain library defaults
                assert len(ref) == len(sents), (
                    f"segment count differs: split() {len(ref)} vs "
                    f"derived {len(sents)}")
                assert all(a == b for a, b in zip(ref, sents)), \
                    "segment text differs between split() and derived"
                meta["protocol"]["split_consistency_checks"] = \
                    meta["protocol"].get("split_consistency_checks", 0) + 1
            return sents, dt, arr

    else:  # trivial: paragraph breaks only
        def predictor(text):
            return [], 0.0, None

    for key in keys:
        if key in records:
            print(f"skip {key} (done)")
            continue
        rec, text, gold, para, units = load_case(cuts, key)
        prob_is_array = system in ("sat-3l-sm", "sat-3l")
        npy_path = None
        if prob_is_array:
            probs_dir = PROBS_DIR / system
            probs_dir.mkdir(parents=True, exist_ok=True)
            npy_path = probs_dir / f"{key}.npy"

        pred_raw, dt, extra = predictor(text)

        if system in ("sat-3l-sm", "sat-3l"):
            segs = pred_raw
            np.save(npy_path, extra)
            pred = segments_to_offsets(text, segs)
            extra_out = {"probs_file": str(npy_path.relative_to(ROOT)),
                         "n_segments": len(segs)}
        elif system == "trivial":
            pred = set()
            extra_out = {}
        else:
            pred = pred_raw
            extra_out = {"cand": extra["cand"], "probs": extra["probs"]}

        pred = pred | para  # hard boundaries for every system
        rec_out = {
            "treebank": rec["treebank"], "variant": rec["variant"],
            "cut": rec["cut"], "chars": len(text),
            "gold_n": len(gold), "para_n": len(para),
            "units_n": len(units),
            "pred_n": len(pred),
            "wall_s": dt,
            "counts": counts_record(pred, gold, para, units),
            **extra_out,
        }
        records[key] = rec_out
        out_path.write_text(
            json.dumps({"meta": meta, "records": records}, indent=1),
            encoding="utf-8")
        print(f"{key}: chars {len(text)} pred {len(pred)} "
              f"nonpara F1 {rec_out['counts']['nonpara']['f1']:.4f} "
              f"std F1 {rec_out['counts']['standard']['f1']:.4f} "
              f"wall {dt:.1f}s", flush=True)

    print(f"done: {len(records)} set records -> {out_path}")


if __name__ == "__main__":
    main()
