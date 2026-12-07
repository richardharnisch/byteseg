#!/usr/bin/env python
"""SaT ONNX probability runs for the advisor-review follow-up.

Per model (sat-3l-sm / sat-3l) computes per-char probability arrays with
SaT(model, ort_providers=["CPUExecutionProvider"]) - ONNX runs, identical
results to the PyTorch backend per results/baselines/AUDIT.md - over:
- dev phase: 13 dev splits x 3 conditions (clean, nopunct_all_lower,
  nopunct_all), each text capped per results/pilot/dev_cuts.json (60k cap);
- case phase: 17 test splits, variant nopunct_all, cut per
  results/pilot/cuts_nopunct_all.json (pilot 150k rule).
Files (resumable; the laptop may suspend mid-run - each set is saved
atomically and existing files are skipped on restart):
- results/pilot/probs_onnx/<model>/<key>.npy       one per set
- results/pilot/probs_onnx/<model>/timing.json     per-set perf_counter wall
- results/pilot/probs_onnx/<model>/meta.json       protocol record

Threads capped at 3 (env vars + ORT session options + torch); run the
process under `nice -n 5` (see command in THRESHOLDS_CASE.md). Timing uses
time.perf_counter. SaT parameters = SaT.split() defaults
(stride=64, block_size=512, batch_size=32) as in the pilot.
"""
from __future__ import annotations

import argparse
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
os.environ.setdefault("HF_HUB_OFFLINE", "1")


def patch_ort(threads: int) -> None:
    """Cap ONNX Runtime thread pools at `threads` (3 per the advisor rule).

    wtpsplit builds its InferenceSession without SessionOptions, so we
    inject them by patching ort.InferenceSession before SaT() is built.
    """
    import onnxruntime as ort
    orig = ort.InferenceSession

    def _session(path_or_bytes, sess_options=None, providers=None, **kwargs):
        so = sess_options if sess_options is not None else ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        return orig(path_or_bytes, sess_options=so, providers=providers,
                    **kwargs)

    ort.InferenceSession = _session


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["sat-3l-sm", "sat-3l"])
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--sets", default=None,
                    help="comma-separated subset of set keys to (re)run")
    args = ap.parse_args()

    patch_ort(args.threads)
    import torch
    torch.set_num_threads(args.threads)
    import numpy as np
    from wtpsplit import SaT

    outdir = L.OUT / "probs_onnx" / args.model
    outdir.mkdir(parents=True, exist_ok=True)

    dev_cuts = __import__("json").loads(
        (L.OUT / "dev_cuts.json").read_text(encoding="utf-8"))
    case_cuts = __import__("json").loads(
        (L.OUT / "cuts_nopunct_all.json").read_text(encoding="utf-8"))

    jobs = [(k, dev_cuts) for k in sorted(dev_cuts)]
    jobs += [(k, case_cuts) for k in sorted(case_cuts)]
    if args.sets:
        wanted = set(args.sets.split(","))
        jobs = [(k, c) for k, c in jobs if k in wanted]

    timing_path = outdir / "timing.json"
    timing = {}
    if timing_path.exists():
        timing = __import__("json").loads(
            timing_path.read_text(encoding="utf-8")).get("per_set", {})

    # model load (not timed as inference; recorded once)
    t0 = time.perf_counter()
    sat = SaT(args.model, ort_providers=["CPUExecutionProvider"])
    load_s = time.perf_counter() - t0
    L.atomic_json(outdir / "meta.json", {
        "model": f"segment-any-text/{args.model}",
        "backend": "onnxruntime CPUExecutionProvider (model_optimized.onnx)",
        "predict_proba_kwargs": L.SAT_KWARGS,
        "default_threshold": L.SAT_DEFAULT[args.model],
        "threads": args.threads,
        "hf_hub_offline": True,
        "model_load_s": load_s,
    })
    print(f"loaded {args.model} ONNX in {load_s:.1f}s "
          f"(threads {args.threads})", flush=True)

    for key, cuts in jobs:
        path = outdir / f"{key}.npy"
        if path.exists():
            print(f"skip {key} (npy exists)", flush=True)
            continue
        rec, text, gold, para, units = L.load_split_set(cuts, key)
        t0 = time.perf_counter()
        probs = sat.predict_proba(text, **L.SAT_KWARGS)
        t_pred = time.perf_counter() - t0
        arr = (probs if isinstance(probs, np.ndarray)
               else np.asarray(list(probs)[0]))
        assert len(arr) == len(text), (key, len(arr), len(text))
        t0 = time.perf_counter()
        L.atomic_npy(path, arr.astype(np.float32))
        t_save = time.perf_counter() - t0
        timing[key] = {"chars": len(text), "predict_s": t_pred,
                       "save_s": t_save,
                       "ts": time.strftime("%Y-%m-%d %H:%M:%S")}
        L.atomic_json(timing_path, {"per_set": timing})
        print(f"{key}: chars {len(text)} predict {t_pred:.1f}s "
              f"save {t_save:.2f}s", flush=True)

    print(f"done: {len(timing)} sets timed, {len(jobs)} jobs listed", flush=True)


if __name__ == "__main__":
    main()
