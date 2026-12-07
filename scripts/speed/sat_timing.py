#!/usr/bin/env python
"""Measurement 1 (speed half): SaT end-to-end throughput (chars/s).

One process per (model, backend, stride, batch, threads, text set).
End-to-end = string in -> list of sentences out (list(SaT.split(...))).

Protocol: load gate before every run; 1 warm-up + 3 repetitions of the
FULL text set; time.perf_counter; per-slice times; median + min/max; wall
-vs-perf watch with rep redo on laptop suspend.

Text sets:
  time2   : English-EWT__clean + Korean-Kaist__clean (the fixed timing
            text: full ~20k benchmark cuts; brackets the tok/char range)
  sub12   : Russian-SynTagRus__clean only (sat-12l-sm at 1 thread; the
            3-slice text was too slow, task-sanctioned smaller subset)
  bench20 : all 20 benchmark slices (~399k chars; cross-check that
            chars/s on time2 extrapolates to the benchmark mix)

Output: results/speed/time/<model>__<backend>__s<stride>b<batch>__t<threads>__<textset>.json
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_speed as cs  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--backend", choices=["onnx", "torch"], default="onnx")
    ap.add_argument("--stride", type=int, default=64)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--threads", type=int, required=True)
    ap.add_argument("--text-set", choices=["time2", "sub12", "bench20"],
                    default="time2")
    ap.add_argument("--reps", type=int, default=3)
    args = ap.parse_args()

    cs.set_thread_env(args.threads)
    import numpy as np  # noqa: F401

    bench = cs.load_bench_text()
    keys = {"time2": bench["time_text"],
            "sub12": bench["sub12_text"],
            "bench20": sorted(bench["records"].keys())}[args.text_set]
    slices = [(k, cs.read_slice(k)) for k in keys]
    n_chars = sum(len(t) for _, t in slices)

    thr = cs.default_threshold(args.model)
    sat_kwargs = dict(stride=args.stride, block_size=512,
                      batch_size=args.batch)

    t_load0 = time.perf_counter()
    backend_info: dict = {}
    if args.backend == "onnx":
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = args.threads
        so.inter_op_num_threads = 1
        from wtpsplit import SaT

        sat = SaT(args.model, ort_providers=["CPUExecutionProvider"],
                  ort_kwargs={"sess_options": so})
        sess = sat.model.ort_session
        eff = sess.get_session_options().intra_op_num_threads
        assert eff == args.threads, "ONNX threads did not take effect"
        backend_info = {"onnx": {
            "intra_op_num_threads_effective": eff,
            "inter_op_num_threads": (
                sess.get_session_options().inter_op_num_threads),
            "providers": sess.get_providers()}}
    else:
        import torch

        torch.set_num_threads(args.threads)
        from wtpsplit import SaT

        sat = SaT(args.model)
        assert torch.get_num_threads() == args.threads
        backend_info = {"torch": {"get_num_threads": args.threads}}
    load_s = time.perf_counter() - t_load0

    def one_pass():
        per_slice = []
        for k, text in slices:
            t0 = time.perf_counter()
            segs = list(sat.split(text, **sat_kwargs))
            per_slice.append({"key": k, "perf_s": time.perf_counter() - t0,
                              "n_sentences": len(segs),
                              "chars": len(text)})
        total = sum(p["perf_s"] for p in per_slice)
        one_pass.last_per_slice = per_slice  # stashed for the report
        return total

    # warm-up (gated, activity-logged)
    cs.gate(f"warmup {args.model} s{args.stride}b{args.batch} "
            f"t{args.threads}", args.threads)
    tw0 = time.time()
    tp0 = time.perf_counter()
    one_pass()
    cs.append_activity(tw0, time.time(), args.threads)
    warm_perf = time.perf_counter() - tp0

    res = cs.timed_reps(
        one_pass, reps=args.reps,
        label=f"{args.model} {args.backend} s{args.stride}b{args.batch} "
              f"t{args.threads} {args.text_set}",
        nthreads=args.threads, gate_each_rep=True)

    per_slice = one_pass.last_per_slice  # from the final timed rep

    med = res["median_perf_s"]
    doc = {
        "model": args.model, "backend": args.backend,
        "sat_split_kwargs": sat_kwargs, "threshold": thr,
        "threads": args.threads, "text_set": args.text_set,
        "slices": keys, "chars": n_chars,
        "backend_info": backend_info,
        "machine": cs.machine_info(),
        "model_load_s": load_s,
        "warmup_perf_s": warm_perf,
        "reps_perf_s": [r["perf_s"] for r in res["reps"]],
        "reps_wall_s": [r["wall_s"] for r in res["reps"]],
        "rep_gaps_wall_minus_perf_s": [r["gap_s"] for r in res["reps"]],
        "suspends": res.get("suspends", []),
        "gates": res.get("gates", []),
        "median_perf_s": med,
        "min_perf_s": res["min_perf_s"],
        "max_perf_s": res["max_perf_s"],
        "chars_per_s_median": n_chars / med,
        "chars_per_s_min": n_chars / res["max_perf_s"],
        "chars_per_s_max": n_chars / res["min_perf_s"],
        "per_slice_info_pass": per_slice,
    }
    name = (f"{args.model}__{args.backend}__s{args.stride}b{args.batch}"
            f"__t{args.threads}__{args.text_set}.json")
    cs.dump_json(cs.OUT / "time" / name, doc)
    print(f"{name}: {n_chars} chars, median {med:.2f}s, "
          f"{n_chars / med:,.0f} chars/s "
          f"(min {n_chars / res['max_perf_s']:,.0f} / "
          f"max {n_chars / res['min_perf_s']:,.0f}), "
          f"model load {load_s:.1f}s")


if __name__ == "__main__":
    main()
