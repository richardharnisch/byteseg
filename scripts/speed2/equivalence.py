#!/usr/bin/env python
"""Equivalence evidence: FastSat vs wtpsplit SaT on all 20 benchmark slices.

For sat-1l-sm and sat-3l-sm at strides 64 and 256 (block 512, batch 32,
default thresholds, ONNX CPU backend, 2 threads):

- probabilities: FastSat.predict_proba vs SaT.predict_proba, max absolute
  difference over all characters (wtpsplit's fp16-accumulation rounding is
  the dominant term; tolerance 1e-3). NaN positions (wtpsplit's 0/0 in
  overlap gaps, stride > block only) are counted and checked to produce no
  boundary in either pipeline;
- boundary sets: FastSat.boundary_offsets vs the literal wtpsplit assembly
  (predict_proba -> indices_to_sentences -> split_on_input_newlines ->
  segments_to_offsets), each UNION the benchmark paragraph
  ends, as in the F1 protocol (scripts/speed/sat_accuracy.py). Exact set
  equality is required (the tolerance clause allows >= 99.9% agreement
  with an explanation; equality is what we measure);
- spot check: for two slices per (model, stride), the reference is also
  computed through SaT.split() itself, pinning the assembly replica.

This is NOT a timing script (the machine is shared, timings invalid);
wall times recorded per slice are single-pass diagnostics only.

Output: results/speed2/equivalence.json
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common2 as c2  # noqa: E402

c2.ensure_src()

import numpy as np  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+",
                    default=["sat-1l-sm", "sat-3l-sm"])
    ap.add_argument("--strides", nargs="+", type=int, default=[64, 256])
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--slices", nargs="+", default=None,
                    help="default: all 20")
    ap.add_argument("--output", default="equivalence.json")
    args = ap.parse_args()

    c2.set_thread_env(args.threads)
    import onnxruntime as ort  # noqa: F401
    from wtpsplit import SaT

    from microsplit.fastinfer import FastSat, sat_default_threshold

    so = ort.SessionOptions()
    so.intra_op_num_threads = args.threads
    so.inter_op_num_threads = 1

    keys = args.slices or c2.bench_keys()
    doc = {
        "purpose": "FastSat vs wtpsplit 2.2.2 SaT equivalence, full "
                   "benchmark slices (not a timing run)",
        "threads": args.threads, "batch": args.batch,
        "machine": c2.machine_info(),
        "models": {}, "tolerance": 1e-3,
    }
    all_ok = True
    for model in args.models:
        thr = sat_default_threshold(model)
        sat = SaT(model, ort_providers=["CPUExecutionProvider"],
                  ort_kwargs={"sess_options": so})
        fs = FastSat(model, threads=args.threads, onnx_batch=args.batch)
        mdoc = {"threshold": thr, "strides": {}}
        for stride in args.strides:
            sdoc = {"slices": {}}
            for key in keys:
                text, _gold, para, _units = c2.load_case(key)
                t0 = time.perf_counter()
                ref = np.asarray(sat.predict_proba(
                    text, stride=stride, block_size=512,
                    batch_size=args.batch))
                t_ref = time.perf_counter() - t0
                t0 = time.perf_counter()
                mine = fs.predict_proba(text, stride=stride)
                t_mine = time.perf_counter() - t0

                finite = np.isfinite(ref)
                max_diff = float(
                    np.abs(mine[finite] - ref[finite]).max())
                n_nan = int((~finite).sum())
                nan_ok = True
                if n_nan:
                    nan_ok = bool((mine[~finite] <= thr).all())

                from microsplit.fastinfer import offsets_from_probs

                ref_off = c2.wtpsplit_assemble(text, ref, thr) | set(para)
                mine_off = offsets_from_probs(text, mine, thr) | set(para)
                inter = len(ref_off & mine_off)
                union = len(ref_off | mine_off)
                agree = inter / union if union else 1.0
                equal = ref_off == mine_off

                # spot check the assembly replica against SaT.split itself
                spot = None
                if key in ("Turkish-IMST__clean", "Hindi-HDTB__nopunct_all_lower"):
                    from microsplit.ud_text import segments_to_offsets

                    segs = list(sat.split(text, stride=stride,
                                         block_size=512,
                                         batch_size=args.batch))
                    split_off = segments_to_offsets(text, segs) | set(para)
                    spot = {"split_equals_assembly":
                            bool(split_off == ref_off)}
                    if not spot["split_equals_assembly"]:
                        all_ok = False

                ok = (max_diff < 1e-3 and equal and nan_ok)
                all_ok = all_ok and ok
                sdoc["slices"][key] = {
                    "chars": len(text),
                    "max_abs_prob_diff": max_diff,
                    "n_nan_ref_positions": n_nan, "nan_no_boundary": nan_ok,
                    "ref_offsets": len(ref_off),
                    "mine_offsets": len(mine_off),
                    "offset_sets_equal": equal,
                    "offset_agreement": agree,
                    "spot_check_split": spot,
                    "wall_s_ref_wtpsplit": t_ref,
                    "wall_s_ours": t_mine,
                }
                print(f"{model} s{stride} {key}: "
                      f"max|dp|={max_diff:.2e} "
                      f"offsets {len(ref_off)}/{len(mine_off)} "
                      f"equal={equal}", flush=True)
            diffs = [s["max_abs_prob_diff"]
                     for s in sdoc["slices"].values()]
            sdoc["max_abs_prob_diff_over_slices"] = max(diffs)
            sdoc["all_slices_equal"] = all(
                s["offset_sets_equal"] for s in sdoc["slices"].values())
            mdoc["strides"][str(stride)] = sdoc
        doc["models"][model] = mdoc
        c2.dump_json(c2.OUT / args.output, doc)
        del sat, fs

    doc["all_ok"] = all_ok
    c2.dump_json(c2.OUT / args.output, doc)
    print(f"ALL_OK={all_ok}; wrote {c2.OUT / args.output}")


if __name__ == "__main__":
    main()
