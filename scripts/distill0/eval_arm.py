#!/usr/bin/env python
"""Evaluate one arm on the v219 test sets, the sat_accuracy.py protocol.

- model: A0 = sat-1l-sm from the hub; A1/A2 = a local SaT directory
  (ONNX export of the fine-tuned student);
- predictions: list(sat.split(text, stride=S, block_size=512,
  batch_size=32)) -> segments_to_offsets | para, threshold FIXED at 0.25
  (passed explicitly; sat-1l-sm is an *-sm model so this is also
  wtpsplit's default);
- cuts: bench = the exact cuts of results/speed/bench_text.json
  (comparable with results/speed/tables.md); full = the whole test texts;
- per-set counts (standard + nonpara) over the meta.json units are stored
  so analyze.py can bootstrap;
- --oracle (diagnostic, bench cut only): best nonpara F1 over a threshold
  grid, computed from predict_proba through the pilot's verified
  derived-sentences path.

Output: results/distill0/eval/<arm>_<cut>_s<stride>.json
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as c  # noqa: E402

c.set_thread_env(10)

from microsplit import distill0 as d0  # noqa: E402
from microsplit import metrics2, ud_text  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--model", required=True,
                    help="hub name (A0) or local model dir (A1/A2)")
    ap.add_argument("--cut", choices=["bench", "full"], default="bench")
    ap.add_argument("--stride", type=int, default=d0.STRIDE)
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--oracle", action="store_true")
    ap.add_argument("--out-dir", type=Path,
                    default=c.RESULTS / "eval")
    args = ap.parse_args()
    c.set_thread_env(args.threads)

    import onnxruntime as ort
    from wtpsplit import SaT
    so = ort.SessionOptions()
    so.intra_op_num_threads = args.threads
    so.inter_op_num_threads = 1
    sat = SaT(args.model, ort_providers=["CPUExecutionProvider"],
              ort_kwargs={"sess_options": so})
    eff = sat.model.ort_session.get_session_options().intra_op_num_threads
    assert eff == args.threads, "ONNX thread setting did not take effect"

    bench = c.json.loads(c.BENCH_TEXT.read_text(encoding="utf-8"))
    keys = sorted(bench["records"])
    sat_kwargs = dict(stride=args.stride, block_size=d0.BLOCK_SIZE,
                      batch_size=32, threshold=d0.THRESHOLD)
    records = {}
    t_all = time.perf_counter()
    for key in keys:
        rec_meta = bench["records"][key]
        cut = rec_meta["cut"] if args.cut == "bench" else None
        text, gold, para, units = d0.load_case(
            c.V219, rec_meta["treebank"], rec_meta["variant"], cut)
        t0 = time.perf_counter()
        segs = list(sat.split(text, **sat_kwargs))
        dt = time.perf_counter() - t0
        pred = ud_text.segments_to_offsets(text, segs) | set(para)
        out_counts = {}
        for mode, m in (("standard", metrics2.STANDARD),
                        ("nonpara", metrics2.NONPARA)):
            tp, fp, fn = metrics2.counts_per_unit(pred, gold, para, units,
                                                  mode=m)
            out_counts[mode] = {
                "f1": metrics2.f1_from_counts(tp, fp, fn),
                "tp": [int(x) for x in tp],
                "fp": [int(x) for x in fp],
                "fn": [int(x) for x in fn],
            }
        rec = {
            "treebank": rec_meta["treebank"], "variant": rec_meta["variant"],
            "chars": len(text), "gold_n": len(gold), "para_n": len(para),
            "units_n": len(units), "n_segments": len(segs),
            "wall_s_single_pass": dt,
            "counts": out_counts,
        }
        if args.oracle and args.cut == "bench":
            probs = np.asarray(sat.predict_proba(
                text, stride=args.stride, block_size=d0.BLOCK_SIZE,
                batch_size=32))
            orc = d0.oracle_threshold_f1(text, probs, gold, para, units)
            rec["oracle"] = {"f1": orc["oracle_f1"],
                             "threshold": orc["oracle_threshold"]}
            rec["probs_max"] = float(probs.max())
        records[key] = rec
        print(f"{key}: nonpara F1 {out_counts['nonpara']['f1']:.4f} "
              f"(std {out_counts['standard']['f1']:.4f}) "
              f"wall {dt:.1f}s", flush=True)

    macro = {}
    for mode in ("standard", "nonpara"):
        macro[mode] = {}
        for var in ("clean", "nopunct_all_lower"):
            vals = [records[k]["counts"][mode]["f1"] for k in records
                    if records[k]["variant"] == var]
            macro[mode][var] = sum(vals) / len(vals)
    doc = {
        "arm": args.arm, "model": args.model, "cut": args.cut,
        "stride": args.stride, "threshold": d0.THRESHOLD,
        "sat_split_kwargs": {k: v for k, v in sat_kwargs.items()},
        "threads": args.threads,
        "macro": macro, "records": records,
        "total_wall_s": time.perf_counter() - t_all,
    }
    name = f"{args.arm}_{args.cut}_s{args.stride}.json"
    c.dump_json_atomic(args.out_dir / name, doc)
    print(f"MACRO nonpara: clean {macro['nonpara']['clean']:.4f} "
          f"nopunct_all_lower {macro['nonpara']['nopunct_all_lower']:.4f}")
    print(f"wrote {args.out_dir / name}")


if __name__ == "__main__":
    main()
