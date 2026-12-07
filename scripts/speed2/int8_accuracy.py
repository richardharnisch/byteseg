#!/usr/bin/env python
"""int8 SaT accuracy on the benchmark texts, against fp32 (macro nonpara F1).

Runs the FastSat pipeline (identical to the fp32 pipeline, only the ONNX
weights differ) on all 20 benchmark slices at stride 256 (the point-A
stride), threshold = the model's wtpsplit default, pred = offsets union
paragraph ends, metric = metrics2 non-paragraph F1 with the same units and
cuts as scripts/speed/sat_accuracy.py.  The fp32 row doubles as a
cross-check of our pipeline against the published numbers
(results/speed/tables.md: sat-3l-sm s256 = 98.75 clean / 71.02
nopunct_all_lower macro nonpara F1).

NOT a timing script; 2 threads, nice.

Output: results/speed2/int8_accuracy.json
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common2 as c2  # noqa: E402

c2.ensure_src()


def eval_model(onnx_ref, model_name: str, stride: int, threads: int,
               batch: int) -> dict:
    import numpy as np
    from microsplit.fastinfer import FastSat, offsets_from_probs
    from microsplit import metrics2

    fs = FastSat(model_name, onnx_path=onnx_ref, threads=threads,
                 onnx_batch=batch)
    records = {}
    t_all = time.perf_counter()
    for key in c2.bench_keys():
        text, gold, para, units = c2.load_case(key)
        t0 = time.perf_counter()
        probs = fs.predict_proba(text, stride=stride)
        pred = offsets_from_probs(text, probs, fs.threshold) | set(para)
        dt = time.perf_counter() - t0
        tp, fp, fn = metrics2.counts_per_unit(
            pred, gold, para, units, mode=metrics2.NONPARA)
        tp2, fp2, fn2 = metrics2.counts_per_unit(
            pred, gold, para, units, mode=metrics2.STANDARD)
        records[key] = {
            "f1_nonpara": metrics2.f1_from_counts(tp, fp, fn),
            "f1_standard": metrics2.f1_from_counts(tp2, fp2, fn2),
            "pred_n": len(pred), "gold_n": len(gold),
            "wall_s_single_pass": dt,
        }
    macro = {}
    for var in ("clean", "nopunct_all_lower"):
        vals = [r["f1_nonpara"] for k, r in records.items()
                if k.endswith(var)]
        macro[var] = sum(vals) / len(vals)
    return {"records": records, "macro_nonpara": macro,
            "total_wall_s": time.perf_counter() - t_all}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+",
                    default=["sat-3l-sm", "sat-1l-sm"])
    ap.add_argument("--variants", nargs="+",
                    default=["fp32", "fp32_raw", "pertensor", "perchannel",
                             "matmul_only"])
    ap.add_argument("--stride", type=int, default=256)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()

    c2.set_thread_env(args.threads)
    from microsplit.fastinfer import resolve_onnx, resolve_onnx_raw

    int8_dir = c2.OUT / "int8"
    doc = {"stride": args.stride, "threads": args.threads,
           "threshold_rule": "wtpsplit get_default_threshold (sm->0.25)",
           "metric": "macro non-paragraph F1 over the 10 sets per variant, "
                     "identical units/cuts to scripts/speed/sat_accuracy.py",
           "reference_wtpsplit_s256": {
               "sat-3l-sm": {"clean": 98.75, "nopunct_all_lower": 71.02},
               "sat-1l-sm": {"clean": 97.59, "nopunct_all_lower": 53.41}},
           "models": {}}
    for model in args.models:
        mdoc = {}
        for variant in args.variants:
            if variant == "fp32":
                ref = resolve_onnx(model)      # model_optimized (what
            elif variant == "fp32_raw":         # wtpsplit itself loads)
                ref = int8_dir / f"{model}.fp32raw.onnx"  # quantization
            else:                              # input (control row)
                ref = int8_dir / f"{model}.{variant}.onnx"
                if not ref.is_file():
                    print(f"skip {model} {variant}: {ref} missing")
                    continue
            res = eval_model(ref, model, args.stride, args.threads,
                             args.batch)
            mdoc[variant] = res
            m = res["macro_nonpara"]
            print(f"{model} {variant} s{args.stride}: "
                  f"macro nonpara clean {m['clean']:.2f} "
                  f"nopunct_all_lower {m['nopunct_all_lower']:.2f}",
                  flush=True)
            doc["models"][model] = mdoc
            c2.dump_json(c2.OUT / "int8_accuracy.json", doc)
        # deltas vs fp32
        if "fp32" in mdoc:
            base = mdoc["fp32"]["macro_nonpara"]
            for variant, res in mdoc.items():
                m = res["macro_nonpara"]
                res["delta_vs_fp32"] = {
                    v: m[v] - base[v] for v in base}
        doc["models"][model] = mdoc
        c2.dump_json(c2.OUT / "int8_accuracy.json", doc)
    print(f"wrote {c2.OUT / 'int8_accuracy.json'}")


if __name__ == "__main__":
    main()
