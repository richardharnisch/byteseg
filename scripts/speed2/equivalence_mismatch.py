#!/usr/bin/env python
"""Explain boundary-set differences between FastSat and wtpsplit SaT.

For each (model, stride, slice) with an offset mismatch in
results/speed2/equivalence.json: recompute both probability arrays and
report, for every differing offset, the reference probability at the
boundary character (wtpsplit fp16-accumulated) vs ours (fp32), to confirm
that mismatches are threshold-straddling rounding artifacts (wtpsplit
accumulates chunk logits in float16; FastSat accumulates in float32).

NOT a timing script; 2 threads, nice.

Output: results/speed2/equivalence_mismatch.json
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common2 as c2  # noqa: E402

c2.ensure_src()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    c2.set_thread_env(args.threads)

    import numpy as np
    import onnxruntime as ort
    from wtpsplit import SaT

    from microsplit.fastinfer import FastSat, offsets_from_probs
    from microsplit.fastinfer import sat_default_threshold

    eq = (c2.OUT / "equivalence.json").read_text(encoding="utf-8")
    import json

    eq = json.loads(eq)
    cases = []
    for model, mdoc in eq.get("models", {}).items():
        for stride, sdoc in mdoc.get("strides", {}).items():
            for key, rec in sdoc["slices"].items():
                if not rec["offset_sets_equal"]:
                    cases.append((model, int(stride), key))
    if not cases:
        print("no mismatches recorded in equivalence.json")
    out = {"cases": []}
    so = ort.SessionOptions()
    so.intra_op_num_threads = args.threads
    so.inter_op_num_threads = 1
    for model, stride, key in cases:
        thr = sat_default_threshold(model)
        text, _gold, para, _units = c2.load_case(key)
        sat = SaT(model, ort_providers=["CPUExecutionProvider"],
                  ort_kwargs={"sess_options": so})
        ref = np.asarray(sat.predict_proba(text, stride=stride,
                                           block_size=512, batch_size=32))
        del sat
        fs = FastSat(model, threads=args.threads, onnx_batch=32)
        mine = fs.predict_proba(text, stride=stride)
        del fs
        ref_off = c2.wtpsplit_assemble(text, ref, thr) | set(para)
        mine_off = offsets_from_probs(text, mine, thr) | set(para)
        diffs = []
        for o in sorted(ref_off ^ mine_off):
            # boundary char = the char whose prob crossed the threshold:
            # scan back over whitespace to the char that produced it
            i = o - 1
            while i > 0 and text[i].isspace():
                i -= 1
            diffs.append({
                "offset": o,
                "side": "ours" if o in mine_off else "wtpsplit",
                "boundary_char_index": i,
                "prob_wtpsplit_fp16": float(ref[i]) if np.isfinite(ref[i])
                else None,
                "prob_ours_fp32": float(mine[i]),
                "threshold": thr,
                "context": text[max(0, i - 40):i + 1],
            })
        out["cases"].append({
            "model": model, "stride": stride, "slice": key,
            "threshold": thr,
            "n_ref_offsets": len(ref_off), "n_ours": len(mine_off),
            "differences": diffs,
        })
        print(f"{model} s{stride} {key}: {len(diffs)} differing offsets")
        for d in diffs:
            print(f"  offset {d['offset']} ({d['side']} only): "
                  f"p_wtpsplit={d['prob_wtpsplit_fp16']:.6f} "
                  f"p_ours={d['prob_ours_fp32']:.6f} thr={d['threshold']} "
                  f"ctx={d['context'][-30:]!r}")
    c2.dump_json(c2.OUT / "equivalence_mismatch.json", out)


if __name__ == "__main__":
    main()
