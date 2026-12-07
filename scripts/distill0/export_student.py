#!/usr/bin/env python
"""Export a fine-tuned student to a local SaT model directory.

Writes <out>/model_optimized.onnx (input_ids int64, attention_mask
float16, logits [B, L, 1] - the same signature as the segment-any-text
ONNX exports, which SaTORTWrapper feeds with attention_mask.astype(
float16)) plus config.json, so that
SaT(<out>, ort_providers=["CPUExecutionProvider"]) runs the standard
predict_proba/split pipeline.

Parity check: max |P_onnx - P_torch| on one v219 test slice (stride 256).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as c  # noqa: E402

c.set_thread_env(10)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True,
                    help="best.pt of a trained arm")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--parity-slice", default="German-GSD__clean")
    args = ap.parse_args()
    c.set_thread_env(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)

    import torch
    torch.set_num_threads(args.threads)
    from microsplit import distill0 as d0

    model = d0.load_student_torch()
    state = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    model.eval()
    print(f"loaded ckpt step {state.get('step')}", flush=True)

    # config.json for AutoConfig in the SaT ONNX path
    model.config.to_json_file(args.out / "config.json")

    dummy_ids = torch.randint(5, 240000, (2, 258), dtype=torch.long)
    dummy_att = torch.ones((2, 258), dtype=torch.float16)
    onnx_path = args.out / "model_optimized.onnx"
    t0 = c.Timer("onnx export")
    torch.onnx.export(
        model, (dummy_ids, dummy_att), str(onnx_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"], opset_version=17,
        dynamic_axes={"input_ids": {0: "batch", 1: "sequence"},
                      "attention_mask": {0: "batch", 1: "sequence"},
                      "logits": {0: "batch", 1: "sequence"}},
        dynamo=False)
    t0.stop()

    # parity vs the torch pipeline on a real slice
    import onnxruntime as ort
    from wtpsplit import SaT
    so = ort.SessionOptions()
    so.intra_op_num_threads = args.threads
    so.inter_op_num_threads = 1
    sat = SaT(str(args.out), ort_providers=["CPUExecutionProvider"],
              ort_kwargs={"sess_options": so})
    treebank, variant = args.parity_slice.split("__")
    text, _, _, _ = d0.load_case(c.V219, treebank, variant, cut=20000)
    p_onnx = np.asarray(sat.predict_proba(
        text, stride=d0.STRIDE, block_size=d0.BLOCK_SIZE, batch_size=32))
    p_torch = d0.predict_proba_torch(model, text, stride=d0.STRIDE,
                                     batch_size=32)
    diff = float(np.abs(p_onnx - p_torch).max())
    print(f"parity max |P_onnx - P_torch| on {args.parity_slice}: "
          f"{diff:.2e}", flush=True)
    c.dump_json_atomic(args.out / "export.json", {
        "ckpt": str(args.ckpt), "ckpt_step": int(state.get("step")),
        "parity_slice": args.parity_slice,
        "parity_max_abs_diff": diff,
        "onnx_bytes": onnx_path.stat().st_size,
    })
    assert diff < 5e-2, "ONNX export deviates from the torch model"


if __name__ == "__main__":
    main()
