#!/usr/bin/env python
"""Build the S1 subword student ONNX files the timing harness times.

The speed analysis needs a student that keeps SaT's subword tokenizer
(run_timing.py's subword configurations: s1_4L_d256_w128, int8, 1
thread).  Its speed does not depend on its weights, so it is built with
random weights (torch.manual_seed(--seed) right before each model is
constructed, so every configuration's weights are fixed whatever else is
built):

- ONNX fp32 export, parity against torch (max abs logit and sigmoid
  difference over a fixed random batch; criterion < 1e-4);
- int8 dynamic quantization (QInt8 weights, per tensor).

Output: <out-dir>/<config>.onnx and <config>.int8.onnx (default
results/speed2/students/), and the parameters and parity record in
<out-dir>/../students.json.

    .venv/bin/python scripts/5_evaluate/timing/students_prep.py
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common2 as c2  # noqa: E402

c2.ensure_src()


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--s1", nargs="+", default=["s1_4L_d256_w128"],
                    help="S1 configurations (byteseg.research.students."
                         "S1_CONFIGS)")
    ap.add_argument("--out-dir", type=Path, default=c2.OUT / "students")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--seed", "--parity-seed", dest="seed", type=int,
                    default=1234)
    args = ap.parse_args()

    c2.set_thread_env(args.threads)
    import numpy as np
    import onnxruntime as ort
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic

    from byteseg.research.students import (S1_CONFIGS,
                                           LocalSubwordTransformer,
                                           export_s1_onnx)

    torch.set_num_threads(args.threads)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    doc = {"students": {}}

    for name in args.s1:
        cfg = S1_CONFIGS[name]
        torch.manual_seed(args.seed)
        model = LocalSubwordTransformer(cfg).eval()
        n_params = sum(p.numel() for p in model.parameters())
        emb_params = sum(p.numel() for n, p in
                         model.named_parameters()
                         if "embed" in n and "pos" not in n)
        path = out_dir / f"{name}.onnx"
        t0 = time.perf_counter()
        export_s1_onnx(model, path)
        export_s = time.perf_counter() - t0

        # parity vs torch on a fixed random batch
        so = ort.SessionOptions()
        so.intra_op_num_threads = args.threads
        so.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(path), so,
                                    providers=["CPUExecutionProvider"])
        g = torch.Generator().manual_seed(args.seed)
        B, T = 3, cfg.chunk
        ids = torch.randint(0, cfg.vocab, (B, T), generator=g,
                            dtype=torch.int64)
        mask = torch.ones((B, T), dtype=torch.float32)
        mask[2, T // 2:] = 0
        with torch.no_grad():
            ref = model(ids, mask)
        got = sess.run(None, {"ids": ids.numpy(), "mask": mask.numpy()})[0]
        logit_diff = float(np.abs(got - ref.numpy()).max())
        p_ref = torch.sigmoid(ref).numpy()
        p_got = 1.0 / (1.0 + np.exp(-got.astype(np.float64)))
        prob_diff = float(np.abs(p_got - p_ref).max())

        int8_path = out_dir / f"{name}.int8.onnx"
        t0 = time.perf_counter()
        quantize_dynamic(str(path), str(int8_path),
                         weight_type=QuantType.QInt8)
        quant_s = time.perf_counter() - t0

        doc["students"][name] = {
            "family": "S1", "config": str(cfg), "seed": args.seed,
            "n_params": n_params, "embedding_params": emb_params,
            "onnx_fp32": {"path": str(path),
                          "size_mb": path.stat().st_size / 1e6,
                          "export_s": export_s},
            "onnx_int8": {"path": str(int8_path),
                          "size_mb": int8_path.stat().st_size / 1e6,
                          "quantize_s": quant_s},
            "parity": {"max_abs_logit_diff": logit_diff,
                       "max_abs_sigmoid_diff": prob_diff,
                       "criterion": "max abs diff < 1e-4 (logit and "
                                    "sigmoid)",
                       "pass": bool(logit_diff < 1e-4
                                    and prob_diff < 1e-4)},
        }
        print(f"{name}: params {n_params:,} (emb {emb_params:,}), "
              f"parity logit {logit_diff:.2e} prob {prob_diff:.2e}, "
              f"fp32 {path.stat().st_size / 1e6:.1f} MB -> "
              f"int8 {int8_path.stat().st_size / 1e6:.1f} MB", flush=True)
        del model, sess
    c2.dump_json(out_dir.parent / "students.json", doc)
    print(f"wrote {out_dir.parent / 'students.json'}")


if __name__ == "__main__":
    main()
