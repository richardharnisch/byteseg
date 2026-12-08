#!/usr/bin/env python
"""Export a trained S1 student: best.pt -> ONNX fp32 + int8 + student.json.

- <out>/export/model.onnx: students.export_s1_onnx (fp32; the student is
  fp32 already, so unlike scripts/speed2/quantize_sat.py NO fp16->fp32
  conversion is needed - that script converts fp16 first because the
  released SaT exports carry fp16 weights/annotations which the dynamic
  quantizer cannot ingest; here the torch export is fp32 from the
  start).
- <out>/export/model_int8.onnx: onnxruntime.quantization.quantize_dynamic,
  per-channel weights, QuantType.QInt8 - mirroring quantize_sat.py's
  perchannel choice, which measured best on SaT (-0.09 clean / +0.04
  noisy F1); the default dynamic registry covers MatMul and Gather (the
  250k-row embedding table), like the SaT quantization.
- parity: max |P_onnx - P_torch| on 2,000 tokens of real dev text
  (< 1e-4 for fp32; the int8 value is reported).
- <out>/export/student.json: {config, threshold, seed, data name, step,
  dev criterion, sha256 of the onnx files}.
- final check: students.StudentS1 loads the export and segments a
  string end to end.

Example:
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 nice -n 10 \\
        .venv/bin/python scripts/student/export_student.py \\
        --run results/student/p1a --data data/student/pilot \\
        --parity-lang en --out results/student/p1a/export
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

THREAD_ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def set_thread_env(threads: int) -> None:
    for v in THREAD_ENV:
        os.environ[v] = str(int(threads))
    os.environ["TOKENIZERS_PARALLELISM"] = "false"


def sha256_of_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Export a trained S1 student to ONNX fp32 + int8 with "
                    "a parity check (see module docstring)")
    ap.add_argument("--run", type=Path, required=True,
                    help="results/student/<run> holding best.pt")
    ap.add_argument("--data", type=Path, default=None,
                    help="data/student/<name> (for the manifest: data "
                         "name, dev views); optional")
    ap.add_argument("--config", default=None,
                    help="S1_CONFIGS key (default: from run_config.json)")
    ap.add_argument("--out", type=Path, default=None,
                    help="export dir (default <run>/export)")
    ap.add_argument("--parity-lang", default="en")
    ap.add_argument("--parity-tokens", type=int, default=2000)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--no-int8", action="store_true")
    args = ap.parse_args()

    set_thread_env(args.threads)

    import numpy as np
    import torch

    from microsplit import student_train as st
    from microsplit.students import (S1_CONFIGS, LocalSubwordTransformer,
                                     StudentS1, export_s1_onnx)

    torch.set_num_threads(args.threads)
    run = Path(args.run)
    out = args.out or (run / "export")
    out.mkdir(parents=True, exist_ok=True)

    # ---- checkpoint + config -----------------------------------------
    ckpt = torch.load(run / "best.pt", map_location="cpu",
                      weights_only=False)
    best_meta = json.loads((run / "best.json").read_text(encoding="utf-8"))
    run_cfg = json.loads(
        (run / "run_config.json").read_text(encoding="utf-8"))
    config_name = args.config or run_cfg["config_name"]
    cfg = S1_CONFIGS[config_name]
    model = LocalSubwordTransformer(cfg)
    model.load_state_dict(ckpt["model"])
    model.eval()
    threshold = best_meta.get("threshold")
    if threshold is None:
        threshold = cfg.threshold
    data_name = None
    if args.data is not None:
        data_name = Path(args.data).name
    elif "data" in run_cfg:
        data_name = Path(run_cfg["data"]).name

    # ---- fp32 export ---------------------------------------------------
    onnx_path = out / "model.onnx"
    t0 = time.perf_counter()
    export_s1_onnx(model, onnx_path)
    export_s = time.perf_counter() - t0
    print(f"fp32 export: {onnx_path} "
          f"({onnx_path.stat().st_size / 1e6:.1f} MB, {export_s:.0f}s)",
          flush=True)

    # ---- parity on real dev text ---------------------------------------
    # 2,000 tokens of the parity language's dev text through the one-pass
    # chunk plan (torch) vs the ONNX session.  The dev corpus lives in
    # the distill_pilot tree that built the training data; prefer the
    # data manifest's corpus_root, fall back to the default location.
    dev_text = None
    for cand in (
        ROOT / "data" / "distill_pilot" / "corpus" / args.parity_lang
        / "dev.txt",
    ):
        if cand.is_file():
            dev_text = cand.read_text(encoding="utf-8")
            break
    if dev_text is None:
        raise SystemExit(
            f"parity dev text not found for {args.parity_lang}")
    from microsplit import distill0 as d0

    ids, starts, ends = d0.tokenize(dev_text)
    n_keep = min(args.parity_tokens, len(ids))
    if n_keep == 0:
        raise SystemExit("parity dev text has no tokens")
    ids_p = np.asarray(ids[:n_keep], dtype=np.int64)
    ends_p = np.asarray(ends[:n_keep], dtype=np.int64)

    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = args.threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), so,
                                providers=["CPUExecutionProvider"])

    # run in inference-chunk-shaped rows: the one-pass plan over the
    # kept token prefix, like student_char_probs_torch
    from microsplit.students import local_chunk_plan

    plans = local_chunk_plan(n_keep, cfg.chunk, cfg.window)
    rows_ids = np.zeros((len(plans), cfg.chunk), dtype=np.int64)
    rows_mask = np.zeros((len(plans), cfg.chunk), dtype=np.float32)
    for k, (s, e, kl, kh) in enumerate(plans):
        rows_ids[k, : e - s] = ids_p[s:e]
        rows_mask[k, : e - s] = 1.0
    # torch probabilities on the kept-token prefix (same chunk plan)
    with torch.inference_mode():
        logits_all = []
        for b0 in range(0, len(plans), 16):
            t_ids = torch.from_numpy(rows_ids[b0:b0 + 16])
            t_mask = torch.from_numpy(rows_mask[b0:b0 + 16])
            logits_all.append(model(t_ids, t_mask).numpy())
    logits_all = np.concatenate(logits_all, axis=0)
    p_torch_map = {}
    for j, (s, e, kl, kh) in enumerate(plans):
        p = 1.0 / (1.0 + np.exp(-logits_all[j, kl - s:kh - s]))
        for tok in range(kl, kh):
            p_torch_map[tok] = p[tok - kl]
    p_torch = np.asarray([p_torch_map[t] for t in range(n_keep)],
                         dtype=np.float64)
    got = sess.run(None, {"ids": rows_ids, "mask": rows_mask})[0]
    p_onnx = np.empty(n_keep, dtype=np.float64)
    for j, (s, e, kl, kh) in enumerate(plans):
        p = 1.0 / (1.0 + np.exp(-got[j, kl - s:kh - s]))
        p_onnx[kl:kh] = p[: kh - kl]
    parity_fp32 = float(np.abs(p_onnx - p_torch).max())
    print(f"parity fp32: max |P_onnx - P_torch| = {parity_fp32:.2e} "
          f"on {n_keep} tokens", flush=True)
    if parity_fp32 >= 1e-4:
        raise SystemExit(f"fp32 parity FAILED ({parity_fp32:.2e} >= 1e-4)")

    # ---- int8 (per-channel dynamic quantization) ------------------------
    int8_path = None
    parity_int8 = None
    int8_s = None
    if not args.no_int8:
        from onnxruntime.quantization import (QuantType, quantize_dynamic)

        int8_path = out / "model_int8.onnx"
        t0 = time.perf_counter()
        quantize_dynamic(str(onnx_path), str(int8_path),
                         weight_type=QuantType.QInt8, per_channel=True)
        int8_s = time.perf_counter() - t0
        so8 = ort.SessionOptions()
        so8.intra_op_num_threads = args.threads
        so8.inter_op_num_threads = 1
        so8.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_ENABLE_ALL)
        sess8 = ort.InferenceSession(str(int8_path), so8,
                                     providers=["CPUExecutionProvider"])
        got8 = sess8.run(None, {"ids": rows_ids, "mask": rows_mask})[0]
        p_int8 = np.empty(n_keep, dtype=np.float64)
        for j, (s, e, kl, kh) in enumerate(plans):
            p = 1.0 / (1.0 + np.exp(-got8[j, kl - s:kh - s]))
            p_int8[kl:kh] = p[: kh - kl]
        parity_int8 = float(np.abs(p_int8 - p_torch).max())
        print(f"int8 (per-channel): {int8_path} "
              f"({int8_path.stat().st_size / 1e6:.1f} MB, {int8_s:.0f}s), "
              f"max |P_int8 - P_torch| = {parity_int8:.2e}", flush=True)

    # ---- end-to-end check: StudentS1 loads the export ------------------
    s1 = StudentS1(cfg, onnx_path, threads=args.threads)
    s1.cfg.threshold = float(threshold)
    demo = dev_text[:2000]
    offs = s1.boundary_offsets(demo)
    assert isinstance(offs, set) and all(0 < o <= len(demo) for o in offs)
    print(f"end-to-end: StudentS1 segmented a 2,000-char string -> "
          f"{len(offs)} boundary offsets", flush=True)

    doc = {
        "config": config_name,
        "config_dict": {"layers": cfg.layers, "d_model": cfg.d_model,
                        "window": cfg.window, "chunk": cfg.chunk,
                        "ffn": cfg.ffn, "heads": cfg.heads,
                        "vocab": cfg.vocab},
        "threshold": threshold,
        "threshold_source": "dev-selected" if best_meta.get("threshold")
        is not None else "config default",
        "seed": run_cfg.get("seed"),
        "data": data_name,
        "data_path": str(run_cfg.get("data")),
        "step": int(ckpt.get("step", -1)),
        "dev_criterion": best_meta.get("criterion"),
        "best_step": best_meta.get("step"),
        "sha256": {"model.onnx": sha256_of_file(onnx_path)},
        "sizes": {"model.onnx": onnx_path.stat().st_size},
        "parity": {"tokens": int(n_keep), "lang": args.parity_lang,
                   "fp32_max_abs_diff": parity_fp32},
        "export_wall_s": export_s,
    }
    if int8_path is not None:
        doc["sha256"]["model_int8.onnx"] = sha256_of_file(int8_path)
        doc["sizes"]["model_int8.onnx"] = int8_path.stat().st_size
        doc["parity"]["int8_max_abs_diff"] = parity_int8
        doc["int8_quantize_wall_s"] = int8_s
    tmp = out / "student.json.tmp"
    tmp.write_text(json.dumps(doc, indent=1, ensure_ascii=False),
                   encoding="utf-8")
    tmp.replace(out / "student.json")
    print(f"wrote {out}/student.json", flush=True)


if __name__ == "__main__":
    main()
