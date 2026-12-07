#!/usr/bin/env python
"""Build every student: params, analytic MFLOPs, ONNX fp32 + int8 + parity.

For each S1/S2/S3 configuration:

- instantiate with random weights (torch.manual_seed fixed per config);
- parameter count (embedding table broken out);
- ONNX fp32 export -> parity vs torch (max abs logit and sigmoid diff
  over a fixed random batch; criterion < 1e-4);
- int8 dynamic quantization of the student ONNX (pertensor);
- analytic MFLOPs per input character on the 20 benchmark slices, same
  conventions as results/speed/mflops.json (matmuls only, FLOPs = 2*MACs):
  S1: exact chunk plans on the real per-slice token counts (tok_stats),
      padded cost = n_chunks * C * per-token MACs (static ONNX shapes),
      content cost = sum of chunk lengths;
  S2: real unit grids (extract_units on the slice texts); stem cost over
      the actual byte windows incl. the stem context margin, unit cost
      padded to chunk_units per chunk;
  S3: the pilot ByteFC over its windowed inference byte stream (overlap
      2*safe, window 65536; redundancy ~1.004).

Output: results/speed2/students/<cfg>.onnx, .int8.onnx
        results/speed2/students.json (params, parity, mflops table)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common2 as c2  # noqa: E402

c2.ensure_src()


def s1_chunk_mflops(n_tokens: int, n_chars: int, cfg) -> dict:
    from microsplit.students import local_chunk_plan, s1_per_token_macs

    plans = local_chunk_plan(n_tokens, cfg.chunk, cfg.window)
    per_tok = s1_per_token_macs(cfg)
    padded_macs = len(plans) * cfg.chunk * per_tok
    content_macs = sum(e - s for s, e, _kl, _kh in plans) * per_tok
    return {"n_chunks": len(plans),
            "padded_mflops_per_char": 2 * padded_macs / n_chars / 1e6,
            "content_mflops_per_char": 2 * content_macs / n_chars / 1e6}


def s2_chunk_mflops(text: str, cfg) -> dict:
    from microsplit.datax import char_start_bytes
    from microsplit.students import (extract_units, local_chunk_plan,
                                     s2_per_byte_macs, s2_per_unit_macs)

    us, ue = extract_units(text, cfg.patch_chars)
    n_units = len(us)
    starts_b = char_start_bytes(text)
    n_bytes = int(starts_b[-1])
    plans = local_chunk_plan(n_units, cfg.chunk_units, cfg.window)
    ctx = cfg.stem_ctx
    window_bytes = 0
    content_units = 0
    for s, e, _kl, _kh in plans:
        lo = max(0, int(starts_b[us[s]]) - ctx)
        hi = min(n_bytes, int(starts_b[ue[e - 1]]) + ctx)
        window_bytes += hi - lo
        content_units += e - s
    per_byte = s2_per_byte_macs(cfg)
    per_unit = s2_per_unit_macs(cfg)
    padded_macs = (window_bytes * per_byte
                   + len(plans) * cfg.chunk_units * per_unit)
    content_macs = window_bytes * per_byte + content_units * per_unit
    return {"n_units": n_units, "n_chunks": len(plans),
            "window_bytes_sum": window_bytes,
            "padded_mflops_per_char": 2 * padded_macs / len(text) / 1e6,
            "content_mflops_per_char": 2 * content_macs / len(text) / 1e6}


def s3_mflops(text: str, ms) -> dict:
    """The pilot ByteFC over its actual inference windows."""
    from microsplit.students import bytefc_per_byte_macs

    n_bytes = len(text.encode("utf-8"))
    windows = ms._windows(n_bytes, ms.inf_win)
    win_bytes = sum(we - ws for ws, we in windows)
    # the last window's >= safe pad bytes are also processed
    win_bytes += ms.safe if windows else 0
    per_byte = bytefc_per_byte_macs(ms.model.dim, ms.model.width,
                                    ms.model.dilations)
    return {"n_windows": len(windows),
            "window_bytes_sum": win_bytes,
            "mflops_per_char": 2 * win_bytes * per_byte / len(text) / 1e6,
            "per_byte_macs": per_byte}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--s1", nargs="+",
                    default=["s1_8L_d192_w128", "s1_6L_d192_w128",
                             "s1_4L_d256_w128", "s1_6L_d384_w256",
                             "s1_8L_d320_w256"])
    ap.add_argument("--s2", nargs="+",
                    default=["s2_6L_d256_w64", "s2_8L_d448_w128"])
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--parity-seed", type=int, default=1234)
    args = ap.parse_args()

    c2.set_thread_env(args.threads)
    import numpy as np
    import torch
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic

    from microsplit.model import MicroSplit
    from microsplit.students import (S1_CONFIGS, S2_CONFIGS,
                                     ByteWordTransformer,
                                     LocalSubwordTransformer,
                                     StudentS1, StudentS2, StudentS3,
                                     export_s1_onnx, export_s2_onnx,
                                     export_bytefc_onnx)

    torch.set_num_threads(args.threads)
    out_dir = c2.OUT / "students"
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = c2.tok_stats()["records"]
    keys = c2.bench_keys()

    doc = {"students": {}, "mflops_conventions": {
        "counted": "matmuls only (4d^2 QKVO, 2*W*d attention over the "
                   "window, 2*d*ffn FFN, classifier d; S2 adds the "
                   "stem convs and the unit_in projection)",
        "ignored": "embedding lookups, LayerNorm, softmax, GELU, biases",
        "flops": "2 * MACs",
        "padded": "S1/S2 chunks run as static padded rows (n_chunks * C / "
                  "chunk_units); content = real chunk lengths; S2 stem "
                  "always runs on real window bytes; S3 counts its "
                  "windowed byte stream (overlap 2*safe)",
        "inputs": "real per-slice token counts (results/speed/"
                  "tok_stats.json) and real unit grids (extract_units)",
    }}

    # ------------------------------------------------------------- S1/S2 --
    for name in args.s1 + args.s2:
        is_s1 = name in S1_CONFIGS
        cfg = S1_CONFIGS[name] if is_s1 else S2_CONFIGS[name]
        torch.manual_seed(args.parity_seed)
        model = (LocalSubwordTransformer(cfg) if is_s1
                 else ByteWordTransformer(cfg)).eval()
        n_params = sum(p.numel() for p in model.parameters())
        emb_params = sum(p.numel() for n, p in
                         model.named_parameters()
                         if "embed" in n and "pos" not in n)
        path = out_dir / f"{name}.onnx"
        t0 = time.perf_counter()
        if is_s1:
            export_s1_onnx(model, path)
        else:
            export_s2_onnx(model, path)
        export_s = time.perf_counter() - t0

        # parity vs torch on a fixed random batch
        so = ort.SessionOptions()
        so.intra_op_num_threads = args.threads
        so.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(path), so,
                                    providers=["CPUExecutionProvider"])
        g = torch.Generator().manual_seed(args.parity_seed)
        if is_s1:
            B, T = 3, cfg.chunk
            ids = torch.randint(0, cfg.vocab, (B, T), generator=g,
                                dtype=torch.int64)
            mask = torch.ones((B, T), dtype=torch.float32)
            mask[2, T // 2:] = 0
            with torch.no_grad():
                ref = model(ids, mask)
            got = sess.run(None, {"ids": ids.numpy(),
                                  "mask": mask.numpy()})[0]
        else:
            cu = cfg.chunk_units
            lb = 512
            b_ids = torch.randint(0, 256, (2, lb), generator=g,
                                  dtype=torch.int64)
            us = torch.zeros((2, cu), dtype=torch.int64)
            ue = torch.full((2, cu), 4, dtype=torch.int64)
            um = torch.ones((2, cu), dtype=torch.float32)
            um[1, 5:] = 0
            us[1, 5:] = ue[1, 5:] = 0
            with torch.no_grad():
                ref = model(b_ids, us, ue, um)
            got = sess.run(None, {"byte_ids": b_ids.numpy(),
                                  "unit_starts": us.numpy(),
                                  "unit_ends": ue.numpy(),
                                  "unit_mask": um.numpy()})[0]
        logit_diff = float(np.abs(got - ref.numpy()).max())
        p_ref = torch.sigmoid(ref).numpy()
        p_got = 1.0 / (1.0 + np.exp(-got.astype(np.float64)))
        prob_diff = float(np.abs(p_got - p_ref).max())

        # int8
        int8_path = out_dir / f"{name}.int8.onnx"
        t0 = time.perf_counter()
        quantize_dynamic(str(path), str(int8_path),
                         weight_type=QuantType.QInt8)
        quant_s = time.perf_counter() - t0

        # MFLOPs on the benchmark slices
        per_slice = {}
        for key in keys:
            rec = tok[key]
            if is_s1:
                per_slice[key] = s1_chunk_mflops(rec["n_tokens"],
                                                 rec["n_chars"], cfg)
            else:
                text = c2.read_slice(key)
                per_slice[key] = s2_chunk_mflops(text, cfg)
        macro = {}
        for field in ("padded_mflops_per_char", "content_mflops_per_char"):
            for var in ("clean", "nopunct_all_lower"):
                vals = [per_slice[k][field] for k in keys
                        if k.endswith(var)]
                macro[f"{field}__{var}"] = sum(vals) / len(vals)

        doc["students"][name] = {
            "family": "S1" if is_s1 else "S2", "config": str(cfg),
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
            "per_slice": per_slice, "macro": macro,
        }
        print(f"{name}: params {n_params:,} (emb {emb_params:,}), "
              f"parity logit {logit_diff:.2e} prob {prob_diff:.2e}, "
              f"fp32 {path.stat().st_size / 1e6:.1f} MB -> "
              f"int8 {int8_path.stat().st_size / 1e6:.1f} MB, "
              f"macro padded MFLOPs/char "
              f"{macro['padded_mflops_per_char__clean']:.2f}", flush=True)
        c2.dump_json(c2.OUT / "students.json", doc)
        del model, sess

    # --------------------------------------------------------------- S3 --
    ckpt = c2.ROOT / "results" / "runs" / "pilot-aug" / "best.pt"
    ms = MicroSplit.load(ckpt, threshold=0.5)
    model = ms.model.eval()
    path = out_dir / "s3_bytefc_pilot.onnx"
    export_bytefc_onnx(model, path)
    int8_path = out_dir / "s3_bytefc_pilot.int8.onnx"
    quantize_dynamic(str(path), str(int8_path), weight_type=QuantType.QInt8)
    # parity over real windows of one Latin and one Hangul slice
    from microsplit.datax import boundary_byte_offsets, char_start_bytes
    from microsplit.triggers import candidate_positions
    import warnings

    sess3 = ort.InferenceSession(str(path), so,
                                  providers=["CPUExecutionProvider"])
    parity = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for key in ("English-EWT__clean", "Korean-Kaist__clean"):
            text = c2.read_slice(key)[:8000]
            enc = np.frombuffer(text.encode("utf-8"), dtype=np.uint8)
            starts = char_start_bytes(text)
            bb = boundary_byte_offsets(
                starts, [p for p in candidate_positions(text)])
            wins = ms._windows(len(enc), 4096)
            for ws, we in wins[:4]:
                sub = enc[ws:we].astype(np.int64)[None, :]
                with torch.no_grad():
                    ref = model(torch.from_numpy(sub))
                got = sess3.run(None, {"bytes": sub})[0]
                parity.append(float(np.abs(
                    got[0] - ref.numpy()[0]).max()))
    per_slice = {k: s3_mflops(c2.read_slice(k), ms) for k in keys}
    macro = {}
    for var in ("clean", "nopunct_all_lower"):
        vals = [per_slice[k]["mflops_per_char"] for k in keys
                if k.endswith(var)]
        macro[f"mflops_per_char__{var}"] = sum(vals) / len(vals)
    doc["students"]["s3_bytefc_pilot"] = {
        "family": "S3", "config": f"ByteFC dim={ms.model.dim} "
        f"width={ms.model.width} dilations={ms.model.dilations}, "
        f"checkpoint {ckpt}",
        "n_params": sum(p.numel() for p in model.parameters()),
        "receptive_field": ms.receptive_field,
        "onnx_fp32": {"path": str(path),
                      "size_mb": path.stat().st_size / 1e6},
        "onnx_int8": {"path": str(int8_path),
                      "size_mb": int8_path.stat().st_size / 1e6},
        "parity": {"max_abs_logit_diff": max(parity),
                   "criterion": "max abs diff < 1e-4 over real windows",
                   "pass": bool(max(parity) < 1e-4)},
        "per_slice": per_slice, "macro": macro,
    }
    print(f"s3_bytefc_pilot: parity logit {max(parity):.2e}, "
          f"macro MFLOPs/char {macro['mflops_per_char__clean']:.3f}",
          flush=True)
    c2.dump_json(c2.OUT / "students.json", doc)
    print(f"wrote {c2.OUT / 'students.json'}")


if __name__ == "__main__":
    main()
