#!/usr/bin/env python
"""Export Microsplit v2 (ByteFC) to ONNX, verify parity, benchmark throughput.

- dynamic-axis export (batch, length)
- fp32 vs int8 dynamic-quantized runtime
- parity check against the torch inference path (max |diff| on real text)
- throughput on the SynTagRus test byte stream
"""
from __future__ import annotations

import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from microsplit.model import ByteFC, MicroSplit  # noqa: E402
from microsplit.ud_text import load_built  # noqa: E402

RESULTS = ROOT / "results"


def build_windows(enc, n, win, overlap, threads_ok):
    """(window_start, window_end) spans like MicroSplit.predict_proba."""
    spans = []
    s = 0
    while True:
        e = min(s + win, n)
        spans.append((s, e))
        if e >= n:
            break
        s += win - overlap
    return spans


def main():
    import onnxruntime as ort
    import torch

    threads = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    torch.set_num_threads(threads)

    state = torch.load(RESULTS / "micro_cnn.pt", map_location="cpu", weights_only=True)
    arch = state.get("arch", {})
    model = ByteFC(**arch)
    model.load_state_dict(state["model"])
    model.eval()

    dummy = torch.randint(0, 256, (2, 2048), dtype=torch.int64)
    onnx_fp32 = RESULTS / "micro_v2_fp32.onnx"
    torch.onnx.export(
        model, dummy, str(onnx_fp32), input_names=["bytes"], output_names=["logits"],
        opset_version=17, dynamic_axes={"bytes": {0: "batch", 1: "length"},
                                        "logits": {0: "batch", 1: "length"}},
        dynamo=False,
    )
    print(f"exported {onnx_fp32}")

    # int8 dynamic quantization
    from onnxruntime.quantization import quantize_dynamic, QuantType

    onnx_int8 = RESULTS / "micro_v2_int8.onnx"
    quantize_dynamic(str(onnx_fp32), str(onnx_int8), weight_type=QuantType.QInt8)
    print(f"quantized {onnx_int8}")

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    sess_fp = ort.InferenceSession(str(onnx_fp32), so, providers=["CPUExecutionProvider"])
    sess_q = ort.InferenceSession(str(onnx_int8), so, providers=["CPUExecutionProvider"])

    ms = MicroSplit(model)

    # parity on real text: German dev
    b = load_built(ROOT / "data/built/German-GSD/dev")
    enc = np.frombuffer(b.text.encode("utf-8"), dtype=np.uint8)
    n = len(enc)
    W = 65_536
    spans = build_windows(enc, n, W, 512, None)
    cand, probs = ms.predict_proba(b.text)
    from microsplit.datax import boundary_byte_offsets, char_start_bytes

    starts = char_start_bytes(b.text)
    bb = boundary_byte_offsets(starts, cand)
    max_diff = {"fp32": 0.0, "int8": 0.0}
    for ws, we in spans[:20]:
        sub = enc[ws:we].astype(np.int64)[None, :]
        with torch.no_grad():
            ref = torch.sigmoid(model(torch.from_numpy(sub))).numpy()[0]
        for name, sess in [("fp32", sess_fp), ("int8", sess_q)]:
            q = 1 / (1 + np.exp(-sess.run(None, {"bytes": sub})[0][0]))
            local = bb[(bb >= ws + 256) & (bb < we - 256)] - ws
            d = np.abs(q[local] - ref[local]).max() if len(local) else 0.0
            max_diff[name] = max(max_diff[name], float(d))
    print(f"parity on candidate probs (vs torch): fp32 {max_diff['fp32']:.2e} int8 {max_diff['int8']:.2e}")

    # throughput on SynTagRus test
    tb = load_built(ROOT / "data/built/Russian-SynTagRus/test")
    enc = np.frombuffer(tb.text.encode("utf-8"), dtype=np.uint8)
    n = len(enc)
    spans = build_windows(enc, n, W, 512, None)
    from microsplit.triggers import candidate_positions, paragraph_end_offsets
    from microsplit.evalx import prf

    cand = [p for p in candidate_positions(tb.text) if p not in paragraph_end_offsets(tb.text)]
    starts = char_start_bytes(tb.text)
    bb = boundary_byte_offsets(starts, cand)
    par = paragraph_end_offsets(tb.text)

    # simpler/correct pred assembly: iterate explicitly
    def run_onnx2(sess, reps=3):
        times = []
        preds = None
        for _ in range(reps):
            t0 = time.time()
            probs_arr = np.zeros(len(bb), dtype=np.float32)
            for b_i in range(0, len(spans), 8):
                batch = spans[b_i: b_i + 8]
                maxlen = max(e - s for s, e in batch)
                x = np.zeros((len(batch), maxlen), dtype=np.int64)
                for k, (s, e) in enumerate(batch):
                    x[k, : e - s] = enc[s:e]
                logits = sess.run(None, {"bytes": x})[0]
                for k, (s, e) in enumerate(batch):
                    lo = int(np.searchsorted(bb, s, side="left"))
                    hi = int(np.searchsorted(bb, e, side="left"))
                    if hi <= lo:
                        continue
                    local = bb[lo:hi] - s
                    keep = (local >= (0 if s == 0 else 256)) & (
                        local < (e - s if e >= n else e - s - 256)
                    )
                    sel = np.flatnonzero(keep)
                    if len(sel) == 0:
                        continue
                    q = 1 / (1 + np.exp(-logits[k][local[sel]]))
                    probs_arr[lo + sel] = q
            preds = set(par)
            preds.update(p for p, q in zip(cand, probs_arr) if q >= 0.45)
            times.append(time.time() - t0)
        return statistics.median(times), preds

    dt, preds = run_onnx2(sess_fp)
    m = prf(preds, tb.gold)
    print(f"micro ONNX fp32: {dt:.2f}s -> {len(tb.text)/dt:,.0f} chars/s | F1 {m['f1']:.5f}")
    dt, preds = run_onnx2(sess_q)
    m2 = prf(preds, tb.gold)
    print(f"micro ONNX int8: {dt:.2f}s -> {len(tb.text)/dt:,.0f} chars/s | F1 {m2['f1']:.5f}")

    # torch reference
    times = []
    for _ in range(3):
        t0 = time.time()
        ms.predict_proba(tb.text)
        times.append(time.time() - t0)
    print(f"micro torch:     {statistics.median(times):.2f}s -> "
          f"{len(tb.text)/statistics.median(times):,.0f} chars/s")

    # model sizes
    print(f"size fp32: {onnx_fp32.stat().st_size/1024:.0f} KB | "
          f"int8: {onnx_int8.stat().st_size/1024:.0f} KB | "
          f"torch: {(RESULTS/'micro_cnn.pt').stat().st_size/1024:.0f} KB")


if __name__ == "__main__":
    main()
