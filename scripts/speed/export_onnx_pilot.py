#!/usr/bin/env python
"""Export the pilot-aug MicroSplit (ByteFC dim 16 width 48 dilations
1..64, RF 255) results/runs/pilot-aug/best.pt to ONNX and verify parity.

(scripts/export_onnx.py is the older script hard-coded against the frozen
v2 checkpoint results/micro_cnn.pt and must not be edited; this is the new
export path for the pilot-aug checkpoint.  The export itself mirrors the
old script's working recipe: opset 17, dynamic batch/length axes, int64
byte input.)

Parity: max |sigmoid(torch) - sigmoid(onnx)| over the first 20 inference
windows of two real benchmark slices (en-EWT__clean, Korean-Kaist__clean),
at window positions that MicroSplit.predict_proba would score.

Output: results/speed/pilot_aug_fp32.onnx (+ results/speed/micro_onnx_parity.json)
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_speed as cs  # noqa: E402

cs.set_thread_env(1)
cs.ensure_src()

import numpy as np  # noqa: E402
import torch  # noqa: E402
from microsplit.datax import boundary_byte_offsets, char_start_bytes  # noqa: E402
from microsplit.model import ByteFC, MicroSplit  # noqa: E402
from microsplit.triggers import candidate_positions, paragraph_end_offsets  # noqa: E402


def main() -> None:
    torch.set_num_threads(4)
    ckpt = cs.ROOT / "results/runs/pilot-aug/best.pt"
    ms = MicroSplit.load(ckpt, threshold=0.5)
    model = ms.model
    model.eval()

    dummy = torch.randint(0, 256, (2, 2048), dtype=torch.int64)
    out_path = cs.OUT / "pilot_aug_fp32.onnx"
    torch.onnx.export(
        model, dummy, str(out_path), input_names=["bytes"],
        output_names=["logits"], opset_version=17,
        dynamic_axes={"bytes": {0: "batch", 1: "length"},
                      "logits": {0: "batch", 1: "length"}},
        dynamo=False,
    )
    print(f"exported {out_path} ({out_path.stat().st_size / 1024:.0f} KB)")

    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(out_path), so,
                                providers=["CPUExecutionProvider"])

    report = {"model": str(ckpt), "onnx": str(out_path),
              "inputs": [(i.name, str(i.shape)) for i in sess.get_inputs()],
              "outputs": [(o.name, str(o.shape))
                         for o in sess.get_outputs()],
              "onnx_size_kb": out_path.stat().st_size / 1024,
              "torch_size_kb": ckpt.stat().st_size / 1024,
              "windows": []}

    for key in ("English-EWT__clean", "Korean-Kaist__clean"):
        text = cs.read_slice(key)
        drop = paragraph_end_offsets(text)
        cand = [p for p in candidate_positions(text) if p not in drop]
        starts = char_start_bytes(text)
        bb = boundary_byte_offsets(starts, cand)
        enc = np.frombuffer(text.encode("utf-8"), dtype=np.uint8)
        n = len(enc)
        windows = ms._windows(n, ms.inf_win)
        max_diff = 0.0
        n_checked = 0
        for ws, we in windows[:20]:
            sub = enc[ws:we].astype(np.int64)[None, :]
            with torch.no_grad():
                ref = torch.sigmoid(model(torch.from_numpy(sub))).numpy()[0]
            q = 1 / (1 + np.exp(
                -sess.run(None, {"bytes": sub})[0][0]))
            local = bb[(bb >= ws + ms.safe) & (bb < we - ms.safe)] - ws
            if len(local):
                d = float(np.abs(q[local] - ref[local]).max())
                max_diff = max(max_diff, d)
                n_checked += len(local)
        report["windows"].append(
            {"slice": key, "max_abs_prob_diff": max_diff,
             "candidates_checked": n_checked})
        print(f"{key}: parity over window candidates "
              f"max |p_torch - p_onnx| = {max_diff:.2e} "
              f"({n_checked} candidates)")

    cs.dump_json(cs.OUT / "micro_onnx_parity.json", report)


if __name__ == "__main__":
    main()
