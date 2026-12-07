#!/usr/bin/env python
"""Verify ONNX SaT == PyTorch SaT on one follow-up set (advisor's premise
"results identical to PyTorch per results/baselines/AUDIT.md").

Loads the saved ONNX probabilities for one set computed by sat_runs_v2.py,
runs the SAME text through the PyTorch backend
(SaT(model) without ort_providers), and reports max |prob difference| and
the default-threshold boundary-set agreement. Exits non-zero on mismatch
(boundary sets must be exactly equal; probabilities may differ by float
noise - we report max |diff|).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import lib_v2 as L  # noqa: E402

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "3")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np  # noqa: E402


def main() -> None:
    model = sys.argv[1] if len(sys.argv) > 1 else "sat-3l-sm"
    key = sys.argv[2] if len(sys.argv) > 2 else "Turkish-IMST__dev__nopunct_all"

    onnx_path = L.OUT / "probs_onnx" / model / f"{key}.npy"
    assert onnx_path.exists(), f"missing {onnx_path}; run sat_runs_v2.py first"
    arr_onnx = np.load(onnx_path)

    cuts = __import__("json").loads(
        (L.OUT / "dev_cuts.json").read_text(encoding="utf-8"))
    _, text, gold, para, units = L.load_split_set(cuts, key)
    assert len(arr_onnx) == len(text)

    import torch
    import time
    torch.set_num_threads(3)
    from wtpsplit import SaT

    t0 = time.perf_counter()
    sat = SaT(model)  # PyTorch backend
    probs = sat.predict_proba(text, **L.SAT_KWARGS)
    dt = time.perf_counter() - t0
    arr_pt = (probs if isinstance(probs, np.ndarray)
              else np.asarray(list(probs)[0]))

    max_diff = float(np.max(np.abs(arr_onnx.astype(np.float64)
                                   - arr_pt.astype(np.float64))))
    thr = L.SAT_DEFAULT[model]
    ws, run_start = L.ws_pattern(text)
    b_onnx = L.sat_pred_offsets(arr_onnx, thr, ws, run_start)
    b_pt = L.sat_pred_offsets(arr_pt, thr, ws, run_start)
    print(f"{model} {key}: chars {len(text)} pytorch predict {dt:.1f}s")
    print(f"  max |prob_onnx - prob_pytorch| = {max_diff:.3e}")
    print(f"  boundaries at default thr {thr}: onnx {len(b_onnx)}, "
          f"pytorch {len(b_pt)}, sets equal: {b_onnx == b_pt}")
    if b_onnx != b_pt:
        sys.exit(1)


if __name__ == "__main__":
    main()
