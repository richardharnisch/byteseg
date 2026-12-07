#!/usr/bin/env python
"""Tune the Microsplit decision threshold on dev (and save it).

Also reports the natural-threshold (0.5) reference and per-treebank deltas.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from microsplit.evalx import prf_multi  # noqa: E402

RESULTS = ROOT / "results"


def main():
    dump = json.loads((RESULTS / "dev_probs.json").read_text())
    grid = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70]
    best_th, best_f1 = 0.5, -1.0
    print(f"{'threshold':>9} {'pooled_P':>9} {'pooled_R':>9} {'pooled_F1':>10}")
    for th in grid:
        runs = []
        for tb, d in dump.items():
            preds = {p for p, q in zip(d["cand"], d["probs"]) if q >= th}
            preds |= set(d["para"])
            runs.append((preds, set(d["gold"])))
        tp = sum(len(p & g) for p, g in runs)
        np_ = sum(len(p) for p, _ in runs)
        ng = sum(len(g) for _, g in runs)
        P = tp / np_
        R = tp / ng
        f1 = 2 * P * R / (P + R)
        print(f"{th:9.2f} {P:9.4f} {R:9.4f} {f1:10.5f}")
        if f1 > best_f1:
            best_f1, best_th = f1, th
    print(f"\nbest threshold: {best_th:.2f} (pooled dev F1 {best_f1:.5f})")
    (RESULTS / "micro_threshold_tuned.json").write_text(
        json.dumps({"threshold": best_th, "pooled_dev_f1": best_f1})
    )
    # per-treebank at best threshold
    print("\nper-treebank dev at the tuned threshold:")
    for tb, d in dump.items():
        preds = {p for p, q in zip(d["cand"], d["probs"]) if q >= best_th}
        preds |= set(d["para"])
        m = prf_multi([(preds, set(d["gold"]))])
        print(f"  {tb:20s} F1 {m['f1']:.5f}  (gold {m['gold']})")


if __name__ == "__main__":
    main()
