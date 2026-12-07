#!/usr/bin/env python
"""Analyze eval_raw.json: threshold sweep for microsplit and the cascade
threshold table (accuracy vs. teacher-time fraction), on the requested split.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from microsplit.evalx import prf  # noqa: E402
from microsplit.triggers import paragraph_end_offsets  # noqa: E402
from microsplit.ud_text import load_built  # noqa: E402

CHUNK = 6000
BUILT = ROOT / "data" / "built"


def main():
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results/eval_raw.json"
    report = json.loads(src.read_text())

    th_grid = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    tau_grid = [0.0, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5]

    rows = []
    # ---- threshold sweep (microsplit alone) ----
    print("== microsplit threshold sweep (pooled over all treebanks in file) ==")
    pooled: dict[float, list] = {t: [] for t in th_grid}
    for key, rep in sorted(report.items()):
        if "micro_detail" not in rep:
            continue
        tb, split = key.split("/")
        b = load_built(BUILT / tb / split)
        par = paragraph_end_offsets(b.text)
        cand = rep["micro_detail"]["cand"]
        probs = rep["micro_detail"]["probs"]
        for t in th_grid:
            preds = {p for p, q in zip(cand, probs) if q >= t} | par
            pooled[t].append((preds, b.gold))
    for t in th_grid:
        m = prf(0, 0)
        # micro-average
        tp = sum(len(p & g) for p, g in pooled[t])
        np_ = sum(len(p) for p, _ in pooled[t])
        ng = sum(len(g) for _, g in pooled[t])
        p = tp / np_ if np_ else 0
        r = tp / ng if ng else 0
        f1 = 2 * p * r / (p + r) if p + r else 0
        print(f"  threshold {t:.2f}: pooled P {p:.4f} R {r:.4f} F1 {f1:.5f}")

    # ---- cascade sweep ----
    print("\n== cascade: escalate chunk to teacher iff min-margin < tau ==")
    print(f"{'tau':>5} {'F1':>8} {'teacher_time_s':>14} {'micro_time_s':>12} {'escal%':>8}")
    for tau in tau_grid:
        tp_total = npred = ngold = 0
        teacher_time = 0.0
        micro_time = 0.0
        n_chunks = n_esc = 0
        for key, rep in sorted(report.items()):
            if "micro_detail" not in rep or "teacher_chunks" not in rep:
                continue
            tb, split = key.split("/")
            b = load_built(BUILT / tb / split)
            par = paragraph_end_offsets(b.text)
            cand = rep["micro_detail"]["cand"]
            probs = rep["micro_detail"]["probs"]
            chunks = rep["teacher_chunks"]["chunks"]
            preds = set(par)
            for start, end, dt, toffs in chunks:
                qs = [q for c, q in zip(cand, probs) if start <= c < end]
                n_chunks += 1
                if qs and min(abs(q - 0.5) for q in qs) < tau:
                    preds |= set(toffs)
                    teacher_time += dt
                    n_esc += 1
                else:
                    preds |= {c for c, q in zip(cand, probs)
                              if start <= c < end and q >= 0.5}
            tp_total += len(preds & b.gold)
            npred += len(preds)
            ngold += len(b.gold)
            micro_time += rep.get("micro", {}).get("time_s", 0.0)
        p = tp_total / npred if npred else 0
        r = tp_total / ngold if ngold else 0
        f1 = 2 * p * r / (p + r) if p + r else 0
        print(
            f"{tau:5.2f} {f1:8.5f} {teacher_time:14.1f} {micro_time:12.1f} "
            f"{100 * n_esc / max(1, n_chunks):7.1f}"
        )


if __name__ == "__main__":
    main()
