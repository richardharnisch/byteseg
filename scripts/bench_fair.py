#!/usr/bin/env python
"""Fair throughput benchmark: SaT-3l-sm vs Microsplit on identical hardware/threading.

SaT configs:
- default: library defaults (stride=64, block_size=512, batch_size=32) - what a
  normal user gets; wasteful overlap on long paragraphs.
- tuned: stride=block_size (no overlap), larger batch - only used if its F1 on
  calibration sets stays within 0.05 F1 of the default config.
Microsplit runs via the same inference path used in evaluation.
"""
from __future__ import annotations

import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from microsplit.model import MicroSplit  # noqa: E402
from microsplit.ud_text import load_built, segments_to_offsets  # noqa: E402
from microsplit.evalx import prf  # noqa: E402


def sat_run(sat, text, cfg, gold):
    t0 = time.time()
    sents = sat.split(text, **cfg)
    dt = time.time() - t0
    offs = segments_to_offsets(text, sents)
    m = prf(offs, gold)
    return dt, m["f1"]


def main():
    import torch

    threads = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    torch.set_num_threads(threads)
    from wtpsplit import SaT

    # calibration texts: one big, one medium-hard
    cal = [
        load_built(ROOT / "data/built/German-GSD/dev"),
        load_built(ROOT / "data/built/Russian-SynTagRus/dev"),
    ]

    print(f"== threads: {torch.get_num_threads()}")
    sat = SaT("sat-3l-sm")

    configs = {
        "default": {},
        "tuned": {"stride": 512, "block_size": 512, "batch_size": 96},
    }
    # verify tuned F1 on calibration sets first (gold restricted to the slice)
    chosen = None
    for name, cfg in configs.items():
        f1s = []
        for b in cal:
            text = b.text[:400_000]
            gold = {g for g in b.gold if g < len(text)}
            dt, f1 = sat_run(sat, text, cfg, gold)
            f1s.append(f1)
            print(f"  sat[{name}] {dt:.1f}s F1 {f1:.5f}")
        if name == "default":
            base_f1 = statistics.mean(f1s)
        elif statistics.mean(f1s) >= base_f1 - 0.002:
            chosen = cfg
            print(f"  tuned accepted (F1 delta {statistics.mean(f1s) - base_f1:+.5f})")
    if chosen is None:
        chosen = {}
        print("  tuned REJECTED; falling back to default config")

    # main measurement: SynTagRus test (903k chars), warm cache, 2 reps, median
    main_b = load_built(ROOT / "data/built/Russian-SynTagRus/test")
    for b in cal:  # warm
        sat.split(b.text[:50_000], **chosen)
    rows = {}
    for cname, cfg in [("default", {})] + ([("tuned", chosen)] if chosen else []):
        reps = []
        for _ in range(2):
            t0 = time.time()
            sents = sat.split(main_b.text, **cfg)
            reps.append(time.time() - t0)
        dt = statistics.median(reps)
        offs = segments_to_offsets(main_b.text, sents)
        m = prf(offs, main_b.gold)
        rows[cname] = {"dt": dt, "f1": m["f1"], "cfg": cfg}
        print(f"SAT-3L[{cname}]: {dt:.1f}s | {len(main_b.text)/dt:,.0f} chars/s | "
              f"F1 {m['f1']:.5f}")

    # microsplit (inference path identical to evaluation)
    from microsplit.triggers import paragraph_end_offsets

    ms = MicroSplit.load(ROOT / "results/micro_cnn.pt")
    reps = []
    for _ in range(3):
        t0 = time.time()
        cand, probs = ms.predict_proba(main_b.text)
        reps.append(time.time() - t0)
    preds = {p for p, q in zip(cand, probs) if q >= ms.threshold}
    preds |= paragraph_end_offsets(main_b.text)
    m2 = prf(preds, main_b.gold)
    dt = statistics.median(reps)
    print(f"MICRO (torch): {dt:.2f}s | {len(main_b.text)/dt:,.0f} chars/s | F1 {m2['f1']:.5f} (median of 3)")
    for cname, r in rows.items():
        print(f"speedup vs sat[{cname}]: {len(main_b.text)/dt/(len(main_b.text)/r['dt']):.1f}x")


def set_of(b):
    return b.gold


if __name__ == "__main__":
    main()
