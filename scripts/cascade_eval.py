#!/usr/bin/env python
"""Span-based cascade evaluation (v2, per advisor).

Design:
- uncertainty u(q) = min(q, 1-q) per candidate (calibrated probabilities).
- Escalate every candidate with u >= u0 (i.e. q within [u0, 1-u0]).
- Escalated candidate -> span of +-SPAN_PAD bytes; overlapping/nearby spans
  merge; early merging avoids fragmentation.
- One batched SaT call per text over all its spans (wtpsplit accepts lists).
- Output boundaries: teacher offsets inside escalated spans, Microsplit
  confident candidates outside them, paragraph ends always.
- Reports the full budget curve: F1 vs escalated-char fraction and teacher
  runtime, per treebank (subset) on dev and test.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from microsplit.evalx import prf  # noqa: E402
from microsplit.model import MicroSplit  # noqa: E402
from microsplit.triggers import paragraph_end_offsets  # noqa: E402
from microsplit.ud_text import load_built, segments_to_offsets  # noqa: E402

RESULTS = ROOT / "results"
BUILT = ROOT / "data/built"
SPAN_PAD = 256       # bytes of context around an escalated candidate
MERGE_GAP = 512      # merge spans closer than this (bytes)

U0_GRID = [0.30, 0.20, 0.10, 0.05, 0.02]
CASCADE_TBS = ["English-EWT", "German-GSD", "Russian-SynTagRus", "Russian-Taiga", "Spanish-GSD"]


def build_spans(text_bytes_len, escal_byte_offsets, starts_inv):
    """Merge escalated candidate byte offsets into spans [byte_start, byte_end)."""
    if not escal_byte_offsets:
        return []
    spans = []
    for b in escal_byte_offsets:
        s = max(0, b - SPAN_PAD)
        e = min(text_bytes_len, b + SPAN_PAD)
        if spans and s - spans[-1][1] < MERGE_GAP:
            spans[-1][1] = max(spans[-1][1], e)
        else:
            spans.append([s, e])
    return spans


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="dev,test")
    ap.add_argument("--treebanks", default=",".join(CASCADE_TBS))
    ap.add_argument("--out", default=str(RESULTS / "cascade_spans.json"))
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    import torch

    torch.set_num_threads(args.threads)
    from wtpsplit import SaT

    sat = SaT("sat-3l-sm")
    ms = MicroSplit.load(RESULTS / "micro_cnn.pt")
    from microsplit.datax import boundary_byte_offsets, char_start_bytes

    report: dict[str, dict] = {}
    p_out = Path(args.out)
    if p_out.exists():
        report = json.loads(p_out.read_text())

    for tb in args.treebanks.split(","):
        for split in args.splits.split(","):
            key = f"{tb}/{split}"
            if key in report:
                continue
            di = BUILT / tb / split
            if not di.exists():
                continue
            b = load_built(di)
            enc_len = len(b.text.encode("utf-8"))
            starts = char_start_bytes(b.text)
            cand, probs = ms.predict_proba(b.text)
            par = paragraph_end_offsets(b.text)
            bbs = boundary_byte_offsets(starts, cand)
            rep = {"chars": len(b.text), "gold": len(b.gold)}
            print(f"=== {key}: {rep['chars']:,} chars", flush=True)

            # micro-only reference (threshold from dev tuning if available)
            th = tuned_threshold()
            preds0 = {p for p, q in zip(cand, probs) if q >= th} | par
            m = prf(preds0, b.gold)
            rep["micro"] = {"f1": m["f1"], "threshold": th}

            for u0 in U0_GRID:
                if any(str(u0) in k for k in rep):
                    continue
                escal = [bb for p, bb, q in zip(cand, bbs, probs) if u0 <= min(q, 1 - q)]
                spans = build_spans(enc_len, escal, starts)
                # batched teacher on all spans of this text
                import time

                t0 = time.time()
                span_texts = [b.text[s:e] for s, e in
                              [(ch_of(bl, starts), ch_of(be, starts)) for bl, be in spans]]
                if span_texts:
                    segs = sat.split(span_texts)
                    t_teacher = time.time() - t0
                    preds = set(par)
                    # micro candidates outside all spans
                    outside = []
                    for p, bb, q in zip(cand, bbs, probs):
                        if any(bl <= bb < be for bl, be in spans):
                            continue
                        if q >= th:
                            outside.append(p)
                    preds.update(outside)
                    for (bl, be), segs_i in zip(spans, segs):
                        cl, ce = ch_of(bl, starts), ch_of(be, starts)
                        sub = b.text[cl:ce]
                        try:
                            offs = segments_to_offsets(sub, segs_i)
                            # drop the artificial boundary at the span tail
                            tail = len(sub.rstrip())
                            offs = {o for o in offs if o != tail}
                            preds.update(o + cl for o in offs)
                        except ValueError:
                            # fall back to micro for this span
                            preds.update(
                                p for p, bb, q in zip(cand, bbs, probs)
                                if bl <= bb < be and q >= th
                            )
                else:
                    t_teacher = 0.0
                    preds = preds0
                m = prf(preds, b.gold)
                frac = sum(e - s for s, e in spans) / max(1, enc_len)
                rep[str(u0)] = {
                    "f1": m["f1"], "n_spans": len(spans),
                    "escalated_char_frac": round(frac, 4),
                    "teacher_s": round(t_teacher, 2),
                }
                print(f"  u0={u0}: F1 {m['f1']:.5f} spans {len(spans)} "
                      f"escal {frac:.1%} teacher {t_teacher:.1f}s", flush=True)
            report[key] = rep
            p_out.write_text(json.dumps(report, indent=1))
            print(f"saved -> {p_out}", flush=True)
    print("done")


def ch_of(byte_off, starts):
    """Byte offset -> char offset (inverse of char_start_bytes)."""
    import bisect
    import numpy as np

    if isinstance(byte_off, (int, np.integer)):
        return bisect.bisect_right(starts.tolist(), byte_off) - 1
    raise TypeError


def tuned_threshold():
    """Threshold tuned on dev probs if available; else 0.5."""
    p = RESULTS / "micro_threshold_tuned.json"
    if p.exists():
        return json.loads(p.read_text())["threshold"]
    return 0.5


if __name__ == "__main__":
    main()
