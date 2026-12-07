#!/usr/bin/env python
"""Two verification probes:
1. Is the teacher really that fast on batched small paragraphs? (the cascade
   logs showed ~0.0s for 87 small texts)
2. Does a larger span pad (+-1KB/2KB/3KB) restore teacher quality on a
   single-paragraph treebank (German-GSD test, micro 0.926 vs teacher 0.975)?
"""
from __future__ import annotations

import bisect
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch

from microsplit.evalx import prf  # noqa: E402
from microsplit.datax import boundary_byte_offsets, char_start_bytes  # noqa: E402
from microsplit.model import MicroSplit  # noqa: E402
from microsplit.triggers import paragraph_end_offsets  # noqa: E402
from microsplit.ud_text import load_built, segments_to_offsets  # noqa: E402

torch.set_num_threads(8)


def paragraphs(text):
    out, s = [], 0
    while s < len(text):
        j = text.find("\n\n", s)
        e = len(text) if j == -1 else j
        if text[s:e].strip():
            out.append((s, e))
        s = e + 2 if j != -1 else len(text)
    return out


def main():
    from wtpsplit import SaT

    sat = SaT("sat-3l-sm")

    # --- probe 1: batched small paragraphs ---
    b = load_built(ROOT / "data/built/English-EWT/test")
    paras = paragraphs(b.text)
    # 87 paragraphs of ~150 chars, like the u0=0.3 escalation point
    sel = [p for p in paras if 50 < p[1] - p[0] < 400][:87]
    tot = sum(e - s for s, e in sel)
    sat.split([b.text[:200]])  # warm
    t0 = time.time()
    segs = list(sat.split([b.text[s:e] for s, e in sel]))
    dt = time.time() - t0
    print(f"probe1: teacher on {len(sel)} small paras ({tot:,} chars): "
          f"{dt:.2f}s -> {tot/dt:,.0f} chars/s"
          f" (single-text rate was ~2,500 chars/s)")

    # --- probe 2: span padding on German-GSD test ---
    ms = MicroSplit.load(ROOT / "results/micro_cnn.pt")
    th = 0.45
    gb = load_built(ROOT / "data/built/German-GSD/test")
    cand, probs = ms.predict_proba(gb.text)
    starts = char_start_bytes(gb.text)
    starts_list = starts.tolist()
    bbs = boundary_byte_offsets(starts, cand)
    enc_len = len(gb.text.encode("utf-8"))
    par = paragraph_end_offsets(gb.text)
    preds_mic = {p for p, q in zip(cand, probs) if q >= th} | par
    print(f"probe2: micro-only F1 {prf(preds_mic, gb.gold)['f1']:.5f} "
          f"(teacher-full 0.97500 from eval_final)")
    for pad in (1024, 2048, 3072):
        u0 = 0.10
        spans = []
        for bb in (bb for p, bb, q in zip(cand, bbs, probs) if min(q, 1 - q) >= u0):
            s, e = max(0, bb - pad), min(enc_len, bb + pad)
            if spans and s - spans[-1][1] < 1024:
                spans[-1][1] = max(spans[-1][1], e)
            else:
                spans.append([s, e])
        frac = sum(e - s for s, e in spans) / enc_len
        span_texts = []
        bases = []
        for s, e in spans:
            cs = max(0, bisect.bisect_right(starts_list, s) - 1)
            ce = max(0, bisect.bisect_right(starts_list, e) - 1)
            span_texts.append(gb.text[cs:ce])
            bases.append(cs)
        t0 = time.time()
        segs = list(sat.split(span_texts))
        dt = time.time() - t0
        preds = set(par)
        inside = {p for p, bb in zip(cand, bbs) if any(s <= bb < e for s, e in spans)}
        preds |= (preds_mic & (set(cand) - inside))
        ok = 0
        for (s, e), base, segs_i in zip(spans, bases, segs):
            sub = gb.text[base: base + (e - s)]
            try:
                offs = segments_to_offsets(sub, segs_i)
                tail = len(sub.rstrip())
                preds.update(o + base for o in offs if o != tail)
                ok += 1
            except ValueError:
                inside_para = {p for p in inside if base <= p < base + (e - s)}
                preds |= inside_para
        m = prf(preds, gb.gold)
        print(f"  pad={pad}: F1 {m['f1']:.5f} esc_frac {frac:.1%} "
              f"teacher {dt:.1f}s spans {len(spans)} ok {ok}")


if __name__ == "__main__":
    main()
