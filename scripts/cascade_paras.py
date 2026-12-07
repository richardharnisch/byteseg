#!/usr/bin/env python
"""Confidence cascade, paragraph-granularity escalation (v3).

v2 (spans of +-256B around uncertain candidates) measured NEGATIVE gains:
the teacher loses document context on tiny fragments (e.g. English-EWT dev:
micro-only 0.9396, span-cascade 0.9362 at u0=0.3 with 32% of chars escalated).
Paragraph escalation feeds the teacher its native unit (paragraph-per-line),
which removes fragment artifacts entirely: paragraph-end teacher offsets are
real boundaries by construction.

Mechanics:
- u(q) = min(q, 1-q) per candidate; a paragraph escalates iff it contains
  any candidate with u >= u0.
- One batched SaT call per text over all escalated paragraphs.
- Output = micro candidates outside escalated paragraphs + teacher offsets
  inside them (+ paragraph ends, free).
- The "fraction" reported = escalated chars / total chars; the teacher's
  runtime is measured per point.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from microsplit.evalx import prf  # noqa: E402
from microsplit.model import MicroSplit  # noqa: E402
from microsplit.triggers import paragraph_end_offsets  # noqa: E402
from microsplit.ud_text import load_built, segments_to_offsets  # noqa: E402

RESULTS = ROOT / "results"
BUILT = ROOT / "data/built"
U0_GRID = [0.30, 0.20, 0.10, 0.05, 0.02]
CASCADE_TBS = ["English-EWT", "German-GSD", "Russian-SynTagRus", "Russian-Taiga", "Spanish-GSD"]


def paragraphs_of(text: str):
    """(start_char, end_char) ranges of each paragraph (blank-line separated)."""
    out = []
    s = 0
    n = len(text)
    while s < n:
        j = text.find("\n\n", s)
        e = n if j == -1 else j
        # trim trailing whitespace of the paragraph for offset math
        out.append((s, e))
        s = e + 2 if j != -1 else n
    return [(a, b) for a, b in out if text[a:b].strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="dev,test")
    ap.add_argument("--treebanks", default=",".join(CASCADE_TBS))
    ap.add_argument("--out", default=str(RESULTS / "cascade_paras.json"))
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    import torch

    torch.set_num_threads(args.threads)
    from wtpsplit import SaT

    sat = SaT("sat-3l-sm")
    ms = MicroSplit.load(RESULTS / "micro_cnn.pt")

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
            paras = paragraphs_of(b.text)
            cand, probs = ms.predict_proba(b.text)
            par = paragraph_end_offsets(b.text)
            th = tuned_threshold()
            rep = {"chars": len(b.text), "gold": len(b.gold), "threshold": th}
            preds0 = {p for p, q in zip(cand, probs) if q >= th} | par
            m = prf(preds0, b.gold)
            rep["micro"] = {"f1": m["f1"]}
            print(f"=== {key}: {rep['chars']:,} chars, {len(paras)} paras, "
                  f"micro F1 {m['f1']:.5f}", flush=True)

            # teacher reference on the same text is already in eval_final;
            # here measure the escalation points
            import bisect

            para_starts = [ps for ps, _ in paras]
            cand_para = [bisect.bisect_right(para_starts, p) - 1 for p in cand]
            cand_in_para = {i: [] for i in range(len(paras))}
            for ci, pi in enumerate(cand_para):
                cand_in_para[pi].append(ci)
            for u0 in U0_GRID:
                esc_ids = set()
                for ci, pi in enumerate(cand_para):
                    if min(probs[ci], 1 - probs[ci]) >= u0:
                        esc_ids.add(pi)
                esc_paras = [paras[i] for i in sorted(esc_ids)]
                esc_chars = sum(pe - ps for ps, pe in esc_paras)
                frac = esc_chars / max(1, len(b.text))
                if esc_paras:
                    t0 = time.time()
                    # sat.split on a list returns a lazy generator: consume
                    # it inside the timing window
                    segs = list(sat.split([b.text[ps:pe] for ps, pe in esc_paras]))
                    t_teacher = time.time() - t0
                    preds = set(par)
                    for ci, p in enumerate(cand):
                        if cand_para[ci] not in esc_ids and probs[ci] >= th:
                            preds.add(p)
                    ok = 0
                    for idx, segs_i in zip(sorted(esc_ids), segs):
                        ps, pe = paras[idx]
                        try:
                            offs = segments_to_offsets(b.text[ps:pe], segs_i)
                            preds.update(o + ps for o in offs)
                            ok += 1
                        except ValueError:
                            # teacher altered the text; keep micro for this para
                            for ci, p in enumerate(cand):
                                if cand_para[ci] == idx and probs[ci] >= th:
                                    preds.add(p)
                    if ok != len(esc_paras):
                        print(f"  (teacher-altered paragraphs: {len(esc_paras) - ok})", flush=True)
                else:
                    t_teacher = 0.0
                    preds = preds0
                m = prf(preds, b.gold)
                rep[str(u0)] = {
                    "f1": m["f1"], "n_esc_paras": len(esc_paras),
                    "n_paras": len(paras),
                    "escalated_char_frac": round(frac, 4),
                    "teacher_s": round(t_teacher, 2),
                }
                print(f"  u0={u0}: F1 {m['f1']:.5f} esc_paras {len(esc_paras)}/{len(paras)} "
                      f"esc {frac:.1%} teacher {t_teacher:.1f}s", flush=True)
            report[key] = rep
            p_out.write_text(json.dumps(report, indent=1))
            print(f"saved -> {p_out}", flush=True)
    print("done", flush=True)


def tuned_threshold():
    p = RESULTS / "micro_threshold_tuned.json"
    if p.exists():
        return json.loads(p.read_text())["threshold"]
    return 0.5


if __name__ == "__main__":
    main()
