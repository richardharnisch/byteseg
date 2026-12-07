"""Boundary-position evaluation (anySeg / SEPP style): a predicted boundary is
correct iff its char offset is in the gold set. Micro-averaged over the corpus.
"""

from __future__ import annotations


def prf(pred: set[int], gold: set[int]) -> dict:
    tp = len(pred & gold)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(gold) if gold else 0.0
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return {"precision": p, "recall": r, "f1": f, "tp": tp,
            "pred": len(pred), "gold": len(gold)}


def prf_multi(runs: list[tuple[set[int], set[int]]]) -> dict:
    """Micro-average over multiple documents: pool TP, pred, gold."""
    tp = sum(len(p & g) for p, g in runs)
    np_ = sum(len(p) for p, _ in runs)
    ng = sum(len(g) for _, g in runs)
    p = tp / np_ if np_ else 0.0
    r = tp / ng if ng else 0.0
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return {"precision": p, "recall": r, "f1": f, "tp": tp, "pred": np_, "gold": ng}
