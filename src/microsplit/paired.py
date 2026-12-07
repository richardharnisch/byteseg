"""Paired candidate sampling + inverse-probability weighted metrics.

The study compares systems (masked byte model, SaT) on the SAME candidates
under the SAME (L, R) window. Everything needed for that pairing lives here
so both sides use one sampler: given a candidate label vector `y`, a seed
and per-class caps (n_pos, n_neg), the sample indices and weights are
deterministic and identical for every system.

Estimator semantics (identical for all systems):
- positives and negatives are Simple Random Samples WITHOUT replacement
  (all of the class when the pool is smaller than the cap);
- counts are estimated with inverse-probability weights
  (weight = pool_size / kept), which is unbiased for TP, FP, TN;
- FN = |gold_np| - TP_hat (gold boundaries that are not candidates can
  never be predicted; they are a constant, not sampled);
- "standard" F1 adds paragraph ends as free correct predictions
  (same convention as microsplit.evalx / the pilot).
"""

from __future__ import annotations

import numpy as np


def sample_counts(y, rng: np.random.Generator, n_pos: int, n_neg: int):
    """Seeded SRS of positives and negatives, both capped.

    Returns (idx sorted, weights aligned with idx, info).
    Weight per item = pool_size / kept (1.0 when the whole class is kept).
    """
    y = np.asarray(y)
    if int(n_pos) <= 0 or int(n_neg) <= 0:
        raise ValueError("n_pos and n_neg must both be >= 1")
    pos_pool = np.flatnonzero(y == 1)
    neg_pool = np.flatnonzero(y == 0)
    if len(pos_pool) == 0:
        raise ValueError("no positive candidates to sample")

    def srs(pool: np.ndarray, n: int):
        if len(pool) <= n:
            return pool.copy(), 1.0
        sel = np.sort(rng.choice(pool, size=int(n), replace=False))
        return sel, len(pool) / int(n)

    pos, w_pos = srs(pos_pool, int(n_pos))
    neg, w_neg = srs(neg_pool, int(n_neg))
    idx = np.sort(np.concatenate([pos, neg])).astype(np.int64)
    weights = np.where(y[idx] == 1, w_pos, w_neg)
    info = {"n_pos_pool": int(len(pos_pool)), "n_neg_pool": int(len(neg_pool)),
            "kept_pos": int(len(pos)), "kept_neg": int(len(neg)),
            "weight_pos": float(w_pos), "weight_neg": float(w_neg),
            "rho_pos": float(1.0 / w_pos), "rho_neg": float(1.0 / w_neg)}
    return idx, weights, info


def prf_reweighted(tp: float, fp: float, fn: float) -> dict:
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return {"precision": p, "recall": r, "f1": f}


def sampled_prf(y, pred, weights, gold_np_size: int,
               para: set[int] | None = None, gold_all: set[int] | None = None) -> dict:
    """Reweighted P/R/F1 of a SAMPLED candidate set (see module docstring).

    `pred`/`weights` are aligned with `y` (the sampled subset in its own
    order); `para`/`gold_all` add the "standard" metric (paragraph ends are
    free correct predictions for every system).
    """
    y = np.asarray(y)
    pred = np.asarray(pred, dtype=bool)
    pos = y == 1
    tp_hat = float(weights[pos & pred].sum())
    fn_pos = float(weights[pos & ~pred].sum())
    fp_hat = float(weights[~pos & pred].sum())
    tn_hat = float(weights[~pos & ~pred].sum())
    fn = gold_np_size - tp_hat
    out = {
        "counts": {"tp": tp_hat, "fp": fp_hat, "fn": fn, "tn": tn_hat,
                   "fn_pos_sampled": fn_pos},
        "prf": prf_reweighted(tp_hat, fp_hat, fn),
    }
    if para is not None and gold_all is not None:
        tp_s = tp_hat + len(para & gold_all)
        fp_s = fp_hat + len(para - gold_all)
        fn_s = len(gold_all) - tp_s
        out["prf_std"] = prf_reweighted(tp_s, fp_s, fn_s)
    return out
