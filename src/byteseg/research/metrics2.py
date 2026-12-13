"""Per-unit counting and bootstrap statistics for boundary F1 (v219 study).

Boundary protocol: a predicted boundary is correct iff its char offset is in
the gold set of sentence-end offsets. Paragraph ends are free hard
boundaries; the ``"nonpara"`` mode removes them from both gold and
predictions before counting, matching the primary metric of the study plan.

Units
-----
Counts are kept per bootstrap unit (document / paragraph / sentence ranges
from the study metadata). A boundary at offset ``o`` is assigned to the
unit whose char range contains character ``o-1`` (the last character of the
sentence); ``o == 0`` goes to the first unit. Unit ranges partition
``[0, len(text))`` by construction, so the assignment is total and
disjoint, and summed counts recover the corpus totals exactly.

Bootstrap
---------
``bootstrap_ci`` resamples units with replacement (one common index matrix
for all statistics). ``paired_bootstrap`` uses the same resampled indices
for both systems, so the difference removes unit difficulty. The macro
version resamples units independently inside each set and averages the
per-set F1 values.

All functions are pure Python + numpy.
"""

from __future__ import annotations

import numpy as np

STANDARD = "standard"
NONPARA = "nonpara"


def _assign(offsets, starts: np.ndarray, n_units: int) -> np.ndarray:
    """Unit index per boundary offset (offset o -> unit containing o-1)."""
    off = np.asarray(sorted(set(offsets)), dtype=np.int64)
    if off.size == 0:
        return np.empty(0, dtype=np.int64)
    if off[0] < 0:
        raise ValueError("negative offset")
    char = np.maximum(off - 1, 0)
    idx = np.searchsorted(starts, char, side="right") - 1
    return np.clip(idx, 0, n_units - 1)


def counts_per_unit(pred, gold, para, units, mode=STANDARD):
    """Per-unit tp, fp, fn arrays for boundary offsets.

    pred, gold, para: iterables of char offsets; para is the set of
    paragraph-end offsets (removed in mode="nonpara"). units: list of
    [start, end) char ranges partitioning the text.

    Returns (tp, fp, fn) int64 arrays of length len(units).
    """
    if mode not in (STANDARD, NONPARA):
        raise ValueError(f"mode must be {STANDARD!r} or {NONPARA!r}")
    if len(units) == 0:
        raise ValueError("no units")
    starts = np.asarray([u[0] for u in units], dtype=np.int64)
    ends = np.asarray([u[1] for u in units], dtype=np.int64)
    if np.any(ends <= starts):
        raise ValueError("empty unit range")
    if starts[0] != 0:
        raise ValueError("units must start at char 0")
    if np.any(starts[1:] != ends[:-1]):
        raise ValueError("units must be contiguous (a partition of the text)")
    pred, gold, para = set(pred), set(gold), set(para)
    if mode == NONPARA:
        pred, gold = pred - para, gold - para
    n = len(units)
    tp = np.zeros(n, dtype=np.int64)
    fp = np.zeros(n, dtype=np.int64)
    fn = np.zeros(n, dtype=np.int64)
    if gold:
        gi = _assign(list(gold), starts, n)
        np.add.at(fn, gi, 1)
    if pred:
        pi = _assign(list(pred), starts, n)
        np.add.at(fp, pi, 1)
        if gold:
            # tp: offsets predicted in units that also have the same gold
            pset, gset = pred, gold
            tset = pset & gset
            ti = _assign(list(tset), starts, n)
            np.add.at(tp, ti, 1)
    fp = fp - tp
    fn = fn - tp
    if np.any(fp < 0) or np.any(fn < 0):
        raise AssertionError("negative fp/fn: unit assignment inconsistent")
    return tp, fp, fn


def f1_from_counts(tp, fp, fn) -> float:
    tp, fp, fn = np.asarray(tp), np.asarray(fp), np.asarray(fn)
    denom = 2 * tp.sum() + fp.sum() + fn.sum()
    return float((2 * tp.sum()) / denom) if denom > 0 else 0.0


def _f1_sample(mtp, mfp, mfn):
    """Vectorized F1 over columns of summed counts."""
    denom = 2 * mtp + mfp + mfn
    with np.errstate(divide="ignore", invalid="ignore"):
        res = np.where(denom > 0, (2 * mtp) / denom, 0.0)
    return res


def _resample_f1s(tp, fp, fn, n, seed, batch=512):
    """F1 of `n` bootstrap resamples of units, drawn with replacement."""
    tp = np.asarray(tp, dtype=np.int64)
    fp = np.asarray(fp, dtype=np.int64)
    fn = np.asarray(fn, dtype=np.int64)
    n_units = tp.size
    if n_units == 0:
        raise ValueError("no units to resample")
    rng = np.random.default_rng(seed)
    out = np.empty(n, dtype=np.float64)
    done = 0
    while done < n:
        k = min(batch, n - done)
        idx = rng.integers(0, n_units, size=(k, n_units))
        mtp = tp[idx].sum(axis=1)
        mfp = fp[idx].sum(axis=1)
        mfn = fn[idx].sum(axis=1)
        out[done:done + k] = _f1_sample(mtp, mfp, mfn)
        done += k
    return out


def bootstrap_ci(counts, n: int = 10000, seed: int = 0) -> dict:
    """Point F1 + percentile 95% CI over unit resamples of one system."""
    tp, fp, fn = counts
    point = f1_from_counts(tp, fp, fn)
    if len(np.asarray(tp)) == 1:
        # single unit: no resampling uncertainty
        lo = hi = point
    else:
        boots = _resample_f1s(tp, fp, fn, n, seed)
        lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"f1": point, "ci_low": float(lo), "ci_high": float(hi),
            "n_resamples": n, "seed": seed}


def paired_bootstrap(counts_a, counts_b, n: int = 10000, seed: int = 0) -> dict:
    """Paired difference a-b with the same unit resamples for both systems.

    Returns the point difference F1(a)-F1(b), its percentile 95% CI and
    the fraction of resamples in which the difference is <= 0.
    """
    tpa, fpa, fna = counts_a
    tpb, fpb, fnb = counts_b
    if len(np.asarray(tpa)) != len(np.asarray(tpb)):
        raise ValueError("counts_a and counts_b must have the same units")
    point = f1_from_counts(tpa, fpa, fna) - f1_from_counts(tpb, fpb, fnb)
    n_units = len(np.asarray(tpa))
    if n_units == 1:
        lo = hi = point
        frac = float(point <= 0.0)
    else:
        rng = np.random.default_rng(seed)
        delta = np.empty(n, dtype=np.float64)
        a_tp = np.asarray(tpa, dtype=np.int64)
        a_fp = np.asarray(fpa, dtype=np.int64)
        a_fn = np.asarray(fna, dtype=np.int64)
        b_tp = np.asarray(tpb, dtype=np.int64)
        b_fp = np.asarray(fpb, dtype=np.int64)
        b_fn = np.asarray(fnb, dtype=np.int64)
        done = 0
        while done < n:
            k = min(512, n - done)
            idx = rng.integers(0, n_units, size=(k, n_units))
            fa = _f1_sample(a_tp[idx].sum(axis=1), a_fp[idx].sum(axis=1),
                            a_fn[idx].sum(axis=1))
            fb = _f1_sample(b_tp[idx].sum(axis=1), b_fp[idx].sum(axis=1),
                            b_fn[idx].sum(axis=1))
            delta[done:done + k] = fa - fb
            done += k
        lo, hi = np.percentile(delta, [2.5, 97.5])
        frac = float(np.mean(delta <= 0.0))
    return {"delta": point, "ci_low": float(lo), "ci_high": float(hi),
            "frac_resamples_le_0": frac, "n_resamples": n, "seed": seed}


def macro_bootstrap(sets_counts, n: int = 10000, seed: int = 0) -> dict:
    """Macro-average F1 over sets, with per-set independent bootstrapping.

    sets_counts: list of (tp, fp, fn) per set (each set's units resampled
    independently). The point estimate is the mean of the per-set F1s; the
    CI comes from the resample-wise mean of per-set F1s.
    """
    if not sets_counts:
        raise ValueError("no sets")
    per_set_f1 = [f1_from_counts(*c) for c in sets_counts]
    point = float(np.mean(per_set_f1))
    n_sets = len(sets_counts)
    if any(len(np.asarray(c[0])) == 1 for c in sets_counts):
        # any set with a single unit has no inner resampling variance;
        # the mean is then driven only by the other sets
        if all(len(np.asarray(c[0])) == 1 for c in sets_counts):
            return {"macro_f1": point, "ci_low": point, "ci_high": point,
                    "per_set_f1": per_set_f1, "n_resamples": n, "seed": seed}
    rng = np.random.default_rng(seed)
    macro = np.empty(n, dtype=np.float64)
    prepared = []
    for tp, fp, fn in sets_counts:
        prepared.append((np.asarray(tp, dtype=np.int64),
                         np.asarray(fp, dtype=np.int64),
                         np.asarray(fn, dtype=np.int64)))
    done = 0
    while done < n:
        k = min(512, n - done)
        vals = np.empty((k, n_sets), dtype=np.float64)
        for s, (tp, fp, fn) in enumerate(prepared):
            idx = rng.integers(0, tp.size, size=(k, tp.size))
            vals[:, s] = _f1_sample(tp[idx].sum(axis=1), fp[idx].sum(axis=1),
                                   fn[idx].sum(axis=1))
        macro[done:done + k] = vals.mean(axis=1)
        done += k
    lo, hi = np.percentile(macro, [2.5, 97.5])
    return {"macro_f1": point, "ci_low": float(lo), "ci_high": float(hi),
            "per_set_f1": per_set_f1, "n_resamples": n, "seed": seed}
