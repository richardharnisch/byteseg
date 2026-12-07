"""Shared protocol for the lexical baselines (v219 data, para layout).

Everything under results/lexical/; pure helper functions, no main().

Data protocol per (treebank, split, condition):
- variants data/v219/<TB>/<split>/<condition>/ (para layout);
- candidates = microsplit.triggers.candidate_positions(text) minus the
  paragraph ends in para.json (verified equal to
  triggers.paragraph_end_offsets(text) for every loaded text);
- labels y = candidate in (gold.json - para.json); scoring with
  metrics2 in "nonpara" mode over meta.json units[condition].
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]     # sat-cascade/
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

OUT = ROOT / "results" / "lexical"
CACHE = OUT / "cache"
DATA = ROOT / "data" / "v219"

CONDITIONS = ("clean", "nopunct_all", "nopunct_all_lower")
SPLITS = ("train", "dev", "test")

TREEBANKS = [
    "English-EWT", "English-GUM", "English-PUD",
    "French-GSD", "German-GSD", "Hindi-HDTB", "Italian-ISDT",
    "Korean-Kaist", "Polish-PDB", "Russian-PUD", "Russian-SynTagRus",
    "Russian-Taiga", "Spanish-AnCora", "Spanish-GSD", "Spanish-PUD",
    "Turkish-BOUN", "Turkish-IMST",
]

# test-only PUD sets use the same-language train data (recorded everywhere)
PUD_TRAIN_SOURCE = {
    "English-PUD": ["English-EWT", "English-GUM"],
    "Russian-PUD": ["Russian-SynTagRus"],
    "Spanish-PUD": ["Spanish-AnCora", "Spanish-GSD"],
    # 7 parallel PUD test sets (v219 addition, DATA.md appendix)
    "German-PUD": ["German-GSD"],
    "French-PUD": ["French-GSD"],
    "Italian-PUD": ["Italian-ISDT"],
    "Polish-PUD": ["Polish-PDB"],
    "Korean-PUD": ["Korean-Kaist"],
    "Hindi-PUD": ["Hindi-HDTB"],
    "Turkish-PUD": ["Turkish-IMST", "Turkish-BOUN"],
}
TRAIN_TREEBANKS = [t for t in TREEBANKS if t not in PUD_TRAIN_SOURCE]

# the 7 additional PUD test sets (records only; not part of the
# core-17 macro; reported in the separate 10-language PUD table)
PUD_EXTRA = ["German-PUD", "French-PUD", "Italian-PUD", "Polish-PUD",
             "Korean-PUD", "Hindi-PUD", "Turkish-PUD"]
# all 10 PUD sets for the PUD language table (en, ru, es + 7 new)
PUD_ALL10 = ["English-PUD", "Russian-PUD", "Spanish-PUD"] + PUD_EXTRA

# every test set processed by the runners: core 17 + 7 extra PUD
ALL_SETS = TREEBANKS + PUD_EXTRA

ONE_FEATURES = ("suf1", "suf2", "suf3", "word", "next")

N_BOOT = 10000
BOOT_SEED = 0
THRESHOLD_GRID = [round(0.01 * i, 2) for i in range(1, 100)]

VERSION = "lexical-v1"


def data_dir(treebank: str, split: str, condition: str) -> Path:
    return DATA / treebank / split / condition


def load_split(treebank: str, split: str, condition: str):
    """(text, gold, para, units) with gold/para/units aligned to the variant."""
    d = data_dir(treebank, split, condition)
    text = (d / "text.txt").read_text(encoding="utf-8")
    gold = set(json.loads((d / "gold.json").read_text(encoding="utf-8")))
    para = set(json.loads((d / "para.json").read_text(encoding="utf-8")))
    # meta.json lives at data/v219/<TB>/<split>/meta.json
    meta = json.loads((DATA / treebank / split / "meta.json").read_text(
        encoding="utf-8"))
    units = meta["units"][condition]
    return text, gold, para, units


def candidates_labels(text: str, gold: set, para: set):
    """Candidates minus paragraph ends + labels; verifies para offsets."""
    from microsplit.triggers import candidate_positions, paragraph_end_offsets
    computed = paragraph_end_offsets(text)
    if computed != para:
        raise AssertionError(
            f"para.json {len(para)} != paragraph_end_offsets(text) "
            f"{len(computed)}; first asymmetric: "
            f"{sorted(computed ^ para)[:5]}")
    cand = [c for c in candidate_positions(text) if c not in para]
    y = [1 if c in gold else 0 for c in cand]  # cand has no para ends
    return cand, y


def counts_nonpara(pred_offsets, gold: set, para: set, units):
    """metrics2 per-unit nonpara counts (tp, fp, fn)."""
    from microsplit import metrics2
    if pred_offsets and max(pred_offsets) >= sum(u[1] for u in units):
        # units partition [0, len(text)); pred must live inside
        lo, hi = min(u[0] for u in units), max(u[1] for u in units)
        pred_offsets = [p for p in pred_offsets if lo <= p <= hi]
    return metrics2.counts_per_unit(pred_offsets, gold, para, units,
                                    mode=metrics2.NONPARA)


def prf_from_counts(tp, fp, fn) -> dict:
    tp_s, fp_s, fn_s = int(tp.sum()), int(fp.sum()), int(fn.sum())
    p = tp_s / (tp_s + fp_s) if tp_s + fp_s else 0.0
    r = tp_s / (tp_s + fn_s) if tp_s + fn_s else 0.0
    return {"precision": p, "recall": r,
            "f1": 2 * p * r / (p + r) if p + r else 0.0}


def env_threads(n: int = 2) -> None:
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[v] = str(n)


# --------------------------------------------------------------------------
# feature-cache + evaluation helpers
# --------------------------------------------------------------------------

def cache_path(treebank: str, split: str, condition: str,
               side: str = "both") -> Path:
    suffix = "" if side == "both" else f"__side_{side}"
    return CACHE / f"{treebank}__{split}__{condition}{suffix}.npz"


def load_cache(treebank: str, split: str, condition: str,
               side: str = "both"):
    """(X csr, cand int64 array, y int8 array) for a featurized case."""
    from scipy import sparse
    p = cache_path(treebank, split, condition, side)
    if not p.exists():
        raise FileNotFoundError(p)
    z = np.load(p)
    X = sparse.csr_matrix((z["data"], z["indices"], z["indptr"]),
                          shape=tuple(z["shape"]))
    return X, z["cand"], z["y"]


def onefeat_path(treebank: str, condition: str) -> Path:
    return CACHE / f"{treebank}__train__{condition}__onefeat.json"


def onefeat_paths(treebank: str, condition: str) -> list:
    """Train-count file(s) backing a model: own for train treebanks,
    the same-language source files for the test-only PUD sets."""
    if treebank in PUD_TRAIN_SOURCE:
        return [onefeat_path(t, condition)
                for t in PUD_TRAIN_SOURCE[treebank]]
    return [onefeat_path(treebank, condition)]


def load_onefeat_models(treebank: str, condition: str) -> dict:
    """Merged {feature: OneFeatureLookup} for a treebank (or PUD sources).

    The prior is the pooled train positive rate over the merged counts
    (sum of positives / sum of candidates over the source train splits);
    identical to the single-treebank prior when there is one source.
    """
    from microsplit.lexical import OneFeatureLookup
    merged: dict = {}
    prior_pos = 0
    prior_n = 0
    for path in onefeat_paths(treebank, condition):
        doc = json.loads(path.read_text(encoding="utf-8"))
        for f, d in doc["pos"].items():
            m = merged.setdefault(f, {"pos": {}, "tot": {}})
            for v, k in d.items():
                m["pos"][v] = m["pos"].get(v, 0) + k
        for f, d in doc["tot"].items():
            m = merged.setdefault(f, {"pos": {}, "tot": {}})
            for v, k in d.items():
                m["tot"][v] = m["tot"].get(v, 0) + k
        prior_pos += sum(doc["pos"]["word"].values())
        prior_n += doc["n_candidates"]
    prior = prior_pos / prior_n if prior_n else 0.0
    return {f: OneFeatureLookup(m["pos"], m["tot"], prior)
            for f, m in merged.items()}


def one_feature_scores(treebank: str, split: str, condition: str,
                       models: dict):
    """Per-candidate one-feature scores on one split.

    Returns (scores {feature: float64 array}, cand, y, gold, para, units);
    a fresh LocalWords pass over the split text (cheap: dev/test only).
    """
    from microsplit.lexical import LocalWords, one_feature_values_from
    text, gold, para, units = load_split(treebank, split, condition)
    cand, y = candidates_labels(text, gold, para)
    lw = LocalWords(text)
    scores = {f: np.empty(len(cand), dtype=np.float64)
              for f in ONE_FEATURES}
    for i, p in enumerate(cand):
        w = lw.words_at(p)
        vals = one_feature_values_from(w[0], w[2])
        for f, v in vals.items():
            scores[f][i] = models[f].score(v)
    return scores, np.asarray(cand), np.asarray(y), gold, para, units


def sweep_f1(scores, y, grid) -> dict:
    """F1 at every threshold in `grid` for predictions score >= t.

    Difference-free shortcut for threshold tuning: the totals of the
    nonpara counts do not depend on the unit partition, so the sweep is
    computed from sorted scores. The final chosen threshold is always
    re-counted with metrics2.counts_per_unit by the caller.
    """
    scores = np.asarray(scores, dtype=np.float64)
    y = np.asarray(y)
    order = np.argsort(-scores, kind="stable")
    s_desc = scores[order]
    y_desc = y[order]
    cum_tp = np.cumsum(y_desc)
    total_pos = int(y.sum())
    t_arr = np.asarray(grid, dtype=np.float64)
    k = np.searchsorted(-s_desc, -t_arr, side="right")
    tp = np.where(k > 0, cum_tp[np.maximum(k - 1, 0)], 0)
    fp = k - tp
    fn = total_pos - tp
    denom = 2 * tp + fp + fn
    f1 = np.where(denom > 0, 2 * tp / np.where(denom > 0, denom, 1), 0.0)
    return {float(t): float(f) for t, f in zip(t_arr, f1)}


def best_threshold(scores, y, grid=None):
    """(threshold, f1) maximizing F1; smaller threshold wins ties."""
    grid = grid if grid is not None else THRESHOLD_GRID
    f1s = sweep_f1(scores, y, grid)
    t = max(f1s, key=lambda x: (f1s[x], -x))
    return t, f1s[t]


def sweep_counts(scores, y, grid):
    """(tp, fp, fn) int arrays indexed by grid position for score >= t."""
    scores = np.asarray(scores, dtype=np.float64)
    y = np.asarray(y)
    order = np.argsort(-scores, kind="stable")
    s_desc = scores[order]
    y_desc = y[order]
    cum_tp = np.cumsum(y_desc)
    total_pos = int(y.sum())
    t_arr = np.asarray(grid, dtype=np.float64)
    k = np.searchsorted(-s_desc, -t_arr, side="right")
    tp = np.where(k > 0, cum_tp[np.maximum(k - 1, 0)], 0)
    fp = k - tp
    fn = total_pos - tp
    return (tp.astype(np.int64), fp.astype(np.int64), fn.astype(np.int64))


def pooled_best_threshold(counts_per_set_list, grid=None):
    """(threshold, f1) maximizing the POOLED micro F1 over several sets.

    counts_per_set_list: list of (tp, fp, fn) grid-indexed arrays from
    sweep_counts (one per set), summed into pooled counts per threshold.
    """
    grid = grid if grid is not None else THRESHOLD_GRID
    tps = np.sum([c[0] for c in counts_per_set_list], axis=0)
    fps = np.sum([c[1] for c in counts_per_set_list], axis=0)
    fns = np.sum([c[2] for c in counts_per_set_list], axis=0)
    denom = 2 * tps + fps + fns
    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = np.where(denom > 0, 2 * tps / np.where(denom > 0, denom, 1),
                      0.0)
    best = int(np.argmax(f1))
    # tie-break to the smaller threshold
    for i in range(len(f1)):
        if f1[i] == f1[best] and grid[i] < grid[best]:
            best = i
    return float(grid[best]), float(f1[best])


def evaluate_scores(scores, cand, y, gold, para, units, thr) -> dict:
    """Full record at one threshold: nonpara counts + bootstrap + AP.

    Returns F1 with 95% bootstrap CI (metrics2 units), P, R,
    average precision, and the per-unit counts for macro/paired reuse.
    """
    from sklearn.metrics import average_precision_score
    from microsplit import metrics2
    cand = np.asarray(cand)
    y = np.asarray(y)
    pred = cand[np.asarray(scores) >= thr].tolist()
    tp, fp, fn = metrics2.counts_per_unit(pred, gold, para, units,
                                          mode=metrics2.NONPARA)
    boot = metrics2.bootstrap_ci((tp, fp, fn), n=N_BOOT, seed=BOOT_SEED)
    prf = prf_from_counts(tp, fp, fn)
    return {
        "f1": boot["f1"], "ci_low": boot["ci_low"],
        "ci_high": boot["ci_high"],
        "precision": prf["precision"], "recall": prf["recall"],
        "threshold": float(thr),
        "ap": float(average_precision_score(y.astype(int),
                                            np.asarray(scores))),
        "n_candidates": int(len(cand)),
        "n_pred": int(len(pred)),
        "gold_nonpara": int(y.sum()),
        "counts": {"tp": [int(x) for x in tp],
                   "fp": [int(x) for x in fp],
                   "fn": [int(x) for x in fn]},
    }
