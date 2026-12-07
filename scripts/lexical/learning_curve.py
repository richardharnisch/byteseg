#!/usr/bin/env python
"""Learning curve for lex-LR on nopunct_all_lower.

Per test set (17, PUD sets incl. their transferred models): train on a
contiguous prefix of the train split (first k bootstrap units of
meta.json units["nopunct_all_lower"]; k = round(frac * n_units),
documents where the split has doc units, sentences/contiguous blocks
otherwise) for frac in {1/16, 1/8, 1/4, 1/2, 1}; the frac=1 column
reuses the main lex-LR row from results.json (no refit).

C is the C the full-data main model tuned on that dev split (not
re-tuned per fraction); the threshold is tuned per fraction on the
FULL dev split (fixed across fractions, so the curve measures the
train-size effect on a fixed dev/test protocol).

Output: results/lexical/learning_curve.json
records[treebank][frac] = {f1, ci_low, ci_high, ap, precision, recall,
threshold, n_train_candidates, k_units, cut}.

Usage: nice -n 5 .venv/bin/python scripts/lexical/learning_curve.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from scipy import sparse  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

from common import (ALL_SETS, OUT, PUD_TRAIN_SOURCE, THRESHOLD_GRID,  # noqa: E402
                    best_threshold, env_threads, evaluate_scores,
                    load_cache, load_split, pooled_best_threshold,
                    sweep_counts)

RESULTS = OUT / "results.json"
OUTPATH = OUT / "learning_curve.json"
CONDITION = "nopunct_all_lower"
LR_SOLVER = "liblinear"
FRACTIONS = [1 / 16, 1 / 8, 1 / 4, 1 / 2]


def sources_of(tb: str) -> list:
    return PUD_TRAIN_SOURCE.get(tb, [tb])


def main() -> None:
    env_threads(2)
    main_doc = json.loads(RESULTS.read_text(encoding="utf-8"))
    doc = (json.loads(OUTPATH.read_text(encoding="utf-8"))
           if OUTPATH.exists() else {"meta": {
               "condition": CONDITION,
               "unit_rule": ("first k = round(frac*n) bootstrap units "
                             "of the train split (contiguous prefix)"),
               "C": "full-data lex_lr C per treebank (not re-tuned)",
               "threshold": ("dev-tuned per fraction on the FULL dev "
                             "split"),
               "fractions": FRACTIONS + [1.0]},
           "records": {}})
    recs = doc["records"]
    fitted = {}   # (srcs, fraction) -> (thr, dev_f1, clf) reuse across
    #              sets with the same train sources (de-PUD reuses de-GSD
    #              fraction fits etc.)
    for tb in ALL_SETS:
        recs.setdefault(tb, {})
        main_rec = main_doc["records"][f"{tb}__{CONDITION}__lex_lr"]
        C = main_rec["C"]
        recs[tb]["1.0"] = {
            "f1": main_rec["test"]["f1"],
            "ci_low": main_rec["test"]["ci_low"],
            "ci_high": main_rec["test"]["ci_high"],
            "ap": main_rec["test"]["ap"],
            "precision": main_rec["test"]["precision"],
            "recall": main_rec["test"]["recall"],
            "threshold": main_rec["test"]["threshold"],
            "C": C,
        }
        srcs = sources_of(tb)
        for frac in FRACTIONS:
            fs = f"{frac:.4f}".rstrip("0")
            if fs in recs[tb]:
                continue
            fkey = (tuple(srcs), frac)
            if fkey in fitted:
                thr, dev_f1, clf = fitted[fkey]
                print(f"  {tb} frac {fs}: reusing fitted model "
                      f"({'+'.join(srcs)})", flush=True)
            else:
                Xs, ys = [], []
                k_units = []
                cut_tot = 0
                for s in srcs:
                    units = load_split(s, "train", CONDITION)[3]
                    k = max(1, int(round(frac * len(units))))
                    cut = units[k - 1][1]
                    X_tr, cand_tr, y_tr = load_cache(s, "train", CONDITION)
                    m = int(np.searchsorted(cand_tr, cut))
                    Xs.append(X_tr[:m])
                    ys.append(np.asarray(y_tr[:m]).astype(int))
                    k_units.append((s, k, len(units), m))
                    cut_tot += m
                X = Xs[0] if len(Xs) == 1 else sparse.vstack(
                    Xs, format="csr")
                y = np.concatenate(ys)
                del Xs, ys
                clf = LogisticRegression(solver=LR_SOLVER, C=C,
                                         max_iter=200, random_state=0)
                t0 = time.time()
                clf.fit(X, y)
                fit_s = time.time() - t0
                del X, y
                dev_sets = [load_cache(s, "dev", CONDITION)
                            for s in srcs]
                if len(srcs) == 1:
                    thr, dev_f1 = best_threshold(
                        clf.predict_proba(dev_sets[0][0])[:, 1],
                        dev_sets[0][2])
                else:
                    cnt = []
                    for (Xd, _, yd) in dev_sets:
                        sd = clf.predict_proba(Xd)[:, 1]
                        cnt.append(sweep_counts(sd, yd, THRESHOLD_GRID))
                    thr, dev_f1 = pooled_best_threshold(cnt)
                fitted[fkey] = (thr, dev_f1, clf, fit_s, cut_tot, k_units)
            thr, dev_f1, clf, fit_s, cut_tot, k_units = fitted[fkey]
            te_X, te_cand, te_y = load_cache(tb, "test", CONDITION)
            text, gold, para, units = load_split(tb, "test", CONDITION)
            s_te = clf.predict_proba(te_X)[:, 1]
            del clf
            ev = evaluate_scores(s_te, te_cand, te_y, gold, para, units,
                                 thr)
            recs[tb][fs] = {**ev, "C": C,
                            "n_train_candidates": int(cut_tot),
                            "units": [[s, k, n, m]
                                      for s, k, n, m in k_units],
                            "fit_s": fit_s}
            OUTPATH.write_text(json.dumps(doc, indent=1), encoding="utf-8")
            print(f"{tb} frac {fs}: k {k_units} F1 {ev['f1']:.4f} "
                  f"AP {ev['ap']:.4f} ({fit_s:.0f}s)", flush=True)
    print(f"done -> {OUTPATH}")


if __name__ == "__main__":
    main()
