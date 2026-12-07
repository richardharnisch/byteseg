#!/usr/bin/env python
"""Benchmark LR solvers for lex-LR and scan the C landscape (diagnostic).

Fits LogisticRegression(solver=liblinear / saga) and SGDClassifier
(log_loss) on cached hashed features, reports fit wall time + dev
nonpara F1 at the dev-tuned threshold (grid 0.01-0.99).

Writeup target: pick (solver, C grid) for scripts/lexical/run_lexical.py.
Not part of the reported results; output goes to stdout only.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import (CONDITIONS, TRAIN_TREEBANKS, best_threshold,  # noqa: E402
                    env_threads, load_cache, load_split,
                    candidates_labels)
from microsplit import metrics2  # noqa: E402


def fit_scores(solver: str, C: float, X_tr, y_tr, X_dev):
    from sklearn.linear_model import LogisticRegression, SGDClassifier
    if solver == "sgd":
        clf = SGDClassifier(loss="log_loss", alpha=C, max_iter=10,
                            tol=1e-4, random_state=0)
    else:
        clf = LogisticRegression(solver=solver, C=C, max_iter=200,
                                 random_state=0)
    t0 = time.time()
    clf.fit(X_tr, y_tr)
    dt = time.time() - t0
    s = clf.predict_proba(X_dev)[:, 1]
    return clf, dt, s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--treebank", default="English-EWT")
    ap.add_argument("--condition", default="nopunct_all_lower")
    ap.add_argument("--solvers", default="liblinear,saga,sgd")
    ap.add_argument("--cgrid", default="0.01,0.1,1,10")
    args = ap.parse_args()
    env_threads(2)

    X_tr, _, y_tr = load_cache(args.treebank, "train", args.condition)
    X_dev, cand_dev, y_dev = load_cache(args.treebank, "dev", args.condition)
    _, gold, para, units = load_split(args.treebank, "dev", args.condition)
    y_tr = y_tr.astype(int)
    print(f"{args.treebank} {args.condition}: train {X_tr.shape}, "
          f"prior {y_tr.mean():.4f}; dev {X_dev.shape}")

    def dev_f1_at(scores):
        t, _ = best_threshold(scores, y_dev)
        pred = set(cand_dev[np.asarray(scores) >= t].tolist())
        tp, fp, fn = metrics2.counts_per_unit(pred, gold, para, units,
                                              mode=metrics2.NONPARA)
        return metrics2.f1_from_counts(tp, fp, fn), t

    for solver in args.solvers.split(","):
        grid = (args.cgrid.split(",") if solver != "sgd"
                else ["1e-6", "1e-5", "1e-4"])
        for c in grid:
            try:
                _, dt, s = fit_scores(solver, float(c), X_tr, y_tr, X_dev)
                f1, t = dev_f1_at(s)
                print(f"  {solver:9s} C/alpha={c:>7s} fit {dt:6.1f}s "
                      f"dev F1 {f1:.4f} (thr {t})", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"  {solver} C={c} FAILED: {type(e).__name__}: {e}",
                      flush=True)


if __name__ == "__main__":
    main()
