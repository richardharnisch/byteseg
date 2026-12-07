#!/usr/bin/env python
"""Left-vs-right feature ablation for lex-LR on nopunct_all_lower.

For each of the 17 test sets: lex-LR trained on left-only features
(7 tokens: prev-word suffixes 1-4, prev word, prev-word last-char
class, word bigram left) vs right-only features (8 tokens: next word,
next-word prefixes 1-3, next-word first-char class + case pattern, word
bigram right, char immediately after the candidate) vs the BOTH model
of the main run (copied into the output for convenience).

C is NOT re-tuned per side: every side model uses the C its BOTH
counterpart tuned on the same dev split (keeps the ablation about
feature side, not about per-side regularization limbs). Thresholds ARE
tuned per side on the same dev split as the main run (own dev, pooled
same-language dev for the PUD transfers). Transfers: the 3 PUD sets
use the same concatenation of same-language train data as the main
lex-LR row (English-PUD <- EWT+GUM, ...).

Output: results/lexical/ablation.json with per-set test records
(F1/CI/AP/P/R/thr) for models lex_lr_left and lex_lr_right;
results.json records (lex_lr, both) are referenced, not copied.

Usage: nice -n 5 .venv/bin/python scripts/lexical/ablation.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from scipy import sparse  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

from common import (OUT, PUD_TRAIN_SOURCE, THRESHOLD_GRID, TREEBANKS,  # noqa: E402
                    best_threshold, env_threads, evaluate_scores,
                    load_cache, pooled_best_threshold, sweep_counts)
import common  # noqa: E402

RESULTS = OUT / "results.json"
APBL = OUT / "ablation.json"
CONDITION = "nopunct_all_lower"
LR_SOLVER = "liblinear"


def sources_of(tb: str) -> list:
    return PUD_TRAIN_SOURCE.get(tb, [tb])


def load_results() -> dict:
    return json.loads(RESULTS.read_text(encoding="utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", required=True, choices=["left", "right"])
    args = ap.parse_args()
    env_threads(2)
    side = args.side
    main_doc = load_results()
    doc = (json.loads(APBL.read_text(encoding="utf-8"))
           if APBL.exists() else {"meta": {}, "records": {}})
    doc["meta"] = {
        "condition": CONDITION,
        "C": "same C as the both-sides lex-LR row (per treebank)",
        "thresholds": "dev-tuned per side, same dev split as main",
        "features": ("left: " + "suf1-4, prev, prevclass, bigl; "
                     "right: next, npre1-3, nextclass, nextcase, bigr, "
                     "after"),
        "scope": ("all test sets incl. the 10 PUD transfers (source "
                  "models reused within a run)"),
    }
    recs = doc["records"]
    model = f"lex_lr_{side}"
    fitted = {}   # tuple(sources) -> fitted clf + tuned (thr, dev_f1)
    for tb in common.ALL_SETS:
        key = f"{tb}__{model}"
        if key in recs:
            continue
        main_rec = main_doc["records"].get(
            f"{tb}__{CONDITION}__lex_lr")
        if main_rec is None:
            raise SystemExit(f"run run_lexical.py --part lexlr "
                             f"--condition {CONDITION} first")
        C = main_rec["C"]
        srcs = sources_of(tb)
        reused_from = None
        skey = tuple(srcs)
        if skey in fitted:
            thr, dev_f1, clf, fit_s = fitted[skey]
            reused_from = "+".join(srcs)
            print(f"  {tb} {side}: reusing fitted model "
                  f"({reused_from})", flush=True)
        else:
            X_tr = sparse.vstack(
                [load_cache(s, "train", CONDITION, side)[0]
                 for s in srcs], format="csr")
            y_tr = np.concatenate(
                [np.asarray(load_cache(s, "train", CONDITION, side)[2])
                 .astype(int) for s in srcs])
            dev_sets = [load_cache(s, "dev", CONDITION, side)
                        for s in srcs]
            clf = LogisticRegression(solver=LR_SOLVER, C=C, max_iter=200,
                                     random_state=0)
            t0 = time.time()
            clf.fit(X_tr, y_tr)
            del X_tr, y_tr
            if len(srcs) == 1:
                X, _, y = dev_sets[0]
                thr, dev_f1 = best_threshold(
                    clf.predict_proba(X)[:, 1], y)
            else:
                cnt = []
                for (X, _, y) in dev_sets:
                    s = clf.predict_proba(X)[:, 1]
                    cnt.append(sweep_counts(s, y, THRESHOLD_GRID))
                thr, dev_f1 = pooled_best_threshold(cnt)
            fitted[skey] = (thr, dev_f1, clf, time.time() - t0)
            fit_s = fitted[skey][3]
        te_X, te_cand, te_y = load_cache(tb, "test", CONDITION, side)
        text, gold, para, units = common.load_split(tb, "test", CONDITION)
        s_te = clf.predict_proba(te_X)[:, 1]
        del clf
        ev = evaluate_scores(s_te, te_cand, te_y, gold, para, units, thr)
        recs[key] = {
            "treebank": tb, "condition": CONDITION, "model": model,
            "train_source": srcs, "C": C, "solver": LR_SOLVER,
            "threshold_source": main_rec["threshold_source"],
            "dev_f1_at_thr": dev_f1, "fit_s": fit_s,
            "model_reused_from": reused_from,
            "test": ev,
        }
        APBL.write_text(json.dumps(doc, indent=1), encoding="utf-8")
        print(f"{tb} {side}: thr {thr} test F1 {ev['f1']:.4f} "
              f"AP {ev['ap']:.4f} [{ev['ci_low']:.4f}, "
              f"{ev['ci_high']:.4f}]", flush=True)
    print(f"done -> {APBL}")


if __name__ == "__main__":
    main()
