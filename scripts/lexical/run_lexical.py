#!/usr/bin/env python
"""Train and evaluate the lexical baselines (one-feature + lex-LR).

Every finished (treebank, condition, model) record is written
incrementally to results/lexical/results.json and skipped on rerun.

Parts:
- "onefeat": five one-feature lookups for the 17 test sets
  (per treebank for the 14 train treebanks, merged same-language
  counts + pooled same-language dev thresholds for the 3 PUD sets);
- "lexlr":   lex-LR per treebank (14) + the 3 PUD transfer models
  (fit on the same-language train concatenation, threshold tuned on
  the pooled same-language dev);
- "multi":   ONE multilingual lex-LR per condition (training data =
  all 14 train treebanks), one row per test set; per-set thresholds on
  the set's own dev split (PUD sets: pooled same-language dev); C
  tuned once per condition by macro dev F1 over the 14 dev sets, then
  cached in results/lexical/multi_fit__<condition>.json.

Protocol per record: dev nonpara F1 tuning on the 0.01-0.99 grid
(smaller threshold wins ties, predictions are score >= threshold) ->
test nonpara F1 + bootstrap 95% CI (metrics2 units, n=10000, seed 0),
AP, P, R at that threshold. Natural class ratio, no reweighting.

Usage (from sat-cascade/, nice'd, 2 threads):
  nice -n 5 .venv/bin/python scripts/lexical/run_lexical.py \
      --part onefeat --condition nopunct_all_lower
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

from common import (ALL_SETS, BOOT_SEED, CONDITIONS, N_BOOT, ONE_FEATURES,  # noqa: E402
                    OUT, PUD_TRAIN_SOURCE, THRESHOLD_GRID,
                    TRAIN_TREEBANKS, TREEBANKS, best_threshold,
                    env_threads, evaluate_scores, load_cache,
                    load_onefeat_models, one_feature_scores,
                    pooled_best_threshold, sweep_counts)
import common  # noqa: E402

RESULTS = OUT / "results.json"

# lex-LR solver + C grid (benchmarked by scripts/lexical/bench_solver.py);
# the per-treebank rows use liblinear; the multilingual row uses SGD
# (log_loss) with an alpha grid (fit is ~25x faster on the 5.4M-row
# concatenated training matrix; dev F1 within ~0.006 of liblinear on
# the EWT benchmark - see the LEXICAL.md protocol notes)
LR_SOLVER = "liblinear"
LR_C_GRID = [0.1, 1.0, 10.0]
MULTI_SOLVER = "sgd"
MULTI_PARAM_GRID = [1e-6, 1e-5, 1e-4]


def sources_of(tb: str) -> list:
    return PUD_TRAIN_SOURCE.get(tb, [tb])


def threshold_source(tb: str) -> str:
    if tb in PUD_TRAIN_SOURCE:
        return "pooled " + "+".join(PUD_TRAIN_SOURCE[tb]) + " dev"
    return "own dev"


def load_results() -> dict:
    if RESULTS.exists():
        return json.loads(RESULTS.read_text(encoding="utf-8"))
    return {"meta": {"protocol": PROTOCOL_NOTES}, "records": {}}


def save_results(doc: dict) -> None:
    doc["meta"]["protocol"] = PROTOCOL_NOTES
    RESULTS.write_text(json.dumps(doc, indent=1), encoding="utf-8")


def rec_key(tb: str, cond: str, model: str) -> str:
    return f"{tb}__{cond}__{model}"


# --------------------------------------------------------------------------
# one-feature lookups
# --------------------------------------------------------------------------

def run_onefeat(condition: str, doc: dict, only: list = None) -> None:
    recs = doc["records"]
    for tb in (only or ALL_SETS):
        pending = [f for f in ONE_FEATURES
                   if rec_key(tb, condition, f) not in recs]
        if not pending:
            continue
        models = load_onefeat_models(tb, condition)
        srcs = sources_of(tb)
        dev_sets = [one_feature_scores(s, "dev", condition, models)
                    for s in srcs]
        te = one_feature_scores(tb, "test", condition, models)
        for f in pending:
            cnt = [sweep_counts(d[0][f], d[2], THRESHOLD_GRID)
                   for d in dev_sets]
            if len(cnt) == 1:
                thr, dev_f1 = best_threshold(dev_sets[0][0][f],
                                             dev_sets[0][2])
            else:
                thr, dev_f1 = pooled_best_threshold(cnt)
            ev = evaluate_scores(te[0][f], te[1], te[2], te[3], te[4],
                                 te[5], thr)
            recs[rec_key(tb, condition, f)] = {
                "treebank": tb, "condition": condition, "model": f,
                "train_source": srcs,
                "prior": models[f].prior,
                "threshold_source": threshold_source(tb),
                "dev_f1_at_thr": dev_f1,
                "test": ev,
            }
            save_results(doc)
            print(f"{tb} {condition} {f}: thr {thr:.2f} dev F1 "
                  f"{dev_f1:.4f} test F1 {ev['f1']:.4f} AP {ev['ap']:.4f}"
                  f" [{ev['ci_low']:.4f}, {ev['ci_high']:.4f}]",
                  flush=True)


# --------------------------------------------------------------------------
# lex-LR (per treebank + PUD transfers)
# --------------------------------------------------------------------------

def _lr(X, y, C: float):
    clf = LogisticRegression(solver=LR_SOLVER, C=C, max_iter=200,
                             random_state=0)
    t0 = time.time()
    clf.fit(X, y)
    return clf, time.time() - t0


def scores_of(clf, sets_) -> list:
    """Dev/test scores for [(X, cand, y), ...]."""
    return [clf.predict_proba(d[0])[:, 1] for d in sets_]


def dev_tune(clf, dev_sets, sources) -> tuple:
    """(threshold, dev_f1) on own dev (single source) or pooled dev."""
    if len(sources) == 1:
        X, _, y = dev_sets[0]
        return best_threshold(clf.predict_proba(X)[:, 1], y)
    cnt = []
    for (X, _, y) in dev_sets:
        s = clf.predict_proba(X)[:, 1]
        cnt.append(sweep_counts(s, y, THRESHOLD_GRID))
    return pooled_best_threshold(cnt)


def run_lexlr(condition: str, doc: dict, fitted_cache: dict = None,
              grid=None, seed_model: str = None,
              only: list = None) -> None:
    """Fit lex-LR per test set over a C `grid`, with optional seeding.

    seed_model: model name whose records (in the MAIN results.json)
    hold C=10 fits + dev thresholds + test results (the earlier
    C in {0.1,1,10} runs).  When 10.0 is in the grid and a seed record
    exists (same C=10, same deterministic liblinear fit), its dev
    point substitutes for a fresh C=10 fit; if C=10 wins the scan, the
    seed's test record is copied verbatim (no refit, no re-prediction)
    and the C=10 probs files stay as they are. If C=10 wins and a
    later set reuses the same sources (PUD transfer), the C=10 model
    is refit once for that test scoring.
    """
    recs = doc["records"]
    model = "lex_lr"
    grid = list(grid) if grid else LR_C_GRID
    seeds = load_seed_records(seed_model)
    for tb in (only or ALL_SETS):
        key = rec_key(tb, condition, model)
        if key in recs:
            continue
        srcs = sources_of(tb)
        skey = tuple(srcs)
        reuse = None
        if (fitted_cache or {}).get(skey) and \
                fitted_cache[skey]["condition"] == condition:
            reuse = fitted_cache[skey]
        if reuse is None:
            X_tr = sparse.vstack([load_cache(s, "train", condition)[0]
                                  for s in srcs], format="csr")
            y_tr = np.concatenate(
                [np.asarray(load_cache(s, "train", condition)[2]).astype(int)
                 for s in srcs])
            dev_sets = [load_cache(s, "dev", condition) for s in srcs]
            seed = seeds.get(f"{tb}__{condition}__{seed_model}") \
                if seed_model else None
            scan = {}
            for C in grid:
                if C == 10.0 and seed is not None:
                    if abs(float(seed["C"]) - 10.0) > 1e-12:
                        raise SystemExit(f"seed {tb} {condition}: C "
                                         f"{seed['C']} != 10")
                    scan[C] = {
                        "thr": seed["test"]["threshold"],
                        "dev_f1": seed["dev_f1_at_thr"],
                        "clf": None, "fit_s": 0.0, "seeded": True}
                else:
                    clf, dt = _lr(X_tr, y_tr, C)
                    thr, dev_f1 = dev_tune(clf, dev_sets, srcs)
                    scan[C] = {"thr": thr, "dev_f1": dev_f1,
                               "clf": clf, "fit_s": dt, "seeded": False}
            del X_tr, y_tr
            for C, sc in scan.items():
                print(f"  {tb} {condition} C={C:g}: dev F1 "
                      f"{sc['dev_f1']:.4f} thr {sc['thr']}"
                      f"{' (seeded)' if sc['seeded'] else ''}",
                      flush=True)
            best_C = max(scan, key=lambda c: (scan[c]["dev_f1"], -c))
            winner = scan[best_C]
            fit_s = sum(sc["fit_s"] for sc in scan.values())
            if fitted_cache is not None:
                fitted_cache[skey] = {"C": best_C, "thr": winner["thr"],
                                      "dev_f1": winner["dev_f1"],
                                      "clf": winner["clf"],
                                      "fit_s": fit_s,
                                      "condition": condition}
        else:
            best_C = reuse["C"]
            thr = reuse["thr"]
            dev_f1 = reuse["dev_f1"]
            fit_s = reuse["fit_s"]
            print(f"  {tb} {condition}: reusing fitted model "
                  f"({'+'.join(srcs)}, C {best_C:g})", flush=True)
        te_X, te_cand, te_y = load_cache(tb, "test", condition)
        text, gold, para, units = common.load_split(tb, "test", condition)
        imported = None
        if reuse is None and best_C == 10.0 and seed is not None \
                and scan[10.0]["seeded"]:
            imported = seed["test"]      # C=10 won: copy verbatim
        if imported is not None:
            ev = dict(imported)
            print(f"  {tb} {condition}: C=10 won the wide scan; "
                  f"test record copied from the seed", flush=True)
        else:
            clf = reuse["clf"] if reuse is not None else winner["clf"]
            if clf is None:
                # same-source reuse of a seeded C=10 winner: refit
                X_tr = sparse.vstack(
                    [load_cache(s, "train", condition)[0]
                     for s in srcs], format="csr")
                y_tr = np.concatenate(
                    [np.asarray(load_cache(s, "train", condition)[2])
                     .astype(int) for s in srcs])
                clf, rdt = _lr(X_tr, y_tr, best_C)
                del X_tr, y_tr
                if reuse is not None:
                    reuse["clf"] = clf
                if fitted_cache is not None and skey in fitted_cache:
                    fitted_cache[skey]["clf"] = clf
            s_te = clf.predict_proba(te_X)[:, 1]
            del clf
            (OUT / "probs").mkdir(exist_ok=True)
            # scores dumped for the truncated-text pilot comparison later
            np.save(OUT / "probs" / f"lex_lr__{tb}__{condition}.npy",
                    s_te)
            ev = evaluate_scores(s_te, te_cand, te_y, gold, para, units,
                                 thr)
        wide = {}
        if reuse is None:
            wide = {
                "grid": [f"{C:g}" for C in grid],
                "dev_f1_by_C": {f"{C:g}": scan[C]["dev_f1"]
                                 for C in scan},
                "dev_thr_by_C": {f"{C:g}": scan[C]["thr"] for C in scan},
                "chosen_C": best_C,
                "c10_seeded": bool(seed is not None and 10.0 in scan
                                   and scan[10.0]["seeded"]),
                "c10_dev_f1": (scan[10.0]["dev_f1"] if 10.0 in scan
                               else None),
                "c10_test_f1": (seed["test"]["f1"]
                                if (seed is not None and 10.0 in scan
                                    and scan[10.0]["seeded"]) else None),
                "vs_c10": {
                    "dev_dF1": (winner["dev_f1"]
                                - seed["dev_f1_at_thr"])
                    if (seed is not None and 10.0 in scan
                        and scan[10.0]["seeded"]) else None,
                    "test_dF1": (ev["f1"] - seed["test"]["f1"])
                    if (seed is not None and 10.0 in scan
                        and scan[10.0]["seeded"]) else None,
                },
            }
        recs[key] = {
            "treebank": tb, "condition": condition, "model": model,
            "train_source": srcs,
            "C": best_C, "solver": LR_SOLVER,
            "threshold_source": threshold_source(tb),
            "dev_f1_at_thr": dev_f1,
            "fit_s": fit_s,
            "model_reused_from": (("+".join(srcs))
                                  if reuse is not None else None),
            "wideC": wide,
            "test": ev,
        }
        save_results(doc)
        print(f"{tb} {condition} lex_lr: C {best_C:g} thr {thr} test F1 "
              f"{ev['f1']:.4f} AP {ev['ap']:.4f} "
              f"[{ev['ci_low']:.4f}, {ev['ci_high']:.4f}]", flush=True)


def load_seed_records(seed_model: str) -> dict:
    """Records of `seed_model` from the MAIN results.json (or {})."""
    if not seed_model:
        return {}
    path = OUT / "results.json"
    if not path.exists():
        return {}
    doc = json.loads(path.read_text(encoding="utf-8"))
    return {k: v for k, v in doc.get("records", {}).items()
            if k.split("__")[-1] == seed_model}


# --------------------------------------------------------------------------
# one multilingual lex-LR per condition
# --------------------------------------------------------------------------

def _multi_clf(condition: str, param: float):
    X_tr = sparse.vstack([load_cache(s, "train", condition)[0]
                          for s in TRAIN_TREEBANKS], format="csr")
    y_tr = np.concatenate(
        [np.asarray(load_cache(s, "train", condition)[2]).astype(int)
         for s in TRAIN_TREEBANKS])
    if MULTI_SOLVER == "sgd":
        from sklearn.linear_model import SGDClassifier
        clf = SGDClassifier(loss="log_loss", alpha=param, max_iter=10,
                            tol=1e-4, random_state=0)
    else:
        clf = LogisticRegression(solver=LR_SOLVER, C=param, max_iter=200,
                                 random_state=0)
    t0 = time.time()
    clf.fit(X_tr, y_tr)
    del X_tr, y_tr
    return clf, time.time() - t0


def _tune_multilingual(condition: str) -> dict:
    """Param tuned by macro dev F1 (per-set dev-tuned thresholds)."""
    land: dict = {}
    clfs: dict = {}
    per_thr, per_f1 = {}, {}
    for param in MULTI_PARAM_GRID:
        clf, dt = _multi_clf(condition, param)
        clfs[param] = clf
        for tb in TRAIN_TREEBANKS:
            X, _, y = load_cache(tb, "dev", condition)
            t, f1 = best_threshold(clf.predict_proba(X)[:, 1], y)
            per_thr[tb] = t
            per_f1[tb] = f1
        macro = float(np.mean(list(per_f1.values())))
        land[param] = macro
        print(f"  multi {condition} param={param:g}: macro dev F1 "
              f"{macro:.4f} (fit {dt:.0f}s)", flush=True)
    best = max(land, key=lambda p: (land[p], -p))
    clf = clfs.pop(best)
    clfs.clear()
    for tb in TRAIN_TREEBANKS:
        X, _, y = load_cache(tb, "dev", condition)
        t, f1 = best_threshold(clf.predict_proba(X)[:, 1], y)
        per_thr[tb] = t
        per_f1[tb] = f1
    del clf
    return {"param": best, "solver": MULTI_SOLVER,
            "param_grid": MULTI_PARAM_GRID,
            "macro_dev_f1_by_param": {str(p): land[p]
                                      for p in land},
            "per_set_thresholds": per_thr,
            "per_set_dev_f1": per_f1}


def run_multi(condition: str, doc: dict) -> None:
    recs = doc["records"]
    model = "lex_lr_multi"
    fit_path = OUT / f"multi_fit__{condition}.json"
    pending = [tb for tb in TREEBANKS
               if rec_key(tb, condition, model) not in recs]
    if not pending:
        return
    fit_info = None
    if fit_path.exists():
        fit_info = json.loads(fit_path.read_text(encoding="utf-8"))
    if fit_info is None:
        fit_info = _tune_multilingual(condition)
        fit_path.write_text(json.dumps(fit_info), encoding="utf-8")
    clf, fit_s = _multi_clf(condition, fit_info["param"])  # one fit
    # thresholds for the 3 PUD sets: pooled same-language dev
    for tb in [t for t in pending if t in PUD_TRAIN_SOURCE]:
        srcs = sources_of(tb)
        cnt = []
        for s in srcs:
            X, _, y = load_cache(s, "dev", condition)
            cnt.append(sweep_counts(clf.predict_proba(X)[:, 1], y,
                                    THRESHOLD_GRID))
        thr, dev_f1 = pooled_best_threshold(cnt)
        fit_info["per_set_thresholds"][tb] = thr
        fit_info["per_set_dev_f1"][tb] = dev_f1
        fit_path.write_text(json.dumps(fit_info), encoding="utf-8")
    for tb in pending:
        thr = fit_info["per_set_thresholds"][tb]
        te_X, te_cand, te_y = load_cache(tb, "test", condition)
        text, gold, para, units = common.load_split(tb, "test", condition)
        s_te = clf.predict_proba(te_X)[:, 1]
        ev = evaluate_scores(s_te, te_cand, te_y, gold, para, units, thr)
        recs[rec_key(tb, condition, model)] = {
            "treebank": tb, "condition": condition, "model": model,
            "train_source": TRAIN_TREEBANKS,
            "param": fit_info["param"], "solver": MULTI_SOLVER,
            "param_grid": MULTI_PARAM_GRID,
            "threshold_source": threshold_source(tb),
            "dev_f1_at_thr": fit_info["per_set_dev_f1"][tb],
            "test": ev,
        }
        save_results(doc)
        print(f"{tb} {condition} lex_lr_multi: param {fit_info['param']:g} thr "
              f"{thr} test F1 {ev['f1']:.4f} AP {ev['ap']:.4f}", flush=True)
    del clf


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True,
                    choices=["onefeat", "lexlr", "multi", "all"])
    ap.add_argument("--condition", default=None)
    ap.add_argument("--results-suffix", default="",
                    help=("write results<suffix>.json instead of "
                          "results.json (per-condition parallel runs "
                          "must use distinct suffixes; merge with "
                          "scripts/lexical/merge_results.py)"))
    ap.add_argument("--cgrid", default=None,
                    help=("comma-separated lex-LR C grid (default "
                          f"{LR_C_GRID}; the wide-C campaign uses "
                          "'10,30,100,300,1000')"))
    ap.add_argument("--seed-model", default=None,
                    help=("model name in the MAIN results.json whose "
                          "records provide the C=10 grid point + "
                          "test results to reuse (e.g. "
                          "lex_lr_cgrid10)"))
    ap.add_argument("--treebank", default=None,
                    help="comma-separated subset of test sets to process")
    args = ap.parse_args()
    env_threads(2)
    if not args.condition and args.results_suffix:
        ap.error("--results-suffix needs --condition (single condition)")
    global RESULTS
    if args.results_suffix:
        RESULTS = OUT / f"results{args.results_suffix}.json"
    doc = load_results()
    conds = [args.condition] if args.condition else list(CONDITIONS)
    only = args.treebank.split(",") if args.treebank else None
    grid = [float(c) for c in args.cgrid.split(",")] if args.cgrid \
        else None
    for cond in conds:
        if args.part in ("onefeat", "all"):
            run_onefeat(cond, doc, only=only)
        if args.part in ("lexlr", "all"):
            run_lexlr(cond, doc, fitted_cache={}, grid=grid,
                      seed_model=args.seed_model, only=only)
        if args.part in ("multi", "all"):
            run_multi(cond, doc)
    print(f"records: {len(doc['records'])} -> {RESULTS}")


PROTOCOL_NOTES = {
    "version": common.VERSION,
    "candidates": ("microsplit.triggers.candidate_positions(text) minus "
                   "para.json paragraph ends (para layout)"),
    "labels": ("candidate in (gold.json - para.json); nonpara scoring"),
    "bootstrap": {"n": N_BOOT, "seed": BOOT_SEED},
    "threshold_grid": THRESHOLD_GRID,
    "threshold_rule": ("max nonpara F1 on the named dev split (own dev; "
                       "PUD sets: pooled same-language dev); smaller "
                       "threshold wins ties; predictions = score >= thr"),
    "ap": ("sklearn.metrics.average_precision_score over the same "
           "candidates+labels (threshold-free)"),
    "lr": {"solver": LR_SOLVER, "C_grid": LR_C_GRID,
           "vectorizer": ("HashingVectorizer n_features=2**22, "
                          "alternate_sign=False, lowercase=False, "
                          "token_pattern='\\S+', norm='l2'"),
           "class_weight": None,
           "C_selection": ("best dev nonpara F1 at the dev-tuned "
                           "threshold (grid scanned jointly with the "
                           "threshold); multilingual C by macro dev F1 "
                           "over the 14 dev sets")},
    "lr_multi": {"solver": MULTI_SOLVER,
                 "alpha_grid": MULTI_PARAM_GRID,
                 "rationale": ("SGDClassifier(log_loss) fits the "
                              "5.4M-row concatenated matrix ~25x "
                              "faster; the EWT benchmark put its dev "
                              "F1 within ~0.006 of liblinear "
                              "(0.4742 vs 0.4801 at the respective "
                              "best parameter); alpha tuned like "
                              "liblinear's C")},
    "one_feature": ("score=(pos[f]+prior)/(tot[f]+1), prior = train "
                    "positive rate (merged same-language train splits "
                    "for the PUD sets)"),
    "pud_train_source": PUD_TRAIN_SOURCE,
    "pud_threshold": ("tuned on the pooled same-language dev splits "
                       "(English-PUD <- English-EWT+English-GUM, "
                       "Russian-PUD <- Russian-SynTagRus, "
                       "Spanish-PUD <- Spanish-AnCora+Spanish-GSD)"),
    "determinism": ("LogisticRegression(liblinear, random_state=0) fits "
                    "are deterministic; the reported numbers are single "
                    "fits (no seeds x runs averaging; PLAN.md seed "
                    "variance does not apply to these closed-form "
                    "counting models)"),
}


if __name__ == "__main__":
    main()
