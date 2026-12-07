#!/usr/bin/env python
"""Train ONE logistic head per encoder x condition (multilingual, pooled).

- Inputs: features cached by extract_features.py (results/probes/features/).
  Train: 14 treebanks x condition, capped candidate samples (see cache meta).
  Dev:   13 treebanks (Russian-Taiga excluded), 60k-char cuts; ALL
         candidates of each cut dev text.
- Standardization is part of the head (fit on train).
- C tuned on dev macro non-paragraph F1 (grid --c-grid); for each C the
  threshold is also tuned on the SAME dev (grid 0.01..0.99 step 0.01); the
  reported dev F1 of a C is its best-threshold macro F1. Best (F1, -C) wins.
- Output: results/probes/heads/<enc>__<variant>.npz (head) and
  results/probes/heads/<enc>__<variant>.json (sweep + chosen C/threshold).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "3")

sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from microsplit import metrics2, probes  # noqa: E402

DATA = ROOT / "data" / "v219"
OUT = ROOT / "results" / "probes"

TRAIN_TBS = [
    "English-EWT", "English-GUM", "French-GSD", "German-GSD", "Hindi-HDTB",
    "Italian-ISDT", "Korean-Kaist", "Polish-PDB", "Russian-SynTagRus",
    "Russian-Taiga", "Spanish-AnCora", "Spanish-GSD", "Turkish-BOUN",
    "Turkish-IMST",
]
DEV_TBS = [
    "English-EWT", "English-GUM", "French-GSD", "German-GSD", "Hindi-HDTB",
    "Italian-ISDT", "Korean-Kaist", "Polish-PDB", "Russian-SynTagRus",
    "Spanish-AnCora", "Spanish-GSD", "Turkish-BOUN", "Turkish-IMST",
]
THRESHOLD_GRID = [round(x, 2) for x in np.arange(0.01, 1.00, 0.01)]


def dev_ctx(tb: str, var: str, smoke: bool = False):
    """gold/para/units of the cut dev text (protocol mirrors eval)."""
    fname = "dev_cuts_smoke.json" if smoke else "dev_cuts.json"
    cuts = json.loads((OUT / fname).read_text(encoding="utf-8"))
    cut = cuts[f"{tb}__{var}"]["cut"]
    _, gold, para, units = probes.load_set(DATA, tb, "dev", var, cut)
    return gold, para, units


def sweep_thresholds(head, dev_sets, grid) -> list[dict]:
    """Best-threshold sweep on dev; per-entry f1 is the MACRO nonpara F1 at
    that threshold (mean over sets)."""
    per_set = []
    for cand, X, y, gold, para, units in dev_sets:
        prob = probes.probe_scores(head, X)
        per_set.append((cand, prob, gold, para, units))
    out = []
    for thr in grid:
        f1s = []
        for cand, prob, gold, para, units in per_set:
            pred = probes.threshold_predictions(cand, prob, thr, para)
            tp, fp, fn = metrics2.counts_per_unit(
                pred, gold, para, units, mode=metrics2.NONPARA)
            f1s.append(metrics2.f1_from_counts(tp, fp, fn))
        out.append({"threshold": thr, "macro_f1": float(np.mean(f1s))})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", required=True, choices=list(probes.ENCODERS))
    ap.add_argument("--variant", required=True)
    ap.add_argument("--c-grid", default="0.003,0.01,0.03,0.1,0.3,1,3")
    ap.add_argument("--features-dir", default=None,
                    help="override (e.g. smoke caches)")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    fdir = Path(args.features_dir) if args.features_dir else (
        OUT / ("features_smoke" if args.smoke else "features"))
    enc, var = args.encoder, args.variant

    xs, ys, tbs_used = [], [], []
    counts = {}
    for tb in TRAIN_TBS:
        path = fdir / enc / f"{tb}__train__{var}.npz"
        if not path.exists():
            print(f"WARN missing train cache {path}")
            continue
        cand, X, y, meta = probes.load_features(path)
        xs.append(np.asarray(X, dtype=np.float32))
        ys.append(y)
        tbs_used.append(tb)
        counts[tb] = {
            "selected_total": meta.get("selected_total"),
            "positives_selected": meta.get("positives_selected"),
            "chars_sampled": meta.get("chars_sampled"),
        }
    assert tbs_used, "no train caches found"
    X = np.concatenate(xs)
    y = np.concatenate(ys)
    print(f"train pool: {tbs_used}")
    print(f"train features {X.shape}, positives {y.sum()}")
    del xs

    dev_sets = []
    for tb in DEV_TBS:
        path = fdir / enc / f"{tb}__dev__{var}.npz"
        if not path.exists():
            print(f"WARN missing dev cache {path}")
            continue
        cand, Xd, yd, meta = probes.load_features(path)
        gold, para, units = dev_ctx(tb, var, smoke=args.smoke)
        dev_sets.append((cand, Xd, yd, gold, para, units))
    assert dev_sets, "no dev caches found"
    print(f"dev sets {len(dev_sets)}; candidates "
          f"{sum(len(c) for c, *_ in dev_sets)}")

    grid = [float(c) for c in args.c_grid.split(",")]
    sweep = []
    heads = {}
    for C in grid:
        t0 = time.perf_counter()
        head = probes.fit_logistic(X, y, C=C)
        fit_s = time.perf_counter() - t0
        thr_sweep = sweep_thresholds(head, dev_sets, THRESHOLD_GRID)
        best = max(thr_sweep, key=lambda d: d["macro_f1"])
        sweep.append({
            "C": C, "fit_wall_s": fit_s,
            "best_threshold": best["threshold"],
            "dev_macro_f1_best_thr": best["macro_f1"],
            "sweep": thr_sweep,
        })
        heads[C] = head
        print(f"C={C}: fit {fit_s:.1f}s best thr {best['threshold']} "
              f"dev macro nonpara F1 {best['macro_f1']:.4f}", flush=True)

    best = max(sweep, key=lambda d: (d["dev_macro_f1_best_thr"], -d["C"]))
    print(f"chosen C={best['C']} best_threshold={best['best_threshold']} "
          f"dev macro nonpara F1 {best['dev_macro_f1_best_thr']:.4f}")

    head = heads[best["C"]]
    out_dir = OUT / "heads"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = "" if not args.smoke else "__smoke"
    head_path = out_dir / f"{enc}__{var}{tag}.npz"
    probes.save_head(
        head_path, head,
        meta={"encoder": enc, "variant": var, "chosen_C": best["C"],
              "threshold": best["best_threshold"],
              "dev_macro_f1_nonpara": best["dev_macro_f1_best_thr"],
              "c_grid": grid, "n_train": int(len(y)),
              "n_pos": int(y.sum()), "treebanks": tbs_used, "smoke":
                  bool(args.smoke)})
    doc = {
        "encoder": enc, "variant": var, "train_counts": counts,
        "train_total": int(len(y)), "train_pos": int(y.sum()),
        "dev_sets": len(dev_sets), "c_grid": grid,
        "sweep": sweep, "chosen_C": best["C"],
        "chosen_threshold": best["best_threshold"],
        "dev_macro_f1_nonpara": best["dev_macro_f1_best_thr"],
    }
    (out_dir / f"{enc}__{var}{tag}.json").write_text(
        json.dumps(doc, indent=1), encoding="utf-8")
    print(f"head -> {head_path}")


if __name__ == "__main__":
    main()
