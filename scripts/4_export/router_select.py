#!/usr/bin/env python3
"""router_select.py - the routed pair's router, selected on dev data
(devsets2) from the two students' threshold sweeps.

A routed system sends each input text (the evaluator passes one cell's
whole text) to the clean or the unpunct model. Its dev F1 on a cell is
the chosen model's F1 on that cell at that model's own threshold, so the
routed system's dev macros follow from the two models' threshold sweeps
(threshold_sweep.py, per_cell) and each cell's router features, with no
new inference:

- the clean model's threshold maximizes its clean dev macro over all
  languages of the sweep; the unpunct model's maximizes its sacrene dev
  macro (apply_threshold.py's clean / sacrene rules);
  --clean-threshold / --unpunct-threshold override;
- features per cell: punct_density and upper_share of the cell's whole
  text (byteseg.routed, the functions the router runs);
- the grid: upper_min in {None, 0.001, 0.005, 0.01}, cutoff on a
  0.0005 grid up to 0.03; criterion: the mean of the routed clean and
  sacrene macros (ties -> larger cutoff, then upper_min None first).

Macro = mean over languages of the per-language mean over datasets
(compare.py's macro). DEV ONLY: refuses an evalsets root under
data/sateval/evalsets.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from byteseg.routed import punct_density, upper_share  # noqa: E402

UPPER_GRID = [None, 0.001, 0.005, 0.01]
CUTOFF_GRID = [round(0.0005 * k, 4) for k in range(0, 61)]
FILES = {"clean": "{ds}.jsonl", "sacrene": "{ds}-corrupted-asr-sacrene.jsonl"}


def macro(vals: dict) -> float:
    per: dict = {}
    for k, v in vals.items():
        per.setdefault(k.split("/")[0], []).append(v)
    return 100.0 * sum(sum(v) / len(v) for v in per.values()) / len(per)


def cell_features(root: Path, keys, variant):
    out = {}
    for key in keys:
        lang, ds = key.split("/")
        f = root / lang / FILES[variant].format(ds=ds)
        sents = [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines()
                 if x.strip()]
        from byteseg.research import sateval
        text = sateval.separator_for(lang).join(sents)
        out[key] = (punct_density(text), upper_share(text))
    return out


def route(feat, cutoff, upper_min):
    pdens, ushare = feat
    if upper_min is not None and ushare >= upper_min:
        return "clean"
    return "clean" if pdens >= cutoff else "unpunct"


def best_threshold(sw, variant):
    m = sw["macro"][variant]
    grid = sw["grid"]
    vals = [m[str(g)] if str(g) in m else m[g] for g in grid] \
        if isinstance(m, dict) else m
    i = max(range(len(grid)), key=lambda j: (vals[j], grid[j]))
    return grid[i]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clean-sweep", type=Path, required=True)
    ap.add_argument("--unpunct-sweep", type=Path, required=True)
    ap.add_argument("--clean-threshold", type=float, default=None)
    ap.add_argument("--unpunct-threshold", type=float, default=None)
    ap.add_argument("--evalsets-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    root = args.evalsets_root.resolve()
    if "evalsets" in root.parts and "devsets" not in str(root):
        sys.exit("router_select.py is dev only: refusing a test evalsets root")
    swc = json.loads(args.clean_sweep.read_text(encoding="utf-8"))
    swu = json.loads(args.unpunct_sweep.read_text(encoding="utf-8"))
    tc = args.clean_threshold if args.clean_threshold is not None \
        else best_threshold(swc, "clean")
    tu = args.unpunct_threshold if args.unpunct_threshold is not None \
        else best_threshold(swu, "sacrene")
    sel = {}
    for var in ("clean", "sacrene"):
        a = swc["per_cell"][var][str(tc)]
        b = swu["per_cell"][var][str(tu)]
        keys = sorted(set(a) & set(b))
        if len(keys) != len(a) or len(keys) != len(b):
            sys.exit(f"{var}: the two sweeps cover different cells")
        sel[var] = (keys, a, b, cell_features(root, keys, var))
    rows = []
    for um in UPPER_GRID:
        for c in CUTOFF_GRID:
            r = {"upper_min": um, "cutoff": c}
            for var, (keys, a, b, feat) in sel.items():
                ch = {k: route(feat[k], c, um) for k in keys}
                r[var] = macro({k: (a[k] if ch[k] == "clean" else b[k]) for k in keys})
                r[f"{var}_to_clean"] = sum(1 for k in keys if ch[k] == "clean")
            r["mean"] = 0.5 * (r["clean"] + r["sacrene"])
            rows.append(r)
    best = max(rows, key=lambda r: (round(r["mean"], 9), r["cutoff"],
                                    r["upper_min"] is None))
    ref = {var: {"clean_model_alone": macro(sel[var][1]),
                 "unpunct_model_alone": macro(sel[var][2]),
                 "oracle": macro({k: max(sel[var][1][k], sel[var][2][k])
                                  for k in sel[var][0]})}
           for var in sel}
    out = {"tool": "router_select.py", "clean_sweep": str(args.clean_sweep),
           "unpunct_sweep": str(args.unpunct_sweep),
           "clean_threshold": tc, "unpunct_threshold": tu,
           "evalsets_root": str(args.evalsets_root),
           "n_cells": {v: len(sel[v][0]) for v in sel},
           "reference": ref, "best": best, "grid": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"thresholds clean {tc} unpunct {tu}")
    for v, d in ref.items():
        print(f"  {v}: clean model alone {d['clean_model_alone']:.2f}, unpunct "
              f"model alone {d['unpunct_model_alone']:.2f}, per-cell oracle "
              f"{d['oracle']:.2f}")
    print(f"best: upper_min {best['upper_min']} cutoff {best['cutoff']}: clean "
          f"{best['clean']:.2f} ({best['clean_to_clean']} cells to clean), sacrene "
          f"{best['sacrene']:.2f} ({best['sacrene_to_clean']} to clean), mean "
          f"{best['mean']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
