#!/usr/bin/env python
"""Final analysis from a detail-storing eval file (--store-detail):

1. Pooled + per-treebank F1 per tool (standard protocol).
2. Non-paragraph-end F1: excludes boundaries that paragraph structure gives
   for free - the harder, more informative comparison.
3. Paired bootstrap over treebanks (10k resamples) for the F1 difference of
   each tool vs the reference (sat_3l): mean diff and 95% CI.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

TOOLS = ["sat_12l", "sat_3l", "micro", "punkt", "pysbd"]
LABEL = {"sat_12l": "SaT-12l-sm", "sat_3l": "SaT-3l-sm", "micro": "Microsplit",
         "punkt": "Punkt (trained)", "pysbd": "PySBD"}
BUILT = ROOT / "data/built"


def gold_of(tb: str, split: str) -> set[int]:
    return set(json.loads((BUILT / tb / split / "gold.json").read_text()))


def f1_of(offs, gold):
    tp = len(offs & gold)
    p = tp / len(offs) if offs else 0.0
    r = tp / len(gold) if gold else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def pooled(runs):
    tp = sum(len(a & b) for a, b in runs)
    np_ = sum(len(a) for a, _ in runs)
    ng = sum(len(b) for _, b in runs)
    p = tp / np_ if np_ else 0.0
    r = tp / ng if ng else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def main():
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results/eval_final.json"
    rep = json.loads(src.read_text())
    keys = sorted(rep)
    have = {t: [k for k in keys
                if isinstance(rep[k].get(t), dict) and "offsets" in rep[k][t]]
            for t in TOOLS}

    pooled_runs = {t: [] for t in TOOLS}
    pooled_np = {t: [] for t in TOOLS}
    per_set_f1 = {t: {} for t in TOOLS}
    per_set_np = {t: {} for t in TOOLS}
    for t in TOOLS:
        for k in have[t]:
            tb, split = k.split("/")
            r = rep[k]
            offs = set(r[t]["offsets"])
            gold = gold_of(tb, split)
            para = set(r.get("para", []))
            pooled_runs[t].append((offs, gold))
            pooled_np[t].append((offs - para, gold - para))
            per_set_f1[t][k] = f1_of(offs, gold)
            per_set_np[t][k] = f1_of(offs - para, gold - para)

    print("# Pooled boundary-F1 (all sets in file)\n")
    print(f"| Tool | n_sets | pooled F1 | pooled non-para F1 |")
    print(f"|---|---:|---:|---:|")
    for t in TOOLS:
        if pooled_runs[t]:
            pf = pooled(pooled_runs[t])
            pn = pooled(pooled_np[t])
            print(f"| {LABEL[t]} | {len(pooled_runs[t])} | {pf:.4f} | {pn:.4f} |")

    print("\n# Per-treebank F1 (standard / non-para)\n")
    act = [t for t in TOOLS if per_set_f1[t]]
    print("| Treebank | " + " | ".join(LABEL[t] for t in act) + " |")
    print("|---|" + "---:|" * len(act))
    for k in keys:
        row = [k]
        for t in act:
            if k in per_set_f1[t]:
                row.append(f"{per_set_f1[t][k]:.4f} / {per_set_np[t][k]:.4f}")
            else:
                row.append("-")
        print("| " + " | ".join(row) + " |")

    print("\n# Paired bootstrap vs SaT-3l (per-set F1 diffs, 10k resamples)\n")
    import numpy as np

    ref = "sat_3l"
    rng = np.random.default_rng(0)
    for t in act:
        if t == ref:
            continue
        common = [k for k in per_set_f1[ref] if k in per_set_f1[t]]
        if not common:
            continue
        diffs = np.array([per_set_f1[t][k] - per_set_f1[ref][k] for k in common])
        boot = [rng.choice(diffs, len(diffs)).mean() for _ in range(10_000)]
        lo, hi = np.percentile(boot, [2.5, 97.5])
        print(f"{LABEL[t]:16s} vs {LABEL[ref]:12s}: n={len(common)} "
              f"mean {diffs.mean():+.4f}  CI [{lo:+.4f}, {hi:+.4f}]")


if __name__ == "__main__":
    main()
