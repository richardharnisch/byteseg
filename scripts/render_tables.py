#!/usr/bin/env python
"""Render the results tables (markdown) from results/eval_raw.json."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

TB_ORDER = [
    "English-EWT", "English-GUM", "English-PUD", "French-GSD", "German-GSD",
    "Italian-ISDT", "Polish-PDB", "Russian-PUD", "Russian-SynTagRus",
    "Russian-Taiga", "Spanish-AnCora", "Spanish-GSD", "Spanish-PUD",
    "Turkish-IMST",
]
COLS = ["sat_12l", "sat_3l", "micro", "punkt", "pysbd"]


def fmt(v):
    if v is None:
        return "-"
    if isinstance(v, dict):
        return f"{v['f1']:.4f}" if "f1" in v else (v.get("error", "err")[:12])
    return str(v)


def main():
    split = sys.argv[1] if len(sys.argv) > 1 else "test"
    src = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "results/eval_raw.json"
    rep = json.loads(src.read_text())
    print(f"### Boundary-position F1 ({split} splits, anySeg protocol)\n")
    print(f"| Treebank | gold | " + " | ".join(COLS) + " |")
    print("|---|---:|" + "---:|" * len(COLS))
    tot: dict[str, list] = {c: [] for c in COLS}
    for tb in TB_ORDER:
        key = f"{tb}/{split}"
        if key not in rep:
            continue
        r = rep[key]
        vals = {c: r.get(c) for c in COLS}
        row = [fmt(vals[c]) for c in COLS]
        for c in COLS:
            m = vals[c]
            if isinstance(m, dict) and "f1" in m:
                tot[c].append((m["f1"], len(r["gold"]) if "gold" in r else 1))
        print(f"| {tb} | {r['gold']:,} | " + " | ".join(row) + " |")
    # macro average over treebanks
    avg = []
    for c in COLS:
        if tot[c]:
            avg.append(f"{sum(x for x, _ in tot[c]) / len(tot[c]):.4f}")
        else:
            avg.append("-")
    print(f"| **macro avg (n={len(tot.get('sat_3l', []))})** | | " + " | ".join(f"**{a}**" for a in avg) + " |")

    # speed table
    print(f"\n### Throughput ({split})\n")
    print("| Treebank | chars | sat-3l s | sat chars/s | punkt s | pysbd s |")
    print("|---|---:|---:|---:|---:|---:|")
    for tb in TB_ORDER:
        key = f"{tb}/{split}"
        if key not in rep:
            continue
        r = rep[key]
        s = r.get("sat_3l", {})
        p = r.get("punkt", {})
        y = r.get("pysbd", {})
        def g(d, k):
            return d.get(k, float("nan")) if isinstance(d, dict) else float("nan")
        print(
            f"| {tb} | {r['chars']:,} | "
            f"{g(s,'time_s'):.1f} | {r['chars'] / g(s, 'time_s'):,.0f} | "
            f"{g(p, 'time_s'):.1f} | {g(y, 'time_s'):.1f} |"
        )


if __name__ == "__main__":
    main()
