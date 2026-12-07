#!/usr/bin/env python3
"""Compare reproduction results against the authors' released JSONs.

Reads a results file written by run_repro.py ({"model|lang|dataset": {...}}),
the released evaluation_results JSONs from data/sateval/wtpsplit_repo, and
prints per-cell deltas plus the main-table macro aggregation (per-language mean
over ud/opus100/ersatz, macro over the 81 train+test languages), matching the
paper's Table 2 conventions (verified: sat-sm-3l -> 91.6, sat-3l -> 84.9).

Usage:
    .venv/bin/python scripts/sateval/compare_released.py \
        --results results/sateval/repro/subset10_main.json --model sat-3l-sm
"""

import argparse
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from microsplit import sateval  # noqa: E402

RELEASED_DIR = os.path.join(ROOT, "data", "sateval", "wtpsplit_repo",
                             "wtpsplit", "evaluation", "evaluation_results")


def load_released(model):
    path = os.path.join(RELEASED_DIR, "main", f"{model}.json")
    return json.load(open(path, encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--model", required=True, help="model name (released JSON stem), e.g. sat-3l-sm")
    ap.add_argument("--datasets", nargs="+", default=sateval.MAIN_TABLE_DATASETS)
    args = ap.parse_args()

    results = json.load(open(args.results, encoding="utf-8"))
    released = load_released(args.model)

    ours_by_lang = {}
    max_delta = 0.0
    n = 0
    print(f"{'lang':6} {'dataset':12} {'ours':>8} {'released':>9} {'delta':>8}")
    for key, cell in sorted(results.items()):
        model, lang, ds = key.split("|")
        if model != args.model or ds not in args.datasets:
            continue
        if not cell.get("done"):
            continue
        f1 = cell.get("f1")
        theirs = released.get(lang, {}).get(ds, {}).get("u")
        if f1 is None or theirs is None:
            continue
        delta = f1 - theirs
        max_delta = max(max_delta, abs(delta))
        n += 1
        print(f"{lang:6} {ds:12} {f1:8.4f} {theirs:9.4f} {delta:+8.4f}")
        ours_by_lang.setdefault(lang, {})[ds] = {"f1": f1}

    # per-language + macro
    per_lang = {}
    for lang, d in ours_by_lang.items():
        try:
            per_lang[lang] = sateval.per_language_score(lang, d, args.datasets)
        except ValueError:
            continue
    if per_lang:
        macro_ours = sateval.macro_average(per_lang)
        # released macro over the same languages (fair comparison on the subset)
        rel_per_lang = {}
        for lang in per_lang:
            vals = [released[lang][ds]["u"] for ds in args.datasets
                    if ds in released.get(lang, {}) and released[lang][ds].get("u") is not None]
            if vals:
                rel_per_lang[lang] = sum(vals) / len(vals)
        macro_rel = sum(rel_per_lang.values()) / len(rel_per_lang)
        print(f"\ncells compared: {n}; max |delta| = {max_delta:.4f}")
        print(f"macro over {len(per_lang)} languages: ours {100*macro_ours:.2f} vs released {100*macro_rel:.2f} "
              f"(delta {100*(macro_ours-macro_rel):+.2f})")


if __name__ == "__main__":
    main()
