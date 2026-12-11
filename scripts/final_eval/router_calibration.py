#!/usr/bin/env python3
"""router_calibration.py - D45 dev-only calibration of the punct_density
router over the dev evalsets.

    python scripts/final_eval/router_calibration.py \\
        --evalsets-root data/sateval/devsets2 \\
        --langs en de ru zh ja th hi ar --out router_cal.json

For every (lang, dataset, variant) dev cell of --langs (default variants
clean and sacrene) it computes the router's feature - punct_density,
microsplit.routed.punct_density - of

  (a) the WHOLE cell text (the sentences joined with the official
      separator, exactly the text run_eval evaluates), and
  (b) non-overlapping windows of --window-sizes (default 100, 300 and
      1,000) characters cut from it at whitespace: a window ends after
      the first whitespace character at or within one window size of
      the target length; when no whitespace lies within that reach
      (space-less scripts) the window is cut exactly at the target
      length; the rest of the cell is the last window.

The RIGHT model of a cell (and of its windows) is the clean model for
the clean variant and the unpunct model for every corrupted variant
(sacrene: the D19 build, no punctuation, no casing).

The output JSON reports, for a grid of cutoffs (the reported grid plus
the exact data-derived candidates), the SHARE of windows routed to the
right model per variant and language (whole cells too), the macro (mean
over languages) per variant, and the cutoff that maximizes the minimum
over the two variants of the macro (over languages) routing accuracy at
300 characters.

DEV ONLY (D45 rule 5: the router's rule and cutoff are chosen on dev
text and recorded before any test run): it refuses --split test and any
--evalsets-root at or under the real test tree
(data/sateval/evalsets).  Nothing here reads test data.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from microsplit import final_eval as fe  # noqa: E402
from microsplit import sateval  # noqa: E402
from microsplit.routed import punct_density  # noqa: E402

EVALSETS_TREE = ROOT / "data" / "sateval" / "evalsets"

# the reported cutoff grid: 0.0005 steps over the plausible band, plus a
# few coarse points above it (clean-text densities sit around 0.01-0.05)
DEFAULT_GRID = ([round(0.0005 * k, 6) for k in range(1, 21)]
               + [0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.075, 0.1])


def cut_windows(text: str, n: int) -> list[str]:
    """Non-overlapping windows of about n characters, cut at whitespace.

    From position i: when the rest fits (len - i <= n) it is the last
    window; otherwise the cut moves forward to the first position j in
    [i+n, i+2n) whose PREVIOUS character is whitespace (the window ends
    with a whitespace character, so words stay whole), and when there is
    no such position within one window size of the target the window is
    cut exactly at i+n (space-less text).  O(len(text))."""
    out = []
    i, length = 0, len(text)
    while i < length:
        if length - i <= n:
            out.append(text[i:])
            break
        end = i + n
        for k in range(end, min(length, end + n)):
            if text[k - 1].isspace():
                end = k
                break
        out.append(text[i:end])
        i = end
    return out


def right_model_of(variant: str) -> str:
    """The model a variant's text belongs to: clean for the clean
    variant, unpunct for every corrupted build (sacrene)."""
    return "clean" if variant == "clean" else "unpunct"


def routed_right(density: float, cutoff: float, right: str) -> bool:
    return ("clean" if density >= cutoff else "unpunct") == right


def accuracy(densities: list[float], cutoff: float, right: str) -> float:
    if not densities:
        return float("nan")
    return sum(1 for d in densities if routed_right(d, cutoff, right)) \
        / len(densities)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--evalsets-root", required=True, type=Path)
    ap.add_argument("--langs", nargs="+", required=True)
    ap.add_argument("--datasets", nargs="+",
                    default=fe.DEFAULT_DATASETS)
    ap.add_argument("--variants", nargs="+", default=["clean", "sacrene"],
                    choices=["clean", "corrupted", "mosesne", "moses",
                             "sacrene"],
                    help="default: clean sacrene (the two text kinds of "
                         "D45; corrupted = the sacrene build)")
    ap.add_argument("--split", default="dev", choices=["dev", "test"],
                    help="dev only: the tool refuses --split test")
    ap.add_argument("--window-sizes", nargs="+", type=int,
                    default=[100, 300, 1000])
    ap.add_argument("--grid", nargs="*", type=float, default=None,
                    help="the reported cutoff grid (default: 0.0005 "
                         "steps to 0.01 plus coarse points to 0.1)")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)

    if args.split != "dev":
        raise SystemExit(
            "REFUSING: router calibration reads dev data only (D45 rule "
            "5: the router's rule and cutoff are chosen on dev text and "
            "recorded before any test run)")
    root = args.evalsets_root.resolve()
    tree = EVALSETS_TREE.resolve()
    if root == tree or tree in root.parents:
        raise SystemExit(
            f"REFUSING: --evalsets-root {root} is the real test tree "
            f"({tree}) or inside it: router calibration reads dev data "
            "only. Point --evalsets-root at data/sateval/devsets2 (or "
            "another dev tree).")
    for l in args.langs:
        if l not in sateval.LANGS_85:
            raise SystemExit(f"unknown language code {l!r} (not in the "
                             "85 SaT languages)")

    grid = sorted(set(args.grid if args.grid else DEFAULT_GRID) | {0.0})
    sizes = sorted(set(int(s) for s in args.window_sizes))

    t0 = time.perf_counter()
    cells = []
    # densities[(variant, lang)][size] = [window densities...];
    # densities[(variant, lang)]["whole"] = [whole-cell densities...]
    densities: dict = {}
    for lang in args.langs:
        for ds in args.datasets:
            for var in args.variants:
                path = fe.evalset_path(args.evalsets_root, lang, ds, var)
                if not path.is_file():
                    continue
                sentences = fe.load_sentences(path)
                text = sateval.separator_for(lang).join(sentences)
                right = right_model_of(var)
                row = {
                    "lang": lang, "dataset": ds, "variant": var,
                    "evalset": str(path), "n_chars": len(text),
                    "right_model": right,
                    "whole_punct_density": round(punct_density(text), 6),
                    "n_windows": {},
                }
                key = (var, lang)
                bucket = densities.setdefault(key, {"whole": []})
                bucket["whole"].append(punct_density(text))
                for n in sizes:
                    wins = cut_windows(text, n)
                    row["n_windows"][str(n)] = len(wins)
                    ds_ = [punct_density(w) for w in wins]
                    bucket.setdefault(str(n), []).extend(ds_)
                cells.append(row)
        print(f"[{time.perf_counter() - t0:6.1f}s] {lang} done",
              flush=True)

    if not cells:
        raise SystemExit("no dev cells found under "
                         f"{args.evalsets_root} for the requested "
                         "langs/datasets/variants")

    # per (size, variant, lang) accuracy over the reported grid
    def acc_table(kind: str) -> dict:
        table = {}
        for var in args.variants:
            per_lang = {}
            for lang in args.langs:
                bucket = densities.get((var, lang), {})
                vals = bucket.get(kind, [])
                if not vals:
                    continue
                per_lang[lang] = [round(accuracy(vals, c,
                                                 right_model_of(var)), 6)
                                 for c in grid]
            table[var] = per_lang
        return table

    accuracy_out = {"whole": acc_table("whole")}
    for n in sizes:
        accuracy_out[str(n)] = acc_table(str(n))

    # macro (mean over languages) per variant per cutoff
    macro = {}
    for kind, table in accuracy_out.items():
        macro[kind] = {
            var: [round(sum(langs[l][i] for l in langs) / len(langs), 6)
                  for i in range(len(grid))]
            for var, langs in table.items()}

    # the exact maximizer at 300 characters (fall back to the largest
    # window size when 300 was not requested): every distinct routing
    # pattern is realized by a cutoff between two adjacent distinct
    # window densities, so the candidates are the midpoints of the
    # sorted distinct densities (plus 0 and one above the maximum)
    focus = str(min(sizes, key=lambda s: abs(s - 300)))
    variants = list(args.variants)
    cand = {0.0}
    all_d = sorted({d for var in variants for lang in args.langs
                    for d in densities.get((var, lang), {}).get(focus, [])})
    for a, b in zip([0.0] + all_d, all_d + [max(all_d, default=0.0) + 1.0]):
        cand.add(round((a + b) / 2.0, 9))
    cand = sorted(cand)

    def maximin(cutoff: float) -> tuple:
        per_var = {}
        for var in variants:
            per_lang = []
            for lang in args.langs:
                vals = densities.get((var, lang), {}).get(focus, [])
                if vals:
                    per_lang.append(accuracy(vals, cutoff,
                                             right_model_of(var)))
            per_var[var] = (sum(per_lang) / len(per_lang)
                            if per_lang else float("nan"))
        return min(per_var.values()), per_var

    best_c, (best_min, per_var) = max(
        ((c, maximin(c)) for c in cand), key=lambda x: (x[1][0], -x[0]))
    n_windows_focus = {var: sum(len(densities.get((var, lang), {})
                                 .get(focus, [])) for lang in args.langs)
                       for var in variants}

    doc = {
        "tool": "scripts/final_eval/router_calibration.py",
        "split": "dev",
        "evalsets_root": str(args.evalsets_root),
        "langs": args.langs, "datasets": args.datasets,
        "variants": variants,
        "router": {"kind": "punct_density",
                   "feature": "microsplit.routed.punct_density",
                   "right_model": "clean variant -> clean; corrupted "
                                  "variants -> unpunct"},
        "window_sizes": sizes,
        "window_rule": (cut_windows.__doc__ or "").strip(),
        "grid": grid,
        "n_cells": len(cells),
        "cells": cells,
        "accuracy": accuracy_out,
        "macro": macro,
        "focus_window": int(focus),
        "best": {
            "cutoff": best_c,
            "criterion": (f"maximin over the variants of the macro "
                          f"(over languages) routing accuracy at "
                          f"{focus} characters"),
            "min_macro": round(best_min, 6),
            "macro_per_variant": {v: round(per_var[v], 6)
                                  for v in variants},
            "n_windows_per_variant": n_windows_focus,
            "candidates": cand,
        },
        "seconds": time.perf_counter() - t0,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, indent=1, ensure_ascii=False)
                        + "\n", encoding="utf-8")

    print(f"wrote {args.out} ({len(cells)} cells, "
          f"{doc['seconds']:.1f}s)")
    print(f"best cutoff at {focus} characters: {best_c} "
          f"(min over variants of the macro routing accuracy "
          f"{100 * best_min:.2f}%)")
    for var in variants:
        print(f"  {var}: macro {100 * per_var[var]:.2f}% over "
              f"{n_windows_focus[var]} windows")
    print("reported grid (cutoff: clean% sacrene% at the focus size):")
    i_var = {v: i for i, v in enumerate(variants)}
    for i, c in enumerate(grid):
        row = " ".join(
            f"{100 * macro[focus][v][i]:6.2f}" for v in variants)
        star = " *" if c == best_c else ""
        print(f"  {c:.4f}: {row}{star}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
