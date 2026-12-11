#!/usr/bin/env python3
"""Paired-bootstrap non-inferiority comparison of two evaluated systems.

Paper claim: a student is NON-INFERIOR to SaT when the lower bound of the
95% CI of (student macro F1 - SaT macro F1) is above -0.5 points on clean
text and -1.0 points on corrupted text (paired bootstrap over evaluation
units; here: blocks of 10 consecutive gold sentences).

For each variant separately:
- macro F1 of A and B with SaT's aggregation: per-language mean over the
  datasets present for BOTH systems, macro over languages;
- the difference A-B in F1 points (x100);
- a paired bootstrap: in each resample, block indices are drawn with
  replacement independently within each (lang, dataset) cell, the SAME
  indices are used for A and B, each cell's F1 is recomputed from the
  summed counts, aggregated (per-language mean over datasets, macro over
  languages), differenced; percentiles give the 95% CI;
- verdict NON-INFERIOR iff the lower bound is above the margin;
- per-language differences with CIs.

Inputs are the cell JSONs written by run_eval.py (per-block tp/fp/fn plus
the official cell counts).  Their provenance is verified at load time:
each cell JSON must belong to the system and cell of its path, use the
bootstrap protocol (exclude_every_k=10, block_size=10), and, per common
cell, A and B must have been evaluated on the same evalset build (equal
evalset_sha256, equal n_blocks and gold-sentence count); each system must
have ONE threshold across all its cells, and the output JSON records the
sorted set of git commits and the threshold per system.

The compared (lang, dataset) grid must be the same for both systems and
cover every requested language: any cell present for one system only, or
any requested language without common cells, makes the run exit non-zero
listing them, unless --allow-partial is given (the JSON then records the
compared languages and grid, a partial flag, and the missing cells, and
the markdown prints the compared language count).

An overall claim ("NON-INFERIOR" / "NOT SHOWN") is emitted only when both
the clean and the corrupted variant are compared; otherwise only
per-variant verdicts are written (claim: null).

Example:
  OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python scripts/final_eval/compare.py \\
      --a student:results/runs/student_s1 --b fastsat:sat-1l-sm:s64:fp32 \\
      --split test --out results/final/compare/student_vs_sat.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from microsplit import final_eval as fe  # noqa: E402

MAIN_TABLE_DATASETS = ["ud", "opus100", "ersatz"]

# the bootstrap seed per variant: --seed + the variant's index here, so the
# clean and corrupted CIs are driven by independent random streams
# (mosesne / moses / sacrene are the corrupted builds named explicitly;
# "corrupted" is the adopted build - the sacrene FILES since D19 - and
# keeps stream index 1, the index make_tables.py assumes for it; the
# explicitly named builds keep their own streams)
VARIANT_ORDER = ("clean", "corrupted", "mosesne", "moses", "sacrene")
VARIANT_SEED_INDEX = {"clean": 0, "corrupted": 1, "mosesne": 1, "moses": 2,
                      "sacrene": 3}

LANGS_ALL_SOURCE = (
    "all -> SaT main-table macro language set: the 81 train+test languages "
    "= sateval.LANGS_85 minus sateval.MACRO81_EXCLUDED "
    "(fe.MAIN_TABLE_LANGS; sateval.macro_average default, SATEVAL.md)")
LANGS_EXPLICIT_SOURCE = "explicit --langs list"


def resolve_langs(langs_args: list[str]) -> tuple[list[str], str]:
    """Resolve --langs into (language list, source note for the output JSON).

    'all' (alone) is the language set of SaT's main-table macro: the 81
    train+test languages (fe.MAIN_TABLE_LANGS), not the full 85.
    """
    if langs_args == ["all"]:
        return list(fe.MAIN_TABLE_LANGS), LANGS_ALL_SOURCE
    if "all" in langs_args:
        raise SystemExit("--langs 'all' cannot be combined with explicit "
                         "language codes")
    return list(langs_args), LANGS_EXPLICIT_SOURCE


# ---------------------------------------------------------------------------
# Cell loading
# ---------------------------------------------------------------------------

def load_system_cells(results_root: Path, system_id: str,
                      langs: list[str], datasets: list[str],
                      variants: list[str]) -> dict:
    """{(lang, dataset, variant): {"tp":…, "fp":…, "fn":…, "f1":…, …}}.

    Per cell the JSON's identity must match the path it is read from
    (system_id, lang, dataset, variant) and the bootstrap protocol
    (exclude_every_k == fe.EXCLUDE_K, block_size == fe.BLOCK_SIZE):
    results from another system, cell or protocol version are an error,
    never silently compared.  The provenance fields (evalset_sha256,
    git_commit, threshold, n_sentences) are carried along for the
    cross-system checks."""
    cells = {}
    for lang in langs:
        for ds in datasets:
            for var in variants:
                key = (lang, ds, var)
                cpath = fe.cell_path(results_root, system_id,
                                     fe.CellKey(lang, ds, var))
                if not cpath.is_file():
                    continue
                doc = fe.load_cell_json(cpath)
                for field, want in (("system_id", system_id),
                                    ("lang", lang), ("dataset", ds),
                                    ("variant", var)):
                    got = doc.get(field)
                    if got != want:
                        raise SystemExit(
                            f"{cpath}: field '{field}' is {got!r}, expected "
                            f"{want!r} -- the cell JSON does not belong to "
                            "this path; misplaced or mixed results are "
                            "refused.")
                if doc.get("exclude_every_k") != fe.EXCLUDE_K:
                    raise SystemExit(
                        f"{cpath}: exclude_every_k is "
                        f"{doc.get('exclude_every_k')!r}, expected "
                        f"{fe.EXCLUDE_K} (the bootstrap requires the "
                        "official scorer's mask)")
                if doc.get("block_size") != fe.BLOCK_SIZE:
                    raise SystemExit(
                        f"{cpath}: block_size is {doc.get('block_size')!r}, "
                        f"expected {fe.BLOCK_SIZE} (the bootstrap unit: "
                        "blocks of 10 gold sentences)")
                b = np.array([[blk["tp"], blk["fp"], blk["fn"]]
                              for blk in doc["blocks"]], dtype=np.int64)
                tp, fp, fn = b.sum(axis=0)
                # sanity: block sums must equal the official totals behind f1
                f1_blocks = fe.f1_from_counts(int(tp), int(fp), int(fn))
                assert abs(f1_blocks - doc["f1"]) < 1e-12, (
                    f"{cpath}: block-sum F1 {f1_blocks} != official "
                    f"{doc['f1']}")
                cells[key] = {
                    "tp": b[:, 0], "fp": b[:, 1], "fn": b[:, 2],
                    "f1": float(doc["f1"]),
                    "n_blocks": int(b.shape[0]),
                    "n_sentences": doc.get("n_sentences"),
                    "evalset_sha256": doc.get("evalset_sha256"),
                    "git_commit": doc.get("git_commit"),
                    "threshold": doc.get("threshold"),
                    "routed": doc.get("routed"),
                    "path": str(cpath),
                }
    return cells


def check_pair_provenance(cells_a: dict, cells_b: dict, a_id: str,
                          b_id: str) -> None:
    """Across A and B, per common cell: equal evalset_sha256 (the same
    evalset build), equal n_blocks and equal number of gold sentences --
    cells evaluated on different data or protocols must not be paired."""
    for k in sorted(set(cells_a) & set(cells_b)):
        ca, cb = cells_a[k], cells_b[k]
        for field in ("evalset_sha256", "n_blocks", "n_sentences"):
            va, vb = ca.get(field), cb.get(field)
            if va != vb:
                raise SystemExit(
                    f"cell {k[0]}/{k[1]}/{k[2]}: {field} differs between "
                    f"{a_id} ({ca['path']}: {va!r}) and {b_id} "
                    f"({cb['path']}: {vb!r}) -- the two systems were "
                    "evaluated on different data or protocols; refusing to "
                    "pair them.")


# ---------------------------------------------------------------------------
# Aggregation (SaT's: per-language mean over datasets, macro over languages)
# ---------------------------------------------------------------------------

def aggregate(cell_f1s: dict, langs: list[str], datasets: list[str]) -> float:
    """cell_f1s: {(lang, ds): f1}. Per-language mean over the datasets
    present, macro over languages with at least one dataset."""
    per_lang = []
    for lang in langs:
        vals = [cell_f1s[(lang, ds)] for ds in datasets
                if (lang, ds) in cell_f1s]
        if vals:
            per_lang.append(float(np.mean(vals)))
    return float(np.mean(per_lang)) if per_lang else float("nan")


def paired_bootstrap_variant(cells_a: dict, cells_b: dict,
                             langs: list[str], datasets: list[str],
                             n: int = 10000, seed: int = 0,
                             batch: int = 1024) -> dict:
    """Paired macro bootstrap for one variant.

    cells_a/cells_b: {(lang, ds): {"tp","fp","fn" arrays over blocks}}.
    Only (lang, ds) cells present for BOTH systems are used (SaT's
    aggregation applied to the common grid).
    """
    common = sorted(k for k in cells_a if k in cells_b)
    if not common:
        raise SystemExit("no (lang, dataset) cells present for both systems")

    point_cells_a = {(k[0], k[1]): cells_a[k]["f1"] for k in common}
    point_cells_b = {(k[0], k[1]): cells_b[k]["f1"] for k in common}
    macro_a = aggregate(point_cells_a, langs, datasets)
    macro_b = aggregate(point_cells_b, langs, datasets)
    point = macro_a - macro_b

    rng = np.random.default_rng(seed)
    prepared = []
    for k in common:
        ca, cb = cells_a[k], cells_b[k]
        n_blocks = ca["n_blocks"]
        assert n_blocks == cb["n_blocks"], (k, n_blocks, cb["n_blocks"])
        prepared.append((k, ca["tp"], ca["fp"], ca["fn"],
                         cb["tp"], cb["fp"], cb["fn"]))

    delta = np.empty(n, dtype=np.float64)
    done = 0
    while done < n:
        k_batch = min(batch, n - done)
        # per-cell F1 difference for this batch of resamples: shape (k_batch,)
        per_cell_a = {}   # (lang, ds) -> (k_batch,) F1s
        per_cell_b = {}
        for (k, atp, afp, afn, btp, bfp, bfn) in prepared:
            nb = atp.size
            if nb == 1:
                fa = np.full(k_batch, fe.f1_from_counts(
                    int(atp[0]), int(afp[0]), int(afn[0])))
                fb = np.full(k_batch, fe.f1_from_counts(
                    int(btp[0]), int(bfp[0]), int(bfn[0])))
            else:
                idx = rng.integers(0, nb, size=(k_batch, nb))
                fa = _f1(atp[idx].sum(axis=1), afp[idx].sum(axis=1),
                         afn[idx].sum(axis=1))
                fb = _f1(btp[idx].sum(axis=1), bfp[idx].sum(axis=1),
                         bfn[idx].sum(axis=1))
            per_cell_a[(k[0], k[1])] = fa
            per_cell_b[(k[0], k[1])] = fb
        # aggregate per resample: per-language mean over datasets, macro
        delta[done:done + k_batch] = \
            _aggregate_batch(per_cell_a, langs, datasets, k_batch) - \
            _aggregate_batch(per_cell_b, langs, datasets, k_batch)
        done += k_batch

    lo, hi = np.percentile(delta, [2.5, 97.5])
    return {
        "macro_a": macro_a, "macro_b": macro_b, "point": point,
        "ci_low": float(lo), "ci_high": float(hi),
        "n_resamples": n, "seed": seed,
        "cells": [list(k) for k in common],
    }


def _f1(mtp, mfp, mfn):
    denom = 2 * mtp + mfp + mfn
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(denom > 0, (2 * mtp) / denom, 0.0)


def _aggregate_batch(per_cell: dict, langs: list[str], datasets: list[str],
                     k_batch: int) -> np.ndarray:
    """Vectorized SaT aggregation over a batch of resamples."""
    per_lang = []
    for lang in langs:
        cols = [per_cell[(lang, ds)] for ds in datasets
                if (lang, ds) in per_cell]
        if cols:
            per_lang.append(np.mean(cols, axis=0))
    return np.mean(per_lang, axis=0)


def per_language_results(cells_a, cells_b, langs, datasets, n, seed):
    """Per-language point differences with paired-bootstrap CIs."""
    out = {}
    for lang in langs:
        sub_a = {k: v for k, v in cells_a.items() if k[0] == lang}
        sub_b = {k: v for k, v in cells_b.items() if k[0] == lang}
        common = sorted(k for k in sub_a if k in sub_b)
        if not common:
            continue
        res = paired_bootstrap_variant(
            {k: sub_a[k] for k in common},
            {k: sub_b[k] for k in common},
            [lang], datasets, n=n, seed=seed)
        out[lang] = {
            "macro_a": res["macro_a"], "macro_b": res["macro_b"],
            "point": res["point"],
            "ci_low": res["ci_low"], "ci_high": res["ci_high"],
            "datasets": [k[1] for k in common],
        }
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True, help="system id of A (e.g. the student)")
    ap.add_argument("--b", required=True, help="system id of B (the reference, e.g. SaT)")
    ap.add_argument("--split", default="test", choices=["test", "dev"])
    ap.add_argument("--results-root", default=None,
                    help="default results/final/<split>/")
    ap.add_argument("--langs", nargs="+", required=True)
    ap.add_argument("--datasets", nargs="+", default=MAIN_TABLE_DATASETS)
    ap.add_argument("--variants", nargs="+", default=["clean", "corrupted"],
                    choices=["clean", "corrupted", "mosesne", "moses",
                             "sacrene"],
                    help="mosesne / moses / sacrene name the corrupted "
                         "builds explicitly (dev cells; the corrupted "
                         "margin applies to every non-clean variant)")
    ap.add_argument("--n", type=int, default=10000, help="bootstrap resamples")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--margin-clean", type=float, default=-0.5,
                    help="non-inferiority margin in F1 points, clean variant")
    ap.add_argument("--margin-corrupted", type=float, default=-1.0,
                    help="non-inferiority margin in F1 points, corrupted variant")
    ap.add_argument("--allow-partial", action="store_true",
                    help="compare the (lang, dataset) cells present for BOTH "
                         "systems even when one system has cells the other "
                         "lacks; without this flag any such cell is an error "
                         "(the paper claim needs the same grid for both)")
    ap.add_argument("--out", default=None,
                    help="output JSON path; the markdown table is written to "
                         "<out>.md")
    args = ap.parse_args()

    results_root = (Path(args.results_root) if args.results_root else
                    Path(ROOT) / "results" / "final" / args.split)
    results_root = results_root.resolve()

    langs, langs_source = resolve_langs(args.langs)

    doc = {
        "a": args.a, "b": args.b, "split": args.split,
        "n_resamples": args.n, "seed": args.seed,
        "margins": {"clean": args.margin_clean,
                    "corrupted": args.margin_corrupted},
        "results_root": str(results_root),
        "langs": langs,
        "langs_source": langs_source,
        "datasets": list(args.datasets),
        "allow_partial": bool(args.allow_partial),
        "compared_langs": None,
        "n_compared_langs": None,
        "partial": None,
        "provenance": None,
        "variants": {},
    }

    # ---- load the cells of every variant, check provenance and grid ----
    cells_by_variant = {}
    missing_by_variant = {}
    compared_by_variant = {}
    git_commits = {args.a: set(), args.b: set()}
    thresholds = {args.a: set(), args.b: set()}
    for variant in args.variants:
        cells_a = load_system_cells(results_root, args.a, langs,
                                    args.datasets, [variant])
        cells_b = load_system_cells(results_root, args.b, langs,
                                    args.datasets, [variant])
        check_pair_provenance(cells_a, cells_b, args.a, args.b)
        cells_by_variant[variant] = (cells_a, cells_b)
        for sid, cells in ((args.a, cells_a), (args.b, cells_b)):
            for c in cells.values():
                git_commits[sid].add(c["git_commit"])
                # a routed system (D45/D46) runs one model per cell: one
                # threshold per (system, chosen model), and the cell's
                # threshold must be the one routed.json gives that model
                rt = c.get("routed")
                if rt:
                    ch = rt.get("chosen_model")
                    if float(c["threshold"]) != float(
                            rt.get("thresholds", {}).get(ch, float("nan"))):
                        raise SystemExit(
                            f"REFUSING the comparison: a cell of {sid} "
                            f"used threshold {c['threshold']} but its "
                            f"routed model {ch!r} has "
                            f"{rt.get('thresholds', {}).get(ch)!r}")
                    thresholds[sid].add((ch, tuple(sorted(
                        rt["thresholds"].items()))))
                else:
                    thresholds[sid].add(c["threshold"])
        grid_a = {(k[0], k[1]) for k in cells_a}
        grid_b = {(k[0], k[1]) for k in cells_b}
        missing_by_variant[variant] = {
            "present_only_for_a": sorted(grid_a - grid_b),
            "present_only_for_b": sorted(grid_b - grid_a),
        }
        compared_by_variant[variant] = sorted(grid_a & grid_b)

    # per system ONE threshold across all its cells: thresholds are fixed
    # per model (chosen on dev data, never on test data)
    for sid in (args.a, args.b):
        kinds = {type(v) for v in thresholds[sid]}
        if tuple in kinds and len(kinds) > 1:
            raise SystemExit(f"REFUSING the comparison: {sid} mixes routed "
                             "and unrouted cells")
        if tuple in kinds:
            maps = {v[1] for v in thresholds[sid]}
            if len(maps) > 1:
                raise SystemExit(
                    f"REFUSING the comparison: routed system {sid} was "
                    f"evaluated with {len(maps)} different threshold maps")
        elif len(thresholds[sid]) > 1:
            vals = sorted(thresholds[sid], key=repr)
            raise SystemExit(
                f"REFUSING the comparison: system {sid} was evaluated "
                f"with {len(vals)} different thresholds across its cells "
                f"({vals}); one threshold per system is required. Re-run "
                "run_eval.py with --rerun-reason to refresh stale cells")

    # the languages actually compared come from the grids, not from --langs
    compared_langs = sorted({k[0] for variant in args.variants
                            for k in compared_by_variant[variant]})
    partial = set(compared_langs) != set(langs)

    if not args.allow_partial:
        one_sided = {v: m for v, m in missing_by_variant.items()
                     if m["present_only_for_a"] or m["present_only_for_b"]}
        if one_sided:
            lines = [
                "REFUSING the comparison: the two systems do not cover the "
                "same (lang, dataset) cells (pass --allow-partial to compare "
                "the common grid anyway; the missing cells are then listed "
                "in the output JSON):"]
            for variant in args.variants:
                if variant not in one_sided:
                    continue
                m = one_sided[variant]
                for side, sysname in (("present_only_for_a", args.a),
                                       ("present_only_for_b", args.b)):
                    if m[side]:
                        cells = ", ".join(f"{l}/{d}" for l, d in m[side])
                        lines.append(
                            f"  variant {variant}: {len(m[side])} cell(s) "
                            f"present only for {sysname}: {cells}")
            raise SystemExit("\n".join(lines))
        if partial:
            absent = [l for l in langs if l not in set(compared_langs)]
            raise SystemExit(
                "REFUSING the comparison: only "
                f"{len(compared_langs)} of the {len(langs)} requested "
                "languages have cells present for both systems (pass "
                "--allow-partial to compare them anyway; the compared "
                "languages and grid are then recorded and flagged "
                "partial):\n"
                "  languages without common cells: " + ", ".join(absent))

    doc["compared_langs"] = compared_langs
    doc["n_compared_langs"] = len(compared_langs)
    doc["partial"] = partial
    doc["provenance"] = {
        sid: {"git_commits": sorted(git_commits[sid],
                                    key=lambda v: (v is None, str(v))),
              "threshold": (
                  dict(next(iter(thresholds[sid]))[1])
                  if thresholds[sid] and isinstance(
                      next(iter(thresholds[sid])), tuple)
                  else next(iter(thresholds[sid]))
                  if len(thresholds[sid]) == 1 else None)}
        for sid in (args.a, args.b)
    }

    t0 = time.perf_counter()
    for variant in args.variants:
        cells_a, cells_b = cells_by_variant[variant]
        # per-variant bootstrap seed: --seed + the variant's index in
        # (clean, corrupted), so the two variants' CIs are independent
        seed_v = args.seed + VARIANT_SEED_INDEX[variant]
        res = paired_bootstrap_variant(cells_a, cells_b, langs,
                                       args.datasets, n=args.n,
                                       seed=seed_v)
        # the grid actually compared and the cells missing on either side
        # (the latter are non-empty only with --allow-partial)
        grid = compared_by_variant[variant]
        m = missing_by_variant[variant]
        res["compared_grid"] = [list(k) for k in grid]
        res["missing_cells"] = {
            "present_only_for_a": [list(k) for k in m["present_only_for_a"]],
            "present_only_for_b": [list(k) for k in m["present_only_for_b"]],
        }
        margin = (args.margin_clean if variant == "clean"
                  else args.margin_corrupted)
        res["margin_points"] = margin
        res["verdict"] = ("NON-INFERIOR" if res["ci_low"] * 100 > margin
                          else "NOT NON-INFERIOR")
        res["per_language"] = per_language_results(
            cells_a, cells_b, langs, args.datasets, n=args.n, seed=seed_v)
        doc["variants"][variant] = res
    doc["seconds"] = time.perf_counter() - t0

    # ---- overall claim (needs BOTH clean and corrupted) ----------------
    doc["claim"] = None
    if {"clean", "corrupted"} <= set(doc["variants"]):
        doc["claim"] = ("NON-INFERIOR"
                        if all(v["verdict"] == "NON-INFERIOR"
                               for v in doc["variants"].values())
                        else "NOT SHOWN")

    # ---- output ---------------------------------------------------------
    out_path = Path(args.out) if args.out else \
        Path(ROOT) / "results" / "final" / f"compare_{_slug(args.a)}_vs_{_slug(args.b)}_{args.split}.json"
    fe.atomic_write_json(out_path, doc)

    # markdown table to <out>.md ONLY: no JSON inside the .md file, no
    # separate .table.md file
    md = render_markdown(doc)
    md_path = out_path.with_suffix(".md")
    fe.atomic_write_text(md_path, md)
    print(md)
    print(f"\nJSON: {out_path}\nmarkdown: {md_path}")


def _slug(s: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in s)


def render_markdown(doc: dict) -> str:
    lines = []
    a, b = doc["a"], doc["b"]
    lines.append(f"# Non-inferiority comparison: {a} vs {b}")
    lines.append("")
    if doc.get("partial"):
        lines.append(
            f"**Partial comparison** (--allow-partial): "
            f"{doc['n_compared_langs']} of the {len(doc['langs'])} "
            "requested languages have cells for both systems and were "
            "compared: " + ", ".join(doc["compared_langs"]) + ".")
        lines.append("")
    lines.append(f"Paired bootstrap over blocks of 10 gold sentences, "
                 f"{doc['n_resamples']} resamples, seed {doc['seed']} "
                 "(per-variant bootstrap seed = seed + the variant's index "
                 "in (clean, corrupted)); percentile 95% CI; the verdict is "
                 "a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower "
                 "bound is above the margin); SaT aggregation "
                 "(per-language mean over the common datasets, macro over "
                 f"languages); {doc['n_compared_langs']} languages "
                 f"compared. Computing time: {doc['seconds']:.1f}s.")
    lines.append("")
    claim = doc.get("claim")
    if claim == "NON-INFERIOR":
        lines.append("**Overall claim: NON-INFERIOR** (both the clean and "
                     "the corrupted variant pass their one-sided test at "
                     "2.5%).")
    elif claim == "NOT SHOWN":
        lines.append("**Overall claim: NOT SHOWN** (non-inferiority is not "
                     "shown on at least one variant).")
    else:
        lines.append("Overall claim: none -- an overall verdict is emitted "
                     "only when both the clean and the corrupted variant "
                     "are compared; per-variant verdicts below.")
    lines.append("")
    for variant, res in doc["variants"].items():
        margin = res["margin_points"]
        lines.append(f"## Variant: {variant}")
        lines.append("")
        mc = res.get("missing_cells", {})
        if mc.get("present_only_for_a") or mc.get("present_only_for_b"):
            lines.append(f"**Warning: partial grid** (--allow-partial); "
                         "cells below were NOT compared:")
            lines.append("")
            for side, sysname in (("present_only_for_a", a),
                                  ("present_only_for_b", b)):
                if mc.get(side):
                    cells = ", ".join(f"{l}/{d}" for l, d in mc[side])
                    lines.append(f"- present only for {sysname}: {cells}")
            lines.append("")
        lines.append("| measure | value |")
        lines.append("|---|---|")
        lines.append(f"| macro F1 A ({a}) | {res['macro_a']*100:.2f} |")
        lines.append(f"| macro F1 B ({b}) | {res['macro_b']*100:.2f} |")
        lines.append(f"| difference A-B (points) | {res['point']*100:+.2f} |")
        lines.append(f"| percentile 95% CI (points) | "
                     f"[{res['ci_low']*100:+.2f}, {res['ci_high']*100:+.2f}] |")
        lines.append(f"| margin (points) | {margin:+.2f} |")
        lines.append(f"| verdict | **{res['verdict']}** |")
        lines.append("")
        lines.append("Per-language differences (points):")
        lines.append("")
        lines.append("| lang | datasets | A | B | A-B | 95% CI |")
        lines.append("|---|---|---|---|---|---|")
        for lang, pr in sorted(res["per_language"].items()):
            lines.append(
                f"| {lang} | {','.join(pr['datasets'])} "
                f"| {pr['macro_a']*100:.2f} | {pr['macro_b']*100:.2f} "
                f"| {pr['point']*100:+.2f} "
                f"| [{pr['ci_low']*100:+.2f}, {pr['ci_high']*100:+.2f}] |")
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
