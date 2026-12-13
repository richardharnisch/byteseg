#!/usr/bin/env python3
"""Compare reproduction results against the authors' released JSONs.

Reads a results file written by run_repro.py ({"model|lang|dataset": {...}}),
the released evaluation_results JSONs from data/sateval/wtpsplit_repo, and
prints per-cell deltas plus the main-table macro aggregation (per-language
mean over ud/opus100/ersatz, macro over the compared languages), matching the
paper's Table 2 conventions (verified: sat-sm-3l -> 91.6, sat-3l -> 84.9).

Two variants are compared per model:

  clean     -- the --datasets corpora (default ud/opus100/ersatz), read from
               the released file under the same dataset key;
  corrupted -- the ASR-corrupted counterparts of those corpora. run_repro.py
               keys our corrupted cells "<corpus>-corrupted-asr" (the
               corruption variant, mosesne / moses / sacrene, is a
               build-time choice and not part of the key); the released
               files key the same corpus "<corpus>-corrupted-asr". Each of
               our corrupted keys is mapped to the released key of the same
               corpus and the match is printed. The -sm released files
               carry no corrupted cells for the main-table corpora (only
               the base-model released files do), so for the -sm models
               the corrupted variant prints a note instead of numbers.

Released-stem mapping (our keys are the HF model names; the released stems
swap the -sm suffix to a prefix):

    sat-1l-sm -> sat-sm-1l   sat-3l-sm -> sat-sm-3l   sat-12l-sm -> sat-sm-12l
    sat-1l    -> sat-1l      sat-3l    -> sat-3l      sat-12l    -> sat-12l

sat-sm-<N>l is the form that reproduces the SaT paper's Table 2
("sat-sm-3l -> 91.6"). sat-1l-sm.json and sat-sm-1l.json both exist (byte
identical); every candidate file that exists is reported and the documented
one is used. --released-stem overrides the mapping.

Per model and variant the script prints: number of cells compared, max
|delta|, share of cells within 0.5 F1 points, per-language mean ours vs
released (over the same compared cells) and the share of languages within
0.5 points, and the macro over the compared languages (the paper's
81-language macro set) ours vs released with the delta. --out writes the same
numbers as JSON (atomic write: temp file in the target directory, then
os.replace).

Usage:
    .venv/bin/python scripts/5_evaluate/sat_reproduction/compare_released.py \
        --results results/sateval/repro/subset10_main.json --model sat-1l-sm \
        --out results/sateval/compare/subset10_sat-1l-sm.json
"""

import argparse
import json
import os
import re
import sys
import tempfile
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from byteseg.research import sateval  # noqa: E402

RELEASED_DIR = os.path.join(ROOT, "data", "sateval", "wtpsplit_repo",
                            "wtpsplit", "evaluation", "evaluation_results",
                            "main")
RELEASED_METRIC = "u"  # released JSONs: "u" holds the Table-2-convention F1
WITHIN = 0.005         # "within 0.5 F1 points" on the 0-1 scale

_SM_MODEL_RE = re.compile(r"^sat-(\d+)l-sm$")


def candidate_stems(model):
    """Released-file stems that may hold this model's results, best first.

    sat-<N>l-sm -> [sat-sm-<N>l (the documented paper form), sat-<N>l-sm];
    anything else -> [itself].
    """
    m = _SM_MODEL_RE.match(model)
    if m:
        return [f"sat-sm-{m.group(1)}l", model]
    return [model]


def released_corrupted_key(our_ds):
    """Released dataset key holding the corrupted cells of the same corpus.

    Our corrupted keys are "<corpus>-corrupted-asr" (run_repro.py stores the
    logical dataset name; the corruption variant is a build-time choice), the
    released files key the same corpus "<corpus>-corrupted-asr". Returns None
    for a dataset that is not corrupted.
    """
    m = re.match(r"^(.*?)-corrupted", our_ds)
    if not m:
        return None
    return f"{m.group(1)}-corrupted-asr"


def variant_datasets(datasets):
    """Split --datasets into our clean and corrupted dataset keys.

    A listed key that is already corrupted joins the corrupted variant as
    itself; a clean corpus contributes its "<corpus>-corrupted-asr"
    counterpart.
    """
    clean = [d for d in datasets if "-corrupted" not in d]
    corrupted = []
    for d in datasets:
        key = d if "-corrupted" in d else f"{d}-corrupted-asr"
        if key not in corrupted:
            corrupted.append(key)
    return clean, corrupted


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_results(path, attempts=3, delay=0.5):
    """load_json with a retry: a running driver rewrites the file in place."""
    for i in range(attempts):
        try:
            return load_json(path)
        except (json.JSONDecodeError, OSError):
            if i == attempts - 1:
                raise
            time.sleep(delay)


def released_u(released):
    """Flatten a released JSON to {(lang, ds): u}, keeping cells with a u."""
    flat = {}
    for lang, dss in released.items():
        for ds, cell in dss.items():
            if isinstance(cell, dict) and cell.get(RELEASED_METRIC) is not None:
                flat[(lang, ds)] = cell[RELEASED_METRIC]
    return flat


def resolve_stem(model, released_dir, override=None):
    """Pick the released JSON stem for one model.

    Returns {"stem", "candidates", "identical", "candidate_max_diff",
    "error"}: every candidate file that exists, whether all candidates have
    identical content, the max |u| difference between the chosen file and the
    other candidates (None when identical or single), and "error" instead of
    a choice when nothing resolves.
    """
    if override:
        path = os.path.join(released_dir, f"{override}.json")
        if not os.path.exists(path):
            return {"error": f"no released file for --released-stem {override!r}: "
                             f"{path} does not exist"}
        return {"stem": override, "candidates": [override],
                "identical": None, "candidate_max_diff": None, "error": None}
    candidates = [c for c in candidate_stems(model)
                  if os.path.exists(os.path.join(released_dir, f"{c}.json"))]
    if not candidates:
        tried = ", ".join(candidate_stems(model))
        available = ", ".join(sorted(f[:-5] for f in os.listdir(released_dir)
                                     if f.endswith(".json")))
        return {"error": f"no released JSON for model {model!r} (tried {tried}); "
                        f"available stems: {available}"}
    resolved = {"stem": candidates[0], "candidates": candidates,
                "identical": None, "candidate_max_diff": None, "error": None}
    if len(candidates) > 1:
        used_u = released_u(load_json(
            os.path.join(released_dir, f"{candidates[0]}.json")))
        identical = True
        max_diff = 0.0
        for other in candidates[1:]:
            alt = load_json(os.path.join(released_dir, f"{other}.json"))
            if alt != load_json(os.path.join(released_dir, f"{candidates[0]}.json")):
                identical = False
            alt_u = released_u(alt)
            for k in used_u.keys() & alt_u.keys():
                max_diff = max(max_diff, abs(used_u[k] - alt_u[k]))
        resolved["identical"] = identical
        resolved["candidate_max_diff"] = None if identical else max_diff
    return resolved


def compare_variant(results, model, released, our_datasets, variant, stem):
    """Compare our cells of one variant against the released JSON.

    Returns a summary dict with the key match (our ds -> released key), the
    per-cell rows, the per-language means over the same compared cells (both
    sides over the intersection, so the delta is meaningful), the shares
    within 0.5 points and the macro numbers; or a "note" when nothing could
    be compared.
    """
    key_map = {}
    for ds in our_datasets:
        key_map[ds] = ds if "-corrupted" not in ds else released_corrupted_key(ds)
    rows = []
    by_lang = {}
    our_cells = 0
    for key, cell in sorted(results.items()):
        parts = key.split("|")
        if len(parts) != 3:
            continue
        m, lang, ds = parts
        if m != model or ds not in key_map:
            continue
        if not isinstance(cell, dict) or not cell.get("done"):
            continue
        f1 = cell.get("f1")
        if f1 is None:
            continue
        our_cells += 1
        rk = key_map[ds]
        theirs = released.get(lang, {}).get(rk, {}).get(RELEASED_METRIC) if rk else None
        if theirs is None:
            continue
        rows.append({"lang": lang, "dataset": ds, "released_key": rk,
                     "ours": f1, "released": theirs, "delta": f1 - theirs})
        by_lang.setdefault(lang, []).append((f1, theirs))

    summary = {"our_ds_to_released_key": key_map, "our_cells": our_cells,
               "n_cells": len(rows), "cells": rows}
    keys = " / ".join(f"'{k}'" for k in sorted(set(key_map.values()) - {None}))
    if not rows:
        if our_cells:
            note = (f"no released cells for the {variant} variant in {stem}.json: "
                    f"none of our {our_cells} cells has a counterpart under the "
                    f"released keys {keys}; our cells are left uncompared")
            if variant == "corrupted" and model.endswith("-sm"):
                note += (" (the -sm released files carry no corrupted cells for "
                         "the main-table corpora; only the base-model released "
                         "files do)")
        else:
            note = (f"no our cells for the {variant} variant in the results file "
                    f"(our dataset keys: {keys})")
        summary["note"] = note
        return summary

    deltas = [r["delta"] for r in rows]
    n_within = sum(1 for d in deltas if abs(d) <= WITHIN)
    summary["max_abs_delta"] = max(abs(d) for d in deltas)
    summary["n_cells_within"] = n_within
    summary["share_cells_within"] = n_within / len(rows)

    per_language = {}
    for lang in sorted(by_lang):
        vals = by_lang[lang]
        ours_mean = sum(v[0] for v in vals) / len(vals)
        theirs_mean = sum(v[1] for v in vals) / len(vals)
        per_language[lang] = {"n_cells": len(vals), "ours": ours_mean,
                              "released": theirs_mean,
                              "delta": ours_mean - theirs_mean}
    summary["per_language"] = per_language
    n_langs_within = sum(1 for v in per_language.values() if abs(v["delta"]) <= WITHIN)
    summary["n_langs"] = len(per_language)
    summary["n_langs_within"] = n_langs_within
    summary["share_langs_within"] = n_langs_within / len(per_language)

    paper_langs = set(sateval.LANGS_85) - set(sateval.MACRO81_EXCLUDED)
    macro_langs = [l for l in per_language if l in paper_langs]
    summary["excluded_from_macro"] = sorted(set(per_language) - set(macro_langs))
    if macro_langs:
        summary["macro_langs"] = macro_langs
        summary["macro_ours"] = sum(per_language[l]["ours"] for l in macro_langs) / len(macro_langs)
        summary["macro_released"] = sum(per_language[l]["released"] for l in macro_langs) / len(macro_langs)
        summary["macro_delta"] = summary["macro_ours"] - summary["macro_released"]
    return summary


def print_variant(variant, summary):
    print(f"\n-- variant {variant} --")
    for ds, rk in summary["our_ds_to_released_key"].items():
        print(f"key match: our '{ds}' -> released '{rk}'")
    if not summary["cells"]:
        print(f"our cells in results: {summary['our_cells']}; cells compared: 0")
        print(f"NOTE: {summary['note']}")
        return
    print(f"{'lang':6} {'dataset':26} {'ours':>8} {'released':>9} {'delta':>8}")
    for r in summary["cells"]:
        print(f"{r['lang']:6} {r['dataset']:26} {r['ours']:8.4f} "
              f"{r['released']:9.4f} {r['delta']:+8.4f}")
    n = summary["n_cells"]
    print(f"cells compared: {n}; max |delta| = {summary['max_abs_delta']:.4f}; "
          f"within 0.5 pts: {summary['n_cells_within']}/{n} "
          f"({summary['share_cells_within']:.3f})")
    print("per-language mean over the compared cells (points):")
    print(f"{'lang':6} {'cells':>5} {'ours':>8} {'released':>9} {'delta':>8}")
    for lang, v in summary["per_language"].items():
        print(f"{lang:6} {v['n_cells']:5} {100 * v['ours']:8.2f} "
              f"{100 * v['released']:9.2f} {100 * v['delta']:+8.2f}")
    print(f"languages compared: {summary['n_langs']}; within 0.5 pts: "
          f"{summary['n_langs_within']}/{summary['n_langs']} "
          f"({summary['share_langs_within']:.3f})")
    if "macro_ours" in summary:
        print(f"macro over {len(summary['macro_langs'])} languages: "
              f"ours {100 * summary['macro_ours']:.2f} vs released "
              f"{100 * summary['macro_released']:.2f} "
              f"(delta {100 * summary['macro_delta']:+.2f})")
    else:
        print("macro: no compared language is among the paper's 81; not computed")
    if summary["excluded_from_macro"]:
        print(f"(excluded from the macro, not among the paper's 81 languages: "
              f"{', '.join(summary['excluded_from_macro'])})")


def atomic_write_json(path, obj):
    """Write JSON atomically: temp file in the target directory, os.replace."""
    path = os.path.abspath(path)
    out_dir = os.path.dirname(path) or "."
    os.makedirs(out_dir, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=out_dir, prefix=os.path.basename(path) + ".",
                               suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, ensure_ascii=False)
            f.write("\n")
        os.replace(tmp, path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Compare run_repro.py results against the authors' "
                    "released evaluation JSONs.")
    ap.add_argument("--results", required=True,
                    help="results JSON written by run_repro.py")
    ap.add_argument("--model", nargs="+", required=True,
                    help="model name(s) as used in the results keys, "
                         "e.g. sat-3l-sm sat-1l")
    ap.add_argument("--datasets", nargs="+", default=sateval.MAIN_TABLE_DATASETS,
                    help="clean corpora to compare (default: ud opus100 ersatz); "
                         "their -corrupted-asr counterparts form the corrupted "
                         "variant, and a listed corrupted key joins it directly")
    ap.add_argument("--released-stem", default=None,
                    help="use this released file stem instead of the documented "
                         "model -> stem mapping (exactly one --model)")
    ap.add_argument("--released-dir", default=RELEASED_DIR,
                    help="directory holding the released <stem>.json files")
    ap.add_argument("--out", default=None,
                    help="write the summary numbers as JSON to PATH "
                         "(atomic write)")
    args = ap.parse_args(argv)

    if args.released_stem and len(args.model) != 1:
        ap.error("--released-stem applies to exactly one --model")

    results = load_results(args.results)
    clean_ds, corrupted_ds = variant_datasets(args.datasets)

    print(f"results: {os.path.abspath(args.results)}")
    print(f"released dir: {os.path.abspath(args.released_dir)}; "
          f"datasets: {' '.join(args.datasets)}; "
          f"metric: released '{RELEASED_METRIC}' vs our 'f1'")

    report = {
        "results_path": os.path.abspath(args.results),
        "released_dir": os.path.abspath(args.released_dir),
        "released_metric": RELEASED_METRIC,
        "our_metric": "f1",
        "datasets": args.datasets,
        "within_points": WITHIN,
        "units": "F1 values are fractions on the 0-1 scale; per-language "
                 "means and macros are also printed as points (x100)",
        "models": {},
    }
    if args.released_stem:
        report["released_stem_override"] = args.released_stem

    failed = []
    for model in args.model:
        resolved = resolve_stem(model, args.released_dir, args.released_stem)
        print(f"\n== {model} ==")
        if resolved["error"]:
            print(f"error: {resolved['error']}")
            report["models"][model] = {"error": resolved["error"]}
            failed.append(model)
            continue
        released_path = os.path.join(args.released_dir, f"{resolved['stem']}.json")
        released = load_json(released_path)
        print(f"released file: {released_path}")
        for other in resolved["candidates"][1:]:
            if resolved["identical"]:
                print(f"also present: {other}.json (identical content)")
            else:
                print(f"also present: {other}.json (DIFFERS from the used file: "
                      f"max |{RELEASED_METRIC}| difference "
                      f"{resolved['candidate_max_diff']:.4f} over common cells)")
        entry = {
            "released_stem": resolved["stem"],
            "released_path": os.path.abspath(released_path),
            "candidate_stems": resolved["candidates"],
            "candidates_identical": resolved["identical"],
            "variants": {},
        }
        if resolved["candidate_max_diff"] is not None:
            entry["candidate_max_abs_delta_u"] = resolved["candidate_max_diff"]
        for variant, our_ds in (("clean", clean_ds), ("corrupted", corrupted_ds)):
            summary = compare_variant(results, model, released, our_ds,
                                      variant, resolved["stem"])
            entry["variants"][variant] = summary
            print_variant(variant, summary)
        report["models"][model] = entry

    if args.out:
        atomic_write_json(args.out, report)
        print(f"\nwrote {os.path.abspath(args.out)}")
    if failed:
        print(f"\nfailed models: {', '.join(failed)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
