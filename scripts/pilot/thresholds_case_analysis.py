#!/usr/bin/env python
"""Advisor controls: dev-tuned thresholds + case control (nopunct_all).

For conditions {clean, nopunct_all_lower, nopunct_all} x systems {pilot-aug,
sat-3l-sm, sat-3l}, scores the 17 pilot-cuts test sets at (a) the system's
DEFAULT threshold (reusing the pilot's stored test probabilities:
results/pilot/probs (PyTorch SaT) and results/pilot/eval/aug.json cand/probs;
new ONNX probabilities only for the nopunct_all condition) and (b) the
DEV-TUNED threshold from results/pilot/dev_thresholds.json.

Non-paragraph F1, per-set and macro (metrics2.macro_bootstrap, n=10000,
seed 0), paired macro differences pilot-aug minus SaT
(macro_paired_bootstrap imported from analyze_pilot.py).

Output: results/pilot/thresholds_case.json (+ printed summary; the report
THRESHOLDS_CASE.md is written from scripts/pilot/render_tc.py).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import lib_v2 as L  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from analyze_pilot import macro_paired_bootstrap  # noqa: E402

torch.set_num_threads(3)

CONDITIONS = ["clean", "nopunct_all_lower", "nopunct_all"]
SYSTEMS = ["aug", "sat-3l-sm", "sat-3l"]
PILOT_CUTS_FILES = {
    "clean": L.OUT / "test_cuts.json",
    "nopunct_all_lower": L.OUT / "test_cuts.json",
    "nopunct_all": L.OUT / "cuts_nopunct_all.json",
}


def test_key(cond: str, tb: str) -> str:
    if cond == "nopunct_all":
        return f"{tb}__test__{cond}"
    return f"{tb}__{cond}"


def sat_probs_path(system: str, cond: str, tb: str) -> Path:
    if cond == "nopunct_all":
        return L.OUT / "probs_onnx" / system / f"{test_key(cond, tb)}.npy"
    return L.OUT / "probs" / system / f"{tb}__{cond}.npy"


def aug_probs_source(cond: str) -> tuple[Path, dict]:
    if cond == "nopunct_all":
        doc = json.loads((L.OUT / "aug_case_probs.json").read_text(
            encoding="utf-8"))["records"]
        return L.OUT / "aug_case_probs.json", doc
    doc = json.loads((L.OUT / "eval" / "aug.json").read_text(
        encoding="utf-8"))["records"]
    return L.OUT / "eval" / "aug.json", doc


def counts_for(system: str, cond: str, tb: str, thr: float, ctx: dict):
    """Per-unit (tp, fp, fn) nonpara counts for one set at threshold thr."""
    cuts = ctx["cuts"][cond]
    _, text, gold, para, units = L.load_split_set(cuts, test_key(cond, tb))
    if system == "aug":
        rec = ctx["aug"][cond][test_key(cond, tb)]
        cand = np.asarray(rec["cand"], dtype=np.int64)
        probs = np.asarray(rec["probs"], dtype=np.float64)
        pred = {int(c) for c, q in zip(cand, probs) if q >= thr}
    else:
        arr = np.load(sat_probs_path(system, cond, tb))
        assert len(arr) == len(text), (system, cond, tb)
        pred = L.sat_pred_offsets(arr, thr, ctx["ws"][cond][tb],
                                  ctx["run_start"][cond][tb])
    return L.counts_nonpara(pred, gold, para, units)


def check_pilot_counts_match(system: str, cond: str, tb: str,
                              counts: tuple) -> None:
    """Hard check for clean / nopunct_all_lower at the DEFAULT threshold:
    the re-derived nonpara counts must EXACTLY equal the pilot's recorded
    per-unit counts (results/pilot/eval/*.json), proving the re-scoring
    path (npy probs + vectorized convention) reproduces the pilot eval."""
    pilot_file = L.OUT / "eval" / f"{system}.json"
    recs = json.loads(pilot_file.read_text(encoding="utf-8"))["records"]
    rec = recs[f"{tb}__{cond}"]
    ref = rec["counts"]["nonpara"]
    for i, part in enumerate(("tp", "fp", "fn")):
        got = [int(x) for x in counts[i]]
        want = ref[part]
        assert got == want, (
            f"{system}/{cond}/{tb} {part}: re-derived {sum(got)} pilot "
            f"{sum(want)} (len {len(got)} vs {len(want)})")
    assert abs(rec["counts"]["nonpara"]["f1"]
               - L.metrics2.f1_from_counts(*counts)) < 1e-12, (
        f"{system}/{cond}/{tb}: f1 mismatch")


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", default=",".join(CONDITIONS),
                    help="subset of conditions to score (default: all)")
    args = ap.parse_args()
    conds = [c for c in args.conditions.split(",") if c]

    dev_thr = json.loads((L.OUT / "dev_thresholds.json").read_text(
        encoding="utf-8"))
    thresholds = {
        s: {c: {"default": (L.AUG_DEFAULT if s == "aug"
                            else L.SAT_DEFAULT[s]),
                "dev-tuned": dev_thr["systems"][s][c]["best_threshold"]}
            for c in CONDITIONS}
        for s in SYSTEMS}

    ctx = {"cuts": {}, "aug": {}, "ws": {}, "run_start": {}}
    for cond in CONDITIONS:
        ctx["cuts"][cond] = json.loads(
            PILOT_CUTS_FILES[cond].read_text(encoding="utf-8"))
        _, aug_doc = aug_probs_source(cond)
        ctx["aug"][cond] = aug_doc
        ctx["ws"][cond], ctx["run_start"][cond] = {}, {}
        for tb in L.TREEBANKS_17:
            _, text, _, _, _ = L.load_split_set(
                ctx["cuts"][cond], test_key(cond, tb))
            ws, run_start = L.ws_pattern(text)
            ctx["ws"][cond][tb] = ws
            ctx["run_start"][cond][tb] = run_start

    results = {c: {s: {} for s in SYSTEMS} for c in CONDITIONS}
    missing = []
    for cond in CONDITIONS:
        if cond not in conds:
            continue
        for s in SYSTEMS:
            for mode in ("default", "dev-tuned"):
                thr = thresholds[s][cond][mode]
                per_set, sets_counts = {}, []
                for tb in L.TREEBANKS_17:
                    try:
                        c = counts_for(s, cond, tb, thr, ctx)
                    except (FileNotFoundError, KeyError, AssertionError) as e:
                        missing.append(f"{s}/{cond}/{mode}/{tb}: {e!r}")
                        raise
                    if (mode == "default" and cond in
                            ("clean", "nopunct_all_lower")
                            and s in ("aug", "sat-3l-sm", "sat-3l")):
                        check_pilot_counts_match(s, cond, tb, c)
                    sets_counts.append(c)
                    per_set[tb] = L.metrics2.f1_from_counts(*c)
                mac = L.metrics2.macro_bootstrap(
                    sets_counts, n=L.N_BOOT, seed=L.SEED)
                results[cond][s][mode] = {
                    "threshold": thr, "macro_f1": mac["macro_f1"],
                    "ci_low": mac["ci_low"], "ci_high": mac["ci_high"],
                    "per_set_f1": per_set,
                    "counts": [[[int(x) for x in c[0]],
                                [int(x) for x in c[1]],
                                [int(x) for x in c[2]]]
                               for c in sets_counts],
                }
                print(f"{s:10s} {cond:18s} {mode:9s} thr {thr:>5} "
                      f"macro {100 * mac['macro_f1']:.2f} "
                      f"[{100 * mac['ci_low']:.2f}, "
                      f"{100 * mac['ci_high']:.2f}]", flush=True)

    def arr(s, cond, mode):
        c = results[cond][s][mode]["counts"]
        return [(np.asarray(x[0], dtype=np.int64),
                 np.asarray(x[1], dtype=np.int64),
                 np.asarray(x[2], dtype=np.int64)) for x in c]

    paired = {c: {} for c in CONDITIONS}
    for cond in CONDITIONS:
        if cond not in conds:
            continue
        for ref in ("sat-3l-sm", "sat-3l"):
            paired[cond][f"aug_minus_{ref}"] = {}
            for mode in ("default", "dev-tuned"):
                paired[cond][f"aug_minus_{ref}"][mode] = \
                    macro_paired_bootstrap(arr("aug", cond, mode),
                                           arr(ref, cond, mode))

    wall = {}
    for model in ("sat-3l-sm", "sat-3l"):
        t = json.loads((L.OUT / "probs_onnx" / model / "timing.json")
                       .read_text(encoding="utf-8"))["per_set"]
        wall[model] = {
            "dev_total_predict_s": sum(
                v["predict_s"] for k, v in t.items()
                if "__dev__" in k),
            "case_total_predict_s": sum(
                v["predict_s"] for k, v in t.items()
                if "__test__nopunct_all" in k),
            "n_sets": len(t),
        }

    out = {
        "meta": {
            "test_cuts": {c: str(PILOT_CUTS_FILES[c].relative_to(L.ROOT))
                          for c in CONDITIONS},
            "probs_sources": {
                "clean/nopunct_all_lower": "pilot: PyTorch SaT npys "
                    "(results/pilot/probs) + aug eval cand/probs",
                "nopunct_all": "new: ONNX SaT npys "
                    "(results/pilot/probs_onnx) + aug_case_probs.json",
            },
            "thresholds": thresholds,
            "n_boot": L.N_BOOT, "seed": L.SEED,
            "verify_split_path_equivalence":
                dev_thr["verify_split_path_equivalence"],
        },
        "dev_thresholds_summary": {
            s: {c: {"default": thresholds[s][c]["default"],
                    "dev_f1_at_default":
                        dev_thr["systems"][s][c]["macro_f1_at_default"],
                    "dev-tuned": thresholds[s][c]["dev-tuned"],
                    "dev_f1_at_best":
                        dev_thr["systems"][s][c]["macro_f1_at_best"]}
                for c in CONDITIONS} for s in SYSTEMS},
        "results": results,
        "paired": paired,
        "onnx_wall": wall,
    }
    L.atomic_json(L.OUT / "thresholds_case.json", out)
    print("-> results/pilot/thresholds_case.json")

    print("\nPaired (dev-tuned), aug minus SaT, points [95% CI]:")
    for cond in conds:
        for ref in ("sat-3l-sm", "sat-3l"):
            r = paired[cond][f"aug_minus_{ref}"]["dev-tuned"]
            print(f"  {cond:18s} vs {ref:10s} "
                  f"{100 * r['delta']:+.2f} "
                  f"[{100 * r['ci_low']:+.2f}, {100 * r['ci_high']:+.2f}] "
                  f"frac<=0 {r['frac_resamples_le_0']:.4f}")


if __name__ == "__main__":
    main()
