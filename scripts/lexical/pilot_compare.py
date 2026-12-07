#!/usr/bin/env python
"""Paired comparison of lex-LR with the pilot systems (pilot texts).

The pilot (results/pilot/) truncated four test texts to ~150k chars
(Hindi-HDTB, Polish-PDB, Russian-SynTagRus, Spanish-AnCora); the other
13 are whole. This script re-scores the per-treebank lex-LR models on
EXACTLY the pilot's texts (results/pilot/test_cuts.json truncation,
same gold/para/unit restriction as scripts/pilot/eval_pilot.py
load_case), at the same thresholds as the full-text run (thresholds are
dev properties; test truncation does not change them), and then runs
paired statistics against pilot-aug / SaT-3l-sm / SaT-3l per set and on
the macro (paired resample-wise macro difference, same method as
scripts/pilot/analyze_pilot.py: per-set unit resampling shared between
both systems).

Output: results/lexical/pilot_paired.json
- trunc_records[key]: lex-LR per-unit counts + F1 on the pilot text
- per_set_paired[<sys>][key]: paired_bootstrap vs that system
- macro_paired[<sys>][variant]: macro paired delta (17 sets, pilot texts)
- macro_lex_lr_trunc[variant]: macro F1 + CI of lex-LR on pilot texts
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" /
                       "pilot"))

import numpy as np  # noqa: E402

from analyze_pilot import macro_paired_bootstrap  # noqa: E402
from microsplit import metrics2  # noqa: E402

from common import (N_BOOT, BOOT_SEED, OUT, TREEBANKS, env_threads,  # noqa: E402
                    load_cache)
import common  # noqa: E402

ROOT = common.ROOT
PILOT = ROOT / "results" / "pilot"
RESULTS = OUT / "results.json"
OUTPATH = OUT / "pilot_paired.json"
PILOT_SYSTEMS = ["aug", "sat-3l-sm", "sat-3l"]
SHORT = {"aug": "pilot-aug", "sat-3l-sm": "SaT-3L-sm",
         "sat-3l": "SaT-3L"}
VARIANTS = ["clean", "nopunct_all_lower"]


def load_pilot_records() -> dict:
    recs = {}
    for s in PILOT_SYSTEMS:
        doc = json.loads((PILOT / "eval" / f"{s}.json").read_text(
            encoding="utf-8"))
        recs[s] = doc["records"]
    return recs


def main() -> None:
    env_threads(2)
    cuts = json.loads((PILOT / "test_cuts.json").read_text(encoding="utf-8"))
    pilot_recs = load_pilot_records()
    my_doc = json.loads(RESULTS.read_text(encoding="utf-8"))

    trunc_records = {}
    for tb in TREEBANKS:
        for var in VARIANTS:
            key = f"{tb}__{var}"
            cut = cuts[key]["cut"]
            rec = my_doc["records"][f"{tb}__{var}__lex_lr"]
            thr = rec["test"]["threshold"]
            scores = np.load(OUT / "probs" / f"lex_lr__{tb}__{var}.npy")
            _, cand, _ = load_cache(tb, "test", var)
            cand = np.asarray(cand)
            if cut is not None:
                keep = cand < cut
                cand = cand[keep]
                scores = scores[keep]
            d = common.DATA / tb / "test" / var
            text = (d / "text.txt").read_text(encoding="utf-8")
            gold = set(json.loads((d / "gold.json").read_text(
                encoding="utf-8")))
            para = set(json.loads((d / "para.json").read_text(
                encoding="utf-8")))
            units = json.loads((common.DATA / tb / "test" /
                                "meta.json").read_text(
                                    encoding="utf-8"))["units"][var]
            if cut is not None:
                text = text[:cut]
                gold = {g for g in gold if g < cut}
                para = {p for p in para if p < cut}
                units = [u for u in units if u[1] <= cut]
                units += [[u[0], cut] for u in units
                          if u[0] < cut < u[1]]
                units.sort()
            assert len(cand) == len(scores)
            pred = {int(c) for c, s in zip(cand, scores) if s >= thr}
            tp, fp, fn = metrics2.counts_per_unit(
                pred, gold, para, units, mode=metrics2.NONPARA)
            f1 = metrics2.f1_from_counts(tp, fp, fn)
            trunc_records[key] = {
                "treebank": tb, "variant": var, "cut": cut,
                "threshold": thr, "chars": len(text),
                "truncated": cut is not None,
                "f1": f1, "n_pred": len(pred), "gold_n": len(gold - para),
                "counts": {"tp": [int(x) for x in tp],
                           "fp": [int(x) for x in fp],
                           "fn": [int(x) for x in fn]},
            }
            # unit identity with the pilot protocol
            assert len(units) == pilot_recs["aug"][key]["units_n"], \
                f"{key}: units {len(units)} != pilot " \
                f"{pilot_recs['aug'][key]['units_n']}"
            print(f"{key}: cut {cut} lex_lr trunc F1 {f1:.4f}", flush=True)

    def arrs(rec):  # pilot record -> (tp, fp, fn) arrays
        return (np.asarray(rec["counts"]["nonpara"]["tp"], np.int64),
                np.asarray(rec["counts"]["nonpara"]["fp"], np.int64),
                np.asarray(rec["counts"]["nonpara"]["fn"], np.int64))

    def my_arrs(key):
        c = trunc_records[key]["counts"]
        return (np.asarray(c["tp"], np.int64),
                np.asarray(c["fp"], np.int64),
                np.asarray(c["fn"], np.int64))

    per_set_paired, macro_paired, macro_lex = {}, {}, {}
    for sysname in PILOT_SYSTEMS:
        per_set_paired[sysname] = {}
        for key in trunc_records:
            per_set_paired[sysname][key] = metrics2.paired_bootstrap(
                my_arrs(key), arrs(pilot_recs[sysname][key]),
                n=N_BOOT, seed=BOOT_SEED)
    for var in VARIANTS:
        sets_lex = [my_arrs(f"{tb}__{var}") for tb in TREEBANKS]
        r = metrics2.macro_bootstrap(sets_lex, n=N_BOOT, seed=BOOT_SEED)
        macro_lex[var] = {"macro_f1": r["macro_f1"],
                          "ci_low": r["ci_low"], "ci_high": r["ci_high"],
                          "per_set_f1": r["per_set_f1"]}
        macro_paired[var] = {}
        for sysname in PILOT_SYSTEMS:
            sets_sys = [arrs(pilot_recs[sysname][f"{tb}__{var}"])
                        for tb in TREEBANKS]
            macro_paired[var][sysname] = macro_paired_bootstrap(
                sets_lex, sets_sys, n=N_BOOT, seed=BOOT_SEED)

    doc = {
        "meta": {
            "method": ("lex-LR refit-free re-scoring on the pilot's "
                       "exact texts; thresholds = the full-text run's "
                       "dev-tuned thresholds; predictions = score >= "
                       "thr (pilot systems also union para ends, "
                       "removed by the nonpara metric)"),
            "units_check": ("len(units) == pilot eval records units_n "
                            "for all 34 keys (asserted)"),
            "paired_macro": ("resample-wise macro mean difference with "
                             "per-set unit resampling shared between "
                             "the two systems (analyze_pilot."
                             "macro_paired_bootstrap)"),
            "bootstrap": {"n": N_BOOT, "seed": BOOT_SEED},
        },
        "trunc_records": trunc_records,
        "per_set_paired": per_set_paired,
        "macro_lex_lr_pilot_texts": macro_lex,
        "macro_paired": macro_paired,
    }
    OUTPATH.write_text(json.dumps(doc, indent=1), encoding="utf-8")

    for var in VARIANTS:
        m = macro_lex[var]
        line = [f"lex_lr (pilot texts) {var}: macro "
                f"{100*m['macro_f1']:.2f} "
                f"[{100*m['ci_low']:.2f}, {100*m['ci_high']:.2f}]"]
        for sysname in PILOT_SYSTEMS:
            r = macro_paired[var][sysname]
            line.append(f"vs {SHORT[sysname]}: {100*r['delta']:+.2f} "
                        f"[{100*r['ci_low']:+.2f}, "
                        f"{100*r['ci_high']:+.2f}] "
                        f"(frac<=0 {r['frac_resamples_le_0']:.4f})")
        print("\n  ".join(line))
    print(f"-> {OUTPATH}")


if __name__ == "__main__":
    main()
