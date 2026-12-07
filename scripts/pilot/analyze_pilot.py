#!/usr/bin/env python
"""Pilot go/no-go analysis: macro F1s, paired bootstraps, go/no-go verdict.

Inputs:  results/pilot/eval/<system>.json (written by eval_pilot.py),
         results/pilot/probs/<sat-system>/<treebank>__<variant>.npy,
         results/pilot/eval/<micro-system>.json cand/probs lists.
Outputs: results/pilot/analysis.json  (all numbers, machine-readable)
         results/pilot/tables.md       (per-set tables + macro tables)
         printed go/no-go verdict.

Statistics (src/microsplit/metrics2.py):
- macro  : per system x variant macro nonpara F1 + bootstrap 95% CI
           (metrics2.macro_bootstrap, n=10000, seed 0);
- paired : macro-level paired bootstrap aug - sat (same resampled units for
           both systems inside every set, resample-wise macro mean; mirrors
           metrics2.paired_bootstrap / macro_bootstrap with n=10000, seed 0);
- per-set paired: metrics2.paired_bootstrap (n=10000, seed 0);
- oracle: per learned system on nopunct_all_lower, nonpara F1 maximized over
  the grid 0.01..0.99 step 0.01 (identical grid for every system; MicroSplit
  keeps its native >= comparison, SaT its native > comparison).

Go/no-go rule (fixed): gap = macro nonpara F1(sat-3l-sm) - macro nonpara
F1(pilot-aug) on nopunct_all_lower. gap <= 5 points -> "niche plausible";
5 < gap <= 15 -> "intermediate"; gap > 15 -> "context-or-knowledge framing".
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from microsplit import metrics2  # noqa: E402
from microsplit.ud_text import segments_to_offsets  # noqa: E402

OUT = ROOT / "results" / "pilot"
DATA = ROOT / "data" / "v219"
SYSTEMS = ["aug", "micro_cnn", "sat-3l-sm", "sat-3l", "trivial"]
VARIANTS = ["clean", "nopunct_all_lower"]
TREEBANKS = [
    "English-EWT", "English-GUM", "English-PUD",
    "French-GSD", "German-GSD", "Hindi-HDTB", "Italian-ISDT",
    "Korean-Kaist", "Polish-PDB", "Russian-PUD", "Russian-SynTagRus",
    "Russian-Taiga", "Spanish-AnCora", "Spanish-GSD", "Spanish-PUD",
    "Turkish-BOUN", "Turkish-IMST",
]
N_BOOT = 10000
SEED = 0
ORACLE_GRID = [round(x, 2) for x in np.arange(0.01, 1.00, 0.01)]


def load_system(name: str) -> dict:
    doc = json.loads((OUT / "eval" / f"{name}.json").read_text(encoding="utf-8"))
    return doc["records"]


def arrs(rec: dict, mode: str):
    return (np.asarray(rec["counts"][mode]["tp"], dtype=np.int64),
            np.asarray(rec["counts"][mode]["fp"], dtype=np.int64),
            np.asarray(rec["counts"][mode]["fn"], dtype=np.int64))


def f1_sample(mtp, mfp, mfn):
    return metrics2._f1_sample(mtp, mfp, mfn)


def macro_paired_bootstrap(sets_a, sets_b, n=N_BOOT, seed=SEED, batch=512):
    """Delta of macro F1 (a-b) with per-set unit resampling shared by a and b.

    Point estimate: mean_a(per-set F1) - mean_b(per-set F1).
    Distribution: for each resample r, per set s draw unit indices idx_{r,s}
    (same for a and b), F1 of resampled counts per system, delta_r =
    mean_s F1_a(r,s) - mean_s F1_b(r,s). CI = percentiles 2.5/97.5.
    """
    K = len(sets_a)
    prep_a = [(np.asarray(c[0], np.int64), np.asarray(c[1], np.int64),
               np.asarray(c[2], np.int64)) for c in sets_a]
    prep_b = [(np.asarray(c[0], np.int64), np.asarray(c[1], np.int64),
               np.asarray(c[2], np.int64)) for c in sets_b]
    for s in range(K):
        if len(prep_a[s][0]) != len(prep_b[s][0]):
            raise ValueError(f"set {s}: unit count differs between systems")
    per_a = [metrics2.f1_from_counts(*c) for c in prep_a]
    per_b = [metrics2.f1_from_counts(*c) for c in prep_b]
    point = float(np.mean(per_a) - np.mean(per_b))
    rng = np.random.default_rng(seed)
    delta = np.empty(n, dtype=np.float64)
    done = 0
    while done < n:
        k = min(batch, n - done)
        va = np.empty((k, K), dtype=np.float64)
        vb = np.empty((k, K), dtype=np.float64)
        for s in range(K):
            n_units = prep_a[s][0].size
            idx = rng.integers(0, n_units, size=(k, n_units))
            va[:, s] = f1_sample(*[prep_a[s][j][idx].sum(axis=1)
                                   for j in range(3)])
            vb[:, s] = f1_sample(*[prep_b[s][j][idx].sum(axis=1)
                                   for j in range(3)])
        delta[done:done + k] = va.mean(axis=1) - vb.mean(axis=1)
        done += k
    lo, hi = np.percentile(delta, [2.5, 97.5])
    return {"delta": point, "ci_low": float(lo), "ci_high": float(hi),
            "frac_resamples_le_0": float(np.mean(delta <= 0.0)),
            "n_resamples": n, "seed": seed,
            "per_set_f1_a": per_a, "per_set_f1_b": per_b}


def set_counts(records: dict, system: str, variant: str, mode: str):
    """Ordered list of (tp,fp,fn) per treebank for one system/variant/mode."""
    out = []
    for tb in TREEBANKS:
        rec = records[f"{tb}__{variant}"]
        out.append(arrs(rec, mode))
    return out


def oracle_counts(rec: dict, text: str, gold, para, units):
    """Nonpara F1 per threshold on the sweep grid for one set record.

    Returns dict threshold->F1; computed with each system's own probability
    convention: MicroSplit keeps its native >= comparison on candidate
    offsets; SaT uses its native > on per-char probs (boundary conventions
    reproduced through wtpsplit's indices_to_sentences + segments_to_offsets;
    split()'s newline-splitting step is omitted because it only adds
    paragraph-end offsets, which the nonpara metric removes anyway)."""
    f1s = {}
    if "cand" in rec:                      # MicroSplit systems
        cand = np.asarray(rec["cand"], dtype=np.int64)
        probs = np.asarray(rec["probs"], dtype=np.float64)
        for thr in ORACLE_GRID:
            pred = {int(c) for c, q in zip(cand, probs) if q >= thr}
            tp, fp, fn = metrics2.counts_per_unit(
                pred, gold, para, units, mode=metrics2.NONPARA)
            f1s[thr] = metrics2.f1_from_counts(tp, fp, fn)
    else:                                   # SaT systems
        from wtpsplit.utils import indices_to_sentences
        arr = np.load(ROOT / rec["probs_file"])
        assert len(arr) == rec["chars"], (rec["chars"], len(arr))
        for thr in ORACLE_GRID:
            sents = indices_to_sentences(text, np.where(arr > thr)[0])
            pred = segments_to_offsets(text, sents)
            tp, fp, fn = metrics2.counts_per_unit(
                pred, gold, para, units, mode=metrics2.NONPARA)
            f1s[thr] = metrics2.f1_from_counts(tp, fp, fn)
    return f1s


def load_units_gold(tb: str, variant: str, cuts: dict):
    rec = cuts[f"{tb}__{variant}"]
    cut = rec["cut"]
    d = DATA / tb / "test" / variant
    text = (d / "text.txt").read_text(encoding="utf-8")
    gold = set(json.loads((d / "gold.json").read_text(encoding="utf-8")))
    para = set(json.loads((d / "para.json").read_text(encoding="utf-8")))
    units = json.loads((DATA / tb / "test" / "meta.json").read_text(
        encoding="utf-8"))["units"][variant]
    if cut is not None:
        text = text[:cut]
        gold = {g for g in gold if g < cut}
        para = {p for p in para if p < cut}
        units = [u for u in units if u[1] <= cut]
        units += [[u[0], cut] for u in units if u[0] < cut < u[1]]
        units.sort()
    return text, gold, para, units


def main() -> None:
    cuts = json.loads((OUT / "test_cuts.json").read_text(encoding="utf-8"))
    recs = {s: load_system(s) for s in SYSTEMS}
    for s in SYSTEMS:
        missing = [k for k in cuts if k not in recs[s]]
        assert not missing, f"{s}: missing sets {missing}"

    analysis: dict = {"n_boot": N_BOOT, "seed": SEED,
                      "oracle_grid": ORACLE_GRID}

    # ---- macro table per system per variant --------------------------------
    macro = {}
    for s in SYSTEMS:
        macro[s] = {}
        for v in VARIANTS:
            per = {}
            for mode in ("nonpara", "standard"):
                sets_counts = set_counts(recs[s], s, v, mode)
                r = metrics2.macro_bootstrap(sets_counts, n=N_BOOT, seed=SEED)
                per[mode] = {"macro_f1": r["macro_f1"],
                             "ci_low": r["ci_low"], "ci_high": r["ci_high"],
                             "per_set_f1": r["per_set_f1"]}
            wall = sum(recs[s][f"{tb}__{v}"]["wall_s"] for tb in TREEBANKS)
            chars = sum(recs[s][f"{tb}__{v}"]["chars"] for tb in TREEBANKS)
            per["wall_s_total"] = wall
            per["chars_total"] = chars
            macro[s][v] = per
    analysis["macro"] = macro

    # ---- paired macro differences (aug minus sat) --------------------------
    paired = {}
    for ref in ("sat-3l-sm", "sat-3l"):
        paired[f"aug_minus_{ref}"] = {}
        paired[f"gap_{ref}_minus_aug"] = {}
    for ref in ("sat-3l-sm", "sat-3l"):
        for v in VARIANTS:
            r = macro_paired_bootstrap(
                set_counts(recs["aug"], "aug", v, "nonpara"),
                set_counts(recs[ref], ref, v, "nonpara"))
            paired[f"aug_minus_{ref}"][v] = r
        # gap = sat minus aug (go/no-go direction) on both variants
        for v in VARIANTS:
            r = macro_paired_bootstrap(
                set_counts(recs[ref], ref, v, "nonpara"),
                set_counts(recs["aug"], "aug", v, "nonpara"))
            paired[f"gap_{ref}_minus_aug"][v] = r
    analysis["paired"] = paired

    # ---- per-set paired bootstrap aug vs sat on nopunct_all_lower ----------
    per_set_paired = {}
    for ref in ("sat-3l-sm", "sat-3l"):
        per_set_paired[f"aug_minus_{ref}"] = {}
        for tb in TREEBANKS:
            key = f"{tb}__nopunct_all_lower"
            per_set_paired[f"aug_minus_{ref}"][tb] = metrics2.paired_bootstrap(
                arrs(recs["aug"][key], "nonpara"),
                arrs(recs[ref][key], "nonpara"), n=N_BOOT, seed=SEED)
    analysis["per_set_paired"] = per_set_paired

    # ---- oracle-threshold sweep (diagnostic, nopunct_all_lower) ------------
    USED_THRESHOLD = {"aug": 0.5, "micro_cnn": 0.45,
                       "sat-3l-sm": 0.25, "sat-3l": 0.025}
    oracle = {}
    for s in ("aug", "micro_cnn", "sat-3l-sm", "sat-3l"):
        per_set = {}
        for tb in TREEBANKS:
            v = "nopunct_all_lower"
            text, gold, para, units = load_units_gold(tb, v, cuts)
            f1s = oracle_counts(recs[s][f"{tb}__{v}"], text, gold, para, units)
            best_thr = max(f1s, key=lambda t: (f1s[t], -t))
            # used-threshold nonpara F1 straight from the eval record
            # (identical to a sweep value at that threshold: same predictions,
            # same counts; kept separately because 0.025 is not on the grid)
            used = recs[s][f"{tb}__{v}"]["counts"]["nonpara"]["f1"]
            per_set[tb] = {"oracle_f1": f1s[best_thr],
                           "oracle_threshold": best_thr,
                           "used_threshold": USED_THRESHOLD[s],
                           "f1_at_used_threshold": used}
        oracle[s] = {"per_set": per_set,
                     "macro_oracle_f1": float(np.mean(
                         [d["oracle_f1"] for d in per_set.values()])),
                     "macro_f1_at_used_threshold": float(np.mean(
                         [d["f1_at_used_threshold"] for d in per_set.values()]))}
    analysis["oracle"] = oracle

    (OUT / "analysis.json").write_text(
        json.dumps(analysis, indent=1), encoding="utf-8")

    # ---- go/no-go verdict ---------------------------------------------------
    g_sm = paired["gap_sat-3l-sm_minus_aug"]["nopunct_all_lower"]
    g_3l = paired["gap_sat-3l_minus_aug"]["nopunct_all_lower"]
    gap_pts = g_sm["delta"] * 100

    def verdict(gap_points: float) -> str:
        if gap_points <= 5:
            return "niche plausible"
        if gap_points <= 15:
            return "intermediate"
        return "context-or-knowledge framing"

    v_sm, v_3l = verdict(gap_pts), verdict(g_3l["delta"] * 100)
    analysis["go_no_go"] = {
        "rule": ("gap = macro nonpara F1(sat-3l-sm) - macro nonpara "
                 "F1(pilot-aug) on nopunct_all_lower; points = 100*gap; "
                 "<=5 niche plausible, (5,15] intermediate, >15 "
                 "context-or-knowledge framing"),
        "gap_points_vs_sat-3l-sm": gap_pts,
        "ci_low_points_vs_sat-3l-sm": g_sm["ci_low"] * 100,
        "ci_high_points_vs_sat-3l-sm": g_sm["ci_high"] * 100,
        "verdict_vs_sat-3l-sm": v_sm,
        "gap_points_vs_sat-3l": g_3l["delta"] * 100,
        "ci_low_points_vs_sat-3l": g_3l["ci_low"] * 100,
        "ci_high_points_vs_sat-3l": g_3l["ci_high"] * 100,
        "verdict_vs_sat-3l": v_3l,
    }
    (OUT / "analysis.json").write_text(
        json.dumps(analysis, indent=1), encoding="utf-8")

    # ---- markdown tables -----------------------------------------------------
    render_tables(analysis, recs)

    print(f"GAP vs sat-3l-sm (nopunct_all_lower, nonpara): "
          f"{gap_pts:.2f} pts, CI [{g_sm['ci_low']*100:.2f}, "
          f"{g_sm['ci_high']*100:.2f}] -> {v_sm}")
    print(f"GAP vs sat-3l    (nopunct_all_lower, nonpara): "
          f"{g_3l['delta']*100:.2f} pts, CI [{g_3l['ci_low']*100:.2f}, "
          f"{g_3l['ci_high']*100:.2f}] -> {v_3l}")
    print("analysis ->", OUT / "analysis.json")


SHORT = {"aug": "pilot-aug", "micro_cnn": "micro_cnn(0.45)",
         "sat-3l-sm": "SaT-3L-sm(0.25)", "sat-3l": "SaT-3L(0.025)",
         "trivial": "para-only"}


def render_tables(an: dict, recs: dict) -> None:
    lines: list[str] = []
    md = lines.append

    def f1(x: float) -> str:
        return f"{100 * x:.2f}"

    for v in VARIANTS:
        md(f"## Per-set results - {v}\n")
        md("| Treebank | " + " | ".join(
            SHORT[s] for s in SYSTEMS) + " |")
        md("|---|" + "---|" * len(SYSTEMS))
        for tb in TREEBANKS:
            row = [tb]
            for s in SYSTEMS:
                row.append(f1(recs[s][f"{tb}__{v}"]["counts"]["nonpara"]["f1"]))
            md("| " + " | ".join(row) + " |")
        md("")
        md("Standard F1 (paragraph ends counted, added for free):\n")
        md("| Treebank | " + " | ".join(
            SHORT[s] for s in SYSTEMS) + " |")
        md("|---|" + "---|" * len(SYSTEMS))
        for tb in TREEBANKS:
            row = [tb]
            for s in SYSTEMS:
                row.append(f1(
                    recs[s][f"{tb}__{v}"]["counts"]["standard"]["f1"]))
            md("| " + " | ".join(row) + " |")
        md("")

    md("## Macro non-paragraph F1 (bootstrap 95% CI, n=10000, seed 0)\n")
    md("| System | clean | nopunct_all_lower |")
    md("|---|---|---|")
    for s in SYSTEMS:
        cells = []
        for v in VARIANTS:
            m = an["macro"][s][v]["nonpara"]
            cells.append(f"{f1(m['macro_f1'])} "
                         f"[{f1(m['ci_low'])}, {f1(m['ci_high'])}]")
        md(f"| {SHORT[s]} | " + " | ".join(cells) + " |")
    md("")
    md("## Macro standard F1 (secondary)\n")
    md("| System | clean | nopunct_all_lower |")
    md("|---|---|---|")
    for s in SYSTEMS:
        cells = []
        for v in VARIANTS:
            m = an["macro"][s][v]["standard"]
            cells.append(f"{f1(m['macro_f1'])} "
                         f"[{f1(m['ci_low'])}, {f1(m['ci_high'])}]")
        md(f"| {SHORT[s]} | " + " | ".join(cells) + " |")
    md("")

    md("## Paired macro differences, pilot-aug minus SaT "
       "(non-paragraph F1)\n")
    md("| Variant | vs | delta pts [95% CI] | frac resamples <= 0 |")
    md("|---|---|---|---|")
    for ref in ("sat-3l-sm", "sat-3l"):
        for v in VARIANTS:
            r = an["paired"][f"aug_minus_{ref}"][v]
            md(f"| {v} | {SHORT[ref]} | {r['delta'] * 100:+.2f} "
               f"[{r['ci_low'] * 100:+.2f}, {r['ci_high'] * 100:+.2f}] | "
               f"{r['frac_resamples_le_0']:.4f} |")
    md("")
    md("## Go/no-go gaps (SaT minus pilot-aug, nopunct_all_lower)\n")
    md("| vs | gap pts [95% CI] | verdict |")
    md("|---|---|---|")
    for ref in ("sat-3l-sm", "sat-3l"):
        gpts = an["go_no_go"][f"gap_points_vs_{ref}"]
        lo = an["go_no_go"][f"ci_low_points_vs_{ref}"]
        hi = an["go_no_go"][f"ci_high_points_vs_{ref}"]
        verd = an["go_no_go"][f"verdict_vs_{ref}"]
        md(f"| {SHORT[ref]} | {gpts:.2f} [{lo:.2f}, {hi:.2f}] | {verd} |")
    md("")

    md("## Oracle-threshold non-paragraph F1 on nopunct_all_lower "
       "(diagnostic, grid 0.01-0.99)\n")
    md("| Treebank | aug oracle (thr) | micro_cnn oracle (thr) | "
       "sat-3l-sm oracle (thr) | sat-3l oracle (thr) |")
    md("|---|---|---|---|---|")
    for tb in TREEBANKS:
        row = [tb]
        for s in ("aug", "micro_cnn", "sat-3l-sm", "sat-3l"):
            d = an["oracle"][s]["per_set"][tb]
            row.append(f"{f1(d['oracle_f1'])} ({d['oracle_threshold']})")
        md("| " + " | ".join(row) + " |")
    md("")
    md("| System | macro F1 at used threshold | macro ORACLE F1 |")
    md("|---|---|---|")
    for s in ("aug", "micro_cnn", "sat-3l-sm", "sat-3l"):
        d = an["oracle"][s]
        md(f"| {SHORT[s]} | {f1(d['macro_f1_at_used_threshold'])} | "
           f"{f1(d['macro_oracle_f1'])} |")
    md("")
    md("## Wall time per system (one pass over all kept test text, seconds)\n")
    md("| System | clean | nopunct_all_lower |")
    md("|---|---|---|")
    for s in SYSTEMS:
        cells = [f"{an['macro'][s][v]['wall_s_total']:.1f}" for v in VARIANTS]
        md(f"| {SHORT[s]} | " + " | ".join(cells) + " |")
    md("")

    (OUT / "tables.md").write_text("\n".join(lines), encoding="utf-8")
    print("tables ->", OUT / "tables.md")


if __name__ == "__main__":
    main()
