#!/usr/bin/env python
"""Probe-ladder analysis: macro F1s, paired bootstraps, AP, sanity checks.

Compares the probe systems (xlmr-3l, sat-3l, sat-3l-sm heads) against the
pilot's full systems (SaT-3l-sm, SaT-3l, pilot-aug) on the SAME test sets,
cuts, units and paragraph protocol:

- macro non-paragraph F1 with bootstrap 95% CI (metrics2.macro_bootstrap,
  n=10000, seed 0) per system x variant;
- paired macro deltas (probe vs full system, probe vs probe, probe(c) vs its
  own full model for the sanity gate) - same resampled units inside every
  set, resample-wise macro mean; reuses the pilot's
  analyze_pilot.macro_paired_bootstrap;
- per-set paired bootstrap for the headline ladder comparison on
  nopunct_all_lower;
- AP over non-paragraph candidates for every system (probe probabilities by
  construction; the full systems' candidate-restricted AP is recomputed
  from the pilot per-char probability dumps (SaT) / candidate probabilities
  (pilot-aug) with the same candidate set and gold).

Outputs: results/probes/analysis.json and results/probes/tables.md
fragments are merged into results/probes/PROBES.md by the reporter.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from microsplit import metrics2, probes  # noqa: E402
from microsplit.triggers import candidate_positions, paragraph_end_offsets  # noqa: E402

OUT = ROOT / "results" / "probes"
PILOT = ROOT / "results" / "pilot"
DATA = ROOT / "data" / "v219"
N_BOOT = 10_000
SEED = 0

# pilot analyze script import (macro_paired_bootstrap)
spec = importlib.util.spec_from_file_location(
    "analyze_pilot", PILOT / "analyze_pilot.py")
analyze_pilot = importlib.util.module_from_spec(spec)
sys.modules["analyze_pilot"] = analyze_pilot
spec.loader.exec_module(analyze_pilot)
macro_paired_bootstrap = analyze_pilot.macro_paired_bootstrap

TREEBANKS = analyze_pilot.TREEBANKS
SHORT = {
    "xlmr-3l": "probe(xlmr-3l)", "sat-3l": "probe(SaT-3l)",
    "sat-3l-sm": "probe(SaT-3l-sm)", "sat3l-full": "SaT-3L(0.025)",
    "sat3l-sm-full": "SaT-3L-sm(0.25)", "aug": "pilot-aug",
    "fullref_sat-3l-sm": "SaT-3l-sm head via stride-256 pipeline",
    "xlmr-12l": "probe(xlmr-12l)",
}
PROBE_NAME = {"xlmr-3l": "xlmr-3l", "sat-3l": "sat-3l",
              "sat-3l-sm": "sat-3l-sm"}


def probes_stride() -> int:
    return probes.STRIDE


def arrs(rec, mode):
    return (np.asarray(rec["counts"][mode]["tp"], dtype=np.int64),
            np.asarray(rec["counts"][mode]["fp"], dtype=np.int64),
            np.asarray(rec["counts"][mode]["fn"], dtype=np.int64))


def set_counts(records, variant, mode="nonpara"):
    return [arrs(records[f"{tb}__{variant}"], mode) for tb in TREEBANKS]


def probe_records(enc, variant):
    p = OUT / "eval" / f"{enc}__{variant}.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))["records"]


def fullref_records(variant):
    p = OUT / "eval" / f"fullref_sat-3l-sm__{variant}.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))["records"]


def macro_paired(name_a, recs_a, name_b, recs_b, variant):    r = macro_paired_bootstrap(set_counts(recs_a, variant),
                               set_counts(recs_b, variant),
                               n=N_BOOT, seed=SEED)
    return {"a": name_a, "b": name_b, "variant": variant, **{
        k: v for k, v in r.items() if k not in ("per_set_f1_a",
                                               "per_set_f1_b")}}


def full_ap_for_sat(model: str, variant: str):
    """Candidate-restricted AP of a full SaT system from the pilot char-prob
    dumps: score of candidate p = prob[p-1] (wtpsplit writes the boundary
    logit at the last char of the previous token)."""
    evaluations = json.loads(
        (PILOT / "eval" / f"{model}.json").read_text(encoding="utf-8"))
    aps = {}
    for key, rec in evaluations["records"].items():
        if not key.endswith(f"__{variant}"):
            continue
        tb = rec["treebank"]
        text, gold, para, _ = probes.load_set(DATA, tb, "test", variant,
                                              rec["cut"])
        cand = probes.candidate_positions_subset(text, para)
        arr = np.load(ROOT / rec["probs_file"])[:len(text)]
        prob = arr[np.asarray(cand, dtype=np.int64) - 1].astype(np.float64)
        y = np.asarray([1 if c in gold else 0 for c in cand], dtype=np.int8)
        aps[tb] = probes.average_precision(y, prob)
    return aps


def full_ap_for_aug(variant: str):
    evaluations = json.loads(
        (PILOT / "eval" / "aug.json").read_text(encoding="utf-8"))
    aps = {}
    for key, rec in evaluations["records"].items():
        if not key.endswith(f"__{variant}"):
            continue
        tb = rec["treebank"]
        text, gold, para, _ = probes.load_set(DATA, tb, "test", variant,
                                              rec["cut"])
        cand = np.asarray(
            probes.candidate_positions_subset(text, para), dtype=np.int64)
        scores = dict(zip(rec["cand"], rec["probs"]))
        prob = np.asarray([scores[int(c)] for c in cand], dtype=np.float64)
        y = np.asarray([1 if c in gold else 0 for c in cand], dtype=np.int8)
        aps[tb] = probes.average_precision(y, prob)
    return aps


def main() -> None:
    variants = [v for v in ("nopunct_all_lower", "clean")
                if any((OUT / "eval" / f"{e}__{v}.json").exists()
                       for e in ("xlmr-3l", "sat-3l", "sat-3l-sm",
                                 "xlmr-12l"))
                or (OUT / "eval" / f"fullref_sat-3l-sm__{v}.json").exists()]
    probe_evals = {}
    for enc in ("xlmr-3l", "sat-3l", "sat-3l-sm", "xlmr-12l"):
        for v in ("clean", "nopunct_all_lower"):
            recs = probe_records(enc, v)
            if recs:
                missing = [tb for tb in TREEBANKS
                           if f"{tb}__{v}" not in recs]
                if missing:
                    print(f"WARN {enc}__{v}: missing {missing}; skipped")
                else:
                    probe_evals[(enc, v)] = recs
    fullref_evals = {}
    for v in ("clean", "nopunct_all_lower"):
        recs = fullref_records(v)
        if recs:
            missing = [tb for tb in TREEBANKS if f"{tb}__{v}" not in recs]
            if missing:
                print(f"WARN fullref__{v}: missing {missing}; skipped")
            else:
                fullref_evals[v] = recs

    analysis = {"n_boot": N_BOOT, "seed": SEED,
                "protocol": {"stride": probs_stride(), "block_size":
                             probes.BLOCK_SIZE}}
    macro = {}
    ap_macro = {}
    # ---- probe macro + AP ---------------------------------------------------
    for (enc, v), recs in probe_evals.items():
        for mode in ("nonpara", "standard"):
            r = metrics2.macro_bootstrap(
                set_counts(recs, v, mode), n=N_BOOT, seed=SEED)
            macro.setdefault(enc, {}).setdefault(v, {})[mode] = {
                "macro_f1": r["macro_f1"], "ci_low": r["ci_low"],
                "ci_high": r["ci_high"], "per_set_f1": r["per_set_f1"]}
        ap_macro.setdefault(enc, {})[v] = {
            "per_set": {tb: recs[f"{tb}__{v}"]["ap"] for tb in TREEBANKS}}
        ap_macro[enc][v]["macro_ap"] = float(np.mean(
            [recs[f"{tb}__{v}"]["ap"] for tb in TREEBANKS]))

    # ---- fullref system (sat-3l-sm OWN head through our stride-256 pass) ---
    for v, recs in fullref_evals.items():
        for mode in ("nonpara", "standard"):
            r = metrics2.macro_bootstrap(
                set_counts(recs, v, mode), n=N_BOOT, seed=SEED)
            macro.setdefault("fullref_sat-3l-sm", {}).setdefault(
                v, {})[mode] = {
                "macro_f1": r["macro_f1"], "ci_low": r["ci_low"],
                "ci_high": r["ci_high"], "per_set_f1": r["per_set_f1"]}
        ap_macro.setdefault("fullref_sat-3l-sm", {})[v] = {
            "per_set": {tb: recs[f"{tb}__{v}"]["ap"] for tb in TREEBANKS}}
        ap_macro["fullref_sat-3l-sm"][v]["macro_ap"] = float(np.mean(
            [recs[f"{tb}__{v}"]["ap"] for tb in TREEBANKS]))

    # ---- pilot full systems macro (recomputed here from counts) -----------
    for sys_name, full in (("sat3l-sm-full", "sat-3l-sm"),
                           ("sat3l-full", "sat-3l"), ("aug", "aug")):
        doc = json.loads((PILOT / "eval" / f"{full}.json").read_text("utf-8"))
        for v in variants:
            for mode in ("nonpara", "standard"):
                r = metrics2.macro_bootstrap(
                    set_counts(doc["records"], v, mode), n=N_BOOT, seed=SEED)
                macro.setdefault(sys_name, {}).setdefault(v, {})[mode] = {
                    "macro_f1": r["macro_f1"], "ci_low": r["ci_low"],
                    "ci_high": r["ci_high"],
                    "per_set_f1": r["per_set_f1"]}
    analysis["macro"] = macro
    analysis["ap_macro_probe"] = ap_macro

    # ---- AP of the full systems + aug (candidate-restricted) --------------
    ap_full = {}
    for v in variants:
        ap_full.setdefault("sat-3l-sm", {})[v] = full_ap_for_sat("sat-3l-sm", v)
        ap_full.setdefault("sat-3l", {})[v] = full_ap_for_sat("sat-3l", v)
        ap_full.setdefault("aug", {})[v] = full_ap_for_aug(v)
    analysis["ap_macro_full"] = {
        m: {v: float(np.mean(list(d.values()))) for v, d in vv.items()}
        for m, vv in ap_full.items()}

    # ---- paired macro deltas ------------------------------------------------
    paired = []
    full_recs = {m: json.loads((PILOT / "eval" / f"{m}.json").read_text("utf-8"))
                 ["records"] for m in ("sat-3l-sm", "sat-3l", "aug")}
    ref_sets = [("sat-3l-sm", "sat3l-sm-full", full_recs["sat-3l-sm"]),
                ("sat-3l", "sat3l-full", full_recs["sat-3l"]),
                ("aug", "aug", full_recs["aug"])]
    for (enc, v), recs in probe_evals.items():
        for ref, ref_name, ref_recs in ref_sets:
            paired.append(macro_paired(SHORT.get(enc, enc), recs,
                                       SHORT[ref_name], ref_recs, v))
        if v in fullref_evals:
            paired.append(macro_paired(
                SHORT.get(enc, enc), recs, SHORT["fullref_sat-3l-sm"],
                fullref_evals[v], v))
        for enc_b in ("xlmr-3l", "sat-3l", "sat-3l-sm", "xlmr-12l"):
            if enc_b == enc or (enc_b, v) not in probe_evals:
                continue
            paired.append(macro_paired(SHORT.get(enc, enc), recs,
                                       SHORT[enc_b],
                                       probe_evals[(enc_b, v)], v))
    analysis["paired_macro"] = paired

    # ---- sanity section for encoder (c) -----------------------------------
    # Three decompositions, each an ordered pair (a minus b) with CI:
    # 1. stride effect on the SAME (native) head: fullref (stride 256) vs
    #    the pilot's full sat-3l-sm (stride 64);
    # 2. head effect inside the SAME stride-256 pipeline on the SAME
    #    candidates: probe(sat-3l-sm) vs fullref;
    # 3. net: probe(sat-3l-sm) vs the pilot full model (both combined).
    sanity = {}
    for v in variants:
        parts = {}
        if v in fullref_evals:
            parts["stride_effect_fullref_vs_pilot_full"] = macro_paired(
                "SaT-3l-sm head via stride-256 pipeline",
                fullref_evals[v], "SaT-3L-sm(0.25, stride 64)",
                full_recs["sat-3l-sm"], v)
        if ("sat-3l-sm", v) in probe_evals and v in fullref_evals:
            parts["head_effect_probe_vs_fullref"] = macro_paired(
                "probe(SaT-3l-sm)", probe_evals[("sat-3l-sm", v)],
                "SaT-3l-sm head via stride-256 pipeline",
                fullref_evals[v], v)
        if ("sat-3l-sm", v) in probe_evals:
            parts["probe_vs_pilot_full_net"] = macro_paired(
                "probe(SaT-3l-sm)", probe_evals[("sat-3l-sm", v)],
                "SaT-3L-sm(0.25, stride 64)", full_recs["sat-3l-sm"], v)
        if parts:
            sanity[v] = parts
    analysis["sanity_sat3l_sm_decomposition"] = sanity

    # ---- per-set paired, headline ladder on nopunct_all_lower -------------
    if ("sat-3l", "nopunct_all_lower") in probe_evals and \
            ("xlmr-3l", "nopunct_all_lower") in probe_evals:
        per_set = {}
        for tb in TREEBANKS:
            key = f"{tb}__nopunct_all_lower"
            per_set[tb] = metrics2.paired_bootstrap(
                arrs(probe_evals[("sat-3l", "nopunct_all_lower")][key],
                     "nonpara"),
                arrs(probe_evals[("xlmr-3l", "nopunct_all_lower")][key],
                     "nonpara"),
                n=N_BOOT, seed=SEED)
        analysis["ladder_per_set_paired_sat3l_minus_xlmr3l_nopunct"] = per_set

    (OUT / "analysis.json").write_text(
        json.dumps(analysis, indent=1), encoding="utf-8")
    print(f"analysis -> {OUT / 'analysis.json'}")
    # headline printout for the milestone report
    for (enc, v), recs in sorted(probe_evals.items()):
        m = macro[enc][v]["nonpara"]["macro_f1"] * 100
        print(f"{SHORT.get(enc, enc)} {v}: macro nonpara F1 {m:.2f}")


if __name__ == "__main__":
    main()
