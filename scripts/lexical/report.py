#!/usr/bin/env python
"""Render results/lexical/LEXICAL.md from the JSON outputs.

Reads results/lexical/{results,ablation,learning_curve,pilot_paired,
residual_symbols}.json plus the pilot's analysis.json/eval JSONs
(read-only) and computes every macro F1 + bootstrap CI from the stored
per-unit counts. Also writes results/lexical/macro.json.

Usage: .venv/bin/python scripts/lexical/report.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from microsplit import metrics2  # noqa: E402

from common import (ALL_SETS, BOOT_SEED, CONDITIONS, N_BOOT,  # noqa: E402
                    ONE_FEATURES, OUT, PUD_ALL10,
                    TREEBANKS)
import common  # noqa: E402

MODEL_COLS = [("suf1", "suf1"), ("suf2", "suf2"), ("suf3", "suf3"),
              ("word", "word"), ("next", "next"), ("lex_lr", "lex-LR"),
              ("lex_lr_multi", "lex-LR-multi")]
PILOT_SYS = [("aug", "pilot-aug"), ("sat-3l-sm", "SaT-3L-sm"),
             ("sat-3l", "SaT-3L")]
PILOT_VARIANTS = ("clean", "nopunct_all_lower")
CURVE_FRACTIONS = ["0.0625", "0.125", "0.25", "0.5", "1.0"]


def arrs(counts) -> tuple:
    return (np.asarray(counts["tp"], np.int64),
            np.asarray(counts["fp"], np.int64),
            np.asarray(counts["fn"], np.int64))


def f1_100(x: float) -> str:
    return f"{100 * x:.2f}"


def pct(r: dict) -> str:
    return f"{f1_100(r['macro_f1'])} [{f1_100(r['ci_low'])}, " \
           f"{f1_100(r['ci_high'])}]"


def main() -> None:
    results = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    abl = (json.loads((OUT / "ablation.json").read_text(encoding="utf-8"))
           if (OUT / "ablation.json").exists() else None)
    lc_doc = (json.loads((OUT / "learning_curve.json").read_text(
        encoding="utf-8")) if (OUT / "learning_curve.json").exists()
        else None)
    pp = (json.loads((OUT / "pilot_paired.json").read_text(encoding="utf-8"))
          if (OUT / "pilot_paired.json").exists() else None)
    rs = (json.loads((OUT / "residual_symbols.json").read_text(
        encoding="utf-8")) if (OUT / "residual_symbols.json").exists()
        else None)
    pilot_root = common.ROOT / "results" / "pilot"
    pa = json.loads((pilot_root / "analysis.json").read_text(
        encoding="utf-8"))
    pilot_eval = {s: json.loads((pilot_root / "eval" / f"{s}.json")
                                .read_text(encoding="utf-8"))["records"]
                  for s, _ in PILOT_SYS}

    recs = results["records"]
    # macro F1s + CIs from stored counts
    mac: dict = {}
    for cond in CONDITIONS:
        for m, _ in MODEL_COLS:
            sets_counts = []
            for tb in TREEBANKS:
                r = recs.get(f"{tb}__{cond}__{m}")
                if r is None:
                    sets_counts = None
                    break
                sets_counts.append(arrs(r["test"]["counts"]))
            if sets_counts is None:
                continue
            r = metrics2.macro_bootstrap(sets_counts, n=N_BOOT,
                                         seed=BOOT_SEED)
            mac[f"{m}__{cond}"] = r
    (OUT / "macro.json").write_text(json.dumps(mac, indent=1),
                                    encoding="utf-8")

    L: list = []
    w = L.append

    w("# Cheap LOCAL LEXICAL baselines for sentence-boundary detection")
    w("")
    w("Strongest cheap local lexical baselines on the v219 data "
      "(UD 2.19, para layout): one-feature lookups (the advisor's "
      "one-feature probe, replicated as specified) and a hashed "
      "logistic regression over word-local features (lex-LR), on "
      "clean and corrupted text, compared with the pilot systems.")
    w("")
    w("All commands ran from `sat-cascade/` under `nice -n 5` with "
      "2-thread caps (`OMP_NUM_THREADS=2`, ...) while other training "
      "jobs used the machine. Every number below comes from the runs "
      "in \"Commands and logs\"; scripts, JSON and logs are in "
      "`results/lexical/`.")
    w("")

    w("## Protocol")
    w("")
    w("- Wide-C grid note: the first lex-LR pass tuned C over "
      "{0.1, 1, 10} and C=10 won every dev split (grid boundary); the "
      "final lex-LR models were REFIT with the wide grid "
      "C in {10, 30, 100, 300, 1000} (the C=10 point - and, whenever it "
      "won, the whole test record - reused from the identical, "
      "deterministic earlier fit; the earlier run is archived as "
      "`lex_lr_cgrid10`). The table \"Selected C and the effect of "
      "widening the grid\" reports per set the winner + the dev/test "
      "change vs C=10. All downstream tables (ablation, learning "
      "curve, pilot comparison) use the wide-grid winners.")
    w("- Candidates: `microsplit.triggers.candidate_positions(text)` "
      "minus the variant's `para.json` paragraph ends (para layout); "
      "labels: candidate in (`gold.json` - `para.json`). Scoring: "
      "non-paragraph F1 via `microsplit.metrics2.counts_per_unit`"
      "(mode=\"nonpara\") over the meta.json bootstrap units; 95% CI "
      "= unit bootstrap n=10000 seed 0; AP = "
      "`sklearn.metrics.average_precision_score` over the same "
      "candidates+labels (threshold-free).")
    w("- One-feature lookups: features = last 1/2/3 chars of the "
      "previous word (`suf1-3`), the previous word (`word`), the next "
      "word (`next`). Score = (pos[f] + prior) / (tot[f] + 1), "
      "prior = train-split positive rate (merged same-language train "
      "splits for the PUD sets); unseen values score exactly the "
      "prior. Previous word = chars from the last whitespace before "
      "the candidate to the candidate; next word = the non-space run "
      "after the whitespace run starting at the candidate; for a "
      "candidate sited after punctuation in clean text these include "
      "the glued punctuation (in `world.\" Next` the candidate at the "
      "quote has prev word `word.`, next word `\"`; the candidate at "
      "the space has prev word `world.\"`, next word `Next`).")
    w("- lex-LR: sklearn HashingVectorizer (n_features=2**22, "
      "alternate_sign=False, lowercase=False, token_pattern=\"\\S+\", "
      "norm=\"l2\") over 15 prefix-tagged tokens: prev-word suffixes "
      "1-4, prev word, prev word's last-char class (L/N/P/O or NONE), "
      "word bigram left (w-2, w-1), next word, next-word prefixes 1-3, "
      "next word's first-char class and case pattern "
      "(Cap/ALLCAPS/lower/MIXED/NONCASED/EMPTY), word bigram right "
      "(w+1, w+2), and the char immediately after the candidate; "
      "missing context words are empty strings with explicit start/"
      "end bigram markers. LogisticRegression(liblinear, natural "
      "class ratio, no reweighting, deterministic), C tuned on dev "
      "over {0.1, 1, 10} jointly with the dev threshold.")
    w("- Training: monolingual, one model per treebank per condition "
      "on its own train split; train and test in the same condition. "
      "Test-only PUD sets train on the same-language treebanks: "
      "English-PUD <- EWT+GUM, Russian-PUD <- SynTagRus, "
      "Spanish-PUD <- AnCora+GSD (the Russian-PUD model and threshold "
      "are therefore identical to SynTagRus's; recorded "
      "`model_reused_from`). A single multilingual lex-LR per "
      "condition (all 14 train treebanks) is the secondary row "
      "`lex-LR-multi`.")
    w("- Thresholds tuned per set on that set's dev split (nonpara "
      "F1, grid 0.01-0.99 step 0.01, ties to the smaller threshold, "
      "predictions = score >= threshold); PUD sets use the pooled "
      "same-language dev. The multilingual row's C is tuned per "
      "condition by macro dev F1 over the 14 dev sets "
      "(per-set dev-tuned thresholds); each of its test sets then "
      "uses its own dev-tuned threshold (PUD sets: pooled "
      "same-language dev).")
    w("")

    w("## Commands and logs")
    w("")
    w("```bash")
    w("# featurization (hashed matrices + one-feature counts; "
      "resumable)")
    w("nice -n 5 .venv/bin/python scripts/lexical/featurize.py --all")
    w("# side features for the ablation")
    w("nice -n 5 .venv/bin/python scripts/lexical/featurize.py --all "
      "--condition nopunct_all_lower --side left")
    w("nice -n 5 .venv/bin/python scripts/lexical/featurize.py --all "
      "--condition nopunct_all_lower --side right")
    w("# models")
    w("nice -n 5 .venv/bin/python scripts/lexical/run_lexical.py "
      "--part onefeat")
    w("nice -n 5 .venv/bin/python scripts/lexical/run_lexical.py "
      "--part lexlr       # one run per --condition")
    w("nice -n 5 .venv/bin/python scripts/lexical/run_lexical.py "
      "--part multi")
    w("# ablation + learning curve + residual symbols + pilot "
      "comparison")
    w("nice -n 5 .venv/bin/python scripts/lexical/ablation.py "
      "--side left")
    w("nice -n 5 .venv/bin/python scripts/lexical/ablation.py "
      "--side right")
    w("nice -n 5 .venv/bin/python scripts/lexical/learning_curve.py")
    w("nice -n 5 .venv/bin/python scripts/lexical/residual_symbols.py")
    w("nice -n 5 .venv/bin/python scripts/lexical/pilot_compare.py")
    w(".venv/bin/python scripts/lexical/report.py")
    w(".venv/bin/python -m pytest tests/test_lexical.py   # 18 passed")
    w("```")
    w("")
    w("Logs in `results/lexical/*.log`: `featurize.log` (135 cases, "
      "para.json equality asserted per case, hashed-nnz slack "
      "assert), `featurize_left.log`, `featurize_right.log`, "
      "`run_onefeat.log`, `run_lexlr*__<cond>.log`, `run_multi*.log`, "
      "`ablation_*.log`, `learning_curve.log`, "
      "`residual_symbols.log`, `pilot_compare.log`.")
    w("")

    # ---- per-condition per-set tables ----
    for cond in CONDITIONS:
        w(f"## Per-set results - {cond}")
        w("")
        w("Non-paragraph F1 at the dev-tuned threshold, 95% bootstrap "
          "CI (metrics2 units).")
        w("")
        w("| Set | " + " | ".join(lbl for _, lbl in MODEL_COLS) + " |")
        w("|---" * (len(MODEL_COLS) + 1) + "|")
        for tb in TREEBANKS:
            cells = [tb]
            for m, _ in MODEL_COLS:
                r = recs.get(f"{tb}__{cond}__{m}")
                cells.append("--" if r is None else
                             f"{f1_100(r['test']['f1'])} "
                             f"[{f1_100(r['test']['ci_low'])}, "
                             f"{f1_100(r['test']['ci_high'])}]")
            w("| " + " | ".join(cells) + " |")
        w("")
        for stat, title, fmt in [
                ("ap", "Average precision (threshold-free)", "{:.3f}"),
                ("precision", "Precision", "{:.3f}"),
                ("recall", "Recall", "{:.3f}"),
                ("threshold", "Dev-tuned threshold", "{:.2f}")]:
            w(f"### {cond} - {title}")
            w("")
            w("| Set | " + " | ".join(lbl for _, lbl in MODEL_COLS)
              + " |")
            w("|---" * (len(MODEL_COLS) + 1) + "|")
            for tb in TREEBANKS:
                cells = [tb]
                for m, _ in MODEL_COLS:
                    r = recs.get(f"{tb}__{cond}__{m}")
                    cells.append("--" if r is None
                                 else fmt.format(r["test"][stat]))
                w("| " + " | ".join(cells) + " |")
            w("")

    # ---- macro ----
    w("## Macro over the 17 test sets (non-paragraph F1, bootstrap "
      "95% CI, n=10000, seed 0)")
    w("")
    w("| Model | " + " | ".join(CONDITIONS) + " |")
    w("|---|---|---|---|")
    for m, lbl in MODEL_COLS:
        cells = [lbl]
        for cond in CONDITIONS:
            r = mac.get(f"{m}__{cond}")
            cells.append(pct(r) if r else "--")
        w("| " + " | ".join(cells) + " |")
    w("")

    # ---- selected C per set (wide-grid evidence) ----
    w("## Selected C per set and the effect of widening the C grid")
    w("")
    w("lex-LR C selected on dev over {10, 30, 100, 300, 1000} (the "
      "previous run tuned {0.1, 1, 10} and hit its top edge every "
      "time). Schema: chosen C, dev F1 change vs C=10, test F1 "
      "change vs C=10 (points; C=10 cell values are the seeded fits, "
      "so the C=10 row of the change is 0 by construction; test F1 at "
      "the chosen C - at C=10 = expected drift from re-selection).")
    w("")
    for cond in CONDITIONS:
        w(f"### {cond}")
        w("")
        w("| Set | chosen C | dev F1 | dev F1@C=10 | ddev | test F1 | "
          "test F1@C=10 | dtest |")
        w("|---|---|---|---|---|---|---|---|")
        for tb in ALL_SETS:
            r = recs.get(f"{tb}__{cond}__lex_lr")
            if r is None or r["model"] != "lex_lr":
                continue
            wide = r.get("wideC") or {}
            inherited = False
            if not wide and r.get("model_reused_from"):
                # PUD transfer: the source scan selected this C
                for tb2 in ALL_SETS:
                    r2 = recs.get(f"{tb2}__{cond}__lex_lr")
                    if r2 is None:
                        continue
                    if (r2["train_source"] == r["train_source"]
                            and r2.get("wideC")):
                        wide = r2["wideC"]
                        inherited = True
                        break
            if not wide:
                continue
            dev_f1 = r["dev_f1_at_thr"]
            c10_dev = wide.get("c10_dev_f1")
            c10_test = wide.get("c10_test_f1")
            if c10_dev is None:
                # the source scan had no C=10 seed (e.g. the tr-PUD
                # transfer fits its own grid incl. C=10): deltas vs
                # the scan's own C=10 point
                c10_dev = wide["dev_f1_by_C"].get("10")
                c10_test = None
            star = "*" if inherited else ""
            row = ([f"{tb}{star}", f"{wide['chosen_C']:g}",
                    f"{100 * dev_f1:.2f}"]
                   + ([f"{100 * c10_dev:.2f}"]
                      if c10_dev is not None else ["--"]))
            if c10_dev is not None:
                row.append(f"{100 * (dev_f1 - c10_dev):+.2f}")
            else:
                row.append("--")
            row.append(f"{f1_100(r['test']['f1'])}")
            row.append(f"{f1_100(c10_test)}" if c10_test is not None
                       else "--")
            if c10_test is not None:
                row.append(f"{100 * (r['test']['f1'] - c10_test):+.2f}")
            else:
                row.append("--")
            w("| " + " | ".join(row) + " |")
        w("")
        w("(* = PUD transfer set; the scan information comes from "
          "its same-language source treebank (identical training data, "
          "dev tuning and chosen C). '--' where the scan had no "
          "C=10 seed and no C=10 test reference: for those sets the "
          "C=10 fit was fresh inside the wide scan, so the change-vs-"
          "C10 test columns are undefined.)")
        w("")

    # ---- 10-language PUD table ----
    w("## The 10-language PUD table (parallel test-only PUD sets)")
    w("")
    w("Test-only PUD sets scored with the same-language transferred "
      "models (en <- EWT+GUM, ru <- SynTagRus, es <- AnCora+GSD, "
      "de <- GSD, fr <- GSD, it <- ISDT, pl <- PDB, ko <- Kaist, "
      "hi <- HDTB, tr <- IMST+BOUN; the PUD row reuses the source "
      "model/threshold; Polish-PUD and Korean-PUD have sentence "
      "bootstrap units). Rows: the PUD test sets; models: one-feature "
      "lookups + lex-LR (wide-C). F1 [95% CI] at the source-tuned "
      "threshold; AP in the follow-up table.")
    w("")
    for cond in ("clean", "nopunct_all_lower"):
        w(f"### {cond} - non-paragraph F1 [95% CI]")
        w("")
        w("| PUD set | " + " | ".join(
            lbl for _, lbl in MODEL_COLS if lbl != "lex-LR-multi") + " |")
        w("|---" * 6 + "|")
        for tb in PUD_ALL10:
            cells = [tb]
            for m, lbl in MODEL_COLS:
                if lbl == "lex-LR-multi":
                    continue
                r = recs.get(f"{tb}__{cond}__{m}")
                cells.append("--" if r is None else
                             f"{f1_100(r['test']['f1'])} "
                             f"[{f1_100(r['test']['ci_low'])}, "
                             f"{f1_100(r['test']['ci_high'])}]")
            w("| " + " | ".join(cells) + " |")
        w("")
        w(f"### {cond} - average precision")
        w("")
        w("| PUD set | " + " | ".join(
            lbl for _, lbl in MODEL_COLS if lbl != "lex-LR-multi") + " |")
        w("|---" * 6 + "|")
        for tb in PUD_ALL10:
            cells = [tb]
            for m, lbl in MODEL_COLS:
                if lbl == "lex-LR-multi":
                    continue
                r = recs.get(f"{tb}__{cond}__{m}")
                cells.append("--" if r is None
                             else f"{r['test']['ap']:.3f}")
            w("| " + " | ".join(cells) + " |")
        w("")

    # ---- pilot comparison ----
    if pp is not None:
        w("## Comparison with the pilot systems")
        w("")
        w("Pilot numbers: `results/pilot/analysis.json` (macro "
          "nonpara F1 over the same 17 test sets; the pilot truncated "
          "Hindi-HDTB, Polish-PDB, Russian-SynTagRus and "
          "Spanish-AnCora texts to ~150k chars, see "
          "`results/pilot/test_cuts.json`). Columns \"pilot texts\": "
          "lex-LR re-scored on the pilot's exact texts (truncation "
          "included, thresholds unchanged, same units - assert-"
          "checked), so the macro deltas against the pilot systems "
          "are PAIRED bootstraps. \"own texts\" = lex-LR on the full "
          "test texts (unpaired against the pilot rows).")
        w("")
        w("| Model | clean | nopunct_all_lower |")
        w("|---|---|---|")
        cells = [pct(mac["lex_lr__clean"])]
        cells.append(pct(mac["lex_lr__nopunct_all_lower"]))
        w("| lex-LR own texts | " + " | ".join(cells) + " |")
        cells = []
        for var in PILOT_VARIANTS:
            ml = pp["macro_lex_lr_pilot_texts"][var]
            cells.append(f"{f1_100(ml['macro_f1'])} "
                         f"[{f1_100(ml['ci_low'])}, "
                         f"{f1_100(ml['ci_high'])}]")
        w("| lex-LR pilot texts | " + " | ".join(cells) + " |")
        for s, lbl in PILOT_SYS:
            cells = []
            for var in PILOT_VARIANTS:
                a = pa["macro"][s][var]["nonpara"]
                cells.append(f"{f1_100(a['macro_f1'])} "
                             f"[{f1_100(a['ci_low'])}, "
                             f"{f1_100(a['ci_high'])}]")
            w(f"| {lbl} (pilot texts) | " + " | ".join(cells) + " |")
        w("")
        w("Paired macro difference lex-LR(pilot texts) minus system "
          "(nonpara F1 points; resample-wise macro; n=10000, seed 0):")
        w("")
        w("| Variant | vs | delta pts [95% CI] | frac resamples <= 0 |")
        w("|---|---|---|---|")
        for var in PILOT_VARIANTS:
            for s, lbl in PILOT_SYS:
                pr = pp["macro_paired"][var][s]
                w(f"| {var} | {lbl} | {100 * pr['delta']:+.2f} "
                  f"[{100 * pr['ci_low']:+.2f}, "
                  f"{100 * pr['ci_high']:+.2f}] | "
                  f"{pr['frac_resamples_le_0']:.4f} |")
        w("")
        w("Per-set nonpara F1 on the pilot texts. Bold lex-LR values "
          "= the truncated sets (re-scored on exactly the pilot's "
          "truncated text, PAIRED); all other rows use the full text "
          "both here and in the pilot run. Paired delta column: "
          "lex-LR(pilot text) minus SaT-3L-sm.")
        w("")
        for var in PILOT_VARIANTS:
            w(f"### {var} - per set")
            w("")
            w("| Set | cut | lex-LR | pilot-aug | SaT-3L-sm | "
              "SaT-3L | lex-LR - SaT-3L-sm pts [95% CI] "
              "(frac<=0) |")
            w("|---|---|---|---|---|---|---|")
            for tb in TREEBANKS:
                key = f"{tb}__{var}"
                rec = pp["trunc_records"][key]
                lex_cell = (f"**{f1_100(rec['f1'])}**" if rec["truncated"]
                            else f1_100(rec["f1"]))
                cut_s = str(rec["cut"]) if rec["truncated"] else "-"
                cells = [tb, cut_s, lex_cell]
                for s, _ in PILOT_SYS:
                    cells.append(f1_100(
                        pilot_eval[s][key]["counts"]["nonpara"]["f1"]))
                pr = pp["per_set_paired"]["sat-3l-sm"][key]
                cells.append(f"{100 * pr['delta']:+.2f} "
                             f"[{100 * pr['ci_low']:+.2f}, "
                             f"{100 * pr['ci_high']:+.2f}] "
                             f"({pr['frac_resamples_le_0']:.4f})")
                w("| " + " | ".join(cells) + " |")
            w("")

    # ---- ablation ----
    if abl is not None:
        arecs = abl["records"]
        w("## lex-LR feature ablation: left-only vs right-only vs "
          "both (nopunct_all_lower)")
        w("")
        w("Left = prev-word suffixes 1-4, prev word, prev-word "
          "last-char class, bigram (w-2, w-1). Right = next word, "
          "next-word prefixes 1-3, next-word first-char class + case "
          "pattern, bigram (w+1, w+2), char immediately after the "
          "candidate. Same C per treebank as the both-sides model "
          "(not re-tuned); thresholds re-tuned per side on the same "
          "dev split; transferred models for the PUD sets as in the "
          "main protocol.")
        w("")
        w("| Set | left F1 | left AP | right F1 | right AP | "
          "both F1 | both AP |")
        w("|---|---|---|---|---|---|---|")
        w("(Rows: all 24 test sets - the 17 core sets plus the 7 "
          "new PUD transfers, which reuse their source treebank's "
          "side model; macro row over the core 17.)")
        w("")
        for tb in ALL_SETS:
            lrec = arecs.get(f"{tb}__lex_lr_left")
            rrec = arecs.get(f"{tb}__lex_lr_right")
            brec = recs.get(f"{tb}__nopunct_all_lower__lex_lr")
            if not (lrec and rrec and brec):
                continue
            w(f"| {tb} | {f1_100(lrec['test']['f1'])} | "
              f"{lrec['test']['ap']:.3f} | "
              f"{f1_100(rrec['test']['f1'])} | "
              f"{rrec['test']['ap']:.3f} | "
              f"{f1_100(brec['test']['f1'])} | "
              f"{brec['test']['ap']:.3f} |")
        ok = all(f"{tb}__lex_lr_left" in arecs and
                 f"{tb}__lex_lr_right" in arecs for tb in TREEBANKS)
        if ok:
            ml = metrics2.macro_bootstrap(
                [arrs(arecs[f"{tb}__lex_lr_left"]["test"]["counts"])
                 for tb in TREEBANKS], n=N_BOOT, seed=BOOT_SEED)
            mr = metrics2.macro_bootstrap(
                [arrs(arecs[f"{tb}__lex_lr_right"]["test"]["counts"])
                 for tb in TREEBANKS], n=N_BOOT, seed=BOOT_SEED)
            w(f"| **macro** | **{f1_100(ml['macro_f1'])}** | | "
              f"**{f1_100(mr['macro_f1'])}** | | "
              f"**{f1_100(mac['lex_lr__nopunct_all_lower']['macro_f1'])}"
              "** | |")
        w("")

    # ---- learning curve ----
    if lc_doc is not None:
        lcm = lc_doc["records"]
        w("## lex-LR learning curve on nopunct_all_lower")
        w("")
        w("Fractions of each train split: first k = round(frac x n) "
          "bootstrap units of the train split (contiguous prefix: "
          "documents where the split has doc units, sentences "
          "otherwise; per-set (source, k, n_units, kept_candidates) "
          "in learning_curve.json). Threshold re-tuned per fraction "
          "on the FULL dev split; C fixed per treebank from the "
          "full-data model. Cells = F1 / AP.")
        w("")
        w("| Set | " + " | ".join(CURVE_FRACTIONS) + " |")
        w("|---" * (len(CURVE_FRACTIONS) + 1) + "|")
        w("(Rows: all 24 test sets; the 7 new PUD rows reuse the "
          "same-language source treebank's fraction models; macro "
          "row over the core 17 sets.)")
        w("")
        for tb in ALL_SETS:
            if tb not in lcm:
                continue
            cells = [tb]
            for f in CURVE_FRACTIONS:
                e = lcm[tb].get(f)
                cells.append("--" if e is None else
                             f"{f1_100(e['f1'])} / {e['ap']:.2f}")
            w("| " + " | ".join(cells) + " |")
        cells = ["macro F1"]
        for f in CURVE_FRACTIONS:
            sets_counts = []
            for tb in TREEBANKS:
                e = lcm.get(tb, {}).get(f)
                if e is None:
                    sets_counts = None
                    break
                sets_counts.append(arrs(e["counts"]))
            cells.append("--" if sets_counts is None else f1_100(
                metrics2.macro_bootstrap(sets_counts, n=N_BOOT,
                                        seed=BOOT_SEED)["macro_f1"]))
        w("| " + " | ".join(cells) + " |")
        w("")

    # ---- residual symbols ----
    if rs is not None:
        w("## Residual symbols after corruption")
        w("")
        w("Per test text of the two corrupted conditions: all "
          "characters that are not letters (L*), not digits (N*) and "
          "not whitespace, counted by Unicode category and by "
          "character (`residual_symbols.json` has every character). "
          "sent-final rate = fraction of a character's occurrences "
          "that are the last character of a scored (non-paragraph) "
          "sentence; gold-cov = fraction of scored sentence ends "
          "that end with it. `leak` = characters with >= 10 "
          "occurrences and sent-final (or sent-initial) rate >= 0.5 "
          "- those could leak boundary information to the baselines.")
        w("")
        for cond in ("nopunct_all", "nopunct_all_lower"):
            w(f"### {cond}")
            w("")
            w("| Set | residual n | top chars (category, n) | "
              "max sent-final rate >=10 occ (char) | gold-cov | "
              "leak-flagged |")
            w("|---|---|---|---|---|---|")
            for tb in ALL_SETS:
                e = rs[tb][cond]
                byc = ", ".join(
                    f"{c['char']} {c['category']} x{c['count']}"
                    for c in e["chars"][:3]) or "-"
                rated = [c for c in e["chars"] if c["count"] >= 10]
                if rated:
                    top = max(rated, key=lambda c: c["final_rate"])
                    mr = f"{top['final_rate']:.2f} ({top['char']!r})"
                    cov = f"{top['gold_coverage_final']:.3f}"
                else:
                    mr, cov = "-", "-"
                leaks = ", ".join(repr(c) for c in e["leak_candidates"]) \
                    or "none"
                w(f"| {tb} | {e['residual_total']} | {byc} | {mr} | "
                  f"{cov} | {leaks} |")
            w("")

    w("## Files")
    w("")
    w("- Code: `src/microsplit/lexical.py`; scripts "
      "`scripts/lexical/{common,featurize,run_lexical,ablation,"
      "learning_curve,residual_symbols,pilot_compare,report,"
      "bench_solver}.py`; tests `tests/test_lexical.py` (18 tests).")
    w("- JSON: `results/lexical/{results,ablation,learning_curve,"
      "pilot_paired,residual_symbols,macro}.json`, "
      "`multi_fit__<condition>.json`; feature caches "
      "`results/lexical/cache/` (135 both + 90 side files); "
      "lex-LR test scores `results/lexical/probs/`.")
    w("- Logs: `results/lexical/*.log`.")
    w("")
    (OUT / "LEXICAL.md").write_text("\n".join(L), encoding="utf-8")
    print(f"-> {OUT / 'LEXICAL.md'} ({len(L)} lines)")


if __name__ == "__main__":
    main()
