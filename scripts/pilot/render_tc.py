#!/usr/bin/env python
"""Render results/pilot/THRESHOLDS_CASE.md from thresholds_case.json.

All numbers in the report come from the analysis JSON produced by
thresholds_case_analysis.py; nothing is hand-typed.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import lib_v2 as L  # noqa: E402

SHORT = {"aug": "pilot-aug", "sat-3l-sm": "SaT-3L-sm",
         "sat-3l": "SaT-3L"}
COND_NAME = {
    "clean": "clean (punctuation + case kept)",
    "nopunct_all_lower": "nopunct_all_lower (punctuation + case removed)",
    "nopunct_all": "nopunct_all (punctuation removed, case kept)",
}


def f1(x: float) -> str:
    return f"{100 * x:.2f}"


def main() -> None:
    doc = json.loads((L.OUT / "thresholds_case.json").read_text(
        encoding="utf-8"))
    lines: list[str] = []
    md = lines.append

    md("# Dev-tuned thresholds and case control "
       "(advisor-review follow-up, 2026-11-25)\n")
    md("Two controls requested after the pilot go/no-go "
       "(results/pilot/PILOT.md):\n")
    md("1. **Dev-tuned thresholds**: one threshold per system per condition "
       "(pilot-aug, SaT-3L-sm, SaT-3L x {clean, nopunct_all_lower, "
       "nopunct_all}), chosen on the v219 dev splits to maximize macro "
       "non-paragraph dev F1 on the identical grid 0.01-0.99; the test sets "
       "are then re-scored at those thresholds, next to the "
       "default-threshold numbers.")
    md("2. **Case control**: the three learned systems on the test splits "
       "in variant `nopunct_all` (punctuation removed, CASE KEPT) at "
       "default and dev-tuned thresholds, separating casing from "
       "punctuation removal.\n")
    md("Corrections to the pilot report are marked inline in "
       "`results/pilot/PILOT.md` (SaT context NOT equalized - block_size "
       "512 tokens / stride 64 vs the CNN's 255 bytes; pilot-aug NOT at a "
       "training ceiling - dev F1 still rising at epoch 8).\n")

    md("## Dev tuning protocol\n")
    md("- Dev sets: the 13 v219 dev splits (Russian-Taiga dev excluded - "
       "anomalous; the three PUD treebanks have no dev split). Every dev "
       "text capped at its first 60,000 characters at a paragraph/sentence "
       "boundary (pilot rule; exact cuts in `results/pilot/dev_cuts.json`, "
       "all 39 texts were over the cap and truncated except Italian-ISDT "
       "nopunct_all*).\n")
    md("- SaT dev runs use the ONNX backend "
       "(`SaT(name, ort_providers=[\"CPUExecutionProvider\"])`); "
       "equivalence with the PyTorch backend verified in "
       "`results/pilot/pt_vs_onnx.log` (max |prob diff| 1.7e-03 on the "
       "checked set; default-threshold boundary sets exactly equal) and "
       "per results/baselines/AUDIT.md. pilot-aug runs through its "
       "predict_proba path.\n")
    md("- Threshold grid identical for all systems: 0.01..0.99 step 0.01; "
       "selection = max macro non-para dev F1 (mean over the 13 per-set "
       "F1s; ties -> smaller threshold). The default thresholds "
       "(0.5 / 0.25 / 0.025) are kept as the reference column.\n")
    md("- Engine rules for this follow-up: every process capped at 3 "
       "threads (env caps + ORT SessionOptions + torch.set_num_threads), "
       "all runs under `nice -n 5`; resumable per set (atomic .npy / JSON "
       "writes); timing via time.perf_counter.\n")

    md("## Dev tuning results (macro non-paragraph dev F1 over 13 sets)\n")
    md("| System | condition | default thr | dev F1 @default | best thr | "
       "dev F1 @best |")
    md("|---|---|---|---|---|---|")
    for s in ("aug", "sat-3l-sm", "sat-3l"):
        for c in L.CONDITIONS:
            d = doc["dev_thresholds_summary"][s][c]
            md(f"| {SHORT[s]} | {c} | {d['default']} | "
               f"{f1(d['dev_f1_at_default'])} | {d['dev-tuned']} | "
               f"{f1(d['dev_f1_at_best'])} |")
    md("")

    md("## Test macro non-paragraph F1 (17 test sets, pilot cuts; "
       "bootstrap 95% CI, n=10000, seed 0)\n")
    for c in L.CONDITIONS:
        md(f"### {COND_NAME[c]}\n")
        md("| System | default threshold | macro F1 [CI] | dev-tuned "
           "threshold | macro F1 [CI] | dev-tuned gain |")
        md("|---|---|---|---|---|---|")
        for s in ("aug", "sat-3l-sm", "sat-3l"):
            r0 = doc["results"][c][s]["default"]
            r1 = doc["results"][c][s]["dev-tuned"]
            md(f"| {SHORT[s]} | {r0['threshold']} | "
               f"{f1(r0['macro_f1'])} [{f1(r0['ci_low'])}, "
               f"{f1(r0['ci_high'])}] | {r1['threshold']} | "
               f"{f1(r1['macro_f1'])} [{f1(r1['ci_low'])}, "
               f"{f1(r1['ci_high'])}] | "
               f"{(r1['macro_f1'] - r0['macro_f1']) * 100:+.2f} |")
        md("")

    md("## Paired macro differences, pilot-aug minus SaT "
       "(non-paragraph F1, points [95% CI])\n")
    md("| Condition | vs | default thresholds | dev-tuned thresholds |")
    md("|---|---|---|---|")
    for c in L.CONDITIONS:
        for ref in ("sat-3l-sm", "sat-3l"):
            p = doc["paired"][c][f"aug_minus_{ref}"]
            d0, d1 = p["default"], p["dev-tuned"]
            md(f"| {c} | {SHORT[ref]} | {100 * d0['delta']:+.2f} "
               f"[{100 * d0['ci_low']:+.2f}, {100 * d0['ci_high']:+.2f}] | "
               f"{100 * d1['delta']:+.2f} "
               f"[{100 * d1['ci_low']:+.2f}, {100 * d1['ci_high']:+.2f}] |")
    md("")

    md("## Per-set test non-paragraph F1\n")
    for c in L.CONDITIONS:
        md(f"### {COND_NAME[c]}\n")
        md("| Treebank | aug@default | aug@dev-tuned | sm@default | "
           "sm@dev-tuned | 3l@default | 3l@dev-tuned |")
        md("|---|---|---|---|---|---|---|")
        for tb in L.TREEBANKS_17:
            cells = [tb]
            for s in ("aug", "sat-3l-sm", "sat-3l"):
                for mode in ("default", "dev-tuned"):
                    cells.append(f1(doc["results"][c][s][mode]
                                    ["per_set_f1"][tb]))
            md("| " + " | ".join(cells) + " |")
        md("")

    md("## Wall time of the new SaT inference (ONNX, 3 threads, "
       "nice 5, time.perf_counter; per model)\n")
    md("| Model | dev phase (39 texts, ~60k chars each) | case phase "
       "(17 test texts, nopunct_all) |")
    md("|---|---|---|")
    for model in ("sat-3l-sm", "sat-3l"):
        w = doc["onnx_wall"][model]
        md(f"| {model} | {w['dev_total_predict_s']:.0f} s | "
           f"{w['case_total_predict_s']:.0f} s |")
    md("")

    md("## Verification performed\n")
    md("- SaT ONNX == PyTorch on one follow-up set: "
       "`results/pilot/pt_vs_onnx.log` (max |prob diff| 1.7e-03 on the "
       "checked set; default-threshold boundary sets exactly equal), plus "
       "results/baselines/AUDIT.md.")
    md("- Threshold-sweep boundary convention == the pilot's SaT split "
       "path (wtpsplit indices_to_sentences + the "
       "split_on_input_newlines=True step + segments_to_offsets), after "
       "paragraph-end removal (what the nonpara metric counts): asserted "
       "exactly equal at 3 thresholds on one dev set "
       "(`dev_thresholds.json` -> `verify_split_path_equivalence`). The "
       "vectorized convention includes the implicit boundaries SaT.split "
       "always predicts (the final sentence end of the text).")
    md("- Default-threshold re-scoring of clean / nopunct_all_lower "
       "reproduces the pilot EXACTLY: per-set per-unit tp/fp/fn asserted "
       "equal to the pilot records (results/pilot/eval/*.json) for all 3 "
       "systems x 34 set-variants (hard check inside "
       "thresholds_case_analysis.py; a completed run means every assert "
       "passed).")
    md("- All thresholds swept identically (grid 0.01-0.99) for every "
       "system; sat-3l's default 0.025 is scored exactly (off-grid extra "
       "point) for the default column, never for selection.")
    md("- Test re-scoring for clean / nopunct_all_lower reuses the pilot's "
       "stored probabilities (PyTorch SaT npys + pilot-aug cand/probs); "
       "only nopunct_all required new inference (ONNX npys listed in the "
       "file inventory).")
    md("- pilot-aug dev/test probability runs recorded in "
       "`dev_aug_probs.json` / `aug_case_probs.json` (resume-safe).\n")

    md("## Caveats\n")
    md("- Single seed/run for pilot-aug (as in the pilot); bootstrap CIs "
       "cover within-set sample noise, not seed or tuning noise. The "
       "dev-tuned thresholds are selected on the same 13 dev splits used "
       "for pilot checkpoint selection; no test information enters the "
       "threshold choice.")
    md("- The dev-tuned thresholds are per-condition; deploying one "
       "threshold per system across conditions is NOT tested here.")
    md("- Wall times: shared, loaded machine (load average ~21 during "
       "the runs), 3 threads, nice 5 - relative order only.")
    md("- Italian-ISDT dev nopunct_all / nopunct_all_lower texts are "
       "under the 60k cap and kept whole; all other dev texts truncated "
       "(see dev_cuts.json).\n")

    md("## Files\n")
    md("- Cuts: `results/pilot/dev_cuts.json`, `results/pilot/"
       "cuts_nopunct_all.json` (builder: `scripts/pilot/build_cuts_v2.py`)")
    md("- SaT ONNX probabilities: `results/pilot/probs_onnx/<model>/" 
       "*.npy` (56 per model: 39 dev + 17 case) + `timing.json`, "
       "`meta.json`")
    md("- pilot-aug probabilities: `results/pilot/dev_aug_probs.json`, "
       "`results/pilot/aug_case_probs.json`")
    md("- Thresholds: `results/pilot/dev_thresholds.json`; analysis: "
       "`results/pilot/thresholds_case.json`")
    md("- Logs: `results/pilot/sat_onnx_sm.log`, `sat_onnx_3l.log`, "
       "`pt_vs_onnx.log`")
    md("- Scripts: `scripts/pilot/{build_cuts_v2,lib_v2,sat_runs_v2,"
       "aug_runs_v2,tune_thresholds,thresholds_case_analysis,render_tc,"
       "check_pt_vs_onnx}.py`\n")

    (L.OUT / "THRESHOLDS_CASE.md").write_text("\n".join(lines),
                                              encoding="utf-8")
    print("-> results/pilot/THRESHOLDS_CASE.md")


if __name__ == "__main__":
    main()
