#!/usr/bin/env python
"""Dev-threshold tuning (advisor control 2).

For systems {pilot-aug, sat-3l-sm, sat-3l} x conditions {clean,
nopunct_all_lower, nopunct_all}: sweep the IDENTICAL grid 0.01..0.99
(step 0.01) over the 13 v219 dev splits (Russian-Taiga dev excluded;
each dev text capped at ~60k chars per results/pilot/dev_cuts.json),
score = macro non-paragraph F1 (mean of the per-set nonpara F1 over 13
sets), and pick the single best threshold per (system, condition).

Also verifies (once, on one dev set x 3 thresholds) that the vectorized
SaT boundary convention (lib_v2.sat_pred_offsets) reproduces the
wtpsplit split path (indices_to_sentences + segments_to_offsets) exactly.

Inputs: results/pilot/dev_aug_probs.json (cand/probs),
results/pilot/probs_onnx/<model>/<key>.npy (per-char probs).
Output: results/pilot/dev_thresholds.json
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

torch.set_num_threads(3)


def verify_split_equivalence(cuts, model="sat-3l-sm",
                             key="Turkish-IMST__dev__nopunct_all",
                             thresholds=(0.025, 0.25, 0.5)):
    """Vectorized offsets == the pilot's SaT split path, as far as the
    nonpara metric counts them.

    Reference = wtpsplit indices_to_sentences + the
    split_on_input_newlines=True loop (eval_pilot.sat_sentences) +
    segments_to_offsets. Both sides are reduced by the paragraph-end
    offsets (what counts_nonpara does to gold and predictions), then the
    offset sets are asserted equal. The final text boundary (last
    sentence end) is included on both sides by construction.
    """
    from wtpsplit.utils import indices_to_sentences
    from microsplit.ud_text import segments_to_offsets

    arr = np.load(L.OUT / "probs_onnx" / model / f"{key}.npy")
    _, text, gold, para, units = L.load_split_set(cuts, key)
    ws, run_start = L.ws_pattern(text)
    vec_final = L.sat_pred_offsets(np.zeros(0), 0.5, ws, run_start)
    report = {"set": key, "model": model, "thresholds": {}, "all_equal": True,
              "final_boundary_offset": sorted(vec_final)}
    for thr in thresholds:
        vec = L.sat_pred_offsets(arr, thr, ws, run_start)
        sents = indices_to_sentences(text, np.where(arr > thr)[0])
        new_sents = []          # split_on_input_newlines=True step
        for i, s in enumerate(sents):
            if i < len(sents) - 1 and s.endswith("\n"):
                s = s[:-1]
            new_sents.extend(s.split("\n"))
        ref = segments_to_offsets(text, new_sents)
        eq = (vec - para) == (ref - para)
        report["thresholds"][str(thr)] = {
            "n_offsets_vec_after_para_removal": len(vec - para),
            "n_offsets_ref_after_para_removal": len(ref - para),
            "equal_metric_relevant": eq}
        report["all_equal"] = report["all_equal"] and eq
    return report


def main() -> None:
    cuts = json.loads((L.OUT / "dev_cuts.json").read_text(encoding="utf-8"))
    aug_doc = json.loads((L.OUT / "dev_aug_probs.json").read_text(
        encoding="utf-8"))["records"]

    missing = [f"{m}/{k}" for m in ("sat-3l-sm", "sat-3l") for k in cuts
               if not (L.OUT / "probs_onnx" / m / f"{k}.npy").exists()]
    missing += [k for k in cuts if k not in aug_doc]
    if missing:
        sys.exit(f"missing inputs (run sat_runs_v2.py / aug_runs_v2.py "
                 f"first): {missing[:8]} ... ({len(missing)} total)")

    report = {
        "meta": {
            "grid": L.GRID,
            "score": "macro non-paragraph F1 over 13 dev sets (mean of "
                     "per-set nonpara F1), units from meta.json clipped to "
                     "the recorded cuts",
            "dev_cuts": "results/pilot/dev_cuts.json",
            "systems": {
                "aug": "pilot-aug results/runs/pilot-aug/best.pt",
                "sat-3l-sm": "ONNX probs_onnx (default thr 0.25)",
                "sat-3l": "ONNX probs_onnx (default thr 0.025)",
            },
        },
        "verify_split_path_equivalence": verify_split_equivalence(cuts),
        "systems": {},
    }

    for sys_name in ("aug", "sat-3l-sm", "sat-3l"):
        per_condition = {}
        default_thr = (L.AUG_DEFAULT if sys_name == "aug"
                       else L.SAT_DEFAULT[sys_name])
        # selection happens on the identical grid; the exact default
        # threshold (0.025 sits off-grid) is added once for the reference
        # "F1 at default" number, never for selection
        sweep_thresholds = list(L.GRID)
        if not any(abs(t - default_thr) < 1e-9 for t in sweep_thresholds):
            sweep_thresholds.append(default_thr)
        for cond in L.CONDITIONS:
            keys = [k for k in sorted(cuts) if k.endswith(f"__{cond}")]
            assert len(keys) == 13, keys
            f1s_per_thr = {thr: [] for thr in sweep_thresholds}
            for k in keys:
                _, text, gold, para, units = L.load_split_set(cuts, k)
                if sys_name == "aug":
                    rec = aug_doc[k]
                    sweep = L.aug_sweep_f1s(rec["cand"], rec["probs"],
                                            gold, para, units,
                                            thresholds=sweep_thresholds)
                else:
                    arr = np.load(L.OUT / "probs_onnx" / sys_name
                                  / f"{k}.npy")
                    assert len(arr) == len(text)
                    sweep = L.sat_sweep_f1s(arr, text, gold, para, units,
                                            thresholds=sweep_thresholds)
                for thr in sweep_thresholds:
                    f1s_per_thr[thr].append(sweep[round(float(thr), 4)])
            macro_curve = {thr: float(np.mean(v))
                           for thr, v in f1s_per_thr.items()}
            grid_curve = {t: macro_curve[t] for t in L.GRID}
            best_thr = max(grid_curve,
                           key=lambda t: (grid_curve[t], -t))
            f1_default = macro_curve[default_thr]
            per_condition[cond] = {
                "n_sets": len(keys),
                "default_threshold": default_thr,
                "macro_f1_at_default": f1_default,
                "best_threshold": best_thr,
                "macro_f1_at_best": grid_curve[best_thr],
                "f1_curve": {str(t): grid_curve[t] for t in L.GRID},
            }
            print(f"{sys_name:10s} {cond:16s} best thr {best_thr:.2f} "
                  f"macro dev F1 {grid_curve[best_thr]:.4f} "
                  f"(default {f1_default:.4f})", flush=True)
        report["systems"][sys_name] = per_condition

    L.atomic_json(L.OUT / "dev_thresholds.json", report)
    print("-> results/pilot/dev_thresholds.json")
    assert report["verify_split_path_equivalence"]["all_equal"], \
        "vectorized SaT convention disagrees with the split path"


if __name__ == "__main__":
    main()
