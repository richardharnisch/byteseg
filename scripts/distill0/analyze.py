#!/usr/bin/env python
"""Aggregate the eval JSONs into the G0c tables (dev split by default).

For each (cut, stride) and each variant (clean, nopunct_all_lower):
- macro nonpara F1 per arm with 95% bootstrap CIs over the meta.json
  units (metrics2.macro_bootstrap, 10k resamples, seed 0);
- paired macro differences A1-A0, A2-A0, A1-A2 with CIs
  (distill0.macro_paired_bootstrap: same resample indexes within a set);
- per-set F1 tables;
- oracle-threshold diagnostics where recorded;
- the gate verdict of decision D1 (docs/STATUS.md) on the bench cut for
  each stride: PASS if A1's noisy macro F1 is at least A0's + 10 points
  with A1's clean macro F1 at least A0's - 0.3 points, FAIL if the
  noisy gain is below 5 points, otherwise CONTINUE.

Split: dev by default (decision D1 - G0c is judged on the UD 2.19 dev
splits); --split test reads the test-split result files instead. The
tables and the verdict are printed and written to
<out-prefix>/tables_<split>.json and tables_<split>.md.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as c  # noqa: E402

c.set_thread_env(4)

from microsplit import distill0 as d0  # noqa: E402
from microsplit import metrics2  # noqa: E402

ARMS = ["A0", "A1", "A2"]
PAIRS = [("A1", "A0"), ("A2", "A0"), ("A1", "A2")]
VARIANTS = ["clean", "nopunct_all_lower"]
NOISY = "nopunct_all_lower"


def eval_path(eval_dir, arm: str, split: str, cut: str, stride: int) -> Path:
    return Path(eval_dir) / f"{arm}_{split}_{cut}_s{stride}.json"


def gate_verdict(a0_clean: float, a0_noisy: float,
                 a1_clean: float, a1_noisy: float,
                 pass_gain_points: float = 10.0,
                 fail_gain_points: float = 5.0,
                 clean_slack_points: float = 0.3) -> dict:
    """Decision D1 on macro nonpara F1s (fractions in, points out).

    PASS if A1's noisy F1 is at least A0's + 10 points AND A1's clean F1
    is at least A0's - 0.3 points; FAIL if the noisy gain is below 5
    points; CONTINUE otherwise (gain in [5, 10) points, or the gain is
    reached but the clean drop exceeds the 0.3-point slack).
    """
    noisy_gain = 100.0 * (a1_noisy - a0_noisy)
    clean_delta = 100.0 * (a1_clean - a0_clean)
    clean_ok = clean_delta >= -clean_slack_points
    if noisy_gain >= pass_gain_points and clean_ok:
        verdict = "PASS"
        reason = (f"noisy gain {noisy_gain:+.2f} points (>= +10) with "
                  f"clean delta {clean_delta:+.2f} points (>= -0.3)")
    elif noisy_gain < fail_gain_points:
        verdict = "FAIL"
        reason = f"noisy gain {noisy_gain:+.2f} points (< +5)"
    else:
        verdict = "CONTINUE"
        if noisy_gain < pass_gain_points:
            reason = (f"noisy gain {noisy_gain:+.2f} points (in [+5, +10)); "
                      "continue to P1a, kill rule on its dev curve")
        else:
            reason = (f"noisy gain {noisy_gain:+.2f} points (>= +10) but "
                      f"clean delta {clean_delta:+.2f} points (< -0.3)")
    return {
        "verdict": verdict, "reason": reason,
        "a0_clean": a0_clean, "a0_noisy": a0_noisy,
        "a1_clean": a1_clean, "a1_noisy": a1_noisy,
        "noisy_gain_points": noisy_gain,
        "clean_delta_points": clean_delta,
        "clean_within_slack": clean_ok,
        "criterion": ("D1 (docs/STATUS.md): PASS if A1 noisy dev F1 >= "
                      "A0 + 10 points and A1 clean dev F1 >= A0 - 0.3 "
                      "points; FAIL if the noisy gain < 5 points; else "
                      "CONTINUE"),
    }


def counts_of(doc, key, mode="nonpara"):
    r = doc["records"][key]["counts"][mode]
    return (np.asarray(r["tp"], dtype=np.int64),
            np.asarray(r["fp"], dtype=np.int64),
            np.asarray(r["fn"], dtype=np.int64))


def keys_of(doc, variant):
    return [k for k in sorted(doc["records"])
            if doc["records"][k]["variant"] == variant]


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", type=Path, default=c.RESULTS / "eval")
    ap.add_argument("--out-prefix", type=Path, default=c.RESULTS)
    ap.add_argument("--split", choices=["dev", "test"], default="dev",
                    help="which split's result files to read "
                         "(default: dev, decision D1)")
    ap.add_argument("--cuts", nargs="+", default=["bench", "full"])
    ap.add_argument("--strides", nargs="+", type=int, default=[256, 64])
    ap.add_argument("--n", type=int, default=d0.BOOTSTRAP_N)
    return ap


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)

    tables = {}
    for cut in args.cuts:
        for stride in args.strides:
            docs = {}
            for arm in ARMS:
                p = eval_path(args.eval_dir, arm, args.split, cut, stride)
                if p.exists():
                    docs[arm] = c.json.loads(p.read_text(encoding="utf-8"))
            if not docs:
                continue
            sec = {"arms": list(docs), "variant": {}, "per_set": {}}
            for variant in VARIANTS:
                v = {}
                sets_counts = {arm: [counts_of(doc, k)
                                     for k in keys_of(doc, variant)]
                               for arm, doc in docs.items()}
                for arm in docs:
                    boot = metrics2.macro_bootstrap(
                        sets_counts[arm], n=args.n, seed=0)
                    v[arm] = {
                        "macro_f1": boot["macro_f1"],
                        "ci_low": boot["ci_low"], "ci_high": boot["ci_high"],
                        "per_set_f1": boot["per_set_f1"],
                    }
                v["macro_point_mean"] = {
                    arm: float(np.mean([metrics2.f1_from_counts(*cc)
                                        for cc in sets_counts[arm]]))
                    for arm in docs}
                for a, b in PAIRS:
                    if a in docs and b in docs:
                        v[f"{a}-{b}"] = d0.macro_paired_bootstrap(
                            sets_counts[a], sets_counts[b], n=args.n,
                            seed=0)
                sec["variant"][variant] = v
                for i, k in enumerate(keys_of(docs[list(docs)[0]],
                                           variant)):
                    sec["per_set"][k] = {
                        arm: docs[arm]["records"][k]["counts"]["nonpara"][
                            "f1"] for arm in docs}
                    if "oracle" in docs[list(docs)[0]]["records"][k]:
                        sec["per_set"][k]["oracle"] = {
                            arm: docs[arm]["records"][k].get(
                                "oracle", {}).get("f1") for arm in docs}
            # oracle macro
            first = docs[list(docs)[0]]
            if "oracle" in first["records"][sorted(
                    first["records"])[0]]:
                for variant in VARIANTS:
                    vals = {arm: [docs[arm]["records"][k]["oracle"]["f1"]
                                  for k in keys_of(docs[arm], variant)
                                  if "oracle" in docs[arm]["records"][k]]
                            for arm in docs}
                    sec.setdefault("oracle_macro", {})[variant] = {
                        arm: float(np.mean(v)) for arm, v in vals.items()}
            # gate verdict of D1 (bench cut, needs A0 and A1)
            if cut == "bench" and "A0" in docs and "A1" in docs:
                v = gate_verdict(
                    sec["variant"]["clean"]["A0"]["macro_f1"],
                    sec["variant"][NOISY]["A0"]["macro_f1"],
                    sec["variant"]["clean"]["A1"]["macro_f1"],
                    sec["variant"][NOISY]["A1"]["macro_f1"])
                v["stride"] = stride
                sec["verdict"] = v
            tables[f"{cut}_s{stride}"] = sec

    out_json = args.out_prefix / f"tables_{args.split}.json"
    out_md = args.out_prefix / f"tables_{args.split}.md"
    c.dump_json_atomic(out_json, tables)

    # ------------------------------------------------------------- render --
    lines = [f"# distill0 evaluation tables, {args.split} split "
             "(nonpara macro F1, thr 0.25)",
             ""]
    for tag, sec in tables.items():
        lines.append(f"## {tag} (arms: {', '.join(sec['arms'])})")
        lines.append("")
        for variant in VARIANTS:
            v = sec["variant"].get(variant)
            if not v:
                continue
            lines.append(f"### {variant}")
            lines.append("")
            lines.append("| arm | macro F1 | 95% CI |")
            lines.append("|---|---:|---|")
            for arm in sec["arms"]:
                r = v[arm]
                lines.append(
                    f"| {arm} | {100 * r['macro_f1']:.2f} | "
                    f"[{100 * r['ci_low']:.2f}, {100 * r['ci_high']:.2f}] |")
            lines.append("")
            lines.append("| pair | delta | 95% CI | P(delta<=0) |")
            lines.append("|---|---:|---|---:|")
            for a, b in PAIRS:
                key = f"{a}-{b}"
                if key in v:
                    r = v[key]
                    lines.append(
                        f"| {key} | {100 * r['delta']:.2f} | "
                        f"[{100 * r['ci_low']:.2f}, "
                        f"{100 * r['ci_high']:.2f}] | "
                        f"{r['frac_resamples_le_0']:.4f} |")
            lines.append("")
        if "oracle_macro" in sec:
            lines.append("### oracle-threshold diagnostic (macro)")
            lines.append("")
            lines.append("| variant | " +
                         " | ".join(sec["arms"]) + " |")
            lines.append("|---|" + "---:|" * len(sec["arms"]))
            for variant in VARIANTS:
                if variant in sec["oracle_macro"]:
                    lines.append(
                        f"| {variant} | " + " | ".join(
                            f"{100 * sec['oracle_macro'][variant][arm]:.2f}"
                            for arm in sec["arms"]) + " |")
            lines.append("")
        lines.append("### per-set nonpara F1")
        lines.append("")
        lines.append("| set | " + " | ".join(sec["arms"]) + " |")
        lines.append("|---|" + "---:|" * len(sec["arms"]))
        for k, row in sec["per_set"].items():
            lines.append(f"| {k} | " + " | ".join(
                f"{100 * row[arm]:.2f}" for arm in sec["arms"]) + " |")
        lines.append("")
        if "verdict" in sec:
            v = sec["verdict"]
            lines.append("### gate verdict (D1)")
            lines.append("")
            lines.append(f"- verdict: **{v['verdict']}** - {v['reason']}")
            lines.append(
                f"- noisy ({NOISY}): A0 {100 * v['a0_noisy']:.2f} -> "
                f"A1 {100 * v['a1_noisy']:.2f} "
                f"(gain {v['noisy_gain_points']:+.2f} points; "
                "PASS needs >= +10, FAIL < +5)")
            lines.append(
                f"- clean: A0 {100 * v['a0_clean']:.2f} -> "
                f"A1 {100 * v['a1_clean']:.2f} "
                f"(delta {v['clean_delta_points']:+.2f} points; "
                "PASS needs >= -0.3)")
            lines.append(f"- {v['criterion']}")
            lines.append("")
    out_md.write_text("\n".join(lines), encoding="utf-8")

    # -------------------------------------------------------------- print --
    print(f"split {args.split}: tables {sorted(tables)}")
    for tag, sec in tables.items():
        print(f"== {tag} (arms: {', '.join(sec['arms'])}) ==")
        for variant in VARIANTS:
            v = sec["variant"].get(variant)
            if not v:
                continue
            cells = "  ".join(
                f"{arm} {100 * v[arm]['macro_f1']:.2f} "
                f"[{100 * v[arm]['ci_low']:.2f}, "
                f"{100 * v[arm]['ci_high']:.2f}]" for arm in sec["arms"])
            print(f"macro nonpara {variant}: {cells}")
        for k, row in sec["per_set"].items():
            cells = "  ".join(f"{arm} {100 * row[arm]:.2f}"
                              for arm in sec["arms"])
            print(f"  {k}: {cells}")
        if "verdict" in sec:
            v = sec["verdict"]
            print(f"gate verdict D1 (bench cut, stride {v['stride']}): "
                  f"{v['verdict']} - {v['reason']}")
    print(f"wrote {out_json}")
    print(f"wrote {out_md}")


if __name__ == "__main__":
    main()
