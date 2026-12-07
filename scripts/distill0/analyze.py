#!/usr/bin/env python
"""Aggregate the eval JSONs into the G0c tables.

For each (cut, stride) and each variant (clean, nopunct_all_lower):
- macro nonpara F1 per arm with 95% bootstrap CIs over the meta.json
  units (metrics2.macro_bootstrap, 10k resamples, seed 0);
- paired macro differences A1-A0, A2-A0, A1-A2 with CIs
  (distill0.macro_paired_bootstrap: same resample indexes within a set);
- per-set F1 tables;
- oracle-threshold diagnostics where recorded.

Writes results/distill0/tables.json and results/distill0/tables.md.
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


def counts_of(doc, key, mode="nonpara"):
    r = doc["records"][key]["counts"][mode]
    return (np.asarray(r["tp"], dtype=np.int64),
            np.asarray(r["fp"], dtype=np.int64),
            np.asarray(r["fn"], dtype=np.int64))


def keys_of(doc, variant):
    return [k for k in sorted(doc["records"])
            if doc["records"][k]["variant"] == variant]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", type=Path, default=c.RESULTS / "eval")
    ap.add_argument("--out-prefix", type=Path, default=c.RESULTS)
    ap.add_argument("--cuts", nargs="+", default=["bench", "full"])
    ap.add_argument("--strides", nargs="+", type=int, default=[256, 64])
    ap.add_argument("--n", type=int, default=d0.BOOTSTRAP_N)
    args = ap.parse_args()

    tables = {}
    for cut in args.cuts:
        for stride in args.strides:
            docs = {}
            for arm in ARMS:
                p = args.eval_dir / f"{arm}_{cut}_s{stride}.json"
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
            tables[f"{cut}_s{stride}"] = sec

    c.dump_json_atomic(args.out_prefix / "tables.json", tables)

    # ------------------------------------------------------------- render --
    lines = ["# distill0 evaluation tables (nonpara macro F1, thr 0.25)",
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
    (args.out_prefix / "tables.md").write_text(
        "\n".join(lines), encoding="utf-8")
    print(f"wrote {args.out_prefix / 'tables.md'}")


if __name__ == "__main__":
    main()
