#!/usr/bin/env python3
"""apply_threshold.py - set a byte student's decision threshold from its
dev threshold sweep (threshold_sweep.py output).

Default rule (d35, fixed before the students were trained): the grid
threshold that maximizes the mean of the clean and the sacrene dev macro
F1 over all benchmark languages; ties go to the higher threshold.  The
rules clean / sacrene maximize one text kind's macro instead (the routed
pair's per-model thresholds, applied through rethreshold_copy.py).

Writes the export's student.json in place (atomically): `threshold` is
replaced, the exported one is kept as `threshold_exported`, and
`threshold_selection` records the rule, the sweep file and its sha256,
the grid, the languages and the selected macros.  Refuses a sweep of
another export, a sweep without both variants, or a student.json that
was already re-thresholded from a different sweep.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

RULE = ("argmax over the grid of mean(clean macro, sacrene macro) on "
        "the dev cells of all benchmark languages; ties -> higher threshold")
# in a two-model system each model's threshold is chosen on its own text
# kind (same grid, languages and tie-break)
RULES = {
    "d35": RULE,
    "clean": ("argmax over the grid of the clean macro on the dev "
              "cells of all benchmark languages (clean-text model); ties -> "
              "higher threshold"),
    "sacrene": ("argmax over the grid of the sacrene macro on the dev "
                "cells of all benchmark languages (unpunctuated-text model); "
                "ties -> higher threshold"),
}


def select(sweep: dict, rule: str = "d35") -> tuple[float, dict]:
    for v in ("clean", "sacrene"):
        if v not in sweep.get("macro", {}):
            raise SystemExit(f"sweep lacks the {v!r} variant")
    if rule not in RULES:
        raise SystemExit(f"unknown rule {rule!r}")
    grid = [float(t) for t in sweep["grid"]]
    m = sweep["macro"]
    if rule == "d35":
        mean = {t: (m["clean"][str(t)] + m["sacrene"][str(t)]) / 2
                for t in grid}
    else:
        mean = {t: m[rule][str(t)] for t in grid}
    best = max(grid, key=lambda t: (mean[t], t))
    return best, {"mean": mean[best], "clean": m["clean"][str(best)],
                  "sacrene": m["sacrene"][str(best)]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export", required=True, type=Path)
    ap.add_argument("--sweep", required=True, type=Path)
    ap.add_argument("--rule", choices=sorted(RULES), default="d35",
                    help="d35 (default): the joint clean+sacrene rule; "
                         "clean / sacrene: one text kind's rule")
    args = ap.parse_args(argv)

    raw = args.sweep.read_bytes()
    sweep = json.loads(raw)
    if sweep.get("split") != "dev":
        raise SystemExit("REFUSING: the sweep is not on dev data")
    if Path(sweep["export"]).resolve() != args.export.resolve():
        raise SystemExit(f"REFUSING: the sweep is of {sweep['export']}, "
                         f"not {args.export}")
    sj_path = args.export / "student.json"
    sj = json.loads(sj_path.read_text(encoding="utf-8"))
    sha = hashlib.sha256(raw).hexdigest()
    prev = sj.get("threshold_selection")
    if prev is not None and prev.get("sweep_sha256") != sha:
        raise SystemExit("REFUSING: student.json was already re-thresholded "
                         f"from another sweep ({prev.get('sweep')})")
    if float(sweep["exported_threshold"]) != float(
            sj.get("threshold_exported", sj["threshold"])):
        raise SystemExit("REFUSING: the sweep's exported threshold does not "
                         "match student.json")
    best, macros = select(sweep, args.rule)
    sj.setdefault("threshold_exported", float(sj["threshold"]))
    sj["threshold"] = float(best)
    sj["threshold_selection"] = {
        "rule": RULES[args.rule], "rule_id": args.rule,
        "sweep": str(args.sweep), "sweep_sha256": sha,
        "grid": sweep["grid"], "langs": sweep["langs"],
        "datasets": sweep["datasets"], "selected": float(best),
        "selected_macros": macros}
    tmp = sj_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(sj, indent=1), encoding="utf-8")
    os.replace(tmp, sj_path)
    print(f"{args.export}: threshold {sj['threshold_exported']} -> {best} "
          f"(clean {100 * macros['clean']:.2f}, sacrene "
          f"{100 * macros['sacrene']:.2f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
