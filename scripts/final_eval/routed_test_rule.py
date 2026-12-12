#!/usr/bin/env python3
"""D45 item 2 (with the D50 addendum) on the routed system's test results.

In every seed, no measured system faster on one thread has a higher point
estimate than ours on its languages, on clean and on corrupted text.  The
measured systems are the tools and SaT rows of the final control file's
figures.pareto; "faster" compares their timing_d31 1-thread speed with the
routed system's timing_punct speed (seed 0; the seeds share the
architecture).  The CIs are reported beside the verdict.  Reads only
committed result files (the tools gates and compare files written by
final_routed_eval.sh); writes one JSON verdict.

    python scripts/final_eval/routed_test_rule.py [--name final-cleanonly48k]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "paper/tables_config_final.json"
D31 = ROOT / "results/speed2/timing_d31"
PUNCT = ROOT / "results/speed2/timing_punct"
COMPARE = ROOT / "results/final/compare"


def _load(p: Path) -> dict:
    if not p.is_file():
        sys.exit(f"routed_test_rule: missing {p.relative_to(ROOT)}")
    return json.loads(p.read_text(encoding="utf-8"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="final-cleanonly48k")
    ap.add_argument("--seeds", nargs="+", default=["0", "1", "2"])
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    fig = _load(CONFIG)["config"]["figures"]["pareto"]
    r1 = _load(PUNCT / f"routed__{a.name}-s0__fp32__t1.json")["chars_per_s_median"]
    faster, slower = [], []
    for row in list(fig["tools"]) + list(fig.get("sat", [])):
        cps = _load(D31 / f"{row['timing_t1']}.json")["chars_per_s_median"]
        (faster if cps > r1 else slower).append(
            {"label": row["label"], "system": row["system"], "chars_per_s": cps})
    out = {"name": a.name, "rule": "D45 item 2 + D50 addendum: in every seed no faster "
           "measured system has a higher point estimate (clean and corrupted)",
           "routed_chars_per_s_t1": r1, "faster": faster,
           "slower": [s["label"] for s in slower], "seeds": {}}
    ok_all = True
    for s in a.seeds:
        n = f"{a.name}-s{s}"
        gate = {r["tool"]: r for r in _load(COMPARE / "tools" / f"{n}__tools_gate.json")["rows"]}
        per = {}
        for f in faster:
            if f["system"] not in gate:
                sys.exit(f"routed_test_rule: {n}: no tools-gate row for faster {f['system']}")
            r = gate[f["system"]]
            per[f["label"]] = {k: {"point": 100 * r[k]["point"], "ci_low": 100 * r[k]["ci_low"],
                                   "ci_high": 100 * r[k]["ci_high"]} for k in ("clean", "corrupted")}
            per[f["label"]]["n_langs"] = r["n_langs"]
        clean_ok = all(v["clean"]["point"] >= 0 for v in per.values())
        corr_ok = all(v["corrupted"]["point"] >= 0 for v in per.values())
        vs = {}
        for b in ("sat-3l-sm_fp32", "current_student"):
            d = _load(COMPARE / f"{n}__vs__{b}.json")["variants"]
            vs[b] = {k: {f: 100 * d[k][f] for f in ("macro_a", "macro_b", "point", "ci_low", "ci_high")}
                     for k in ("clean", "corrupted")}
        out["seeds"][s] = {"clean_rule": clean_ok, "corrupted_rule": corr_ok,
                           "ci_all_positive_clean": all(v["clean"]["ci_low"] > 0 for v in per.values()),
                           "ci_all_positive_corrupted": all(v["corrupted"]["ci_low"] > 0 for v in per.values()),
                           "faster_tools": per, "vs": vs}
        ok_all &= clean_ok and corr_ok
        print(f"seed {s}: clean {'PASS' if clean_ok else 'FAIL'}, corrupted "
              f"{'PASS' if corr_ok else 'FAIL'}")
        for lab, v in per.items():
            c, k = v["clean"], v["corrupted"]
            print(f"  {lab:20s} L={v['n_langs']:<3d} clean {c['point']:+6.2f} [{c['ci_low']:+.2f}, "
                  f"{c['ci_high']:+.2f}]  corrupted {k['point']:+6.2f} [{k['ci_low']:+.2f}, {k['ci_high']:+.2f}]")
        for b, d in vs.items():
            print(f"  vs {b:16s} clean {d['clean']['macro_a']:.2f} vs {d['clean']['macro_b']:.2f} "
                  f"{d['clean']['point']:+.2f} [{d['clean']['ci_low']:+.2f}, {d['clean']['ci_high']:+.2f}]; "
                  f"corrupted {d['corrupted']['macro_a']:.2f} vs {d['corrupted']['macro_b']:.2f} "
                  f"{d['corrupted']['point']:+.2f} [{d['corrupted']['ci_low']:+.2f}, {d['corrupted']['ci_high']:+.2f}]")
    out["test_rule"] = "PASS" if ok_all else "FAIL"
    print(f"test rule over seeds {' '.join(a.seeds)}: {out['test_rule']}")
    dest = Path(a.out) if a.out else COMPARE / f"{a.name}__test_rule.json"
    dest.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
