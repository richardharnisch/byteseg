#!/usr/bin/env python3
"""phase1_decision.py - BRIEF Section 9 item 1 (owner decision of 9 Dec)
and D34/D36 applied mechanically to the committed Phase-1 dev results.

Reads, per student (dev, 20 languages, exported thresholds):
  results/phase1/g1/<s>__vs__sat-3l-sm_fp32.json      (compare.py)
  results/phase1/tools_gate/<s>__tools_gate.json      (tools_gate.py)
  results/speed2/timing_d31/bytestudent__<s>__fp32__t{1,4}.json
and the SaT speed references in results/speed2/timing_d31
(fastsat sat-3l-sm s256 int8pc: b1 at 1 thread, b4 at 4 threads, the
D31 bench12clean block).

Rules (docs/STATUS.md, fixed before the results they decide):
- G1 (D17): clean lower CI bound vs fastsat sat-3l-sm s256 fp32 above
  -0.5 points, at >= 10x the int8pc SaT at 1 and at 4 threads.
- D34 (owner's rule, tightened before any tool result): a student passes
  G1 -> "primary"; else the BEST student (highest clean dev macro) beats
  EVERY tool on clean dev (lower CI bound of student - tool above 0 over
  the tool's languages) -> "option_A"; else -> "report_to_owner".  The
  owner's own wording (beat the best tool by clean macro) is reported
  alongside, not used to decide.
- D36 (final variant for the 81-language students): among hash2 and
  w120, the highest clean macro wins if it is >= hash + 0.3 points, its
  fp32 1-thread throughput >= 1.2 x the 10x bar, and its sacrene macro
  >= hash - 1.0 points; otherwise "hash".

Writes results/phase1/decision.json and prints a summary.  Exits 2 if an
input it needs is missing (nothing is decided on partial data).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STUDENTS = ["byte-4x-t3l", "byte-4x-t12l", "byte-4x-hash-t3l",
            "byte-w120-t3l", "byte-4x-hash2-t3l"]
VARIANT_OF = {"byte-4x-hash-t3l": "hash", "byte-4x-hash2-t3l": "hash2",
              "byte-w120-t3l": "w120"}
SAT_T1 = "fastsat__sat-3l-sm__s256b1int8pc__t1.json"
SAT_T4 = "fastsat__sat-3l-sm__s256b4int8pc__t4.json"


def load(p: Path):
    if not p.is_file():
        raise FileNotFoundError(str(p))
    return json.loads(p.read_text(encoding="utf-8"))


def cps(p: Path) -> float:
    return float(load(p)["chars_per_s_median"])


def student_record(s: str, root: Path, sat_t1: float, sat_t4: float) -> dict:
    g = load(root / f"results/phase1/g1/{s}__vs__sat-3l-sm_fp32.json")
    tg = load(root / f"results/phase1/tools_gate/{s}__tools_gate.json")
    td = root / "results/speed2/timing_d31"
    c, n = g["variants"]["clean"], g["variants"]["sacrene"]
    rec = {"clean": c["macro_a"], "sacrene": n["macro_a"],
           "clean_diff": c["point"], "clean_ci": [c["ci_low"], c["ci_high"]],
           "sacrene_diff": n["point"],
           "sacrene_ci": [n["ci_low"], n["ci_high"]],
           "beats_every_tool_clean": bool(tg["beats_every_tool_clean"]),
           "beats_best_tool_clean": bool(tg["beats_best_tool_clean"]),
           "best_tool": tg["best_tool_by_clean_macro"],
           "tools_not_beaten_clean": sorted(
               r["tool"] for r in tg["rows"] if not r["clean"]["ci_low"] > 0)}
    try:
        t1 = cps(td / f"bytestudent__{s}__fp32__t1.json")
        t4 = cps(td / f"bytestudent__{s}__fp32__t4.json")
        rec.update(cps_t1=t1, cps_t4=t4, speedup_t1=t1 / sat_t1,
                   speedup_t4=t4 / sat_t4)
    except FileNotFoundError:
        rec.update(cps_t1=None, cps_t4=None, speedup_t1=None, speedup_t4=None)
    rec["g1"] = bool(c["ci_low"] > -0.005 and rec["speedup_t1"] is not None
                     and rec["speedup_t1"] >= 10 and rec["speedup_t4"] >= 10)
    return rec


def decide(recs: dict) -> dict:
    """The D34 outcome from the per-student records."""
    passing = sorted(s for s, r in recs.items() if r["g1"])
    best = max(recs, key=lambda s: recs[s]["clean"])
    if passing:
        outcome = "primary"
    elif recs[best]["beats_every_tool_clean"]:
        outcome = "option_A"
    else:
        outcome = "report_to_owner"
    return {"outcome": outcome, "g1_passing": passing, "best_student": best,
            "best_beats_every_tool_clean": recs[best]["beats_every_tool_clean"],
            "best_beats_best_tool_clean (owner's wording)":
                recs[best]["beats_best_tool_clean"]}


def d36_variant(recs: dict, bar_t1: float) -> dict:
    """D36: the variant of the 81-language students."""
    h = recs["byte-4x-hash-t3l"]
    ok, why = [], {}
    for s in ("byte-4x-hash2-t3l", "byte-w120-t3l"):
        r = recs.get(s)
        if r is None:
            why[s] = "no result"
            continue
        fails = []
        if not r["clean"] >= h["clean"] + 0.003:
            fails.append("clean < hash + 0.3")
        if r["cps_t1"] is None or not r["cps_t1"] >= 1.2 * bar_t1:
            fails.append("speed < 1.2 x bar (or not timed)")
        if not r["sacrene"] >= h["sacrene"] - 0.010:
            fails.append("sacrene < hash - 1.0")
        why[s] = fails or "qualifies"
        if not fails:
            ok.append(s)
    pick = max(ok, key=lambda s: recs[s]["clean"]) if ok else "byte-4x-hash-t3l"
    return {"variant": VARIANT_OF[pick], "student": pick, "checks": why}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--students", nargs="+", default=STUDENTS)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    td = args.root / "results/speed2/timing_d31"
    try:
        sat_t1, sat_t4 = cps(td / SAT_T1), cps(td / SAT_T4)
        recs = {s: student_record(s, args.root, sat_t1, sat_t4)
                for s in args.students}
    except FileNotFoundError as e:
        print(f"MISSING input {e}; nothing decided", file=sys.stderr)
        return 2
    out = {"sat_int8pc_cps": {"t1": sat_t1, "t4": sat_t4},
           "bar_10x": {"t1": 10 * sat_t1, "t4": 10 * sat_t4},
           "students": recs, "decision": decide(recs),
           "d36": d36_variant(recs, 10 * sat_t1)}
    dest = args.out or args.root / "results/phase1/decision.json"
    dest.write_text(json.dumps(out, indent=1), encoding="utf-8")
    pct = lambda x: f"{100 * x:6.2f}"
    for s, r in recs.items():
        sp = (f"{r['speedup_t1']:.1f}x/{r['speedup_t4']:.1f}x"
              if r["speedup_t1"] else "untimed")
        print(f"{s:20s} clean {pct(r['clean'])} ({pct(r['clean_diff'])} "
              f"[{pct(r['clean_ci'][0])},{pct(r['clean_ci'][1])}]) sacrene "
              f"{pct(r['sacrene'])} speed {sp} G1 {r['g1']} every-tool "
              f"{r['beats_every_tool_clean']} not beaten {r['tools_not_beaten_clean']}")
    print("decision:", out["decision"])
    print("D36:", out["d36"])
    print("wrote", dest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
