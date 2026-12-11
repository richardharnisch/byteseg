#!/usr/bin/env python3
"""D45/D47 decisions, mechanically, from punct_gate.sh summaries (dev only).

  pilot   --gates <summary.json>...  --out <decision.json>
      D47: among seed-0 candidates passing the D45 item 3 pilot rule (every
      faster tool: lead >= +1.0 and CI low > 0; sacrene >= -0.2 against the
      current student), the higher routed clean macro over all 81 languages
      wins. If none passes: the candidate (with the sacrene rule) whose
      smallest point lead is larger continues if that lead is >= +0.5 and
      every CI low is > 0; otherwise the decision is "owner".
  pretest --name N --seed S:<routed dir>:<summary.json>:<unpunct export>...
          --out <final_config.json>
      D45 item 3 before test: every seed leads every faster tool with CI low
      > 0 and sacrene >= -0.2; the mean lead over the seeds is >= +1.0 for
      every tool. Writes the config final_routed_eval.sh reads, with
      pretest_rule PASS or FAIL and the sha256 of every routed.json and
      summary.

Refuses (exit 2) on a missing file, a summary without numeric rows, or a
summary that lists missing faster tools."""
import argparse
import hashlib
import json
import os
import sys
from typing import NoReturn

LEAD, CI_LOW, SAC, FALLBACK = 1.0, 0.0, -0.2, 0.5


def _refuse(msg) -> NoReturn:
    print(f"REFUSING: {msg}", file=sys.stderr)
    raise SystemExit(2)


def _sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def load_summary(path):
    if not os.path.isfile(path):
        _refuse(f"no gate summary {path}")
    d = json.load(open(path))
    rows = d.get("tools") or []
    if not rows or not all(isinstance(r, dict) for r in rows):
        _refuse(f"{path}: no numeric tool rows (re-run punct_gate.sh)")
    if d.get("missing_tools"):
        _refuse(f"{path}: faster tools missing: {d['missing_tools']}")
    if any("error" in r for r in rows):
        _refuse(f"{path}: a tool comparison failed")
    return d


def facts(d):
    rows = d["tools"]
    sac = 100 * d["vs_current_student"]["sacrene"]["point"]
    return {
        "name": d["name"],
        "routed_clean_macro": 100 * d["vs_current_student"]["clean"]["macro_a"],
        "min_point": min(r["point"] for r in rows),
        "all_ci_positive": all(r["ci_low"] > CI_LOW for r in rows),
        "tools_rule": all(r["point"] >= LEAD and r["ci_low"] > CI_LOW for r in rows),
        "sacrene_point": sac,
        "sacrene_rule": sac >= SAC,
        "leads": {r["tool"]: [r["point"], r["ci_low"], r["ci_high"], r["n_langs"]] for r in rows},
    }


def pilot(gates):
    cands = [facts(load_summary(g)) for g in gates]
    passing = [c for c in cands if c["tools_rule"] and c["sacrene_rule"]]
    if passing:
        win = max(passing, key=lambda c: c["routed_clean_macro"])
        return {"decision": "seeds", "winner": win["name"], "how": "pilot rule passed",
                "candidates": cands}
    ok_sac = [c for c in cands if c["sacrene_rule"]]
    if ok_sac:
        fb = max(ok_sac, key=lambda c: c["min_point"])
        if fb["min_point"] >= FALLBACK and fb["all_ci_positive"]:
            return {"decision": "seeds", "winner": fb["name"],
                    "how": f"fallback: smallest lead {fb['min_point']:+.2f} >= +{FALLBACK}, all CI low > 0",
                    "candidates": cands}
    return {"decision": "owner", "winner": None,
            "how": "no candidate passes the pilot rule or the fallback", "candidates": cands}


def pretest(name, seeds):
    per: dict = {}
    tools: set = set()
    for spec in seeds:
        try:
            s, routed, summ, unp = spec.split(":", 3)
        except ValueError:
            _refuse(f"bad --seed {spec!r}: S:<routed dir>:<summary>:<unpunct export>")
        rj = os.path.join(routed, "routed.json")
        if not os.path.isfile(rj):
            _refuse(f"no {rj}")
        f = facts(load_summary(summ))
        if not per:
            tools = set(f["leads"])
        elif set(f["leads"]) != tools:
            _refuse(f"seed {s}: other tool set than seed 0's")
        per[s] = {"routed": routed, "routed_json_sha256": _sha(rj), "gate": summ,
                  "gate_sha256": _sha(summ), "unpunct_reference": unp, "facts": f,
                  "seed_ok": f["all_ci_positive"] and f["sacrene_rule"]}
    means = {t: sum(per[s]["facts"]["leads"][t][0] for s in per) / len(per) for t in sorted(tools)}
    ok = all(p["seed_ok"] for p in per.values()) and all(m >= LEAD for m in means.values())
    return {"name": name, "pretest_rule": "PASS" if ok else "FAIL",
            "rule": "D45 item 3: every seed CI low > 0 against every faster tool and "
                    "sacrene >= -0.2 against the current student; mean lead over seeds >= +1.0",
            "mean_leads": means, "seeds": per}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("pilot")
    a.add_argument("--gates", nargs="+", required=True)
    a.add_argument("--out", required=True)
    b = sub.add_parser("pretest")
    b.add_argument("--name", required=True)
    b.add_argument("--seed", action="append", required=True)
    b.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "pilot":
        out = pilot(args.gates)
        print(f"{out['decision']}: {out['winner']} ({out['how']})")
    else:
        out = pretest(args.name, args.seed)
        print(f"pretest {out['pretest_rule']}; mean leads " +
              ", ".join(f"{t.split(':')[1]} {m:+.2f}" for t, m in out["mean_leads"].items()))
    tmp = args.out + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(out, fh, indent=1)
        fh.write("\n")
    os.replace(tmp, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
