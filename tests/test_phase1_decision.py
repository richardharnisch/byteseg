"""phase1_decision.py applies D34 and D36 as written in docs/STATUS.md."""
from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "phase1_decision", ROOT / "scripts/final_eval/phase1_decision.py")
pd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pd)


def rec(clean, sac, g1=False, every=False, best=True, t1=108_000.0):
    return {"clean": clean, "sacrene": sac, "g1": g1,
            "beats_every_tool_clean": every, "beats_best_tool_clean": best,
            "cps_t1": t1}


def test_d34_outcomes():
    base = {"byte-4x-t3l": rec(0.8274, 0.1847),
            "byte-4x-hash-t3l": rec(0.8538, 0.4063)}
    assert pd.decide(base)["outcome"] == "report_to_owner"
    # the BEST student (by clean macro) must beat every tool
    assert pd.decide({**base, "byte-4x-t3l": rec(0.8274, 0.1847, every=True)}
                     )["outcome"] == "report_to_owner"
    assert pd.decide({**base, "byte-4x-hash-t3l": rec(0.8538, 0.4063, every=True)}
                     )["outcome"] == "option_A"
    assert pd.decide({**base, "byte-4x-t3l": rec(0.8274, 0.1847, g1=True)}
                     )["outcome"] == "primary"


def test_d36_variant_rule():
    bar = 68_601.0
    h = rec(0.8538, 0.4063)
    # +0.3 clean exactly qualifies; faster than 1.2 x bar; sacrene within 1
    r = {"byte-4x-hash-t3l": h,
         "byte-4x-hash2-t3l": rec(0.8568, 0.3964, t1=100_000.0),
         "byte-w120-t3l": rec(0.8600, 0.40, t1=80_000.0)}  # too slow
    got = pd.d36_variant(r, bar)
    assert got["variant"] == "hash2"
    assert got["checks"]["byte-w120-t3l"] == ["speed < 1.2 x bar (or not timed)"]
    # not enough clean gain -> hash
    r["byte-4x-hash2-t3l"] = rec(0.8560, 0.42, t1=100_000.0)
    assert pd.d36_variant(r, bar)["variant"] == "hash"
    # too much sacrene loss -> hash
    r["byte-4x-hash2-t3l"] = rec(0.8700, 0.3950, t1=100_000.0)
    assert pd.d36_variant(r, bar)["variant"] == "hash"
    # untimed candidate never qualifies
    r["byte-4x-hash2-t3l"] = rec(0.8700, 0.42, t1=None)
    assert pd.d36_variant(r, bar)["variant"] == "hash"
