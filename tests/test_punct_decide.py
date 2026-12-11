"""punct_decide.py: every branch of the D47 pilot choice and the D45
pre-test rule, on invented gate summaries."""
import importlib.util
import json
from pathlib import Path

import pytest

_P = Path(__file__).resolve().parents[1] / "scripts/final_eval/punct_decide.py"
_spec = importlib.util.spec_from_file_location("punct_decide", _P)
pd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pd)

TOOLS = ["tool:punkt:x:1", "tool:anyseg:x:1"]


def _summary(tmp, name, leads, sac=0.0, clean_macro=0.85):
    d = {"name": name, "missing_tools": [],
         "tools": [{"tool": t, "n_langs": 3, "point": p, "ci_low": lo, "ci_high": p + 1,
                    "pass": p >= 1 and lo > 0} for t, (p, lo) in zip(TOOLS, leads)],
         "vs_current_student": {"clean": {"macro_a": clean_macro, "point": 0.0},
                                "sacrene": {"macro_a": 0.45, "point": sac / 100}}}
    f = tmp / f"{name}.json"
    f.write_text(json.dumps(d))
    return str(f)


def test_pilot_winner_is_higher_clean_macro_among_passing(tmp_path):
    a = _summary(tmp_path, "a", [(1.5, 0.5), (1.2, 0.1)], clean_macro=0.84)
    b = _summary(tmp_path, "b", [(2.0, 1.0), (1.1, 0.2)], clean_macro=0.86)
    c = _summary(tmp_path, "c", [(3.0, 2.0), (0.9, 0.1)], clean_macro=0.90)  # fails
    out = pd.pilot([a, b, c])
    assert out["decision"] == "seeds" and out["winner"] == "b"


def test_pilot_sacrene_rule_excludes(tmp_path):
    a = _summary(tmp_path, "a", [(1.5, 0.5), (1.2, 0.1)], sac=-0.3, clean_macro=0.90)
    b = _summary(tmp_path, "b", [(1.5, 0.5), (1.2, 0.1)], sac=-0.1, clean_macro=0.80)
    assert pd.pilot([a, b])["winner"] == "b"


def test_pilot_fallback_and_owner(tmp_path):
    a = _summary(tmp_path, "a", [(0.7, 0.2), (0.6, 0.05)])
    b = _summary(tmp_path, "b", [(0.9, 0.3), (0.4, 0.1)])
    out = pd.pilot([a, b])
    assert out["decision"] == "seeds" and out["winner"] == "a" and "fallback" in out["how"]
    c = _summary(tmp_path, "c", [(0.7, 0.2), (0.6, -0.01)])
    assert pd.pilot([c])["decision"] == "owner"
    d = _summary(tmp_path, "d", [(0.7, 0.2), (0.45, 0.1)])
    assert pd.pilot([d])["decision"] == "owner"


def test_refuses_string_rows_and_missing(tmp_path):
    f = tmp_path / "old.json"
    f.write_text(json.dumps({"name": "x", "tools": [["t", "+1.0 [..]", "PASS"]]}))
    with pytest.raises(SystemExit):
        pd.pilot([str(f)])
    with pytest.raises(SystemExit):
        pd.pilot([str(tmp_path / "absent.json")])
    g = json.loads(Path(_summary(tmp_path, "m", [(2, 1), (2, 1)])).read_text())
    g["missing_tools"] = ["senter"]
    (tmp_path / "m.json").write_text(json.dumps(g))
    with pytest.raises(SystemExit):
        pd.pilot([str(tmp_path / "m.json")])


def _routed(tmp, s):
    d = tmp / f"r{s}"
    d.mkdir()
    (d / "routed.json").write_text(json.dumps({"seed": s}))
    return str(d)


def test_pretest_pass_and_fail(tmp_path):
    seeds = [f"{s}:{_routed(tmp_path, s)}:{_summary(tmp_path, f's{s}', lv)}:/u{s}"
             for s, lv in ((0, [(1.2, 0.3), (0.8, 0.1)]), (1, [(1.5, 0.6), (1.3, 0.4)]),
                           (2, [(1.1, 0.2), (1.0, 0.1)]))]
    out = pd.pretest("n", seeds)
    assert out["pretest_rule"] == "PASS"     # anyseg mean 1.033 >= 1.0
    assert out["seeds"]["1"]["routed_json_sha256"]
    seeds2 = [f"{s}:{tmp_path / f'r{s}'}:{_summary(tmp_path, f't{s}', lv)}:/u{s}"
              for s, lv in ((0, [(1.2, 0.3), (0.8, 0.1)]), (1, [(1.5, 0.6), (1.0, 0.4)]),
                            (2, [(1.1, 0.2), (1.0, 0.1)]))]
    assert pd.pretest("n", seeds2)["pretest_rule"] == "FAIL"   # anyseg mean 0.933
    seeds3 = [f"{s}:{tmp_path / f'r{s}'}:{_summary(tmp_path, f'u{s}', [(2, 1), (2, 1)], sac=-0.25 if s == 2 else 0)}:/u{s}"
              for s in (0, 1, 2)]
    assert pd.pretest("n", seeds3)["pretest_rule"] == "FAIL"   # seed 2 sacrene
