"""make_numbers.ablation_macros (D40 ablations, D41 seed replicates),
gold_decontam_macros and compute_budget_macros, from synthetic files (no
real results)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "paper"))

import make_numbers  # noqa: E402

G1 = Path("results/phase1/g1")


def _write(root: Path, a: str, b: str, clean: float, noisy: float) -> None:
    doc = {"a": f"bytestudent:{a}", "b": f"bytestudent:{b}", "split": "dev",
           "variants": {
               "clean": {"point": clean, "ci_low": clean - 0.002,
                         "ci_high": clean + 0.002},
               "sacrene": {"point": noisy, "ci_low": noisy - 0.004,
                           "ci_high": noisy + 0.004}}}
    path = root / G1 / f"{a}__vs__{b}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf-8")


def _by_name(macros):
    return {m.name: m for m in macros}


def test_absent_runs_emit_nothing(tmp_path):
    assert make_numbers.ablation_macros(tmp_path) == []


def test_present_pairs_and_replicate_mean(tmp_path):
    _write(tmp_path, "abl-views-clean", "byte-4x-hash-t3l-d35", -0.0021, -0.1234)
    _write(tmp_path, "abl-deep", "byte-w120-t3l-d35", 0.0010, 0.0050)
    _write(tmp_path, "byte-4x-hash-t3l-d35", "byte-4x-t3l-d35", 0.0400, 0.1600)
    _write(tmp_path, "rep-hash-s1", "rep-base-s1", 0.0380, 0.1500)
    m = _by_name(make_numbers.ablation_macros(tmp_path))
    assert m["AblViewsClean"].value == "$-$0.21"
    assert m["AblViewsNoisy"].value == "$-$12.34"
    assert m["AblViewsNoisyLo"].value == "$-$12.74"
    assert m["AblDeepCleanHi"].value == "$+$0.30"
    assert m["AblViewsClean"].source == \
        "results/phase1/g1/abl-views-clean__vs__byte-4x-hash-t3l-d35.json"
    # one replicate only: no mean yet
    assert "RepHashGainMeanClean" not in m
    assert m["RepHashGainOneClean"].value == "$+$3.80"
    _write(tmp_path, "rep-hash-s2", "rep-base-s2", 0.0420, 0.1700)
    m = _by_name(make_numbers.ablation_macros(tmp_path))
    assert m["RepHashGainMeanClean"].value == "$+$4.00"
    assert m["RepHashGainMinNoisy"].value == "$+$15.00"
    assert m["RepHashGainMaxNoisy"].value == "$+$17.00"
    assert m["RepHashGainMeanNoisy"].source == \
        "results/phase1/g1/byte-4x-hash-t3l-d35__vs__byte-4x-t3l-d35.json"
    for macro in m.values():
        assert make_numbers.MACRO_NAME_RE.match(macro.name), macro.name


def test_gold_decontam_macros(tmp_path):
    man = tmp_path / make_numbers.FINAL_MANIFEST
    man.parent.mkdir(parents=True)
    def lang(read, ex, ng):
        return {"gold": {"files": ["x.conllu"], "decontam": {
            "sentences_read": read, "dropped_exact": ex,
            "dropped_ngram": ng, "kept": read - ex - ng}}}
    man.write_text(json.dumps({"langs": {
        "en": lang(1000, 1, 1), "zh": lang(100, 0, 3),
        "am": {"gold": {"files": []}}}}), encoding="utf-8")
    m = _by_name(make_numbers.gold_decontam_macros(tmp_path))
    assert m["GoldLangs"].value == "2"
    assert m["GoldSentencesRead"].value == "1{,}100"
    assert m["GoldDropped"].value == "5"
    assert m["GoldDroppedPct"].value == "0.45"
    assert m["GoldDroppedMaxPct"].value == "3"
    assert m["GoldDroppedMaxLang"].value == "Chinese"


def test_compute_budget_macros(tmp_path):
    assert make_numbers.compute_budget_macros(tmp_path) == []
    b = tmp_path / make_numbers.COMPUTE_BUDGET
    b.parent.mkdir(parents=True)
    b.write_text(json.dumps({"gpu_hours": 21.6, "cpu_core_hours": 70.4}),
                 encoding="utf-8")
    m = _by_name(make_numbers.compute_budget_macros(tmp_path))
    assert m["ComputeGpuHours"].value == "22"
    assert m["ComputeCpuCoreHours"].value == "70"


def test_student_profile_macro(tmp_path):
    assert make_numbers.student_profile_macros(tmp_path) == []
    p = tmp_path / make_numbers.STUDENT_PROFILE
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps({"threads": 1, "model_share_median": 0.9792}),
                 encoding="utf-8")
    m = _by_name(make_numbers.student_profile_macros(tmp_path))
    assert m["StudentModelSharePct"].value == "98"
    p.write_text(json.dumps({"threads": 4, "model_share_median": 0.93}),
                 encoding="utf-8")
    import pytest
    with pytest.raises(ValueError):
        make_numbers.student_profile_macros(tmp_path)


def test_deep_cost_macros(tmp_path):
    assert make_numbers.deep_cost_macros(tmp_path) == []
    for rel, arch in ((make_numbers.DEEP_EXPORT,
                       {"dim": 16, "width": 96, "dilations": list(range(11))}),
                      (make_numbers.WIDE_EXPORT,
                       {"dim": 16, "width": 120, "dilations": list(range(7))})):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"arch": arch}), encoding="utf-8")
    m = _by_name(make_numbers.deep_cost_macros(tmp_path))
    # 16*96 + 11*3*96^2 + 96 = 305,760; 16*120 + 7*3*120^2 + 120 = 304,440
    assert m["AblDeepBlocks"].value == "11"
    assert m["AblDeepWidth"].value == "96"
    assert m["WideBlocks"].value == "7"
    assert m["AblDeepMacPct"].value == "$+$0.4"


def test_onel_macros(tmp_path):
    """Student vs sat-1l-sm: ranges over the three seeds' compare files and
    the speed ratio of the released seed; nothing without all three."""
    assert make_numbers.onel_macros(tmp_path) == []
    pts = {"clean": [0.0003, -0.0063, -0.0013],
           "corrupted": [0.0274, 0.0291, 0.0247]}
    for s in range(3):
        p = tmp_path / make_numbers._onel_compare_rel(s)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"variants": {
            k: {"point": pts[k][s], "ci_low": pts[k][s] - 0.002,
                "ci_high": pts[k][s] + 0.002} for k in pts}}),
            encoding="utf-8")
    t = tmp_path / make_numbers.TIMING_D31
    t.mkdir(parents=True)
    for cid, cps in ((make_numbers.ONEL_TIMING[1], 20000.0),
                     (make_numbers.ONEL_TIMING[4], 40000.0),
                     (f"{make_numbers.STUDENT_TIMING}__t1", 106000.0),
                     (f"{make_numbers.STUDENT_TIMING}__t4", 224000.0)):
        (t / f"{cid}.json").write_text(json.dumps(
            {"chars_per_s_median": cps}), encoding="utf-8")
    m = _by_name(make_numbers.onel_macros(tmp_path))
    assert m["TestOneLCleanDiffMin"].value == "$-$0.63"
    assert m["TestOneLCleanDiffMax"].value == "$+$0.03"
    assert m["TestOneLCleanLoMin"].value == "$-$0.83"
    assert m["TestOneLCorrDiffMin"].value == "$+$2.47"
    assert m["TestOneLCorrLoMin"].value == "$+$2.27"
    assert m["StudentSpeedupOverOneLOneThread"].value == "5.3"
    assert m["StudentSpeedupOverOneLFourThread"].value == "5.6"
    assert m["OneLOneThreadCps"].value == "20{,}000"
    assert m["TestOneLCleanAbsMax"].value == "0.63"


def test_stride_macros(tmp_path):
    assert make_numbers.stride_macros(tmp_path) == []
    p = tmp_path / make_numbers.STRIDE_COMPARE
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps({"variants": {
        "clean": {"point": 0.0021, "ci_low": 0.0005, "ci_high": 0.0040},
        "sacrene": {"point": -0.0010, "ci_low": -0.0030, "ci_high": 0.0011}}}),
        encoding="utf-8")
    m = _by_name(make_numbers.stride_macros(tmp_path))
    assert m["StrideSixtyFourClean"].value == "$+$0.21"
    assert m["StrideSixtyFourNoisyLo"].value == "$-$0.30"
