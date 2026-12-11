"""Tests for the routed system's macros (make_numbers.routed_macros).

A synthetic tree with hand-chosen values: four tools (two faster than the
routed system, one slower, one faster only on the clean side of a seed
loss), three seeds of tools-gate and compare files, and the timing_punct
records.  No real result file is read.
"""
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "paper"))

import make_numbers  # noqa: E402

PUNKT = "tool:punkt:pretrained:nltk-3.10.4"
SENTER = "tool:spacy:senter:spacy-3.8.18"
ANYSEG = "tool:anyseg:default:anyseg-0.5.0"
RAZDEL = "tool:razdel:default:razdel-0.5.0"
UDPIPE = "tool:udpipe:tokenize:ufal.udpipe-1.4.0.1"

# label, system, timing id, 1-thread chars/s (routed: 100,000)
TOOLS = [("Punkt", PUNKT, "tool__punkt__pretrained__t1", 2_000_000),
         ("spaCy senter", SENTER, "tool__spacy__senter__t1", 240_000),
         ("anySeg", ANYSEG, "tool__anyseg__default__t1", 50_000_000),
         ("Razdel", RAZDEL, "tool__razdel__default__t1", 8_000_000),
         ("UDPipe", UDPIPE, "tool__udpipe__tokenize__t1", 80_000)]

# per seed, per tool: clean (point, ci_low, ci_high) and corrupted point
# (fractions, routed minus tool).  Seed 2 loses to anySeg on clean text;
# UDPipe is slower, so its clean loss in seed 0 does not count.
CLEAN = {
    0: {PUNKT: (0.015, 0.012, 0.018), SENTER: (0.018, 0.014, 0.022),
        ANYSEG: (0.012, 0.003, 0.021), RAZDEL: (0.060, 0.040, 0.080),
        UDPIPE: (-0.05, -0.06, -0.04)},
    1: {PUNKT: (0.013, 0.010, 0.016), SENTER: (0.020, 0.016, 0.024),
        ANYSEG: (0.010, 0.001, 0.019), RAZDEL: (0.055, 0.035, 0.075),
        UDPIPE: (0.01, 0.00, 0.02)},
    2: {PUNKT: (0.014, 0.011, 0.017), SENTER: (0.019, 0.015, 0.023),
        ANYSEG: (-0.002, -0.011, 0.007), RAZDEL: (0.058, 0.038, 0.078),
        UDPIPE: (0.01, 0.00, 0.02)},
}
NLANGS = {PUNKT: 19, SENTER: 7, ANYSEG: 2, RAZDEL: 1, UDPIPE: 60}
CORR = 0.30   # every corrupted point (and ci_low 0.25)

# per seed: vs SaT (clean, corrupted) and vs the current student
SAT = {0: ((0.85, -0.06), (0.45, -0.20)), 1: ((0.84, -0.07), (0.44, -0.21)),
       2: ((0.86, -0.05), (0.46, -0.19))}
STU = {0: ((0.030, 0.028, 0.032), (0.000, -0.001, 0.001)),
       1: ((0.025, 0.023, 0.027), (0.001, 0.000, 0.002)),
       2: ((0.035, 0.033, 0.037), (-0.001, -0.002, 0.000))}


def _write(path: Path, doc) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf-8")


def _cmp(point, ci_low, ci_high, macro_a=0.5, macro_b=0.5):
    return {"macro_a": macro_a, "macro_b": macro_b, "point": point,
            "ci_low": ci_low, "ci_high": ci_high}


def _tree(tmp: Path, seeds=(0, 1, 2), routed_cps=100_000.0,
          drop_tool=None) -> Path:
    _write(tmp / "paper/tables_config_final.json", {"config": {
        "corrupted_variant": "corrupted",
        "figures": {"pareto": {"tools": [
            {"label": lab, "kind": "rules", "system": sid, "timing_t1": tid}
            for lab, sid, tid, _ in TOOLS]}}}})
    for _, _, tid, cps in TOOLS:
        _write(tmp / make_numbers.TIMING_D31 / f"{tid}.json",
               {"chars_per_s_median": cps})
    tp = tmp / make_numbers.TIMING_PUNCT
    stu = make_numbers.STUDENT_TIMING
    for cid, cps, rss in (
            ("routed__final-cleanonly48k-s0__fp32__t1", routed_cps, 720_000),
            ("routed__final-cleanonly48k-s0__fp32__t4", 200_000.0, 720_000),
            (f"{stu}__t1", 101_000.0, 588_000),
            (f"{stu}__t4", 202_000.0, 588_000)):
        _write(tp / f"{cid}.json",
               {"chars_per_s_median": cps, "peak_rss_kb": rss})
    for s in seeds:
        n = f"final-cleanonly48k-s{s}"
        rows = [{"tool": sid, "n_langs": NLANGS[sid],
                 "clean": _cmp(*CLEAN[s][sid]),
                 "corrupted": _cmp(CORR, 0.25, 0.35)}
                for _, sid, _, _ in TOOLS if sid != drop_tool]
        _write(tmp / make_numbers.FINAL_TOOLS_DIR / f"{n}__tools_gate.json",
               {"rows": rows})
        (cm, cp), (km, kp) = SAT[s]
        _write(tmp / make_numbers.FINAL_COMPARE_DIR
               / f"{n}__vs__sat-3l-sm_fp32.json",
               {"variants": {"clean": _cmp(cp, cp - 0.01, cp + 0.01, cm),
                             "corrupted": _cmp(kp, kp - 0.01, kp + 0.01, km)}})
        c, k = STU[s]
        _write(tmp / make_numbers.FINAL_COMPARE_DIR
               / f"{n}__vs__current_student.json",
               {"variants": {"clean": _cmp(*c), "corrupted": _cmp(*k)}})
    return tmp


def _values(root: Path) -> dict:
    return {m.name: m.value for m in make_numbers.routed_macros(root)}


def test_three_seeds_values(tmp_path):
    v = _values(_tree(tmp_path))
    # faster than 100,000: Punkt, senter, anySeg, Razdel (not UDPipe)
    assert v["RoutedFasterCount"] == "4"
    # seed 2 loses to anySeg on clean text; corrupted wins everywhere
    assert v["RoutedSeedsCleanFrontier"] == "2"
    assert v["RoutedSeedsCorrFrontier"] == "3"
    assert v["RoutedCleanLeadMin"] == "$-$0.20"
    assert v["RoutedCleanLeadMax"] == "$+$6.00"
    assert v["RoutedCleanCiLowMin"] == "$-$1.10"
    assert v["RoutedCorrLeadMin"] == "$+$30.00"
    assert v["RoutedCorrCiLowMin"] == "$+$25.00"
    assert v["RoutedPunktLeadMin"] == "$+$1.30"
    assert v["RoutedPunktLeadMax"] == "$+$1.50"
    assert v["RoutedPunktCiLowMin"] == "$+$1.00"
    assert v["RoutedPunktLangs"] == "19"
    assert v["RoutedSenterLeadMin"] == "$+$1.80"
    assert v["RoutedAnysegLeadMin"] == "$-$0.20"
    assert v["RoutedAnysegLeadMax"] == "$+$1.20"
    assert v["RoutedAnysegCiLowMin"] == "$-$1.10"
    assert v["RoutedAnysegLangs"] == "2"
    assert v["RoutedRazdelLangs"] == "1"
    assert v["RoutedCleanMean"] == "85.00"
    assert v["RoutedCorrMean"] == "45.00"
    assert v["RoutedSatCleanDiffMean"] == "$-$6.00"
    assert v["RoutedSatCorrDiffMean"] == "$-$20.00"
    assert v["RoutedVsStudentCleanMin"] == "$+$2.50"
    assert v["RoutedVsStudentCleanMax"] == "$+$3.50"
    assert v["RoutedVsStudentCleanCiLowMin"] == "$+$2.30"
    assert v["RoutedVsStudentCorrMin"] == "$-$0.10"
    assert v["RoutedVsStudentCorrCiLowMin"] == "$-$0.20"
    assert v["RoutedVsStudentCorrCiHighMax"] == "$+$0.20"
    assert v["RoutedSpeedOne"] == "100{,}000"
    assert v["RoutedSpeedFour"] == "200{,}000"
    assert v["RoutedStudentSpeedOne"] == "101{,}000"
    assert v["RouterCostPctOne"] == "1.0"
    assert v["RouterCostPctFour"] == "1.0"
    assert v["RoutedRssMb"] == "703"
    assert v["RoutedStudentRssMb"] == "574"


def test_macro_names_are_letters_and_unique(tmp_path):
    ms = make_numbers.routed_macros(_tree(tmp_path))
    names = [m.name for m in ms]
    assert len(names) == len(set(names))
    assert all(n.isalpha() for n in names)
    assert all(m.source and m.topic for m in ms)


def test_missing_seed_emits_nothing(tmp_path, capsys):
    assert make_numbers.routed_macros(_tree(tmp_path, seeds=(0, 1))) == []
    assert "no routed macros" in capsys.readouterr().err


def test_speed_within_ten_percent_raises(tmp_path):
    # UDPipe at 80,000 against a routed system at 85,000: too close
    with pytest.raises(ValueError, match="within 10%"):
        make_numbers.routed_macros(_tree(tmp_path, routed_cps=85_000.0))


def test_faster_tool_missing_from_gate_raises(tmp_path):
    with pytest.raises(ValueError, match="no row"):
        make_numbers.routed_macros(_tree(tmp_path, drop_tool=SENTER))
