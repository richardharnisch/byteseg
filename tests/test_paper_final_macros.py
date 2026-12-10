"""Tests for the final-test macros (make_numbers.final_test_macros).

A synthetic results tree with hand-chosen values (three seeds, three
tools), hand-computed macro values, the three input states (0, 2 and 3
seeds; plus a seed whose tools gate is missing) and every ValueError the
section raises.  No real result file is read.
"""
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "paper"))

import make_numbers  # noqa: E402

PUNKT = "tool:punkt:pretrained:nltk-3.10.4"
ANYSEG = "tool:anyseg:default:anyseg-0.5.0"
SYNTOK = "tool:syntok:default:syntok-1.4.4"

LANGS = ("en", "de", "fr")

# per seed: clean and corrupted variant of the compare file (fractions)
# and the export's threshold; SaT is 0.90 clean / 0.80 corrupted
SEEDS = {
    0: {"clean": {"macro_a": 0.86, "macro_b": 0.90,
                  "point": -0.04, "ci_low": -0.045, "ci_high": -0.035},
        "corr": {"macro_a": 0.72, "macro_b": 0.80,
                 "point": -0.06, "ci_low": -0.07, "ci_high": -0.05},
        "thr": 0.25},
    1: {"clean": {"macro_a": 0.88, "macro_b": 0.90,
                  "point": -0.02, "ci_low": -0.025, "ci_high": -0.015},
        "corr": {"macro_a": 0.74, "macro_b": 0.80,
                 "point": -0.04, "ci_low": -0.05, "ci_high": -0.03},
        "thr": 0.30},
    2: {"clean": {"macro_a": 0.90, "macro_b": 0.90,
                  "point": -0.03, "ci_low": -0.035, "ci_high": -0.025},
        "corr": {"macro_a": 0.76, "macro_b": 0.80,
                 "point": -0.05, "ci_low": -0.06, "ci_high": -0.04},
        "thr": 0.35},
}

# per tool: display label, n_langs, clean/corrupted macro_b and the
# per-seed (point, ci_low, ci_high) of the student-minus-tool difference.
# punkt is the best tool by clean macro_b and is beaten everywhere; anySeg
# covers 2 languages and ties the student on clean (its CI contains 0);
# syntok is beaten on clean in every seed but the student LOSES to it on
# corrupted text in seed 0.
TOOLS = {
    PUNKT: {"label": "Punkt", "n_langs": 81,
            "clean_b": 0.70, "corr_b": 0.40,
            "clean": [(0.15, 0.10, 0.20), (0.16, 0.11, 0.21),
                      (0.17, 0.12, 0.22)],
            "corrupted": [(0.30, 0.25, 0.35)] * 3},
    ANYSEG: {"label": "anySeg", "n_langs": 2,
             "clean_b": 0.60, "corr_b": 0.35,
             "clean": [(0.02, -0.01, 0.05)] * 3,
             "corrupted": [(0.02, 0.005, 0.035)] * 3},
    SYNTOK: {"label": "Syntok", "n_langs": 40,
             "clean_b": 0.55, "corr_b": 0.45,
             "clean": [(0.05, 0.02, 0.08)] * 3,
             "corrupted": [(-0.01, -0.03, -0.005),
                           (0.01, -0.005, 0.03), (0.01, -0.005, 0.03)]},
}

LABELS_CONFIG = {"config": {"tables": {"tools": {"labels": {
    sid: spec["label"] for sid, spec in TOOLS.items()}}}}}

# the hand-computed macro values of the complete three-seed tree
EXPECTED = {
    # per seed
    "TestSeedZeroClean": "86.00", "TestSeedZeroCorr": "72.00",
    "TestSeedZeroCleanDiff": "$-$4.00", "TestSeedZeroCleanLo": "$-$4.50",
    "TestSeedZeroCleanHi": "$-$3.50", "TestSeedZeroCorrDiff": "$-$6.00",
    "TestSeedZeroCorrLo": "$-$7.00", "TestSeedZeroCorrHi": "$-$5.00",
    "TestSeedZeroThr": "0.25",
    "TestSeedOneClean": "88.00", "TestSeedOneCorr": "74.00",
    "TestSeedOneCleanDiff": "$-$2.00", "TestSeedOneCleanLo": "$-$2.50",
    "TestSeedOneCleanHi": "$-$1.50", "TestSeedOneCorrDiff": "$-$4.00",
    "TestSeedOneCorrLo": "$-$5.00", "TestSeedOneCorrHi": "$-$3.00",
    "TestSeedOneThr": "0.30",
    "TestSeedTwoClean": "90.00", "TestSeedTwoCorr": "76.00",
    "TestSeedTwoCleanDiff": "$-$3.00", "TestSeedTwoCleanLo": "$-$3.50",
    "TestSeedTwoCleanHi": "$-$2.50", "TestSeedTwoCorrDiff": "$-$5.00",
    "TestSeedTwoCorrLo": "$-$6.00", "TestSeedTwoCorrHi": "$-$4.00",
    "TestSeedTwoThr": "0.35",
    # aggregates over the seeds
    "TestNumLangs": "3", "TestSatClean": "90.00", "TestSatCorr": "80.00",
    "TestStudentClean": "88.00", "TestStudentCorr": "74.00",
    # population sd of 86/88/90 (and 72/74/76) points: sqrt(8/3) = 1.63
    "TestStudentCleanSd": "1.63", "TestStudentCorrSd": "1.63",
    "TestCleanDiffMean": "$-$3.00", "TestCorrDiffMean": "$-$5.00",
    "TestCleanLoMin": "$-$4.50", "TestCleanHiMax": "$-$1.50",
    "TestCorrLoMin": "$-$7.00", "TestCorrHiMax": "$-$3.00",
    # tools
    "TestToolsCount": "3", "TestToolsBeatClean": "2",
    "TestToolsBeatCorr": "2", "TestToolsLoseClean": "0",
    "TestToolsLoseCorr": "1", "TestToolsTieCleanNames": "anySeg",
    "TestToolsLoseCorrNames": "Syntok",
    "TestToolsBeatCleanNames": "Punkt and Syntok",
    "TestToolsLoseCleanNames": "none",
    "TestToolsBeatCorrMarginMin": "2",
    # no cell records in the synthetic tree: no tool is marked contaminated
    "TestToolsComparableCount": "3", "TestToolsBeatCleanComparable": "2",
    "TestToolsLoseCleanComparable": "0",
    "TestBestTool": "Punkt", "TestBestToolClean": "70.00",
    "TestBestToolDiffMean": "$+$16.00", "TestBestToolLoMin": "$+$10.00",
    "TestBestToolHiMax": "$+$22.00", "TestBestToolLangs": "81",
    "TestAnysegDiffMean": "$+$2.00", "TestAnysegLoMin": "$-$1.00",
    "TestAnysegHiMax": "$+$5.00", "TestAnysegLangs": "2",
}


# ------------------------------------------------------------------ fixtures
def _write_json(path: Path, doc) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf-8")


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _compare_path(tmp_path: Path, seed: int) -> Path:
    return (tmp_path / "results/final/compare" /
            f"p2-hash-t3l-s{seed}__vs__sat-3l-sm_fp32.json")


def _gate_path(tmp_path: Path, seed: int) -> Path:
    return (tmp_path / "results/final/compare/tools" /
            f"p2-hash-t3l-s{seed}__tools_gate.json")


def _export_path(tmp_path: Path, seed: int) -> Path:
    return tmp_path / "results/phase2/exports" / f"p2-hash-t3l-s{seed}" / "student.json"


def _gate_doc(seed: int) -> dict:
    rows = []
    for sid, spec in TOOLS.items():
        row = {"tool": sid, "langs": list(LANGS), "n_langs": spec["n_langs"]}
        for vname, bkey in (("clean", "clean_b"), ("corrupted", "corr_b")):
            point, lo, hi = spec[vname][seed]
            row[vname] = {"macro_a": 0.85, "macro_b": spec[bkey],
                          "point": point, "ci_low": lo, "ci_high": hi}
        rows.append(row)
    return {"student": f"bytestudent:...p2-hash-t3l-s{seed}",
            "tag": f"p2-hash-t3l-s{seed}", "split": "test", "rows": rows}


def build_tree(tmp_path: Path, seeds=(0, 1, 2), gates=(0, 1, 2)) -> None:
    """The synthetic final-evaluation tree: compare files, tools gates and
    exports for the chosen seeds, plus the test split's tables control file
    (the tools' display-name map the tables render)."""
    for seed in seeds:
        s = SEEDS[seed]
        cells = [[lang, ds, "clean"] for lang in LANGS
                 for ds in ("ud", "opus100")]
        xcells = [[lang, ds, "corrupted"] for lang in LANGS
                  for ds in ("ud", "opus100")]
        _write_json(_compare_path(tmp_path, seed), {
            "a": f"bytestudent:...p2-hash-t3l-s{seed}",
            "b": "fastsat:sat-3l-sm:s256:fp32", "split": "test",
            "variants": {"clean": {**s["clean"], "cells": cells},
                         "corrupted": {**s["corr"], "cells": xcells}}})
        _write_json(_export_path(tmp_path, seed), {"threshold": s["thr"]})
        if seed in gates:
            _write_json(_gate_path(tmp_path, seed), _gate_doc(seed))
    _write_json(tmp_path / "paper/tables_config_final.json", LABELS_CONFIG)


def macros_of(tmp_path: Path) -> dict[str, str]:
    return {m.name: m.value
            for m in make_numbers.final_test_macros(tmp_path)}


def _seed_macros(*words: str) -> set[str]:
    """The per-seed macro names of the given seeds out of EXPECTED."""
    return {n for n in EXPECTED
            if n.startswith(tuple(f"TestSeed{w}" for w in words))}


def _row(doc: dict, sid: str) -> dict:
    return next(r for r in doc["rows"] if r["tool"] == sid)


# ------------------------------------------------------------------- states
def test_absent_state_emits_nothing(tmp_path, capsys):
    assert make_numbers.final_test_macros(tmp_path) == []
    assert capsys.readouterr().err == "final test results absent (0 of 3 seeds)\n"


def test_two_seeds_state_per_seed_only(tmp_path, capsys):
    build_tree(tmp_path, seeds=(0, 1), gates=(0, 1))
    macros = macros_of(tmp_path)
    want = _seed_macros("Zero", "One")
    assert set(macros) == want
    assert all(macros[n] == EXPECTED[n] for n in want)
    assert capsys.readouterr().err == "final test results incomplete (2 of 3 seeds)\n"


def test_three_seeds_all_macros(tmp_path, capsys):
    build_tree(tmp_path)
    collected = make_numbers.final_test_macros(tmp_path)
    macros = {m.name: m.value for m in collected}
    assert macros == EXPECTED
    # every macro's recorded source file exists (check_numbers' gate 3)
    for m in collected:
        assert (tmp_path / m.source).is_file(), m.source
    # the cross-seed macros name the other seeds' files in their key
    keys = {m.name: m.key for m in collected}
    assert "p2-hash-t3l-s1__vs__sat-3l-sm_fp32.json" in keys["TestStudentClean"]
    assert "p2-hash-t3l-s2__vs__sat-3l-sm_fp32.json" in keys["TestStudentClean"]
    assert "p2-hash-t3l-s2__tools_gate.json" in keys["TestBestToolClean"]
    # the complete state is silent on stderr
    assert capsys.readouterr().err == ""


def test_missing_gate_state_per_seed_only(tmp_path, capsys):
    build_tree(tmp_path, gates=(0, 1))
    macros = macros_of(tmp_path)
    want = _seed_macros("Zero", "One", "Two")
    assert set(macros) == want
    assert all(macros[n] == EXPECTED[n] for n in want)
    assert capsys.readouterr().err == \
        "final test tools gate incomplete (2 of 3 seeds)\n"


# --------------------------------------------------------------- the sd
def test_make_tables_sd_is_the_population_sd():
    """The imported _sd is the population sd (hand-computed), and exactly
    0.0 for one value or equal values."""
    import make_tables

    fracs = [SEEDS[k]["clean"]["macro_a"] for k in (0, 1, 2)]
    m = sum(fracs) / len(fracs)
    hand = (sum((v - m) ** 2 for v in fracs) / len(fracs)) ** 0.5
    assert make_tables._sd(fracs) == pytest.approx(hand)
    assert make_tables._sd([0.5]) == 0.0
    assert make_tables._sd([0.5, 0.5, 0.5]) == 0.0


def test_student_sd_macro_uses_make_tables_sd(tmp_path):
    import make_tables

    build_tree(tmp_path)
    macros = macros_of(tmp_path)
    for vname, suffix in (("clean", "CleanSd"), ("corr", "CorrSd")):
        fracs = [SEEDS[k][vname]["macro_a"] for k in (0, 1, 2)]
        assert macros[f"TestStudent{suffix}"] == make_numbers.fmt_float(
            100 * make_tables._sd(fracs), 2)


# ------------------------------------------------------------ ValueError
def test_language_count_mismatch_raises(tmp_path):
    build_tree(tmp_path)
    p = _compare_path(tmp_path, 2)
    doc = _load(p)
    doc["variants"]["clean"]["cells"].append(["xx", "ud", "clean"])
    _write_json(p, doc)
    with pytest.raises(ValueError, match="language counts"):
        make_numbers.final_test_macros(tmp_path)


def test_sat_clean_disagreement_raises(tmp_path):
    build_tree(tmp_path)
    p = _compare_path(tmp_path, 1)
    doc = _load(p)
    doc["variants"]["clean"]["macro_b"] = 0.9001
    _write_json(p, doc)
    with pytest.raises(ValueError, match="clean macro F1 differs"):
        make_numbers.final_test_macros(tmp_path)


def test_sat_corrupted_disagreement_raises(tmp_path):
    build_tree(tmp_path)
    p = _compare_path(tmp_path, 2)
    doc = _load(p)
    doc["variants"]["corrupted"]["macro_b"] = 0.8001
    _write_json(p, doc)
    with pytest.raises(ValueError, match="corrupted macro F1 differs"):
        make_numbers.final_test_macros(tmp_path)


def test_tool_set_mismatch_raises(tmp_path):
    build_tree(tmp_path)
    p = _gate_path(tmp_path, 2)
    doc = _load(p)
    doc["rows"] = [r for r in doc["rows"] if r["tool"] != SYNTOK]
    _write_json(p, doc)
    with pytest.raises(ValueError, match="same tools"):
        make_numbers.final_test_macros(tmp_path)


def test_best_tool_macro_disagreement_raises(tmp_path):
    build_tree(tmp_path)
    p = _gate_path(tmp_path, 2)
    doc = _load(p)
    _row(doc, PUNKT)["clean"]["macro_b"] = 0.71
    _write_json(p, doc)
    with pytest.raises(ValueError, match="best tool"):
        make_numbers.final_test_macros(tmp_path)


def test_gate_error_row_raises(tmp_path):
    build_tree(tmp_path)
    p = _gate_path(tmp_path, 1)
    doc = _load(p)
    _row(doc, SYNTOK)["error"] = "compare.py exit 1"
    _write_json(p, doc)
    with pytest.raises(ValueError, match="error row"):
        make_numbers.final_test_macros(tmp_path)


def test_dev_style_sacrene_gate_refused(tmp_path):
    """A dev-style gate row (variant 'sacrene') has no 'corrupted' entry;
    only the test split's 'corrupted' build is accepted."""
    build_tree(tmp_path)
    p = _gate_path(tmp_path, 0)
    doc = _load(p)
    row = _row(doc, PUNKT)
    row["sacrene"] = row.pop("corrupted")
    _write_json(p, doc)
    with pytest.raises(ValueError, match="missing key 'corrupted'"):
        make_numbers.final_test_macros(tmp_path)


def test_missing_labels_config_raises(tmp_path):
    build_tree(tmp_path)
    (tmp_path / "paper/tables_config_final.json").unlink()
    with pytest.raises(ValueError, match="control file not found"):
        make_numbers.final_test_macros(tmp_path)


# ------------------------------------------------------------- name lists
def test_rendered_lines_parse_like_check_numbers(tmp_path):
    """The section's macros must render into numbers.tex lines the checker
    can parse back (name, value, source, key round-trip)."""
    import check_numbers

    build_tree(tmp_path)
    collected = make_numbers.final_test_macros(tmp_path)
    text = make_numbers.render_numbers_tex(collected)
    parsed = check_numbers.parse_numbers_tex(text, tmp_path / "numbers.tex")
    assert set(parsed) == set(EXPECTED)
    for m in collected:
        value, source, key = parsed[m.name]
        assert value == m.value
        assert source == m.source
        assert key == m.key


def test_no_tie_and_no_loss_names_are_none(tmp_path):
    build_tree(tmp_path)
    for seed in (0, 1, 2):
        p = _gate_path(tmp_path, seed)
        doc = _load(p)
        for row in doc["rows"]:
            for vname in ("clean", "corrupted"):
                row[vname] = {"macro_a": 0.85, "macro_b": row[vname]["macro_b"],
                              "point": 0.05, "ci_low": 0.02, "ci_high": 0.08}
        _write_json(p, doc)
    macros = macros_of(tmp_path)
    assert macros["TestToolsTieCleanNames"] == "none"
    assert macros["TestToolsLoseCorrNames"] == "none"
    assert macros["TestToolsBeatClean"] == "3"
    assert macros["TestToolsBeatCorr"] == "3"
    assert macros["TestToolsLoseClean"] == "0"
    assert macros["TestToolsLoseCorr"] == "0"


def test_display_name_falls_back_to_system_id(tmp_path):
    """The display names come from the tables' labels map, with the tables'
    own fallback to the raw system id for a tool it does not label."""
    build_tree(tmp_path)
    cfg = tmp_path / "paper/tables_config_final.json"
    doc = _load(cfg)
    doc["config"]["tables"]["tools"]["labels"].pop(ANYSEG)
    _write_json(cfg, doc)
    assert macros_of(tmp_path)["TestToolsTieCleanNames"] == ANYSEG


def test_clean_losing_tools_range(tmp_path):
    """A tool the student loses to on clean text in some seed gets named,
    and the deficit range covers the seed means of every such tool."""
    build_tree(tmp_path)
    for seed in (0, 1, 2):
        path = _gate_path(tmp_path, seed)
        doc = _load(path)
        _row(doc, ANYSEG)["clean"].update(
            point=-0.01 - 0.01 * seed, ci_low=-0.03, ci_high=-0.005)
        _row(doc, SYNTOK)["clean"].update(
            point=-0.04, ci_low=-0.06, ci_high=-0.02)
        _write_json(path, doc)
    m = macros_of(tmp_path)
    assert m["TestToolsLoseCleanNames"] == "anySeg and Syntok"
    assert m["TestToolsBeatCleanNames"] == "Punkt"
    assert m["TestToolsLoseCleanGapMin"] == "2"   # anySeg mean, unsigned
    assert m["TestToolsLoseCleanGapMax"] == "4"   # Syntok, unsigned


def test_tool_names_are_tex_escaped(tmp_path):
    """A display label with an underscore reaches the prose escaped."""
    build_tree(tmp_path)
    cfg = tmp_path / "paper/tables_config_final.json"
    doc = _load(cfg)
    doc["config"]["tables"]["tools"]["labels"][PUNKT] = "spaCy xx_sent_ud"
    _write_json(cfg, doc)
    m = macros_of(tmp_path)
    assert m["TestBestTool"] == "spaCy xx\\_sent\\_ud"
    assert "spaCy xx\\_sent\\_ud" in m["TestToolsBeatCleanNames"]
