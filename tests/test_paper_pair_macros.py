"""The macros of the two-model system next to the single student
(make_numbers.pair_macros): each value the paper quotes is recomputed here
from the committed result files by independent code and compared with the
generated macro.  The tests read committed files only; no model runs.
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "paper"))

import make_numbers  # noqa: E402

CELLS = REPO / "results/final/test"
SECONDARY = REPO / "results/final/secondary/test"
COMPARE = REPO / "results/final/compare"
D31 = REPO / "results/speed2/timing_d31"
PUNCT = REPO / "results/speed2/timing_punct"
SWEEPS = REPO / "results/punct/sweeps"
SEEDS = (0, 1, 2)

pytestmark = pytest.mark.skipif(
    not (COMPARE / "final-cleanonly48k-s0__vs__current_student.json")
    .is_file(), reason="the two-model system's test files are not committed")


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def macros() -> dict:
    out = make_numbers.pair_macros(REPO)
    assert out, "pair_macros returned nothing on the committed tree"
    return {m.name: m for m in out}


@pytest.fixture(scope="module")
def ids() -> dict:
    docs = [load(COMPARE / f"final-cleanonly48k-s{s}__vs__current_student"
                 ".json") for s in SEEDS]
    return {"pair": [d["a"] for d in docs], "single": [d["b"] for d in docs],
            "docs": docs}


def cps(directory: Path, name: str) -> float:
    return float(load(directory / f"{name}.json")["chars_per_s_median"])


def test_every_macro_names_an_existing_source(macros):
    for m in macros.values():
        assert make_numbers.MACRO_NAME_RE.match(m.name), m.name
        assert (REPO / m.source).exists(), (m.name, m.source)
    # collect_macros includes them, without a name clash
    names = [m.name for m in make_numbers.collect_macros(
        make_numbers.default_sources(REPO))]
    assert set(macros) <= set(names) and len(names) == len(set(names))


def test_speed_ratios_are_chained_through_the_common_session(macros):
    """The pair was timed in a later session with the single student; a
    ratio to a system of the first session is the single student's
    first-session throughput times the within-session ratio, over the
    system's throughput."""
    stu = "bytestudent__p2-hash-t3l-s0__fp32"
    pair = "routed__final-cleanonly48k-s0__fp32"
    for threads, name, ref in (
            (1, "PairSpeedupOne", "fastsat__sat-3l-sm__s256b1int8pc__t1"),
            (4, "PairSpeedupFour", "fastsat__sat-3l-sm__s256b4int8pc__t4"),
            (1, "PairSpeedupOverOneL", "fastsat__sat-1l-sm__s256b1int8pc__t1"),
            (1, "PairSpeedupOverSatThreeL", "fastsat__sat-3l__s256b1int8pc__t1"),
            (1, "PairSpeedupOverNnsplit", "tool__nnsplit__default__t1"),
            (1, "PairSpeedupOverStanza", "tool__stanza__tokenize__t1")):
        t = f"__t{threads}"
        adjusted = cps(D31, stu + t) * cps(PUNCT, pair + t) / \
            cps(PUNCT, stu + t)
        assert macros[name].value == f"{adjusted / cps(D31, ref):.1f}", name
        if threads == 1:
            # on one thread the single student ran faster in the later
            # session, so chaining lowers the pair's ratio: the raw
            # cross-session ratio would flatter it
            assert adjusted < cps(PUNCT, pair + t)
    assert macros["PairSpeedupOne"].value == "15.4"
    assert macros["PairSpeedupOverSatThreeL"].value == "17.5"
    assert macros["PairSpeedupOverStanza"].value == "6.8"
    drift = cps(PUNCT, stu + "__t1") / cps(D31, stu + "__t1") - 1.0
    assert macros["SessionDriftPct"].value == f"{100 * drift:.1f}" == "5.2"


def test_router_decisions_on_the_test_files(macros, ids):
    """Every main test cell of the routed systems records the model the
    router chose; a clean cell sent to the general student, or an
    unpunctuated one sent to the clean-text student, is a wrong route."""
    wrong, total = [], set()
    for s in SEEDS:
        files = sorted((CELLS / ids["pair"][s]).glob("*/*.json"))
        total.add(len(files))
        n = 0
        for f in files:
            doc = load(f)
            want = "clean" if doc["variant"] == "clean" else "unpunct"
            n += doc["routed"]["chosen_model"] != want
        wrong.append(n)
    assert macros["RouteCellsTotal"].value == str(total.pop()) == "312"
    assert macros["RouteMisroutedMin"].value == str(min(wrong)) == "2"
    assert macros["RouteMisroutedMax"].value == str(max(wrong)) == "3"
    assert macros["RouteCorrToCleanNames"].value == "Armenian and Korean"
    assert macros["RouteCleanToUnpunctNames"].value == "Hindi and Latin"


def test_the_seed_with_equal_thresholds_differs_only_where_misrouted(
        macros, ids):
    """In the seed whose released threshold equals the pair's
    unpunctuated threshold, the pair and the single student give the same
    F1 on every unpunctuated file except the ones the router sent to the
    clean-text student; that seed's paired difference is the -0.19 the
    paper reports."""
    s = int(macros["PairSameThrSeed"].value)
    routed = load(REPO / f"results/punct/final_models/final-cleanonly48k-s{s}"
                  "/routed/routed.json")
    released = load(REPO / f"results/phase2/exports/p2-hash-t3l-s{s}"
                    "/student.json")["threshold"]
    assert routed["models"]["unpunct"]["threshold"] == released
    differ = misrouted = 0
    for f in sorted((CELLS / ids["pair"][s]).glob("*/*__corrupted.json")):
        doc = load(f)
        ref = load(CELLS / ids["single"][s] / f.parent.name / f.name)
        differ += doc["f1"] != ref["f1"]
        misrouted += doc["routed"]["chosen_model"] != "unpunct"
    assert differ == misrouted == int(macros["RouteSameThrDiffCells"].value)
    point = 100 * ids["docs"][s]["variants"]["corrupted"]["point"]
    assert macros["PairVsSingleCorrSameThrAbs"].value == f"{-point:.2f}"
    assert macros["PairVsSingleCorrSameThrAbs"].value == "0.19"
    others = [100 * ids["docs"][k]["variants"]["corrupted"]["point"]
              for k in SEEDS if k != s]
    assert min(others) > 0          # the other seeds gain (the threshold)
    assert macros["PairVsSingleCorrOtherMax"].value == \
        make_numbers.fmt_signed(max(others))


def test_sentence_pairs_against_the_single_student(macros, ids):
    """Mean over the languages of the pair score u, pair minus single
    student, per corpus and seed: positive on clean text; on unpunctuated
    text negative in the two seeds with the lower threshold and about
    zero in the third."""
    same = int(macros["PairSameThrSeed"].value)

    def diff(s, ds, variant):
        vals = []
        for f in sorted((SECONDARY / ids["pair"][s] / "pairs")
                        .glob(f"*/{ds}__{variant}.json")):
            ref = load(SECONDARY / ids["single"][s] / "pairs"
                       / f.parent.name / f.name)
            vals.append(100 * (load(f)["u"] - ref["u"]))
        return statistics.mean(vals)

    corpora = ("ud", "opus100", "ersatz")
    clean = [diff(s, ds, "clean") for s in SEEDS for ds in corpora]
    other = [diff(s, ds, "corrupted") for s in SEEDS if s != same
             for ds in corpora]
    this = [diff(same, ds, "corrupted") for ds in corpora]
    assert macros["SecPairsCleanDiffMin"].value == \
        make_numbers.fmt_signed(min(clean)) == "$+$1.23"
    assert macros["SecPairsCorrOtherMinAbs"].value == f"{-min(other):.2f}" \
        == "4.60"
    assert macros["SecPairsCorrOtherMaxAbs"].value == f"{-max(other):.2f}" \
        == "1.54"
    assert max(other) < 0 < min(this)
    assert macros["SecPairsCorrSameMax"].value == \
        make_numbers.fmt_signed(max(this))


def test_development_sweeps_behind_the_clean_text_student(macros):
    """The development macro F1 of each configuration at its best
    threshold for clean text is the maximum of its sweep over the grid."""
    for name, stem in (("SpecFirstClean", "p2-hash-t3l-s0"),
                       ("SpecEarlyClean", "p5-cleanonly48k-s0-12000"),
                       ("SpecFinalClean", "p5-cleanonly48k-s0-best"),
                       ("SpecMixClean", "p5-clean48k-s0-best"),
                       ("SpecDeepClean", "p5-deep48k-s0-best")):
        doc = load(SWEEPS / f"{stem}.json")
        assert doc["split"] == "dev" and len(doc["langs"]) == 81
        best = max(doc["macro"]["clean"].values())
        assert macros[name].value == f"{100 * best:.2f}", name
    assert macros["SpecFirstClean"].value == "82.45"
    assert macros["SpecEarlyClean"].value == "84.21"
    assert macros["SpecFinalClean"].value == "85.23"
    assert macros["SpecEarlyStep"].value == "12{,}000"
    assert macros["SpecLastStep"].value == "48{,}000"


def test_which_systems_are_more_accurate(macros):
    """No faster system has a higher point estimate in any seed; the more
    accurate ones are sat-3l-sm (two configurations) on clean text and,
    without punctuation, those two, sat-3l and NNSplit."""
    assert macros["PairSlowerCount"].value == "9"
    assert macros["PairCleanBetterCount"].value == "2"
    assert macros["PairCorrBetterCount"].value == "4"
    assert macros["PairCleanBetterCount"].key.endswith(
        "sat-3l-sm, sat-3l-sm int8")
    assert macros["PairClosestToolName"].value == "Stanza"
    assert macros["PairAllToolsCleanLeadMin"].value == "$+$0.43"


def test_routed_faster_tools_corrupted_macros():
    """Recompute the pair's unpunctuated lead range and max faster-tool F1
    directly from the committed routed tools-gate files and timing files."""
    routed_ms = {m.name: m for m in make_numbers.routed_macros(REPO)}
    cfg = load(REPO / "paper/tables_config_final.json")["config"]
    pair_cps = cps(PUNCT, "routed__final-cleanonly48k-s0__fp32__t1")
    faster = [t["system"] for t in cfg["figures"]["pareto"]["tools"]
              if cps(D31, t["timing_t1"]) > pair_cps]
    assert len(faster) == 9
    points, fones = [], []
    for s in SEEDS:
        gate = {r["tool"]: r for r in load(
            COMPARE / f"tools/final-cleanonly48k-s{s}__tools_gate.json")["rows"]}
        for tool in faster:
            points.append(100.0 * gate[tool]["corrupted"]["point"])
            fones.append(100.0 * gate[tool]["corrupted"]["macro_b"])
    assert min(points) > 0
    assert routed_ms["RoutedCorrLeadMin"].value == \
        make_numbers.fmt_signed(min(points))
    assert routed_ms["RoutedCorrLeadMax"].value == \
        make_numbers.fmt_signed(max(points))
    assert routed_ms["RoutedFasterCorrFoneMax"].value == \
        f"{max(fones):.2f}" == "3.41"


def test_nothing_without_the_inputs(tmp_path):
    """On a tree without the two-model system's files the function returns
    nothing (the fixture trees of the other macro tests)."""
    assert make_numbers.pair_macros(tmp_path) == []
