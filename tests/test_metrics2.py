"""Hand-computed tests for microsplit.metrics2 (v219 statistics module)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from microsplit import metrics2  # noqa: E402


# ---------------------------------------------------------- counts per unit
def test_counts_per_unit_sentence_units_hand_case():
    # text "A. B. C." (9 chars); one unit per sentence; ranges partition
    # [0,9); boundary o is assigned to the unit containing char o-1.
    units = [[0, 2], [2, 5], [5, 9]]
    gold = [2, 5, 8]
    pred = [2, 5, 7]
    tp, fp, fn = metrics2.counts_per_unit(pred, gold, [], units)
    assert tp.tolist() == [1, 1, 0]
    assert fp.tolist() == [0, 0, 1]
    assert fn.tolist() == [0, 0, 1]
    # corpus totals: tp=2, fp=1, fn=1
    assert tp.sum() + fp.sum() == len(set(pred))
    assert tp.sum() + fn.sum() == len(set(gold))


def test_counts_per_unit_paragraph_units_hand_case():
    # text "Aa bb. Cc dd." with one paragraph break after "bb."
    units = [[0, 7], [7, 12]]
    gold = [6, 11]
    pred = [6, 7, 11]   # 7 = spurious boundary just before the new para
    tp, fp, fn = metrics2.counts_per_unit(pred, gold, [], units)
    # offsets: 6 -> char 5 in unit0; 7 -> char 6 in unit0 (the newline);
    # 11 -> char 10 in unit1; gold 6 -> unit0, 11 -> unit1
    assert tp.tolist() == [1, 1]
    assert fp.tolist() == [1, 0]
    assert fn.tolist() == [0, 0]


def test_counts_per_unit_offset_zero_goes_to_first_unit():
    units = [[0, 2], [2, 4]]
    tp, fp, fn = metrics2.counts_per_unit([0, 3], [3], [], units)
    assert fp.tolist() == [1, 0]
    assert tp.tolist() == [0, 1]
    assert fn.tolist() == [0, 0]


def test_counts_per_unit_rejects_bad_units():
    with pytest.raises(ValueError):
        metrics2.counts_per_unit([], [], [], [[2, 4]])       # not from 0
    with pytest.raises(ValueError):
        metrics2.counts_per_unit([], [], [], [[0, 4], [5, 8]])  # gap
    with pytest.raises(ValueError):
        metrics2.counts_per_unit([], [], [], [[0, 4], [3, 8]])  # overlap
    with pytest.raises(ValueError):
        metrics2.counts_per_unit([], [], [], [[0, 0]])       # empty range
    with pytest.raises(ValueError):
        metrics2.counts_per_unit([], [], [], [])           # no units


def test_counts_per_unit_unknown_mode():
    with pytest.raises(ValueError):
        metrics2.counts_per_unit([], [], [], [[0, 1]], mode="weird")


def test_nonpara_removes_paragraph_ends_from_both_sides():
    # gold sentence ends {4, 10}; 10 is also a paragraph end.
    units = [[0, 5], [5, 11]]
    pred, gold, para = [5, 10], [4, 10], {10}
    # standard: tp=1 (the 10), fp=1 (5), fn=1 (4) -> F1 0.5
    tp, fp, fn = metrics2.counts_per_unit(pred, gold, para, units)
    assert (tp.sum(), fp.sum(), fn.sum()) == (1, 1, 1)
    assert metrics2.f1_from_counts(tp, fp, fn) == pytest.approx(2 / 4)
    # nonpara: gold {4}, pred {5}: nothing removed from pred? "10" is
    # removed -> tp=0, fp=1, fn=1 -> F1 0.0
    tp, fp, fn = metrics2.counts_per_unit(pred, gold, para, units,
                                          mode=metrics2.NONPARA)
    assert (tp.sum(), fp.sum(), fn.sum()) == (0, 1, 1)
    assert metrics2.f1_from_counts(tp, fp, fn) == 0.0


# ------------------------------------------------------------ f1 from counts
def test_f1_from_counts_hand_case():
    tp = np.array([2, 1]); fp = np.array([1, 0]); fn = np.array([0, 2])
    # pooled tp=3, fp=1, fn=2: F1 = 2*3/(2*3+1+2) = 6/9
    assert metrics2.f1_from_counts(tp, fp, fn) == pytest.approx(2 / 3)
    assert metrics2.f1_from_counts([3], [1], [2]) == pytest.approx(2 / 3)
    # degenerate: no predictions and no gold -> 0.0 by convention
    assert metrics2.f1_from_counts([0], [0], [0]) == 0.0


# ------------------------------------------------------------- bootstrap_ci
def test_bootstrap_ci_single_unit_is_exact():
    counts = (np.array([5]), np.array([1]), np.array([2]))
    r = metrics2.bootstrap_ci(counts, n=1000, seed=3)
    assert r["f1"] == pytest.approx(2 * 5 / (2 * 5 + 1 + 2))
    assert r["ci_low"] == r["ci_high"] == r["f1"]


def test_bootstrap_ci_contains_point_and_is_deterministic():
    tp = np.array([3, 2, 4, 1]); fp = np.array([1, 0, 1, 0])
    fn = np.array([0, 1, 0, 2])
    a = metrics2.bootstrap_ci((tp, fp, fn), n=2000, seed=11)
    b = metrics2.bootstrap_ci((tp, fp, fn), n=2000, seed=11)
    assert a == b                      # same seed -> same draws
    assert a["ci_low"] <= a["f1"] <= a["ci_high"]
    c = metrics2.bootstrap_ci((tp, fp, fn), n=2000, seed=12)
    assert c != a                     # different seed -> different CI


def test_bootstrap_extremes():
    # perfect vs. all-wrong systems on many units
    tp = np.ones(50, dtype=np.int64)
    zero = np.zeros(50, dtype=np.int64)
    r = metrics2.bootstrap_ci((tp, zero, zero), n=500, seed=0)
    assert r["f1"] == 1.0
    assert r["ci_low"] == 1.0 and r["ci_high"] == 1.0
    r2 = metrics2.bootstrap_ci((zero, tp, tp), n=500, seed=0)
    assert r2["f1"] == 0.0


# --------------------------------------------------------- paired bootstrap
def test_paired_bootstrap_identical_counts_center_zero():
    tp = np.array([3, 2, 4, 1, 5]); fp = np.array([1, 0, 1, 0, 1])
    fn = np.array([0, 1, 0, 2, 1])
    r = metrics2.paired_bootstrap((tp, fp, fn), (tp, fp, fn), n=2000, seed=7)
    assert r["delta"] == 0.0
    assert r["ci_low"] == 0.0 and r["ci_high"] == 0.0
    assert r["frac_resamples_le_0"] == 1.0


def test_paired_bootstrap_constant_advantage():
    # every unit: a has tp=1 fp=0 fn=0, b has tp=1 fp=1 fn=1.
    # each resample pools k units: F1_a = 1, F1_b = 2k/(2k+2k) = 0.5
    n_units = 12
    a = (np.ones(n_units), np.zeros(n_units), np.zeros(n_units))
    b = (np.ones(n_units), np.ones(n_units), np.ones(n_units))
    r = metrics2.paired_bootstrap(a, b, n=500, seed=1)
    assert r["delta"] == pytest.approx(0.5)
    assert r["ci_low"] == pytest.approx(0.5)
    assert r["ci_high"] == pytest.approx(0.5)
    assert r["frac_resamples_le_0"] == 0.0


def test_paired_bootstrap_paired_not_independent():
    # a and b differ only on one unit; the difference is exactly the
    # difference of the two unit-(0)'s subsystem, so the resample pair
    # holds.  With identical seeds, the resampling is paired.
    a = (np.array([2, 0]), np.array([0, 0]), np.array([0, 0]))
    b = (np.array([1, 0]), np.array([0, 0]), np.array([0, 0]))
    # unit 1 contributes 0 tp for both; deltas: a: k*2/(k*2), b: k*1/(k*1)
    # wait: unit1 has 0 tp 0 fp 0 fn -> f1 of counts (0,0,0) = 0.0
    # resample (0,0): Fa = (2*2)/(2*2) = 1, Fb = (2*1)/(2*1) = 1 -> 0
    # resample (1,1): Fa same sums -> 1, Fb -> 1 -> 0
    r = metrics2.paired_bootstrap(a, b, n=1000, seed=2)
    assert r["delta"] == 0.0
    assert r["ci_low"] == 0.0 and r["ci_high"] == 0.0


def test_paired_bootstrap_mismatched_units():
    with pytest.raises(ValueError):
        metrics2.paired_bootstrap(
            (np.array([1, 2]), np.array([0, 0]), np.array([0, 0])),
            (np.array([1]), np.array([0]), np.array([0])))


# ----------------------------------------------------------- macro over sets
def test_macro_bootstrap_point_is_mean_of_set_f1s():
    set_a = (np.array([2]), np.array([0]), np.array([0]))           # F1=1
    set_b = (np.array([4]), np.array([1]), np.array([1]))          # F1=0.8
    r = metrics2.macro_bootstrap([set_a, set_b], n=100, seed=5)
    assert r["macro_f1"] == pytest.approx(0.9)
    assert r["per_set_f1"] == [1.0, pytest.approx(0.8)]
    # single-unit sets -> no inner variance -> CI collapses to point
    assert r["ci_low"] == pytest.approx(0.9)
    assert r["ci_high"] == pytest.approx(0.9)


def test_macro_bootstrap_multi_unit_resamples_independently():
    # two sets, 6 units each; determinism and CI containment
    set_a = (np.array([3, 2, 4, 1, 5, 2]), np.array([1, 0, 1, 0, 1, 0]),
             np.array([0, 1, 0, 2, 1, 0]))
    set_b = (np.array([3, 2, 4, 1, 5, 2]), np.array([1, 0, 1, 0, 1, 0]),
             np.array([0, 1, 0, 2, 1, 0]))
    r = metrics2.macro_bootstrap([set_a, set_b], n=1500, seed=9)
    fa = metrics2.f1_from_counts(*set_a)
    assert r["macro_f1"] == pytest.approx(fa)   # sets equal -> mean = fa
    assert r["ci_low"] <= r["macro_f1"] <= r["ci_high"]
    r2 = metrics2.macro_bootstrap([set_a, set_b], n=1500, seed=9)
    assert r == r2


def test_macro_bootstrap_empty_rejected():
    with pytest.raises(ValueError):
        metrics2.macro_bootstrap([])


# ------------------------------------- end-of-text boundary assignment edge
def test_last_boundary_at_text_end_assigned_to_last_unit():
    # flat text "A. B.": gold ends at 2 and 5 (= len); units to len
    units = [[0, 2], [2, 5]]
    tp, fp, fn = metrics2.counts_per_unit([2, 5], [2, 5], [], units)
    assert tp.tolist() == [1, 1]
    assert fp.sum() == 0 and fn.sum() == 0
    # a pred at the very end (offset 5) belongs to the last unit
    tp, fp, fn = metrics2.counts_per_unit([5], [2], [], units)
    assert tp.tolist() == [0, 0]
    assert fp.tolist() == [0, 1]
    assert fn.tolist() == [1, 0]
