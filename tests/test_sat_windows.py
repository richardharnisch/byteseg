"""Correctness tests for SaT-on-windows (src/microsplit/sat_windows.py).

- window text extraction is exact at the byte/char level (UTF-8 never
  split), on real Cyrillic / Hindi / Korean text and on synthetic strings;
- for (L, R) = (very large, very large) on a short text, windowed SaT
  probabilities equal full-text SaT probabilities (same input string ->
  same single-block inference; residual differences would come from
  wtpsplit's own stride/block handling, which the test pins down);
- the paired sampler gives identical candidate samples to the masked
  model's evaluation path (same seed -> same idx);
- the default threshold replicates wtpsplit's get_default_threshold.

Run:
    OMP_NUM_THREADS=4 .venv/bin/python -m pytest tests/test_sat_windows.py -v
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
# applied per test by tests/conftest.py (a module-level set_num_threads
# is dead in a suite run: collection imports every module first)
TORCH_THREADS = 4

from microsplit.datax import boundary_byte_offsets, char_start_bytes  # noqa: E402
from microsplit.masked import prepare_text  # noqa: E402
from microsplit.paired import sample_counts  # noqa: E402
from microsplit.sat_windows import (  # noqa: E402
    SAT_SPLIT_KWARGS, SaTWindowScorer, sat_default_threshold,
    sat_position, window_char_range)

V219 = ROOT / "data/v219"


def _entry_text(tb: str, variant: str = "clean", split: str = "dev") -> str:
    p = V219 / tb / split / variant / "text.txt"
    if not p.is_file():
        pytest.skip(f"{p} not built")
    return p.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def scorer_sm() -> SaTWindowScorer:
    return SaTWindowScorer("sat-3l-sm", threads=4)


# ------------------------------------------------ byte/char window exactness --

@pytest.mark.parametrize("tb", ["Russian-SynTagRus", "Hindi-HDTB",
                                "Korean-Kaist"])
def test_window_char_range_multibyte(tb):
    text = _entry_text(tb)[:4_000]
    starts = char_start_bytes(text)
    enc = np.frombuffer(text.encode("utf-8"), dtype=np.uint8)
    n_bytes = len(enc)
    cd = prepare_text("syn", text, set())
    assert len(cd.cand) > 10
    rng = np.random.default_rng(0)
    ts = cd.bb[rng.integers(0, len(cd.bb), size=40)]
    cases = [(16, 0), (64, 4), (256, 16), (1024, 256), (3, 1), (5, 2)]
    n_checked = 0
    saw_multi_byte_window = False
    for t in ts.tolist():
        for (L, R) in cases:
            lo_b, hi_b = max(t - L, 0), min(t + R, n_bytes)
            try:
                c_lo, c_hi = window_char_range(starts, t, L, R)
            except ValueError:
                # tiny windows can be free of any FULL character
                # (e.g. bytes [0, 1) inside a 2-byte Cyrillic char)
                continue
            # every included char is fully inside the byte window
            for c in range(c_lo, c_hi):
                assert starts[c] >= lo_b and starts[c + 1] <= hi_b
            # maximality: the excluded neighbours are NOT fully inside
            if c_lo > 0:
                assert starts[c_lo - 1] < lo_b
            if c_hi < len(starts) - 1:
                assert starts[c_hi + 1] > hi_b
            # no UTF-8 character is split: the slice is exactly its bytes
            assert text[c_lo:c_hi].encode("utf-8") == \
                bytes(enc[starts[c_lo]:starts[c_hi]])
            assert lo_b <= starts[c_lo] and starts[c_hi] <= hi_b
            if c_hi - c_lo < hi_b - lo_b:
                saw_multi_byte_window = True
            n_checked += 1
    assert n_checked >= 200
    assert saw_multi_byte_window, "window never shrank (nothing rounded)"
    # t-L landing inside a multi-byte character: that char must be excluded
    text2 = "АБВГД αβγδε 가각갂गानी abcdefg hijklmn"
    starts2 = char_start_bytes(text2)
    landed = 0
    for t in starts2.tolist()[:-1]:
        # margins that cut multi-byte chars at the edges
        for (L, R) in [(1, 1), (2, 1), (3, 2), (4, 3)]:
            lo_b, hi_b = max(t - L, 0), min(t + R, starts2[-1])
            try:
                c_lo, c_hi = window_char_range(starts2, t, L, R)
            except ValueError:
                continue  # window may hold no full character
            for c in range(c_lo, c_hi):
                assert starts2[c] >= lo_b and starts2[c + 1] <= hi_b
            landed += 1
    assert landed > 40


def test_window_never_splits_utf8_on_hourglass_cases():
    """Check every possible byte offset/length on a multilingual string."""
    text = "Hi Привет नमस्ते 안녕 bye · ¡ok!"
    starts = char_start_bytes(text)
    enc = text.encode("utf-8")
    n = len(enc)
    for t in range(1, n):
        for L in (0, 1, 2, 3, 5, 9):
            for R in (0, 1, 2, 4):
                lo_b, hi_b = max(t - L, 0), min(t + R, n)
                if hi_b - lo_b < 1:
                    continue
                try:
                    c_lo, c_hi = window_char_range(starts, t, L, R)
                except ValueError:
                    # window contains no full char; verify that is true
                    have_full = any(starts[c] >= lo_b and starts[c + 1] <= hi_b
                                    for c in range(len(starts) - 1))
                    assert not have_full
                    continue
                w = text[c_lo:c_hi]
                assert w.encode("utf-8") == enc[starts[c_lo]:starts[c_hi]]
                for c in range(c_lo, c_hi):
                    assert starts[c] >= lo_b and starts[c + 1] <= hi_b
                if c_lo > 0:
                    assert starts[c_lo - 1] < lo_b
                if c_hi < len(starts) - 1:
                    assert starts[c_hi + 1] > hi_b


def test_sat_position_r0_and_candidate_convention(scorer_sm):
    text = _entry_text("English-EWT")[:4_000]
    cd = prepare_text("ewt", text, set())
    starts = char_start_bytes(text)
    i = len(cd.cand) // 2
    p, t = cd.cand[i], int(cd.bb[i])
    # R = 0: the window ends with char p-1 and the position is its last char
    c_lo, c_hi = window_char_range(starts, t, 1024, 0)
    assert c_hi == p  # char p (the candidate char) is NOT visible
    pos = sat_position(c_lo, p)
    assert pos == (c_hi - c_lo) - 1, "R=0 must read the end-of-window position"
    assert text[c_lo + pos] == text[p - 1]
    # R >= 1: position (p-1) - c_lo inside the window; char p is visible
    c_lo1, c_hi1 = window_char_range(starts, t, 16, 4)
    assert c_hi1 > p
    assert sat_position(c_lo1, p) == p - 1 - c_lo1
    # real probabilities are finite in [0, 1]
    probs = scorer_sm.score_canddata(cd, 1024, 0,
                                     idx=np.arange(i, i + 5))
    assert len(probs) == 5 and (probs >= 0).all() and (probs <= 1).all()
    assert (probs > 0).any()


# --------------------------------------- full-window == full-text equivalence --

def test_very_large_window_equals_full_text(scorer_sm):
    """(L, R) covering the whole short text: the window string IS the text,
    so wtpsplit processes the identical single block as it would for the
    full text and probabilities must agree. (For texts longer than one
    block, SaT's stride/overlap can change values; that is NOT tested -
    only the exact-identity case is.)"""
    text = _entry_text("English-EWT")
    cut = text.find("\n\n", 240)
    if cut == -1 or cut > 600:
        cut = min(len(text), 400)
    text = text[:cut]
    cd = prepare_text("ewt-short", text, set())
    assert len(cd.cand) >= 5
    probs = scorer_sm.score_canddata(cd, 10**6, 10**6)
    full = np.asarray(next(scorer_sm.sat.predict_proba([text],
                                                      **SAT_SPLIT_KWARGS)))
    diffs = [abs(float(q) - float(full[p - 1]))
             for p, q in zip(cd.cand, probs)]
    assert max(diffs) < 1e-6, f"windowed vs full-text SaT differ: {max(diffs)}"
    n_equal = sum(1 for d in diffs if d == 0.0)
    print(f"exact-equal positions: {n_equal}/{len(diffs)}; max diff "
          f"{max(diffs):.2e}")


# ----------------------------------------------------- paired sample identity --

def test_paired_sample_identity():
    """Same seed + caps => identical candidate samples for SaT windows and
    the masked model's evaluation path (both call paired.sample_counts)."""
    text = _entry_text("English-EWT")[:30_000]
    from microsplit.triggers import paragraph_end_offsets
    gold = {g for g in __import__("json").loads(
        (V219 / "English-EWT/dev/clean/gold.json").read_text())
        if g < len(text)}
    cd = prepare_text("ewt", text, gold)
    idx1, w1, info1 = sample_counts(cd.y, np.random.default_rng(0), 200, 200)
    idx2, w2, info2 = sample_counts(cd.y, np.random.default_rng(0), 200, 200)
    assert np.array_equal(idx1, idx2)
    assert np.array_equal(w1, w2) and info1 == info2
    assert len(idx1) == 400
    # positives and negatives both present, weights inverse to kept counts
    assert int((cd.y[idx1] == 1).sum()) == 200 and int((cd.y[idx1] == 0).sum()) == 200
    assert info1["weight_neg"] == pytest.approx(info1["n_neg_pool"] / 200)
    # candidate identity: the sat scorer sees exactly these candidates
    cand = [cd.cand[i] for i in idx1]
    bb = boundary_byte_offsets(char_start_bytes(cd.text), cand)
    ws = [window_char_range(char_start_bytes(cd.text), int(b), 16, 4)
          for b in bb]
    assert all(sat_position(c_lo, p) >= 0 for (c_lo, _), p in zip(ws, cand))


# ------------------------------------------------------------ threshold source --

def test_sat_default_threshold_replicates_wtpsplit():
    # wtpsplit/__init__.py, SaT._split -> get_default_threshold(model_str):
    #   if "sm" in model_str: return 0.25 / elif "no-limited-lookahead" ...:
    #   0.01 / else 0.025
    assert sat_default_threshold("sat-3l-sm") == 0.25
    assert sat_default_threshold("sat-1l-sm") == 0.25
    assert sat_default_threshold("sat-3l") == 0.025
    assert sat_default_threshold("sat-3l-no-limited-lookahead") == 0.01
    import wtpsplit
    assert wtpsplit.__version__ == "2.2.2"
