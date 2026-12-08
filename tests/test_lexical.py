"""Unit tests for microsplit.lexical (local lexical baselines).

Hand-computed expectations for the operational definitions in the
module docstring: previous/next word at text edges, candidates that sit
after punctuation in clean text, multi-byte scripts, char classes, case
patterns, the one-feature score formula, and the lex-LR feature sides.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from microsplit import lexical  # noqa: E402
from microsplit.triggers import candidate_positions  # noqa: E402


def _lexcommon():
    """scripts/lexical/common.py loaded BY PATH under a unique name.

    Two script directories export a top-level ``common`` module
    (scripts/lexical/common.py and scripts/baselines/common.py), and
    test_final_eval_tools.py puts scripts/baselines on sys.path and
    imports its adapters in-process, binding ``sys.modules["common"]``
    to the baselines module for the rest of the pytest process.  A bare
    ``import common`` here would return that cached module, so this file
    must never rely on the name ``common`` being unbound.
    """
    path = Path(__file__).resolve().parents[1] / "scripts" / "lexical" / "common.py"
    spec = importlib.util.spec_from_file_location("scripts_lexical_common", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------- char classes
def test_char_class():
    assert lexical.char_class("a") == "L"
    assert lexical.char_class("Ä") == "L"
    assert lexical.char_class("3") == "N"
    assert lexical.char_class("٣") == "N"          # Arabic-Indic digit (Nd)
    assert lexical.char_class(".") == "P"
    assert lexical.char_class("।") == "P"         # danda (Po)
    assert lexical.char_class("`") == "O"         # modifier symbol (Sk)
    assert lexical.char_class(" ") == "O"         # space (Zs)
    assert lexical.char_class("") == "NONE"


def test_case_pattern():
    assert lexical.case_pattern("") == "EMPTY"
    assert lexical.case_pattern("Word") == "Cap"
    assert lexical.case_pattern("WORD") == "ALLCAPS"
    assert lexical.case_pattern("word") == "lower"
    assert lexical.case_pattern("Mc Donalds") == "MIXED"
    assert lexical.case_pattern("2Way") == "MIXED"
    assert lexical.case_pattern("한국어") == "NONCASED"
    assert lexical.case_pattern("क्या") == "NONCASED"


# ------------------------------------------------- prev/next word at edges
def test_words_at_simple_text():
    lw = lexical.LocalWords("Ab cd ef.")
    # candidates: word gaps 2, 5 and after the terminal "." at 9
    assert candidate_positions("Ab cd ef.") == [2, 5, 9]
    assert lw.words_at(2) == ("Ab", "", "cd", "ef.", " ")
    assert lw.words_at(5) == ("cd", "Ab", "ef.", "", " ")


def test_prev_word_at_text_start_next_word_at_text_end():
    lw = lexical.LocalWords("Ab cd ef.")
    w = lw.words_at(2)
    assert w[0] == "Ab"          # no whitespace before: prev from char 0
    assert w[1] == ""            # w-2 absent at the text start
    w = lw.words_at(9)           # candidate == len(text) (after final ".")
    assert w[0] == "ef."
    assert w[2] == ""            # next word at text end is empty
    assert w[3] == ""
    assert w[4] == ""            # char after the text-end candidate


def test_next_word_empty_when_text_ends_in_whitespace_run():
    # "Ab cd " is 6 chars; the final ws run starts at 5 and ends at n,
    # so it is NOT a candidate (e == n); probe the extractor directly.
    lw = lexical.LocalWords("Ab cd ")
    w = lw.words_at(5)
    assert w[0] == "cd"
    assert w[2] == ""           # ws run runs to the end: no next word
    assert w[3] == ""           # and no w+2 either
    assert w[4] == " "          # the char after the candidate is the space


# --------------------------------- candidates that sit after punctuation
def test_prev_word_includes_glued_punctuation():
    text = 'a b."C d'
    lw = lexical.LocalWords(text)
    # terminal trigger after "." -> candidate 4 pointing at '"'
    assert 4 in candidate_positions(text)
    # candidate at the quote: prev = chars from last whitespace to the
    # candidate (b + the period), next = non-space run AT the candidate
    assert lw.words_at(4) == ("b.", "a", '"C', "d", '"')
    # candidate after a space: prev = the full non-ws run incl. punct
    assert lw.words_at(6) == ('b."C', "a", "d", "", " ")


def test_one_feature_values_after_punctuation():
    lw = lexical.LocalWords('a b."C d')
    assert lw.one_feature_values(4) == {"suf1": ".", "suf2": "b.",
                                        "suf3": "b.", "word": "b.",
                                        "next": '"C'}
    assert lw.one_feature_values(6)["word"] == 'b."C'


# ------------------------------------------------------- multi-byte scripts
def test_hindi_danda_words():
    text = "यह एक वाक्य है। अब आगे"
    lw = lexical.LocalWords(text)
    # danda is a terminal: candidate at the space right after it
    p = text.index("।") + 1
    assert p in candidate_positions(text)
    prev, w2, nxt, w1b, after = lw.words_at(p)
    assert prev == "है।"       # prev word includes the danda
    assert w2 == "वाक्य"
    assert nxt == "अब"
    assert w1b == "आगे"
    assert after == " "
    of = lw.one_feature_values(p)
    assert of == {"suf1": "।", "suf2": "ै।", "suf3": "है।",
                  "word": "है।", "next": "अब"}


def test_korean_no_case_words():
    text = "한국어 문장입니다. 다음 문장입니다."
    lw = lexical.LocalWords(text)
    p = text.index(".") + 1      # candidate after the sentence-final period
    prev, w2, nxt, w1b, after = lw.words_at(p)
    assert prev == "문장입니다."
    assert w2 == "한국어"
    assert nxt == "다음"
    assert w1b == "문장입니다."
    assert after == " "
    # case pattern of a caseless next word
    assert lexical.case_pattern("다음") == "NONCASED"


def test_russian_words_are_whole_unicode_runs():
    text = "Он сказал. Потом ушёл в город насовсем"
    lw = lexical.LocalWords(text)
    p = text.index(". П") + 1
    prev, w2, nxt, w1b, after = lw.words_at(p)
    assert prev == "сказал."
    assert nxt == "Потом"
    assert lexical.case_pattern(nxt) == "Cap"


# ------------------------------------------------------- degenerate inputs
def test_degenerate_offsets():
    lw = lexical.LocalWords("ab cd")
    # p == 0 (not a real candidate): prev/w-2 empty, next word defined
    assert lw.words_at(0) == ("", "", "ab", "cd", "a")
    # whitespace at p-1 (not a real candidate): prev empty
    assert lw.words_at(3) == ("", "", "cd", "", "c")


# ---------------------------------------------------------- one-feature model
def test_one_feature_lookup_formula():
    m = lexical.OneFeatureLookup(pos={"a": 1}, tot={"a": 3}, prior=0.25)
    assert m.score("a") == pytest.approx((1 + 0.25) / (3 + 1))
    # unseen value scores exactly the prior
    assert m.score("zzz") == pytest.approx(0.25)
    assert m.score("") == pytest.approx(0.25)


def test_one_feature_lookup_fit_update():
    m = lexical.OneFeatureLookup()
    m.fit_update(["x", "x", "y"], [1, 0, 1])
    assert m.tot == {"x": 2, "y": 1}
    assert m.pos == {"x": 1, "y": 1}
    m.prior = 2 / 3
    d = m.to_dict()
    m2 = lexical.OneFeatureLookup.from_dict(d)
    assert m2.score("x") == m.score("x")


# ------------------------------------------------------------ lex-LR tokens
def test_lex_lr_tokens_both_sides():
    lw = lexical.LocalWords("Ab cd. Ef")
    toks = lw.lex_lr_tokens(2, side="both")
    assert toks == [
        "suf1=b", "suf2=Ab", "suf3=Ab", "suf4=Ab", "prev=Ab",
        "prevclass=L", "bigl=|Ab",
        "next=cd.", "npre1=c", "npre2=cd", "npre3=cd.",
        "nextclass=L", "nextcase=lower", "bigr=cd.|Ef", "after= ",
    ]
    assert len(toks) == len(lexical.LEX_LR_LEFT) + len(lexical.LEX_LR_RIGHT)


def test_lex_lr_tokens_sides():
    lw = lexical.LocalWords("Ab cd. Ef")
    left = lw.lex_lr_tokens(2, side="left")
    right = lw.lex_lr_tokens(2, side="right")
    assert len(left) == len(lexical.LEX_LR_LEFT) == 7
    assert len(right) == len(lexical.LEX_LR_RIGHT) == 8
    assert left == ["suf1=b", "suf2=Ab", "suf3=Ab", "suf4=Ab", "prev=Ab",
                    "prevclass=L", "bigl=|Ab"]
    assert right[0] == "next=cd."
    assert right[-1] == "after= "
    # grammatical English example: next-case and char-after features
    toks = lw.lex_lr_tokens(6, side="both")
    assert "nextcase=Cap" in toks
    assert "prev=cd." in toks
    assert "prevclass=P" in toks
    assert "bigr=Ef|" in toks     # w+2 empty at the text end region


# ------------------------------------------------ sweep F1 == metrics2 F1
def test_sweep_f1_matches_metrics2_counts():
    """The sorted-scores shortcut must equal metrics2 nonpara counting.

    metrics2 per-unit counts sum to the same tp/fp/fn totals for any
    unit partition, so the sweep (which ignores units) reproduces the
    metric exactly.
    """
    lexcommon = _lexcommon()
    from microsplit import metrics2  # noqa: E402

    rng = np.random.default_rng(7)
    n = 400
    # a plausible word-gap candidate structure: positions 2, 4, 7, ...
    pos = sorted(rng.choice(range(1, 900), size=n, replace=False).tolist())
    scores = rng.random(n)
    y = (rng.random(n) < scores * 0.3).astype(int)
    # fake gold: positive candidates are gold boundaries
    gold = {p for p, yi in zip(pos, y) if yi}
    units = [[0, 250], [250, 600], [600, 900]]
    for thr in (0.0, 0.01, 0.25, 0.5, 0.77, 0.99):
        pred = [p for p, s in zip(pos, scores) if s >= thr]
        tp, fp, fn = metrics2.counts_per_unit(
            pred, gold, para=set(), units=units, mode=metrics2.NONPARA)
        f1_metric = metrics2.f1_from_counts(tp, fp, fn)
        f1_sweep = lexcommon.sweep_f1(scores, y, [thr])[thr]
        assert f1_sweep == pytest.approx(f1_metric, abs=1e-12)


def test_sweep_counts_and_pooled_threshold():
    lexcommon = _lexcommon()
    from microsplit import metrics2  # noqa: E402

    rng = np.random.default_rng(11)
    grid = lexcommon.THRESHOLD_GRID
    pos = list(range(1, 100))
    scores = rng.random(len(pos))
    y = (scores > 0.5).astype(int)
    gold = {p for p, yi in zip(pos, y) if yi}
    tp, fp, fn = lexcommon.sweep_counts(scores, y, grid)
    # pooling two identical sets duplicates all counts and leaves F1
    # invariant at every threshold -> same best threshold and F1
    t_single, f1_single = lexcommon.best_threshold(scores, y, grid=grid)
    thr, f1 = lexcommon.pooled_best_threshold(
        [(tp, fp, fn), (tp, fp, fn)])
    assert thr == t_single
    assert f1 == pytest.approx(f1_single)
    # and the metric itself at that threshold on real predictions:
    pred = {p for p, s in zip(pos, scores) if s >= thr}
    got = metrics2.counts_per_unit(pred, gold, para=set(),
                                   units=[[0, 100]],
                                   mode=metrics2.NONPARA)
    assert metrics2.f1_from_counts(*got) == pytest.approx(f1, abs=1e-12)


def test_best_threshold_tie_break_prefers_smaller():
    lexcommon = _lexcommon()
    # y=1 at scores 0.7 and 0.3; grid 0.4/0.5/0.65 all keep only the two
    # 0.7-candidates -> tp1 fp1 fn1 -> F1 0.5 at ALL THREE: the smallest
    # threshold wins the tie
    scores = np.array([0.7, 0.7, 0.3, 0.2])
    y = np.array([1, 0, 1, 0])
    t, f1 = lexcommon.best_threshold(scores, y, grid=[0.4, 0.5, 0.65])
    assert t == 0.4 and f1 == pytest.approx(0.5)
