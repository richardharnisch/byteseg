"""Tests for microsplit.triggers' candidate rule (Q24 deliverable A).

The no-space-script rule: candidate_positions proposes, additionally, every
position p with both text[p-1] and text[p] in a script written without
spaces (Han, Hiragana, Katakana, Thai, Lao, Khmer, Myanmar, Tibetan), so
unpunctuated zh/ja/th/km/my text has candidates at all (STATUS.md's open
item). All tests use invented text.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from microsplit.triggers import (  # noqa: E402
    NOSPACE_SCRIPTS,
    NOSPACE_SCRIPT_RANGES,
    _NOSPACE_RUN_RE,
    candidate_positions,
    in_nospace_script,
    paragraph_end_offsets,
    trigger_stats,
)


# ---------------------------------------------------------------- baseline
def test_old_rules_unchanged_on_spaced_text():
    assert candidate_positions("Ab cd ef.") == [2, 5, 9]
    # "One. Two! Three?": after '.', '!' and the final '?'
    assert candidate_positions("One. Two! Three?") == [4, 9, 16]
    # word gap at text start/end is NOT a candidate
    assert candidate_positions(" ab cd ") == [3]
    assert candidate_positions("") == []
    # terminals (fullwidth and otherwise)
    assert candidate_positions("你好。再见。") == [1, 3, 4, 6]
    text = "kadınlar. ve çocuklar"      # '.' at 8, gaps at 9 and 12
    assert candidate_positions(text) == [9, 12]


# ---------------------------------------------------------- the script rule
def test_unpunctuated_nospace_text_has_interior_candidates():
    # zh: no terminal punctuation, no whitespace
    zh = "今天天气很好明天会更冷"
    assert candidate_positions(zh) == list(range(1, len(zh)))
    # ja (mixed Kanji/Kana is one run: both scripts are in the table)
    ja = "これはテストですそれもね"
    assert candidate_positions(ja) == list(range(1, len(ja)))
    # th
    th = "ทดสอบภาษาไทยไม่มีช่องว่าง"
    assert candidate_positions(th) == list(range(1, len(th)))
    # km, my, lo, bo: invented unpunctuated text
    for text in ("កន្ត្តីសម្រាប់ពិភពភាសាខ្មែរ",      # Khmer
                 "မြန်မာဘာသာစကားစမ်းသပ်",        # Myanmar
                 "ພາສາລາວບໍ່ມີຊ່ອງຫວ່າງ",        # Lao
                 "ཀ་ཁ་ག་ང་ཅ་ཆ་ཇ་ཉ"):            # Tibetan
        assert candidate_positions(text) == list(range(1, len(text))), text


def test_runs_stop_at_non_nospace_characters():
    # Latin neighbours break the run: no candidate at the run EDGES
    assert candidate_positions("a漢字b") == [2]
    # a single no-space-script character proposes nothing
    assert candidate_positions("x汉y") == []
    # whitespace inside breaks the runs; the word gap is a candidate too
    assert candidate_positions("漢字 漢字") == [1, 2, 4]
    # halfwidth katakana is in the table (FF66-FF6F, FF71-FF9D)
    hw = "ｱｲｳｴｵ"
    assert candidate_positions(hw) == [1, 2, 3, 4]
    # katakana-hiragana prolonged sound mark (U+30FC) is script Common:
    # it is NOT in the table, so it breaks runs exactly as the Unicode
    # script property says
    # only the メン run has an interior position
    assert candidate_positions("ラーメン") == [3]


def test_terminal_plus_nospace_combination():
    # 。 is a terminal AND script Common: candidate after it (rule 1), plus
    # interior positions of the following Han run
    text = "今天天气很好。明天会更冷"
    assert candidate_positions(text) == [1, 2, 3, 4, 5, 7, 8, 9, 10, 11]


def test_in_nospace_script_membership():
    assert in_nospace_script("漢")
    assert in_nospace_script("か")
    assert in_nospace_script("ア")
    assert in_nospace_script("ก")
    assert in_nospace_script("ក")
    assert in_nospace_script("က")
    assert in_nospace_script("ཀ")
    assert not in_nospace_script("a")
    assert not in_nospace_script("。")
    assert not in_nospace_script(" ")
    assert not in_nospace_script("ー")   # script Common
    with pytest.raises(ValueError):
        in_nospace_script("ab")


def test_trigger_stats_on_nospace_text():
    text = "今天天气很好。明天会更冷"        # 。 at index 6
    stats = trigger_stats(text, {7})        # boundary after 。
    assert stats["chars"] == len(text)
    assert stats["gold"] == 1
    assert stats["gold_in_candidates"] == 1
    assert stats["candidate_recall"] == 1.0
    # a boundary INSIDE the unpunctuated Han run is recallable now
    stats2 = trigger_stats(text, {4})       # boundary before text[4]
    assert stats2["candidate_recall"] == 1.0
    assert 4 in candidate_positions(text)
    # position 6 (between 好 and 。) is not a candidate: 。 is script
    # Common, so the run stops at index 5 and no rule proposes 6
    stats3 = trigger_stats(text, {6})
    assert stats3["candidate_recall"] == 0.0
    assert 6 not in candidate_positions(text)


# ------------------------------------------------- the table vs Unicode
def test_table_covers_exactly_the_unicode_script_properties():
    """The range table must agree with the Unicode script properties of
    the installed `regex` module over ALL assigned codepoints (the table
    was generated from them; this pins it against Unicode updates)."""
    regex = pytest.importorskip("regex")
    chars = "".join(
        chr(c) for c in range(0x110000)
        if not (0xD800 <= c <= 0xDFFF))
    for script in NOSPACE_SCRIPTS:
        pat = regex.compile(f"[\\p{{Script={script}}}]+")
        want = []
        for m in pat.finditer(chars):
            a = ord(m.group()[0])
            want.append((a, a + len(m.group()) - 1))
        assert want == list(NOSPACE_SCRIPT_RANGES[script]), (
            f"the {script} range table disagrees with the installed "
            "Unicode script properties; regenerate the table")


def test_table_ranges_are_sorted_and_within_the_planes():
    for ranges in NOSPACE_SCRIPT_RANGES.values():
        assert ranges == tuple(sorted(ranges))
        for a, b in ranges:
            assert 0 <= a <= b <= 0x10FFFF
            assert _NOSPACE_RUN_RE.match(chr(a))
            assert _NOSPACE_RUN_RE.match(chr(b))


# ------------------------------------------------ callers keep the rule
def test_every_candidate_is_scoringable_and_recall_bounds_gold():
    """A boundary between two no-space-script characters must be
    recallable by every caller that filters candidate_positions by
    paragraph ends (the MicroSplit / StudentS3 / byte_student protocol):
    the dev convention is exactly cand - para."""
    # 0第 1一 2段 3落 4。 5\n 6\n 7第 ... 14点
    text = "第一段落。\n\n第二段落没有标点"
    para = paragraph_end_offsets(text)
    assert para == {5}                       # before the blank line's \n\n
    cand = [p for p in candidate_positions(text) if p not in para]
    assert 5 in candidate_positions(text)     # after 。 (rule 1)...
    assert 5 not in cand                     # ...but a paragraph end: free
    assert 6 not in cand                      # \n\n: whitespace, not a cand
    assert 7 not in cand                      # paragraph start: free
    # the unpunctuated paragraph's interior boundaries are all candidates
    assert set(range(8, 15)) <= set(cand)


# ---------------------------- the timing path keeps the same candidates
def test_timing_path_identical_candidates_on_nospace_text(tmp_path):
    """StudentS3 (the timing harness) and MicroSplit.predict_proba (the
    inference path) go through the same candidate extraction, so the new
    rule reaches both identically - pinned on no-space-script text with
    an untrained ByteFC and its ONNX export."""
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnxruntime")
    from microsplit.byte_student import byte_predict_proba
    from microsplit.model import ByteFC, MicroSplit
    from microsplit.students import StudentS3, export_bytefc_onnx

    torch.manual_seed(0)
    model = ByteFC(dim=8, width=16, dilations=(1, 2, 4, 8, 16))
    ms = MicroSplit(model, threshold=0.5)
    model.eval()
    ckpt = tmp_path / "tiny.pt"
    ms.save(ckpt)
    onnx = tmp_path / "tiny.onnx"
    export_bytefc_onnx(model.eval(), onnx)
    s3 = StudentS3(ckpt, onnx, threads=1, inf_win=4096)

    text = ("今天天气很好。明天会更冷一些。これはテストです。それもね。"
            "ทดสอบภาษาไทยไม่มีช่องว่าง។ កន្ត្តីសម្រាប់ពិភព។"
            "First sentence. Second one!")
    cand_ms, probs_ms = ms.predict_proba(text, inf_win=4096)
    cand_s3, probs_s3 = s3.predict_proba(text)
    assert cand_ms == cand_s3
    assert cand_ms, "no-space text must have candidates now"
    # the no-space-script interior positions are among them: the run
    # 今天天气很好 occupies indices 0-5 (。 at 6 breaks it), its interior
    # is 1..5, and the boundary after 。 is proposed by the terminal rule
    assert set(range(1, 6)) <= set(cand_ms)
    assert 7 in cand_ms                              # after 。
    assert 11 in cand_ms                             # inside 明天会更冷 run
    # the device-aware byte path agrees bitwise (the Q23 dev convention)
    cand_b, probs_b = byte_predict_proba(ms, text, inf_win=4096)
    assert cand_b == cand_ms
    assert np.array_equal(probs_b, probs_ms)
    # and the offsets assembly fires on them
    offs = s3.boundary_offsets(text)
    assert isinstance(offs, set) and offs
