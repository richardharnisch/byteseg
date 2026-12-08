"""Tests for the D14 selection-set filter (src/microsplit/devsets.py).

Review R2's M2 measured the leak: UD 2.19 dev (the G0c selection set) was
never checked against the benchmark, and 12 eligible + 140 short
sentences overlapped. D14: every selection sentence whose normalized form
occurs in any benchmark file of the language (clean, corrupted,
code-switching; eligible or short) is removed, and a loader-side
assertion proves zero overlap.

All evalset trees here are invented and live in tmp_path; no benchmark
text is copied into the repository.

Run: envs/corpus/bin/python -m pytest tests/test_devsets.py -q
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from microsplit import corpus, devsets  # noqa: E402

# invented benchmark sentences (one clean, one corrupted-variant, one
# short, one code-switching, one other-language)
EN_CLEAN = "The harbour bridge opened after midnight in the rain."
EN_CORRUPT = "the harbour bridge opened after midnight in the rain"
EN_SHORT = "Thanks a lot."
EN_CS = "We went to la tienda porque it was close to the house."
DE_CLEAN = "Der Hafen öffnete sich nach Mitternacht im Regen ganz."

JSON = json.dumps  # one JSON string per line (sentence mode)


def _write_jsonl(path: Path, sentences: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(s) + "\n" for s in sentences), encoding="utf-8")


@pytest.fixture()
def evalsets(tmp_path: Path) -> Path:
    """Invented evalsets tree: en (clean + corrupted + short-sequences
    document mode), a code-switching dir containing en, and de."""
    root = tmp_path / "evalsets"
    _write_jsonl(root / "en" / "ud.jsonl", [EN_CLEAN])
    _write_jsonl(root / "en" / "ud-corrupted-asr-mosesne.jsonl",
                 [EN_CORRUPT])
    _write_jsonl(root / "en" / "opus100.jsonl", [EN_SHORT])
    # document-mode file: one JSON array of sentences per line
    (root / "en" / "short-sequences.jsonl").parent.mkdir(
        parents=True, exist_ok=True)
    (root / "en" / "short-sequences.jsonl").write_text(
        json.dumps(["Hello there.", "Nice day today indeed."]) + "\n",
        encoding="utf-8")
    _write_jsonl(root / "es-en" / "code-switching.jsonl", [EN_CS])
    _write_jsonl(root / "de" / "ud.jsonl", [DE_CLEAN])
    return root


def test_benchmark_norms_collects_all_variants(evalsets: Path):
    norms = devsets.benchmark_norms("en", evalsets)
    expect = {
        corpus.normalize_eval_text(s)
        for s in (EN_CLEAN, EN_CORRUPT, EN_SHORT, EN_CS,
                  "Hello there.", "Nice day today indeed.")
    }
    # clean and corrupted normalize onto the same string (by design of
    # the index's normalization); the set is deduplicated either way
    assert corpus.normalize_eval_text(EN_CLEAN) \
        == corpus.normalize_eval_text(EN_CORRUPT)
    assert norms == expect
    assert corpus.normalize_eval_text(DE_CLEAN) not in norms
    # empty normalizations are never in the set
    assert "" not in norms
    # the other language sees only its own file
    de_norms = devsets.benchmark_norms("de", evalsets)
    assert de_norms == {corpus.normalize_eval_text(DE_CLEAN)}
    # a language with no directory at all: empty set
    assert devsets.benchmark_norms("yo", evalsets) == set()


def test_filter_selection_sentences(evalsets: Path):
    innocent = "An invented dev sentence about ordinary weekend matters."
    variant = "THE HARBOUR BRIDGE OPENED AFTER MIDNIGHT IN THE RAIN!"
    short_variant = "thanks a lot"
    selection = [
        EN_CLEAN,          # exact clean match -> removed (eligible)
        variant,           # case/punctuation variant -> removed (eligible)
        short_variant,     # short benchmark sentence -> removed (short)
        EN_CS,             # code-switching file -> removed (eligible)
        innocent,          # kept
        "   ",             # normalizes to empty -> kept
    ]
    kept, report = devsets.filter_selection_sentences(
        selection, "en", evalsets)
    assert kept == [innocent, "   "]
    assert report == {
        "lang": "en",
        "n_input": 6,
        "n_kept": 2,
        "n_removed": 4,
        "removed_eligible": 3,
        "removed_short": 1,
        "n_benchmark_norms": len(devsets.benchmark_norms("en", evalsets)),
    }
    # near-miss sentences are kept: same words, different order
    shuffled = "after midnight in the rain the harbour bridge opened"
    kept2, report2 = devsets.filter_selection_sentences(
        [shuffled], "en", evalsets)
    assert kept2 == [shuffled] and report2["n_removed"] == 0
    # a precomputed norms set is reused (no second tree read) and a
    # generator input is accepted
    norms = devsets.benchmark_norms("en", evalsets)
    kept3, report3 = devsets.filter_selection_sentences(
        (s for s in [EN_CLEAN, innocent]), "en", norms=norms)
    assert kept3 == [innocent] and report3["n_removed"] == 1


def test_assert_no_benchmark_overlap(evalsets: Path):
    innocent = ["An invented dev sentence about ordinary weekend matters."]
    devsets.assert_no_benchmark_overlap(innocent, "en", evalsets)
    with pytest.raises(ValueError, match="1/2 selection sentences"):
        devsets.assert_no_benchmark_overlap(
            [innocent[0], EN_CLEAN], "en", evalsets)
    # a short benchmark sentence also raises (D14: eligible or short)
    with pytest.raises(ValueError, match="Thanks a lot"):
        devsets.assert_no_benchmark_overlap(
            ["Thanks a lot."], "en", evalsets)
    # the filtered set passes the assertion - the loader pattern
    kept, _ = devsets.filter_selection_sentences(
        [innocent[0], EN_CLEAN, "Thanks a lot."], "en", evalsets)
    devsets.assert_no_benchmark_overlap(kept, "en", evalsets)


def test_char_gram_language_eligibility(evalsets: Path):
    """The eligible/short split uses the index's own rule: character
    length for CHAR_GRAM_LANGS (ja/km/my/th/zh), word count otherwise."""
    zh_long = "这是一句足够长的中文评测句子用来检查字符规则是否正确工作"  # 26 chars
    zh_short = "这是一个很短的句子"  # 8 chars < 10
    _write_jsonl(evalsets / "zh" / "ud.jsonl", [zh_long, zh_short])
    selection = [zh_long, zh_short,
                 "这是一句完全无关的开发句子用来验证过滤器的行为是正确的"]
    kept, report = devsets.filter_selection_sentences(
        selection, "zh", evalsets)
    assert kept == [selection[2]]
    assert report["removed_eligible"] == 1     # 26 chars >= 10
    assert report["removed_short"] == 1        # 8 chars < 10
