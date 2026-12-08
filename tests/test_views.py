"""Tests for microsplit.views: training view text via SaT's exact
benchmark corruption (task Q5: view TEXT only; clean->view target
mapping is Q6).

Centrepiece - exactness: for en de ru tr hi ko zh, for each of
ud / opus100 / ersatz where the files exist, make_views(clean,
"moses_lower", lang) must equal the benchmark's own corrupted eval set
(<dataset>-corrupted-asr-mosesne.jsonl) one for one.  Both are produced
by the same imported function (scripts/sateval/build_evalsets.py
corrupt_asr_moses, no_escape=True), so anything below 100% means the
import broke.  Unit tests pin the other kinds, the Moses behaviours a
reimplementation would get wrong (apostrophe tokens, @-@ hyphen
restoration, Korean gluing, non-Turkish-aware .lower()), and the
consumer compatibility: for clean / nopunct_lower the ViewText must
carry the same alignment as student_data's distill0 fallback, so
Phase 1 blocks built from views.py are identical to fallback blocks
(review item 9 continuity).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from microsplit import distill0 as d0  # noqa: E402
from microsplit import views  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
EVAL_ROOT = REPO_ROOT / "data" / "sateval" / "evalsets"
LANGS = ("en", "de", "ru", "tr", "hi", "ko", "zh")
DATASETS = ("ud", "opus100", "ersatz")
CORRUPT_SUFFIX = "-corrupted-asr-mosesne"


def load_sentences(path):
    """JSONL as final_eval.load_sentences reads it: one JSON-escaped
    sentence per non-empty line."""
    sents = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                sents.append(json.loads(line))
    return sents


def evalset_params():
    """(lang, dataset) for every clean+mosesne pair on disk."""
    out = []
    for lang in LANGS:
        for ds in DATASETS:
            if ((EVAL_ROOT / lang / f"{ds}.jsonl").exists()
                    and (EVAL_ROOT / lang / f"{ds}{CORRUPT_SUFFIX}.jsonl").exists()):
                out.append((lang, ds))
    return out


PARAMS = evalset_params()
IDS = [f"{l}-{d}" for l, d in PARAMS]

_cache = {}  # (lang, dataset) -> (clean, mosesne file, our moses_lower)


def evalset(lang, dataset):
    """One eval set pair plus our moses_lower of the clean sentences.

    Cached per file: the Moses kinds start one Perl tokenizer and one
    Perl detokenizer per make_views call, so each file is corrupted
    exactly once for the whole test session.
    """
    key = (lang, dataset)
    if key not in _cache:
        clean = load_sentences(EVAL_ROOT / lang / f"{dataset}.jsonl")
        want = load_sentences(
            EVAL_ROOT / lang / f"{dataset}{CORRUPT_SUFFIX}.jsonl")
        got = views.make_views(clean, "moses_lower", lang)
        _cache[key] = (clean, want, got)
    return _cache[key]


def _mismatch_report(label, clean, got, want, bad):
    """Readable failure: match count plus up to 3 example mismatches."""
    lines = [f"{label}: {len(want) - len(bad)}/{len(want)} sentences match"]
    for i in bad[:3]:
        lines.append(f"  [{i}] clean = {clean[i]!r}")
        lines.append(f"       got   = {got[i]!r}")
        lines.append(f"       want  = {want[i]!r}")
    return "\n".join(lines)


# ----------------------------------------------------------- exactness ----
def test_evalset_coverage_complete():
    """All 20 (lang, dataset) pairs that must exist: 7 languages x 3
    datasets minus ko/ersatz (Korean has no ersatz test file in
    ERSATZ_TEST_DATASETS).  If this fails, eval set files appeared or
    went missing - the exactness coverage must not silently shrink."""
    expected = [(l, d) for l in LANGS for d in DATASETS
                if (l, d) != ("ko", "ersatz")]
    assert sorted(PARAMS) == sorted(expected)
    assert len(expected) == 20


@pytest.mark.parametrize("lang,dataset", PARAMS, ids=IDS)
def test_moses_lower_equals_benchmark_corrupted_evalset(lang, dataset):
    clean, want, got = evalset(lang, dataset)
    assert len(got) == len(want), (
        f"{lang}/{dataset}: length {len(got)} != {len(want)}")
    bad = [i for i, (a, b) in enumerate(zip(got, want)) if a != b]
    assert not bad, _mismatch_report(
        f"{lang}/{dataset} moses_lower vs {dataset}{CORRUPT_SUFFIX}",
        clean, got, want, bad)


@pytest.mark.parametrize("lang,dataset", PARAMS, ids=IDS)
def test_moses_nopunct_lowercased_equals_moses_lower(lang, dataset):
    """moses_nopunct = the same Moses steps minus .lower(), so its
    lowercased output must equal moses_lower wherever .lower()
    commutes with preprocess_sentence (it did on all 40,463 test
    sentences of these 20 files)."""
    clean, want, got = evalset(lang, dataset)
    nopunct = views.make_views(clean, "moses_nopunct", lang)
    lowered = [s.lower() for s in nopunct]
    bad = [i for i in range(len(clean)) if lowered[i] != got[i]]
    assert not bad, _mismatch_report(
        f"{lang}/{dataset} lower(moses_nopunct) vs moses_lower",
        clean, lowered, got, bad)


# ------------------------------------------------------- provenance -------
def test_builder_is_the_benchmark_script():
    """moses_lower must come from the benchmark builder by import, not
    from a copy: same module object, same punctuation set."""
    be = views._load_builder()
    assert Path(be.__file__).resolve() == (
        REPO_ROOT / "scripts" / "sateval" / "build_evalsets.py")
    assert callable(be.corrupt_asr_moses)
    assert len(be.PUNCT_CHARS) > 100
    for ch in ("'", "-", ".", "।", "…"):
        assert ch in be.PUNCT_CHARS


def test_moses_lower_delegates_to_corrupt_asr_moses():
    be = views._load_builder()
    texts = ["Hello, World! It's fine."]
    assert views.make_views(texts, "moses_lower", "en") == be.corrupt_asr_moses(
        texts, "en", no_escape=True)


def test_student_data_sees_all_kinds():
    """The consumer (student_data) must load all five kinds from this
    module; the distill0 fallback only knows clean and nopunct_lower
    (review item 9: Phase 1 corrupted views come from views.py)."""
    from microsplit import student_data
    assert student_data.available_view_kinds() == list(views.VIEW_KINDS)
    assert views.VIEW_KINDS == student_data.VIEW_KINDS


# --------------------------------------------------- kind semantics -------
def test_clean_is_identity():
    texts = ["Hello, World!", "", "  a  b  ", "İstanbul'da"]
    assert views.make_views(texts, "clean", "en") == texts
    assert views.make_views([], "clean", "en") == []


def test_lower_is_the_benchmark_lowercasing():
    # Python's whole-string .lower(): not length-preserving, not
    # Turkish-aware - exactly what corrupt_asr_moses applies.
    assert views.make_views(["Hello, WORLD!"], "lower", "en") == [
        "hello, world!"]
    assert views.make_views(["İ"], "lower", "tr") == ["i̇"]  # 2 code points
    assert views.make_views(["I"], "lower", "tr") == ["i"]  # not dotless ı
    assert views.make_views(["ẞ"], "lower", "de") == ["ß"]


def test_nopunct_lower_is_distill0_corrupt_text():
    texts = ["Hello, World! It's fine.", "  spaces   collapse  ", "",
             "no-punct"]
    for lang in ("en", "tr"):
        got = views.make_views(texts, "nopunct_lower", lang)
        want = [d0.corrupt_text(t, turkish=lang in d0.TURKISH).text
                for t in texts]
        assert got == want
    # the G0c corruption IS Turkish-aware (unlike the benchmark .lower())
    assert views.make_views(["İstanbul I"], "nopunct_lower", "tr") == [
        "istanbul ı"]
    # and length-preserving: İ is unchanged for non-Turkish languages
    assert views.make_views(["İstanbul"], "nopunct_lower", "en") == [
        "İstanbul"]


@pytest.mark.parametrize("kind", views.VIEW_KINDS)
def test_make_view_is_make_views_of_one(kind):
    text = "Hello, World! It's fine."
    assert views.make_view(text, kind, "en") == views.make_views(
        [text], kind, "en")[0]


@pytest.mark.parametrize("kind", views.VIEW_KINDS)
def test_empty_texts(kind):
    assert views.make_views([], kind, "en") == []


def test_unknown_kind_raises():
    with pytest.raises(ValueError, match="unknown view kind"):
        views.make_views(["x"], "nopunct", "en")
    with pytest.raises(ValueError, match="unknown view kind"):
        views.make_view("x", "moses", "en")


# --------------------------------------- Moses behaviours worth pinning --
def test_moses_lower_keeps_apostrophe_tokens_en():
    # "'s" is one token, not the "'" punctuation character, so it
    # survives (as in en, fr, it).
    assert views.make_views(["It's fine."], "moses_lower", "en") == [
        "it's fine"]


def test_moses_lower_drops_bare_apostrophe_token_tr():
    # in tr the tokenizer emits a bare "'" token (punctuation, dropped)
    # and .lower() is not Turkish-aware: İ -> "i̇", I -> "i".
    assert views.make_views(["İstanbul'da yağmur var."], "moses_lower",
                            "tr") == ["i̇stanbul da yağmur var"]


def test_moses_lower_restores_hyphens_and_keeps_dot_runs():
    # -a aggressive hyphen splitting produces @-@ tokens; the
    # detokenizer restores "-", so hyphens survive.  "..." is one kept
    # token (the space before it shifts).
    assert views.make_views(["state-of-the-art"], "moses_lower", "en") == [
        "state-of-the-art"]
    assert views.make_views(["Wait... hello"], "moses_lower", "en") == [
        "wait... hello"]


def test_moses_lower_korean_detokenizer_glues_words():
    # the ko detokenizer removes the spaces between Hangul words.
    assert views.make_views(["안녕하세요. 오늘 날씨가 좋습니다."],
                            "moses_lower", "ko") == [
        "안녕하세요오늘날씨가좋습니다"]


def test_moses_lower_drops_currency_symbol_token():
    assert views.make_views(["It costs $100 today"], "moses_lower", "en") == [
        "it costs 100 today"]


def test_moses_lower_collapses_whitespace():
    # preprocess_sentence runs after the detokenizer.
    assert views.make_views(["Hello ,   World !"], "moses_lower", "en") == [
        "hello world"]


def test_moses_nopunct_preserves_case():
    assert views.make_views(["Hello, World! It's fine."], "moses_nopunct",
                            "en") == ["Hello World It's fine"]
    assert views.make_views(["Привет, мир! Как дела?"], "moses_nopunct",
                            "ru") == ["Привет мир Как дела"]


# ------------------------------------- consumer compatibility (Q5/Q6) ----
@pytest.mark.parametrize("kind", views.VIEW_KINDS)
def test_make_view_is_str(kind):
    """Every view text IS a str (ViewText subclasses str for the two
    kinds that carry alignment); value equality with make_views."""
    text = "Hello, World! It's fine."
    v = views.make_view(text, kind, "en")
    assert isinstance(v, str)
    assert v == str(v)
    assert views.make_views([text], kind, "en") == [v]


@pytest.mark.parametrize("lang", ("en", "tr"))
@pytest.mark.parametrize("kind", ("clean", "nopunct_lower"))
def test_view_alignment_matches_the_distill0_fallback(lang, kind):
    """For the kinds whose alignment distill0 already defines, the
    ViewText carries exactly the fallback CorruptView's arrays (the
    legacy path student_data.piece_targets uses until views provides
    map_clean_probs_view, i.e. Q6)."""
    from microsplit import student_data
    text = "Cats sleep. Dogs run! İSTANBUL'da 200 kişi."
    got = views.make_view(text, kind, lang)
    want = student_data._fallback_make_view(text, kind, lang)
    assert got == want.text
    assert got.text == want.text
    np.testing.assert_array_equal(got.kept_clean_idx, want.kept_clean_idx)
    np.testing.assert_array_equal(got.corr_pos_of_kept,
                                  want.corr_pos_of_kept)


@pytest.mark.parametrize("kind", ("clean", "nopunct_lower"))
def test_map_clean_probs_matches_the_fallback(kind):
    from microsplit import student_data
    rng = np.random.default_rng(0)
    text = "Cats sleep. Dogs run! It's fine; 42 pieces."
    probs = rng.random(len(text))
    got = views.make_view(text, kind, "en")
    want = student_data._fallback_make_view(text, kind, "en")
    np.testing.assert_allclose(
        d0.map_clean_probs(probs, got, len(text)),
        d0.map_clean_probs(probs, want, len(text)))


@pytest.mark.parametrize("kind", ("clean", "nopunct_lower"))
def test_piece_targets_match_the_fallback(kind):
    """End to end through the consumer: identical view text AND mapped
    uint8 targets whether the views come from views.py or from the
    distill0 fallback."""
    from microsplit import student_data
    text = "Cats sleep. Dogs run! It's fine; İSTANBUL'da 200 kişi."
    n = len(text)
    t_u8 = np.zeros(n, dtype=np.uint8)
    for i, ch in enumerate(text):
        if ch in ".!;" and i + 1 < n:
            t_u8[i] = 255
    got = student_data.piece_targets(text, 0, n, t_u8, views.make_view,
                                     None, kind, "en")
    want = student_data.piece_targets(text, 0, n, t_u8,
                                      student_data._fallback_make_view,
                                      None, kind, "en")
    assert got[0] == want[0]
    np.testing.assert_array_equal(got[1], want[1])
