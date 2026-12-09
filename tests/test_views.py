"""Tests for microsplit.views: training view text via SaT's exact
benchmark corruption (task Q5) and the clean->view ALIGNMENT for every
kind plus the expansion-correct target mapper (task Q6).

Centrepieces:

- Exactness (Q5): for en de ru tr hi ko zh, for each of ud / opus100 /
  ersatz where the files exist, make_views(clean, "moses_lower", lang)
  must equal the benchmark's own corrupted eval set
  (<dataset>-corrupted-asr-mosesne.jsonl) one for one.  Both are produced
  by the same imported function (scripts/sateval/build_evalsets.py
  corrupt_asr_moses, no_escape=True), so anything below 100% means the
  import broke.

- Alignment invariants (Q6): every kind's ViewText carries
  kept_clean_idx / corr_pos_of_kept with the CorruptView meaning - one
  entry per non-space view character, in view order, non-decreasing
  clean indices, and every aligned view character's normalized casefold
  occurs in the normalized casefold of its clean source (or of the
  absorbed run, for contractions).  Checked on all 40,463 evalset
  sentences of the exactness suite, for all five kinds.

- Targets through the existing rule (Q6): distill0.map_clean_probs +
  spread_full - via views.map_clean_probs_view, which fixes the one
  place np.maximum.reduceat mishandles repeated kept_clean_idx entries
  (expansions): the boundary must land on the LAST view character of
  an expansion, and a 1.0 target on each clean sentence-final
  character must land on the last kept view character of the same
  sentence for en de ru tr hi ko zh.

Unit tests pin the Moses behaviours a reimplementation would get wrong
(apostrophe tokens, @-@ hyphen restoration, Korean gluing,
non-Turkish-aware .lower()), the expansion/contraction alignment rules
on synthetic pairs, and the consumer compatibility: for clean /
nopunct_lower the ViewText must carry the same alignment as
student_data's distill0 oracle, so blocks built from views.py are
identical to oracle blocks (review item 9 continuity).
"""
import json
import sys
import unicodedata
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

_cache = {}  # (lang, dataset) -> (clean, mosesne file, {kind: our views})


def evalset(lang, dataset, kinds=("moses_lower",)):
    """One eval set pair plus our views of the clean sentences.

    Cached per (lang, dataset, kind): the Moses kinds start one Perl
    tokenizer and one Perl detokenizer per make_views call, so each
    (file, kind) is corrupted exactly once for the whole test session.
    """
    key = (lang, dataset)
    if key not in _cache:
        clean = load_sentences(EVAL_ROOT / lang / f"{dataset}.jsonl")
        want = load_sentences(
            EVAL_ROOT / lang / f"{dataset}{CORRUPT_SUFFIX}.jsonl")
        _cache[key] = (clean, want, {})
    clean, want, got = _cache[key]
    for kind in kinds:
        if kind not in got:
            got[kind] = views.make_views(clean, kind, lang)
    return clean, want, got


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
    assert len(got["moses_lower"]) == len(want), (
        f"{lang}/{dataset}: length {len(got['moses_lower'])} != {len(want)}")
    bad = [i for i, (a, b) in enumerate(zip(got["moses_lower"], want))
           if a != b]
    assert not bad, _mismatch_report(
        f"{lang}/{dataset} moses_lower vs {dataset}{CORRUPT_SUFFIX}",
        clean, got["moses_lower"], want, bad)


@pytest.mark.parametrize("lang,dataset", PARAMS, ids=IDS)
def test_moses_nopunct_lowercased_equals_moses_lower(lang, dataset):
    """moses_nopunct = the same Moses steps minus .lower(), so its
    lowercased output must equal moses_lower wherever .lower()
    commutes with preprocess_sentence (it did on all 40,463 test
    sentences of these 20 files)."""
    clean, want, got = evalset(lang, dataset,
                              kinds=("moses_lower", "moses_nopunct"))
    nopunct = got["moses_nopunct"]
    lowered = [s.lower() for s in nopunct]
    ref = got["moses_lower"]
    bad = [i for i in range(len(clean)) if lowered[i] != ref[i]]
    assert not bad, _mismatch_report(
        f"{lang}/{dataset} lower(moses_nopunct) vs moses_lower",
        clean, lowered, ref, bad)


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
    module; the distill0 oracle only knows clean and nopunct_lower
    (review item 9: Phase 1 corrupted views come from views.py)."""
    from microsplit import student_data
    assert student_data.available_view_kinds() == list(views.VIEW_KINDS)
    assert views.VIEW_KINDS == student_data.VIEW_KINDS


def test_no_pyarrow_needed_to_import_the_builder():
    """Task Q6: the builder's pyarrow import moved into build_opus100,
    so views.py needs no stub - importing works without pyarrow."""
    assert "pyarrow" not in sys.modules
    be = views._load_builder()
    assert "pyarrow" not in sys.modules
    assert callable(be.build_opus100)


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


# ------------------------------------------- alignment invariants (Q6) ---
def _kd_run(run: str) -> str:
    """Normalized casefold of a clean run (whole-run NFKD + casefold,
    whitespace removed - the same key convention as views._kd)."""
    return "".join(c for c in unicodedata.normalize("NFKD", run).casefold()
                   if not c.isspace())


def check_alignment_invariants(clean: str, v, context: str = "",
                               lang: str | None = None) -> None:
    """The task's alignment invariants for one (clean, view) pair:

    - one entry per non-space view character, in view order
      (corr_pos_of_kept is exactly the non-space positions);
    - kept_clean_idx non-decreasing;
    - every aligned view character's normalized casefold occurs in the
      normalized casefold of its clean source (or of the absorbed run,
      for contractions).

    ``lang`` only widens the check for the one non-Unicode case rule:
    the G0c corruption (nopunct_lower) lowercases Turkish I -> ı,
    İ -> i (distill0.lower_char), which casefold does not model.
    """
    assert isinstance(v, views.ViewText), context
    kci = np.asarray(v.kept_clean_idx)
    cpk = np.asarray(v.corr_pos_of_kept)
    n = len(v)
    non_space = np.fromiter((not c.isspace() for c in v), dtype=bool,
                            count=n)
    assert len(kci) == len(cpk) == int(non_space.sum()), context
    assert np.array_equal(cpk, np.flatnonzero(non_space)), context
    if len(kci) == 0:
        return
    assert (np.diff(kci) >= 0).all(), context
    turkish = lang is not None and lang in d0.TURKISH
    prev = -1
    for k in range(len(kci)):
        c = int(kci[k])
        assert 0 <= c < len(clean), (context, k, c)
        run = clean[c:c + 1] if c == prev else clean[prev + 1:c + 1]
        key = (_kd_run(run) if len(run) > 1
               else views._kd(run) if run else "")
        vkey = views._kd(v[int(cpk[k])])
        if vkey not in key and turkish:
            key = _kd_run("".join(d0.lower_char(ch, True) for ch in run))
        assert vkey in key, (
            context, k, ascii(v[int(cpk[k])]), ascii(run))
        prev = c


@pytest.mark.parametrize("kind", views.VIEW_KINDS)
@pytest.mark.parametrize("lang,dataset", PARAMS, ids=IDS)
def test_all_evalset_sentences_align(lang, dataset, kind):
    """Coverage (task C): alignment succeeds (make_views does not
    raise) and satisfies the invariants on every sentence of the 20
    exactness-suite files - 40,463 sentences - for every kind."""
    clean, _want, got = evalset(lang, dataset, kinds=(kind,))
    ours = got[kind]
    assert len(ours) == len(clean)
    for i, (t, v) in enumerate(zip(clean, ours)):
        check_alignment_invariants(t, v, lang=lang,
                                   context=f"{lang}/{dataset}/{kind}[{i}]")


@pytest.mark.parametrize("kind", views.VIEW_KINDS)
def test_alignment_invariants_on_the_pinned_cases(kind):
    """The known Moses behaviours, checked at alignment level too."""
    texts = [("It's fine.", "en"), ("İstanbul'da yağmur var.", "tr"),
             ("state-of-the-art", "en"), ("Wait... hello", "en"),
             ("안녕하세요. 오늘 날씨가 좋습니다.", "ko"),
             ("It costs $100 today", "en"), ("Hello ,   World !", "en"),
             ("", "en")]
    for t, lang in texts:
        v = views.make_view(t, kind, lang)
        check_alignment_invariants(t, v, lang=lang)


def test_alignment_arrays_korean_glue():
    """Korean: ALL spaces removed, '.' dropped; every remaining view
    char maps 1:1 to its clean char."""
    clean = "안녕하세요. 오늘 날씨가 좋습니다."
    v = views.make_view(clean, "moses_lower", "ko")
    assert v == "안녕하세요오늘날씨가좋습니다"
    assert v.kept_clean_idx.tolist() == [0, 1, 2, 3, 4, 7, 8, 10, 11, 12,
                                         14, 15, 16, 17]
    assert v.corr_pos_of_kept.tolist() == list(range(14))


def test_alignment_arrays_turkish_expansion_and_apostrophe():
    """İ expands to i + U+0307 (both map to clean 0); the bare
    apostrophe token and the sentence-final '.' are dropped."""
    clean = "İstanbul'da yağmur var."
    v = views.make_view(clean, "moses_lower", "tr")
    assert v == "i̇stanbul da yağmur var"
    assert v.kept_clean_idx.tolist() == [0, 0, 1, 2, 3, 4, 5, 6, 7, 9, 10,
                                         12, 13, 14, 15, 16, 17, 19, 20, 21]
    assert v.corr_pos_of_kept.tolist() == [0, 1, 2, 3, 4, 5, 6, 7, 8, 10,
                                           11, 13, 14, 15, 16, 17, 18, 20,
                                           21, 22]
    # the lower view keeps the apostrophe and the '.', but İ still
    # expands: same expansion prefix, positions shifted by the kept
    # punctuation
    v2 = views.make_view(clean, "lower", "tr")
    assert v2.kept_clean_idx.tolist()[:2] == [0, 0]
    assert v2.corr_pos_of_kept.tolist()[:3] == [0, 1, 2]


def test_alignment_arrays_ligature_expansion_and_punct_drops():
    """NFKC expands ﬁ -> fi (both view chars map to the one clean
    index); '$' is a dropped token; '...' survives 1:1."""
    clean = "The ﬁne Wait... costs $100 today"
    v = views.make_view(clean, "moses_lower", "en")
    assert v == "the fine wait... costs 100 today"
    kci = v.kept_clean_idx.tolist()
    assert kci[3:5] == [4, 4]           # f, i  <-  ﬁ (clean 4)
    assert 4 in kci and 5 in kci        # n, e follow normally
    dots = [i for i, c in enumerate(clean) if c == "."]
    for d in dots:                      # the kept '...' aligns 1:1
        assert d in kci
    assert 22 not in kci                # the dropped '$'
    check_alignment_invariants(clean, v, lang="en")


def test_alignment_arrays_hindi_marks_split_off():
    """Hindi: Moses splits combining marks into separate tokens, so
    spaces appear around them; every mark still maps to its own clean
    character (the nukta to the nukta, the matra to the matra)."""
    clean = "उसने किताब पढ़ी। वह बाज़ार गया।"
    v = views.make_view(clean, "moses_lower", "hi")
    assert v == "उसने किताब पढ ़ ी वह बाज ़ ार गया"
    kci = v.kept_clean_idx.tolist()
    cpk = v.corr_pos_of_kept.tolist()
    # पढ़ी = प(11) ढ(12) ़(13) ी(14): all four appear in order
    for c in (11, 12, 13, 14):
        assert c in kci
    # ़(13) sits at the view position of ़, ी(14) at the position of ी
    assert kci.index(13) == cpk.index(v.index("़"))
    assert kci.index(14) == cpk.index(v.index("ी"))
    # बाज़ार = ब(20) ा(21) ज(22) ़(23) ा(24) र(25)
    for c in (20, 21, 22, 23, 24, 25):
        assert c in kci
    # both dandas dropped
    assert 15 not in kci and 30 not in kci
    check_alignment_invariants(clean, v, lang="hi")


def test_alignment_ogonek_spacing_modifier():
    """U+02DB (spacing ogonek) is a letter Moses splits off as its own
    token; preprocess_sentence's NFKC then decomposes it to a view
    SPACE plus the combining ogonek U+0328.  The combining mark maps
    back to the clean U+02DB; the view space is excluded from the
    alignment (this is why the kd key strips whitespace)."""
    clean = "per ci\u02db abbiamo"          # p e r _ c i ˛ _ a b b i a m o
    v = views.make_view(clean, "moses_lower", "it")
    assert v == "per ci \u0328 abbiamo"      # p e r _ c i _ ̨ _ a b b ...
    assert v.kept_clean_idx.tolist() == [0, 1, 2, 4, 5, 6, 8, 9, 10, 11,
                                         12, 13, 14]
    assert v.corr_pos_of_kept.tolist() == [0, 1, 2, 4, 5, 7, 9, 10, 11,
                                           12, 13, 14, 15]
    check_alignment_invariants(clean, v, lang="it")


# -------------------------------------- alignment rules on synthetic pairs
def test_aligner_expansion_maps_all_view_chars_to_one_clean_index():
    # one clean char -> several view chars (Turkish İ, NFKC ﬁ)
    kci, cpk = views._align_view("İ X", "i̇ X", "tr", "synthetic")
    assert kci.tolist() == [0, 0, 2]
    assert cpk.tolist() == [0, 1, 3]
    kci, cpk = views._align_view("ﬁ x", "fi x", "en", "synthetic")
    assert kci.tolist() == [0, 0, 2]
    assert cpk.tolist() == [0, 1, 3]


def test_aligner_contraction_maps_to_last_absorbed_clean_char():
    # several clean chars -> one view char (NFKC composition, Hangul)
    kci, cpk = views._align_view("cafe\u0301 x", "café x", "en",
                                 "synthetic")
    assert kci.tolist() == [0, 1, 2, 4, 6]
    assert cpk.tolist() == [0, 1, 2, 3, 5]
    kci, cpk = views._align_view("한 x", "한 x", "ko", "synthetic")
    assert kci.tolist() == [2, 4]      # 한 <- 한: last jamo wins
    assert cpk.tolist() == [0, 2]


def test_aligner_drops_punct_and_reports_misalignment():
    kci, cpk = views._align_view("a.b c", "ab c", "en", "synthetic")
    assert kci.tolist() == [0, 2, 4]
    assert cpk.tolist() == [0, 1, 3]
    # a genuinely unalignable view char raises with lang + context
    with pytest.raises(ValueError, match="lang='de'.*kind='synthetic'"):
        views._align_view("abc", "abz", "de", "synthetic")
    # a clean char that cannot be dropped and has no view char raises
    with pytest.raises(ValueError, match="left over"):
        views._align_view("abc", "ab", "de", "synthetic")


def test_aligner_skips_rlm_and_nfkc_removables():
    # preprocess_sentence removes the right-to-left mark verbatim
    kci, cpk = views._align_view("a\u200fb c", "ab c", "he", "synthetic")
    assert kci.tolist() == [0, 2, 4]
    assert cpk.tolist() == [0, 1, 3]


def test_aligner_agrees_with_the_exact_lower_derivation():
    """The scan aligns the same views the exact `lower` derivation
    produces (the two implementations agree on real sentences)."""
    for lang, dataset in (("tr", "ud"), ("ru", "ud"), ("hi", "ud")):
        clean, _want, got = evalset(lang, dataset, kinds=("lower",))
        for i, (t, v) in enumerate(zip(clean, got["lower"])):
            kci, cpk = views._align_view(t, v, lang, "lower")
            np.testing.assert_array_equal(kci, v.kept_clean_idx)
            np.testing.assert_array_equal(cpk, v.corr_pos_of_kept)


# ------------------- targets through the existing rule (Q6, task B) ------
def test_reduceat_repeated_indices_is_documented_and_flawed():
    """np.maximum.reduceat on repeated indices (expansions) reduces the
    EMPTY slice probs[indices[k]:indices[k+1]] to probs[indices[k]], so
    the value lands on EVERY view character of the expansion - which is
    why map_clean_probs_view exists (the rule wants the LAST one)."""
    probs = np.array([1.0, 0.0, 0.0])
    out = np.maximum.reduceat(probs, [0, 0, 2])
    assert out.tolist() == [1.0, 1.0, 0.0]


def test_map_clean_probs_view_lands_on_last_expansion_char():
    clean = "İ X"                       # lower view: "i̇ x"
    v = views.make_view(clean, "lower", "tr")
    assert v.kept_clean_idx.tolist() == [0, 0, 2]
    probs = np.zeros(len(clean))
    probs[0] = 1.0                       # boundary after clean İ
    raw = d0.map_clean_probs(probs, v, len(clean))
    assert raw[0] == 1.0 and raw[1] == 1.0      # reduceat: both chars
    mapped = views.map_clean_probs_view(probs, v, len(clean))
    assert mapped[0] == 0.0                       # only the LAST one
    assert mapped[1] == 1.0
    assert mapped[3] == 0.0
    # through the consumer rule: map + spread_full
    full = d0.spread_full(mapped, v)
    assert full[1] == 1.0 and full[0] == 0.0 and full[2] == 1.0  # space


def test_map_clean_probs_view_needs_alignment_arrays():
    with pytest.raises(TypeError, match="alignment"):
        views.map_clean_probs_view(np.zeros(1), "plain str", 1)


@pytest.mark.parametrize("kind", ("clean", "nopunct_lower"))
def test_map_clean_probs_view_equals_map_clean_probs_without_repeats(kind):
    """Without expansions the two mappers are identical (the clean and
    G0c corruptions are 1:1 per kept character)."""
    from microsplit import student_data
    rng = np.random.default_rng(0)
    text = "Cats sleep. Dogs run! It's fine; İSTANBUL'da 200 kişi."
    probs = rng.random(len(text))
    v = views.make_view(text, kind, "tr")
    oracle = student_data._fallback_make_view(text, kind, "tr")
    np.testing.assert_allclose(
        views.map_clean_probs_view(probs, v, len(text)),
        d0.map_clean_probs(probs, oracle, len(text)))


@pytest.mark.parametrize("kind", views.VIEW_KINDS)
@pytest.mark.parametrize("lang", LANGS)
def test_sentence_boundary_lands_on_last_kept_view_char(lang, kind):
    """Task B: sentences joined by spaces; a target of 1.0 on each clean
    sentence-final character lands on the last kept view character of
    the same sentence (and nowhere else), through the existing rule
    (map_clean_probs_view + spread_full)."""
    clean, _want, _got = evalset(lang, "ud", kinds=(kind,))
    sents = clean[:100]
    assert len(sents) == 100
    text = " ".join(sents)
    ends = []
    pos = 0
    for s in sents:
        pos += len(s)
        ends.append(pos - 1)             # last clean char of the sentence
        pos += 1                         # the joining space
    probs = np.zeros(len(text))
    probs[ends] = 1.0
    v = views.make_view(text, kind, lang)
    mapped = d0.spread_full(
        views.map_clean_probs_view(probs, v, len(text)), v)
    kci = np.asarray(v.kept_clean_idx)
    cpk = np.asarray(v.corr_pos_of_kept)
    # the last kept view char at or before each sentence end carries 1.0
    want_positions = set()
    for e in ends:
        k = int(np.searchsorted(kci, e, side="right")) - 1
        assert k >= 0
        p = int(cpk[k])
        assert mapped[p] == 1.0, (lang, kind, e, p)
        want_positions.add(p)
    # and no other non-space view position does
    non_space = np.fromiter((not c.isspace() for c in v), dtype=bool,
                            count=len(v))
    got_positions = set(np.flatnonzero((mapped > 0.999) & non_space)
                        .tolist())
    assert got_positions == want_positions


# ------------------------------------- consumer compatibility (Q5/Q6) ----
@pytest.mark.parametrize("kind", views.VIEW_KINDS)
def test_make_view_is_str(kind):
    """Every view text IS a str (ViewText subclasses str) and carries
    the alignment; value equality with make_views."""
    text = "Hello, World! It's fine."
    v = views.make_view(text, kind, "en")
    assert isinstance(v, str)
    assert v == str(v)
    assert views.make_views([text], kind, "en") == [v]
    assert hasattr(v, "kept_clean_idx") and hasattr(v, "corr_pos_of_kept")


@pytest.mark.parametrize("lang", ("en", "tr"))
@pytest.mark.parametrize("kind", ("clean", "nopunct_lower"))
def test_view_alignment_matches_the_distill0_fallback(lang, kind):
    """For the kinds whose alignment distill0 already defines, the
    ViewText carries exactly the oracle CorruptView's arrays."""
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
    distill0 oracle."""
    from microsplit import student_data
    text = "Cats sleep. Dogs run! It's fine; İSTANBUL'da 200 kişi."
    n = len(text)
    t_u8 = np.zeros(n, dtype=np.uint8)
    for i, ch in enumerate(text):
        if ch in ".!;" and i + 1 < n:
            t_u8[i] = 255
    t_u8 = d0.canonical_full_u8(d0.dequantize_u8(t_u8), text)
    got = student_data.piece_targets(text, 0, n, t_u8, views.make_view,
                                     kind, "en")
    want = student_data.piece_targets(text, 0, n, t_u8,
                                      student_data._fallback_make_view,
                                      kind, "en")
    assert got[0] == want[0]
    np.testing.assert_array_equal(got[1], want[1])
    if kind == "clean":
        # the clean kind must also equal the plain identity mapping
        # (the old consumer special case: mapped = probs): with the
        # canonical space fallback, absorbing each space into the
        # preceding kept character changes nothing after spread_full
        identity = d0.quantize_u8(
            d0.spread_full(d0.dequantize_u8(t_u8), text))
        assert got[0] == text
        np.testing.assert_array_equal(got[1], identity)


@pytest.mark.parametrize("kind", views.VIEW_KINDS)
def test_piece_targets_all_kinds(kind):
    """The fixed consumer path (views.make_view + map_clean_probs_view
    + spread_full) works for every kind: view-text-length uint8 targets,
    and hard boundaries survive the mapping."""
    from microsplit import student_data
    text = "Cats sleep. Dogs run! It's fine. İstanbul'da 200 kişi."
    n = len(text)
    t_u8 = np.zeros(n, dtype=np.uint8)
    for i, ch in enumerate(text):
        if ch in ".!" and i + 1 < n:
            t_u8[i] = 255
    vtext, vtarg = student_data.piece_targets(text, 0, n, t_u8,
                                              views.make_view, kind, "en")
    assert isinstance(vtext, str) and len(vtarg) == len(vtext)
    assert vtarg.dtype == np.uint8
    # the '.'/'!' boundaries merged into the last kept char of each
    # sentence survive as 255 somewhere in the view
    assert (vtarg == 255).any()


def test_make_views_skip_misaligned(monkeypatch):
    """9 Dec: training data may drop a Moses-kind piece whose alignment
    fails (skip_misaligned=True -> None); the default still raises."""
    good, bad = "Hello world. Bye.", "abc def."
    # the second "view" holds a character the clean text never had
    monkeypatch.setattr(views, "_moses_backend_texts",
                        lambda texts, lang, kind: ["hello world bye", "abc xyz"])
    with pytest.raises(ValueError):
        views.make_views([good, bad], "moses_lower", "en")
    out = views.make_views([good, bad], "moses_lower", "en",
                           skip_misaligned=True)
    assert out[1] is None
    assert isinstance(out[0], str) and out[0] == "hello world bye"
