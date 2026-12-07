"""Tests for the v219 corruption variants (microsplit.variants + ud_text hook).

All cases are small synthetic CoNLL-U blocks where the expected text,
gold offsets and spacing are computed by hand.
"""
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from microsplit import ud_text, variants  # noqa: E402

TOK = "{id}\t{form}\t{lemma}\t{upos}\t_\t_\t_\t_\t_\t{misc}"


def tok(i, form, upos, misc=""):
    return TOK.format(id=i, form=form, lemma=form.lower(), upos=upos, misc=misc)


def sent(lines, comments=("# sent_id = s",)):
    return "\n".join([*comments, *lines]) + "\n\n"


def run_conv(block, variant=None, hook=None):
    if hook is None and variant is not None:
        hook = variants.make_hook(variant)
    conv = ud_text.ConlluToText(wrap=False, on_token=hook)
    for line in block.strip("\n").split("\n"):
        conv.feed(line)
    conv.text, conv.sentences, conv.gold = conv.finish()
    conv.gold = sorted(conv.gold)
    return conv


# ---------------------------------------------------------------- identity
def test_identity_hook_reproduces_plain_builder():
    block = (
        "# newdoc\n# newpar\n"
        + sent([tok(1, "Hello", "INTJ", "SpaceAfter=No"),
                tok(2, "!", "PUNCT")])
        + "# newpar\n"
        + sent([tok(1, "He", "PRON"),
                tok(2, "said", "VERB", "SpaceAfter=No"),
                tok(3, ".", "PUNCT", "SpaceAfter=No")])
    )
    hooked = run_conv(block, variant="clean")
    plain = run_conv(block, hook=None)
    assert (hooked.text, hooked.sentences, hooked.gold) == \
        (plain.text, plain.sentences, plain.gold)
    assert hooked.text == "Hello! \n\nHe said.\n"
    assert hooked.gold == [6, 17]
    assert hooked.sentence_positions == [6, 17]
    assert hooked.dropped_sentences == 0
    # the trailing " " from "!" (SpaceAfter=Yes) ends the first line
    assert ud_text.segments_to_offsets(hooked.text, hooked.sentences) == \
        set(hooked.gold)


# ---------------------------------------------------- nopunct_tok spacing
def test_nopunct_tok_basic_and_spacing():
    # clean: "Hello! He said.\n" - dropping "!" (with its space) and "."
    # leaves one space between Hello and He, none at the end
    block = (
        sent([tok(1, "Hello", "INTJ", "SpaceAfter=No"),
              tok(2, "!", "PUNCT")])
        + sent([tok(1, "He", "PRON"),
                tok(2, "said", "VERB", "SpaceAfter=No"),
                tok(3, ".", "PUNCT", "SpaceAfter=No")])
    )
    conv = run_conv(block, "nopunct_tok")
    assert conv.text == "Hello He said\n"
    assert conv.sentences == ["Hello", "He said"]
    assert conv.gold == [5, 13]  # after "Hello" / after "said"
    assert conv.sentence_positions == [5, 13]
    assert conv.dropped_sentences == 0
    assert ud_text.segments_to_offsets(conv.text, conv.sentences) == \
        set(conv.gold)
    # never a double space anywhere
    assert "  " not in conv.text


def test_nopunct_tok_never_glues_space_separated_words():
    # "Hi!Wait" - "!" is followed by a space: exactly one space remains
    block = sent([tok(1, "Hi", "INTJ", "SpaceAfter=No"),
                  tok(2, "!", "PUNCT"),
                  tok(3, "Wait", "VERB", "SpaceAfter=No")])
    conv = run_conv(block, "nopunct_tok")
    assert conv.text == "Hi Wait\n"
    assert conv.gold == [7]


def test_nopunct_tok_keeps_glued_words_glued():
    # "Mr.Smith": no whitespace around "." -> stays glued -> "MrSmith"
    block = sent([tok(1, "Mr", "PROPN", "SpaceAfter=No"),
                  tok(2, ".", "PUNCT", "SpaceAfter=No"),
                  tok(3, "Smith", "PROPN", "SpaceAfter=No")])
    conv = run_conv(block, "nopunct_tok")
    assert conv.text == "MrSmith\n"
    assert conv.gold == [7]


def test_nopunct_tok_collapses_double_spaces():
    # two dropped tokens in one gap -> exactly one space
    block = sent([tok(1, "A", "NOUN"),
                  tok(2, ",", "PUNCT"),
                  tok(3, ".", "PUNCT"),
                  tok(4, "B", "NOUN", "SpaceAfter=No")])
    conv = run_conv(block, "nopunct_tok")
    assert conv.text == "A B\n"


def test_nopunct_tok_leading_punct_dropped_no_leading_space():
    # sentence starts with punct that has a following space: suppressed
    block = sent([tok(1, "\"", "PUNCT"),
                  tok(2, "Hi", "INTJ", "SpaceAfter=No")])
    conv = run_conv(block, "nopunct_tok")
    assert conv.text == "Hi\n"


def test_nopunct_tok_gap_open_across_dropped_sentence():
    # s1 ends glued ("Hi"); s2 is only punct with a trailing space; s3 is
    # kept -> one space between "Hi" and "Bye", never two
    block = (
        sent([tok(1, "Hi", "INTJ", "SpaceAfter=No")])
        + sent([tok(1, "?!", "PUNCT")])
        + sent([tok(1, "Bye", "INTJ", "SpaceAfter=No")])
    )
    conv = run_conv(block, "nopunct_tok")
    assert conv.text == "Hi Bye\n"
    assert conv.sentences == ["Hi", "Bye"]
    assert conv.gold == [2, 6]
    assert conv.sentence_positions == [2, None, 6]
    assert conv.dropped_sentences == 1


def test_nopunct_tok_mwt_rules():
    # MWT surface dropped iff ALL covered words are PUNCT
    block = (
        "1-2\tdell'arte\t_\t_\t_\t_\t_\t_\t_\tSpaceAfter=Yes\n"
        + tok(1, "di", "ADP") + "\n"
        + tok(2, "arte", "NOUN") + "\n\n"
        + "1-2\t...!\t_\t_\t_\t_\t_\t_\t_\tSpaceAfter=No\n"
        + tok(1, ".", "PUNCT") + "\n"
        + tok(2, "!", "PUNCT") + "\n\n"
        + tok(1, "word", "NOUN", "SpaceAfter=No") + "\n\n"
    )
    conv = run_conv(block, "nopunct_tok")
    # dell'arte kept (ADP+NOUN), its trailing space is the one gap space;
    # ...! dropped (all PUNCT, SpaceAfter=No adds no ws); word glued by SAs
    assert conv.text == "dell'arte word\n"
    assert conv.sentences == ["dell'arte", "word"]
    assert conv.gold == [9, 14]
    assert conv.sentence_positions == [9, None, 14]
    assert conv.dropped_sentences == 1


def test_mwt_mixed_punct_words_kept_as_surface():
    # MWT covering PUNCT + VERB words is kept (surface form unchanged)
    block = (
        "1-2\tgogo\t_\t_\t_\t_\t_\t_\t_\tSpaceAfter=No\n"
        + tok(1, "«", "PUNCT") + "\n"
        + tok(2, "go", "VERB", "SpaceAfter=No") + "\n\n"
    )
    conv = run_conv(block, "nopunct_tok")
    assert conv.text == "gogo\n"


# ------------------------------------------------------------ nopunct_all
def test_nopunct_all_removes_every_punct_char_and_drops_empty_forms():
    block = sent([tok(1, "don't", "VERB", "SpaceAfter=No"),
                  tok(2, "-", "PUNCT", "SpaceAfter=No"),
                  tok(3, "stop", "VERB", "SpaceAfter=No"),
                  tok(4, "!", "PUNCT", "SpaceAfter=No"),
                  tok(5, "?!", "PUNCT", "SpaceAfter=No")])
    conv = run_conv(block, "nopunct_all")
    assert conv.text == "dontstop\n"
    assert conv.gold == [8]


def test_nopunct_all_drops_only_punct_sentence_and_keeps_one_gap_space():
    block = (
        sent([tok(1, "Hi", "INTJ", "SpaceAfter=No")])
        + sent([tok(1, "«?!»", "PUNCT")])          # vanishes, gap ws kept
        + sent([tok(1, "Bye", "INTJ", "SpaceAfter=No")])
    )
    conv = run_conv(block, "nopunct_all")
    assert conv.text == "Hi Bye\n"
    assert conv.sentences == ["Hi", "Bye"]
    assert conv.gold == [2, 6]
    assert conv.sentence_positions == [2, None, 6]
    assert conv.dropped_sentences == 1
    assert ud_text.segments_to_offsets(conv.text, conv.sentences) == \
        set(conv.gold)


def test_nopunct_all_empty_paragraph_collapses_with_count():
    block = (
        "# newpar\n"
        + sent([tok(1, "Hi", "INTJ", "SpaceAfter=No")])
        + "# newpar\n"
        + sent([tok(1, "?", "PUNCT", "SpaceAfter=No")])   # empty paragraph
        + "# newpar\n"
        + sent([tok(1, "Bye", "INTJ", "SpaceAfter=No")])
    )
    conv = run_conv(block, "nopunct_all")
    assert conv.text == "Hi\n\nBye\n"
    assert conv.dropped_paragraphs == 1
    assert conv.dropped_sentences == 1
    assert conv.gold == [2, 7]


# ------------------------------------------------------------------- lower
def test_lower_form_rules():
    assert variants.lower_form("Hello") == "hello"
    assert variants.lower_form("İstanbul", turkish=True) == "istanbul"
    assert variants.lower_form("İstanbul", turkish=False) == "İstanbul"
    assert variants.lower_form("I", turkish=True) == "ı"
    assert variants.lower_form("I", turkish=False) == "i"
    # İ (U+0130) lowercases to two code points: length must be preserved
    assert len(variants.lower_form("İstanbul")) == 8
    for turkish in (True, False):
        assert len(variants.lower_form("ABC-İD", turkish)) == len("ABC-İD")


def test_lower_variant_text():
    block = sent([tok(1, "Hello", "INTJ"),
                  tok(2, "WORLD", "NOUN", "SpaceAfter=No")])
    conv = run_conv(block, "lower")
    assert conv.text == "hello world\n"
    assert conv.gold == [11]


def test_lower_variant_turkish_dotted_I():
    block = sent([tok(1, "İstanbul", "PROPN"),
                  tok(2, "I", "PRON", "SpaceAfter=No")])
    tr = run_conv(block, "lower")          # language-neutral by default
    assert tr.text == "İstanbul i\n"       # İ lowercases to 2 cps: kept
    tr2 = run_conv(block, None, hook=variants.make_hook("lower", turkish=True))
    assert tr2.text == "istanbul ı\n"
    assert tr2.gold == [10]                # İ->i is length preserving
    assert len(tr2.text) == len(tr.text)


def test_nopunct_all_lower_composition():
    block = sent([tok(1, "Hello,", "INTJ"),
                  tok(2, "World!", "PROPN", "SpaceAfter=No")])
    conv = run_conv(block, "nopunct_all_lower")
    assert conv.text == "hello world\n"
    assert conv.gold == [11]


# ------------------------------------------------------------------- flat
def test_to_flat_joins_with_single_space():
    # ends: after "."(3) -> 4; after "."(10) -> 11; after "."(18) -> 19
    text = "A b. \n\nC d.  \n\nE f.\n"   # trailing spaces + final newline
    flat, gold, cells = variants.to_flat(text, [4, 11, 19])
    assert flat == "A b. C d. E f."
    assert gold == [4, 9, 14]
    assert "\n" not in flat
    assert not flat.startswith(" ") and "  " not in flat


def test_to_flat_drops_empty_cells():
    text = "x.\n\n\n\n\ny.\n"   # leftover newline run between paragraphs
    flat, gold, cells = variants.to_flat(text, [2, 8])
    assert flat == "x. y."
    assert gold == [2, 4]


def test_run_builder_both_layouts_walker_clean(tmp_path=None):
    block = (
        "# newpar\n"
        + sent([tok(1, "One", "NUM", "SpaceAfter=No"),
                tok(2, ".", "PUNCT", "SpaceAfter=No")])
        + "# newpar\n"
        + sent([tok(1, "Two", "NUM", "SpaceAfter=No"),
                tok(2, ".", "PUNCT", "SpaceAfter=No")])
    )
    import tempfile
    p = Path(tempfile.mkdtemp()) / "s.conllu"
    p.write_text(block, encoding="utf-8")
    for name in ("clean", "nopunct_tok"):
        vt = variants.run_builder([p], variants.make_hook(name))
        assert vt.flat_text.count("\n") == 0
        assert ud_text.segments_to_offsets(
            vt.flat_text, vt.sentences) == set(vt.flat_gold)
        if name == "clean":
            assert vt.text == "One.\n\nTwo.\n"
            assert vt.gold == [4, 10]       # para layout: para break shifts
            assert vt.flat_text == "One. Two."
            assert vt.flat_gold == [4, 9]


# ------------------------------------------------- mid-sentence NewPar=Yes
def test_mid_sentence_newpar_survives_corruption():
    block = sent([tok(1, "Hi", "INTJ", "SpaceAfter=No"),
                  tok(2, "«", "PUNCT", "NewPar=Yes|SpaceAfter=No"),
                  tok(3, "yo", "PRON", "SpaceAfter=No")])
    clean = run_conv(block)
    assert clean.text == "Hi\n\n«yo\n"
    conv = run_conv(block, "nopunct_tok")
    # paragraph break is emitted (structure kept); dropped "«" carried no ws
    assert conv.text == "Hi\n\nyo\n"
    assert conv.sentences == ["yo"]
    assert conv.gold == [6]
    assert conv.sentence_positions == [6]
    assert conv.dropped_sentences == 0


# ---------------------------------------------------------- module-level
def test_make_hook_rejects_unknown_variant():
    with pytest.raises(ValueError):
        variants.make_hook("nope")


def test_variant_list_complete():
    assert variants.VARIANTS == ["clean", "nopunct_tok", "nopunct_all",
                                "lower", "nopunct_all_lower"]
    assert variants.LAYOUTS == variants.VARIANTS + \
        [v + "_flat" for v in variants.VARIANTS]


def test_clean_variant_matches_plain_build_on_real_file_excerpts():
    # a 3-sentence block with a quotation MWT-like sequence is not needed;
    # here: paragraph marks + SpaceAfter mix, using a real file
    repo = Path(__file__).resolve().parents[1] / "data" / "ud219" / \
        "UD_English-EWT"
    files = sorted(repo.glob("*-ud-dev.conllu"))
    if not files:
        pytest.skip("ud219 clone not present")
    plain = ud_text.build_from_conllu(files, wrap=False)
    hooked = variants.run_builder(files, variants.make_hook("clean"))
    assert hooked.text == plain.text
    assert hooked.sentences == plain.sentences
    assert hooked.gold == sorted(plain.gold)
