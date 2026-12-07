"""Tests for microsplit.distill0 (Phase-0 decisive experiment).

Focus (per task): the clean->corrupted probability mapping (deleted
sentence-final punctuation, quotes, multi-byte scripts, Turkish casing),
the corruption semantics against microsplit.variants, the token-target
rule, view splitting, and the statistics helpers.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from microsplit import distill0 as d0  # noqa: E402
from microsplit import metrics2  # noqa: E402

DATA = (Path(__file__).resolve().parents[1] / "data" / "v219")


# ------------------------------------------------------------- corruption --
def test_corrupt_basic_rules():
    v = d0.corrupt_text("Hello, World!  Next line.")
    assert v.text == "hello world next line"
    v = d0.corrupt_text("a  b")                      # run collapses
    assert v.text == "a b"
    v = d0.corrupt_text("  leading and trailing  ")
    assert v.text == "leading and trailing"
    v = d0.corrupt_text("a,b")                      # glued chars stay glued
    assert v.text == "ab"
    v = d0.corrupt_text("a , b")                    # dropped chars in gap
    assert v.text == "a b"
    v = d0.corrupt_text("He said: \"Stop!\" Now.")
    assert v.text == "he said stop now"


def test_corrupt_empty_and_punct_only():
    v = d0.corrupt_text("!!! ... ???")
    assert v.text == "" and len(v.kept_clean_idx) == 0
    v = d0.corrupt_text("   ")
    assert v.text == ""
    assert d0.map_clean_probs(np.array([0.5, 0.5, 0.5]), v, 3).shape == (0,)


def test_turkish_casing():
    # İ -> i, I -> ı under the Turkish rule (variants.py _TR_MAP)
    v = d0.corrupt_text("İSTANBUL'DA", turkish=True)
    assert v.text == "istanbulda"
    v = d0.corrupt_text("İSTANBUL'DA", turkish=False)
    # non-Turkish: İ lowercases to two code points -> stays unchanged
    assert v.text == "İstanbul'da".replace("'", "")
    v = d0.corrupt_text("DIŞARIDA I", turkish=True)
    assert v.text == "dışarıda ı"
    # a character whose lowercase is >1 code point stays (İ -> i + U+0307)
    v = d0.corrupt_text("İ", turkish=False)
    assert v.text == "İ"
    assert len("İ".lower()) == 2


def test_multibyte_scripts_and_roundtrip():
    hi = "नमस्ते, आप कैसे हैं? यह एक वाक्य है।"
    v = d0.corrupt_text(hi)
    assert v.text == "नमस्ते आप कैसे हैं यह एक वाक्य है"
    # char indices (not bytes): kept clean idx round-trips to corrupted pos
    for k, (ci, qi) in enumerate(zip(v.kept_clean_idx, v.corr_pos_of_kept)):
        assert v.text[qi] == d0.lower_char(hi[ci])
        assert hi[ci].isspace() is False
    ko = "안녕하세요! 반갑습니다. 이것은 한국어입니다."
    v = d0.corrupt_text(ko)
    assert v.text == "안녕하세요 반갑습니다 이것은 한국어입니다"


# ------------------------------------------------------- prob mapping ------
def test_map_probs_sentence_end_punctuation():
    clean = "word. Next"
    v = d0.corrupt_text(clean)
    assert v.text == "word next"
    # probs: after 'd' 0.1, after '.' 0.9, after space 0.0, after 't' 0.05
    probs = np.array([0.0, 0.0, 0.0, 0.1, 0.9, 0.0, 0.0, 0.0, 0.0, 0.05])
    mapped = d0.map_clean_probs(probs, v, len(clean))
    # kept: d at clean 3 -> corr 3 ; 'Next' at corr 5..8
    assert mapped[3] == pytest.approx(0.9)   # max(0.1, 0.9, 0.0) merged
    assert mapped[8] == pytest.approx(0.05)
    full = d0.spread_full(mapped, v.text)
    assert full[4] == pytest.approx(0.9)    # space inherits previous value
    assert full[3] == pytest.approx(0.9)


def test_map_probs_max_over_merge_and_quotes():
    clean = 'He said "Stop." Then he left.'
    v = d0.corrupt_text(clean)
    assert v.text == "he said stop then he left"
    probs = np.zeros(len(clean))
    pi = clean.index("Stop") + 3               # clean index of 'p'
    probs[pi] = 0.3                            # after 'p' inside word
    probs[clean.index(".")] = 0.95             # sentence end inside quotes
    mapped = d0.map_clean_probs(probs, v, len(clean))
    qi = int(v.corr_pos_of_kept[list(v.kept_clean_idx).index(pi)])
    # '.', '"' and ' ' after 'p' all merge into p -> max wins
    assert mapped[qi] == pytest.approx(0.95)
    # boundary offset after '.' maps to corrupted offset after 'p'
    off = d0.map_offsets_clean_to_corr([clean.index(".") + 1], v, len(clean))
    assert off == [qi + 1]
    # without the sentence end, the word-internal value survives
    probs[clean.index(".")] = 0.0
    mapped = d0.map_clean_probs(probs, v, len(clean))
    assert mapped[qi] == pytest.approx(0.3)


def test_map_probs_two_boundaries_and_offsets():
    clean = "A. B"
    v = d0.corrupt_text(clean)
    assert v.text == "a b"
    probs = np.array([0.1, 0.9, 0.0, 0.2])
    mapped = d0.map_clean_probs(probs, v, len(clean))
    assert mapped[0] == pytest.approx(0.9)
    assert mapped[2] == pytest.approx(0.2)
    full = d0.spread_full(mapped, v.text)
    assert full[1] == pytest.approx(0.9)
    assert d0.map_offsets_clean_to_corr([2], v, len(clean)) == [1]
    assert d0.map_offsets_clean_to_corr([4], v, len(clean)) == [3]


def test_boundary_offsets_strict_greater():
    probs = np.array([0.25, 0.2500001, 0.2499, 1.0])
    assert d0.boundary_offsets(probs, 0.25) == [2, 4]


def test_quantize_roundtrip():
    p = np.array([0.0, 0.5, 1.0, 0.123456, 0.996])
    q = d0.dequantize_u8(d0.quantize_u8(p))
    # uint8 grid step 1/255; rounding is exact up to one grid step
    assert np.abs(q - p).max() <= 1.0 / 255 + 1e-9
    assert d0.quantize_u8([0.0, 1.0]).tolist() == [0, 255]


# ---------------------------------------------- consistency with variants --
TOK = "{id}\t{form}\t{lemma}\t{upos}\t_\t_\t_\t_\t_\t{misc}"


def _tok(i, form, upos, misc=""):
    return TOK.format(id=i, form=form, lemma=form.lower(), upos=upos,
                      misc=misc)


def _sent(lines):
    return "\n".join(["# sent_id = s", *lines]) + "\n\n"


@pytest.mark.parametrize("variant", ["nopunct_all_lower", "lower",
                                     "nopunct_all"])
def test_matches_variants_builder(variant):
    import unicodedata

    from microsplit import ud_text, variants

    block = (
        _sent([_tok(1, "Hello", "INTJ", "SpaceAfter=No"),
               _tok(2, ",", "PUNCT"),
               _tok(3, "world", "NOUN"),
               _tok(4, "!", "PUNCT")])
        + _sent([_tok(1, "He", "PRON"),
                 _tok(2, "said", "VERB", "SpaceAfter=No"),
                 _tok(3, ".", "PUNCT", "SpaceAfter=No")])
    )

    def build(hook):
        conv = ud_text.ConlluToText(wrap=False, on_token=hook)
        for line in block.strip("\n").split("\n"):
            conv.feed(line)
        text, sentences, gold = conv.finish()
        return text

    clean_text = build(None)
    hooked_text = build(variants.make_hook(variant, turkish=False))
    turkish = variant in ("lower", "nopunct_all_lower")
    for line_c, line_v in zip(clean_text.split("\n\n"),
                              hooked_text.split("\n\n")):
        ref = " ".join(line_v.strip().split())
        if variant == "nopunct_all":
            mine = "".join(ch for ch in line_c.strip()
                           if unicodedata.category(ch)[0] != "P")
            mine = " ".join(mine.split())
        elif variant == "lower":
            mine = " ".join("".join(d0.lower_char(ch) for ch in
                                   line_c.strip()).split())
        else:
            mine = d0.corrupt_text(line_c.strip(), turkish=turkish).text
        assert mine == ref, f"{variant}: {mine!r} != {ref!r}"


@pytest.mark.skipif(not (DATA / "Turkish-IMST" / "test" / "clean").exists(),
                    reason="v219 data not present")
def test_matches_v219_turkish_imst_first_paragraph():
    from microsplit import variants  # noqa: F401

    clean = (DATA / "Turkish-IMST" / "test" / "clean" /
             "text.txt").read_text(encoding="utf-8")
    corr = (DATA / "Turkish-IMST" / "test" / "nopunct_all_lower" /
            "text.txt").read_text(encoding="utf-8")
    lc, lv = clean.split("\n\n")[0].strip(), corr.split("\n\n")[0].strip()
    mine = d0.corrupt_text(lc, turkish=True)
    assert mine.text == " ".join(lv.split())


@pytest.mark.skipif(not (DATA / "Korean-Kaist" / "test" / "clean").exists(),
                    reason="v219 data not present")
def test_matches_v219_korean_first_paragraph():
    clean = (DATA / "Korean-Kaist" / "test" / "clean" /
             "text.txt").read_text(encoding="utf-8")
    corr = (DATA / "Korean-Kaist" / "test" / "nopunct_all_lower" /
            "text.txt").read_text(encoding="utf-8")
    lc, lv = clean.split("\n\n")[0].strip(), corr.split("\n\n")[0].strip()
    mine = d0.corrupt_text(lc, turkish=False)
    assert mine.text == " ".join(lv.split())


# ------------------------------------------------------------- blocks ------
def test_build_blocks_targets_and_split():
    text = ("Ab cd. Ef gh! " * 40).strip()
    tgt = d0.quantize_u8(np.linspace(0, 1, len(text)))
    ids, tg, info = d0.build_blocks(text, tgt, block_tokens=8)
    from microsplit import probes
    tids, starts, ends = probes.tokenize_text(text)
    # first block = first 8 tokens of the text
    assert ids.shape == (len(tids) // 8, 8)
    assert ids[0].tolist() == tids[:8]
    assert tg[0].tolist() == tgt[np.asarray(ends[:8]) - 1].tolist()
    assert info["n_blocks"] * 8 + info["dropped_tail_tokens"] == len(tids)


def test_build_blocks_min_max_start():
    text = " ".join(f"w{i}" for i in range(200))
    tgt = np.zeros(len(text), dtype=np.uint8)
    _, t_all = None, None
    ids_a, _, info_a = d0.build_blocks(text, tgt, block_tokens=4)
    ids_b, _, info_b = d0.build_blocks(text, tgt, block_tokens=4,
                                       min_start=100)
    assert info_b["n_tokens_kept"] < info_a["n_tokens_kept"]
    ids_c, _, info_c = d0.build_blocks(text, tgt, block_tokens=4,
                                       max_start=100)
    assert info_c["n_tokens_kept"] + info_b["n_tokens_kept"] <= \
        info_a["n_tokens_kept"] + 1


def test_view_split():
    clean = "x" * 3000
    v = d0.corrupt_text(clean)
    b = d0.view_split_position(3000)
    assert b == 1000
    c0 = d0.corr_split_position(v, 3000)
    assert c0 == 1000          # identity map for pure-letters text
    v2 = d0.corrupt_text("x." * 1500)      # half the chars are dropped punct
    c02 = d0.corr_split_position(v2, 3000)
    assert v2.text[c02] == "x"
    assert v2.kept_clean_idx[np.searchsorted(v2.kept_clean_idx, 1000,
                                             side="left") >=
                             np.arange(len(v2.kept_clean_idx))].size > 0


# --------------------------------------------------------- decontamination --
def test_v219_sentences_and_contamination():
    sents, sources = d0.v219_sentences(DATA, "en", min_chars=30)
    assert len(sents) > 100 and sents
    pref = d0.build_decontam_prefixes(sents)
    some = sents[0]
    doc = "blah blah " + some + " more text here"
    assert d0.document_contaminated(doc, pref)
    assert d0.document_contaminated(some, pref)
    # a short doc and an unrelated doc are clean
    assert not d0.document_contaminated("short", pref)
    assert not d0.document_contaminated(
        "completely unrelated web text about dogs and cats.", pref)
    # substring match must not require sentence-aligned boundaries
    assert d0.document_contaminated("xx" + some + "yy", pref)


# ------------------------------------------------------------ assembly ----
def test_assemble_language(tmp_path):
    docs = [{"id": f"d{i}", "text": "x" * 100} for i in range(30)]
    p = tmp_path / "raw.jsonl"
    with open(p, "w", encoding="utf-8") as f:
        for rec in docs:
            f.write(json.dumps(rec) + "\n")
    train, dev, meta = d0.assemble_language(p, train_chars=550,
                                            dev_chars=250)
    assert train.startswith("x")
    assert len(train) >= 550 and len(dev) >= 250
    assert meta["train_docs"] == 6 and meta["dev_docs"] == 3
    assert meta["train_doc_ids"] == [f"d{i}" for i in range(6)]


# ----------------------------------------------------------- statistics ----
def test_macro_paired_bootstrap_point_and_bounds():
    rng = np.random.default_rng(0)
    sets_a, sets_b = [], []
    for _ in range(3):
        tp = rng.integers(50, 100, size=40)
        fn = rng.integers(0, 10, size=40)
        sets_a.append((tp, tp // 3, fn))
        sets_b.append((tp - rng.integers(0, 5, size=40),
                       tp // 3 + rng.integers(0, 6, size=40), fn))
    per_set = [metrics2.f1_from_counts(*a) - metrics2.f1_from_counts(*b)
               for a, b in zip(sets_a, sets_b)]
    res = d0.macro_paired_bootstrap(sets_a, sets_b, n=2000, seed=0)
    assert res["delta"] == pytest.approx(float(np.mean(per_set)))
    assert res["ci_low"] <= res["delta"] <= res["ci_high"]
    single = [((np.array([10]), np.array([1]), np.array([2])),)
              for _ in range(2)]
    res2 = d0.macro_paired_bootstrap(
        [s[0] for s in single], [s[0] for s in single], n=100)
    assert res2["delta"] == 0.0 and res2["ci_low"] == 0.0


def test_counts_for_offsets_matches_metrics2():
    pred = [5, 12, 20]
    gold = [5, 12, 25]
    tp, fp, fn = d0.counts_for_offsets(pred, gold, 30, unit_chars=10)
    tot = metrics2.f1_from_counts(tp, fp, fn)
    assert tot == pytest.approx(2 / 3)   # tp=2 fp=1 fn=1


# --------------------------------------------- torch replica of predict_proba --
@pytest.mark.skipif(not Path.home().joinpath(
    ".cache/huggingface/hub/models--segment-any-text--sat-1l-sm").exists(),
    reason="sat-1l-sm not cached")
def test_predict_proba_torch_matches_onnx():
    import os
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(v, "2")
    import torch
    torch.set_num_threads(2)
    import onnxruntime as ort
    from wtpsplit import SaT
    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    so.inter_op_num_threads = 1
    sat = SaT("sat-1l-sm", ort_providers=["CPUExecutionProvider"],
              ort_kwargs={"sess_options": so})
    model = d0.load_student_torch()
    text = ("Der schnelle braune Fuchs springt über den faulen Hund. "
            "Zweiter Satz folgt hier! Und ein dritter? Ja. "
            "Это русский текст, который тоже должен работать. "
            "이것은 한국어 문장입니다. 다음 문장도 있습니다.")
    p_onnx = np.asarray(sat.predict_proba(
        text, stride=256, block_size=512, batch_size=32))
    p_torch = d0.predict_proba_torch(model, text, stride=256, batch_size=32)
    # fp16 ONNX vs fp32 torch: agreement to ~1e-2 on probabilities
    assert np.abs(p_onnx - p_torch).max() < 2e-2
    assert p_torch.shape == (len(text),)
