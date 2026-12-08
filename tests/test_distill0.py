"""Tests for microsplit.distill0 (Phase-0 decisive experiment).

Focus (per task): the clean->corrupted probability mapping (deleted
sentence-final punctuation, quotes, multi-byte scripts, Turkish casing),
the corruption semantics against microsplit.variants, the token-target
rule, view splitting, and the statistics helpers.

Q13 (decision D1, docs/STATUS.md): G0c is evaluated on the UD 2.19 dev
splits, never on the test splits. Tests here cover the dev-split
resolution and cutting in scripts/distill0/eval_arm.py, the default-run
guard in scripts/distill0/run_full.sh (test only via D0_EVAL_TEST=1)
and the D1 gate verdict in scripts/distill0/analyze.py.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from microsplit import distill0 as d0  # noqa: E402
from microsplit import metrics2  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data" / "v219"

sys.path.insert(0, str(REPO / "scripts" / "distill0"))
import analyze  # noqa: E402  (distill0 analysis: D1 verdict)
import eval_arm  # noqa: E402  (distill0 arm evaluation: D1 dev split)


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


# --------------------------------- Q13: G0c on the dev splits (D1) --------

SENT = "wwwwwwww."          # 9 chars: a one-word sentence
RUN_FULL = REPO / "scripts" / "distill0" / "run_full.sh"
TEST_GUARD = 'if [ "${D0_EVAL_TEST:-0}" = "1" ]; then'


def _build_text(paras):
    """text + gold sentence-end offsets from paragraphs of sentences."""
    text = ""
    gold = []
    for pi, para in enumerate(paras):
        if pi:
            text += "\n\n"
        for si, sent in enumerate(para):
            if si:
                text += " "
            text += sent
            gold.append(len(text))
    return text, gold


def _mk_v219(root, tb, split, paras_by_variant):
    """Tiny synthetic v219 layout (build_v219 conventions): per variant
    text.txt/gold.json/para.json, per split a meta.json whose units are
    the sentence spans tiling the text (unit_spans of the gold ends)."""
    from microsplit import triggers

    units_by_variant = {}
    for variant, paras in paras_by_variant.items():
        d = root / tb / split / variant
        d.mkdir(parents=True, exist_ok=True)
        text, gold = _build_text(paras)
        para_ends = sorted(triggers.paragraph_end_offsets(text))
        (d / "text.txt").write_text(text, encoding="utf-8")
        (d / "gold.json").write_text(json.dumps(gold), encoding="utf-8")
        (d / "para.json").write_text(json.dumps(para_ends),
                                     encoding="utf-8")
        units = []
        start = 0
        for g in gold:
            units.append([start, g])
            start = g
        if not units:
            units = [[0, len(text)]]
        else:
            units[-1][1] = len(text)
        units_by_variant[variant] = units
    (root / tb / split / "meta.json").write_text(
        json.dumps({"units": units_by_variant, "unit_type": "sentence"}),
        encoding="utf-8")
    return units_by_variant


def test_eval_arm_dev_split_resolution_and_cut(tmp_path):
    tb = "TB-para"
    paras = [[SENT] * 3, [SENT] * 3]     # 29 + "\n\n" + 29 = 60 chars
    _mk_v219(tmp_path, tb, "dev",
             {"clean": paras, "nopunct_all_lower": paras})
    _mk_v219(tmp_path, tb, "test",
             {"clean": paras, "nopunct_all_lower": paras})
    bench = {"treebank": tb, "variant": "clean", "cut": 40,
             "cut_mode": "paragraph"}

    # dev longer than the test cut: the project cut rule (compute_slice)
    # finds the paragraph boundary at 29 (within the last 1000 chars of
    # the limit 40) and cuts right after the blank line
    text, gold, para, units, info = eval_arm.resolve_case(
        tmp_path, "dev", "bench", bench)
    assert (info["cut"], info["cut_mode"]) == (31, "paragraph")
    assert info["file_chars"] == 60 and info["test_cut"] == 40
    assert info["dev_shorter_than_test_cut"] is False
    assert info["file"].endswith(f"{tb}/dev/clean/text.txt")
    assert len(text) == 31 and text.endswith("\n\n")
    assert gold == {9, 19, 29}           # ends 40, 50, 60 are >= cut
    assert para == {29}
    # probes.load_set's cut surgery drops the unit spanning the cut (the
    # tail before the cut is covered by no unit) - the same protocol the
    # test-split bench cuts use (smoke eval EWT clean: 13 units vs 14 in
    # bench_text.json), so dev must behave identically
    assert units == [[0, 9], [9, 19], [19, 29]]

    # no paragraph boundary anywhere near the limit -> whitespace cut
    tb2 = "TB-flat"
    flat = [[SENT] * 6]                   # 59 chars, no blank line
    _mk_v219(tmp_path, tb2, "dev",
             {"clean": flat, "nopunct_all_lower": flat})
    bench_ws = {"treebank": tb2, "variant": "clean", "cut": 40,
                "cut_mode": "whitespace"}
    text, gold, para, units, info = eval_arm.resolve_case(
        tmp_path, "dev", "bench", bench_ws)
    assert (info["cut"], info["cut_mode"]) == (40, "whitespace")
    assert len(text) == 40 and text[39] == " "
    assert gold == {9, 19, 29, 39}
    assert para == set()
    # the unit [39, 49) spans the cut 40 and is dropped, not truncated
    assert units == [[0, 9], [9, 19], [19, 29], [29, 39]]

    # dev text shorter than the test cut -> the whole dev text
    bench_big = {"treebank": tb, "variant": "clean", "cut": 200,
                 "cut_mode": "paragraph"}
    text, gold, para, units, info = eval_arm.resolve_case(
        tmp_path, "dev", "bench", bench_big)
    assert (info["cut"], info["cut_mode"]) == (60, "full")
    assert info["dev_shorter_than_test_cut"] is True
    assert len(text) == 60
    # load_set keeps gold ends strictly below the cut, so the final end
    # (== len(text) == cut here) is dropped - existing semantics
    assert gold == {9, 19, 29, 40, 50}

    # --cut full: the whole dev text, no test-cut bookkeeping
    text, gold, para, units, info = eval_arm.resolve_case(
        tmp_path, "dev", "full", bench)
    assert info["cut"] is None and info["cut_mode"] == "full"
    assert "test_cut" not in info and len(text) == 60

    # the test split keeps the fixed bench cut, unchanged
    text, gold, para, units, info = eval_arm.resolve_case(
        tmp_path, "test", "bench", bench)
    assert (info["cut"], info["cut_mode"]) == (40, "paragraph")
    assert info["file"].endswith(f"{tb}/test/clean/text.txt")
    assert gold == {9, 19, 29}
    assert "dev_shorter_than_test_cut" not in info


def test_eval_arm_list_records(tmp_path, capsys):
    tb = "TB-list"
    paras = [[SENT] * 3, [SENT] * 3]
    _mk_v219(tmp_path, tb, "dev",
             {"clean": paras, "nopunct_all_lower": paras})
    bench = {"records": {f"{tb}__clean": {
        "treebank": tb, "variant": "clean", "cut": 40,
        "cut_mode": "paragraph"}}}
    eval_arm.list_records(bench, "dev", "bench", tmp_path)
    out = capsys.readouterr().out
    assert "split dev cut bench records 1" in out
    assert f"treebank={tb} variant=clean" in out
    assert "chars=60 cut=31 cut_mode=paragraph" in out
    assert "test_cut=40" in out
    assert "dev_shorter_than_test_cut=False" in out
    assert "total evaluated chars: 31" in out


def test_eval_arm_defaults_and_output_name():
    args = eval_arm.build_parser().parse_args(
        ["--arm", "A0", "--model", "sat-1l-sm"])
    assert args.split == "dev" and args.cut == "bench"
    assert args.list is False and args.oracle is False
    assert eval_arm.out_name(args) == "A0_dev_bench_s256.json"
    # --list needs neither --arm nor --model
    args = eval_arm.build_parser().parse_args(["--list"])
    assert args.split == "dev" and args.list is True


def test_run_full_default_run_never_references_test_split():
    text = RUN_FULL.read_text(encoding="utf-8")
    assert TEST_GUARD in text
    before, after = text.split(TEST_GUARD, 1)
    # default run: dev evaluation only, never the test splits
    assert "--split dev" in before
    assert "--split test" not in before
    for name in re.findall(r'run_phase "(eval_[^"]+)"', before):
        assert "_dev_" in name, name
    # the test split is reachable only behind D0_EVAL_TEST=1, with a
    # warning, and those phases carry the split in their names
    assert "--split test" in after
    assert "WARNING" in after
    for name in re.findall(r'run_phase "(eval_[^"]+)"', after):
        assert "_test_" in name, name
    # no other phase changed: same names, same analyze command (which
    # now defaults to the dev split in analyze.py)
    for phase in ("prep_decontam", "fetch", "assemble", "teacher_clean",
                  "blocks", "train_A1", "teacher_corr", "blocks_a2",
                  "train_A2", "export_A1", "export_A2", "analyze"):
        assert f"run_phase {phase} " in text
    assert ('run_phase analyze "$PY" scripts/distill0/analyze.py'
            ' || exit 1') in text
    # eval_arm.py defaults to the dev split too
    esrc = (REPO / "scripts" / "distill0" / "eval_arm.py"
            ).read_text(encoding="utf-8")
    assert 'choices=["dev", "test"], default="dev"' in esrc


def test_analyze_gate_verdict():
    # PASS: noisy +12 points, clean unchanged
    v = analyze.gate_verdict(0.90, 0.53, 0.90, 0.65)
    assert v["verdict"] == "PASS"
    assert v["noisy_gain_points"] == pytest.approx(12.0, abs=1e-9)
    assert v["clean_within_slack"] is True
    # FAIL: noisy gain below 5 points
    v = analyze.gate_verdict(0.90, 0.53, 0.90, 0.56)
    assert v["verdict"] == "FAIL"
    assert v["noisy_gain_points"] < 5.0
    # CONTINUE: noisy gain between 5 and 10 points
    v = analyze.gate_verdict(0.90, 0.53, 0.90, 0.60)
    assert v["verdict"] == "CONTINUE"
    assert 5.0 <= v["noisy_gain_points"] < 10.0
    assert "P1a" in v["reason"]
    # the clean -0.3 condition: a large noisy gain is not a PASS when
    # the clean drop exceeds 0.3 points
    v = analyze.gate_verdict(0.90, 0.53, 0.895, 0.65)
    assert v["verdict"] == "CONTINUE"
    assert v["clean_within_slack"] is False
    assert v["noisy_gain_points"] >= 10.0
    # ... and it is a PASS when the drop stays within the slack
    v = analyze.gate_verdict(0.90, 0.53, 0.8971, 0.65)
    assert v["verdict"] == "PASS"
    assert v["clean_delta_points"] >= -0.3


def _mk_eval_doc(arm, variant_counts):
    """Synthetic eval_arm output doc: one treebank, two variants, one
    set per variant with a single unit of the given (tp, fp, fn)."""
    records = {}
    for variant, (tp, fp, fn) in variant_counts.items():
        f1 = metrics2.f1_from_counts(np.array([tp]), np.array([fp]),
                                     np.array([fn]))
        records[f"TB-x__{variant}"] = {
            "treebank": "TB-x", "variant": variant, "split": "dev",
            "file": f"TB-x/dev/{variant}/text.txt", "file_chars": 60,
            "cut": 31, "cut_mode": "paragraph", "chars": 31,
            "gold_n": 3, "para_n": 1, "units_n": 4, "n_segments": 3,
            "wall_s_single_pass": 0.0,
            "counts": {
                "standard": {"f1": f1, "tp": [tp], "fp": [fp],
                             "fn": [fn]},
                "nonpara": {"f1": f1, "tp": [tp], "fp": [fp],
                            "fn": [fn]},
            },
        }
    return {"arm": arm, "model": "synthetic", "split": "dev",
            "cut": "bench", "stride": 256, "threshold": 0.25,
            "sat_split_kwargs": {}, "threads": 1, "macro": {},
            "records": records, "total_wall_s": 0.0}


def test_analyze_dev_tables_and_verdict_end_to_end(tmp_path, capsys):
    eval_dir = tmp_path / "eval"
    eval_dir.mkdir()
    # A0: clean F1 1.0, noisy 2*2/(2*2+2) = 2/3
    # A1: clean F1 1.0, noisy 1.0 -> gain 33.3 points, clean 0 -> PASS
    for arm, counts in (
            ("A0", {"clean": (2, 0, 0), "nopunct_all_lower": (2, 0, 2)}),
            ("A1", {"clean": (2, 0, 0), "nopunct_all_lower": (2, 0, 0)})):
        doc = _mk_eval_doc(arm, counts)
        (eval_dir / f"{arm}_dev_bench_s256.json").write_text(
            json.dumps(doc), encoding="utf-8")
    # poison: a test-split result file that is not valid JSON; reading
    # it would raise, so it proves the dev analysis never touches it
    (eval_dir / "A0_test_bench_s256.json").write_text(
        "{not json", encoding="utf-8")

    analyze.main(["--eval-dir", str(eval_dir), "--out-prefix",
                  str(tmp_path), "--cuts", "bench", "--strides", "256",
                  "--n", "50"])
    out = capsys.readouterr().out
    assert "split dev: tables ['bench_s256']" in out
    assert ("macro nonpara clean: A0 100.00 [100.00, 100.00]"
            "  A1 100.00 [100.00, 100.00]" in out)
    assert ("macro nonpara nopunct_all_lower: A0 66.67 [66.67, 66.67]"
            "  A1 100.00 [100.00, 100.00]" in out)
    assert "TB-x__clean" in out and "TB-x__nopunct_all_lower" in out
    assert ("gate verdict D1 (bench cut, stride 256): PASS"
            in out)

    tables = json.loads(
        (tmp_path / "tables_dev.json").read_text(encoding="utf-8"))
    v = tables["bench_s256"]["verdict"]
    assert v["verdict"] == "PASS" and v["stride"] == 256
    assert v["a0_clean"] == pytest.approx(1.0)
    assert v["a0_noisy"] == pytest.approx(2 / 3)
    assert v["a1_clean"] == pytest.approx(1.0)
    assert v["a1_noisy"] == pytest.approx(1.0)
    assert v["noisy_gain_points"] == pytest.approx(100 * (1 - 2 / 3))
    md = (tmp_path / "tables_dev.md").read_text(encoding="utf-8")
    assert "gate verdict (D1)" in md and "**PASS**" in md
    assert "TB-x__clean" in md
    # the poison file is still there, unread
    assert (eval_dir / "A0_test_bench_s256.json"
            ).read_text(encoding="utf-8") == "{not json"


def test_analyze_defaults_to_dev_and_names_files_per_split():
    args = analyze.build_parser().parse_args([])
    assert args.split == "dev"
    assert analyze.eval_path(Path("e"), "A1", "dev", "bench", 64) == \
        Path("e") / "A1_dev_bench_s64.json"
    assert analyze.eval_path(Path("e"), "A1", "test", "full", 256) == \
        Path("e") / "A1_test_full_s256.json"


# ------------------------- Q15: --device flag (GPU training, D0_DEVICE) ----

RUN_SMOKE = REPO / "scripts" / "distill0" / "run_smoke.sh"


def test_train_device_flag_choices_and_default():
    import train
    args = train.build_parser().parse_args(["--arm", "A1"])
    assert args.device == "cpu"            # default: codeserver unchanged
    args = train.build_parser().parse_args(["--arm", "A1", "--device", "cuda"])
    assert args.device == "cuda"
    args = train.build_parser().parse_args(["--arm", "A1", "--device", "auto"])
    assert args.device == "auto"
    with pytest.raises(SystemExit):
        train.build_parser().parse_args(["--arm", "A1", "--device", "tpu"])


def test_train_resolve_device():
    import torch
    import train
    assert train.resolve_device("cpu") == "cpu"
    # auto: cuda when available, cpu otherwise (codeserver: cpu)
    assert train.resolve_device("auto") == ("cuda"
                                           if torch.cuda.is_available()
                                           else "cpu")
    if torch.cuda.is_available():
        assert train.resolve_device("cuda") == "cuda"
    else:
        # an explicit cuda request on a machine without a GPU must fail
        # loudly, not silently fall back (a wrong-machine run would
        # otherwise look like a GPU run in its logs)
        with pytest.raises(SystemExit):
            train.resolve_device("cuda")


def test_train_build_batch_cpu_path():
    import torch
    import train
    rng = np.random.default_rng(0)
    n, L = 4, 16
    blocks = {
        "ids": rng.integers(5, 1000, (n, L), dtype=np.int32),
        "targets": rng.integers(0, 256, (n, L), dtype=np.uint8),
    }
    ids, att, tgt = train.build_batch(blocks, 1, 2, device="cpu")
    assert ids.shape == (2, L + 2) and att.shape == (2, L + 2)
    assert tgt.shape == (2, L)      # per-token targets, no CLS/SEP
    assert ids.dtype == torch.int64 and att.dtype == torch.float32
    assert tgt.dtype == torch.float32
    assert int(ids[0, 0]) == 0 and int(ids[0, -1]) == 2   # CLS / SEP
    assert np.array_equal(ids[:, 1:-1].numpy(), blocks["ids"][1:3])
    assert np.allclose(att.numpy(), 1.0)
    assert np.allclose(
        tgt.numpy(), blocks["targets"][1:3].astype(np.float32) / 255.0)


def test_run_full_d0_device_default_cpu_wired_to_train_phases_only():
    text = RUN_FULL.read_text(encoding="utf-8")
    # default cpu: codeserver behaviour unchanged when D0_DEVICE is unset
    assert 'D0_DEVICE="${D0_DEVICE:-cpu}"' in text
    # both training phases take the device; nothing else does (the teacher
    # and the eval/export phases run ONNX Runtime on the CPU)
    for phase in ("train_A1", "train_A2"):
        m = re.search(rf'run_phase {phase} (.*?)\|\| exit 1', text, re.S)
        assert m and '--device "$D0_DEVICE"' in m.group(1)
    assert text.count('--device "$D0_DEVICE"') == 2
    # hyperparameters untouched: batch/lr/warmup/seed still come from d0
    assert "--batch" not in text and "--lr" not in text
    assert '--threads "$D0_THREADS"' in text


def test_run_smoke_output_overrides_and_device():
    text = RUN_SMOKE.read_text(encoding="utf-8")
    # defaults are the original, committed smoke locations
    assert 'OUT="${D0_SMOKE_OUT:-$ROOT/results/distill0/smoke}"' in text
    assert 'DATA="${D0_SMOKE_DATA:-$ROOT/data/distill_pilot/smoke}"' in text
    # the training phases take the device (default cpu), and they are the
    # only phases that do (teacher/export/eval have no --device)
    assert 'D0_DEVICE="${D0_DEVICE:-cpu}"' in text
    assert text.count('--device "$D0_DEVICE"') == 2
    for line in text.splitlines():
        if "scripts/distill0/teacher.py" in line \
                or "scripts/distill0/eval_arm.py" in line \
                or "scripts/distill0/export_student.py" in line:
            assert "--device" not in line, line
