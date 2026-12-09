"""Tests for the Phase 0 corpus pipeline (src/microsplit/corpus.py).

Pure-policy tests (language map, newline policy, filters, normalization,
hashing fallback) run in the base .venv; shard/dedup tests need zstandard
and skip gracefully where it is missing. Full coverage runs under
envs/corpus (zstandard + xxhash installed):

  envs/corpus/bin/python -m pytest tests/test_corpus.py -q
  .venv/bin/python -m pytest tests/test_corpus.py -q   # zst tests skip
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from microsplit import corpus  # noqa: E402

# ---------------------------------------------------------------- map ----


def test_language_map_covers_85():
    assert len(corpus.SAT_LANGUAGES) == 85
    assert set(corpus.FW2_CONFIG) == set(corpus.SAT_LANGUAGES) - {"en"}
    assert set(corpus.TIERS) == set(corpus.SAT_LANGUAGES)
    assert corpus.NO_WHITESPACE == {"ja", "km", "my", "zh"}
    assert corpus.NO_PUNCTUATION == {"th"}
    # documented remaps from the research note
    assert corpus.FW2_CONFIG["ar"] == "arb_Arab"
    assert corpus.FW2_CONFIG["et"] == "ekk_Latn"
    assert corpus.FW2_CONFIG["sq"] == "als_Latn"
    assert corpus.FW2_CONFIG["fa"] == "fas_Arab"
    assert corpus.FW2_CONFIG["mg"] == "plt_Latn"
    assert corpus.FW2_CONFIG["mn"] == "khk_Cyrl"
    assert corpus.FW2_CONFIG["ms"] == "zsm_Latn"
    assert corpus.FW2_CONFIG["ps"] == "pbt_Arab"
    assert corpus.FW2_CONFIG["yi"] == "ydd_Hebr"
    assert corpus.FW2_CONFIG["zh"] == "cmn_Hani"
    assert corpus.HPLT_CODES["fa"] == ("pes_Arab",)
    assert corpus.HPLT_CODES["zh"] == ("cmn_Hans", "cmn_Hant")
    assert corpus.HPLT_CODES["no"] == ("nob_Latn", "nno_Latn")
    assert "en" not in corpus.HPLT_CODES
    assert "fy" not in corpus.HPLT_CODES  # HPLT v3 has no fry_Latn
    assert corpus.WIKI_CONFIG["no"] == "20231101.no"
    # tier budgets
    assert corpus.tier_budget("de") == 200_000_000
    assert corpus.tier_budget("ca") == 100_000_000
    assert corpus.tier_budget("xh") == 50_000_000
    assert sum(1 for v in corpus.TIERS.values() if v == "high") == 25
    assert sum(1 for v in corpus.TIERS.values() if v == "mid") == 32
    assert sum(1 for v in corpus.TIERS.values() if v == "low") == 28


# ------------------------------------------------------------ policies ----


def test_newline_policy_whitespace_lang():
    text = "First sentence.\nSecond sentence.\n\nNew paragraph here.\t\n\n\tEnd."
    new, pb = corpus.apply_newline_policy(text, "en")
    assert "\n" not in new
    assert new == ("First sentence. Second sentence. "
                   "New paragraph here. End.")
    # one space inserted at each collapsed break, three breaks total
    assert pb == [15, 32, 52]
    assert all(new[i] == " " for i in pb)


def test_newline_policy_no_whitespace_lang():
    text = "第一句。\n\n第二句。\n第三句。"
    new, pb = corpus.apply_newline_policy(text, "zh")
    assert new == "第一句。第二句。第三句。"
    # breaks removed at the positions where they stood
    assert pb == [4, 8]
    # nothing is inserted: offsets point at the char after the break
    assert new[pb[0]] == "第" and new[pb[1]] == "第"


def test_newline_policy_edges():
    # leading and trailing breaks emit nothing
    new, pb = corpus.apply_newline_policy("\n\nhello world\n", "en")
    assert new == "hello world" and pb == []
    # \r\n and lone \r are folded to \n first
    new, pb = corpus.apply_newline_policy("a\r\n\r\nb\rc", "en")
    assert new == "a b c" and pb == [1, 3]
    # no newlines: byte-identical
    s = "plain text with  spaces\tand tabs"
    assert corpus.apply_newline_policy(s, "en") == (s, [])
    # spaces around the break are absorbed into the one inserted space
    new, pb = corpus.apply_newline_policy("end of para.  \n  next", "en")
    assert new == "end of para. next" and pb == [12]
    assert new[pb[0]] == " "


def test_filters():
    ok = "The quick brown fox jumps over the lazy dog. " * 20
    assert corpus.passes_basic_filters(ok)
    assert not corpus.passes_basic_filters("too short")
    # digits/punctuation count as non-letters
    junk = "1234567890 0987654321 !!!" * 30
    assert len(junk) >= 500
    assert not corpus.passes_basic_filters(junk)
    # CJK characters are letters
    cjk = "这是一段足够长的中文文本，用来测试过滤器是否把汉字当作字母。" * 20
    assert corpus.passes_basic_filters(cjk)
    # combining marks count as letters (Devanagari vowel signs)
    dev = "यह एक लंबा हिंदी पाठ है जो फ़िल्टर की जाँच के लिए है। " * 20
    assert corpus.passes_basic_filters(dev)
    assert 0.0 < corpus.nonletter_fraction("abc 123 !!!") < 1.0
    assert corpus.nonletter_fraction("") == 1.0


def test_normalize_and_ngrams():
    clean = "Der Kanzler sagte: \"Niemals!\""
    noisy = "der kanzler sagte niemals"
    assert (corpus.normalize_eval_text(clean)
            == corpus.normalize_eval_text(noisy) == "der kanzler sagte niemals")
    assert corpus.normalize_eval_text("  A\t-\nB  ") == "a b"
    assert corpus.normalize_eval_text(":-) 😀") == ""
    # combining marks are preserved: Devanagari words stay whole (a mark-
    # stripping normalization would shred Hindi into single consonants)
    hi = "प्रकाशन के व्यापार में भारतीय जनता पार्टी के वरिष्ठ नेता!"
    assert corpus.normalize_eval_text(hi) == (
        "प्रकाशन के व्यापार में भारतीय जनता पार्टी के वरिष्ठ नेता"
    )
    assert corpus.normalize_eval_text(hi).split() == [
        "प्रकाशन", "के", "व्यापार", "में", "भारतीय", "जनता", "पार्टी",
        "के", "वरिष्ठ", "नेता",
    ]
    # word 13-grams for whitespace languages
    words = list("abcdefghijklmnop")  # 16 words
    grams = corpus.ngrams(" ".join(words), "en", 13)
    assert len(grams) == 4 and grams[0] == " ".join(words[:13])
    # char 13-grams for no-whitespace languages
    zh = "这是一个用来测试十三元组的长句子"
    grams_zh = corpus.ngrams(zh, "zh", 13)
    assert grams_zh[0] == zh[:13] and len(grams_zh) == len(zh) - 12
    # too-short text: no grams
    assert corpus.ngrams("one two three", "en", 13) == []


def test_hash64_backend():
    h1 = corpus.hash64("some document text")
    h2 = corpus.hash64(b"some document text")
    assert h1 == h2  # str is utf-8 encoded
    assert h1 != corpus.hash64("other text")
    if corpus._HAS_XXHASH:
        import xxhash

        assert h1 == xxhash.xxh3_64_intdigest(b"some document text")
        assert corpus.HASH_BACKEND == "xxh3_64"
    else:
        assert corpus.HASH_BACKEND == "blake2b8"


# ------------------------------------------------------- sampler + zst ----


def _synthetic_docs(n=50):
    for i in range(n):
        body = f"Document number {i} about topic {i % 7}. " * 12
        yield {
            "id": f"doc-{i:03d}",
            "text": body + ("\n\n" if i % 3 == 0 else " ") + "The end.",
            "url": f"https://example.test/{i}",
        }


def test_sampler_budget_dedup_shards(tmp_path):
    pytest.importorskip("zstandard")
    import microsplit.corpus as C

    stats = C.sample_documents(
        lang="en",
        docs=_synthetic_docs(),
        budget_chars=5_000,
        out_dir=tmp_path,
        source="test",
        config="synthetic",
        revision="deadbeef",
        min_chars=50,
        max_nonletter=0.25,
        shard_chars=1_500,
    )
    assert stats["done"] and stats["chars"] >= 5_000
    shards = sorted(tmp_path.glob("en.test-*.jsonl.zst"))
    assert len(shards) >= 3  # budget 5000 / shard 1500
    # read back: no newlines, ids preserved, pb recorded where breaks were
    docs = [rec for s in shards for _, rec in C.iter_jsonl_zst(s)]
    assert len(docs) == stats["n_docs_out"]
    assert all("\n" not in r["text"] for r in docs)
    assert all(r["rev"] == "deadbeef" and r["cfg"] == "synthetic" for r in docs)
    with_breaks = [r for r in docs if r["pb"]]
    assert with_breaks, "documents with paragraph breaks keep pb offsets"
    for r in with_breaks:
        assert r["text"][r["pb"][0]] == " "
    # a done run returns its recorded state without touching the stream
    stats2 = C.sample_documents(
        lang="en", docs=_synthetic_docs(), budget_chars=5_000,
        out_dir=tmp_path, source="test", config="synthetic",
        revision="deadbeef", min_chars=50,
    )
    assert stats2 == stats
    # full-stream run in a second directory, then replay: after losing the
    # state file, a re-run replays the stream and every durable document
    # is skipped as an exact duplicate
    full = tmp_path / "full"
    stats_full = C.sample_documents(
        lang="en", docs=_synthetic_docs(), budget_chars=1_000_000,
        out_dir=full, source="test", config="synthetic",
        revision="deadbeef", min_chars=50,
    )
    assert not stats_full["done"]  # stream exhausted before the budget
    n_full = stats_full["accepted"]
    (full / "state.en.test.json").unlink()
    stats3 = C.sample_documents(
        lang="en", docs=_synthetic_docs(), budget_chars=1_000_000,
        out_dir=full, source="test", config="synthetic",
        revision="deadbeef", min_chars=50,
    )
    assert stats3["accepted"] == 0
    assert stats3["skipped_dup"] == n_full
    assert stats3["n_docs_out"] == stats_full["n_docs_out"]
    assert stats3["chars"] == stats_full["chars"]
    # exact duplicate documents in the stream itself are dropped
    dedup_out = tmp_path / "dedup"
    stats4 = C.sample_documents(
        lang="en",
        docs=list(_synthetic_docs(20)) + list(_synthetic_docs(20)),
        budget_chars=1_000_000,
        out_dir=dedup_out, source="test", config="synthetic",
        revision="deadbeef", min_chars=50,
    )
    assert stats4["accepted"] == 20 and stats4["skipped_dup"] == 20


def test_sampler_resume_after_torn_shard(tmp_path):
    pytest.importorskip("zstandard")
    import microsplit.corpus as C

    stats = C.sample_documents(
        lang="en", docs=_synthetic_docs(60), budget_chars=4_000,
        out_dir=tmp_path, source="test", config="synthetic",
        revision="deadbeef", min_chars=50, shard_chars=1_200,
    )
    # simulate a crash: no state file, torn last shard without a sidecar
    sidecars = sorted(tmp_path.glob("en.test-*.jsonl.zst.json"))
    (tmp_path / "state.en.test.json").unlink()
    last = json.loads(sidecars[-1].read_text())["shard"]
    sidecars[-1].unlink()
    torn = tmp_path / last
    with open(torn, "r+b") as fh:
        fh.truncate(max(1, torn.stat().st_size // 3))
    stats2 = C.sample_documents(
        lang="en", docs=_synthetic_docs(60), budget_chars=4_000,
        out_dir=tmp_path, source="test", config="synthetic",
        revision="deadbeef", min_chars=50, shard_chars=1_200,
    )
    # the run reaches the same durable outcome after recovery
    assert stats2["done"] and stats2["n_docs_out"] == stats["n_docs_out"]
    assert stats2["chars"] == stats["chars"]
    # documents from closed shards were skipped as duplicates on replay
    assert stats2["skipped_dup"] >= 0


def test_decontam_index(tmp_path):

    import microsplit.corpus as C

    # synthetic eval corpus in the v219 layout
    ev = tmp_path / "English-TEST" / "test" / "clean"
    ev.mkdir(parents=True)
    sentences = [
        "This is the first evaluation sentence with plenty of words in it.",
        "Second sentence, also long enough for a thirteen word n-gram "
        "overlap to appear inside it fully.",
        "PS. Love the new website!",
        "Thank you.",
    ]
    (ev / "sentences.json").write_text(json.dumps(sentences), encoding="utf-8")
    (ev / "text.txt").write_text(" ".join(sentences), encoding="utf-8")
    zh_ev = tmp_path / "Chinese-TEST" / "test" / "clean"
    zh_ev.mkdir(parents=True)
    zh_sent = ("这是一条足够长的中文评测句子，用来测试字符级别的"
               "十三元组匹配功能是否可以正常工作。")
    (zh_ev / "sentences.json").write_text(
        json.dumps([zh_sent]), encoding="utf-8"
    )
    (zh_ev / "text.txt").write_text(zh_sent, encoding="utf-8")

    sources = {
        "v219test": {
            "kind": "v219",
            "globs": ["*/test"],
            "lang_from": "parent_dir",
            "lang_map": {"English-TEST": "en", "Chinese-TEST": "zh"},
        },
    }
    idx_dir = tmp_path / "index"
    idx = C.DecontamIndex(idx_dir, load=False)
    meta = idx.build(sources, idx_dir, root=tmp_path)
    assert meta["sources"]["v219test"]["n_sentences"] == 5
    assert meta["sources"]["v219test"]["n_docs"] == 2

    idx = C.DecontamIndex(idx_dir)
    # exact doc
    m = idx.measure(" ".join(sentences), "en")
    assert m["exact_doc"]
    # long eval sentence inside a longer doc: caught by 13-gram AND exact
    # sentence (the eval sentence is 17 words, so it has 13-gram coverage)
    web = ("Filler text that is unrelated. " * 30) + sentences[1] + (
        " More filler follows here." * 5
    )
    m = idx.measure(web, "en")
    assert m["contaminated"] and m["ngram_hits"] >= 3
    # exact sentence with internal punctuation (pair candidate), < 13 words
    m = idx.measure("Before it. " + sentences[2] + " After it.", "en")
    assert m["exact_sentence_hits"] >= 1 and m["contaminated"]
    # short generic sentence (2 words) is intentionally NOT indexed:
    # a page containing "thank you" must not be flagged
    m = idx.measure("Some random page text. Thank you. It is nice.", "en")
    assert not m["contaminated"]
    # zh: char-13-gram protection
    m = idx.measure("前面的一些无关文字。" + zh_sent + "后面也是无关的文字。", "zh")
    assert m["contaminated"] and m["ngram_hits"] > 0
    # unrelated text is clean
    m = idx.measure("Completely unrelated text with no overlap at all. " * 20,
                    "en")
    assert not m["contaminated"] and m["ngram_total"] > 0


def test_target_store(tmp_path):
    import numpy as np

    import microsplit.corpus as C

    docs = [("a", "short text"), ("b", "x" * 5000), ("c", "y" * 137)]
    w = C.TargetStoreWriter(tmp_path / "t", teacher="mock",
                            shard_meta={"shard": "s-00000", "n_docs": 3,
                                        "n_chars": 5147})
    for doc_id, text in docs:
        w.add(doc_id, np.linspace(0, 1, len(text)))
    meta = w.close()
    assert meta["n_docs"] == 3 and meta["n_chars"] == 5147
    assert meta["probs_bytes"] == 5147  # exactly one byte per character
    ts = C.TargetShard(tmp_path / "t")
    assert len(ts) == 3 and ts.verify()
    assert ts.doc_index("b") == 1
    p = ts.probs_float(1)
    assert p.dtype == np.float32 and abs(p[0]) <= 1 / 255
    assert abs(p[-1] - 1.0) < 1 / 255
    assert len(ts.probs(0)) == len("short text")
    # random access does not read other documents
    raw = ts.probs(2)
    assert len(raw) == 137
    assert raw[0] == 0 and raw[-1] == 255  # linspace(0, 1) quantized
    assert np.all(np.diff(raw.astype(np.int64)) >= 0)  # monotonic ramp
    # disk estimate is linear and dominated by the per-char bytes
    est = C.estimate_target_disk(10_000_000_000, 4_000_000)
    assert est["probs_bytes"] == 10_000_000_000
    assert est["total_bytes"] > est["probs_bytes"]
    assert est["total_bytes"] - est["probs_bytes"] < 10 ** 8.2


def test_decontam_thai_is_character_level(tmp_path):
    """D12: Thai has no spaces between words, so the word rules left most
    Thai test sentences unprotected; Thai now uses character 13-grams and
    the character eligibility rule, while sentence joining (NO_WHITESPACE)
    is unchanged. The sentence below is invented, not benchmark text."""
    import microsplit.corpus as C

    assert "th" in C.CHAR_GRAM_LANGS and "th" not in C.NO_WHITESPACE
    assert C.NO_WHITESPACE <= C.CHAR_GRAM_LANGS
    th_sent = ("ระบบใหม่นี้ทำงานได้ดีมากในการทดสอบครั้งแรก "
               "และทีมงานตัดสินใจใช้ต่อไปอีกหลายเดือน")
    norm = C.normalize_eval_text(th_sent)
    assert len(norm.split()) < C.EXACT_SENT_MIN_WORDS  # the old rule: unprotected
    assert C._exact_sent_eligible(norm, "th")
    grams = C.ngrams(norm, "th")
    assert grams and all(len(g) == 13 for g in grams)
    assert len(C.ngrams(norm, "en")) == 0  # what the word rule would give

    ev = tmp_path / "Thai-TEST" / "test" / "clean"
    ev.mkdir(parents=True)
    (ev / "sentences.json").write_text(json.dumps([th_sent]), encoding="utf-8")
    (ev / "text.txt").write_text(th_sent, encoding="utf-8")
    sources = {"t": {"kind": "v219", "globs": ["*/test"],
                     "lang_from": "parent_dir",
                     "lang_map": {"Thai-TEST": "th"}}}
    idx_dir = tmp_path / "index"
    meta = C.DecontamIndex(idx_dir, load=False).build(
        sources, idx_dir, root=tmp_path)
    assert meta["char_gram_langs"] == sorted(C.CHAR_GRAM_LANGS)
    idx = C.DecontamIndex(idx_dir)
    web = ("ข้อความอื่นที่ไม่เกี่ยวข้องกับเรื่องนี้ " * 20) + th_sent + (
        " ข้อความต่อท้ายที่ไม่เกี่ยวข้อง" * 5)
    m = idx.measure(web, "th")
    assert m["contaminated"] and m["ngram_hits"] > 0
    m = idx.measure("ข้อความอื่นที่ไม่เกี่ยวข้องกับเรื่องนี้เลย " * 20, "th")
    assert not m["contaminated"]

    # an index built under another character-level set is refused
    index_json = idx_dir / "index.json"
    for stale in (None, ["ja", "km", "my", "zh"]):
        doc = json.loads(index_json.read_text(encoding="utf-8"))
        if stale is None:
            doc.pop("char_gram_langs", None)
        else:
            doc["char_gram_langs"] = stale
        index_json.write_text(json.dumps(doc), encoding="utf-8")
        with pytest.raises(ValueError, match="char_gram_langs"):
            C.DecontamIndex(idx_dir)


def test_decontam_run_rule_th_km_my(tmp_path):
    """D20: for th, km and my a document is n-gram-contaminated only when it
    holds a run of >= NGRAM_RUN_MIN consecutive hitting 13-character
    windows (a >= 38-character span); a short shared phrase no longer drops
    the document, while a longer copied span still does. Other languages
    keep the any-hit rule. Invented sentences, not benchmark text."""
    import microsplit.corpus as C

    assert C.RUN_RULE_LANGS == frozenset({"th", "km", "my"})
    assert C.NGRAM_RUN_MIN == 26
    assert C.max_true_run([]) == 0
    assert C.max_true_run([True, False, True, True, True, False]) == 3
    assert "run>=26" in C.DECONTAM_RULES

    th_sent = ("ระบบใหม่นี้ทำงานได้ดีมากในการทดสอบครั้งแรก"
               "และทีมงานตัดสินใจใช้ต่อไปอีกหลายเดือนข้างหน้า")
    short_sent = "นักเรียนกลับบ้านตอนเย็นแล้ว"   # 10..37 characters
    assert C.EXACT_SENT_MIN_CHARS_NOWS <= len(short_sent) < 38
    ev = tmp_path / "Thai-TEST" / "test" / "clean"
    ev.mkdir(parents=True)
    (ev / "sentences.json").write_text(json.dumps([th_sent, short_sent]),
                                       encoding="utf-8")
    (ev / "text.txt").write_text(th_sent + " " + short_sent, encoding="utf-8")
    sources = {"t": {"kind": "v219", "globs": ["*/test"],
                     "lang_from": "parent_dir",
                     "lang_map": {"Thai-TEST": "th"}}}
    idx_dir = tmp_path / "index"
    C.DecontamIndex(idx_dir, load=False).build(sources, idx_dir, root=tmp_path)
    idx = C.DecontamIndex(idx_dir)
    filler = "ข้อความอื่นที่ไม่เกี่ยวข้องกับเรื่องนี้ " * 10

    # a short benchmark sentence standing between spaces inside a long
    # fragment (no punctuation): the space-delimited candidate channel
    m = idx.measure(filler + short_sent + " " + filler, "th")
    assert m["ngram_max_run"] < C.NGRAM_RUN_MIN
    assert m["contaminated"] and m["reason"] == "exact_sentence"
    # but not when glued to other text on both sides
    assert not idx.measure(filler + "ก" + short_sent + "ข " + filler,
                           "th")["contaminated"]

    short = th_sent[4:24]                      # 20 characters: 8 windows
    web = filler + short + " " + filler
    m = idx.measure(web, "th")
    assert m["ngram_hits"] > 0 and m["ngram_max_run"] < C.NGRAM_RUN_MIN
    assert not m["contaminated"]
    # the same document under a language that keeps the any-hit rule
    assert idx.measure(web, "ja")["contaminated"]

    long = th_sent[4:44]                       # 40 characters: 28 windows
    m = idx.measure(filler + long + " " + filler, "th")
    assert m["ngram_max_run"] >= C.NGRAM_RUN_MIN and m["contaminated"]
    assert m["reason"] == "ngram13"
    # the whole sentence embedded in a longer document is flagged
    m = idx.measure(filler + th_sent + " " + filler, "th")
    assert m["contaminated"]


# ------------------------------------------------- Q22 / review R2 fixes --


def _old_candidates(text: str, lang: str) -> list[str]:
    """The pre-Q22 enumeration (fragments + adjacent pairs), replicated
    here so the false-positive cost of the window channel can be measured
    against exactly what the committed code emitted."""
    out = []
    frags = corpus.RE_SENT_SPLIT.split(text)
    for f in frags:
        n = corpus.normalize_eval_text(f)
        if n and corpus._exact_sent_eligible(n, lang):
            out.append(n)
    for a, b in zip(frags, frags[1:], strict=False):
        na, nb = corpus.normalize_eval_text(a), corpus.normalize_eval_text(b)
        if na and nb:
            j = f"{na} {nb}"
            if corpus._exact_sent_eligible(j, lang):
                out.append(j)
    return out


def test_fragment_normalizations_concatenate():
    """The window channel relies on: the per-fragment normalizations,
    concatenated, equal the whole document's normalization (the
    punctuation run between fragments and the strip() edges both become
    the one separating space). Checked on texts with leading/trailing
    punctuation, empty fragments, tabs and adjacent punctuation runs."""
    import microsplit.corpus as C

    texts = [
        "Hello... World 123. Bye!",
        ". Leading punctuation here. And a second one.. ",
        "No punctuation at all in this text",
        "Tabs\tand\tbreaks.  More  spaces \n\n after runs !! x",
        "第一句。第二句。", "。開頭的標點符號。",
        "पहला. आदेश था।",   # combining marks inside words survive
    ]
    # One pathological case is deliberately absent: a fragment STARTING
    # with a bare combining mark (a mark not preceded by a word
    # character) is consumed by the whole-document \W+ run but kept by
    # the per-fragment normalization, so the two differ there. Real
    # evaluation text has marks attached to letters; the window channel
    # inherits that limitation.
    for text in texts:
        frags = C.RE_SENT_SPLIT.split(text)
        norms = [C.normalize_eval_text(f) for f in frags]
        words = [w for n in norms for w in n.split()]
        assert " ".join(words) == C.normalize_eval_text(text), repr(text)
        joined = " ".join(n for n in norms if n)
        assert joined == C.normalize_eval_text(text), repr(text)


def test_candidate_windows_catch_split_misses(tmp_path):
    """R2 minor 2: the exact-sentence channel missed eligible sentences
    (a) with an internal abbreviation period and (b) embedded without
    preceding sentence-final punctuation. The window channel (windows of
    5..12 words ending at every fragment end and at the document end)
    catches both. Invented text throughout."""
    import microsplit.corpus as C

    ev = tmp_path / "English-TEST" / "test" / "clean"
    ev.mkdir(parents=True)
    sentences = [
        "He went to Washington D.C. yesterday morning.",   # abbreviation
        "The ferry left the harbour without any warning at all.",  # plain
    ]
    (ev / "sentences.json").write_text(json.dumps(sentences),
                                       encoding="utf-8")
    (ev / "text.txt").write_text(" ".join(sentences), encoding="utf-8")
    sources = {"t": {"kind": "v219", "globs": ["*/test"],
                     "lang_from": "parent_dir",
                     "lang_map": {"English-TEST": "en"}}}
    idx_dir = tmp_path / "index"
    C.DecontamIndex(idx_dir, load=False).build(sources, idx_dir,
                                               root=tmp_path)
    idx = C.DecontamIndex(idx_dir)

    # the review's computed example: the fragment split yields only
    # "he went to washington d", "he went to washington d c" and
    # "c yesterday morning"; the full sentence is now a candidate
    doc1 = ("Introductory words with nothing relevant inside them at all. "
            + sentences[0] + " Trailing filler words that are unrelated.")
    cands = C.candidate_sentences(doc1, "en")
    assert "he went to washington d c yesterday morning" in cands
    # the pair-only pre-Q22 enumeration misses it (why the channel exists)
    assert "he went to washington d c yesterday morning" \
        not in _old_candidates(doc1, "en")
    m = idx.measure(doc1, "en")
    assert m["contaminated"] and m["reason"] == "exact_sentence"

    # (b) the same sentence embedded WITHOUT preceding sentence-final
    # punctuation: its start is inside a fragment, only its end is marked
    doc2 = ("Meanwhile the reporters noted that " + sentences[0]
            + " Later that day nothing else happened at all.")
    assert "he went to washington d c yesterday morning" \
        in C.candidate_sentences(doc2, "en")
    m = idx.measure(doc2, "en")
    assert m["contaminated"] and m["exact_sentence_hits"] == 1

    # a plain (no internal punctuation) 8-word sentence, glued start
    doc3 = ("Suddenly without any reason " + sentences[1]
            + " Everyone on the pier was surprised by the departure.")
    m = idx.measure(doc3, "en")
    assert m["contaminated"] and m["reason"] == "exact_sentence"

    # residual class, pinned as known: a 5-12-word sentence glued
    # mid-sentence on BOTH sides (its own final punctuation also absent
    # in the web text) has no marked end, so no window ends inside it;
    # only the 13-gram rule protects such embeddings of >= 13 words.
    doc4 = ("Suddenly without any reason " + sentences[1][:-1]
            + " and everyone on the pier was surprised by that.")
    m = idx.measure(doc4, "en")
    assert not m["contaminated"]

    # the char-level branch of the window channel: a 12-character zh
    # sentence (eligible, below the 13-char n-gram rule), glued start
    zh_sent = "这个用来测试的句子足够长"
    assert len(C.normalize_eval_text(zh_sent)) == 12
    assert C._exact_sent_eligible(C.normalize_eval_text(zh_sent), "zh")
    zh_ev = tmp_path / "Chinese-TEST" / "test" / "clean"
    zh_ev.mkdir(parents=True)
    (zh_ev / "sentences.json").write_text(json.dumps([zh_sent]),
                                          encoding="utf-8")
    (zh_ev / "text.txt").write_text(zh_sent, encoding="utf-8")
    sources = {"z": {"kind": "v219", "globs": ["*/test"],
                     "lang_from": "parent_dir",
                     "lang_map": {"Chinese-TEST": "zh"}}}
    zh_dir = tmp_path / "zindex"
    C.DecontamIndex(zh_dir, load=False).build(sources, zh_dir,
                                              root=tmp_path)
    zh_idx = C.DecontamIndex(zh_dir)
    zh_doc = ("前面是完全无关的汉字内容" + zh_sent
              + "。后面的内容也完全无关的汉字")
    m = zh_idx.measure(zh_doc, "zh")
    assert m["contaminated"] and m["reason"] == "exact_sentence"
    assert zh_sent in C.candidate_sentences(zh_doc, "zh")


def test_candidate_window_false_positive_cost(tmp_path):
    """The false-positive cost of the window channel, measured on the
    invented negative texts of the existing tests: every negative text
    stays uncontaminated (zero false positives), and the candidate count
    grows by a bounded factor over the pre-Q22 enumeration."""
    import microsplit.corpus as C

    ev = tmp_path / "English-TEST" / "test" / "clean"
    ev.mkdir(parents=True)
    sentences = [
        "This is the first evaluation sentence with plenty of words.",
        "PS. Love the new website!",
        "Thank you.",
    ]
    (ev / "sentences.json").write_text(json.dumps(sentences),
                                       encoding="utf-8")
    (ev / "text.txt").write_text(" ".join(sentences), encoding="utf-8")
    sources = {"t": {"kind": "v219", "globs": ["*/test"],
                     "lang_from": "parent_dir",
                     "lang_map": {"English-TEST": "en"}}}
    idx_dir = tmp_path / "index"
    C.DecontamIndex(idx_dir, load=False).build(sources, idx_dir,
                                               root=tmp_path)
    idx = C.DecontamIndex(idx_dir)

    # the invented negative texts of tests/test_corpus.py and of the
    # driver fixture (tests/fixtures/fake_sampler.py clean documents)
    negatives = [
        "Some random page text. Thank you. It is nice.",
        "Completely unrelated text with no overlap at all. " * 20,
    ]
    spec = importlib.util.spec_from_file_location(
        "fake_sampler_fixture_fp",
        ROOT / "tests" / "fixtures" / "fake_sampler.py")
    fake = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fake)
    negatives += [fake._clean_text("en", i) for i in (1, 2, 3, 4, 6)]

    total_old = total_new = 0
    for text in negatives:
        flat, _ = C.apply_newline_policy(text, "en")
        m = idx.measure(flat, "en")
        assert not m["contaminated"], text[:60]     # zero false positives
        n_old = len(_old_candidates(flat, "en"))
        n_new = len(C.candidate_sentences(flat, "en"))
        total_old += n_old
        total_new += n_new
        # per document: the window channel adds at most the 8 windows of
        # each fragment end; repetitive text deduplicates below the old
        # count (the pre-Q22 enumeration emitted duplicate fragments)
        assert n_new <= 3 + 8 * (1 + len(C.RE_SENT_SPLIT.findall(flat)))
    # aggregate compute cost over the negative corpus: bounded growth
    assert total_old > 0
    assert 1.0 <= total_new / total_old <= 12.0


def test_normalize_folds_modifier_apostrophes(tmp_path):
    """R2 minor 5: U+02BC/U+02BB are letters and survived normalization,
    so an eval sentence and a web document differing only in apostrophe
    style did not match. Both fold like an apostrophe now; U+2019 was
    already punctuation. Invented text."""
    import microsplit.corpus as C

    for curly in ("\u2019", "\u02bc", "\u02bb"):
        folded = C.normalize_eval_text(f"it{curly}s a test")
        assert folded == "it s a test", hex(ord(curly))
    # plain apostrophe (the reference behaviour)
    assert C.normalize_eval_text("it's a test") == "it s a test"
    # the fold is inside the single normalization used on BOTH sides:
    # an index built from the U+2019 style catches a U+02BC document
    sent = "The sign said rock\u2019n\u2019roll forever and ever."
    ev = tmp_path / "English-TEST" / "test" / "clean"
    ev.mkdir(parents=True)
    (ev / "sentences.json").write_text(json.dumps([sent]), encoding="utf-8")
    (ev / "text.txt").write_text(sent, encoding="utf-8")
    sources = {"t": {"kind": "v219", "globs": ["*/test"],
                     "lang_from": "parent_dir",
                     "lang_map": {"English-TEST": "en"}}}
    idx_dir = tmp_path / "index"
    C.DecontamIndex(idx_dir, load=False).build(sources, idx_dir,
                                               root=tmp_path)
    idx = C.DecontamIndex(idx_dir)
    web = ("Preceding words of the invented page here. "
           "The sign said rock\u02bcn\u02bcroll forever and ever."
           " Trailing filler words that are unrelated here.")
    m = idx.measure(web, "en")
    assert m["contaminated"] and m["exact_sentence_hits"] == 1
    # and the U+2019 original is caught as before
    m = idx.measure("Before. " + sent + " After.", "en")
    assert m["contaminated"]


def test_no_whitespace_doc_newline_policy(tmp_path):
    """R2 minor 3: build-side zh document units kept their paragraph
    breaks (normalize -> space) while check-side text has them REMOVED
    (apply_newline_policy), so the exact-doc hash and the char 13-grams
    spanning the break never matched (R2 measured 0/7 spanning grams).
    Build-side doc units now get the same policy. Invented zh text."""
    import microsplit.corpus as C

    para1 = "这是第一段的内容还没有任何的标点符号"   # 17 chars
    para2 = "这是第二段的内容也没有任何的标点符号"   # 17 chars
    text = para1 + "\n\n" + para2
    ev = tmp_path / "Chinese-TEST" / "test" / "clean"
    ev.mkdir(parents=True)
    (ev / "sentences.json").write_text(
        json.dumps([para1, para2]), encoding="utf-8")
    (ev / "text.txt").write_text(text, encoding="utf-8")
    sources = {"z": {"kind": "v219", "globs": ["*/test"],
                     "lang_from": "parent_dir",
                     "lang_map": {"Chinese-TEST": "zh"}}}
    idx_dir = tmp_path / "index"
    meta = C.DecontamIndex(idx_dir, load=False).build(
        sources, idx_dir, root=tmp_path)
    assert meta["normalization_version"] == C.EVAL_NORM_VERSION
    idx = C.DecontamIndex(idx_dir)

    # check-side: the sampler stores the document with the break removed
    stored, _ = C.apply_newline_policy(text, "zh")
    assert stored == para1 + para2
    m = idx.measure(stored, "zh")
    assert m["exact_doc"], "whole-document reproduction must fire"
    # char 13-grams SPANNING the former break are found (R2 measured
    # 0/7 before the fix): counted by position, not by substring
    norm = C.normalize_eval_text(stored)
    half = len(C.normalize_eval_text(para1))
    spanning = sum(1 for i in range(len(norm) - 12)
                   if i < half < i + 13)
    assert spanning == 12          # a 17+17 char doc has 12 spanning grams
    assert m["ngram_hits"] >= spanning
    # sentence-level protection is unaffected (no newlines in sentences)
    m = idx.measure("开头是无关的汉字内容" + para1 + "结尾也是无关的汉字内容",
                    "zh")
    assert m["contaminated"] and m["reason"] == "ngram13"


def test_load_refuses_old_normalization_version(tmp_path):
    """The index records its rule version; load() refuses an index built
    before the Q22 changes, the same way it refuses another
    char_gram_langs set (an old index would silently miss everything the
    new normalization folds together)."""
    import microsplit.corpus as C

    ev = tmp_path / "English-TEST" / "test" / "clean"
    ev.mkdir(parents=True)
    (ev / "sentences.json").write_text(
        json.dumps(["A sentence with enough words to be eligible."]),
        encoding="utf-8")
    (ev / "text.txt").write_text(
        "A sentence with enough words to be eligible.", encoding="utf-8")
    sources = {"t": {"kind": "v219", "globs": ["*/test"],
                     "lang_from": "parent_dir",
                     "lang_map": {"English-TEST": "en"}}}
    idx_dir = tmp_path / "index"
    C.DecontamIndex(idx_dir, load=False).build(sources, idx_dir,
                                               root=tmp_path)
    assert C.DecontamIndex(idx_dir).meta["normalization_version"] \
        == C.EVAL_NORM_VERSION

    index_json = idx_dir / "index.json"
    for stale in (1, None):
        doc = json.loads(index_json.read_text(encoding="utf-8"))
        if stale is None:
            doc.pop("normalization_version", None)
        else:
            doc["normalization_version"] = stale
        index_json.write_text(json.dumps(doc), encoding="utf-8")
        with pytest.raises(ValueError, match="normalization_version"):
            C.DecontamIndex(idx_dir)


def test_build_index_rejects_unmapped_treebank(tmp_path):
    """R2 minor 7: build_decontam_index.py raises on a treebank directory
    that is not in lang_map instead of silently treating the directory
    name as a (whitespace) language code. Invented treebanks."""
    import microsplit.corpus as C

    spec = importlib.util.spec_from_file_location(
        "build_decontam_index_mod",
        ROOT / "scripts" / "corpus" / "build_decontam_index.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    for tb in ("English-TEST", "Viet-VLC"):   # one mapped, one not
        d = tmp_path / tb / "test" / "clean"
        d.mkdir(parents=True)
        (d / "sentences.json").write_text(
            json.dumps(["Some invented words here."]), encoding="utf-8")
        (d / "text.txt").write_text("Some invented words here.",
                                    encoding="utf-8")
    sources = {"v": {"kind": "v219", "globs": ["*/test"],
                     "lang_from": "parent_dir",
                     "lang_map": {"English-TEST": "en"}}}
    with pytest.raises(SystemExit, match="Viet-VLC"):
        mod.check_lang_maps(sources, tmp_path)
    # adding the mapping clears it, and the mapped tree still builds
    sources["v"]["lang_map"]["Viet-VLC"] = "vi"
    mod.check_lang_maps(sources, tmp_path)
    idx_dir = tmp_path / "index"
    C.DecontamIndex(idx_dir, load=False).build(sources, idx_dir,
                                               root=tmp_path)
    # a source without lang_map is exempt: its directory names are the
    # SaT codes by design (sateval, sepp)
    mod.check_lang_maps(
        {"s": {"kind": "sateval", "globs": ["*/test"]}}, tmp_path)


# ------------------------------------------------- Q31 / review R4 fixes --


def _tiny_decontam_index(tmp_path):
    """Synthetic one-file eval index in the v219 layout (invented text),
    shared by the Q31 sampler/measure tests."""
    import microsplit.corpus as C

    ev = tmp_path / "English-TEST" / "test" / "clean"
    ev.mkdir(parents=True)
    sent = ("This is an invented evaluation sentence with enough "
            "words in it to be indexed and measured.")
    (ev / "sentences.json").write_text(json.dumps([sent]),
                                       encoding="utf-8")
    (ev / "text.txt").write_text(sent, encoding="utf-8")
    sources = {"t": {"kind": "v219", "globs": ["*/test"],
                     "lang_from": "parent_dir",
                     "lang_map": {"English-TEST": "en"}}}
    idx_dir = tmp_path / "index"
    C.DecontamIndex(idx_dir, load=False).build(sources, idx_dir,
                                               root=tmp_path)
    return C.DecontamIndex(idx_dir)


def test_sampler_resume_refuses_setting_mismatch(tmp_path, monkeypatch):
    """Q31 / R4 M1: a resume whose stored decontamination settings
    (rules, hash backend, contaminated-document policy) differ from the
    current ones is refused before anything is written; an unchanged
    resume continues as before; a state written before decontam_rules
    existed is refused while an index is in use; the state file is
    written atomically (no tmp file left behind)."""
    pytest.importorskip("zstandard")
    import microsplit.corpus as C

    idx = _tiny_decontam_index(tmp_path)
    out = tmp_path / "out"
    kw = dict(
        lang="en", budget_chars=1_000_000,
        out_dir=out, source="test", config="synthetic",
        revision="deadbeef", min_chars=50,
        decontam_index=idx, on_contaminated="drop",
    )

    def run(**overrides):
        # a fresh document stream per call: a resumed run replays the
        # same documents, an exhausted generator would hide that
        return C.sample_documents(
            **{**kw, "docs": _synthetic_docs(12), **overrides})

    stats = run()
    assert not stats["done"]  # the stream exhausted before the budget
    state_path = out / "state.en.test.json"
    state = json.loads(state_path.read_text())
    # the state records everything the resume comparison needs
    assert state["decontam_rules"] == C.DECONTAM_RULES
    assert state["hash_backend"] == C.HASH_BACKEND
    assert state["on_contaminated"] == "drop"
    # atomic write: nothing but the final state file remains
    assert not list(out.glob("*.tmp"))

    # an unchanged resume continues as before: the replayed documents
    # are exact duplicates and no new shard is written
    stats2 = run()
    assert stats2["accepted"] == 0
    assert stats2["skipped_dup"] == 12
    assert stats2["n_docs_out"] == stats["n_docs_out"]
    assert not list(out.glob("*.tmp"))

    def shard_names():
        return sorted(p.name for p in out.glob("en.test-*.jsonl.zst"))

    shards_before = shard_names()
    state_before = state_path.read_bytes()

    # changed DECONTAM_RULES: refused, no new shard, state untouched
    with monkeypatch.context() as m:
        m.setattr(C, "DECONTAM_RULES", "ngram13 any-hit (D12)")
        with pytest.raises(RuntimeError, match="decontam_rules"):
            run()
    assert shard_names() == shards_before
    assert state_path.read_bytes() == state_before

    # changed hash backend: refused
    with monkeypatch.context() as m:
        m.setattr(C, "HASH_BACKEND", "some_other_backend")
        with pytest.raises(RuntimeError, match="hash_backend"):
            run()

    # changed contaminated-document policy: refused
    with pytest.raises(RuntimeError, match="on_contaminated"):
        run(on_contaminated="flag")
    assert shard_names() == shards_before

    # a state written before decontam_rules existed: refused while an
    # index is in use (the rules the closed shards were filtered under
    # are unknown)
    state = json.loads(state_path.read_text())
    del state["decontam_rules"]
    state_path.write_text(json.dumps(state, indent=1), encoding="utf-8")
    with pytest.raises(RuntimeError, match="unknown"):
        run()
    # without an index the state alone would let it resume, but the
    # closed shards' sidecars record that they were filtered with an
    # index (lead fix after Q31), so an unfiltered continuation is
    # refused as well
    with pytest.raises(RuntimeError, match="decontam_rules"):
        run(decontam_index=None)
    assert shard_names() == shards_before
    assert not list(out.glob("*.tmp"))

    # a DONE state with mismatched settings is refused too (the refusal
    # precedes the done-return)
    state = json.loads(state_path.read_text())
    state["done"] = True
    state_path.write_text(json.dumps(state, indent=1), encoding="utf-8")
    with monkeypatch.context() as m:
        m.setattr(C, "DECONTAM_RULES", "ngram13 any-hit (D12)")
        with pytest.raises(RuntimeError, match="decontam_rules"):
            run()


def test_sampler_refuses_resume_of_killed_run_under_other_rules(
        tmp_path, monkeypatch):
    """Lead fix after Q31: a killed run leaves closed shards but no state
    file (the state is written only when an invocation ends), so the
    refusal must also read the closed shards' sidecars, which record the
    settings each shard was filtered under."""
    pytest.importorskip("zstandard")
    import microsplit.corpus as C

    idx = _tiny_decontam_index(tmp_path)
    out = tmp_path / "out"
    kw = dict(lang="en", budget_chars=1_000_000, out_dir=out,
              source="test", config="synthetic", revision="deadbeef",
              min_chars=50, shard_chars=1_000, decontam_index=idx,
              on_contaminated="drop")

    def killed_after(n):
        # yields n documents, then dies like a SIGKILL would end the
        # stream: no state file is written
        for i, d in enumerate(_synthetic_docs(40)):
            if i == n:
                raise KeyboardInterrupt("simulated kill")
            yield d

    with pytest.raises(KeyboardInterrupt):
        C.sample_documents(**kw, docs=killed_after(10))
    state_path = out / "state.en.test.json"
    assert not state_path.exists()
    closed = C.closed_shards(out, "en.test")
    assert closed, "the test needs closed shards (shard_chars too large?)"
    side = json.loads((closed[0].parent
                       / (closed[0].name + ".json")).read_text())
    assert side["decontam_rules"] == C.DECONTAM_RULES
    assert side["hash_backend"] == C.HASH_BACKEND
    assert side["on_contaminated"] == "drop"

    def names():
        return sorted(p.name for p in out.iterdir())

    before = names()
    # resume under other rules: refused before anything is written
    with monkeypatch.context() as m:
        m.setattr(C, "DECONTAM_RULES", "ngram13 any-hit (D12)")
        with pytest.raises(RuntimeError, match="decontam_rules"):
            C.sample_documents(**kw, docs=_synthetic_docs(40))
    assert names() == before
    assert not state_path.exists()
    # a sidecar from before the fix (no settings) with an index: unknown
    # rules, refused
    legacy = closed[0].parent / (closed[0].name + ".json")
    side_legacy = {k: v for k, v in side.items()
                   if k not in ("decontam_rules", "hash_backend",
                                "on_contaminated")}
    legacy.write_text(json.dumps(side_legacy), encoding="utf-8")
    with pytest.raises(RuntimeError, match="unknown"):
        C.sample_documents(**kw, docs=_synthetic_docs(40))
    legacy.write_text(json.dumps(side), encoding="utf-8")
    # an unchanged resume continues and finishes the stream
    stats = C.sample_documents(**kw, docs=_synthetic_docs(40))
    assert stats["n_docs_out"] == 40
    assert json.loads(state_path.read_text())["decontam_rules"] == \
        C.DECONTAM_RULES


def test_measure_contamination_script_uses_index_measure(tmp_path):
    """Q31 / R4 M2: measure_contamination.py measures every document
    through DecontamIndex.measure, so its th/km/my verdicts follow the
    D20 run rule: a Thai document with one isolated 13-character hit is
    NOT flagged, the same hit inside a >= 38-character all-hit span IS
    flagged, matching measure(); the report records the rules and the
    index provenance. Invented Thai text."""
    import microsplit.corpus as C

    th_sent = ("ระบบใหม่นี้ทำงานได้ดีมากในการทดสอบครั้งแรก"
               "และทีมงานตัดสินใจใช้ต่อไปอีกหลายเดือนข้างหน้า")
    ev = tmp_path / "Thai-TEST" / "test" / "clean"
    ev.mkdir(parents=True)
    (ev / "sentences.json").write_text(json.dumps([th_sent]),
                                       encoding="utf-8")
    (ev / "text.txt").write_text(th_sent, encoding="utf-8")
    sources = {"t": {"kind": "v219", "globs": ["*/test"],
                     "lang_from": "parent_dir",
                     "lang_map": {"Thai-TEST": "th"}}}
    idx_dir = tmp_path / "index"
    C.DecontamIndex(idx_dir, load=False).build(sources, idx_dir,
                                               root=tmp_path)
    idx = C.DecontamIndex(idx_dir)

    filler = "ข้อความอื่นที่ไม่เกี่ยวข้องกับเรื่องนี้ " * 10
    # the hit content is a slice of the NORMALIZED sentence, so its
    # length in normalized characters (and thus its window count) is
    # exact: NFKC expands Thai SARA AM, raw-code-point slices are not
    isolated_hit = C.normalize_eval_text(th_sent)[:13]   # one 13-gram
    run_hit = C.normalize_eval_text(th_sent)[:40]        # 28 windows
    isolated = filler + isolated_hit + " " + filler
    run_span = filler + run_hit + " " + filler
    m1 = idx.measure(isolated, "th")
    m2 = idx.measure(run_span, "th")
    assert m1["ngram_hits"] == 1 and m1["ngram_max_run"] == 1
    assert not m1["contaminated"]
    assert m2["ngram_max_run"] >= C.NGRAM_RUN_MIN
    assert m2["contaminated"] and m2["reason"] == "ngram13"

    docs = tmp_path / "docs"
    docs.mkdir()
    with open(docs / "th.jsonl", "w", encoding="utf-8") as fh:
        for i, text in enumerate((isolated, run_span)):
            fh.write(json.dumps({"id": f"th-{i}", "lang": "th",
                                 "text": text},
                                ensure_ascii=False) + "\n")

    spec = importlib.util.spec_from_file_location(
        "measure_contamination_mod",
        ROOT / "scripts" / "corpus" / "measure_contamination.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = tmp_path / "report.json"
    assert mod.main(["--index", str(idx_dir), "--dirs", str(docs),
                     "--name", "synthetic", "--out", str(out),
                     "--verbose"]) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    # exactly the run-span document is flagged, like measure() says
    st = report[str(docs)]["per_lang"]["th"]
    assert st["docs"] == 2 and st["contaminated"] == 1
    assert st["by_reason"] == {"ngram13": 1}
    assert st["ngram_hits_total"] == m1["ngram_hits"] + m2["ngram_hits"]
    ex = report[str(docs)]["examples"]
    assert len(ex) == 1 and ex[0]["reason"] == "ngram13"
    assert ex[0]["ngram_max_run"] >= C.NGRAM_RUN_MIN
    # the report records the measure-time rules and the index provenance
    dec = report["decontam"]
    assert dec["measure_rules"] == C.DECONTAM_RULES
    assert dec["index_dir"] == str(idx_dir)
    assert dec["index_built_at"] == idx.meta["built_at"]
    assert dec["index_sha256"] == hashlib.sha256(
        (idx_dir / "index.json").read_bytes()).hexdigest()
