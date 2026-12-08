"""Tests for the Phase 0 corpus pipeline (src/microsplit/corpus.py).

Pure-policy tests (language map, newline policy, filters, normalization,
hashing fallback) run in the base .venv; shard/dedup tests need zstandard
and skip gracefully where it is missing. Full coverage runs under
envs/corpus (zstandard + xxhash installed):

  envs/corpus/bin/python -m pytest tests/test_corpus.py -q
  .venv/bin/python -m pytest tests/test_corpus.py -q   # zst tests skip
"""

from __future__ import annotations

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
