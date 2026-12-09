"""Tests for scripts/corpus/recall_audit.py (Q31, review R4 M2).

The recall self-audit samples benchmark sentences from the index's own
sources and measures each as a standalone document with the index's own
measure() - the rule the sampler enforces. These tests run it end to end
on a synthetic two-source, three-language tree. All text is invented;
no benchmark data is read (the real index is the lead's to audit, after
logging the access - Q31 hard rule).
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from microsplit import corpus  # noqa: E402


def _load_audit():
    spec = importlib.util.spec_from_file_location(
        "recall_audit_mod", ROOT / "scripts" / "corpus" / "recall_audit.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# invented eval text (never benchmark data)
TH_LONG = ("ระบบใหม่นี้ทำงานได้ดีมากในการทดสอบครั้งแรก"
           "และทีมงานตัดสินใจใช้ต่อไปอีกหลายเดือนข้างหน้า")
TH_SHORT = "นักเรียนกลับบ้านตอนเย็นแล้ว"          # 10..37 chars: eligible
TH_MISS = "ข้อความอื่นที่ไม่เกี่ยวข้องกับเรื่องนี้เลย"   # never indexed
RU_1 = ("Это первый придуманный пример предложения для самой простой "
        "проверки правил.")
RU_2 = "Второй придуманный пример тоже достаточно длинный для правил."
RU_SHORT = "Спасибо."                # 1 word: ineligible by design
EN_1 = "The harbour ferry left without any warning at all that morning."
EN_2 = "Every invented sentence here is deliberately long enough."

ALL_SENTS = [TH_LONG, TH_SHORT, RU_1, RU_2, RU_SHORT, EN_1, EN_2]


def _build_tree(root: Path):
    """Synthetic eval tree + index: source v219test (kind v219,
    parent_dir languages th/ru) and source fixed (kind sentences,
    fixed lang en). Returns (index_dir, sources_path)."""
    for tb, sents in (
        ("Thai-TEST", [TH_LONG, TH_SHORT]),
        ("Russian-TEST", [RU_1, RU_2, RU_SHORT]),
    ):
        d = root / tb / "test" / "clean"
        d.mkdir(parents=True)
        (d / "sentences.json").write_text(
            json.dumps(sents, ensure_ascii=False), encoding="utf-8")
        (d / "text.txt").write_text(" ".join(sents), encoding="utf-8")
    extra = root / "extra"
    extra.mkdir()
    (extra / "sentences.json").write_text(
        json.dumps([EN_1, EN_2], ensure_ascii=False), encoding="utf-8")
    (extra / "text.txt").write_text(f"{EN_1} {EN_2}", encoding="utf-8")
    sources = {
        "v219test": {
            "kind": "v219", "globs": ["*/test"],
            "lang_from": "parent_dir",
            "lang_map": {"Thai-TEST": "th", "Russian-TEST": "ru"},
        },
        "fixed": {"kind": "sentences", "globs": ["extra/*.json"],
                  "lang": "en"},
    }
    idx_dir = root / "index"
    corpus.DecontamIndex(idx_dir, load=False).build(sources, idx_dir,
                                                    root=root)
    sources_path = idx_dir / "sources.json"
    sources_path.write_text(json.dumps(sources, indent=1),
                             encoding="utf-8")
    return idx_dir, sources_path


def _run(mod, tmp_path, out):
    assert mod.main(["--index-dir", str(tmp_path / "index"),
                    "--root", str(tmp_path), "--out", str(out)]) == 0
    return json.loads(out.read_text(encoding="utf-8"))


def _assert_no_sentence_text(text: str, sentences) -> None:
    """The report must contain no sentence text: check every synthetic
    sentence and its normalization, both raw and as the ASCII-escaped
    form json.dumps writes."""
    for s in sentences:
        for form in (s, corpus.normalize_eval_text(s)):
            assert form not in text, form[:40]
            assert json.dumps(form)[1:-1] not in text, form[:40]


def test_recall_audit_full_recall_determinism_no_text(tmp_path):
    mod = _load_audit()
    idx_dir, sources_path = _build_tree(tmp_path)
    out = tmp_path / "audit.json"
    rep = _run(mod, tmp_path, out)

    # parameters + index provenance + rules
    assert rep["parameters"]["root"] == str(tmp_path)
    assert rep["parameters"]["seed"] == 0
    assert rep["parameters"]["files_per_source"] == 30
    assert rep["parameters"]["sents_per_file"] == 100
    assert rep["parameters"]["sources"] == str(sources_path)
    assert rep["decontam_rules"] == corpus.DECONTAM_RULES
    assert rep["index"]["dir"] == str(idx_dir)
    assert rep["index"]["built_at"] == json.loads(
        (idx_dir / "index.json").read_text())["built_at"]
    assert rep["index"]["index_json_sha256"] == hashlib.sha256(
        (idx_dir / "index.json").read_bytes()).hexdigest()

    # every eligible sentence is indexed -> recall 1.0
    t = rep["totals"]
    assert t["n_sampled"] == 7
    assert t["n_eligible"] == 6 and t["n_flagged_eligible"] == 6
    assert t["recall"] == 1.0
    assert t["n_ineligible"] == 1          # RU_SHORT: 1 word
    assert t["n_flagged_ineligible"] == 0
    assert rep["eligible_misses"] == {}

    # the same totals per source and per language (three languages,
    # th included)
    src = rep["by_source"]["v219test"]
    assert (src["n_files_matched"] == 2 and src["n_files_sampled"] == 2
            and src["n_sampled"] == 5 and src["recall"] == 1.0)
    assert rep["by_source"]["fixed"]["n_files_matched"] == 1
    assert rep["by_source"]["fixed"]["recall"] == 1.0
    assert set(rep["by_language"]) == {"th", "ru", "en"}
    assert rep["by_language"]["th"] == {
        "n_sampled": 2, "n_eligible": 2, "n_flagged_eligible": 2,
        "recall": 1.0, "n_ineligible": 0, "n_flagged_ineligible": 0}
    assert rep["by_language"]["ru"]["n_ineligible"] == 1
    assert rep["by_language"]["ru"]["recall"] == 1.0

    # reasons: TH_LONG's own 13-grams give it a >= 26 run (the D20
    # n-gram channel fires first); every other hit is an exact sentence
    assert rep["flagged_eligible_by_reason"] == {"ngram13": 1,
                                                "exact_sentence": 5}

    # NO sentence text anywhere in the JSON
    _assert_no_sentence_text(out.read_text(encoding="utf-8"), ALL_SENTS)

    # same seed, same output: byte-identical
    out2 = tmp_path / "audit2.json"
    _run(mod, tmp_path, out2)
    assert out.read_bytes() == out2.read_bytes()
    assert not list(tmp_path.glob("*.tmp"))


def test_recall_audit_records_unindexed_miss(tmp_path):
    mod = _load_audit()
    _idx_dir, _sources = _build_tree(tmp_path)
    # a deliberately unindexed eligible sentence, appended to a source
    # file AFTER the index was built (the index is a frozen snapshot)
    sents_path = tmp_path / "Thai-TEST" / "test" / "clean" / "sentences.json"
    sents = json.loads(sents_path.read_text(encoding="utf-8"))
    sents.append(TH_MISS)
    sents_path.write_text(json.dumps(sents, ensure_ascii=False),
                          encoding="utf-8")

    out = tmp_path / "audit.json"
    rep = _run(mod, tmp_path, out)
    t = rep["totals"]
    assert t["n_sampled"] == 8
    assert t["n_eligible"] == 7 and t["n_flagged_eligible"] == 6
    assert t["recall"] == 6 / 7
    # th is the only language with a miss
    assert set(rep["eligible_misses"]) == {"th"}
    assert rep["by_language"]["th"]["recall"] == 2 / 3
    # the miss carries its shape statistics (and no text)
    miss = rep["eligible_misses"]["th"]
    norm = corpus.normalize_eval_text(TH_MISS)
    assert miss["n"] == 1
    assert miss["norm_len_chars_hist"] == {mod._len_bucket(len(norm)): 1}
    assert miss["norm_words_hist"] == {str(len(norm.split())): 1}
    n_cands = len(corpus.candidate_sentences(TH_MISS, "th"))
    assert miss["n_candidates"] == {"total": n_cands, "mean": n_cands,
                                    "max": n_cands}
    _assert_no_sentence_text(out.read_text(encoding="utf-8"),
                             ALL_SENTS + [TH_MISS])
