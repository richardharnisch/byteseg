"""Tests for the D45 dev decontamination (docs/STATUS.md D45): a separate
index over the dev cells (data/sateval/devsets2) built with the main
index's rules, and the trainer applying it to WEB DOCUMENTS and gold
sentences.

Covers, with invented sentences only:
- a dev index built from a toy devsets tree flags a toy web document that
  contains one of its sentences (embedded in a longer document) and does
  not flag a clean one;
- a web document flagged by the dev index is DROPPED in
  byte_student.build_language_windows, counted per index, and the char
  budget is filled by the following documents;
- gold sentences are filtered by EVERY index (--decontam-index and the
  web indices alike);
- defaults (no new flag) leave the corpus cache identity and the built
  entries bit-identical to the pre-D45 shapes;
- the cache identity differs when the dev index is added (both
  directions are refused);
- the loader refuses an index built under other rules;
- the trainer accepts --decontam-index (one or more) and
  --web-decontam-index, records the index set in the resume identity and
  refuses a resume with a changed index set.

Runs in the base .venv pytest process (see scripts/run_all_tests.sh): the
toy teacher shards are plain jsonl (no zstandard) and the toy indexes hash
with this interpreter's backend (blake2b-8), consistent within each test.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from microsplit import byte_student as bs  # noqa: E402
from microsplit import student_data as sdata  # noqa: E402
from microsplit.corpus import DecontamIndex, TargetStoreWriter  # noqa: E402

SCRIPT = ROOT / "scripts" / "student" / "train_byte_student.py"
BUILD_SCRIPT = ROOT / "scripts" / "corpus" / "build_decontam_index.py"


def load_trainer():
    spec = importlib.util.spec_from_file_location("train_byte_student",
                                                  SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["train_byte_student"] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# invented sentences (no evaluation text)
# ---------------------------------------------------------------------------
#: 13 words: eligible for the exact-sentence hash AND covered by the
#: 13-gram channel when embedded in a longer web document
DEV_SENTENCE = ("The quietly rambling zurple river carried eleven stones "
                "beyond the old bridge tonight.")
#: 12 words: eligible (>= 5 words) but shorter than 13 words, so a
#: standalone measure relies on the window/exact-sentence channel
MAIN_SENTENCE = ("Whispering quelm winds folded paper cranes slowly above "
                 "the quiet harbour.")
#: short and generic: below the eligibility minimum, never indexed
SHORT_SENTENCE = "Brindle. Okay."

FILLER = ("Filler drindle words plomp softly across the veeble page "
          "without any meaning here. ")


def _write_jsonl(path: Path, sentences) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for s in sentences:
            f.write(json.dumps(s) + "\n")


def build_toy_index(index_dir: Path, root: Path,
                    sentences_by_lang: dict[str, list[str]],
                    name: str = "devsets2") -> DecontamIndex:
    """Build a real DecontamIndex over a toy devsets tree: the same
    library call (DecontamIndex.build, kind 'sateval') the index builder
    script makes for data/sateval/devsets2.  Each language's sentences
    go to devsets2/<lang>/<name>-<lang>.jsonl and only those files are
    globbed, so several toy indexes over the same tree stay disjoint."""
    files = []
    for lang, sents in sentences_by_lang.items():
        rel = f"devsets2/{lang}/{name}-{lang}.jsonl"
        _write_jsonl(root / rel, sents)
        files.append(rel)
    sources = {name: {"kind": "sateval", "globs": files,
                      "lang_from": "parent_dir"}}
    idx = DecontamIndex(index_dir, load=False)
    idx.build(sources, index_dir, root=root)
    return DecontamIndex(index_dir)


def build_dev_index(tmp_path: Path) -> DecontamIndex:
    return build_toy_index(tmp_path / "decontam_dev", tmp_path,
                           {"en": [DEV_SENTENCE, SHORT_SENTENCE]})


def synth_teacher_targets(text: str) -> np.ndarray:
    """Hard targets, the TargetStore convention (distill0.spread_full)."""
    from microsplit import distill0 as d0

    raw = np.full(len(text), 0.02)
    for i, c in enumerate(text):
        if c in (".", "!", "?") and (i + 1 == len(text) or
                                     text[i + 1] == " "):
            raw[i] = 1.0
    return d0.quantize_u8(d0.spread_full(raw, text))


def write_teacher_shard(tmp: Path, docs, prefix) -> dict:
    tdir = tmp / f"{prefix}-00000.targets"
    w = TargetStoreWriter(tdir, teacher="synthetic",
                          shard_meta={"shard": f"{prefix}-00000.jsonl"})
    lines = []
    for did, text in docs:
        w.add(did, synth_teacher_targets(text))
        lines.append(json.dumps({"id": did, "text": text, "pb": []}))
    w.close()
    shard = tmp / f"{prefix}-00000.jsonl"
    shard.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"targets_dir": str(tdir), "text_shard": str(shard)}


def write_conllu(path: Path, sentences) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for s in sentences:
            f.write(f"# text = {s}\n1\tw\t_\t_\n\n")


def entries_text(entries) -> str:
    """The decoded UTF-8 of every entry (views={'clean': 1.0} keeps the
    text readable), for marker assertions."""
    return "".join(bytes(np.asarray(e.enc)).decode("utf-8", "replace")
                   for e in entries)


VIEWS_CLEAN = {"clean": 1.0}


# ---------------------------------------------------------------------------
# the dev index: same rules, flags overlapping web documents
# ---------------------------------------------------------------------------
def test_dev_index_flags_overlapping_doc_and_passes_clean(tmp_path):
    idx = build_dev_index(tmp_path)
    # a web document CONTAINING the dev sentence inside a longer document:
    # flagged (13-gram channel; the sentence is 13 words)
    web = FILLER * 3 + DEV_SENTENCE + " " + FILLER * 3
    m = idx.measure(web, "en")
    assert m["contaminated"] and m["ngram_hits"] >= 1
    # a clean document is not flagged
    m = idx.measure(FILLER * 10, "en")
    assert not m["contaminated"]
    # the toy index was built under the CURRENT rules: the loader accepts
    # it (a refused index is covered by a test below)
    loaded = DecontamIndex(tmp_path / "decontam_dev")
    assert loaded.measure(web, "en")["contaminated"]


# ---------------------------------------------------------------------------
# web documents: dropped, counted, budget filled by the following docs
# ---------------------------------------------------------------------------
def test_flagged_web_doc_dropped_counted_and_budget_filled(tmp_path):
    idx = build_dev_index(tmp_path)
    d1 = FILLER * 4 + "First clean doc marker zoop one. "
    d2 = FILLER * 2 + DEV_SENTENCE + " More drindle filler follows here. "
    d3 = FILLER * 4 + "Third clean doc marker zoop three. "
    shard = write_teacher_shard(tmp_path / "work",
                                [("en-0", d1), ("en-1", d2),
                                 ("en-2", d3)], "en.syn.web")
    # the cap is exactly d1 + d2: with the drop working, d2 does not
    # consume the budget and d3 fills it; without the drop d3 would never
    # be yielded
    cap = len(d1) + len(d2)
    entries, manifest = bs.build_language_windows(
        "en", [shard], [], gold_weight=0.0, views=VIEWS_CLEAN,
        piece_chars=10_000, chars_cap=cap, seed=0,
        web_decontam_indices=[idx])
    wd = manifest["web"]["decontam"]
    assert wd["docs_dropped"] == {str(idx.index_dir): 1}
    assert wd["chars_dropped"] == {str(idx.index_dir): len(d2)}
    assert wd["docs_dropped_total"] == 1
    assert wd["chars_dropped_total"] == len(d2)
    assert wd["indices"][0]["index_dir"] == str(idx.index_dir)
    # d1 and d3 kept, d2 gone, and the budget was filled by d3
    assert manifest["web"]["docs"] == 2
    assert manifest["web"]["chars"] == len(d1) + len(d3)
    # the clean view drops spaces: compare on space-stripped text.  The
    # dropped document's dev sentence is gone, d1 and d3 (which only
    # reaches the corpus past the cap when the drop works) are present
    text = entries_text(entries).replace(" ", "")
    assert "zurple" not in text
    assert "zoopone" in text
    assert "zoopthree" in text


def test_per_index_web_counts_first_flag_attrution(tmp_path):
    """Two web indices: drops are counted per index, a document flagged
    by both is attributed to the FIRST one (the order given)."""
    idx_a = build_dev_index(tmp_path / "idx_a")
    idx_b = build_dev_index(tmp_path / "idx_b")
    # a second sentence for index B alone
    _write_jsonl(tmp_path / "devsets2" / "en" / "b-only.jsonl",
                 ["Norp flindle quib zatch morp veeble."])
    sources = {"devsets2": {"kind": "sateval",
                            "globs": ["devsets2/en/b-only.jsonl"],
                            "lang_from": "parent_dir"}}
    DecontamIndex(tmp_path / "idx_b", load=False).build(
        sources, tmp_path / "idx_b", root=tmp_path)
    idx_b = DecontamIndex(tmp_path / "idx_b")
    b_sent = "Norp flindle quib zatch morp veeble."
    both = FILLER + " " + DEV_SENTENCE + " " + b_sent + " " + FILLER
    docs = [("w-0", FILLER * 3),            # clean for both
            ("w-1", FILLER + " " + DEV_SENTENCE),     # flagged by A
            ("w-2", FILLER + " " + b_sent),           # flagged by B
            ("w-3", both)]                          # flagged by A first
    shard = write_teacher_shard(tmp_path / "work", docs, "en.syn.web")
    entries, manifest = bs.build_language_windows(
        "en", [shard], [], gold_weight=0.0, views=VIEWS_CLEAN,
        piece_chars=10_000, chars_cap=0, seed=0,
        web_decontam_indices=[idx_a, idx_b])
    wd = manifest["web"]["decontam"]
    assert wd["docs_dropped"] == {str(idx_a.index_dir): 2,
                                  str(idx_b.index_dir): 1}
    assert wd["docs_dropped_total"] == 3
    assert manifest["web"]["docs"] == 1
    assert "zurple" not in entries_text(entries)


# ---------------------------------------------------------------------------
# gold sentences filtered by EVERY index
# ---------------------------------------------------------------------------
def test_gold_sentences_filtered_by_every_index(tmp_path):
    dev = build_dev_index(tmp_path / "decontam_dev")
    main = build_toy_index(tmp_path / "decontam_main", tmp_path,
                           {"en": [MAIN_SENTENCE]}, name="main-only")
    gold = [FILLER + " Gold clean sentence stays here plomp.",
            DEV_SENTENCE,                    # dropped by the dev index
            MAIN_SENTENCE,                   # dropped by the main index
            FILLER + " Another clean gold line veeble."]
    gpath = tmp_path / "ud" / "sy-en-ud-train.conllu"
    write_conllu(gpath, gold)
    shard = write_teacher_shard(
        tmp_path / "work",
        [("en-0", FILLER * 3 + " Web text without overlap drindle.")],
        "en.syn.web")
    entries, manifest = bs.build_language_windows(
        "en", [shard], [gpath], gold_weight=1.0, views=VIEWS_CLEAN,
        piece_chars=10_000, chars_cap=0, seed=0,
        decontam_index=main, web_decontam_indices=[dev])
    gd = manifest["gold"]["decontam"]
    assert gd["enabled"] is True
    assert gd["sentences_read"] == 4 and gd["kept"] == 2
    per = {r["index_dir"]: r for r in gd["indices"]}
    assert set(per) == {str(main.index_dir), str(dev.index_dir)}
    assert per[str(main.index_dir)]["dropped_exact"] == 1
    assert per[str(dev.index_dir)]["dropped_exact"] == 1
    # both dropped sentences are gone from the built gold entries
    text = entries_text([e for e in entries
                         if e.source == sdata.SOURCE_GOLD])
    assert "zurple" not in text and "quelm" not in text
    assert "veeble" in text              # a clean gold sentence kept


# ---------------------------------------------------------------------------
# defaults: identity and built entries bit-identical to pre-D45
# ---------------------------------------------------------------------------
class _StubIndex:
    """Duck-typed single index: nothing contaminated, real provenance."""

    def __init__(self, d: Path):
        self.index_dir = str(d)
        self.meta = {"built_at": "2026-12-11T00:00:00+00:00",
                     "hash": "blake2b-8"}

    def measure(self, sentence, lang):
        return {"contaminated": False, "exact_doc": False,
                "exact_sentence_hits": 0}


def _identity(**kw):
    base = dict(data_sha256="a" * 64, views=VIEWS_CLEAN,
                moses_backend="perl", piece_chars=400, gold_weight=0.1,
                seed=0, decontam_index=None)
    base.update(kw)
    return bs.corpus_cache_identity(**base)


def test_default_identity_is_the_pre_d45_shape(tmp_path):
    (tmp_path / "di").mkdir()
    (tmp_path / "di" / "index.json").write_text("{}", encoding="utf-8")
    stub = _StubIndex(tmp_path / "di")
    # no index at all: exactly the pre-D45 record
    assert _identity()["decontam"] == {"enabled": False}
    # a single gold index, no web indices: exactly the pre-D45 record
    # (no pins key, no lists)
    legacy = {"enabled": True,
              **sdata.decontam_provenance(stub)}
    ident = _identity(decontam_index=stub)
    assert ident["decontam"] == legacy
    assert set(ident["decontam"]) == {"enabled", "index_dir",
                                     "index_built_at", "index_sha256",
                                     "measure_rules"}
    # adding the dev index changes the record (and pins it by its pins
    # file): gold_indices holds BOTH indices, web_indices the web one
    dev = _StubIndex(tmp_path / "dev")
    (tmp_path / "dev").mkdir()
    (tmp_path / "dev" / "index.json").write_text("{}", encoding="utf-8")
    pins = tmp_path / "dev" / "PINS.sha256"
    pins.write_text("deadbeef  merged.ngrams.npy\n", encoding="utf-8")
    d = _identity(decontam_index=stub,
                  web_decontam_indices=[dev])["decontam"]
    assert d != legacy and d["enabled"] is True
    assert [r["index_dir"] for r in d["gold_indices"]] == \
        [str(stub.index_dir), str(dev.index_dir)]
    assert [r["index_dir"] for r in d["web_indices"]] == \
        [str(dev.index_dir)]
    assert d["web_indices"][0]["pins_sha256"] == \
        sdata.sha256_of_file(pins)


def test_default_build_is_bit_identical_and_cache_refused_on_change(
        tmp_path):
    """Defaults (no web index) build byte-identical entries with the
    pre-D45 manifest shapes; adding the dev index to an existing cache
    is refused, and so is the reverse."""
    d1 = FILLER * 3 + " Clean web marker zoop. "
    d2 = FILLER * 3 + " Another clean web marker veeble. "
    shard = write_teacher_shard(tmp_path / "work",
                                [("en-0", d1), ("en-1", d2)],
                                "en.syn.web")
    gpath = tmp_path / "ud" / "sy-en-ud-train.conllu"
    write_conllu(gpath, [FILLER + " Gold line one plomp stays.",
                         FILLER + " Gold line two drindle stays."])
    spec = {"web": [{"lang": "en", "shards": [shard], "chars": 0}],
            "gold": [{"lang": "en", "files": [str(gpath)]}]}

    def build(**kw):
        return bs.build_language_windows(
            "en", spec["web"][0]["shards"], [gpath], gold_weight=1.0,
            views=VIEWS_CLEAN, piece_chars=400, chars_cap=0, seed=0,
            **kw)

    # defaults (single gold index, no web indices): manifest shapes are
    # exactly pre-D45 (no web decontam record, flat gold record)
    stub = _StubIndex(tmp_path / "di")
    (tmp_path / "di").mkdir()
    (tmp_path / "di" / "index.json").write_text("{}", encoding="utf-8")
    ref_entries, ref_manifest = build(decontam_index=stub)
    assert "decontam" not in ref_manifest["web"]
    assert set(ref_manifest["gold"]["decontam"]) == {
        "enabled", "sentences_read", "dropped_exact", "dropped_ngram",
        "kept", "index_dir", "index_built_at", "index_sha256",
        "measure_rules"}

    # the disk-backed cache with defaults reproduces the in-memory build
    # bitwise and reuses on a second call
    cache = tmp_path / "cache"
    docs, man = bs.build_or_load_byte_corpus_cache(
        cache, data_spec=spec, views=VIEWS_CLEAN, piece_chars=400,
        gold_weight=1.0, seed=0, decontam_index=stub,
        moses_backend="perl",
        data_sha256=bs.data_spec_sha256(json.dumps(spec)),
        log=lambda *a, **k: None)
    assert len(docs) == len(ref_entries)
    for d, e in zip(docs, ref_entries):
        assert np.array_equal(np.asarray(d.enc), e.enc)
        assert np.array_equal(np.asarray(d.tbytes), e.tbytes)
    assert man["identity"]["decontam"] == {
        "enabled": True, **sdata.decontam_provenance(stub)}

    # adding the dev index to the existing cache is refused (and never
    # rebuilt over); the reverse is refused too
    dev = build_dev_index(tmp_path / "decontam_dev")
    with pytest.raises(bs.ByteCorpusCacheMismatch) as ei:
        bs.build_or_load_byte_corpus_cache(
            cache, data_spec=spec, views=VIEWS_CLEAN, piece_chars=400,
            gold_weight=1.0, seed=0, decontam_index=stub,
            web_decontam_indices=[dev], moses_backend="perl",
            data_sha256=bs.data_spec_sha256(json.dumps(spec)),
            log=lambda *a, **k: None)
    assert "decontam" in str(ei.value)

    cache2 = tmp_path / "cache2"
    bs.build_or_load_byte_corpus_cache(
        cache2, data_spec=spec, views=VIEWS_CLEAN, piece_chars=400,
        gold_weight=1.0, seed=0, decontam_index=stub,
        web_decontam_indices=[dev], moses_backend="perl",
        data_sha256=bs.data_spec_sha256(json.dumps(spec)),
        log=lambda *a, **k: None)
    with pytest.raises(bs.ByteCorpusCacheMismatch) as ei:
        bs.build_or_load_byte_corpus_cache(
            cache2, data_spec=spec, views=VIEWS_CLEAN, piece_chars=400,
            gold_weight=1.0, seed=0, decontam_index=stub,
            moses_backend="perl",
            data_sha256=bs.data_spec_sha256(json.dumps(spec)),
            log=lambda *a, **k: None)
    assert "decontam" in str(ei.value)


# ---------------------------------------------------------------------------
# the loader refuses an index built under other rules
# ---------------------------------------------------------------------------
def test_loader_refuses_index_with_other_rules(tmp_path):
    idx = build_dev_index(tmp_path)
    meta_path = tmp_path / "decontam_dev" / "index.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    for field, bad in [("normalization_version", 1),
                       ("char_gram_langs", ["en", "ru"])]:
        saved = meta[field]
        meta[field] = bad
        meta_path.write_text(json.dumps(meta, indent=1), encoding="utf-8")
        with pytest.raises(ValueError, match="decontamination index"):
            DecontamIndex(tmp_path / "decontam_dev")
        meta[field] = saved
    meta_path.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    assert DecontamIndex(tmp_path / "decontam_dev") is not None


# ---------------------------------------------------------------------------
# the trainer: flags, run_spec record, resume refusal
# ---------------------------------------------------------------------------
def _stub_dev_filter(monkeypatch):
    def fake_filter(sentences, lang):
        return sentences, {"kept": len(sentences), "read": len(sentences),
                           "note": "stub (tests)"}
    monkeypatch.setattr(bs, "load_selection_filter",
                        lambda strict=True: fake_filter)


def _trainer_args(tmp_path, name, spec_path, ud_root, extra=()):
    return ["--name", name, "--dim", "16", "--width", "24",
            "--dilations", "1,2,4,8,16,32", "--device", "cpu",
            "--steps", "8", "--batch", "4", "--lr", "3e-3",
            "--warmup", "4", "--window", "512",
            "--views", "clean:1.0",
            "--data", str(spec_path), "--ud-root", str(ud_root),
            "--dev-langs", "en", "--dev-treebank", "en=UD_Synthetic-EN",
            "--dev-views", "clean", "--dev-criterion", "clean",
            "--eval-every", "0", "--save-every", "4",
            "--log-every", "1000", "--threads", "2",
            "--out", str(tmp_path / "runs")] + list(extra)


def test_trainer_flags_run_spec_and_resume_refusal(tmp_path, monkeypatch):
    trainer = load_trainer()
    # parse: one or more --decontam-index, --web-decontam-index; defaults
    args = trainer.parse_args(
        ["--decontam-index", "a", "b", "--web-decontam-index", "c"])
    assert [str(p) for p in args.decontam_index] == ["a", "b"]
    assert [str(p) for p in args.web_decontam_index] == ["c"]
    dflt = trainer.parse_args([])
    assert dflt.decontam_index is None and dflt.web_decontam_index is None

    # a tiny real run (--corpus-in-memory, so no cache is involved and
    # the RESUME identity is what a second call compares)
    _stub_dev_filter(monkeypatch)
    dev = build_dev_index(tmp_path / "decontam_dev")
    main = build_toy_index(tmp_path / "decontam_main", tmp_path,
                           {"en": [MAIN_SENTENCE]}, name="main-only")
    d_clean = FILLER * 3 + " Clean web marker zoop stays. "
    d_dev = FILLER * 2 + DEV_SENTENCE + " Trailing drindle filler. "
    shard = write_teacher_shard(tmp_path / "work",
                                [("en-0", d_clean), ("en-1", d_dev)],
                                "en.syn.web")
    gpath = tmp_path / "ud" / "UD_Synthetic-EN" / "sy-en-ud-train.conllu"
    write_conllu(gpath, [FILLER + " Gold stays plomp.",
                         DEV_SENTENCE])
    gdev = tmp_path / "ud" / "UD_Synthetic-EN" / "sy-en-ud-dev.conllu"
    write_conllu(gdev, [FILLER + " Dev pack line veeble."])
    spec = {"web": [{"lang": "en", "shards": [shard], "chars": 0}],
            "gold": [{"lang": "en", "files": [str(gpath)]}]}
    spec_path = tmp_path / "data.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")

    common = ["--corpus-in-memory",
              "--decontam-index", str(main.index_dir),
              "--web-decontam-index", str(dev.index_dir)]
    assert trainer.main(_trainer_args(tmp_path, "devrun", spec_path,
                                      tmp_path / "ud",
                                      extra=common)) == 0
    out = tmp_path / "runs" / "devrun"
    corpus_manifest = json.loads(
        (out / "corpus_manifest.json").read_text(encoding="utf-8"))
    m = corpus_manifest["langs"]["en"]
    # the flagged web document was dropped and counted, per language
    assert m["web"]["decontam"]["docs_dropped"] == {
        str(dev.index_dir): 1}
    assert m["web"]["decontam"]["chars_dropped"] == {
        str(dev.index_dir): len(d_dev)}
    assert m["web"]["docs"] == 1
    # the dev sentence was dropped from the gold sentences: every index
    # is applied to gold (the dev one flagged it, the main one did not)
    gd = m["gold"]["decontam"]
    per = {r["index_dir"]: r for r in gd["indices"]}
    assert set(per) == {str(main.index_dir), str(dev.index_dir)}
    assert per[str(dev.index_dir)]["dropped_exact"] == 1
    assert per[str(main.index_dir)]["dropped_exact"] == 0
    assert gd["kept"] == 1
    # a resume with a CHANGED index set is refused (like other knobs)
    with pytest.raises(SystemExit, match="web_decontam_index"):
        trainer.main(_trainer_args(
            tmp_path, "devrun", spec_path, tmp_path / "ud",
            extra=["--corpus-in-memory",
                   "--decontam-index", str(main.index_dir),
                   "--web-decontam-index", str(main.index_dir)]))


def test_builder_source_sets_registry():
    """The index builder's named source sets: devsets2 is registered with
    the devsets2 glob and its own output directory (its own sources.json,
    separate from the main index's)."""
    spec = importlib.util.spec_from_file_location(
        "build_decontam_index", BUILD_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["build_decontam_index"] = mod
    spec.loader.exec_module(mod)
    assert sorted(mod.SOURCE_SETS) == ["devsets2", "main"]
    assert mod.SOURCE_SETS["main"]["index_dir"] == \
        mod.ROOT / "data" / "corpus" / "decontam"
    dev = mod.SOURCE_SETS["devsets2"]
    assert dev["index_dir"] == \
        mod.ROOT / "data" / "corpus" / "decontam_dev"
    assert dev["sources"]["devsets2"]["kind"] == "sateval"
    assert dev["sources"]["devsets2"]["globs"] == \
        ["data/sateval/devsets2/*/*.jsonl"]
    # the main set's default sources are the pre-D45 registry, unchanged
    assert list(mod.SOURCE_SETS["main"]["sources"]) == \
        ["v219", "sepp", "sateval"]
