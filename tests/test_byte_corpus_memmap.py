"""Tests for the disk-backed byte corpus cache (Q29): memmap sampling,
the derived last-byte mask, cache identity (reuse / refusal / atomicity),
and the same-training-stream guarantee (bitwise, in-memory vs memmap).

The cache layout under test (microsplit.byte_student):
  <cache>/manifest.json                    global identity, written LAST
  <cache>/langs/<lang>/enc.npy             uint8 flat, entries concatenated
  <cache>/langs/<lang>/tbytes.npy          uint8 flat
  <cache>/langs/<lang>/entries.json        rows: offset/length/lang/source/view
  <cache>/langs/<lang>/done.json           per-language completion marker

CPU, synthetic multi-script data, all under a minute."""
from __future__ import annotations

import importlib.util
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from microsplit import byte_student as bs  # noqa: E402
from microsplit import distill0 as d0  # noqa: E402
from microsplit import student_data as sdata  # noqa: E402
from microsplit.corpus import TargetStoreWriter  # noqa: E402

SCRIPT = ROOT / "scripts" / "student" / "train_byte_student.py"


def load_trainer():
    spec = importlib.util.spec_from_file_location("train_byte_student",
                                                  SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["train_byte_student"] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# synthetic multi-script languages (the test helpers' approach)
# ---------------------------------------------------------------------------
WORDS = {
    "en": ["abra", "kad", "zol", "mir", "tash", "vel", "om", "sus"],
    "ru": ["абра", "кад", "зол", "мир", "таш", "вел", "ом", "сус"],
    "zh": ["阿布", "卡德", "佐尔", "米尔", "塔什", "维尔", "奥姆", "苏斯"],
    "th": ["อาบรา", "คาด", "โซล", "มีร", "ทาช", "เวล", "อม", "ซุส"],
}
TERMS = {"en": [".", "!", "?"], "ru": [".", "!", "?"],
         "zh": ["。", "！", "？"], "th": [".", "!"]}


def synth_sentences(rng, lang, n):
    out = []
    words = WORDS[lang]
    for _ in range(n):
        k = rng.randint(3, 8)
        s = " ".join(rng.choice(words) for _ in range(k))
        out.append(s.capitalize() + rng.choice(TERMS[lang]))
    return out


def synth_teacher_targets(text):
    """Hard targets, the TargetStore convention (spread_full)."""
    raw = np.full(len(text), 0.02)
    for i, c in enumerate(text):
        if c in (".", "!", "?", "。", "！", "？") and (
                i + 1 == len(text) or text[i + 1] in " "):
            raw[i] = 1.0
    return d0.quantize_u8(d0.spread_full(raw, text))


def write_teacher_shard(tmp: Path, docs, lang, prefix):
    tdir = tmp / f"{prefix}-00000.targets"
    w = TargetStoreWriter(tdir, teacher="synthetic",
                          shard_meta={"shard": f"{prefix}-00000.jsonl"})
    lines = []
    for did, text, pb in docs:
        w.add(did, synth_teacher_targets(text))
        lines.append(json.dumps({"id": did, "text": text, "pb": pb}))
    w.close()
    shard = tmp / f"{prefix}-00000.jsonl"
    shard.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"targets_dir": str(tdir), "text_shard": str(shard)}


def write_conllu(path: Path, sentences):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for s in sentences:
            f.write(f"# text = {s}\n1\tw\t_\t_\n\n")


def synth_world(tmp_path: Path, langs=("en", "ru", "zh"),
                gold_weight=0.1,
                piece_chars=400, n_docs=5, with_gold=True):
    """A synthetic data spec over several scripts: teacher shards + gold
    conllu per language."""
    rng = random.Random(11)
    work = tmp_path / "work"
    work.mkdir(parents=True, exist_ok=True)
    web, gold = [], []
    for li, lang in enumerate(langs):
        docs = []
        for i in range(n_docs):
            text = " ".join(synth_sentences(rng, lang, 10))
            pb = [len(text) // 2] if i == 0 else []   # one collapsed break
            docs.append((f"{lang}-{i:02d}", text, pb))
        shard = write_teacher_shard(work, docs, lang,
                                    f"{lang}.syn.web")
        web.append({"lang": lang, "shards": [shard], "chars": 0})
        if with_gold:
            tb = work / "ud" / f"UD_Synthetic-{lang.upper()}"
            write_conllu(tb / f"sy_{lang}-ud-train.conllu",
                         synth_sentences(random.Random(100 + li),
                                          lang, 12))
            write_conllu(tb / f"sy_{lang}-ud-dev.conllu",
                         synth_sentences(random.Random(200 + li),
                                         lang, 6))
            gold.append({"lang": lang,
                         "files": [str(tb / f"sy_{lang}-ud-train.conllu")]})
    spec = {"web": web, "gold": gold}
    (work / "data.json").write_text(json.dumps(spec), encoding="utf-8")
    return spec, work / "data.json", work / "ud"


class _StubDecontamIndex:
    """Duck-typed decontamination index: nothing contaminated, but the
    provenance (index_dir / built_at / sha256 of index.json) is real."""

    def __init__(self, d: Path):
        self.index_dir = str(d)
        self.meta = {"built_at": "2026-12-08T00:00:00+00:00",
                     "hash": "blake2b-8"}

    def measure(self, sentence, lang):
        return {"contaminated": False, "exact_doc": False,
                "exact_sentence_hits": False}


def _build_in_memory(spec_path: Path, views: dict, piece_chars=400,
                     gold_weight=0.1, seed=0, decontam_index=None):
    """Today's path: every language's entries in one list."""
    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    jobs = bs.split_data_spec(spec)
    entries, manifests = [], {}
    for lang in sorted(jobs):
        job = jobs[lang]
        le, m = bs.build_language_windows(
            lang, job["web"], job["gold"], gold_weight=gold_weight,
            views=views, piece_chars=piece_chars, chars_cap=job["chars"],
            seed=seed, decontam_index=decontam_index)
        entries.extend(le)
        manifests[lang] = m
    return entries, manifests


def _build_cache(cache_dir: Path, spec_path: Path, views: dict,
                 moses_backend="perl", piece_chars=400, gold_weight=0.1,
                 seed=0, data_sha256=None, decontam_index=None, log=print):
    if data_sha256 is None:
        data_sha256 = bs.data_spec_sha256(str(spec_path))
    return bs.build_or_load_byte_corpus_cache(
        cache_dir, data_spec=json.loads(Path(spec_path).read_text(
            encoding="utf-8")),
        views=views, piece_chars=piece_chars, gold_weight=gold_weight,
        seed=seed, decontam_index=decontam_index, moses_backend=moses_backend,
        data_sha256=data_sha256, log=log)


# ---------------------------------------------------------------------------
# lmask derivation from enc (deliverable A: prove the equivalence)
# ---------------------------------------------------------------------------
MASK_TEXTS = [
    ("ascii", "Abra kad zol. Sus vel om!"),
    ("cyrillic", "Привет мир. Как дела?"),
    ("cjk", "你好世界。再见！"),
    ("thai", "สวัสดีครับสบายดีไหม"),
    ("emoji4byte", "Alpha beta 🎉 gamma delta. 🚀 end!"),
    ("combining", "İstanbul café naïve Zürich. Fine!"),
    ("single_cjk", "界"),
    ("single_ascii", "x"),
    ("multibyte_start", "🎉 Сначала так. Потом иначе!"),
    ("mixed", "Привет мир. 你好世界。 สวัสดีครับ OK! 🎉end"),
]


@pytest.mark.parametrize("name,text", MASK_TEXTS)
def test_last_byte_mask_from_enc_equals_byte_window_arrays(name, text):
    targets = np.full(len(text), 3, dtype=np.uint8)
    for i in range(2, len(text), 3):
        targets[i] = 200 + (i % 50)
    enc, tbytes, lmask = bs.byte_window_arrays(text, targets)
    derived = bs.last_byte_mask_from_enc(enc)
    assert np.array_equal(derived, lmask), name
    # through the derived mask the stored target values sit exactly where
    # byte_window_arrays put them (the readout bytes are derived + 1)
    lb = np.flatnonzero(derived)
    assert np.array_equal(lb, np.flatnonzero(lmask))
    assert np.array_equal(tbytes[lb], targets)
    # the byte after every last byte is a character-start byte (or the
    # entry end) - the MicroSplit gather position
    if len(enc) > 1:
        assert ((enc[lb[lb < len(enc) - 1] + 1] & 0xC0) != 0x80).all()
    assert int(lb[-1]) == len(enc) - 1


def test_last_byte_mask_from_enc_empty_and_fuzz():
    assert len(bs.last_byte_mask_from_enc(np.zeros(0, np.uint8))) == 0
    rng = np.random.default_rng(0)
    pyrng = random.Random(0)
    # fuzz over random multi-script strings: the derivation must equal
    # byte_window_arrays' lmask byte for byte
    alphabet = (list("abcdefghijklmnopqrstuvwxyz .!?") +
                list("абвгдежзийклмнопрстуфхцчшщъыьэюя") +
                list("你好世界测试再见") + list("สวัสดีครับไหม") +
                ["\U0001f389", "\U0001f680", "İ", "́"])
    for _ in range(50):
        text = "".join(pyrng.choice(alphabet)
                       for _ in range(pyrng.randint(1, 200)))
        targets = rng.integers(0, 256, len(text)).astype(np.uint8)
        enc, tbytes, lmask = bs.byte_window_arrays(text, targets)
        assert np.array_equal(bs.last_byte_mask_from_enc(enc), lmask), text


# ---------------------------------------------------------------------------
# disk cache == in-memory build; same training stream (deliverables A, C)
# ---------------------------------------------------------------------------
@pytest.fixture()
def world(tmp_path):
    return synth_world(tmp_path)


VIEWS = {"clean": 0.6, "lower": 0.4}


def test_cache_entries_equal_in_memory_build(world, tmp_path):
    spec, spec_path, _ud = world
    mem_entries, mem_manifests = _build_in_memory(spec_path, VIEWS)
    docs, manifest = _build_cache(tmp_path / "cache", spec_path, VIEWS)
    # the cache manifest carries the same per-language manifests
    assert [r["lang"] for r in manifest["langs"]] == \
        sorted(mem_manifests)
    for rec in manifest["langs"]:
        m = mem_manifests[rec["lang"]]
        assert rec["manifest"]["total_bytes"] == m["total_bytes"]
        assert rec["manifest"]["entries"] == m["entries"]
        assert rec["manifest"]["counts"] == m["counts"]
    # docs in EXACTLY the in-memory order, byte for byte
    assert len(docs) == len(mem_entries)
    for i, (doc, e) in enumerate(zip(docs, mem_entries)):
        assert (doc.lang, doc.source, doc.view) == (e.lang, e.source,
                                                     e.view)
        assert doc.n_bytes == e.n_bytes
        assert np.array_equal(np.asarray(doc.enc), e.enc), i
        assert np.array_equal(np.asarray(doc.tbytes), e.tbytes), i
        assert np.array_equal(doc.lmask, e.lmask), i


def test_memmap_docs_are_np_load_views(world, tmp_path):
    spec, spec_path, _ud = world
    docs, manifest = _build_cache(tmp_path / "cache", spec_path, VIEWS)
    assert docs
    for doc in docs[:8]:
        assert isinstance(doc.enc, np.memmap)
        assert isinstance(doc.tbytes, np.memmap)
        assert not doc.enc.flags.writeable
        assert doc.enc.dtype == np.uint8 and doc.tbytes.dtype == np.uint8
    # the entries table: offset, length, language, source, view per row
    for rec in manifest["langs"]:
        d = tmp_path / "cache" / rec["dir"]
        enc = np.load(d / "enc.npy", mmap_mode="r")
        table = json.loads((d / "entries.json").read_text())
        off = 0
        for row in table["rows"]:
            assert set(row) == {"offset", "length", "lang", "source",
                                "view"}
            assert row["lang"] == rec["lang"]
            assert row["offset"] == off
            off += int(row["length"])
        assert off == len(enc) == rec["bytes"]


def test_same_training_stream_200_batches_bitwise(world, tmp_path):
    spec, spec_path, _ud = world
    mem_entries, _m = _build_in_memory(spec_path, VIEWS)
    docs, _manifest = _build_cache(tmp_path / "cache", spec_path, VIEWS)
    corpus_mem = bs.ByteDistillCorpus(mem_entries, 255, window=1024,
                                     edge_frac=0.05)
    corpus_disk = bs.ByteDistillCorpus(docs, 255, window=1024,
                                       edge_frac=0.05)
    rng_mem = np.random.default_rng(1234)
    rng_disk = np.random.default_rng(1234)
    for i in range(200):
        xa, ra, pa, va = corpus_mem.batch(rng_mem, 8)
        xb, rb, pb_, vb = corpus_disk.batch(rng_disk, 8)
        assert np.array_equal(xa, xb), f"batch {i} inputs differ"
        assert np.array_equal(ra, rb), f"batch {i} readout rows differ"
        assert np.array_equal(pa, pb_), f"batch {i} readout pos differ"
        assert np.array_equal(va, vb), f"batch {i} target values differ"
    assert rng_mem.bit_generator.state == rng_disk.bit_generator.state


def test_same_stream_with_corrupted_view_and_gold(tmp_path):
    """nopunct_lower (a real corrupted view with punctuation-drop target
    mapping) plus gold decontamination through a stub index: the disk path
    reproduces the in-memory stream bitwise."""
    views = {"clean": 0.5, "nopunct_lower": 0.5}
    world = synth_world(tmp_path, langs=("en", "th"))
    spec, spec_path, _ud = world
    idx = _StubDecontamIndex(tmp_path / "decontam")
    (tmp_path / "decontam").mkdir()
    (tmp_path / "decontam" / "index.json").write_text("{}", encoding="utf-8")
    mem_entries, _m = _build_in_memory(
        spec_path, views, piece_chars=250, gold_weight=0.5,
        decontam_index=idx)
    docs, _manifest = _build_cache(
        tmp_path / "cache", spec_path, views, piece_chars=250,
        gold_weight=0.5, decontam_index=idx)
    assert any(d.view == "nopunct_lower" for d in docs)
    corpus_mem = bs.ByteDistillCorpus(mem_entries, 255, window=1024)
    corpus_disk = bs.ByteDistillCorpus(docs, 255, window=1024)
    rng_a = np.random.default_rng(7)
    rng_b = np.random.default_rng(7)
    for _ in range(25):
        xa, ra, pa, va = corpus_mem.batch(rng_a, 4)
        xb, rb, pb_, vb = corpus_disk.batch(rng_b, 4)
        assert np.array_equal(xa, xb) and np.array_equal(ra, rb)
        assert np.array_equal(pa, pb_) and np.array_equal(va, vb)


# ---------------------------------------------------------------------------
# cache identity: reuse / refusal (deliverable B)
# ---------------------------------------------------------------------------
def test_cache_reused_on_matching_identity(world, tmp_path, monkeypatch):
    spec, spec_path, _ud = world
    cache = tmp_path / "cache"
    docs1, man1 = _build_cache(cache, spec_path, VIEWS)
    mtimes = {p: p.stat().st_mtime_ns
             for p in cache.rglob("*") if p.is_file()}
    calls = []

    def spy(lang, *a, **k):
        calls.append(lang)
        return bs.build_language_windows(lang, *a, **k)

    monkeypatch.setattr(bs, "build_language_windows", spy)
    docs2, man2 = _build_cache(cache, spec_path, VIEWS)
    assert not calls, "a matching complete cache must not rebuild"
    assert {p: p.stat().st_mtime_ns
            for p in cache.rglob("*") if p.is_file()} == mtimes
    assert len(docs2) == len(docs1)
    for d1, d2 in zip(docs1, docs2):
        assert np.array_equal(np.asarray(d1.enc), np.asarray(d2.enc))
        assert np.array_equal(np.asarray(d1.tbytes), np.asarray(d2.tbytes))
    assert man1["identity"] == man2["identity"]


@pytest.mark.parametrize("field", ["seed", "gold_weight", "piece_chars",
                                   "moses_backend", "views",
                                   "data_sha256", "decontam",
                                   "builder_version"])
def test_cache_refused_on_identity_mismatch(world, tmp_path, monkeypatch,
                                            field):
    spec, spec_path, _ud = world
    cache = tmp_path / "cache"
    base = dict(views=VIEWS, moses_backend="perl", piece_chars=400,
                gold_weight=0.1, seed=0)
    _build_cache(cache, spec_path, **base)
    changes = {
        "seed": dict(base, seed=1),
        "gold_weight": dict(base, gold_weight=0.2),
        "piece_chars": dict(base, piece_chars=128),
        "moses_backend": dict(base, moses_backend="sacre"),
        "views": dict(base, views={"clean": 1.0}),
        "data_sha256": dict(base, data_sha256="0" * 64),
        "decontam": dict(base),
        "builder_version": dict(base),
    }
    kwargs = dict(changes[field])
    if field == "decontam":
        (tmp_path / "di").mkdir()
        (tmp_path / "di" / "index.json").write_text("{}", encoding="utf-8")
        kwargs["decontam_index"] = _StubDecontamIndex(tmp_path / "di")
    if field == "builder_version":
        monkeypatch.setattr(bs, "BYTE_CORPUS_CACHE_VERSION", 2)
    calls = []
    monkeypatch.setattr(bs, "build_language_windows",
                        lambda *a, **k: calls.append(1))
    with pytest.raises(bs.ByteCorpusCacheMismatch) as ei:
        _build_cache(cache, spec_path, **kwargs)
    assert field in str(ei.value), str(ei.value)
    assert not calls, "a mismatching complete cache must not be rebuilt"


def test_trainer_refuses_mismatching_cache(world, tmp_path, monkeypatch):
    """The trainer refuses a cache built with another seed / Moses backend
    (the cache check fires before the run_spec resume check)."""
    trainer = load_trainer()
    spec, spec_path, ud = world
    args = _trainer_args(tmp_path, "run", spec_path, ud)
    _stub_dev_filter(monkeypatch)
    assert trainer.main(args) == 0
    with pytest.raises(SystemExit, match="moses_backend"):
        trainer.main(_trainer_args(tmp_path, "run", spec_path, ud)
                     + ["--moses-backend", "sacre"])
    with pytest.raises(SystemExit, match="seed"):
        trainer.main(_trainer_args(tmp_path, "run", spec_path, ud)
                     + ["--seed", "1"])


# ---------------------------------------------------------------------------
# atomicity: a killed build never looks complete; per-language resume
# ---------------------------------------------------------------------------
def test_killed_build_leaves_no_manifest_and_resumes_per_language(
        world, tmp_path, monkeypatch):
    spec, spec_path, _ud = world
    cache = tmp_path / "cache"
    real = bs.build_language_windows

    def failing(lang, *a, **k):
        if lang == "ru":                 # en < ru < zh: dies on the 2nd
            raise RuntimeError("simulated kill")
        return real(lang, *a, **k)

    monkeypatch.setattr(bs, "build_language_windows", failing)
    with pytest.raises(RuntimeError, match="simulated kill"):
        _build_cache(cache, spec_path, VIEWS)
    assert not (cache / "manifest.json").is_file()   # never looks complete
    assert (cache / "langs" / "en" / "done.json").is_file()
    assert not (cache / "langs" / "ru").is_dir() or \
        not (cache / "langs" / "ru" / "done.json").is_file()
    en_mtime = (cache / "langs" / "en" / "enc.npy").stat().st_mtime_ns

    monkeypatch.setattr(bs, "build_language_windows", real)
    docs, manifest = _build_cache(cache, spec_path, VIEWS)
    # en was kept from the interrupted build; ru and zh were rebuilt
    assert (cache / "langs" / "en" / "enc.npy").stat().st_mtime_ns \
        == en_mtime
    assert (cache / "manifest.json").is_file()
    assert manifest["complete"] is True
    mem_entries, _m = _build_in_memory(spec_path, VIEWS)
    assert len(docs) == len(mem_entries)
    for d, e in zip(docs, mem_entries):
        assert np.array_equal(np.asarray(d.enc), e.enc)
        assert np.array_equal(np.asarray(d.tbytes), e.tbytes)


def test_missing_manifest_with_all_langs_done_just_completes(
        world, tmp_path):
    """Manifest gone (or never written) but every language done: the next
    run writes the manifest and reuses every language's files."""
    spec, spec_path, _ud = world
    cache = tmp_path / "cache"
    docs1, _m = _build_cache(cache, spec_path, VIEWS)
    (cache / "manifest.json").unlink()
    mtimes = {p: p.stat().st_mtime_ns
              for p in cache.rglob("*") if p.is_file()}
    docs2, manifest = _build_cache(cache, spec_path, VIEWS)
    assert manifest["complete"] is True
    kept = {p: p.stat().st_mtime_ns for p in cache.rglob("*")
            if p.is_file() and p.name not in ("manifest.json",
                                              "manifest.json.tmp")}
    assert kept == mtimes
    assert len(docs2) == len(docs1)


def test_damaged_language_is_rebuilt_others_kept(world, tmp_path):
    spec, spec_path, _ud = world
    cache = tmp_path / "cache"
    docs1, _m = _build_cache(cache, spec_path, VIEWS)
    (cache / "manifest.json").unlink()
    (cache / "langs" / "ru" / "enc.npy").unlink()    # simulate damage
    en_mtime = (cache / "langs" / "en" / "enc.npy").stat().st_mtime_ns
    docs2, manifest = _build_cache(cache, spec_path, VIEWS)
    assert (cache / "langs" / "en" / "enc.npy").stat().st_mtime_ns \
        == en_mtime
    assert len(docs2) == len(docs1)
    for d1, d2 in zip(docs1, docs2):
        assert np.array_equal(np.asarray(d1.tbytes), np.asarray(d2.tbytes))


def test_complete_cache_missing_files_is_refused(world, tmp_path):
    spec, spec_path, _ud = world
    cache = tmp_path / "cache"
    _build_cache(cache, spec_path, VIEWS)
    (cache / "langs" / "zh" / "tbytes.npy").unlink()
    with pytest.raises(RuntimeError, match="missing"):
        _build_cache(cache, spec_path, VIEWS)


def test_stale_language_dirs_are_dropped(world, tmp_path):
    spec, spec_path, _ud = world
    cache = tmp_path / "cache"
    _build_cache(cache, spec_path, VIEWS)
    (cache / "manifest.json").unlink()
    stale = cache / "langs" / "fr"
    stale.mkdir()
    (stale / "enc.npy").write_bytes(b"")
    docs, manifest = _build_cache(cache, spec_path, VIEWS)
    assert not stale.exists()
    assert [r["lang"] for r in manifest["langs"]] == ["en", "ru", "zh"]


# ---------------------------------------------------------------------------
# the real trainer: memmap run == in-memory run (deliverable C)
# ---------------------------------------------------------------------------
def _stub_dev_filter(monkeypatch):
    def fake_filter(sentences, lang):
        return sentences, {"kept": len(sentences), "read": len(sentences),
                           "note": "stub (tests)"}
    monkeypatch.setattr(bs, "load_selection_filter",
                        lambda strict=True: fake_filter)


def _trainer_args(tmp_path, name, spec_path, ud_root, steps=24, extra=()):
    return ["--name", name, "--dim", "16", "--width", "24",
            "--dilations", "1,2,4,8,16,32", "--device", "cpu",
            "--steps", str(steps), "--batch", "8", "--lr", "3e-3",
            "--warmup", "4", "--window", "512",
            "--views", "clean:0.6,lower:0.4",
            "--data", str(spec_path), "--ud-root", str(ud_root),
            "--dev-langs", "en", "--dev-treebank", "en=UD_Synthetic-EN",
            "--dev-views", "clean", "--dev-criterion", "clean",
            "--eval-every", "12", "--save-every", "8",
            "--log-every", "1000", "--threads", "2",
            "--out", str(tmp_path / "runs")] + list(extra)


def test_trainer_memmap_run_equals_in_memory_run(tmp_path, monkeypatch):
    """The real trainer over the disk-backed cache produces the bitwise
    same stream, model, optimizer and sampler RNG state as today's
    --corpus-in-memory path."""
    spec, spec_path, ud = synth_world(tmp_path, langs=("en", "ru"),
                                      n_docs=4, piece_chars=300)
    _stub_dev_filter(monkeypatch)
    trainer = load_trainer()
    assert trainer.main(_trainer_args(tmp_path, "mem", spec_path, ud)) == 0
    assert trainer.main(_trainer_args(tmp_path, "ram", spec_path, ud,
                                      extra=["--corpus-in-memory"])) == 0
    run_mem = tmp_path / "runs" / "mem"
    run_ram = tmp_path / "runs" / "ram"
    # the default cache landed under the run dir and was used
    assert (run_mem / "corpus_cache" / "manifest.json").is_file()
    assert not (run_ram / "corpus_cache").exists()
    a = torch.load(run_mem / "last.pt", map_location="cpu",
                   weights_only=False)
    b = torch.load(run_ram / "last.pt", map_location="cpu",
                   weights_only=False)
    assert a["step"] == b["step"]
    for k in a["model"]:
        assert torch.equal(a["model"][k], b["model"][k]), k
    assert a["samp_rng"]["state"]["state"] == b["samp_rng"]["state"]["state"]
    sa, sb = a["optimizer"]["state"], b["optimizer"]["state"]
    assert set(sa) == set(sb)
    for k in sa:
        for f in ("exp_avg", "exp_avg_sq"):
            assert torch.equal(sa[k][f], sb[k][f]), (k, f)
    la = [json.loads(x) for x in
          (run_mem / "train_log.jsonl").read_text().splitlines()]
    lb = [json.loads(x) for x in
          (run_ram / "train_log.jsonl").read_text().splitlines()]
    assert [r["loss"] for r in la] == [r["loss"] for r in lb]
    assert [r["supervised"] for r in la] == [r["supervised"] for r in lb]


def test_trainer_resume_reuses_cache_bitwise(tmp_path, monkeypatch):
    """--stop-after legs: leg 2 reuses the complete cache (no rebuild) and
    continues the exact stream (resume-equals-uninterrupted)."""
    spec, spec_path, ud = synth_world(tmp_path, langs=("en",),
                                      n_docs=4, piece_chars=300)
    _stub_dev_filter(monkeypatch)
    trainer = load_trainer()
    base = _trainer_args(tmp_path, "legs", spec_path, ud, steps=20)
    assert trainer.main(list(base) + ["--stop-after", "12"]) == 0
    mtimes = {p: p.stat().st_mtime_ns for p in
              (tmp_path / "runs" / "legs" / "corpus_cache").rglob("*")
              if p.is_file()}
    calls = []
    real = bs.build_language_windows
    monkeypatch.setattr(bs, "build_language_windows",
                        lambda *a, **k: calls.append(1) or real(*a, **k))
    assert trainer.main(base) == 0        # leg 2: resumes 12 -> 20
    assert not calls, "leg 2 must reuse the cache, not rebuild"
    assert {p: p.stat().st_mtime_ns for p in
            (tmp_path / "runs" / "legs" / "corpus_cache").rglob("*")
            if p.is_file()} == mtimes
    assert trainer.main(_trainer_args(tmp_path, "full", spec_path, ud,
                                     steps=20)) == 0
    a = torch.load(tmp_path / "runs" / "legs" / "last.pt",
                   map_location="cpu", weights_only=False)
    b = torch.load(tmp_path / "runs" / "full" / "last.pt",
                   map_location="cpu", weights_only=False)
    assert a["step"] == b["step"] == 20
    for k in a["model"]:
        assert torch.equal(a["model"][k], b["model"][k]), k
    assert a["samp_rng"]["state"]["state"] == b["samp_rng"]["state"]["state"]


def test_data_spec_sha256_file_and_inline(tmp_path):
    p = tmp_path / "spec.json"
    p.write_text('{"web": [], "gold": []}', encoding="utf-8")
    import hashlib
    assert bs.data_spec_sha256(str(p)) == hashlib.sha256(
        p.read_bytes()).hexdigest()
    inline = '{"web": [], "gold": []}'
    assert bs.data_spec_sha256(inline) == hashlib.sha256(
        inline.encode()).hexdigest()
    assert bs.data_spec_sha256(None) == hashlib.sha256(b"").hexdigest()
    # a path is hashed as the FILE (so editing the spec file changes the
    # cache identity), and a non-path string as the string
    p.write_text('{"web": [{"lang": "en"}], "gold": []}', encoding="utf-8")
    assert bs.data_spec_sha256(str(p)) != bs.data_spec_sha256(inline)
    assert bs.data_spec_sha256(str(p)) == hashlib.sha256(
        p.read_bytes()).hexdigest()
    assert bs.data_spec_sha256(str(tmp_path / "no-such-file.json")) == \
        hashlib.sha256(str(tmp_path / "no-such-file.json")
                       .encode()).hexdigest()


def test_split_data_spec_matches_trainer_semantics():
    spec = {"web": [{"lang": "en", "shards": ["a"], "chars": 100},
                   {"lang": "en", "shards": ["b"], "chars": 50},
                   {"lang": "ru", "shards": ["c"], "chars": 7}],
            "gold": [{"lang": "ru", "files": ["g1", "g2"]},
                     {"lang": "de", "files": ["g3"]}]}
    jobs = bs.split_data_spec(spec)
    # chars OVERWRITE (the last web entry wins), exactly like build_corpus
    assert jobs["en"]["chars"] == 50 and jobs["en"]["web"] == ["a", "b"]
    assert jobs["ru"]["chars"] == 7 and jobs["ru"]["gold"] == ["g1", "g2"]
    assert jobs["de"] == {"web": [], "gold": ["g3"], "chars": 0}
