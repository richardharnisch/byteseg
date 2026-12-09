"""Tests for the D40 ablation flags (Vibe q36) in the byte-student trainer:
``--target-mode soft|hard`` (+ ``--hard-threshold``) and ``--data-fraction``
(scripts/student/train_byte_student.py, microsplit.byte_student).

Coverage (task q36 acceptance):
- soft mode (the default) leaves the sampled stream bit-identical to the
  HEAD sampler for the same RNG seed, for BOTH corpus classes (in-memory
  ByteDoc entries and disk-backed MemmapByteDoc views) - compared against
  microsplit.byte_student as committed at git HEAD (skipped when git or
  the file is unavailable), plus an independent re-derivation of every
  sampled value from the stored arrays; hard mode leaves the RNG stream
  (rows/positions) untouched and only transforms the values;
- hard mode: a stored target of exactly round(threshold*255) (the code's
  uint8 storage of the threshold probability, tbytes/255) maps to 1.0
  (stored 255), one step below maps to 0.0; gold entries (source gold,
  already 0/1) stay unchanged - also through the memmap corpus built by
  the real cache builder;
- --data-fraction: per (language, source) pair the FIRST ceil(F*n)
  entries in their existing order are kept, 1.0 keeps all (stream
  bit-identical to the unfiltered corpus), weights recomputed over the
  kept entries;
- the corpus cache manifest/identity is unchanged by the flags and an
  existing cache is REUSED by a flagged run;
- --resume refuses a changed --target-mode / --hard-threshold /
  --data-fraction (the run_spec comparison pattern);
- --views clean:1.0 parses (and runs end to end in the CLI smoke); the
  11-block res config (dilations 1..64,1,2,4,8, width 96, dim 16) builds,
  reports receptive field 285 and per_byte_macs 305,760;
- a CPU smoke of the real CLI (trainer.main) with each flag for 20 steps
  on a tiny synthetic data spec, checking config.json and
  train_summary.json record the flags.

CPU, synthetic data only; every run writes under tmp_path.
"""
from __future__ import annotations

import importlib.util
import json
import math
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from microsplit import byte_student as bs  # noqa: E402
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


def _load_head_byte_student(tmp_path: Path):
    """microsplit.byte_student as COMMITTED at git HEAD, imported under a
    private package name (relative imports resolve through microsplit).
    Skipped when git or the file is unavailable; once q36 is committed the
    comparison is new-vs-new and stays green."""
    try:
        r = subprocess.run(
            ["git", "-C", str(ROOT), "show",
             "HEAD:src/microsplit/byte_student.py"],
            capture_output=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired):
        pytest.skip("git is unavailable")
    if r.returncode != 0:
        pytest.skip("git show HEAD:src/microsplit/byte_student.py failed")
    p = tmp_path / "head_byte_student.py"
    p.write_bytes(r.stdout)
    name = "microsplit._head_byte_student"
    spec = importlib.util.spec_from_file_location(name, p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# synthetic data helpers (the byte tests' pattern, self-contained)
# ---------------------------------------------------------------------------
WORDS = ["abra", "kad", "zol", "mir", "tash", "vel", "om", "sus", "rat",
         "kel", "dun", "far"]
TERMS = [".", "!", "?"]


def synth_sentences(rng, n):
    out = []
    for _ in range(n):
        k = rng.randint(3, 8)
        s = " ".join(rng.choice(WORDS) for _ in range(k))
        out.append(s.capitalize() + rng.choice(TERMS))
    return out


def synth_teacher_targets(text):
    """Hard targets, the TargetStore convention (spread_full)."""
    from microsplit import distill0 as d0

    raw = np.full(len(text), 0.02)
    for i, c in enumerate(text):
        if c in TERMS and (i + 1 == len(text) or text[i + 1] == " "):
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


def synth_world(tmp_path: Path, langs=("en", "ru"), n_docs=3,
                piece_chars=150, sentences=8, gold_weight=0.5):
    """A tiny synthetic data spec: teacher shards + gold conllu (train and
    dev) per language - the pattern the existing trainer tests use."""
    rng = random.Random(11)
    work = tmp_path / "work"
    work.mkdir(parents=True, exist_ok=True)
    web, gold = [], []
    for lang in langs:
        docs = [(f"{lang}-{i:02d}", " ".join(synth_sentences(rng, sentences)),
                 []) for i in range(n_docs)]
        shard = write_teacher_shard(work, docs, lang, f"{lang}.syn.web")
        web.append({"lang": lang, "shards": [shard], "chars": 0})
        tb = work / "ud" / f"UD_Synthetic-{lang.upper()}"
        write_conllu(tb / f"sy_{lang}-ud-train.conllu",
                    synth_sentences(random.Random(100 + len(gold)), 12))
        write_conllu(tb / f"sy_{lang}-ud-dev.conllu",
                     synth_sentences(random.Random(200 + len(gold)), 6))
        gold.append({"lang": lang,
                     "files": [str(tb / f"sy_{lang}-ud-train.conllu")]})
    spec = {"web": web, "gold": gold}
    (work / "data.json").write_text(json.dumps(spec), encoding="utf-8")
    return spec, work / "data.json", work / "ud", gold_weight, piece_chars


def _stub_dev_filter(monkeypatch):
    def fake_filter(sentences, lang):
        return sentences, {"kept": len(sentences), "read": len(sentences),
                           "note": "stub (tests)"}
    monkeypatch.setattr(bs, "load_selection_filter",
                        lambda strict=True: fake_filter)


def _trainer_args(tmp_path, name, spec_path, ud_root, steps=20,
                  views="clean:1.0", extra=()):
    return ["--name", name, "--dim", "16", "--width", "24",
            "--dilations", "1,2,4,8,16,32", "--device", "cpu",
            "--steps", str(steps), "--batch", "8", "--lr", "3e-3",
            "--warmup", "4", "--window", "512",
            "--views", views,
            "--gold-weight", "0.5",
            "--piece-chars", "150",
            "--data", str(spec_path), "--ud-root", str(ud_root),
            "--dev-treebank", *[f"{l}=UD_Synthetic-{l.upper()}"
                                for l in ("en", "ru")],
            "--dev-views", "clean", "--dev-criterion", "clean",
            "--eval-every", "0", "--save-every", "100",
            "--log-every", "5", "--threads", "2",
            "--out", str(tmp_path / "runs")] + list(extra)


# ---------------------------------------------------------------------------
# corpus fixtures: hand-built docs and memmap docs
# ---------------------------------------------------------------------------
def _doc(text: str, targets: np.ndarray, source: int, lang: str = "en",
         name: str = "d", view: str = "clean") -> bs.ByteDoc:
    enc, tbytes, lmask = bs.byte_window_arrays(text, targets)
    return bs.ByteDoc(name, lang, int(source), view, enc, tbytes, lmask)


def _varied_entries():
    """Multi-script web docs with pseudo-random uint8 targets (every value
    0..255 present) and distinct byte lengths."""
    rng = np.random.default_rng(5)
    texts = ["Привет мир. Как дела? " * 20,
             "你好世界。再见！" * 40,
             "สวัสดีครับสบายดีไหม" * 30,
             "Abra kad zol mir. Sus vel om rat! " * 80,
             "Abra kad zol mir."]
    out = []
    for i, t in enumerate(texts):
        targets = rng.integers(0, 256, len(t)).astype(np.uint8)
        out.append(_doc(t, targets, sdata.SOURCE_WEB, name=f"w{i}"))
    return out


def _memmap_docs(tmp_path: Path, module, entries, subdir="mm"):
    """The same entries served through module.MemmapByteDoc views over
    flat npy arrays (the disk-backed corpus class, no cache machinery)."""
    d = tmp_path / subdir
    d.mkdir(parents=True, exist_ok=True)
    enc_cat = np.concatenate([np.asarray(e.enc) for e in entries])
    tb_cat = np.concatenate([np.asarray(e.tbytes) for e in entries])
    np.save(d / "enc.npy", enc_cat)
    np.save(d / "tbytes.npy", tb_cat)
    enc = np.load(d / "enc.npy", mmap_mode="r")
    tb = np.load(d / "tbytes.npy", mmap_mode="r")
    docs, off = [], 0
    for e in entries:
        n = int(len(e.enc))
        docs.append(module.MemmapByteDoc(e.name, e.lang, e.source, e.view,
                                         enc, tb, off, n))
        off += n
    return docs


def _expected_hard(vals: np.ndarray, threshold: float) -> np.ndarray:
    """The spec's rule, written independently of the implementation:
    probability = tbytes/255; 1.0 (stored 255) iff >= threshold, else 0."""
    probs = np.asarray(vals, dtype=np.float64) / 255.0
    return np.where(probs >= float(threshold), 255, 0).astype(np.uint8)


def _by_n_bytes(docs):
    """n_bytes -> doc; docs sharing a length must agree on source and
    targets (true for gold repetition copies)."""
    by_n = {}
    for d in docs:
        n = int(d.n_bytes)
        if n in by_n:
            other = by_n[n]
            assert int(other.source) == int(d.source)
            assert np.array_equal(np.asarray(other.tbytes),
                                  np.asarray(d.tbytes))
        else:
            by_n[n] = d
    return by_n


# ---------------------------------------------------------------------------
# soft mode: bit-identical to HEAD (both corpus classes)
# ---------------------------------------------------------------------------
def test_soft_mode_stream_identical_to_head_sampler(tmp_path):
    head = _load_head_byte_student(tmp_path)
    entries = _varied_entries()
    for docs in (entries,
                 _memmap_docs(tmp_path, bs, entries, "mm_new"),
                 _memmap_docs(tmp_path, head, entries, "mm_head")):
        corpora = [
            head.ByteDistillCorpus(docs, 255, window=1024, edge_frac=0.3),
            bs.ByteDistillCorpus(docs, 255, window=1024, edge_frac=0.3),
            bs.ByteDistillCorpus(docs, 255, window=1024, edge_frac=0.3,
                                 target_mode="soft",
                                 hard_threshold=0.25),
        ]
        rngs = [np.random.default_rng(2024) for _ in corpora]
        for _ in range(100):
            got = [c.batch(r, 4) for c, r in zip(corpora, rngs)]
            for k in (1, 2):
                for a, b in zip(got[0], got[k]):
                    assert np.array_equal(a, b)
    # independent re-derivation: every sampled value is the target stored
    # at the readout's LAST byte (HEAD's semantics), for both classes
    for docs in (entries, _memmap_docs(tmp_path, bs, entries, "mm_rd")):
        corpus = bs.ByteDistillCorpus(docs, 255, window=1024, edge_frac=0.3)
        rng = np.random.default_rng(7)
        by_n = _by_n_bytes(docs)
        for _ in range(200):
            s = corpus.sample(rng)
            doc = by_n[int(s.n)]
            assert int(s.n) == doc.n_bytes
            for p, v in zip(s.pos, s.vals):
                assert int(v) == int(doc.tbytes[s.o + int(p) - 1])
    # hard mode never touches the RNG stream: same windows, same readout
    # positions, values exactly the thresholded web targets
    soft = bs.ByteDistillCorpus(entries, 255, window=1024, edge_frac=0.3)
    hard = bs.ByteDistillCorpus(entries, 255, window=1024, edge_frac=0.3,
                                target_mode="hard", hard_threshold=0.25)
    ra, rb = np.random.default_rng(11), np.random.default_rng(11)
    by_n = _by_n_bytes(entries)
    changed = 0
    for _ in range(100):
        sa, sb_ = soft.sample(ra), hard.sample(rb)
        assert sa.o == sb_.o and sa.end == sb_.end and sa.n == sb_.n
        assert np.array_equal(sa.row, sb_.row)
        assert np.array_equal(sa.pos, sb_.pos)
        doc = by_n[int(sa.n)]
        exp = _expected_hard(sa.vals, 0.25) \
            if int(doc.source) == sdata.SOURCE_WEB else sa.vals
        assert np.array_equal(sb_.vals, exp)
        changed += int(not np.array_equal(sa.vals, sb_.vals))
    assert changed > 0, "hard mode must change some sampled values"


# ---------------------------------------------------------------------------
# hard mode: the exact threshold boundary; gold stays unchanged
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("thr", [0.25, 0.5])
def test_hard_mode_threshold_boundary(thr):
    text = "Abra kad zol mir. Sus vel om rat!"     # 32 ASCII chars
    stored = int(np.rint(thr * 255.0))             # the code's uint8 store
    pat = [stored, stored - 1, 255, 0]
    targets = np.array((pat * (len(text) // len(pat) + 1))[:len(text)],
                        dtype=np.uint8)
    doc = _doc(text, targets, sdata.SOURCE_WEB)
    soft = bs.ByteDistillCorpus([doc], 63, window=512, edge_frac=0.0)
    hard = bs.ByteDistillCorpus([doc], 63, window=512, edge_frac=0.0,
                                target_mode="hard", hard_threshold=thr)
    sa = soft.sample(np.random.default_rng(0))
    sh = hard.sample(np.random.default_rng(0))
    assert np.array_equal(sa.pos, sh.pos)
    n = doc.n_bytes
    # vals are tbytes[0:n-1] (readout p -> last byte p-1)
    assert np.array_equal(sa.vals, targets[: n - 1])
    assert np.array_equal(sh.vals, _expected_hard(targets[: n - 1], thr))
    # exactly threshold*255 as stored maps to 1; one step below maps to 0
    assert (sh.vals[0::4] == 255).all()          # stored
    assert (sh.vals[1::4] == 0).all()            # stored - 1
    assert (sh.vals[2::4] == 255).all()          # 255 (prob 1.0)
    assert (sh.vals[3::4] == 0).all()            # 0 (prob 0.0)


def test_hard_mode_gold_targets_unchanged():
    text = "Alpha beta gamma. Delta epsilon zeta!"   # ASCII
    gold_targets = np.zeros(len(text), dtype=np.uint8)
    gold_targets[[16, 30]] = 255
    gdoc = _doc(text, gold_targets, sdata.SOURCE_GOLD)
    soft = bs.ByteDistillCorpus([gdoc], 63, window=512, edge_frac=0.0)
    hard = bs.ByteDistillCorpus([gdoc], 63, window=512, edge_frac=0.0,
                                target_mode="hard", hard_threshold=0.25)
    sa = soft.sample(np.random.default_rng(1))
    sh = hard.sample(np.random.default_rng(1))
    assert np.array_equal(sa.pos, sh.pos)
    # gold is 0/1 already: soft and hard supervise identical values
    assert np.array_equal(sa.vals, gold_targets[: gdoc.n_bytes - 1])
    assert np.array_equal(sh.vals, sa.vals)
    assert set(np.unique(sh.vals).tolist()) <= {0, 255}


def test_hard_mode_mixed_corpus_and_memmap(tmp_path):
    """A mixed web/gold corpus, both corpus classes: hard thresholds the
    web (teacher) values and leaves the gold values untouched."""
    rng = np.random.default_rng(3)
    web_text = "Abra kad zol mir. Sus vel om rat! " * 3
    web = _doc(web_text,
               rng.integers(0, 256, len(web_text)).astype(np.uint8),
               sdata.SOURCE_WEB, name="web")
    gold_text = "Alpha beta gamma. Delta epsilon zeta!"
    gold_targets = np.zeros(len(gold_text), dtype=np.uint8)
    gold_targets[[16, 30]] = 255
    gold = _doc(gold_text, gold_targets, sdata.SOURCE_GOLD, name="gold")
    for docs in ([web, gold],
                 _memmap_docs(tmp_path, bs, [web, gold], "mm_mixed")):
        soft = bs.ByteDistillCorpus(docs, 63, window=512, edge_frac=0.1)
        hard = bs.ByteDistillCorpus(docs, 63, window=512, edge_frac=0.1,
                                    target_mode="hard",
                                    hard_threshold=0.25)
        ra, rb = np.random.default_rng(9), np.random.default_rng(9)
        by_n = _by_n_bytes(docs)
        for _ in range(100):
            sa, sb_ = soft.sample(ra), hard.sample(rb)
            assert sa.o == sb_.o and sa.end == sb_.end
            assert np.array_equal(sa.pos, sb_.pos)
            doc = by_n[int(sa.n)]
            exp = _expected_hard(sa.vals, 0.25) \
                if int(doc.source) == sdata.SOURCE_WEB else sa.vals
            assert np.array_equal(sb_.vals, exp)


def test_hard_mode_through_real_cache_build(tmp_path):
    """The disk-backed corpus through the REAL cache builder, with teacher
    targets of exact stored values (64/63/5/255): hard mode thresholds the
    web entries' values, gold entries are unchanged, the arrays on disk
    keep the soft values."""
    work = tmp_path / "work"
    work.mkdir(parents=True, exist_ok=True)
    docs = [("w0", "Abra kad zol mir. Sus vel om rat!"),
            ("w1", "Alpha beta gamma delta epsilon zeta eta!")]
    tdir = work / "syn.web-00000.targets"
    w = TargetStoreWriter(tdir, teacher="synthetic",
                          shard_meta={"shard": "syn.web-00000.jsonl"})
    lines = []
    for did, text in docs:
        exact = np.array(([64, 63, 5, 255] * (len(text) // 4 + 1))
                         [:len(text)], dtype=np.uint8)
        assert len(exact) == len(text)
        w.add(did, exact)
        lines.append(json.dumps({"id": did, "text": text, "pb": []}))
    w.close()
    shard = work / "syn.web-00000.jsonl"
    shard.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tb = work / "ud" / "UD_Synthetic-EN"
    write_conllu(tb / "sy_en-ud-train.conllu",
                 ["Alpha beta gamma.", "Delta epsilon zeta!"])
    spec = {"web": [{"lang": "en",
                     "shards": [{"targets_dir": str(tdir),
                                 "text_shard": str(shard)}], "chars": 0}],
            "gold": [{"lang": "en",
                      "files": [str(tb / "sy_en-ud-train.conllu")]}]}
    spec_path = work / "data.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    cache = tmp_path / "cache"
    docs_mm, manifest = bs.build_or_load_byte_corpus_cache(
        cache, data_spec=spec, views={"clean": 1.0}, piece_chars=1000,
        gold_weight=1.0, seed=0, decontam_index=None, moses_backend="perl",
        data_sha256=bs.data_spec_sha256(str(spec_path)), log=print)
    sources = {int(d.source) for d in docs_mm}
    assert sources == {sdata.SOURCE_WEB, sdata.SOURCE_GOLD}
    soft = bs.ByteDistillCorpus(docs_mm, 63, window=512, edge_frac=0.05)
    hard = bs.ByteDistillCorpus(docs_mm, 63, window=512, edge_frac=0.05,
                                target_mode="hard", hard_threshold=0.25)
    ra, rb = np.random.default_rng(13), np.random.default_rng(13)
    by_n = _by_n_bytes(docs_mm)
    for _ in range(100):
        sa, sb_ = soft.sample(ra), hard.sample(rb)
        assert np.array_equal(sa.pos, sb_.pos)
        doc = by_n[int(sa.n)]
        exp = _expected_hard(sa.vals, 0.25) \
            if int(doc.source) == sdata.SOURCE_WEB else sa.vals
        assert np.array_equal(sb_.vals, exp)
        if int(doc.source) == sdata.SOURCE_WEB:
            assert set(np.unique(sb_.vals).tolist()) <= {0, 255}
    # the stored arrays still hold the SOFT values (the cache is untouched)
    for d in docs_mm:
        if int(d.source) == sdata.SOURCE_WEB:
            vals = np.asarray(d.tbytes)[np.asarray(d.lmask)]
            assert 64 in vals and 63 in vals and 5 in vals


# ---------------------------------------------------------------------------
# --data-fraction: first ceil(F*n) per (language, source) pair
# ---------------------------------------------------------------------------
def _frac_world_docs():
    """Two languages, two sources, a scrambled order (the rule is per pair
    in the EXISTING order, not per language)."""
    docs = []

    def add(text, source, lang, name, value):
        docs.append(_doc(text, np.full(len(text), value, np.uint8),
                         source, lang=lang, name=name))

    for i in range(5):
        add(f"en web piece number {i} of the toy corpus. ",
            sdata.SOURCE_WEB, "en", f"en_w{i}", 7)
    for i in range(3):
        add(f"en gold sentence number {i} here. ",
            sdata.SOURCE_GOLD, "en", f"en_g{i}", 9)
    for i in range(4):
        add(f"ru web piece number {i} of the toy corpus. ",
            sdata.SOURCE_WEB, "ru", f"ru_w{i}", 11)
    add("ru gold sentence here. ",
        sdata.SOURCE_GOLD, "ru", "ru_g0", 13)
    order = [0, 5, 8, 1, 6, 9, 2, 11, 3, 7, 12, 4, 10]
    assert sorted(order) == list(range(len(docs)))
    return [docs[i] for i in order]


def _frac_oracle(docs, fraction):
    """The spec, reimplemented in the test: per (lang, source) pair keep
    the first ceil(F*n) entries in their existing order."""
    n = {}
    for d in docs:
        n[(d.lang, int(d.source))] = n.get((d.lang, int(d.source)), 0) + 1
    limits = {k: math.ceil(fraction * v) for k, v in n.items()}
    seen, kept = {}, []
    for d in docs:
        k = (d.lang, int(d.source))
        seen[k] = seen.get(k, 0) + 1
        if seen[k] <= limits[k]:
            kept.append(d)
    return kept


def test_data_fraction_keeps_first_ceil_per_pair():
    trainer = load_trainer()
    docs = _frac_world_docs()
    for fraction in (0.5, 0.25, 1.0, 0.34):
        kept, report = trainer.keep_data_fraction(docs, fraction)
        assert kept == _frac_oracle(docs, fraction)   # order + identity
        per_lang = {}
        for d in docs:
            r = per_lang.setdefault(d.lang, [0, 0, 0, 0])
            r[1] += 1
            r[3] += d.n_bytes
        for d in kept:
            r = per_lang[d.lang]
            r[0] += 1
            r[2] += d.n_bytes
        assert set(report) == set(per_lang)
        for lang, (ke, te, kb, tb) in per_lang.items():
            r = report[lang]
            assert (r["kept_entries"], r["total_entries"]) == (ke, te)
            assert (r["kept_bytes"], r["total_bytes"]) == (kb, tb)
    # the ceil rule at 0.5/0.25 on this corpus
    kept_half, _ = trainer.keep_data_fraction(docs, 0.5)
    names = [d.name for d in kept_half]
    assert names == ["en_w0", "en_g0", "ru_w0", "en_w1", "en_g1",
                     "ru_w1", "en_w2", "ru_g0"]
    kept_q, _ = trainer.keep_data_fraction(docs, 0.25)
    assert [d.name for d in kept_q] == ["en_w0", "en_g0", "ru_w0",
                                        "en_w1", "ru_g0"]
    # 1.0 keeps everything: the sampling corpus is bit-identical
    kept_all, report_all = trainer.keep_data_fraction(docs, 1.0)
    assert kept_all == docs
    for r in report_all.values():
        assert r["kept_entries"] == r["total_entries"]
        assert r["kept_bytes"] == r["total_bytes"]
    a = bs.ByteDistillCorpus(kept_all, 63, window=512, edge_frac=0.05)
    b = bs.ByteDistillCorpus(docs, 63, window=512, edge_frac=0.05)
    ra, rb = np.random.default_rng(21), np.random.default_rng(21)
    for _ in range(100):
        xa, _, pa, va = a.batch(ra, 4)
        xb, _, pb_, vb = b.batch(rb, 4)
        assert np.array_equal(xa, xb) and np.array_equal(pa, pb_)
        assert np.array_equal(va, vb)
    # weights are recomputed over the kept entries (by bytes)
    kept_half_corpus = bs.ByteDistillCorpus(kept_half, 63, window=512)
    assert kept_half_corpus.entries == kept_half
    assert kept_half_corpus.total_bytes == sum(d.n_bytes for d in kept_half)


# ---------------------------------------------------------------------------
# the real CLI: smoke with each flag, config.json / train_summary.json
# ---------------------------------------------------------------------------
def test_cli_smoke_each_flag_20_steps(tmp_path, monkeypatch):
    trainer = load_trainer()
    _spec, spec_path, ud, _gw, _pc = synth_world(tmp_path)
    _stub_dev_filter(monkeypatch)

    # defaults + --views clean:1.0 (the D40 abl-views-clean mix)
    assert trainer.main(_trainer_args(tmp_path, "softclean", spec_path,
                                      ud, steps=20)) == 0
    # --target-mode hard (+ the default --hard-threshold 0.25)
    assert trainer.main(_trainer_args(tmp_path, "hard", spec_path, ud,
                                      steps=20,
                                      extra=["--target-mode", "hard"])
                        ) == 0
    # --data-fraction 0.5
    assert trainer.main(_trainer_args(tmp_path, "frac50", spec_path, ud,
                                      steps=20,
                                      extra=["--data-fraction", "0.5"])
                        ) == 0

    runs = {"softclean": ("soft", 0.25, 1.0),
            "hard": ("hard", 0.25, 1.0),
            "frac50": ("soft", 0.25, 0.5)}
    for name, (mode, thr, frac) in runs.items():
        run = tmp_path / "runs" / name
        cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
        assert cfg["target_mode"] == mode
        assert cfg["hard_threshold"] == thr
        assert cfg["data_fraction"] == frac
        assert cfg["views"] == "clean:1.0"
        summary = json.loads((run / "train_summary.json").read_text(
            encoding="utf-8"))
        assert summary["target_mode"] == mode
        assert summary["hard_threshold"] == thr
        assert summary["data_fraction"] == frac
        assert summary["steps_run"] == 20
        assert set(summary["data_fraction_by_lang"]) == {"en", "ru"}

    # run "hard" really trained on thresholded targets: identical batches
    # and supervised counts (the stream is shared), different losses
    def losses(name):
        return [json.loads(x)["loss"] for x in
                (tmp_path / "runs" / name / "train_log.jsonl")
                .read_text().splitlines()]

    def supervised(name):
        return [json.loads(x)["supervised"] for x in
                (tmp_path / "runs" / name / "train_log.jsonl")
                .read_text().splitlines()]

    assert supervised("softclean") == supervised("hard")
    assert losses("softclean") != losses("hard")

    # the fraction run: kept/total recorded per language, matching the
    # cache's entries table (first ceil(n/2) rows per (lang, source))
    summary = json.loads((tmp_path / "runs" / "frac50" /
                          "train_summary.json").read_text(encoding="utf-8"))
    cache = tmp_path / "runs" / "frac50" / "corpus_cache"
    manifest = json.loads((cache / "manifest.json").read_text(
        encoding="utf-8"))
    total_entries = 0
    for lang_dir in sorted((cache / "langs").iterdir()):
        rows = json.loads((lang_dir / "entries.json").read_text(
            encoding="utf-8"))["rows"]
        total_entries += len(rows)
        limits, seen, kept_rows = {}, {}, []
        for r in rows:
            k = int(r["source"])
            limits[k] = limits.get(k, 0) + 1
        limits = {k: math.ceil(0.5 * v) for k, v in limits.items()}
        for r in rows:
            k = int(r["source"])
            seen[k] = seen.get(k, 0) + 1
            if seen[k] <= limits[k]:
                kept_rows.append(r)
        lang = rows[0]["lang"]
        rec = summary["data_fraction_by_lang"][lang]
        assert rec["total_entries"] == len(rows)
        assert rec["kept_entries"] == len(kept_rows)
        assert rec["total_bytes"] == sum(int(r["length"]) for r in rows)
        assert rec["kept_bytes"] == sum(int(r["length"])
                                        for r in kept_rows)
        assert rec["kept_entries"] < rec["total_entries"]
    # the cache itself was NOT trimmed (sampling-only fraction)
    assert manifest["entries"] == total_entries
    # defaults keep everything: kept == total in the default run
    summary_a = json.loads((tmp_path / "runs" / "softclean" /
                            "train_summary.json").read_text(
        encoding="utf-8"))
    for rec in summary_a["data_fraction_by_lang"].values():
        assert rec["kept_entries"] == rec["total_entries"]
        assert rec["kept_bytes"] == rec["total_bytes"]


# ---------------------------------------------------------------------------
# the corpus cache: identity unchanged by the flags, existing cache reused
# ---------------------------------------------------------------------------
def test_cache_identity_untouched_by_flags(tmp_path, monkeypatch):
    trainer = load_trainer()
    _spec, spec_path, ud, _gw, _pc = synth_world(
        tmp_path, langs=("en",), n_docs=2, piece_chars=200)
    _stub_dev_filter(monkeypatch)
    cache_a = tmp_path / "cache_a"
    cache_c = tmp_path / "cache_c"
    steps = ["--steps", "4"]

    assert trainer.main(_trainer_args(
        tmp_path, "ca", spec_path, ud,
        extra=steps + ["--corpus-cache", str(cache_a)])) == 0
    state = {p: p.stat().st_mtime_ns for p in cache_a.rglob("*")
             if p.is_file()}
    manifest_a_bytes = (cache_a / "manifest.json").read_bytes()
    calls = []
    real = bs.build_language_windows
    monkeypatch.setattr(bs, "build_language_windows",
                        lambda *a, **k: calls.append(1) or real(*a, **k))

    # a flagged run REUSES the existing cache: no rebuild, nothing rewritten
    flags = ["--target-mode", "hard", "--hard-threshold", "0.25",
             "--data-fraction", "0.5"]
    assert trainer.main(_trainer_args(
        tmp_path, "cb", spec_path, ud,
        extra=steps + flags + ["--corpus-cache", str(cache_a)])) == 0
    assert not calls, "a flagged run must reuse the cache, not rebuild"
    assert {p: p.stat().st_mtime_ns for p in cache_a.rglob("*")
            if p.is_file()} == state
    assert (cache_a / "manifest.json").read_bytes() == manifest_a_bytes

    # a fresh cache built WITH the flags has the identical identity and
    # identical arrays; the flags appear nowhere in the manifest
    assert trainer.main(_trainer_args(
        tmp_path, "cc", spec_path, ud,
        extra=steps + flags + ["--corpus-cache", str(cache_c)])) == 0
    man_a = json.loads(manifest_a_bytes)
    man_c = json.loads((cache_c / "manifest.json").read_text(
        encoding="utf-8"))
    assert man_c["identity"] == man_a["identity"]
    assert json.dumps(man_c["identity"], sort_keys=True) == \
        json.dumps(man_a["identity"], sort_keys=True)
    raw = (cache_c / "manifest.json").read_text(encoding="utf-8")
    for key in ("target_mode", "data_fraction", "hard_threshold"):
        assert key not in raw
    for rec in man_a["langs"]:
        d_a = cache_a / rec["dir"]
        d_c = cache_c / rec["dir"]
        for f in ("enc.npy", "tbytes.npy", "entries.json"):
            assert (d_a / f).read_bytes() == (d_c / f).read_bytes()
    # the manifests agree on everything but the timestamps (created_utc,
    # per-language build_s)
    def strip(m):
        m = dict(m)
        m.pop("created_utc")
        m["langs"] = [dict(r) for r in m["langs"]]
        for r in m["langs"]:
            r["manifest"] = dict(r["manifest"])
            r["manifest"].pop("build_s")
        return m
    assert strip(man_a) == strip(man_c)


# ---------------------------------------------------------------------------
# resume: a changed flag refuses
# ---------------------------------------------------------------------------
def test_resume_refuses_changed_flags(tmp_path, monkeypatch):
    trainer = load_trainer()
    _spec, spec_path, ud, _gw, _pc = synth_world(
        tmp_path, langs=("en",), n_docs=2, piece_chars=200)
    _stub_dev_filter(monkeypatch)
    base = _trainer_args(tmp_path, "res", spec_path, ud, steps=20)
    leg1 = base + ["--stop-after", "6"]
    assert trainer.main(leg1) == 0
    for extra, key in ((["--target-mode", "hard"], "target_mode"),
                       (["--data-fraction", "0.5"], "data_fraction"),
                       (["--hard-threshold", "0.5"], "hard_threshold")):
        with pytest.raises(SystemExit, match=key) as ei:
            trainer.main(leg1 + extra)
        assert "REFUSING to resume" in str(ei.value)
    # unchanged flags resume and finish the run
    assert trainer.main(base) == 0
    summary = json.loads((tmp_path / "runs" / "res" /
                          "train_summary.json").read_text(encoding="utf-8"))
    assert summary["steps_run"] == 20


# ---------------------------------------------------------------------------
# --views clean:1.0 parses; the 11-block res config (D40 abl-deep)
# ---------------------------------------------------------------------------
def test_views_clean_1_0_and_flag_parsing():
    trainer = load_trainer()
    assert sdata.parse_view_weights("clean:1.0") == {"clean": 1.0}
    args = trainer.parse_args(["--name", "x", "--views", "clean:1.0"])
    assert args.views == "clean:1.0"
    assert args.target_mode == "soft"
    assert args.hard_threshold == 0.25
    assert args.data_fraction == 1.0
    for bad in ("0", "0.0", "1.5", "-0.25", "2"):
        with pytest.raises(SystemExit):
            trainer.parse_args(["--name", "x", "--data-fraction", bad])
    assert trainer.parse_args(
        ["--name", "x", "--data-fraction", "0.25"]).data_fraction == 0.25


def test_res_11block_config_builds_rf_and_macs():
    """D40 abl-deep: --dilations 1,2,4,8,16,32,64,1,2,4,8 --width 96
    --dim 16 --variant res builds, reports receptive field 285 and
    per_byte_macs 305,760."""
    trainer = load_trainer()
    args = trainer.parse_args(
        ["--name", "abl-deep", "--dilations", "1,2,4,8,16,32,64,1,2,4,8",
         "--width", "96", "--dim", "16", "--variant", "res"])
    cfg = trainer.parse_size(args)
    assert (cfg.dim, cfg.width, cfg.variant) == (16, 96, "res")
    assert cfg.receptive_field == 285
    assert bs.per_byte_macs(cfg) == 305_760
    model = bs.build_model(cfg, seed=0)
    assert model.receptive_field() == 285
    import torch
    with torch.no_grad():
        out = model(torch.zeros(2, 400, dtype=torch.int64))
    assert out.shape == (2, 400)
