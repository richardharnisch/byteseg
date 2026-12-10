"""Tests for the D40 ablation flags in the byte-student trainer
(scripts/student/train_byte_student.py, microsplit.byte_student):
``--target-mode soft|hard`` (+ ``--hard-threshold``) and
``--data-fraction`` (Vibe q36), then ``--view-filter KIND[,KIND...]``
and ``--train-seed N`` (Vibe q36b).

Coverage (q36 acceptance):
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

Coverage (q36b acceptance):
- no --view-filter keeps every entry in order (both corpus classes) and
  the composed pipeline (filter -> fraction -> corpus) samples
  bit-identically to the trainer as committed at git HEAD;
- --view-filter clean keeps EXACTLY the clean-view entries of a toy
  corpus with three view kinds and two languages (ru holds no clean
  entry: the report shows it and print_view_filter_report warns, naming
  it); a filter that empties the whole corpus is refused;
- view filter and data fraction compose in the stated order (view
  filter first, then the fraction cuts the filtered entries) - an order
  that differs from fraction-first on the toy corpus;
- the cache identity/manifest is unchanged by the flags, an existing
  cache is REUSED by a flagged run and a fresh cache built with
  --view-filter clean --train-seed 1 is byte-identical to the default
  one (manifest identity, enc/tbytes/entries files);
- --train-seed: the default reproduces the HEAD trainer's stream
  exactly (same losses, same cache reuse), --train-seed 0 equals the
  default, --train-seed 1 changes init and sampling while the corpus
  cache manifest and entries stay byte-identical; resume refuses a
  changed --view-filter / --train-seed;
- an unknown view kind is refused with an error naming it and the valid
  kinds; --view-filter clean runs end to end in the CLI smoke and is
  recorded in config.json / train_summary.json.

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


def _load_head_trainer(tmp_path: Path):
    """scripts/student/train_byte_student.py as COMMITTED at git HEAD,
    imported under a private module name (the same pattern as
    _load_head_byte_student; every path the module derives from __file__
    is overridden by the explicit --ud-root/--out of the runs below).
    Skipped when git or the file is unavailable; once q36b is committed
    the comparison is new-vs-new and stays green."""
    try:
        r = subprocess.run(
            ["git", "-C", str(ROOT), "show",
             "HEAD:scripts/student/train_byte_student.py"],
            capture_output=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired):
        pytest.skip("git is unavailable")
    if r.returncode != 0:
        pytest.skip("git show HEAD:scripts/student/train_byte_student.py "
                    "failed")
    p = tmp_path / "head_train_byte_student.py"
    p.write_bytes(r.stdout)
    name = "_head_train_byte_student"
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
    """The spec, reimplemented in the test: per (lang, source, view) keep
    the first ceil(F*n) entries in their existing order (D42)."""
    n = {}
    for d in docs:
        k = (d.lang, int(d.source), d.view)
        n[k] = n.get(k, 0) + 1
    limits = {k: math.ceil(fraction * v) for k, v in n.items()}
    seen, kept = {}, []
    for d in docs:
        k = (d.lang, int(d.source), d.view)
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
    # D42: a corpus listed grouped by view (as the cache lists it) keeps
    # the fraction of EVERY view, not a prefix of the first view
    grouped = []
    for view in ("clean", "lower", "moses_lower", "nopunct_lower"):
        for i in range(8):
            text = f"en {view} piece {i} of the toy corpus. "
            grouped.append(_doc(text, np.full(len(text), 7, np.uint8),
                                sdata.SOURCE_WEB, lang="en",
                                name=f"{view}{i}", view=view))
    kept_g, _ = trainer.keep_data_fraction(grouped, 0.25)
    assert [d.view for d in kept_g].count("clean") == 2
    assert sorted({d.view for d in kept_g}) == ["clean", "lower",
                                                "moses_lower",
                                                "nopunct_lower"]
    assert len(kept_g) == 8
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
                       (["--hard-threshold", "0.5"], "hard_threshold"),
                       (["--view-filter", "clean"], "view_filter"),
                       (["--train-seed", "1"], "train_seed")):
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


# ---------------------------------------------------------------------------
# q36b: --view-filter (sampling-time view restriction, D40 abl-views-clean)
# ---------------------------------------------------------------------------

def _three_view_docs():
    """A toy corpus with THREE view kinds (the pure-python ones) and TWO
    languages, both sources, globally distinct byte lengths (a sampled
    window identifies its entry by n_bytes), ru holding NO clean entry,
    and a scrambled order that keeps each (lang, source) pair's internal
    order - en's web pair starts with two 'lower' entries, so filtering
    to clean BEFORE a data fraction keeps a different set than
    fraction-first would."""
    specs = [
        ("en_w0", "en", "lower", sdata.SOURCE_WEB, 1),
        ("en_w1", "en", "lower", sdata.SOURCE_WEB, 2),
        ("en_w2", "en", "clean", sdata.SOURCE_WEB, 3),
        ("en_w3", "en", "clean", sdata.SOURCE_WEB, 4),
        ("en_g0", "en", "clean", sdata.SOURCE_GOLD, 5),
        ("en_g1", "en", "nopunct_lower", sdata.SOURCE_GOLD, 6),
        ("ru_w0", "ru", "lower", sdata.SOURCE_WEB, 7),
        ("ru_w1", "ru", "nopunct_lower", sdata.SOURCE_WEB, 8),
        ("ru_g0", "ru", "lower", sdata.SOURCE_GOLD, 9),
        ("ru_g1", "ru", "nopunct_lower", sdata.SOURCE_GOLD, 10),
    ]
    docs = []
    for name, lang, view, source, k in specs:
        text = f"{name} " + "x " * k
        docs.append(_doc(text, np.full(len(text), 5, np.uint8),
                         source, lang=lang, name=name, view=view))
    assert len({d.n_bytes for d in docs}) == len(docs)
    order = [6, 0, 7, 1, 4, 8, 2, 9, 3, 5]
    assert sorted(order) == list(range(len(docs)))
    return [docs[i] for i in order]


def test_view_filter_none_keeps_all_head_identical_stream(tmp_path):
    """No --view-filter: every entry is kept in order (both corpus
    classes) and the composed pipeline (filter -> fraction -> corpus)
    samples bit-identically to the trainer as committed at HEAD (its
    fraction -> corpus pipeline) for the same RNG seed."""
    trainer = load_trainer()
    head = _load_head_trainer(tmp_path)
    entries = _three_view_docs()
    for docs in (entries,
                 _memmap_docs(tmp_path, bs, entries, "mm_vf_none")):
        kept, report = trainer.filter_views(docs, None)
        assert kept == docs                       # order + identity
        for lang, per in report.items():
            for view, r in per.items():
                sub = [d for d in docs
                       if d.lang == lang and d.view == view]
                assert (r["kept_entries"], r["total_entries"]) \
                    == (len(sub), len(sub))
                assert (r["kept_bytes"], r["total_bytes"]) \
                    == (sum(int(d.n_bytes) for d in sub),) * 2
        docs_head, _ = head.keep_data_fraction(docs, 1.0)
        corpus_head = bs.ByteDistillCorpus(docs_head, 255, window=1024,
                                           edge_frac=0.3)
        docs_new, _ = trainer.keep_data_fraction(kept, 1.0)
        corpus_new = bs.ByteDistillCorpus(docs_new, 255, window=1024,
                                          edge_frac=0.3)
        ra, rb = np.random.default_rng(2024), np.random.default_rng(2024)
        for _ in range(100):
            xa, _, pa, va = corpus_head.batch(ra, 4)
            xb, _, pb_, vb = corpus_new.batch(rb, 4)
            assert np.array_equal(xa, xb) and np.array_equal(pa, pb_)
            assert np.array_equal(va, vb)


def test_view_filter_clean_keeps_exactly_clean_entries(tmp_path, capsys):
    """--view-filter clean keeps EXACTLY the clean-view entries of the
    three-view, two-language toy corpus (both corpus classes); ru has no
    clean entry, the report shows it and print_view_filter_report warns,
    naming ru (en, which keeps entries, gets no warning)."""
    trainer = load_trainer()
    docs = _three_view_docs()
    expected = [d for d in docs if d.view == "clean"]
    assert [d.name for d in expected] == ["en_g0", "en_w2", "en_w3"]
    kept, report = trainer.filter_views(docs, ("clean",))
    assert kept == expected
    assert {d.name for d in kept} == {"en_g0", "en_w2", "en_w3"}
    assert all(d.view == "clean" for d in kept)
    assert set(report) == {"en", "ru"}
    assert set(report["en"]) == {"clean", "lower", "nopunct_lower"}
    assert set(report["ru"]) == {"lower", "nopunct_lower"}
    assert report["en"]["clean"]["total_entries"] == 3
    assert report["en"]["lower"] == {"kept_entries": 0, "total_entries": 2,
                                     "kept_bytes": 0,
                                     "total_bytes": sum(
                                         d.n_bytes for d in docs
                                         if d.name in ("en_w0", "en_w1"))}
    # exact per-view accounting, derived independently from the docs
    for lang, per in report.items():
        for view, r in per.items():
            sub = [d for d in docs if d.lang == lang and d.view == view]
            assert r["total_entries"] == len(sub)
            assert r["total_bytes"] == sum(int(d.n_bytes) for d in sub)
            exp_kept = len(sub) if view == "clean" else 0
            assert r["kept_entries"] == exp_kept
            assert r["kept_bytes"] == (sum(int(d.n_bytes) for d in sub)
                                       if view == "clean" else 0)
    # the memmap class: the same entries, the same report
    mm = _memmap_docs(tmp_path, bs, docs, "mm_vf_clean")
    kept_mm, report_mm = trainer.filter_views(mm, ("clean",))
    assert [d.name for d in kept_mm] == [d.name for d in kept]
    assert all(d.view == "clean" for d in kept_mm)
    assert report_mm == report
    # weights are recomputed over the kept entries; sampling draws only
    # clean docs (distinct lengths identify the entry)
    corpus = bs.ByteDistillCorpus(kept, 63, window=512, edge_frac=0.1)
    assert corpus.entries == kept
    assert corpus.total_bytes == sum(int(d.n_bytes) for d in kept)
    by_n = _by_n_bytes(kept)
    rng = np.random.default_rng(31)
    for _ in range(100):
        s = corpus.sample(rng)
        assert int(s.n) in by_n
    # the warning names the language the filter empties (ru), not en
    trainer.print_view_filter_report(report, ("clean",))
    out = capsys.readouterr().out
    assert out.count("WARNING") == 1
    assert "WARNING" in out and "ru" in out
    assert "dropping ru from sampling" in out
    assert "view filter clean: en entries 3/6" in out


def test_view_filter_then_data_fraction_compose():
    """The stated order: view filter FIRST, then the data fraction cuts
    the view-filtered entries (per (language, source, view), first
    ceil(F*n) in their existing order, D42)."""
    trainer = load_trainer()
    docs = _three_view_docs()
    for kinds in (None, ("clean",), ("clean", "lower")):
        for frac in (1.0, 0.5, 0.25, 0.34):
            kept_v, rep_v = trainer.filter_views(docs, kinds)
            subset = docs if kinds is None \
                else [d for d in docs if d.view in set(kinds)]
            assert kept_v == subset
            kept, rep_f = trainer.keep_data_fraction(kept_v, frac)
            assert kept == _frac_oracle(subset, frac)
            # the fraction's totals are over the VIEW-FILTERED entries
            # (= the view report's kept counts, not its totals)
            for lang, rep in rep_f.items():
                assert rep["total_entries"] == sum(
                    r["kept_entries"] for r in rep_v[lang].values())
                assert rep["total_bytes"] == sum(
                    r["kept_bytes"] for r in rep_v[lang].values())
    # D42: with the fraction taken per (language, source, view), the view
    # filter and the fraction commute (before the fix, en's web pair began
    # with two 'lower' entries and fraction-first kept no clean web entry)
    kinds = ("clean",)
    kept_v, _ = trainer.filter_views(docs, kinds)
    filter_first, _ = trainer.keep_data_fraction(kept_v, 0.5)
    frac_first, _ = trainer.keep_data_fraction(docs, 0.5)
    frac_first, _ = trainer.filter_views(frac_first, kinds)
    assert [d.name for d in filter_first] == ["en_g0", "en_w2"]
    assert filter_first == frac_first


def test_view_filter_parsing_and_unknown_kind_refused(capsys):
    trainer = load_trainer()
    args = trainer.parse_args(["--name", "x"])
    assert args.view_filter is None
    assert args.train_seed is None
    assert trainer.parse_args(["--name", "x", "--view-filter",
                               "clean"]).view_filter == ("clean",)
    assert trainer.parse_args(["--name", "x", "--view-filter",
                               "clean, lower"]).view_filter \
        == ("clean", "lower")
    assert trainer.parse_args(["--name", "x", "--view-filter",
                               "clean,clean"]).view_filter == ("clean",)
    assert trainer.parse_args(["--name", "x", "--view-filter",
                               ""]).view_filter is None
    assert trainer.parse_args(
        ["--name", "x", "--view-filter",
         "clean,nopunct_lower,moses_lower,lower,moses_nopunct"]
    ).view_filter == ("clean", "nopunct_lower", "moses_lower", "lower",
                      "moses_nopunct")
    assert trainer.parse_args(["--name", "x", "--train-seed",
                               "7"]).train_seed == 7
    for bad in ("nope", "clean,nope", "CLEAN"):
        with pytest.raises(SystemExit):
            trainer.parse_args(["--name", "x", "--view-filter", bad])
        err = capsys.readouterr().err
        assert "unknown view kind" in err
        assert f"'{bad.split(',')[-1].strip()}'" in err
        assert "'clean'" in err               # the valid kinds are listed


def test_view_filter_empty_corpus_refused(tmp_path, monkeypatch):
    """A filter that matches no entry of the corpus refuses the run
    (after warning per language)."""
    trainer = load_trainer()
    _spec, spec_path, ud, _gw, _pc = synth_world(
        tmp_path, langs=("en",), n_docs=1, piece_chars=200)
    _stub_dev_filter(monkeypatch)
    with pytest.raises(SystemExit, match="no training entries"):
        trainer.main(_trainer_args(tmp_path, "empty", spec_path, ud,
                                   steps=4,
                                   extra=["--view-filter", "moses_lower"]))


def test_view_filter_train_seed_cache_identity_and_reuse(
        tmp_path, monkeypatch):
    """The corpus cache is untouched by --view-filter / --train-seed:
    a flagged run REUSES an existing cache (no rebuild, nothing
    rewritten), and a fresh cache built WITH the flags has the identical
    identity and byte-identical arrays and entries table - the corpus
    keeps --seed (--views still describes how the cache was built)."""
    trainer = load_trainer()
    _spec, spec_path, ud, _gw, _pc = synth_world(
        tmp_path, langs=("en",), n_docs=2, piece_chars=200)
    _stub_dev_filter(monkeypatch)
    views = "clean:0.5,lower:0.5"
    cache_a = tmp_path / "cache_a"
    cache_c = tmp_path / "cache_c"
    steps = ["--steps", "4"]

    assert trainer.main(_trainer_args(
        tmp_path, "ca", spec_path, ud, views=views,
        extra=steps + ["--corpus-cache", str(cache_a)])) == 0
    state = {p: p.stat().st_mtime_ns for p in cache_a.rglob("*")
             if p.is_file()}
    manifest_a_bytes = (cache_a / "manifest.json").read_bytes()
    calls = []
    real = bs.build_language_windows
    monkeypatch.setattr(bs, "build_language_windows",
                        lambda *a, **k: calls.append(1) or real(*a, **k))

    flags = ["--view-filter", "clean", "--train-seed", "1"]
    assert trainer.main(_trainer_args(
        tmp_path, "cb", spec_path, ud, views=views,
        extra=steps + flags + ["--corpus-cache", str(cache_a)])) == 0
    assert not calls, "a flagged run must reuse the cache, not rebuild"
    assert {p: p.stat().st_mtime_ns for p in cache_a.rglob("*")
            if p.is_file()} == state
    assert (cache_a / "manifest.json").read_bytes() == manifest_a_bytes
    cfg_cb = json.loads((tmp_path / "runs" / "cb" / "config.json")
                        .read_text(encoding="utf-8"))
    assert cfg_cb["view_filter"] == ["clean"]
    assert cfg_cb["train_seed"] == 1

    assert trainer.main(_trainer_args(
        tmp_path, "cc", spec_path, ud, views=views,
        extra=steps + flags + ["--corpus-cache", str(cache_c)])) == 0
    man_a = json.loads(manifest_a_bytes)
    man_c = json.loads((cache_c / "manifest.json").read_text(
        encoding="utf-8"))
    assert man_c["identity"] == man_a["identity"]
    raw = (cache_c / "manifest.json").read_text(encoding="utf-8")
    # quoted keys: the raw text holds tmp paths that embed the TEST's
    # name, which itself contains "view_filter"
    for key in ("view_filter", "train_seed", "data_fraction",
                "target_mode"):
        assert f'"{key}"' not in raw
    for rec in man_a["langs"]:
        d_a = cache_a / rec["dir"]
        d_c = cache_c / rec["dir"]
        for f in ("enc.npy", "tbytes.npy", "entries.json"):
            assert (d_a / f).read_bytes() == (d_c / f).read_bytes()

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
# q36b: --train-seed (D40 seed replicates)
# ---------------------------------------------------------------------------

def test_train_seed_default_head_identical_flag_changes_stream(
        tmp_path, monkeypatch):
    """--train-seed default: the run's stream (init + sampled windows,
    i.e. the train_log losses) is identical to the trainer at HEAD and
    the seed-0 cache is reused; --train-seed 0 is the same default;
    --train-seed 1 changes init and sampling while the corpus cache
    manifest and its files stay byte-identical (the corpus keeps --seed)."""
    trainer = load_trainer()
    head = _load_head_trainer(tmp_path)
    _spec, spec_path, ud, _gw, _pc = synth_world(tmp_path)
    _stub_dev_filter(monkeypatch)
    cache = tmp_path / "cache"

    def losses(name):
        return [json.loads(x)["loss"] for x in
                (tmp_path / "runs" / name / "train_log.jsonl")
                .read_text().splitlines()]

    def run(name, extra=()):
        return trainer.main(_trainer_args(tmp_path, name, spec_path, ud,
                                          steps=20)
                            + ["--corpus-cache", str(cache)] + list(extra))

    # the HEAD trainer builds the seed-0 cache; the new trainer's default
    # run reuses it and reproduces the stream exactly
    assert head.main(_trainer_args(tmp_path, "head", spec_path, ud,
                                   steps=20)
                     + ["--corpus-cache", str(cache)]) == 0
    calls = []
    real = bs.build_language_windows
    monkeypatch.setattr(bs, "build_language_windows",
                        lambda *a, **k: calls.append(1) or real(*a, **k))
    assert run("base") == 0
    assert not calls, "the default run must reuse the seed-0 cache"
    assert losses("base") == losses("head")

    # --train-seed 0 = the default, spelled out: identical stream
    assert run("ts0", ["--train-seed", "0"]) == 0
    assert losses("ts0") == losses("base")
    s0 = json.loads((tmp_path / "runs" / "ts0" / "train_summary.json")
                    .read_text(encoding="utf-8"))
    assert s0["train_seed"] == 0

    # --train-seed 1: init and sampling change; the cache does not
    state = {p: p.stat().st_mtime_ns for p in cache.rglob("*")
             if p.is_file()}
    manifest_bytes = (cache / "manifest.json").read_bytes()
    assert run("ts1", ["--train-seed", "1"]) == 0
    assert not calls, "--train-seed must not rebuild the corpus cache"
    assert {p: p.stat().st_mtime_ns for p in cache.rglob("*")
            if p.is_file()} == state
    assert (cache / "manifest.json").read_bytes() == manifest_bytes
    assert losses("ts1") != losses("base")
    cfg = json.loads((tmp_path / "runs" / "ts1" / "config.json")
                     .read_text(encoding="utf-8"))
    assert cfg["train_seed"] == 1
    assert cfg["view_filter"] is None
    s1 = json.loads((tmp_path / "runs" / "ts1" / "train_summary.json")
                    .read_text(encoding="utf-8"))
    assert s1["train_seed"] == 1
    assert s1["steps_run"] == 20
    # a different train seed resamples the windows, so the per-log
    # supervised counts differ too (the corpus - and only the corpus -
    # is shared through the seed-0 cache)
    sup = lambda name: [json.loads(x)["supervised"] for x in
                        (tmp_path / "runs" / name / "train_log.jsonl")
                        .read_text().splitlines()]  # noqa: E731
    assert sup("ts1") != sup("base")


def test_cli_smoke_view_filter_clean_records_flag(tmp_path, monkeypatch):
    """A 20-step CPU smoke of the real CLI with --view-filter clean on a
    two-view corpus: the flag is recorded in config.json and
    train_summary.json, the per-language per-view report matches the
    cache's entries table (sampling keeps exactly the clean rows), and
    the filter really dropped the lower-view entries."""
    trainer = load_trainer()
    _spec, spec_path, ud, _gw, _pc = synth_world(tmp_path)
    _stub_dev_filter(monkeypatch)
    assert trainer.main(_trainer_args(
        tmp_path, "vf", spec_path, ud, steps=20,
        views="clean:0.5,lower:0.5",
        extra=["--view-filter", "clean"])) == 0
    run = tmp_path / "runs" / "vf"
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    assert cfg["view_filter"] == ["clean"]
    assert cfg["train_seed"] is None
    summary = json.loads((run / "train_summary.json").read_text(
        encoding="utf-8"))
    assert summary["view_filter"] == ["clean"]
    assert summary["train_seed"] == 0
    assert summary["steps_run"] == 20
    assert set(summary["view_filter_by_lang"]) == {"en", "ru"}
    # the report matches the cache's entries table per language and view
    cache = run / "corpus_cache"
    dropped = 0
    for lang_dir in sorted((cache / "langs").iterdir()):
        rows = json.loads((lang_dir / "entries.json").read_text(
            encoding="utf-8"))["rows"]
        lang = rows[0]["lang"]
        per_view: dict = {}
        for r in rows:
            v = per_view.setdefault(r["view"], [0, 0])
            v[0] += 1
            v[1] += int(r["length"])
        rec = summary["view_filter_by_lang"][lang]
        assert set(rec) == set(per_view)
        for view, (te, tb) in per_view.items():
            exp_ke = te if view == "clean" else 0
            exp_kb = tb if view == "clean" else 0
            assert rec[view]["total_entries"] == te
            assert rec[view]["total_bytes"] == tb
            assert rec[view]["kept_entries"] == exp_ke
            assert rec[view]["kept_bytes"] == exp_kb
            dropped += te - exp_ke
    assert dropped > 0, "the corpus holds lower-view entries; the " \
                        "filter must drop them from sampling"
    # the data-fraction report is computed over the VIEW-FILTERED corpus
    for lang, rec in summary["data_fraction_by_lang"].items():
        per = summary["view_filter_by_lang"][lang]
        assert rec["kept_entries"] == rec["total_entries"] \
            == sum(r["kept_entries"] for r in per.values())
        assert rec["total_bytes"] \
            == sum(r["kept_bytes"] for r in per.values())
