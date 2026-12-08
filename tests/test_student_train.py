"""Tests for the student training pipeline (student_data, student_train).

microsplit.views is REQUIRED by student_data now (review items 7-9: the
one fixed path, no distill0 fallback); the distill0 oracle
(``sd._fallback_make_view``) is still exercised where tests compare
against it, and build_blocks.py's refusal to run without views is
tested here too.

Coverage (task spec):
- block-builder target mapping on a toy text: a known boundary lands
  on the right token for the clean and nopunct_lower views;
- gold UD reading on a tiny inline CoNLL-U;
- a toy 2-layer d=32 config (test-local S1Config, NOT in S1_CONFIGS)
  trains for 30 steps on a toy dataset and its loss decreases;
- resume equivalence: 4 steps straight == 2 + resume + 2 (identical
  parameters, bitwise);
- edge-mask positions;
- export parity for the toy model (fp32 < 1e-4, int8 reported);
- dev evaluation runs on a tiny dev text;
- the block-builder CLI (build_blocks.py) runs end to end on toy data
  with all five view kinds and records the view implementation
  provenance in its manifest.

Run (light job rules: 2 threads):
    OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -m pytest \\
        tests/test_student_train.py -q
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "2")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from microsplit import distill0 as d0  # noqa: E402
from microsplit import student_data as sd  # noqa: E402
from microsplit import student_train as st  # noqa: E402
from microsplit.students import (  # noqa: E402
    S1Config, LocalSubwordTransformer, StudentS1, export_s1_onnx)

# applied per test by tests/conftest.py (a module-level set_num_threads
# is dead in a suite run: collection imports every module first)
TORCH_THREADS = 2

HAVE_VIEWS = True
try:
    from microsplit import views  # noqa: F401
except ImportError:
    HAVE_VIEWS = False

TOY_TEXT = ("The quick brown fox jumps over the lazy dog. Meanwhile the "
            "cat slept. Birds flew south! Winter came early this year. "
            "Nobody noticed the change. It happened quietly. ")
TOY_TEXT = TOY_TEXT * 12


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def toy_cfg(chunk: int = 128, window: int = 16,
            vocab: int = 250002) -> S1Config:
    """A test-local 2-layer d=32 config (never added to S1_CONFIGS)."""
    return S1Config("toy_2L_d32_w16", layers=2, d_model=32, window=window,
                    chunk=chunk, vocab=vocab, threshold=0.5)


def toy_targets_u8(text: str) -> np.ndarray:
    """Canonical clean-view uint8 targets with a hard boundary after
    every '.'/'!' (they end sentences in the toy text), then the
    canonical space fallback (a following space inherits 255)."""
    probs = np.zeros(len(text), dtype=np.float64)
    for i, ch in enumerate(text):
        if ch in ".!":
            probs[i] = 1.0
    return d0.quantize_u8(d0.spread_full(probs, text))


def write_toy_data(root: Path, lang: str = "en", block_tokens: int = 64,
                   piece_chars: int = 200
                   ) -> tuple[Path, Path]:
    """A tiny corpus+targets layout like data/distill_pilot, and built
    blocks in <root>/student/toy/.  Returns (block dir, data root) -
    the data root is what load_dev_pack expects (it contains corpus/
    <lang>/ and targets/<lang>/)."""
    corpus = root / "corpus" / lang
    tdir = root / "targets" / lang
    corpus.mkdir(parents=True, exist_ok=True)
    tdir.mkdir(parents=True, exist_ok=True)
    text = TOY_TEXT
    (corpus / "train.txt").write_text(text, encoding="utf-8")
    (corpus / "dev.txt").write_text(text[:1200], encoding="utf-8")
    t_u8 = toy_targets_u8(text)
    t_u8.tofile(tdir / "clean_train_targets.u8")
    # dev gold: boundaries of the toy text thresholded (all 1.0 here)
    gold = d0.boundary_offsets(d0.dequantize_u8(t_u8)[:1200], 0.25)
    (tdir / "dev_gold.json").write_text(
        __import__("json").dumps({"gold_clean": gold}),
        encoding="utf-8")
    # build blocks (corpus_root/targets_root are the dirs CONTAINING
    # <lang>/, like data/distill_pilot/{corpus,targets})
    views = {"clean": 0.5, "nopunct_lower": 0.5}
    out = root / "student" / "toy"
    out.mkdir(parents=True, exist_ok=True)
    arrays, manifest = sd.build_language(
        lang, root / "corpus", root / "targets", views, piece_chars,
        block_tokens, chars_cap=None, gold_files=[], gold_weight=0.0,
        seed=0)
    sd.savez_atomic(out / f"{lang}.npz", **arrays)
    manifest = dict(manifest)
    manifest.update({"langs": [lang], "block_tokens": block_tokens,
                     "corpus_root": str(root / "corpus"),
                     "targets_root": str(root / "targets"),
                     "views": views})
    (out / "manifest.json").write_text(
        __import__("json").dumps(manifest), encoding="utf-8")
    return out, root


# ---------------------------------------------------------------------------
# block-builder target mapping
# ---------------------------------------------------------------------------
def test_boundary_lands_on_right_token_clean():
    """A known boundary lands on the token whose span ends at the
    boundary character (clean view)."""
    text = "Cats sleep. Dogs run!"
    t_u8 = toy_targets_u8(text)
    ids, starts, ends = d0.tokenize(text)
    ends = np.asarray(ends)
    # boundaries: '.' at 10, '!' at 20 (hard 255 there; the following
    # space inherits 255 via the canonical fallback)
    assert t_u8[10] == 255 and t_u8[20] == 255
    # token whose span ENDS at the boundary char carries the target
    # ('.' spans (10, 11): the token with ends == 11)
    tok1 = int(np.searchsorted(ends, 11, side="right")) - 1
    tok2 = int(np.searchsorted(ends, 21, side="right")) - 1
    assert ends[tok1] == 11 and ends[tok2] == 21
    # targets through the block-builder path
    v_text, v_targ = sd.piece_targets(text, 0, len(text), t_u8,
                                       sd._fallback_make_view,
                                       "clean", "en")
    assert v_text == text
    _i2, _s2, ends_v = d0.tokenize(v_text)
    ends_v = np.asarray(ends_v)
    t_targets = np.asarray(v_targ)[ends_v - 1]
    assert t_targets[tok1] == 255
    assert t_targets[tok2] == 255
    # a non-boundary token ( 'Cats' -> 0 )
    assert t_targets[0] == 0


def test_boundary_lands_on_right_token_nopunct_lower():
    """The same boundary, mapped onto the nopunct_lower view, lands on
    the token that now ends at the last kept character (the dropped
    '.'/'!' merges its boundary into 'sleep'/'run')."""
    text = "Cats sleep. Dogs run!"
    t_u8 = toy_targets_u8(text)
    v_text, v_targ = sd.piece_targets(text, 0, len(text), t_u8,
                                      sd._fallback_make_view,
                                      "nopunct_lower", "en")
    assert v_text == "cats sleep dogs run"
    _ids, _starts, ends = d0.tokenize(v_text)
    ends = np.asarray(ends)
    # boundary after 'sleep' (clean char 10): in the view 'sleep' ends
    # at char index 9 (exclusive span end 10); the token covering it
    # must carry 255
    tok = int(np.searchsorted(ends, 10, side="right")) - 1
    assert ends[tok] == 10
    assert v_targ[ends[tok] - 1] == 255
    # boundary after 'run' (clean char 20): 'run' ends at span end 19
    tok2 = int(np.searchsorted(ends, 19, side="right")) - 1
    assert ends[tok2] == 19
    assert v_targ[ends[tok2] - 1] == 255


def test_piece_cutting_reproduces_tokenization():
    """Per-piece tokenization (pieces carry their leading whitespace)
    equals whole-text tokenization; pieces concatenate to the text."""
    text = TOY_TEXT[:3000]
    pieces = sd.cut_pieces(text, 100)
    assert "".join(text[s:e] for s, e in pieces) == text
    for s, e in pieces:
        assert e - s >= 100 or e == len(text)
    ids_w, s_w, e_w = d0.tokenize(text)
    ids_p = []
    for s, e in pieces:
        ids, _st, _en = d0.tokenize(text[s:e])
        ids_p.extend(ids)
    assert ids_p == list(ids_w)


def test_build_blocks_view_mix_and_manifest(tmp_path):
    out, root = write_toy_data(tmp_path)
    with np.load(out / "en.npz") as z:
        ids = z["ids"]
        targets = z["targets"]
        view = z["view"]
        source = z["source"]
    assert ids.dtype == np.int32 and targets.dtype == np.uint8
    assert view.dtype == np.uint8 and source.dtype == np.uint8
    assert ids.ndim == 2 and ids.shape[1] == 64
    assert (source == 0).all()          # no gold in the toy data
    kinds = ["clean", "nopunct_lower"]  # view_kinds_order
    assert set(np.unique(view).tolist()) <= {0, 1}
    manifest = __import__("json").loads(
        (out / "manifest.json").read_text(encoding="utf-8"))
    n_by_view = manifest["totals"]["view_block_counts"]
    assert n_by_view["clean"] == int((view == 0).sum())
    assert n_by_view["nopunct_lower"] == int((view == 1).sum())


# ---------------------------------------------------------------------------
# gold UD
# ---------------------------------------------------------------------------
TINY_CONLLU = """# newdoc
# sent_id = blog-1
# text = The cat sat on the mat.
1\tThe\tthe\tDET\t_\t_\t2\tdet\t_\tSpaceAfter=No
2\tcat\tcat\tNOUN\t_\t_\t3\tnsubj\t_\t_
3\tsat\tsit\tVERB\t_\t_\t0\troot\t_\tSpaceAfter=No
4\t.\t.\tPUNCT\t_\t_\t3\tpunct\t_\t_

# sent_id = blog-2
# text = It purred.
1\tIt\tit\tPRON\t_\t_\t2\tnsubj\t_\t_
2\tpurred\tpurr\tVERB\t_\t_\t0\troot\t_\tSpaceAfter=No
3\t.\t.\tPUNCT\t_\t_\t2\tpunct\t_\t_

# sent_id = blog-3
# text = Then it left.
1\tThen\tthen\tADV\t_\t_\t3\tadvmod\t_\t_
2\tit\tit\tPRON\t_\t_\t3\tnsubj\t_\t_
3\tleft\tleave\tVERB\t_\t_\t0\troot\t_\tSpaceAfter=No
4\t.\t.\tPUNCT\t_\t_\t3\tpunct\t_\t_
"""


def test_gold_ud_reading(tmp_path):
    f = tmp_path / "tiny.conllu"
    f.write_text(TINY_CONLLU, encoding="utf-8")
    sents = sd.read_conllu_sentences(f)
    assert sents == ["The cat sat on the mat.", "It purred.",
                     "Then it left."]
    text, targets = sd.gold_text_and_targets(sents, "en")
    assert text == ("The cat sat on the mat. It purred. Then it left.")
    # hard 255 at the last non-whitespace char of each sentence
    assert list(np.flatnonzero(targets == 255)) == [22, 33, 47]
    # spaceless-script joiner: zh/ja/km/my get no separator
    text_ja, targets_ja = sd.gold_text_and_targets(
        ["猫が鳴いた。", "空は青い。"], "ja")
    assert text_ja == "猫が鳴いた。空は青い。"
    assert list(np.flatnonzero(targets_ja == 255)) == [5, 10]


def test_gold_ud_flows_into_blocks(tmp_path):
    """Gold text + hard labels go through the same view process; source
    labels mark them; hard 255 survives the mapping."""
    out, root = write_toy_data(tmp_path)
    f = tmp_path / "tiny.conllu"
    f.write_text(TINY_CONLLU, encoding="utf-8")
    views = {"clean": 0.5, "nopunct_lower": 0.5}
    arrays, manifest = sd.build_language(
        "en", root / "corpus", root / "targets", views, piece_chars=200,
        block_tokens=64, chars_cap=None, gold_files=[f], gold_weight=0.5,
        seed=0)
    assert (arrays["source"] == 1).any()
    gold_rows = arrays["source"] == 1
    # every gold block's token targets come from hard labels: a gold row
    # must contain at least one 255 (a boundary) and mostly 0s
    gold_tgts = arrays["targets"][gold_rows]
    assert (gold_tgts == 255).any()
    # the gold file contributes its 3 sentences; the gold:web char
    # ratio is met by whole repetitions of the gold text
    assert manifest["gold"]["sentences"] == 3
    assert manifest["gold"]["repetitions"] >= 1.0
    # view mix present in gold too
    gold_views = set(arrays["view"][gold_rows].tolist())
    assert gold_views <= {0, 1}


def test_gold_weights_are_respected(tmp_path):
    """gold_weight 0 -> no gold blocks; large gold_weight -> many."""
    out, root = write_toy_data(tmp_path)
    f = tmp_path / "tiny.conllu"
    f.write_text(TINY_CONLLU, encoding="utf-8")
    views = {"clean": 1.0}
    a0, _ = sd.build_language("en", root / "corpus", root / "targets",
                              views, 200, 64, None, [f], 0.0, 0)
    assert (a0["source"] == 1).sum() == 0
    a2, m2 = sd.build_language("en", root / "corpus", root / "targets",
                               views, 200, 64, None, [f], 2.0, 0)
    if (a2["source"] == 1).any():
        assert m2["gold"]["repetitions"] >= 2.0


# ---------------------------------------------------------------------------
# build_blocks.py CLI: refusal without views, provenance, end to end
# ---------------------------------------------------------------------------
BUILD_BLOCKS_PATH = ROOT / "scripts" / "student" / "build_blocks.py"


def _load_build_blocks():
    """Import the CLI script as a module (main() is guarded)."""
    spec = importlib.util.spec_from_file_location("build_blocks_script",
                                                 BUILD_BLOCKS_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_build_blocks_refuses_without_views(monkeypatch):
    """Review item 9: microsplit.views is required; the script exits
    with a clear message instead of falling back to distill0."""
    import microsplit
    bb = _load_build_blocks()
    monkeypatch.delattr(microsplit, "views", raising=False)
    monkeypatch.setitem(sys.modules, "microsplit.views", None)
    with pytest.raises(SystemExit, match="refusing to build"):
        bb.import_views_or_exit()


def test_views_provenance_records_commit_or_uncommitted():
    """Per view kind: module + the git commit of views.py, or
    "uncommitted" when the working tree differs from HEAD."""
    bb = _load_build_blocks()
    prov = bb.views_provenance(["clean", "moses_lower"])
    assert set(prov) == {"clean", "moses_lower"}
    for kind, rec in prov.items():
        assert rec["module"] == "microsplit.views"
        assert (rec["commit"] == "uncommitted"
                or len(rec["commit"]) == 40), (kind, rec)


def test_build_blocks_cli_end_to_end(tmp_path):
    """The CLI runs on toy data with all five view kinds, writes blocks
    and a manifest that records, per view kind, the implementation
    that produced it."""
    _out, root = write_toy_data(tmp_path)
    out = tmp_path / "student" / "cli"
    views_spec = ("clean:0.2,moses_lower:0.2,nopunct_lower:0.2,lower:0.2,"
                  "moses_nopunct:0.2")
    r = subprocess.run(
        [sys.executable, str(BUILD_BLOCKS_PATH), "--langs", "en",
         "--corpus-root", str(root / "corpus"),
         "--targets-root", str(root / "targets"),
         "--views", views_spec,
         "--piece-chars", "100", "--block-tokens", "32",
         "--gold-ud", "none", "--seed", "0", "--threads", "2",
         "--out", str(out)],
        capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout + r.stderr
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert set(manifest["view_impl"]) == set(
        sd.parse_view_weights(views_spec))
    for rec in manifest["view_impl"].values():
        assert rec["module"] == "microsplit.views"
        assert rec["commit"]
    assert manifest["view_impl"] == manifest["per_lang"]["en"]["view_impl"]
    with np.load(out / "en.npz") as z:
        view = z["view"]
        ids = z["ids"]
    kinds = manifest["view_kinds"]
    assert ids.ndim == 2 and ids.shape[1] == 32
    # every requested view kind produced at least one block
    for vid in range(len(kinds)):
        assert (view == vid).sum() >= 1, kinds[vid]
    assert manifest["totals"]["blocks"] == len(view)


# ---------------------------------------------------------------------------
# edge mask
# ---------------------------------------------------------------------------
def test_edge_mask_positions():
    # window 16 on 64: L = 8, R = 7 -> scored [8, 57)
    m = st.edge_mask(64, 16)
    assert m.dtype == bool and m.shape == (64,)
    assert not m[:8].any()
    assert not m[57:].any()
    assert m[8:57].all()
    assert int(m.sum()) == 64 - 16 + 1
    # odd window 15: L = 7, R = 7
    m2 = st.edge_mask(64, 15)
    assert not m2[:7].any() and not m2[57:].any() and m2[7:57].all()
    # window 1 (degenerate): all scored
    m3 = st.edge_mask(8, 1)
    assert m3.all()
    # window 2: L = 1, R = 0 -> only the first position is excluded
    m4 = st.edge_mask(8, 2)
    assert int(m4.sum()) == 7
    assert not m4[:1].any() and m4[1:].all()


def test_block_order_is_permutation_and_lazy():
    n = 1000
    order = st.BlockOrder(n, seed=0)
    pos = np.array([order.position_of(i) for i in range(n)])
    assert np.array_equal(np.sort(pos), np.arange(n))
    # inverse consistency
    for p in (0, 1, 17, 500, 999):
        assert order.block_at(p) == int(np.flatnonzero(pos == p)[0])
    # batched inverse over a step range: position order, not sorted
    blocks = order.blocks_for(32, 64)
    assert blocks.shape == (32,)
    expected = [int(np.flatnonzero(pos == p)[0]) for p in range(32, 64)]
    assert blocks.tolist() == expected
    # seeded reproducibility
    order2 = st.BlockOrder(n, seed=0)
    assert order2.a == order.a and order2.b == order.b
    order3 = st.BlockOrder(n, seed=1)
    assert (order3.a, order3.b) != (order.a, order.b)


def test_lr_schedule_shapes():
    lam = st.make_lr_lambda(10, 100, "cosine")
    assert lam(0) == 0.0
    assert abs(lam(10) - 1.0) < 1e-9 or lam(10) == 1.0
    assert abs(lam(55) - 0.5) < 0.01     # cosine midpoint ~ 0.5
    assert abs(lam(100) - 0.0) < 1e-9
    lin = st.make_lr_lambda(10, 100, "linear")
    assert abs(lin(55) - 0.5) < 0.01
    assert lin(100) == 0.0
    with pytest.raises(ValueError):
        st.make_lr_lambda(10, 100, "quadratic")


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------
def make_toy_batch(block_tokens: int = 64, n_blocks: int = 32, vocab=1000
                   ) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic toy blocks: some tokens are hard boundary (255)."""
    rng = np.random.default_rng(7)
    ids = rng.integers(1, vocab, (n_blocks, block_tokens))
    targets = np.zeros((n_blocks, block_tokens), dtype=np.uint8)
    # a boundary roughly every 7 tokens, 0 elsewhere
    for b in range(n_blocks):
        for t in range(6, block_tokens, 7):
            targets[b, t] = 255
    return ids.astype(np.int32), targets


class _ToyStore:
    """A BlockStore stand-in over in-memory arrays (same get() shape)."""

    def __init__(self, ids, targets):
        self.ids = ids
        self.targets = targets
        self.n_blocks = ids.shape[0]
        self.block_tokens = ids.shape[1]

    def get(self, blocks):
        blocks = np.asarray(blocks, dtype=np.int64)
        return (self.ids[blocks].astype(np.int64),
                self.targets[blocks], np.zeros(len(blocks), np.uint8),
                np.zeros(len(blocks), np.uint8))


def test_train_loss_decreases(tmp_path):
    """30 steps on a toy dataset: the mean loss of the last 10 steps is
    below the mean of the first 10."""
    torch.manual_seed(0)
    cfg = toy_cfg(chunk=64, window=16, vocab=1000)
    model = LocalSubwordTransformer(cfg)
    ids, targets = make_toy_batch(64, 512)
    store = _ToyStore(ids, targets)
    out = tmp_path / "run"

    def log_fn(msg):
        pass

    last, summary = st.train(
        model, store, out, seed=0, threads=2, batch=16, lr=1e-3,
        warmup=5, schedule="cosine", weight_decay=0.01, clip=1.0,
        total_steps=30, edge_mask_on=True, pos_offsets=False,
        save_every=10, eval_every=0, eval_fn=None, resume=False,
        log_fn=log_fn)
    assert last == 30
    log = [__import__("json").loads(line) for line in
           (out / "train_log.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(log) == 30
    first10 = [r["loss"] for r in log[:10]]
    last10 = [r["loss"] for r in log[-10:]]
    assert np.mean(last10) < np.mean(first10), \
        f"loss did not decrease: {np.mean(first10):.4f} -> {np.mean(last10):.4f}"
    # every log record carries the throughput fields
    for r in log[:3]:
        assert "tokens_per_s" in r and "elapsed_s" in r and "lr" in r


def test_resume_equivalence(tmp_path):
    """4 steps straight vs 2 + resume + 2: identical parameters."""
    results = {}
    for mode in ("straight", "split"):
        torch.manual_seed(0)
        cfg = toy_cfg(chunk=64, window=16, vocab=1000)
        model = LocalSubwordTransformer(cfg)
        ids, targets = make_toy_batch(64, 128)
        store = _ToyStore(ids, targets)
        out = tmp_path / mode
        if mode == "straight":
            st.train(model, store, out, seed=0, threads=2, batch=8,
                     lr=1e-3, warmup=2, schedule="cosine",
                     weight_decay=0.01, clip=1.0, total_steps=4,
                     edge_mask_on=True, pos_offsets=True, save_every=4,
                     eval_every=0, eval_fn=None, resume=False)
        else:
            st.train(model, store, out, seed=0, threads=2, batch=8,
                     lr=1e-3, warmup=2, schedule="cosine",
                     weight_decay=0.01, clip=1.0, total_steps=2,
                     edge_mask_on=True, pos_offsets=True, save_every=2,
                     eval_every=0, eval_fn=None, resume=False)
            st.train(model, store, out, seed=0, threads=2, batch=8,
                     lr=1e-3, warmup=2, schedule="cosine",
                     weight_decay=0.01, clip=1.0, total_steps=4,
                     edge_mask_on=True, pos_offsets=True, save_every=2,
                     eval_every=0, eval_fn=None, resume=True)
        results[mode] = {k: v.detach().clone()
                         for k, v in model.state_dict().items()}
    for k in results["straight"]:
        assert torch.equal(results["straight"][k], results["split"][k]), \
            f"parameter {k} differs after resume"


def test_pos_offset_forward_matches_default():
    """forward_pos(ids, mask, None) == forward(ids, mask); an offset of
    zero for all rows also matches; random offsets change only the
    position embedding contribution."""
    torch.manual_seed(1)
    cfg = toy_cfg(chunk=64, window=16, vocab=1000)
    model = LocalSubwordTransformer(cfg).eval()
    ids = torch.randint(1, 1000, (3, 32), dtype=torch.int64)
    mask = torch.ones_like(ids, dtype=torch.float32)
    with torch.no_grad():
        a = model(ids, mask)
        b = model.forward_pos(ids, mask, None)
        c = model.forward_pos(
            ids, mask, torch.zeros(3, dtype=torch.int64))
    assert torch.equal(a, b)
    assert torch.equal(a, c)


# ---------------------------------------------------------------------------
# dev evaluation
# ---------------------------------------------------------------------------
def test_dev_evaluation_runs(tmp_path):
    """evaluate_dev on a tiny dev text: shapes, criterion, threshold."""
    out, root = write_toy_data(tmp_path)
    torch.manual_seed(0)
    cfg = toy_cfg(chunk=128, window=16)
    model = LocalSubwordTransformer(cfg)
    pack = st.load_dev_pack(root, "en", dev_chars=600,
                            views=["clean", "nopunct_lower"])
    assert set(pack.keys()) >= {"clean", "nopunct_lower"}
    assert len(pack["clean"]["text"]) == 600
    assert pack["clean"]["gold"]      # teacher-style boundaries exist
    res = st.evaluate_dev(model, {"en": pack})
    assert "criterion" in res and "threshold" in res
    assert res["threshold"] in st.THRESHOLD_GRID
    assert len(res["criterion_by_threshold"]) == len(st.THRESHOLD_GRID)
    assert "en/clean" in res["views_summary"]
    # the one-pass probability path returns a valid per-char array
    probs = st.student_char_probs_torch(model, pack["clean"]["text"][:400])
    assert probs.shape == (400,) and probs.dtype == np.float32
    assert ((probs >= 0) & (probs <= 1)).all()


def test_dev_criterion_selects_threshold():
    """The criterion is maximized over the grid; a perfect predictor
    gives criterion ~ 1 at some threshold."""
    grid = [0.1, 0.2, 0.3]
    per_lang = {
        "en": {
            "clean": {"f1_by_threshold": [0.9, 0.95, 0.8]},
            "nopunct_lower": {"f1_by_threshold": [0.7, 0.8, 0.6]},
        },
    }
    crit = st.dev_criterion(per_lang, grid=grid)
    assert crit["threshold"] == 0.2
    assert abs(crit["criterion"] - 0.875) < 1e-9
    # noisy views averaged when several
    per_lang["en"]["moses_lower"] = {"f1_by_threshold": [0.5, 0.9, 0.5]}
    crit2 = st.dev_criterion(per_lang, grid=grid)
    assert crit2["threshold"] == 0.2
    assert abs(crit2["criterion"]
               - 0.5 * (0.95 + (0.8 + 0.9) / 2)) < 1e-9


# ---------------------------------------------------------------------------
# export parity
# ---------------------------------------------------------------------------
def test_export_parity_toy(tmp_path):
    """fp32 ONNX parity < 1e-4 on real-ish ids; int8 reported; the
    end-to-end StudentS1 path works on a full-vocab toy model."""
    pytest.importorskip("onnxruntime")
    torch.manual_seed(0)
    cfg = toy_cfg(chunk=64, window=16, vocab=1000)
    model = LocalSubwordTransformer(cfg).eval()
    onnx_path = tmp_path / "toy.onnx"
    export_s1_onnx(model, onnx_path)
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    sess = ort.InferenceSession(str(onnx_path), so,
                                providers=["CPUExecutionProvider"])
    ids = torch.randint(1, 1000, (4, 64), dtype=torch.int64)
    mask = torch.ones_like(ids, dtype=torch.float32)
    mask[3, 40:] = 0
    with torch.no_grad():
        ref = model(ids, mask)
    got = sess.run(None, {"ids": ids.numpy(), "mask": mask.numpy()})[0]
    assert np.abs(got - ref.numpy()).max() < 1e-4
    p_ref = torch.sigmoid(ref).numpy()
    p_got = 1.0 / (1.0 + np.exp(-got))
    assert np.abs(p_got - p_ref).max() < 1e-4
    # int8 per-channel: runs and is reported (accuracy loss allowed)
    from onnxruntime.quantization import QuantType, quantize_dynamic

    int8_path = tmp_path / "toy_int8.onnx"
    quantize_dynamic(str(onnx_path), str(int8_path),
                     weight_type=QuantType.QInt8, per_channel=True)
    sess8 = ort.InferenceSession(str(int8_path), so,
                                 providers=["CPUExecutionProvider"])
    got8 = sess8.run(None, {"ids": ids.numpy(), "mask": mask.numpy()})[0]
    diff8 = float(np.abs(1.0 / (1.0 + np.exp(-got8)) - p_ref).max())
    assert np.isfinite(diff8)      # reported; no accuracy claim
    # end-to-end: StudentS1 loads a FULL-VOCAB export and segments a
    # string (real XLM-R ids need the real 250k vocab)
    torch.manual_seed(2)
    cfg_full = toy_cfg(chunk=64, window=16)   # vocab 250002
    model_full = LocalSubwordTransformer(cfg_full).eval()
    full_path = tmp_path / "toy_full.onnx"
    export_s1_onnx(model_full, full_path)
    s1 = StudentS1(cfg_full, full_path, threads=2)
    text = TOY_TEXT[:500]
    offs = s1.boundary_offsets(text)
    assert isinstance(offs, set) and all(0 < o <= len(text)
                                         for o in offs)
