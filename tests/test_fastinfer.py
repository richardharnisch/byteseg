"""Correctness tests for the optimized SaT pipeline (microsplit.fastinfer).

Layers:

1. pure logic, no model: chunk_plan is the exact wtpsplit extract() replica
   (checked against microsplit.probes.chunk_plan); offsets_from_probs equals
   a LITERAL transcription of wtpsplit's assembly path
   (indices_to_sentences + split_on_input_newlines + segments_to_offsets)
   on synthetic probabilities over tricky texts - Latin, Cyrillic,
   Devanagari, Hangul, CRLF, leading/trailing whitespace, no-final-punct;
2. model equivalence (small prefixes, light): FastSat probabilities vs
   wtpsplit predict_proba within 1e-3, boundary sets identical, for
   sat-1l-sm and sat-3l-sm at strides 64 and 256; end-to-end offsets equal
   segments_to_offsets(text, sat.split(text));
3. batch invariance: batched predict equals per-text predict when all
   texts exceed the 510-token block (same block size).

Run (light job rules: 2 threads):
    OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -m pytest \
        tests/test_fastinfer.py -v
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "2")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np  # noqa: E402
import pytest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from microsplit.fastinfer import (  # noqa: E402
    FastSat, chunk_plan, newline_only_offsets, offsets_from_probs)
from microsplit.probes import chunk_plan as probe_chunk_plan  # noqa: E402
from microsplit.ud_text import segments_to_offsets  # noqa: E402
from wtpsplit.utils import indices_to_sentences  # noqa: E402

BENCH = ROOT / "results" / "speed" / "bench_texts"


def read_slice(key: str) -> str:
    p = BENCH / f"{key}.txt"
    if not p.is_file():
        pytest.skip(f"{p} not found")
    return p.read_text(encoding="utf-8")


def bnd(text: str, ch: str, k: int = 1) -> int:
    """Char index of the k-th occurrence of ch (computed, not counted)."""
    i = -1
    for _ in range(k):
        i = text.index(ch, i + 1)
    return i


# --------------------------------------------------------------------------
# reference assembly: literal wtpsplit _split path (no model)
# --------------------------------------------------------------------------
def wtpsplit_assemble(text: str, probs: np.ndarray, thr: float) -> set[int]:
    """Verbatim wtpsplit 2.2.2 SaT._split default path:
    indices_to_sentences + split_on_input_newlines + segments_to_offsets."""
    idx = np.where(np.asarray(probs) > thr)[0]
    sentences = indices_to_sentences(text, idx)
    # SaT._split: strip ONE trailing newline of non-final segments, then
    # split every segment on "\n" (wtpsplit/__init__.py:1326-1337)
    new_sentences = []
    for i, sentence in enumerate(sentences):
        if i < len(sentences) - 1 and sentence.endswith("\n"):
            sentence = sentence[:-1]
        new_sentences.extend(sentence.split("\n"))
    return segments_to_offsets(text, new_sentences)


# --------------------------------------------------------------- chunk plan --
@pytest.mark.parametrize("n", [0, 1, 100, 509, 510, 511, 512, 1024, 5000])
@pytest.mark.parametrize("stride", [64, 256, 512])
def test_chunk_plan_matches_probes(n, stride):
    mine, block = chunk_plan(n, 512, stride)
    ref, ref_block = probe_chunk_plan(n, 512, stride)
    assert mine == ref
    assert block == ref_block


def test_chunk_plan_tiles_and_glues():
    # 5000 tokens, stride 256: full chunks of 510, last glued to the end
    plan, block = chunk_plan(5000, 512, 256)
    assert block == 510
    assert plan[0] == (0, 510)
    assert plan[-1] == (4490, 5000)
    covered = np.zeros(5000, dtype=bool)
    for s, e in plan:
        covered[s:e] = True
    assert covered.all()               # no token left uncovered
    # every chunk start sits on the stride grid except the glued tail
    for (s, _e), j in zip(plan[:-1], range(0, 5000, 256)):
        assert s == j


def test_chunk_plan_stride_wider_than_block_leaves_gaps():
    """stride 512 > block 510: interior token gaps get no chunk - the
    documented wtpsplit artifact (NaN there, 0 in our pipeline)."""
    plan, block = chunk_plan(3000, 512, 512)
    assert block == 510
    assert (0, 510) in plan and (2490, 3000) in plan
    covered = np.zeros(3000, dtype=bool)
    for s, e in plan:
        covered[s:e] = True
    assert not covered.all()      # the 2-token gaps exist


# --------------------------------------------------- offsets_from_probs ----
LATIN = "Hello world. This is a test. And more!"
CYR = "Привет мир. Как дела? Хорошо.\n\nЕщё текст."
DEV = "यह एक वाक्य है। दूसरा वाक्य।\n\nतीसरा।"
HAN = "첫 번째 문장입니다. 두 번째 문장이네요.\n\n세 번째."

CASES = [
    ("latin", LATIN, [bnd(LATIN, ".", 1), bnd(LATIN, ".", 2)]),
    ("multi_nl", "One. Two.\n\nThree four.\nFive six.\n\n",
     [bnd("One. Two.\n\nThree four.\nFive six.\n\n", ".")]),
    ("no_boundary", "no punctuation here at all\njust text", []),
    ("cyrillic", CYR, [bnd(CYR, ".", 1), bnd(CYR, "?"), bnd(CYR, ".", 2)]),
    ("devanagari", DEV, [bnd(DEV, "।", 1), bnd(DEV, "।", 2)]),
    ("hangul", HAN, [bnd(HAN, ".", 1), bnd(HAN, ".", 2)]),
    ("ws_start", "\n\n  Lead. Then more. End.", [7, 18]),
    ("no_final_punct", "First. Second no punct", [5]),
    ("ws_tail", "Content.\n\n   ", [7]),
    ("crlf", "Line one.\r\nLine two.\r\n\r\nNext.", [8]),
    ("newline_first", "\nabc def\n", []),
    ("only_ws", "   \n\n  ", []),
]


@pytest.mark.parametrize("name,text,boundaries", CASES)
def test_offsets_match_wtpsplit_assembly(name, text, boundaries):
    probs = np.zeros(len(text), dtype=np.float32)
    for b in boundaries:
        probs[b] = 0.9
    mine = offsets_from_probs(text, probs, 0.25)
    ref = wtpsplit_assemble(text, probs, 0.25)
    assert mine == ref, (name, sorted(mine - ref), sorted(ref - mine))


def test_offsets_random_probs_stress():
    """Random probability patterns over nasty texts; exact set equality."""
    rng = np.random.default_rng(0)
    texts = [c[1] for c in CASES if c[0] not in ("only_ws",)]
    texts += [read_slice(k)[:2500] for k in
              ("English-EWT__clean", "Korean-Kaist__clean",
               "Hindi-HDTB__clean")]
    for text in texts:
        probs = rng.random(len(text)).astype(np.float32) * 0.3
        hot = rng.integers(0, len(text), size=min(5, len(text)))
        for h in hot:
            if not text[int(h)].isspace():
                probs[int(h)] = 0.9
        mine = offsets_from_probs(text, probs, 0.25)
        ref = wtpsplit_assemble(text, probs, 0.25)
        assert mine == ref, (sorted(mine ^ ref)[:10])


def test_newline_only_offsets_is_paragraph_ends():
    text = "Some text here.\n\nMore text that goes on.\n\n\nTail."
    mine = newline_only_offsets(text)
    # paragraph ends: after "here." (15), after "on." (40), final "Tail." (48)
    assert mine == {15, 40, 48}


# ------------------------------------------------------- model equivalence --
@pytest.fixture(scope="module")
def wtp_models():
    import onnxruntime as ort
    from wtpsplit import SaT

    out = {}
    so = ort.SessionOptions()
    so.intra_op_num_threads = 2      # light-job rule
    so.inter_op_num_threads = 1
    # no BFC arena: the suite runs under an 8 GiB address-space cap
    # (prlimit), and the arena's power-of-two chunk growth retains
    # ~2 GB per session after a batch-32 forward (the 400 MB fp32
    # attention buffer is 32*12*512*512).  Allocation strategy only -
    # numerics are identical with the arena off.
    so.enable_cpu_mem_arena = False
    for name in ("sat-1l-sm", "sat-3l-sm"):
        sat = SaT(name, ort_providers=["CPUExecutionProvider"],
                  ort_kwargs={"sess_options": so})
        sat.model.ort_session  # force session load
        out[name] = sat
    return out


@pytest.fixture(scope="module")
def fast_models():
    out = {}
    for name in ("sat-1l-sm", "sat-3l-sm"):
        # arena=False: same reason as in wtp_models (address-space cap)
        out[name] = FastSat(name, threads=2, onnx_batch=32, arena=False)
    return out


PREFIX = 6000
TEXTS = ["English-EWT__clean", "Korean-Kaist__nopunct_all_lower",
         "Hindi-HDTB__clean"]


@pytest.mark.parametrize("model", ["sat-1l-sm", "sat-3l-sm"])
@pytest.mark.parametrize("stride", [64, 256])
@pytest.mark.parametrize("key", TEXTS)
def test_probabilities_match_wtpsplit(wtp_models, fast_models, model,
                                      stride, key):
    text = read_slice(key)[:PREFIX]
    ref = np.asarray(wtp_models[model].predict_proba(
        text, stride=stride, block_size=512, batch_size=32))
    mine = fast_models[model].predict_proba(text, stride=stride)
    assert mine.shape == ref.shape
    finite = np.isfinite(ref)
    diff = np.abs(mine[finite] - ref[finite])
    assert diff.max() < 1e-3, diff.max()
    # wtpsplit NaN (stride > block gaps) -> both produce no boundary there
    nan_pos = np.flatnonzero(~finite)
    if nan_pos.size:
        assert (mine[nan_pos] <= 0.25).all()


@pytest.mark.parametrize("model", ["sat-1l-sm", "sat-3l-sm"])
@pytest.mark.parametrize("stride", [64, 256])
def test_boundary_sets_equal_split(wtp_models, fast_models, model, stride):
    for key in TEXTS:
        text = read_slice(key)[:PREFIX]
        sat = wtp_models[model]
        segs = list(sat.split(text, stride=stride, block_size=512,
                              batch_size=32))
        ref = segments_to_offsets(text, segs)
        mine = fast_models[model].boundary_offsets(text, stride=stride)
        assert mine == ref, (key, sorted(mine - ref)[:5],
                            sorted(ref - mine)[:5])


def test_short_text_block_reduction(wtp_models, fast_models):
    """A text with < 510 tokens must use block = n_tokens (wtpsplit rule)."""
    text = read_slice("English-EWT__clean")[:1200]   # ~300 tokens
    ref = np.asarray(wtp_models["sat-1l-sm"].predict_proba(
        text, stride=64, block_size=512, batch_size=32))
    mine = fast_models["sat-1l-sm"].predict_proba(text, stride=64)
    assert np.abs(mine - ref).max() < 1e-3
    assert fast_models["sat-1l-sm"].boundary_offsets(
        text, stride=64) == segments_to_offsets(
        text, list(wtp_models["sat-1l-sm"].split(
            text, stride=64, block_size=512, batch_size=32)))


def test_batch_equals_single(fast_models):
    """Batched predict == per-text predict when all texts exceed the block:
    the chunk grids and the shared block size are then identical."""
    texts = [read_slice(k)[:PREFIX] for k in TEXTS]
    fs = fast_models["sat-1l-sm"]
    batched = fs.predict_proba(texts, stride=256)
    for t, b in zip(texts, batched):
        single = fs.predict_proba(t, stride=256)
        assert np.abs(b - single).max() < 1e-4


def test_empty_and_whitespace_texts(fast_models):
    fs = fast_models["sat-1l-sm"]
    assert fs.predict_proba("").shape == (0,)
    assert fs.boundary_offsets("") == set()
    assert fs.boundary_offsets("   \n\n ") == set()
