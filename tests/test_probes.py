"""Unit tests for the probe ladder (src/microsplit/probes.py).

Covers, as requested:
- readout index correctness on multi-byte scripts (Cyrillic, Devanagari,
  Hangul), including equivalence with wtpsplit's own token->char mapping
  (wtpsplit/utils/__init__.py:445 token_to_char_probs);
- block/stride averaging equals single-pass hidden states for texts shorter
  than one block (and chunk-plan replication of wtpsplit extract);
- feature cache round trip.

The chunked forward uses a deterministic stub (no torch), so these tests run
without the models.  Texts marked ``data`` use data/v219 when present (skip
otherwise); the rapira of the chunk plan against wtpsplit is tested against
a reference loop transcribed from wtpsplit/extract.py.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from microsplit import probes  # noqa: E402
from microsplit.triggers import (  # noqa: E402
    candidate_positions, paragraph_end_offsets)

DATA = Path(__file__).resolve().parents[1] / "data" / "v219"

MULTIBYTE_TEXTS = {
    "cyrillic": (
        "Привет мир. Как дела сегодня? Второе предложение тут!\n\n"
        "Новый абзац: продолжаем разговор… Хорошо? Да."),
    "devanagari": (
        "मौसम अच्छा है। मैं घर जा रहा हूँ। यह एक परीक्षण है।\n\n"
        "दूसरा अनुच्छेद शुरू होता है। ठीक है।"),
    "hangul": (
        "안녕하세요. 반갑습니다. 오늘 날씨가 좋습니다!\n\n"
        "두번째 문단입니다. 이것은 시험입니다. 끝났습니다. "
        "서울에서 살고 있습니다. 다음 주에 여행을 갑니다. "
        "지금은 여덟시입니다. 공부를 열심히 합시다. 감사합니다."),
}


# ---------------------------------------------------------------- tokenizer
@pytest.mark.parametrize("name", list(MULTIBYTE_TEXTS))
def test_tokenize_offsets_are_char_spans_multibyte(name):
    """XLM-R fast tokenizer offsets must be CHARACTER (not byte) offsets on
    multi-byte scripts; spans must be ordered, disjoint, positive-length."""
    text = MULTIBYTE_TEXTS[name]
    ids, starts, ends = probes.tokenize_text(text)
    assert len(ids) == len(starts) == len(ends)
    assert (ends > starts).all()
    assert (starts[1:] >= ends[:-1]).all()  # ordered + disjoint (gaps ok)
    for s, e in zip(starts, ends):
        assert 0 <= s < e <= len(text)
        assert text[s:e].strip()  # spans cover real characters


# ---------------------------------------------------------------- readout
def brute_readout(p, starts, ends):
    """Reference implementation: covering token = span with start <= p-1 < end,
    first match wins (spans are disjoint); exact iff end == p."""
    c = p - 1
    for i in range(len(starts)):
        if starts[i] <= c < ends[i]:
            return i, (ends[i] == p)
    return None, None


@pytest.mark.parametrize("name", list(MULTIBYTE_TEXTS))
def test_readout_matches_brute_force_multibyte(name):
    text = MULTIBYTE_TEXTS[name]
    ids, starts, ends = probes.tokenize_text(text)
    para = paragraph_end_offsets(text)
    cand = [p for p in candidate_positions(text) if p not in para]
    assert len(cand) >= 12
    tok, cat = probes.readout_indices(cand, starts, ends)
    n_exact = 0
    for k, p in enumerate(cand):
        ref_idx, ref_exact = brute_readout(p, starts, ends)
        assert ref_idx is not None, (name, p, "char p-1 in no token span")
        assert tok[k] == ref_idx, (name, p, tok[k], ref_idx)
        if ref_exact:
            n_exact += 1
            assert cat[k] == probes.CAT_EXACT, (name, p)
        else:
            assert cat[k] == probes.CAT_NONEXACT, (name, p)
    # whitespace-separated scripts: nearly every candidate is exact
    assert n_exact >= 0.9 * len(cand), (name, n_exact, len(cand))
    stats = probes.category_counts(cat)
    assert stats["gap_prev"] == 0 and stats["gap_first"] == 0
    assert stats["exact"] + stats["nonexact_covered"] == len(cand)


@pytest.mark.parametrize("name", list(MULTIBYTE_TEXTS))
def test_readout_agrees_with_wtpsplit_char_mapping(name):
    """For exact candidates, wtpsplit's token_to_char_probs writes the token's
    logit at char p-1 - the same token the probe reads (one-hot check)."""
    from wtpsplit.utils import token_to_char_probs

    text = MULTIBYTE_TEXTS[name]
    ids, starts, ends = probes.tokenize_text(text)
    special = [probes.get_tokenizer().cls_token,
               probes.get_tokenizer().sep_token,
               probes.get_tokenizer().pad_token]
    para = paragraph_end_offsets(text)
    cand = [p for p in candidate_positions(text) if p not in para]
    tok, cat = probes.readout_indices(cand, starts, ends)
    n_tok = len(ids)
    # one-hot logits: token i emits value i+1 at its row
    logits = (np.arange(n_tok, dtype=np.float32) + 1)[:, None]
    tokens = ["<tok%d>" % i for i in range(n_tok)]  # none are special tokens
    char_probs = token_to_char_probs(
        text, tokens, logits, special,
        [(int(s), int(e)) for s, e in zip(starts, ends)])
    checked = 0
    for k, p in enumerate(cand):
        if cat[k] == probes.CAT_EXACT:
            assert char_probs[p - 1, 0] == tok[k] + 1, (name, p)
            checked += 1
    assert checked >= 0.9 * len(cand), (name, checked, len(cand))


def test_readout_synthetic_nonexact_and_gap():
    """Synthetic spans: non-exact covering and gap fallbacks behave as
    documented (categories CAT_NONEXACT / CAT_GAP_PREV / CAT_GAP_FIRST)."""
    starts = np.array([0, 3, 5])
    ends = np.array([2, 5, 11])
    # p=4: c=3 covered by span 1 (3..5) but end(5) != 4 -> nonexact
    # p=1: c=0 exact (end 2 == ... no: end=2 != 1 -> covered by span 0, exact
    #      iff end == p: 2 != 1 -> CAT_NONEXACT)
    # p=2: c=1 exact (end 2 == 2)
    # p=13: c=12 beyond last span -> gap_prev (span 2 starts at 5 <= 12)
    # p=6: c=5 exact (end 11? no, c=5 covered by span 2 start 5 <= 5 < 11:
    #      end 11 != 6 -> nonexact)
    tok, cat = probes.readout_indices([1, 2, 4, 6, 13], starts, ends)
    # p=2 -> token 0? c=1: spans: span0 (0,2) covers 1, exact (end==2==p) -> tok0
    assert tok[1] == 0 and cat[1] == probes.CAT_EXACT
    # p=4 -> c=3 in span1 (3,5): end 5 != 4 -> nonexact, tok 1
    assert tok[2] == 1 and cat[2] == probes.CAT_NONEXACT
    # p=6 -> c=5 in span2 (5,11): end 11 != 6 -> nonexact, tok 2
    assert tok[3] == 2 and cat[3] == probes.CAT_NONEXACT
    # p=13 -> c=12 in no span (ends at 11) -> gap_prev, tok 2
    assert tok[4] == 2 and cat[4] == probes.CAT_GAP_PREV
    # p=1 -> c=0 covered by span0 (0,2), end 2 != 1 -> nonexact
    assert tok[0] == 0 and cat[0] == probes.CAT_NONEXACT
    # gap_first: candidate before every span
    tok2, cat2 = probes.readout_indices([1], np.array([2]), np.array([3]))
    assert tok2[0] == 0 and cat2[0] == probes.CAT_GAP_FIRST


def test_readout_empty():
    tok, cat = probes.readout_indices([], np.zeros(0), np.zeros(0))
    assert tok.size == 0 and cat.size == 0


# ---------------------------------------------------------------- chunking
def test_protocol_v2_stride_256_block_512():
    """Protocol v2 (orchestrator decision 2026-11-25): all probe encoders
    run at block 512 / stride 256 (2x chunk redundancy)."""
    assert probes.BLOCK_SIZE == 512
    assert probes.STRIDE == 256


def test_chunk_plan_stride256_hand_case():
    """Hand-derived chunk plan at the probe stride: n=1000 tokens.
    j=0: (0,510); j=256: end=766 < 1000 -> (256,766); j=512: end=1022 >=
    1000 -> final chunk (490, 1000) and stop."""
    plan, block = probes.chunk_plan(1000, probes.BLOCK_SIZE, probes.STRIDE)
    assert block == 510
    assert plan == [(0, 510), (256, 766), (490, 1000)]


@pytest.mark.parametrize("n", [1, 200, 510, 511, 512, 765, 766, 900, 1000,
                               4000, 20000])
def test_chunk_plan_stride256_covers_every_token(n):
    plan, block = probes.chunk_plan(n, probes.BLOCK_SIZE, probes.STRIDE)
    cover = np.zeros(n, dtype=bool)
    for s, e in plan:
        cover[s:e] = True
    assert cover.all(), n
    # stride walk means consecutive chunk starts differ by 256 (except the
    # final chunk, which is slid back to end at n)
    starts = [s for s, _ in plan]
    assert all(b - a == probes.STRIDE for a, b in zip(starts, starts[1:-1]))


def wtpsplit_chunk_reference(n_tokens, block_size, stride):
    """Reference chunk loop transcribed from wtpsplit/extract.py:250-312
    (single text; block_size already min(max_block_size, n_tokens))."""
    block = min(block_size, n_tokens)
    if block > 510:
        block = 510
    chunks = []
    done = False
    j = 0
    while j < n_tokens and not done:
        start, end = j, j + block
        if end >= n_tokens:
            end = n_tokens
            start = max(end - block, 0)
            done = True
        chunks.append((start, end))
        j += stride
    return chunks, block


def test_chunk_plan_matches_wtpsplit_reference():
    for n in [1, 2, 63, 64, 65, 128, 300, 510, 511, 512, 574, 575, 600,
              1024, 4000]:
        plan, block = probes.chunk_plan(n, probes.BLOCK_SIZE, probes.STRIDE)
        ref, ref_block = wtpsplit_chunk_reference(n, probes.BLOCK_SIZE,
                                                  probes.STRIDE)
        assert plan == ref, (n, plan, ref)
        assert block == ref_block, (n, block, ref_block)
        # every token covered
        cover = np.zeros(n, dtype=bool)
        for s, e in plan:
            cover[s:e] = True
        assert cover.all(), n


def test_chunked_hidden_single_block_equals_single_pass():
    """block/stride averaging == single-pass hidden states for a text shorter
    than one block: with n_tokens <= block there is exactly one chunk, so the
    averaged states equal the model's positions 1..n (CLS/SEP stripped)."""
    n, H = 200, 768
    ids = (1000 + np.arange(n, dtype=np.int64)).tolist()

    seen = {}

    def forward(chunk_ids, chunk_att):
        # record the single call's full tensor (shape [1, block+2, H])
        hidden = np.repeat(
            (chunk_ids.astype(np.float32) / 7.0)[:, :, None], H, axis=2)
        seen["shape"] = chunk_ids.shape
        seen["ids"] = chunk_ids.copy()
        return hidden

    hidden, n_chunks = probes.chunked_hidden(forward, ids)
    assert n_chunks == 1
    assert hidden.shape == (n, H)
    expected = np.repeat(
        (np.asarray(ids, dtype=np.float32) / 7.0)[:, None], H, axis=1)
    assert np.allclose(hidden, expected)
    inp = seen["ids"]
    assert inp.shape[1] == n + 2  # CLS + n tokens + SEP
    assert inp[0, 0] == probes.get_tokenizer().cls_token_id
    assert (inp[0, 1:1 + n] == ids).all()
    assert inp[0, 1 + n] == probes.get_tokenizer().sep_token_id


def test_chunked_hidden_overlap_averaging():
    """Multi-chunk averaging with a token-id stub: every token must receive
    exactly its own value after averaging regardless of overlap count."""
    for n in [600, 1024]:
        ids = (1000 + np.arange(n, dtype=np.int64)).tolist()

        def forward(chunk_ids, chunk_att):
            return chunk_ids[:, :, None].astype(np.float32) / 7.0

        hidden, n_chunks = probes.chunked_hidden(
            forward, ids, block_size=probes.BLOCK_SIZE, stride=probes.STRIDE,
            batch_size=3)
        assert n_chunks > 1
        expected = np.asarray(ids, dtype=np.float32)[:, None] / 7.0
        assert np.allclose(hidden, np.repeat(expected, 768, axis=1))


def test_chunked_hidden_small_block_averaging_math():
    """With a tiny block and stride, verify counts and weighting by hand:
    token 0 is covered by chunks [0, 8); token 8 by [1, 9), [2, 10)...
    Using a PSEUDO-position-dependent stub: value = token id, so averaged
    value == token id only if every covering chunk positions the token
    identically (strip indices 1:-1 correctness)."""
    n = 20
    ids = (500 + np.arange(n, dtype=np.int64)).tolist()

    def forward(chunk_ids, chunk_att):
        return np.repeat(
            (chunk_ids.astype(np.float32) / 11.0)[:, :, None], 4, axis=2)

    hidden, n_chunks = probes.chunked_hidden(
        forward, ids, block_size=8, stride=2, batch_size=3)
    plan, block = probes.chunk_plan(n, 8, 2)
    assert block == 8 and len(plan) == n_chunks
    counts = np.zeros(n)
    for s, e in plan:
        counts[s:e] += 1
    # hand-derived: token 0 only in chunk (0,8); token 8 in chunks
    # (2,10),(4,12),(6,14),(8,16) -> 4; token 19 in (12,20) only
    assert counts[0] == 1 and counts[8] == 4 and counts[19] == 1
    expected = np.asarray(ids)[:, None] / 11.0
    assert np.allclose(hidden, expected)


# ---------------------------------------------------------------- cache
def test_features_cache_round_trip(tmp_path):
    rng = np.random.default_rng(0)
    cand = np.sort(rng.integers(1, 9000, size=40)).astype(np.int64)
    X = rng.normal(size=(40, 768)).astype(np.float16)
    y = rng.integers(0, 2, size=40).astype(np.int8)
    meta = {"encoder": "stub", "treebank": "T", "split": "test",
            "variant": "clean", "chars": 9123, }
    path = tmp_path / "features" / "stub" / "T__test__clean.npz"
    probes.save_features(path, cand, X, y, meta)
    assert path.exists()
    # no leftover tmp file after replace
    assert not list(path.parent.glob("*.tmp.npz"))
    cand2, X2, y2, meta2 = probes.load_features(path)
    assert np.array_equal(cand, cand2)
    assert X2.dtype == np.float16 and np.array_equal(X, X2)
    assert np.array_equal(y, y2)
    assert meta2 == meta


def test_cache_round_trip_via_extract(tmp_path, monkeypatch):
    """feature_pass + save/load: the cached features equal a recomputation on
    a small text (stub encoder), and meta carries the readout stats."""
    text = MULTIBYTE_TEXTS["cyrillic"]
    para = paragraph_end_offsets(text)
    cand = [p for p in candidate_positions(text) if p not in para]
    calls = []

    def forward(chunk_ids, chunk_att):
        calls.append(chunk_ids.shape[0])
        base = np.zeros((chunk_ids.shape[0], chunk_ids.shape[1], 768),
                        dtype=np.float32)
        for b in range(chunk_ids.shape[0]):
            for l in range(chunk_ids.shape[1]):
                base[b, l] = np.sin(chunk_ids[b, l] / 100.0)
        return base

    out = probes.feature_pass(forward, text, cand)
    X, stats, tok, cat, (starts, ends) = out
    assert X.shape == (len(cand), 768)
    assert stats["candidates"] == len(cand)
    assert stats["exact"] >= 1

    y = (np.arange(len(cand)) % 5 == 0).astype(np.int8)
    path = tmp_path / "c.npz"
    probes.save_features(path, cand, X, y, stats)
    cand2, X2, y2, stats2 = probes.load_features(path)
    assert np.array_equal(cand2, cand)
    assert np.allclose(X.astype(np.float16), X2)
    assert stats2["candidates"] == len(cand)
    # token positions read out and recomputed hidden states consistent:
    X3, stats3, *_ = probes.feature_pass(forward, text, cand)
    assert np.allclose(X3.astype(np.float16), X2)


# ---------------------------------------------------------------- other
def test_candidate_positions_subset_removes_para():
    text = "Alpha beta. Gamma.\n\nDelta. New para here."
    para = paragraph_end_offsets(text)
    cand = probes.candidate_positions_subset(text, para)
    assert all(p not in para for p in cand)
    assert candidate_positions(text)  # nonempty superset
    assert set(cand) < set(candidate_positions(text))


def test_threshold_predictions_and_counts():
    from microsplit import metrics2

    cand = [2, 5, 8]
    probs = [0.9, 0.2, 0.5]
    para = {5}
    pred = probes.threshold_predictions(cand, probs, 0.5, para)
    assert pred == {2, 5, 8}  # 0.9>=0.5, 0.5>=0.5, para added
    units = [[0, 4], [4, 9]]
    counts = probes.per_set_counts(pred, {2, 8}, para, units, metrics2)
    assert counts["nonpara"]["f1"] == 1.0  # pred-para={2,8} == gold-para
    # standard: pred {2,5,8} vs gold {2,8} -> tp 2, fp 1 (the para), fn 0
    assert abs(counts["standard"]["f1"] - 0.8) < 1e-12


def test_compute_cut_pilot_rule():
    text = "x" * 90
    gold = {20, 40, 60, 80}
    cut, mode, kept = probes.compute_cut(text, gold, {40, 80}, 50)
    # paragraph end 40 lies in [25, 50] -> paragraph_end
    assert mode == "paragraph_end" and cut == 40 and kept == 40
    cut, mode, kept = probes.compute_cut(text, gold, {80}, 50)
    # no paragraph end in [25, 50] -> largest sentence end <= 50 = 40
    assert mode == "sentence_end" and cut == 40
    cut, mode, kept = probes.compute_cut(text, gold, {40}, 90)
    assert cut is None and mode == "none_kept_full" and kept == 90


def test_stable_seed_deterministic():
    a = probes.stable_seed("x", 1, "y")
    b = probes.stable_seed("x", 1, "y")
    c = probes.stable_seed("x", 2, "y")
    assert a == b and a != c


def test_downselect_caps_and_determinism():
    rng = np.random.default_rng(7)
    y = (rng.random(30000) < 0.1).astype(np.int8)
    idx, info = probes.downselect(y, seed=5, want_cand=1000, want_pos=50)
    assert len(idx) == 1000
    assert y[idx].sum() == min(50, info["positives_available"])
    idx2, _ = probes.downselect(y, seed=5, want_cand=1000, want_pos=50)
    assert np.array_equal(idx, idx2)
    # fewer negatives than needed -> keep all
    y_small = np.zeros(30, dtype=np.int8)
    y_small[:3] = 1
    idx3, info3 = probes.downselect(y_small, seed=1, want_cand=100,
                                    want_pos=5)
    assert len(idx3) == 30 and info3["positives_selected"] == 3


# ------------------------------------------------------- data-based (v219)
@pytest.mark.parametrize("tb,variant", [
    ("Russian-SynTagRus", "clean"),
    ("Hindi-HDTB", "clean"),
    ("Korean-Kaist", "nopunct_all_lower"),
    ("English-EWT", "nopunct_all_lower"),
])
def test_readout_on_v219_text(tb, variant):
    """On real UD v219 texts (first 30k chars): readout == brute force on all
    candidates, gaps absent; category stats returned for reporting."""
    d = DATA / tb / "test" / variant
    if not d.is_dir():
        pytest.skip("data/v219 not present")
    text = (d / "text.txt").read_text(encoding="utf-8")[:30_000]
    ids, starts, ends = probes.tokenize_text(text)
    cand = probes.candidate_positions_subset(
        text, paragraph_end_offsets(text))
    tok, cat = probes.readout_indices(cand, starts, ends)
    stats = probes.category_counts(cat)
    assert stats["gap_prev"] + stats["gap_first"] == 0, stats
    for k, p in enumerate(cand):
        ref_idx, ref_exact = brute_readout(p, starts, ends)
        assert ref_idx is not None, (tb, variant, p)
        assert tok[k] == ref_idx, (tb, variant, p)
        assert int(cat[k] == probes.CAT_EXACT) == int(ref_exact)


def test_head_save_load_matches_sklearn(tmp_path):
    """save_head/load_head round trip: the _Head replica reproduces the
    sklearn pipeline's predict_proba to float32 precision."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 16)).astype(np.float32)
    y = (X[:, 0] + 0.5 * X[:, 3] + rng.normal(scale=0.1, size=400) > 0
         ).astype(np.int8)
    head = probes.fit_logistic(X, y, C=0.5, max_iter=200)
    path = tmp_path / "head.npz"
    probes.save_head(path, head, {"C": 0.5, "threshold": 0.5})
    loaded, meta = probes.load_head(path)
    assert meta["C"] == 0.5
    p_sk = head.predict_proba(X)[:, 1]
    p_ld = loaded.predict_proba(X)[:, 1]
    assert p_ld.shape == p_sk.shape == (400,)
    assert np.max(np.abs(p_sk - p_ld)) < 1e-5
    # probe_scores path (used by eval) is 1-d
    s = probes.probe_scores(loaded, X)
    assert s.shape == (400,) and np.array_equal(s, p_ld)
    # no leftover tmp artifact
    assert not list(path.parent.glob("*.tmp.npz"))


def test_average_precision():
    y = np.asarray([0, 0, 1, 0, 1], dtype=np.int8)
    p = np.asarray([0.1, 0.4, 0.35, 0.8, 0.9])
    from microsplit import probes as _p

    ap = _p.average_precision(y, p)
    assert 0.0 < ap <= 1.0
    ap2 = _p.average_precision(y, 1 - p)  # anti-correlated
    assert ap2 < ap
