"""Correctness tests for the masked-context model (src/microsplit/masked.py).

(a) masking is exact: bytes outside [t-L, t+R) cannot influence the candidate
    logit (even when they sit inside the receptive field), while flips at the
    extreme visible positions t-L and t+R-1 do change it - including R = 0 and
    L = 1024 (the receptive-field boundary);
(b) the stratified reweighted evaluation is unbiased vs exhaustive;
(c) checkpoints store arch + RF and refuse mismatches (same logic as
    src/microsplit/model.py).

Run:
    .venv/bin/python -m pytest tests/test_masked.py -v
"""
from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# applied per test by tests/conftest.py (a module-level set_num_threads
# is dead in a suite run: collection imports every module first)
TORCH_THREADS = 4

from microsplit.datax import char_start_bytes  # noqa: E402
from microsplit.masked import (DEFAULT_DILATIONS, MaskedScorer,  # noqa: E402
                               MaskedPool, eval_point, grid_points,
                               make_lr_draw, prepare_text,
                               stratified_select)
from microsplit.model import ByteFC  # noqa: E402
from microsplit.triggers import paragraph_end_offsets  # noqa: E402

EWT_TRAIN = ROOT / "data/built/English-EWT/train/text.txt"
GSD_DEV = ROOT / "data/built/German-GSD/dev/text.txt"


def _text(p: Path) -> str:
    if not p.is_file():
        pytest.skip(f"{p} missing")
    return p.read_text(encoding="utf-8")


def _real_scorer(seed: int = 5) -> MaskedScorer:
    torch.manual_seed(seed)
    model = ByteFC(dim=16, width=48, dilations=DEFAULT_DILATIONS)  # rf 2049
    return MaskedScorer(model, l_max=1024, r_max=256)


def _tiny_scorer(seed: int = 3) -> MaskedScorer:
    """Fast architecture for statistical tests (rf 61)."""
    torch.manual_seed(seed)
    model = ByteFC(dim=8, width=8, dilations=(1, 2, 4, 8, 16))
    return MaskedScorer(model, l_max=16, r_max=4)


def _cand_mid(cd=None, text: str = None) -> tuple:
    """(cd, index in cand) of a candidate near the middle of the text."""
    if cd is None:
        cd = prepare_text("slice", text, set())
    # a candidate with >= 1200 bytes of real context on both sides
    for i in range(len(cd.cand) // 2, len(cd.cand)):
        if 1200 < cd.bb[i] < len(cd.enc) - 1200:
            return cd, i
    pytest.skip("no candidate with full context in slice")


# ---------------------------------------------------------------- layout --

def test_buffer_layout_and_readout_index():
    scorer = _real_scorer()
    assert scorer.half == 1024 and scorer.receptive_field == 2049
    assert scorer.q == scorer.half == 1024
    assert scorer.buf == 2 * scorer.half + 1 == 2049
    text = _text(EWT_TRAIN)[:40_000]
    cd = prepare_text("slice", text, set())
    cd, i = _cand_mid(cd=cd)
    bb = int(cd.bb[i])
    enc = cd.enc
    for (L, R) in [(L, 0) for L in (16, 1024)] + [(256, 16), (1024, 256)]:
        w = scorer.build_windows(enc, np.array([bb]), L, R)[0]
        # visible bytes are exactly [t-L, t+R) and nothing else
        assert np.array_equal(w[scorer.q - L: scorer.q],
                              enc[bb - L: bb])
        if R:
            assert np.array_equal(w[scorer.q: scorer.q + R], enc[bb: bb + R])
        else:
            assert w[scorer.q] == 0, "R=0 must mask the byte AT the candidate"
        assert (w[: scorer.q - L] == 0).all() and (w[scorer.q + R:] == 0).all()
    # R = 0 window contains exactly the L bytes before t
    w = scorer.build_windows(enc, np.array([bb]), 64, 0)[0]
    assert np.array_equal(w[scorer.q - 64: scorer.q], enc[bb - 64: bb])


# ------------------------------------------------------- (a) masking exact --

@pytest.mark.parametrize("L, R", [(16, 0), (64, 4), (256, 16),
                                  (16, 256), (1024, 0), (1024, 256)])
def test_masking_is_exact(L, R):
    """Outside-window flips (incl. inside the RF) change nothing at all;
    flips at the extreme visible positions t-L / t+R-1 do change the logit."""
    scorer = _real_scorer()
    text = _text(EWT_TRAIN)[:40_000]
    cd, i = _cand_mid(text=text)
    bb = int(cd.bb[i])
    enc = cd.enc
    base = scorer.build_windows(enc, np.array([bb]), L, R)

    # positions to flip: outside the window [t-L, t+R); for R=0 the byte AT
    # t itself; plus one inside the RF but outside the window on each side
    outside = [bb + R, bb + min(R + 300, 1023), bb - L - 1,
               max(bb - 1024, 0)]
    outside = sorted({p for p in outside
                      if 0 <= p < len(enc) and not (bb - L <= p < bb + R)})
    inside = [bb - L] + ([bb + R - 1] if R else [bb - 1])
    if L >= 32:  # a byte well inside the window (not at the RF edge)
        inside.append(bb - L + 16)

    wins, tags = [], []
    for p in outside:
        enc2 = enc.copy()
        enc2[p] = np.uint8((int(enc2[p]) + 1) % 256)
        w2 = scorer.build_windows(enc2, np.array([bb]), L, R)
        assert np.array_equal(base, w2), f"outside byte {p} leaked into window"
        wins.append(w2)
        tags.append(("out", p))
    for p in inside:
        enc2 = enc.copy()
        enc2[p] = np.uint8((int(enc2[p]) + 1) % 256)
        w2 = scorer.build_windows(enc2, np.array([bb]), L, R)
        assert not np.array_equal(base, w2), f"inside byte {p} had no effect on the buffer"
        wins.append(w2)
        # a byte at/near the left RF boundary (t - half +- ~24 bytes, only
        # reachable when L = 1024 = half) rides one or a few tap chains of
        # the dilated stack: a random-weight model reacts measurably but
        # with a small magnitude (measured 3e-8 at the edge, ~1e-5 at 16
        # bytes inside). Every other inside byte reacts O(1e-3..1e-1).
        at_rf_edge = abs(p - (bb - scorer.half)) <= 24
        tags.append(("edge" if at_rf_edge else "in", p))

    batch = np.concatenate([base] + wins)  # one forward, identical rows share fate
    logits = scorer.score_windows(batch, batch=64)
    ref = float(logits[0])
    # RF-edge bytes ride a single tap chain of the dilated stack: their
    # TRUE effect on the logit is ~1e-9 (float64, stable across thread
    # counts), i.e. far BELOW float32 resolution (1 ULP at this logit is
    # ~1.2e-7).  In float32 the measured difference is a rounding coin
    # flip - exactly 0.0 at 1 thread, 1 ULP at 2/4 threads - so the
    # edge-tagged rows are asserted through a float64 copy of the same
    # model instead; "out" (structurally identical rows) and "in"
    # (effect >= 1e-4) stay float32-exact either way.
    model64 = copy.deepcopy(scorer.model).double()
    with torch.no_grad():
        x = torch.from_numpy(batch.astype(np.int64))
        logits64 = model64(x)[:, scorer.q].numpy()
    ref64 = float(logits64[0])
    edge_mag = []
    for k, (kind, p) in enumerate(tags, start=1):
        d = float(logits[k]) - ref
        d64 = float(logits64[k]) - ref64
        if kind == "out":
            assert d == 0.0, f"outside flip at {p} changed the logit by {d}"
        elif kind == "edge":
            assert d64 != 0.0, \
                f"RF-edge byte {p} had literally no effect (float64 diff {d64})"
            edge_mag.append(abs(d64))
        else:
            assert abs(d) > 1e-4, \
                f"inside flip at {p} (visible byte) changed logit only by {d}"
    assert all(m > 0 for m in edge_mag)


def test_eval_mode_independent_of_batch_composition():
    """BN eval mode: the same window scores identically alone or in a batch
    (up to conv tiling fp noise)."""
    scorer = _real_scorer(seed=9)
    text = _text(EWT_TRAIN)[:40_000]
    cd, i = _cand_mid(text=text)
    bb = cd.bb[i:i + 4]
    w = scorer.build_windows(cd.enc, bb, 256, 16)
    alone = np.asarray([float(scorer.score_windows(w[k:k + 1], batch=1)[0])
                        for k in range(len(w))])
    together = scorer.score_windows(w, batch=4)
    assert np.allclose(alone, together, rtol=0, atol=1e-5)


# ------------------------------------------- (b) reweighted sampler unbiased --

def _f1(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def test_stratified_reweighted_eval_unbiased():
    """Stratified (all positives + SRS of negatives) with inverse-rate
    reweighting must recover the exhaustive counts/F1 within sampling error."""
    scorer = _tiny_scorer()
    text = _text(GSD_DEV)[:8_000]
    # shrink gold to the slice; paragraph ends matter for the free counts only
    gold = {g for g in json.loads(
        (ROOT / "data/built/German-GSD/dev/gold.json").read_text()) if g < 7_900}
    cd = prepare_text("gsd-slice", text, gold)
    L, R = 16, 4
    rng = np.random.default_rng(0)
    full = eval_point(scorer, cd, L, R, rng, max_total=None, batch=1024)
    tp_f = full["counts"]["tp"]
    fp_f = full["counts"]["fp_hat"]      # exhaustive: exact
    tn_f = full["counts"]["tn_hat"]
    f1_f = full["prf"]["f1"]
    assert full["rho"] == 1.0 and full["n_windows"] == len(cd.y)
    n_neg = cd.n_neg
    n_pos = cd.n_pos

    rho = 0.5
    max_total = n_pos + int(rho * n_neg)
    fn_f = full["counts"]["fn"]
    # exact SRS-without-replacement variance of the FP estimator
    fp_rate = fp_f / n_neg
    var_fp = (fp_f * (1 - fp_rate) * (1 - rho) / rho) if fp_f else 0.0
    tn_rate = tn_f / n_neg
    var_tn = (tn_f * (1 - tn_rate) * (1 - rho) / rho) if tn_f else 0.0
    sd_fp = math.sqrt(var_fp)
    d_f1 = abs(_f1(tp_f, fp_f + sd_fp, fn_f) - _f1(tp_f, max(fp_f - sd_fp, 0), fn_f)) / 2

    # bootstrap error of the exhaustive F1 over the candidate pool (the
    # predictions themselves are deterministic given the model)
    windows = scorer.build_windows(cd.enc, cd.bb, L, R)
    proba = scorer.proba(scorer.score_windows(windows, batch=1024))
    pred = proba >= scorer.threshold
    pos_mask = cd.y == 1
    rb_rng = np.random.default_rng(7)
    boot = []
    for _ in range(200):
        idx = rb_rng.integers(0, len(cd.y), size=len(cd.y))
        tpb = int((pred[idx] & pos_mask[idx]).sum())
        fpb = float((pred[idx] & ~pos_mask[idx]).sum())
        boot.append(_f1(tpb, fpb, len(cd.gold_np) - tpb))
    sigma_boot = float(np.std(boot))

    f1_samples, fp_dev_max = [], 0.0
    for k in range(8):
        rng_k = np.random.default_rng(100 + k)
        r = eval_point(scorer, cd, L, R, rng_k, max_total=max_total, batch=1024)
        assert r["counts"]["tp"] == tp_f, "all positives sampled: TP must be exact"
        assert abs(r["rho"] - rho) <= 1.0 / n_neg + 1e-9  # int truncation
        fp_hat = r["counts"]["fp_hat"]
        tn_hat = r["counts"]["tn_hat"]
        # counts within 4 SRS standard deviations (unbiasedness)
        assert abs(fp_hat - fp_f) <= 4 * math.sqrt(max(var_fp, 1.0)), \
            f"FP estimate off: {fp_hat:.2f} vs {fp_f} (sd {math.sqrt(var_fp):.2f})"
        assert abs(tn_hat - tn_f) <= 4 * math.sqrt(max(var_tn, 1.0))
        f1_samples.append(r["prf"]["f1"])
        fp_dev_max = max(fp_dev_max, abs(fp_hat - fp_f))
    # F1 estimates within bootstrap + sampling error
    for f1_s in f1_samples:
        assert abs(f1_s - f1_f) <= 3 * (sigma_boot + d_f1 + 1e-6)
    assert abs(float(np.mean(f1_samples)) - f1_f) <= 2 * (sigma_boot + d_f1) / \
        math.sqrt(len(f1_samples)) + 1e-6


def test_stratified_select_mechanics():
    y = np.array([1, 0, 0, 0, 1, 0, 0, 0, 0, 0], dtype=np.uint8)
    idx, w, rho = stratified_select(y, np.random.default_rng(0), max_total=6)
    assert sorted(idx[y[idx] == 1].tolist()) == [0, 4]   # all positives kept
    assert (idx[y[idx] == 0] >= 0).all() and int((y[idx] == 0).sum()) == 4
    assert rho == pytest.approx(4 / 8)
    assert (w[y[idx] == 1] == 1.0).all()
    assert np.allclose(w[y[idx] == 0], 1 / rho)
    # exhaustive
    idx2, w2, rho2 = stratified_select(y, np.random.default_rng(1), max_total=None)
    assert rho2 == 1.0 and len(idx2) == len(y) and (w2 == 1.0).all()
    # max_total <= n_pos is refused (no negatives -> FP not estimable)
    with pytest.raises(ValueError):
        stratified_select(np.ones(5, dtype=np.uint8), np.random.default_rng(0),
                          max_total=4)


# ------------------------------------------------- (c) checkpoint roundtrip --

def test_checkpoint_roundtrip_and_rf_mismatch(tmp_path):
    torch.manual_seed(2)
    model = ByteFC(dim=8, width=16, dilations=(1, 2, 4, 8, 16))  # half 31, rf 63
    scorer = MaskedScorer(model, l_max=16, r_max=4, pos_frac=0.25,
                         threshold=0.42)
    text = _text(EWT_TRAIN)[:8_000]
    cd = prepare_text("slice", text, set())
    bb = cd.bb[10:14]
    w = scorer.build_windows(cd.enc, bb, 16, 4)
    before = scorer.score_windows(w, batch=8)

    ck = tmp_path / "masked.pt"
    scorer.save(ck, note="roundtrip")
    sc2 = MaskedScorer.load(ck)
    assert sc2.model.dilations == (1, 2, 4, 8, 16)
    assert sc2.receptive_field == 63
    assert sc2.pos_frac == 0.25 and sc2.l_max == 16 and sc2.r_max == 4
    assert abs(sc2.threshold - 0.42) < 1e-9
    after = sc2.score_windows(w, batch=8)
    assert np.array_equal(before, after), "state must round-trip exactly"

    st = torch.load(ck, map_location="cpu", weights_only=True)
    assert st["arch"]["dilations"] == (1, 2, 4, 8, 16)
    assert st["receptive_field"] == 63
    for corrupt in (2049, 15, 61):
        st["receptive_field"] = corrupt
        bad = tmp_path / f"bad{corrupt}.pt"
        torch.save(st, bad)
        with pytest.raises(ValueError):
            MaskedScorer.load(bad)


def test_scorer_rejects_small_receptive_field():
    torch.manual_seed(0)
    model = ByteFC(dilations=(1, 2, 4))  # half 7 < L_max
    with pytest.raises(ValueError):
        MaskedScorer(model, l_max=1024, r_max=256)


# --------------------------------------------- calibration / (L,R) sampling --

def test_prior_correction():
    scorer = _tiny_scorer()
    scorer.pos_frac = 0.25
    logits = np.array([0.0, 5.0, -5.0], dtype=np.float32)
    shift = math.log(0.25 / 0.75)
    assert np.allclose(scorer.correct_logits(logits),
                       logits.astype(np.float64) - shift, atol=1e-9)
    scorer.pos_frac = 0.5
    assert np.allclose(scorer.correct_logits(logits),
                       logits.astype(np.float64), atol=1e-9)


def test_lr_draw_modes():
    rng = np.random.default_rng(0)
    grid = grid_points()
    full = grid[-1]
    assert full == (1024, 256)
    fixed = make_lr_draw(rng, grid, mix_full=0.0, fixed_lr=(256, 64))
    assert fixed() == (256, 64) and fixed() == (256, 64)
    allfull = make_lr_draw(rng, grid, mix_full=1.0)
    assert allfull() == full and allfull() == full
    draw = make_lr_draw(rng, grid, mix_full=0.2)
    seen = [draw() for _ in range(4000)]
    assert set(seen) <= set(grid)
    frac_full = sum(1 for s in seen if s == full) / len(seen)
    assert frac_full == pytest.approx(0.2 + 0.8 / 20, abs=0.03)


def test_pool_samples_by_class_weight_and_lr():
    torch.manual_seed(4)
    scorer = _tiny_scorer()
    t1 = "One two. Three four. " * 30     # 630 chars, ASCII
    t2 = "Ein zwei. Drei vier. " * 40
    # positives: candidates sitting right after a terminal '.'
    gold1 = {p for p in range(1, len(t1)) if t1[p - 1] == "."}
    gold2 = {p for p in range(1, len(t2)) if t2[p - 1] == "."}
    cd1 = prepare_text("e1", t1, gold1)
    cd2 = prepare_text("e2", t2, gold2)
    assert cd1.n_pos > 0 and cd1.n_neg > 0
    pool = MaskedPool([cd1, cd2], scorer)
    assert pool.tot_pos + pool.tot_neg > 0
    rng = np.random.default_rng(0)
    lr_draw = make_lr_draw(rng, grid_points(l_values=(16,), r_values=(4,)),
                           mix_full=0.2)
    wins, ys = pool.sample_batch(rng, 64, pos_frac=0.25, lr_draw=lr_draw)
    assert wins.shape == (64, scorer.buf) and len(ys) == 64
    assert wins.dtype == np.uint8
    frac = float(ys.mean())
    assert 0.05 < frac < 0.55  # near pos_frac with 64 draws
    # buffers are valid masked windows (nonzero visible region)
    assert (wins[ys == 0].sum(axis=1) > 0).all()
