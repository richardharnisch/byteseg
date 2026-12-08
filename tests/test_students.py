"""Correctness tests for the student architectures (microsplit.students).

- local_chunk_plan (the S1/S2 one-pass scheme): keep regions tile the axis
  exactly once; every kept position's full window lies inside its chunk;
  the tail chunk glues to the end;
- S1/S2 forward shapes and ONNX export parity (max abs logit diff and
  sigmoid diff < 1e-4 vs torch);
- S2 mean-pooling matches a naive per-unit loop; unit extraction splits
  long spaceless runs into fixed-size patches;
- analytic MACs hand-checked against the formulas (incl. the pilot ByteFC:
  49,200 MACs/byte as in results/speed/mflops.json);
- PCA projection: shape, finiteness, variance retention on a low-rank
  matrix;
- end-to-end smoke: every student family returns sentence-end offsets
  through the same vectorized post-processing as the SaT pipeline.

Run (light job rules: 2 threads):
    OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -m pytest \
        tests/test_students.py -v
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
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from microsplit.fastinfer import offsets_from_probs  # noqa: E402
from microsplit.students import (  # noqa: E402
    S1_CONFIGS, S1Config, S2_CONFIGS, S2Config, ByteWordTransformer,
    LocalSubwordTransformer, bytefc_per_byte_macs, extract_units,
    export_s1_onnx, export_s2_onnx, local_chunk_plan, pca_project,
    s1_per_token_macs, s2_per_byte_macs, s2_per_unit_macs)

# applied per test by tests/conftest.py (a module-level set_num_threads
# is dead in a suite run: collection imports every module first)
TORCH_THREADS = 2
BENCH = ROOT / "results" / "speed" / "bench_texts"


def read_slice(key: str) -> str:
    p = BENCH / f"{key}.txt"
    if not p.is_file():
        pytest.skip(f"{p} not found")
    return p.read_text(encoding="utf-8")


# ------------------------------------------------------ local_chunk_plan --
@pytest.mark.parametrize("n", [0, 1, 5, 31, 32, 33, 63, 64, 100, 5000])
@pytest.mark.parametrize("chunk,window", [(64, 32), (1024, 128), (512, 64)])
def test_local_chunk_plan_tiles(n, chunk, window):
    plans = local_chunk_plan(n, chunk, window)
    L = window // 2
    R = window - 1 - window // 2
    keep = np.zeros(n, dtype=bool)
    for s, e, kl, kh in plans:
        assert 0 <= s < e <= n
        assert s <= kl < kh <= e
        # window inside the chunk, except where the REAL text edge clips:
        # left only for chunks that do not start at the text start,
        # right only for chunks that do not end at the text end
        if s > 0:
            assert kl - L >= s, (s, e, kl)
        if e < n:
            assert kh + R <= e, (s, e, kh)
        assert not keep[kl:kh].any()
        keep[kl:kh] = True
    assert keep.all() or n == 0


def test_local_chunk_plan_first_and_last():
    plans = local_chunk_plan(5000, 1024, 128)
    assert plans[0][2] == 0                 # first keep starts at 0
    assert plans[-1][3] == 5000             # last keep ends at n
    assert plans[-1][1] == 5000             # tail chunk glued to the end
    assert plans[-1][0] == 5000 - 1024       # full-width glued tail
    # all non-tail chunks start on the C-W+1 grid
    step = 1024 - 128 + 1
    starts = [p[0] for p in plans[:-1]]
    assert starts == list(range(0, len(starts) * step, step))
    # keep regions flush-tile [0, n): no gaps, no double-scoring
    prev = 0
    for _s, _e, kl, kh in plans:
        assert kl == prev
        prev = kh
    assert prev == 5000


def test_local_chunk_plan_single_chunk():
    assert local_chunk_plan(100, 1024, 128) == [(0, 100, 0, 100)]


# ------------------------------------------------------------------- S1 --
def test_s1_per_token_macs_formula():
    # 8L, d192, ffn 768, W128: 8*(4*192^2 + 2*128*192 + 2*192*768) + 192
    expect = 8 * (4 * 192 ** 2 + 2 * 128 * 192 + 2 * 192 * 768) + 192
    assert s1_per_token_macs(S1_CONFIGS["s1_8L_d192_w128"]) == expect


def test_s1_forward_and_onnx_parity(tmp_path):
    cfg = S1Config("t1", layers=2, d_model=64, window=16, chunk=64,
                   vocab=1000)
    torch.manual_seed(0)
    model = LocalSubwordTransformer(cfg).eval()
    ids = torch.randint(0, 1000, (3, 40), dtype=torch.int64)
    mask = torch.ones((3, 40), dtype=torch.float32)
    mask[2, 30:] = 0
    with torch.no_grad():
        ref = model(ids, mask)
    assert ref.shape == (3, 40)
    path = tmp_path / "s1.onnx"
    export_s1_onnx(model, path)
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    sess = ort.InferenceSession(str(path), so,
                                providers=["CPUExecutionProvider"])
    got = sess.run(None, {"ids": ids.numpy(), "mask": mask.numpy()})[0]
    assert np.abs(got - ref.numpy()).max() < 1e-4
    p_ref = torch.sigmoid(ref).numpy()
    p_got = 1.0 / (1.0 + np.exp(-got))
    assert np.abs(p_got - p_ref).max() < 1e-4


# ------------------------------------------------------------------- S2 --
def test_s2_macs_formulas():
    cfg = S2_CONFIGS["s2_6L_d256_w64"]
    assert s2_per_byte_macs(cfg) == (
        cfg.stem_dim * cfg.stem_width + 4 * 3 * cfg.stem_width ** 2)
    expect = (6 * (4 * 256 ** 2 + 2 * 64 * 256 + 2 * 256 * 1024)
              + cfg.stem_width * 256 + 256)
    assert s2_per_unit_macs(cfg) == expect


def test_extract_units_and_patch_fallback():
    text = "alpha beta  gamma"
    us, ue = extract_units(text, 16)
    assert list(zip(us.tolist(), ue.tolist())) == [(0, 5), (6, 10),
                                                    (12, 17)]
    # spaceless run longer than patch_chars -> fixed-size patches
    long = "x" * 40
    us, ue = extract_units(long, 16)
    assert len(us) == 3
    assert ue[-1] == 40 and ue[0] == 16 and ue[1] == 32
    us, ue = extract_units("   \n\n  ", 16)
    assert len(us) == 0
    us, ue = extract_units("", 16)
    assert len(us) == 0


def _tiny_s2() -> S2Config:
    return S2Config("t2", stem_dim=16, stem_width=32, stem_dilations=(1, 2),
                   d_model=48, layers=2, window=8, chunk_units=32,
                   patch_chars=8)


def test_s2_pooling_matches_naive():
    cfg = _tiny_s2()
    torch.manual_seed(1)
    model = ByteWordTransformer(cfg).eval()
    B, Lb, Nu = 1, 24, 5
    byte_ids = torch.randint(1, 256, (B, Lb), dtype=torch.int64)
    spans = [(0, 5), (5, 9), (10, 15), (16, 20), (21, 24)]
    us = torch.tensor([s for s, _ in spans], dtype=torch.int64)
    ue = torch.tensor([e for _, e in spans], dtype=torch.int64)
    um = torch.ones((B, Nu), dtype=torch.float32)
    with torch.no_grad():
        got = model(byte_ids, us, ue, um)          # (B, Nu)
        # naive: stem per byte, loop-mean per unit, same weights
        x = model.byte_embed(byte_ids) * (byte_ids > 0)[..., None]
        stem = model.stem(x)
        pooled = torch.stack([stem[0, s:e].mean(0) for s, e in spans])
        u = model.unit_in(pooled)[None] + model.pos(
            torch.arange(Nu))[None]
        u = u * um[..., None]
        for layer in model.layers:
            u = layer(u)
        ref = model.head(model.norm(u)).squeeze(-1)
    assert got.shape == (B, Nu)
    assert torch.allclose(got, ref, atol=1e-4)


def test_s2_forward_and_onnx_parity(tmp_path):
    cfg = _tiny_s2()
    torch.manual_seed(2)
    model = ByteWordTransformer(cfg).eval()
    B, Lb, Nu = 2, 40, 8
    byte_ids = torch.randint(0, 256, (B, Lb), dtype=torch.int64)
    us = torch.zeros((B, Nu), dtype=torch.int64)
    ue = torch.full((B, Nu), 5, dtype=torch.int64)
    um = torch.ones((B, Nu), dtype=torch.float32)
    um[1, 5:] = 0
    us[1, 5:] = ue[1, 5:] = 0
    with torch.no_grad():
        ref = model(byte_ids, us, ue, um)
    assert ref.shape == (B, Nu)
    path = tmp_path / "s2.onnx"
    export_s2_onnx(model, path)
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    sess = ort.InferenceSession(str(path), so,
                                providers=["CPUExecutionProvider"])
    got = sess.run(None, {"byte_ids": byte_ids.numpy(),
                          "unit_starts": us.numpy(), "unit_ends": ue.numpy(),
                          "unit_mask": um.numpy()})[0]
    assert np.abs(got - ref.numpy()).max() < 1e-4


# ------------------------------------------------------------ analytic ----
def test_bytefc_macs_matches_mflops_json():
    # pilot-aug ByteFC: dim 16, width 48, dilations 1..64
    assert bytefc_per_byte_macs(16, 48, (1, 2, 4, 8, 16, 32, 64)) == 49200


def test_pca_project_lowrank():
    torch.manual_seed(3)
    base = torch.randn(20, 6)
    coeff = torch.randn(200, 20)
    emb = (coeff @ base).float()            # rank <= 6 in 6 dims
    # full-sample projection: (emb - mean) @ top-6 components is an
    # isometry of the centered rows -> identical Gram matrix
    out = pca_project(emb, 6, n_samples=200, seed=0)
    assert out.shape == (200, 6)
    assert torch.isfinite(out).all()
    centered = emb.double() - emb.double().mean(0, keepdim=True)
    g1 = centered @ centered.T
    o = out.double()
    g2 = o @ o.T
    assert torch.allclose(g1, g2, atol=1e-2)
    # dimension reduction keeps the top-variance subspace: projecting to
    # d=2 must preserve at least the top-2 variance of the centered data
    out2 = pca_project(emb, 2, n_samples=200, seed=0)
    assert out2.shape == (200, 2)
    var_full = centered.pow(2).sum()
    var_2 = out2.double().pow(2).sum()
    assert var_2 > 0.5 * var_full            # top-2 of a rank-6 randn mix


# -------------------------------------------------------- end-to-end ------
def test_student_s1_end_to_end(tmp_path):
    pytest.importorskip("onnxruntime")
    from microsplit.students import StudentS1

    cfg = S1Config("tiny", layers=1, d_model=32, window=16, chunk=64,
                   threshold=0.5)
    torch.manual_seed(4)
    model = LocalSubwordTransformer(cfg).eval()
    path = tmp_path / "s1e.onnx"
    export_s1_onnx(model, path)
    s = StudentS1(cfg, path, threads=2)
    text = read_slice("English-EWT__clean")[:800]
    offs = s.boundary_offsets(text)
    assert isinstance(offs, set) and all(isinstance(o, int) for o in offs)
    assert all(0 < o <= len(text) for o in offs)
    assert len(text) in offs or max(offs) <= len(text)


def test_student_s2_end_to_end(tmp_path):
    pytest.importorskip("onnxruntime")
    from microsplit.students import StudentS2

    cfg = _tiny_s2()
    torch.manual_seed(5)
    model = ByteWordTransformer(cfg).eval()
    path = tmp_path / "s2e.onnx"
    export_s2_onnx(model, path)
    s = StudentS2(cfg, path, threads=2)
    text = read_slice("Korean-Kaist__clean")[:800]     # no-space patches
    offs = s.boundary_offsets(text)
    assert isinstance(offs, set)
    assert all(0 < o <= len(text) for o in offs)
    # char_probs must be zero except at unit-last chars
    probs = s.char_probs([text])[0]
    us, ue = extract_units(text, cfg.patch_chars)
    nz = set(np.flatnonzero(probs).tolist())
    assert nz <= set((ue - 1).tolist())


def test_student_s3_end_to_end(tmp_path):
    pytest.importorskip("onnxruntime")
    ckpt = ROOT / "results" / "runs" / "pilot-aug" / "best.pt"
    if not ckpt.is_file():
        pytest.skip("pilot-aug checkpoint not found")
    from microsplit.model import MicroSplit  # noqa: F401
    from microsplit.students import StudentS3, export_bytefc_onnx

    ms = MicroSplit.load(ckpt, threshold=0.5)
    model = ms.model.eval()
    path = tmp_path / "s3.onnx"
    export_bytefc_onnx(model, path)
    s3 = StudentS3(ckpt, path, threads=2, inf_win=4096)
    # parity: torch path vs onnx path on the same text
    text = read_slice("English-EWT__clean")[:4000]
    cand, probs = s3.predict_proba(text)
    cand_t, probs_t = ms.predict_proba(text, inf_win=4096)
    assert cand == cand_t
    assert np.abs(probs - probs_t).max() < 1e-4
    offs = s3.boundary_offsets(text)
    assert all(0 < o <= len(text) for o in offs)
    # equivalence with MicroSplit.boundaries under the SaT newline rule:
    # model boundaries must appear as offsets in both
    ms_bounds = {p for p, q in zip(cand, probs) if q >= 0.5}
    for p in ms_bounds:
        assert p in offs
