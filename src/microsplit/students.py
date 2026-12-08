"""Candidate student architectures for the tenfold-faster segmenter.

Phase 0 scope: architectures + ONNX export + end-to-end inference with the
SAME vectorized pre/post-processing as the SaT pipeline
(microsplit.fastinfer.offsets_from_probs), random weights.  Speed does not
depend on the weights; accuracy is not claimed here.

S1 - deep-narrow subword transformer (LocalSubwordTransformer)
    XLM-R tokenizer (250k vocab), embedding table at width d (optional PCA
    initialization from SaT's 768-d embeddings - training-time option),
    L pre-LN transformer layers, FFN 4d, SLIDING-WINDOW attention with
    window W (each token attends W consecutive positions: W//2 to the left,
    W - 1 - W//2 to the right), one linear head.
    Long text runs in ONE PASS: chunks of C tokens with overlap W-1
    (step C - W + 1).  Every token lies in exactly one KEEP region
    [start + W//2, end - (W - 1 - W//2)) (start's keep begins at 0 for the
    first chunk, the tail chunk is glued to the text end), so each token is
    scored exactly once with its full local context inside its chunk; the
    overlap positions are context only, never averaged (no SaT-style
    redundancy).  See local_chunk_plan.

S2 - byte stem + pooled word transformer (ByteWordTransformer)
    Byte embedding + small dilated CNN stem over raw bytes, mean-pooling
    per whitespace-delimited UNIT (maximal run of non-whitespace chars;
    runs longer than patch_chars chars are split into fixed-size patches -
    the fallback for scripts without spaces), a local-attention
    transformer over units, one linear head per unit.  The unit's boundary
    probability lands on the unit's LAST character (same convention as
    SaT's subword-to-char mapping).  Chunking is the same one-pass scheme
    as S1 over unit indices (chunk_units, window), with each chunk's byte
    window extended by the stem's half receptive field so every kept
    unit's pooled bytes see their full stem context.

S3 - the pilot ByteFC (microsplit.model.ByteFC, read-only), exported to
    ONNX and wrapped in the same offsets interface, as the ablation.

Analytic compute follows results/speed/mflops.json conventions:
matmuls only (projections 4*d^2, attention QK^T+AV 2*S*d with S = the
window W, FFN 2*d*ffn, classifier d per position), embedding lookups,
LayerNorm, softmax, GELU, biases ignored, FLOPs = 2 * MACs.  Chunks run as
padded rows (static shapes), so the padded count is n_chunks * C - the
same convention SaT's table uses; content counts are also provided.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .fastinfer import _ragged_arange, get_tokenizer, offsets_from_probs
from .fastinfer import whitespace_mask

XLMR_VOCAB = 250002


# ===========================================================================
# S1: deep-narrow subword transformer
# ===========================================================================
@dataclass
class S1Config:
    name: str
    layers: int
    d_model: int
    window: int                     # total attention window (tokens)
    chunk: int = 1024               # chunk length C (tokens)
    ffn: int = 0                    # default 4*d
    heads: int = 0                  # default d // 64
    vocab: int = XLMR_VOCAB
    threshold: float = 0.5

    def __post_init__(self):
        if not self.ffn:
            self.ffn = 4 * self.d_model
        if not self.heads:
            self.heads = max(1, self.d_model // 64)
        assert self.d_model % self.heads == 0
        assert self.window < self.chunk, "window must fit in the chunk"

    @property
    def left(self) -> int:
        return self.window // 2

    @property
    def right(self) -> int:
        return self.window - 1 - self.left


S1_CONFIGS = {
    "s1_8L_d192_w128": S1Config("s1_8L_d192_w128", 8, 192, 128),
    "s1_6L_d192_w128": S1Config("s1_6L_d192_w128", 6, 192, 128),
    "s1_4L_d256_w128": S1Config("s1_4L_d256_w128", 4, 256, 128),
    "s1_6L_d384_w256": S1Config("s1_6L_d384_w256", 6, 384, 256, chunk=2048),
    "s1_8L_d320_w256": S1Config("s1_8L_d320_w256", 8, 320, 256, chunk=2048),
}
POINT_A_S1 = ["s1_8L_d192_w128", "s1_6L_d192_w128", "s1_4L_d256_w128"]
POINT_B_S1 = ["s1_6L_d384_w256", "s1_8L_d320_w256"]


def local_chunk_plan(n: int, chunk: int, window: int):
    """One-pass chunking with full local context (S1 scheme, over tokens;
    S2 uses the same function over unit indices).

    Returns [(start, end, keep_lo, keep_hi), ...] for the unit axis [0, n):
    - chunks: start = 0, C-W+1, 2(C-W+1), ...; the first chunk whose
      start + C >= n is glued to the end: start = max(0, n - C);
    - keep regions tile [0, n) exactly once: [start + W//2, end - R) with
      R = W - 1 - W//2 (first chunk starts at 0, glued tail ends at n),
      clipped against the previous chunk's keep end;
    - every kept position i has [i - W//2, i - W//2 + W) inside its chunk
      (real text edges clip, like any transformer).
    Overlap positions are context only: each position is scored once.
    """
    if n <= 0:
        return []
    L, R = window // 2, window - 1 - window // 2
    step = chunk - window + 1
    plans = []
    prev_hi = 0
    s = 0
    while True:
        e = min(s + chunk, n)
        last = s + chunk >= n
        if last:
            s = max(0, n - chunk)
            e = n
        keep_lo = s + L if s > 0 else 0
        keep_hi = e - R if e < n else n
        keep_lo = max(keep_lo, prev_hi)
        keep_hi = max(keep_hi, prev_hi)
        if keep_hi > keep_lo:
            plans.append((s, e, keep_lo, keep_hi))
            prev_hi = keep_hi
        if last or e >= n:
            break
        s += step
    if prev_hi < n:
        # degenerate tail (can only happen when C <= W): glue one final
        # chunk covering the rest
        fs = max(0, n - chunk)
        plans.append((fs, n, max(fs + L if fs > 0 else 0, prev_hi), n))
    return plans


class WindowAttention(nn.Module):
    """Multi-head self-attention over a sliding window of W positions."""

    def __init__(self, d: int, heads: int, window: int):
        super().__init__()
        self.heads, self.window = heads, window
        self.hd = d // heads
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, d = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.heads, self.hd)
        q, k, v = (t.transpose(1, 2) for t in
                   qkv.unbind(dim=2))            # (B, H, T, hd)
        pos = torch.arange(T, device=x.device)
        # keys j visible to query i: i - W//2 <= j < i - W//2 + W.
        # Keep-region queries never reach padding (local_chunk_plan
        # guarantees the window fits inside the chunk's real positions);
        # each query always sees itself, so no row is fully masked.
        band = (pos[None, :] >= pos[:, None] - self.window // 2) & (
            pos[None, :] < pos[:, None] + self.window - self.window // 2)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.hd)
        scores = scores.masked_fill(~band, float("-inf"))
        attn = scores.softmax(dim=-1)
        y = (attn @ v).transpose(1, 2).reshape(B, T, d)
        return self.out(y)


class PreLNLayer(nn.Module):
    def __init__(self, d: int, heads: int, ffn: int, window: int):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = WindowAttention(d, heads, window)
        self.fc1, self.fc2 = nn.Linear(d, ffn), nn.Linear(ffn, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.n1(x))
        x = x + self.fc2(F.gelu(self.fc1(self.n2(x))))
        return x


class LocalSubwordTransformer(nn.Module):
    """S1. forward(ids (B, T) int64, mask (B, T) fp32) -> logits (B, T)."""

    def __init__(self, cfg: S1Config):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.embed = nn.Embedding(cfg.vocab, d)
        self.pos = nn.Embedding(cfg.chunk, d)
        self.layers = nn.ModuleList(
            [PreLNLayer(d, cfg.heads, cfg.ffn, cfg.window)
             for _ in range(cfg.layers)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, 1)

    def forward(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, T = ids.shape
        pos = torch.arange(T, device=ids.device)
        x = self.embed(ids) + self.pos(pos)[None]
        x = x * mask[..., None]
        for layer in self.layers:
            x = layer(x)
        return self.head(self.norm(x)).squeeze(-1)

    def forward_pos(self, ids: torch.Tensor, mask: torch.Tensor,
                    pos_offset: torch.Tensor | None = None) -> torch.Tensor:
        """forward() with explicit per-row position offsets (ADDITIVE; the
        default forward is untouched and forward_pos(ids, mask, None) is
        numerically identical to forward(ids, mask)).

        Training-time chunk-offset augmentation: a training block of B < C
        tokens is fed at a uniform random offset in [0, C - B] on the
        position axis, so every position id the one-pass inference plan
        ever uses (chunk-local [W//2, C - R) for kept tokens) is seen in
        training with the same relative window structure (sliding-window
        attention is translation-equivariant; only the absolute position
        embedding differs).  pos_offset: (B,) int64 tensor or None (= 0).
        """
        B, T = ids.shape
        pos = torch.arange(T, device=ids.device)
        if pos_offset is None:
            x = self.embed(ids) + self.pos(pos)[None]
        else:
            x = self.embed(ids) + self.pos(
                pos_offset[:, None] + pos[None, :])
        x = x * mask[..., None]
        for layer in self.layers:
            x = layer(x)
        return self.head(self.norm(x)).squeeze(-1)


# ===========================================================================
# S2: byte stem + pooled word transformer
# ===========================================================================
@dataclass
class S2Config:
    name: str
    stem_dim: int
    stem_width: int
    stem_dilations: tuple
    d_model: int
    layers: int
    window: int                    # unit attention window
    ffn: int = 0
    heads: int = 0
    patch_chars: int = 16          # fixed-patch fallback for spaceless runs
    chunk_units: int = 512         # units per chunk
    threshold: float = 0.5

    def __post_init__(self):
        if not self.ffn:
            self.ffn = 4 * self.d_model
        if not self.heads:
            self.heads = max(1, self.d_model // 64)
        assert self.d_model % self.heads == 0
        assert self.window < self.chunk_units
        self.stem_rf = 1 + sum(2 * d for d in self.stem_dilations)
        # half receptive field + 1: byte context margin per chunk side
        self.stem_ctx = (self.stem_rf - 1) // 2 + 1

    @property
    def left(self) -> int:
        return self.window // 2

    @property
    def right(self) -> int:
        return self.window - 1 - self.left


S2_CONFIGS = {
    # ~2.6 MFLOPs/char point-A tier: stem(96->128, dil 1..8) + 6L-d256
    # unit transformer, window 64, chunk 1024 units (window redundancy 1.07)
    "s2_6L_d256_w64": S2Config("s2_6L_d256_w64", 96, 128, (1, 2, 4, 8),
                               256, 6, 64, ffn=1024, chunk_units=1024),
    # ~10.6 MFLOPs/char point-B tier: stem(128->256, dil 1..16) +
    # 8L-d448 unit transformer, window 128, chunk 1024 units
    "s2_8L_d448_w128": S2Config("s2_8L_d448_w128", 128, 256,
                                (1, 2, 4, 8, 16), 448, 8, 128, ffn=1792,
                                chunk_units=1024),
}


class ConvStem(nn.Module):
    """Dilated residual conv stack over bytes: (B, L, dim) -> (B, L, width)."""

    def __init__(self, dim: int, width: int, dilations: tuple):
        super().__init__()
        self.proj = nn.Linear(dim, width)
        self.blocks = nn.ModuleList([
            nn.Conv1d(width, width, 3, padding=d, dilation=d)
            for d in dilations])

    def forward(self, x: torch.Tensor) -> torch.Tensor:   # (B, L, dim)
        h = self.proj(x).transpose(1, 2)                 # (B, W, L)
        for conv in self.blocks:
            h = h + F.gelu(conv(h))
        return h.transpose(1, 2)                         # (B, L, W)


class ByteWordTransformer(nn.Module):
    """S2. forward(byte_ids, unit_starts, unit_ends, unit_mask) -> unit logits.

    byte_ids: (B, Lb) int64, 0 = padding.
    unit_starts / unit_ends: (B, Nu) int64 byte indices local to the row,
    with 0 <= start < end <= Lb for real units; padded units have
    start = end = 0 and unit_mask = 0.
    unit_mask: (B, Nu) float, 1 = real unit.
    """

    def __init__(self, cfg: S2Config):
        super().__init__()
        self.cfg = cfg
        self.byte_embed = nn.Embedding(257, cfg.stem_dim)  # 0 = pad
        self.stem = ConvStem(cfg.stem_dim, cfg.stem_width, cfg.stem_dilations)
        self.unit_in = nn.Linear(cfg.stem_width, cfg.d_model)
        self.pos = nn.Embedding(cfg.chunk_units, cfg.d_model)
        self.layers = nn.ModuleList([
            PreLNLayer(cfg.d_model, cfg.heads, cfg.ffn, cfg.window)
            for _ in range(cfg.layers)])
        self.norm = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, 1)

    def forward(self, byte_ids: torch.Tensor, unit_starts: torch.Tensor,
                unit_ends: torch.Tensor, unit_mask: torch.Tensor
                ) -> torch.Tensor:
        B, Lb = byte_ids.shape
        Nu = unit_mask.shape[1]
        x = self.byte_embed(byte_ids)
        x = x * (byte_ids > 0)[..., None]
        x = self.stem(x)                                   # (B, Lb, W0)
        # per-unit mean via prefix sums (vectorized, ragged)
        csum = torch.cumsum(x, dim=1)
        csum = torch.cat([x.new_zeros(B, 1, x.size(-1)), csum], dim=1)
        hi = csum.gather(1, unit_ends[..., None].expand(
            B, Nu, x.size(-1)))
        lo = csum.gather(1, unit_starts[..., None].expand(
            B, Nu, x.size(-1)))
        lens = (unit_ends - unit_starts).clamp(min=1).to(x.dtype)
        u = self.unit_in((hi - lo) / lens[..., None])       # (B, Nu, d)
        pos = torch.arange(Nu, device=u.device)
        u = u + self.pos(pos)[None]
        u = u * unit_mask[..., None]
        for layer in self.layers:
            u = layer(u)
        return self.head(self.norm(u)).squeeze(-1)         # (B, Nu)


def extract_units(text: str, patch_chars: int) -> tuple[np.ndarray,
                                                        np.ndarray]:
    """Whitespace-delimited units in CHAR space: (starts, ends) arrays.

    A unit is a maximal run of non-whitespace characters; runs longer than
    `patch_chars` are split into fixed-size patches of `patch_chars`
    chars (the last patch may be shorter) - the fallback for scripts
    without spaces.  Fully vectorized.
    """
    nonws = np.flatnonzero(~whitespace_mask(text))
    if nonws.size == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    starts = nonws[np.r_[True, np.diff(nonws) > 1]]
    # unit end (exclusive) = last non-whitespace char of the run + 1
    ends = nonws[np.r_[np.diff(nonws) > 1, True]] + 1
    k = np.ceil((ends - starts) / patch_chars).astype(np.int64)
    if not (k == 1).all():
        idx = np.repeat(np.arange(len(starts)), k)
        within = _ragged_arange(k)
        starts = starts[idx] + within * patch_chars
        ends = np.minimum(starts + patch_chars, ends[idx])
    return starts.astype(np.int64), ends.astype(np.int64)


# ===========================================================================
# S3: ByteFC (microsplit.model, read-only) wrapped for the same interface
# ===========================================================================
def bytefc_per_byte_macs(dim: int, width: int, dilations: tuple) -> int:
    return dim * width + len(dilations) * (3 * width * width) + width


# ===========================================================================
# analytic compute (mflops.json conventions; FLOPs = 2 * MACs)
# ===========================================================================
def _per_position_per_layer_macs(d: int, ffn: int, s_mean: float) -> int:
    """Q/K/V/O projections 4d^2 + attention QK^T + AV 2*S*d + FFN 2*d*ffn."""
    return 4 * d * d + 2 * s_mean * d + 2 * d * ffn


def s1_per_token_macs(cfg: S1Config) -> int:
    return (cfg.layers * _per_position_per_layer_macs(
        cfg.d_model, cfg.ffn, cfg.window) + cfg.d_model)


def s2_per_byte_macs(cfg: S2Config) -> int:
    return cfg.stem_dim * cfg.stem_width + len(cfg.stem_dilations) * (
        3 * cfg.stem_width * cfg.stem_width)


def s2_per_unit_macs(cfg: S2Config) -> int:
    return (cfg.layers * _per_position_per_layer_macs(
        cfg.d_model, cfg.ffn, cfg.window)
        + cfg.stem_width * cfg.d_model      # unit_in projection
        + cfg.d_model)                      # head


# ===========================================================================
# PCA initialization from SaT embeddings (training-time option)
# ===========================================================================
def sat_embedding_matrix(sat_model: str = "sat-3l-sm") -> torch.Tensor:
    """(250002, 768) fp32 embedding table of a SaT checkpoint."""
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    path = hf_hub_download(f"segment-any-text/{sat_model}",
                           "model.safetensors")
    return load_file(path)["roberta.embeddings.word_embeddings.weight"]


def pca_project(emb: torch.Tensor, d: int, n_samples: int = 200_000,
                seed: int = 0) -> torch.Tensor:
    """Project (V, D) embeddings to (V, d) by PCA of a row subsample.

    Covariance is computed from up to `n_samples` rows (exact eigh of the
    D x D matrix); the full table is then projected.  Returns fp32.
    """
    V, D = emb.shape
    assert 0 < d <= D
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(V, generator=g)[:n_samples]
    xs = emb[idx].to(torch.float64)
    mu = xs.mean(dim=0, keepdim=True)
    cov = (xs - mu).T @ (xs - mu) / max(1, xs.shape[0] - 1)
    evals, evecs = torch.linalg.eigh(cov)
    comps = evecs[:, -d:]                    # top-d eigenvectors (D, d)
    out = (emb.to(torch.float64) - mu) @ comps
    return out.to(torch.float32)


def init_s1_embeddings_from_sat(model: LocalSubwordTransformer,
                                sat_model: str = "sat-3l-sm",
                                seed: int = 0) -> None:
    """PCA-init the S1 embedding table from SaT's 768-d table."""
    emb = sat_embedding_matrix(sat_model)
    assert emb.shape[0] == model.cfg.vocab
    with torch.no_grad():
        model.embed.weight.copy_(
            pca_project(emb, model.cfg.d_model, seed=seed))


# ===========================================================================
# ONNX export
# ===========================================================================
def export_s1_onnx(model: LocalSubwordTransformer, path) -> None:
    model = model.eval()
    ids = torch.zeros((2, model.cfg.chunk), dtype=torch.int64)
    mask = torch.ones((2, model.cfg.chunk), dtype=torch.float32)
    torch.onnx.export(
        model, (ids, mask), str(path), input_names=["ids", "mask"],
        output_names=["logits"], opset_version=17,
        dynamic_axes={"ids": {0: "batch", 1: "seq"},
                      "mask": {0: "batch", 1: "seq"},
                      "logits": {0: "batch", 1: "seq"}},
        dynamo=False)


def export_s2_onnx(model: ByteWordTransformer, path) -> None:
    model = model.eval()
    cu = model.cfg.chunk_units
    byte_ids = torch.zeros((2, 2048), dtype=torch.int64)
    us = torch.zeros((2, cu), dtype=torch.int64)
    ue = torch.ones((2, cu), dtype=torch.int64)
    um = torch.ones((2, cu), dtype=torch.float32)
    torch.onnx.export(
        model, (byte_ids, us, ue, um), str(path),
        input_names=["byte_ids", "unit_starts", "unit_ends", "unit_mask"],
        output_names=["unit_logits"], opset_version=17,
        dynamic_axes={"byte_ids": {0: "batch", 1: "bytes"},
                      "unit_starts": {0: "batch", 1: "units"},
                      "unit_ends": {0: "batch", 1: "units"},
                      "unit_mask": {0: "batch", 1: "units"},
                      "unit_logits": {0: "batch", 1: "units"}},
        dynamo=False)


def export_bytefc_onnx(model, path) -> None:
    """model: a microsplit.model.ByteFC in eval mode."""
    dummy = torch.randint(0, 256, (2, 2048), dtype=torch.int64)
    torch.onnx.export(
        model, dummy, str(path), input_names=["bytes"],
        output_names=["logits"], opset_version=17,
        dynamic_axes={"bytes": {0: "batch", 1: "length"},
                      "logits": {0: "batch", 1: "length"}},
        dynamo=False)


# ===========================================================================
# end-to-end students: string -> sentence-end offsets (ONNX runtime)
# ===========================================================================
class _Onnx:
    def __init__(self, path, threads: int = 2):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = int(threads)
        so.inter_op_num_threads = 1
        so.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_ENABLE_ALL)
        self.sess = ort.InferenceSession(str(path), so,
                                         providers=["CPUExecutionProvider"])

    def run(self, *flat):
        """run('name', array, 'name', array, ...) -> first output."""
        feed = dict(zip(flat[::2], flat[1::2]))
        return self.sess.run(None, feed)[0]


class StudentS1:
    """S1 end-to-end: string(s) -> sentence-end offsets, one pass."""

    def __init__(self, cfg: S1Config, onnx_path, threads: int = 2,
                 batch: int = 16):
        self.cfg = cfg
        self.ort = _Onnx(onnx_path, threads)
        self.tokenizer = get_tokenizer()
        self.batch = batch

    def char_probs(self, texts: list[str]) -> list[np.ndarray]:
        cfg = self.cfg
        enc = self.tokenizer(texts, return_offsets_mapping=True,
                             add_special_tokens=False, padding=True,
                             verbose=False)
        ids = np.asarray(enc["input_ids"], dtype=np.int64)
        offs = np.asarray(enc["offset_mapping"], dtype=np.int64)
        ids = ids.reshape(len(texts), -1)
        offs = offs.reshape(len(texts), -1, 2)
        valid = offs[:, :, 1] > offs[:, :, 0]
        n_tok = valid.sum(axis=1)
        bases = np.concatenate(([0], np.cumsum(n_tok)[:-1]))
        flat_pos = np.flatnonzero(valid.ravel())
        flat_ids = ids.ravel()[flat_pos]
        flat_ends = offs[:, :, 1].ravel()[flat_pos]

        out = [np.zeros(len(t), dtype=np.float32) for t in texts]
        plans = []                       # (text_idx, tok_s, keep_lo, keep_hi)
        for i, n in enumerate(n_tok):
            for (s, e, kl, kh) in local_chunk_plan(n, cfg.chunk, cfg.window):
                plans.append((i, s, e, kl, kh))
        K = len(plans)
        if not K:
            return out
        rows_ids = np.zeros((K, cfg.chunk), dtype=np.int64)
        rows_mask = np.zeros((K, cfg.chunk), dtype=np.float32)
        for k, (i, s, e, kl, kh) in enumerate(plans):
            rows_ids[k, :e - s] = flat_ids[bases[i] + s:bases[i] + e]
            rows_mask[k, :e - s] = 1
        for b0 in range(0, K, self.batch):
            b1 = min(b0 + self.batch, K)
            logits = self.ort.run(
                "ids", rows_ids[b0:b1], "mask", rows_mask[b0:b1])
            for j in range(b0, b1):
                i, s, e, kl, kh = plans[j]
                probs = 1.0 / (1.0 + np.exp(
                    -logits[j - b0, kl - s:kh - s].astype(np.float32)))
                ends = flat_ends[bases[i] + kl:bases[i] + kh]
                out[i][ends - 1] = probs
        return out

    def boundary_offsets(self, text_or_texts):
        single = isinstance(text_or_texts, str)
        texts = [text_or_texts] if single else list(text_or_texts)
        res = [offsets_from_probs(t, p, self.cfg.threshold)
               for t, p in zip(texts, self.char_probs(texts))]
        return res[0] if single else res


class StudentS2:
    """S2 end-to-end: string(s) -> sentence-end offsets, one pass."""

    def __init__(self, cfg: S2Config, onnx_path, threads: int = 2,
                 batch: int = 16):
        self.cfg = cfg
        self.ort = _Onnx(onnx_path, threads)
        self.batch = batch

    def char_probs(self, texts: list[str]) -> list[np.ndarray]:
        from .datax import char_start_bytes

        cfg = self.cfg
        out = [np.zeros(len(t), dtype=np.float32) for t in texts]
        # units + byte tables per text
        per_text = []
        for text in texts:
            us, ue = extract_units(text, cfg.patch_chars)
            per_text.append((us, ue, char_start_bytes(text),
                             np.frombuffer(text.encode("utf-8"),
                                           dtype=np.uint8)))
        # unit chunk plans (the S1 one-pass scheme over unit indices)
        rows = []          # (text_idx, unit_s, unit_e, keep_lo, keep_hi)
        for i, (us, ue, _sb, _enc) in enumerate(per_text):
            for (s, e, kl, kh) in local_chunk_plan(len(us), cfg.chunk_units,
                                                   cfg.window):
                rows.append((i, s, e, kl, kh))
        if not rows:
            return out
        ctx = cfg.stem_ctx
        # byte window per chunk row
        windows = []
        for i, s, e, kl, kh in rows:
            us, ue, starts_b, _enc = per_text[i]
            lo = max(0, int(starts_b[us[s]]) - ctx)
            hi = min(len(per_text[i][3]),
                     int(starts_b[ue[e - 1]]) + ctx)
            windows.append((lo, hi))
        lb = max(hi - lo for lo, hi in windows)
        nu = max(e - s for _i, s, e, _kl, _kh in rows)
        B = len(rows)
        byte_ids = np.zeros((B, lb), dtype=np.int64)
        u_start = np.zeros((B, nu), dtype=np.int64)
        u_end = np.zeros((B, nu), dtype=np.int64)
        u_mask = np.zeros((B, nu), dtype=np.float32)
        for k, (i, s, e, kl, kh) in enumerate(rows):
            us, ue, starts_b, enc = per_text[i]
            lo, hi = windows[k]
            byte_ids[k, :hi - lo] = enc[lo:hi]
            n_u = e - s
            u_start[k, :n_u] = starts_b[us[s:e]] - lo
            u_end[k, :n_u] = starts_b[ue[s:e]] - lo
            u_mask[k, :n_u] = 1
        for b0 in range(0, B, self.batch):
            b1 = min(b0 + self.batch, B)
            logits = self.ort.run(
                "byte_ids", byte_ids[b0:b1],
                "unit_starts", u_start[b0:b1],
                "unit_ends", u_end[b0:b1],
                "unit_mask", u_mask[b0:b1])
            for j in range(b0, b1):
                i, s, e, kl, kh = rows[j]
                ue = per_text[i][1]
                lg = logits[j - b0]
                probs = 1.0 / (1.0 + np.exp(
                    -lg[kl - s:kh - s].astype(np.float32)))
                out[i][ue[kl:kh] - 1] = probs
        return out

    def boundary_offsets(self, text_or_texts):
        single = isinstance(text_or_texts, str)
        texts = [text_or_texts] if single else list(text_or_texts)
        res = [offsets_from_probs(t, p, self.cfg.threshold)
               for t, p in zip(texts, self.char_probs(texts))]
        return res[0] if single else res


class StudentS3:
    """S3: the pilot ByteFC on ONNX, in the same offsets interface.

    Byte semantics of microsplit.model.MicroSplit.predict_proba are kept:
    window overlap >= 2 * safe, keep regions tile the byte axis, first
    window starts at byte 0, last window is followed by >= safe pad bytes.
    """

    def __init__(self, ckpt_path, onnx_path, threads: int = 2,
                 batch: int = 8, threshold: float = 0.5, inf_win: int = None):
        from .model import MicroSplit

        self.ms = MicroSplit.load(ckpt_path, threshold=threshold)
        if inf_win is not None:
            self.ms = MicroSplit(self.ms.model, threshold=threshold,
                                 inf_win=inf_win)
        self.model = self.ms.model
        self.ort = _Onnx(onnx_path, threads)
        self.batch = batch

    def predict_proba(self, text: str):
        """(candidates, probs) - identical protocol to MicroSplit."""
        from .datax import boundary_byte_offsets, char_start_bytes
        from .triggers import candidate_positions, paragraph_end_offsets

        drop = paragraph_end_offsets(text)
        cand = [p for p in candidate_positions(text) if p not in drop]
        if not cand:
            return [], np.zeros(0)
        enc = np.frombuffer(text.encode("utf-8"), dtype=np.uint8)
        starts = char_start_bytes(text)
        bb = boundary_byte_offsets(starts, cand)
        n = len(enc)
        probs = np.zeros(len(bb), dtype=np.float32)
        windows = self.ms._windows(n, self.ms.inf_win)
        safe = self.ms.safe
        for wi in range(0, len(windows), self.batch):
            batch = windows[wi: wi + self.batch]
            maxlen = max(we - ws for ws, we in batch)
            if batch[-1][1] >= n:
                maxlen = max(maxlen,
                             (batch[-1][1] - batch[-1][0]) + safe)
            xs = np.zeros((len(batch), maxlen), dtype=np.int64)
            for k, (ws, we) in enumerate(batch):
                xs[k, : we - ws] = enc[ws:we].astype(np.int64)
            logits = self.ort.run("bytes", xs)
            for k, (ws, we) in enumerate(batch):
                is_first = ws == 0
                is_last = we >= n
                lo = int(np.searchsorted(bb, ws, side="left"))
                hi = int(np.searchsorted(bb, we, side="left"))
                if hi <= lo:
                    continue
                local = bb[lo:hi] - ws
                left_ok = 0 if is_first else safe
                right_ok = (we - ws) if is_last else (we - ws) - safe
                keep = (local >= left_ok) & (local < right_ok)
                if not keep.any():
                    continue
                sel = np.flatnonzero(keep)
                q = 1.0 / (1.0 + np.exp(
                    -logits[k, local[sel]].astype(np.float32)))
                probs[lo + sel] = q
        return cand, probs

    def boundary_offsets(self, text: str) -> set[int]:
        cand, probs = self.predict_proba(text)
        cp = np.zeros(len(text), dtype=np.float32)
        if cand:
            cp[np.asarray(cand, dtype=np.int64) - 1] = probs
        return offsets_from_probs(text, cp, self.ms.threshold)
