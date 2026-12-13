"""Student architectures, their ONNX export, and end-to-end ONNX inference.

Every student uses the SAME vectorized post-processing as the SaT
pipeline (byteseg.research.fastinfer.offsets_from_probs).  In this
repository S1 is only timed, with random weights (speed does not depend
on the weights); it is not trained here.  S3, the byte-level ByteFC
family, is the trained and released student.

S1 - deep-narrow subword transformer (LocalSubwordTransformer)
    XLM-R tokenizer (250k vocab), embedding table at width d,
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

S3 - the byte-level ByteFC (byteseg.research.model.ByteFC), exported to
    ONNX and wrapped in the same offsets interface.  StudentS3 is the
    inference path of every byte student (byte_student.OnnxByteStudent
    subclasses it; byteseg.segmenter re-implements it without torch).

Analytic compute (the *_macs functions) counts matmuls only (projections
4*d^2, attention QK^T+AV 2*S*d with S = the window W, FFN 2*d*ffn,
classifier d per position); embedding lookups, LayerNorm, softmax, GELU
and biases are ignored; FLOPs = 2 * MACs.  Chunks run as padded rows
(static shapes), so the padded count is n_chunks * C - the same
convention SaT's table uses; content counts are also provided.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .fastinfer import get_tokenizer, offsets_from_probs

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


def local_chunk_plan(n: int, chunk: int, window: int):
    """One-pass chunking with full local context (the S1 scheme, over
    tokens).

    Returns [(start, end, keep_lo, keep_hi), ...] for the token axis [0, n):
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


# ===========================================================================
# S3: ByteFC (byteseg.research.model) wrapped for the same interface
# ===========================================================================
def bytefc_per_byte_macs(dim: int, width: int, dilations: tuple) -> int:
    return dim * width + len(dilations) * (3 * width * width) + width


# ===========================================================================
# analytic compute (matmul MACs per position; FLOPs = 2 * MACs)
# ===========================================================================
def _per_position_per_layer_macs(d: int, ffn: int, s_mean: float) -> int:
    """Q/K/V/O projections 4d^2 + attention QK^T + AV 2*S*d + FFN 2*d*ffn."""
    return 4 * d * d + 2 * s_mean * d + 2 * d * ffn


def s1_per_token_macs(cfg: S1Config) -> int:
    return (cfg.layers * _per_position_per_layer_macs(
        cfg.d_model, cfg.ffn, cfg.window) + cfg.d_model)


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


def export_bytefc_onnx(model, path) -> None:
    """model: a byteseg.research.model.ByteFC in eval mode."""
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


class StudentS3:
    """S3: a ByteFC-family model on ONNX, in the same offsets interface.

    Runs the window plan of byteseg.research.model.ByteScorer: window
    overlap >= 2 * safe, keep regions tile the byte axis, first window
    starts at byte 0, last window is followed by >= safe pad bytes.
    """

    def __init__(self, ckpt_path, onnx_path, threads: int = 2,
                 batch: int = 8, threshold: float = 0.5, inf_win: int = None):
        from .model import ByteScorer

        self.ms = ByteScorer.load(ckpt_path, threshold=threshold)
        if inf_win is not None:
            self.ms = ByteScorer(self.ms.model, threshold=threshold,
                                 inf_win=inf_win)
        self.model = self.ms.model
        self.ort = _Onnx(onnx_path, threads)
        self.batch = batch

    def predict_proba(self, text: str):
        """(candidate char offsets, boundary probabilities), one per
        candidate (paragraph ends excluded)."""
        from ..datax import boundary_byte_offsets, char_start_bytes
        from ..triggers import candidate_positions, paragraph_end_offsets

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
