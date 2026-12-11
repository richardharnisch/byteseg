"""Byte-level students distilled from SaT teacher targets (STATUS.md D13).

The main student family is the pilot ByteFC (``microsplit.model.ByteFC``):
a byte embedding, a 1x1 projection, a stack of residual dilated 3x1 conv
blocks (Conv -> BatchNorm -> GELU, ``h = h + blk(h)``) and a 1x1 head, one
logit per byte.  ``logit[b]`` scores "a sentence boundary sits immediately
before byte b" (the pilot's contract); a candidate at char position p
(boundary after char p-1) is read at byte ``starts[p]``, the FIRST byte of
char p - exactly ``microsplit.model.MicroSplit.predict_proba``.

Supervision (this module's extension of the pilot to dense soft targets):

- The teacher's PER-CHARACTER probability p_i = P(boundary after char i)
  is stored on the LAST byte of char i (the task rule; verified by the
  multi-byte tests for Cyrillic, CJK and Thai).  The training loss pairs
  the logit at the READOUT byte ``starts[i+1]`` = (last byte of char i) + 1
  with that stored value, so the trained logit keeps the MicroSplit meaning
  P(boundary immediately before byte starts[i+1]) = P(boundary after char i)
  and the EXISTING inference path, ONNX export and timing path are used
  unchanged.  A window therefore carries (bytes, per-byte target values,
  per-byte "last byte of a character" mask); the final boundary of a text
  (after its last character) is never supervised - like at inference, where
  the final segment end is added for free by the assembly.
- Gold UD sentences become hard targets: 1.0 at the last non-whitespace
  character of every sentence (``student_data.gold_text_and_targets``),
  then placed on bytes like any other target.  Web documents additionally
  get 1.0 forced at their collapsed paragraph-break positions (the corpus
  pipeline's ``pb`` offsets) - those are true boundaries by construction.
- Corrupted views come from ``microsplit.views`` (the benchmark's own
  corruption functions) and the clean-view targets are mapped onto them
  with the one fixed path ``student_data.map_piece_targets``
  (``views.map_clean_probs_view`` + ``spread_full``); views are drawn per
  piece i.i.d. from configurable mixing weights, exactly like the subword
  student's data builder (``student_data.build_language``).

Window sampling mirrors the pilot trainer (``train_lib.TrainCorpus``),
whose edge semantics were reviewed and pinned by
tests/test_model_correctness.py: windows inside an entry mask artificial
cuts with ``safe = (rf-1)//2``; a fraction ``edge_frac`` anchors windows at
the REAL text edges with the exact inference edge condition (text start =
row start with implicit conv padding, text end followed by >= safe pad
bytes); anchored windows supervise only boundaries whose receptive field
reaches the edge, so the loss is not distorted.

Selection sets (dev): UD dev sentences pass through
``microsplit.devsets.filter_selection_sentences`` (D14; written by run Q22)
BEFORE joining; the filter's report is returned with the pack and logged.
The filter module is imported lazily so this module works before Q22 lands
(tests monkeypatch :func:`load_selection_filter`).

Disk-backed corpus cache (Q29): :func:`build_language_windows` keeps every
viewed piece of every language in RAM (about 3 bytes per character of
arrays), which Phase 2 (81 languages, up to 20M chars each, about 8.7 GB of
arrays) cannot afford on the 7.6 GB training desktop.
:func:`build_or_load_byte_corpus_cache` writes the same per-language
entries to a cache directory - flat ``enc``/``tbytes`` uint8 arrays plus an
entries table (offset, length, language, source, view) - and
:class:`MemmapByteDoc` serves them as ``np.load(..., mmap_mode="r")``
views, so peak host RAM while building is bounded by ONE language's pieces
and :class:`ByteDistillCorpus` (UNCHANGED) samples from the memmap.  The
last-byte mask is NOT stored: it is a pure function of ``enc``
(:func:`last_byte_mask_from_enc` - a byte ends a character iff the next
byte is a UTF-8 start byte, or it is the entry's last byte), equal by
construction to :func:`byte_window_arrays`' ``lmask`` (proved by test).  A
manifest with the full data identity gates the cache: complete + matching
is reused (trainer resume, later runs with the same data and seed), a
mismatch is refused, and the manifest is written LAST and atomically so a
killed build never looks complete.

Dev scoring is the benchmark's scorer logic: per-character probabilities
through the true inference path -> threshold grid -> boundary offsets ->
non-paragraph boundary F1 via ``metrics2`` counts (``d0.counts_for_offsets``
over 10k-char units; the flat dev text has no paragraph breaks), macro over
dev languages; criterion = macro over languages of the mean over the
criterion's views (default: clean only) at the single best grid threshold.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from . import distill0 as d0
from . import student_data as sdata
from . import views as views_module
from .datax import char_start_bytes
from .model import ByteFC, MicroSplit, min_chunk, safe_margin
from .students import StudentS3, _Onnx

# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ByteStudentConfig:
    """One member of the ByteFC family.

    variant "res": ``microsplit.model.ByteFC`` EXACTLY (the pilot
    architecture; a "res"-variant checkpoint is loadable by
    ``MicroSplit.load`` and runnable by the existing timing path).

    variant "gate": the same stack with a two-sided gated residual block -
    ``h = h + GELU(BN(conv3_dilated(h))) * sigmoid(gate3_dilated(h))`` - the
    gate sees the same two-sided dilated context as the value path.  Costs
    2x the block MACs of "res"; only worth it if it is cheaper per
    accuracy point (measured on the synthetic task; see
    results/student/BYTE_STUDENT.md).
    """

    name: str = "bytefc_pilot"
    dim: int = 16
    width: int = 48
    dilations: tuple = (1, 2, 4, 8, 16, 32, 64)
    variant: str = "res"
    threshold: float = 0.5
    # variant "hash" only (D34): hashed byte n-gram embeddings (one shared
    # table of hash_buckets x hash_dim, one lookup per order and byte)
    hash_orders: tuple = ()
    hash_buckets: int = 0
    hash_dim: int = 0

    def __post_init__(self):
        if self.variant not in ("res", "gate", "hash"):
            raise ValueError(f"unknown variant {self.variant!r}")
        if not self.dilations or any(d < 1 for d in self.dilations):
            raise ValueError(f"bad dilations {self.dilations!r}")
        if self.variant == "hash":
            if (not self.hash_orders or any(int(n) < 1 for n in self.hash_orders)
                    or int(self.hash_buckets) < 2 or int(self.hash_dim) < 1):
                raise ValueError(
                    f"variant 'hash' needs hash_orders, hash_buckets >= 2 and "
                    f"hash_dim >= 1 (got {self.hash_orders!r}, "
                    f"{self.hash_buckets!r}, {self.hash_dim!r})")
            if len(self.hash_orders) > len(HASH_MULTS):
                raise ValueError(f"at most {len(HASH_MULTS)} hash orders")

    @property
    def receptive_field(self) -> int:
        rf = 1 + sum((3 - 1) * d for d in self.dilations)
        if self.variant == "hash":
            # n-grams reach n-1 bytes further LEFT; MicroSplit's margins are
            # symmetric (odd RF), so the declared field grows on both sides
            rf += 2 * (max(int(n) for n in self.hash_orders) - 1)
        return rf

    def hash_dict(self) -> dict:
        return {"hash_orders": [int(n) for n in self.hash_orders],
                "hash_buckets": int(self.hash_buckets),
                "hash_dim": int(self.hash_dim)}

    def arch_dict(self) -> dict:
        """The MicroSplit-compatible arch dict (variant-free; the hash
        variant adds its three keys, it is never MicroSplit.load-ed)."""
        d = {"dim": int(self.dim), "width": int(self.width),
             "dilations": tuple(int(d) for d in self.dilations)}
        if self.variant == "hash":
            d.update(self.hash_dict())
        return d

    def to_dict(self) -> dict:
        d = {"name": self.name, "dim": int(self.dim),
             "width": int(self.width),
             "dilations": list(int(d) for d in self.dilations),
             "variant": self.variant,
             "threshold": float(self.threshold)}
        if self.variant == "hash":
            d.update(self.hash_dict())
        return d

    @classmethod
    def from_dict(cls, doc: dict) -> "ByteStudentConfig":
        return cls(name=str(doc.get("name", "bytefc")),
                   dim=int(doc.get("dim", 16)), width=int(doc.get("width", 48)),
                   dilations=tuple(int(d) for d in
                                   doc.get("dilations", (1, 2, 4, 8, 16, 32, 64))),
                   variant=str(doc.get("variant", "res")),
                   threshold=float(doc.get("threshold", 0.5)),
                   hash_orders=tuple(int(n) for n in doc.get("hash_orders", ())),
                   hash_buckets=int(doc.get("hash_buckets", 0)),
                   hash_dim=int(doc.get("hash_dim", 0)))


def dilations_from_rf(rf: int) -> tuple:
    """Doubling dilation schedule for a receptive field 2^k - 1 (3, 7, ...,
    255, 511, ...).  The pilot's RF 255 -> (1, 2, 4, 8, 16, 32, 64)."""
    rf = int(rf)
    k = 0
    total = 1
    while total < rf:
        k += 1
        total = 2 * total + 1
    if total != rf:
        raise ValueError(
            f"receptive field {rf} is not of the form 2^k - 1; the dilation "
            f"schedule reaches {total}; pass --dilations explicitly")
    return tuple(2 ** i for i in range(k))


def per_byte_macs(cfg: ByteStudentConfig) -> int:
    """MACs per byte (the students.py convention: matmuls only, embedding
    lookups / BN / GELU / biases ignored; FLOPs = 2 * MACs).

    res:  dim*width (projection) + n_blocks * 3*width^2 + width (head).
    gate: the same plus the gate conv, i.e. n_blocks * 6*width^2.
    Cross-checked against students.bytefc_per_byte_macs for the pilot
    (49,200) in tests."""
    w = int(cfg.width)
    per_block = 3 * w * w * (2 if cfg.variant == "gate" else 1)
    macs = int(cfg.dim) * w + len(cfg.dilations) * per_block + w
    if cfg.variant == "hash":     # the hashed-feature projection; lookups free
        macs += int(cfg.hash_dim) * w
    return macs


def build_model(cfg: ByteStudentConfig, seed: int = 0) -> nn.Module:
    """Seeded construction; "res" returns the pilot ByteFC class itself."""
    torch.manual_seed(int(seed))
    if cfg.variant == "res":
        return ByteFC(dim=cfg.dim, width=cfg.width, dilations=cfg.dilations)
    if cfg.variant == "gate":
        return GatedByteFC(dim=cfg.dim, width=cfg.width,
                           dilations=cfg.dilations)
    if cfg.variant == "hash":
        return HashByteFC(dim=cfg.dim, width=cfg.width,
                          dilations=cfg.dilations,
                          hash_orders=cfg.hash_orders,
                          hash_buckets=cfg.hash_buckets,
                          hash_dim=cfg.hash_dim)
    raise ValueError(cfg.variant)


# D34: capacity through lookups.  Each byte position i gets, for every order
# n, the id of the byte n-gram ending at i (a polynomial hash over the
# shifted byte codes, reduced mod a prime after every step so int64 never
# overflows, then mixed per order into [0, hash_buckets)).  Integer ops
# only (Pad/Slice/Mul/Add/Div/Sub), so the hash runs inside the ONNX graph
# and the inference contract stays "(B, L) int64 bytes -> (B, L) logits".
HASH_PRIME = 2_147_483_629                      # prime < 2^31
HASH_MULTS = (1_000_003, 998_244_353, 1_610_612_741, 805_306_457,
              402_653_189, 201_326_611, 100_663_319, 50_331_653)


def byte_ngram_ids(x: torch.Tensor, orders, buckets: int) -> list:
    """[(B, L) int64 ids in [0, buckets)] per order for byte codes x
    (0..255; positions before the start count as code 0, real bytes as
    code + 1)."""
    xi = x + 1
    L = xi.shape[1]
    out = []
    for j, n in enumerate(orders):
        code = xi
        for k in range(1, int(n)):
            sh = torch.nn.functional.pad(xi, (k, 0))[:, :L]
            code = torch.remainder(code * 257 + sh, HASH_PRIME)
        out.append(torch.remainder(code * HASH_MULTS[j] + j, int(buckets)))
    return out


class HashByteFC(nn.Module):
    """ByteFC ("res") plus hashed byte n-gram embeddings: one shared table
    (buckets x hash_dim) looked up once per order and byte, summed, and
    projected (1x1 conv) into the residual stream before the dilated
    blocks.  Parameters cost memory, not multiply-accumulates (D34)."""

    def __init__(self, dim: int = 16, width: int = 48,
                 dilations=(1, 2, 4, 8, 16, 32, 64), hash_orders=(3, 4, 6, 8),
                 hash_buckets: int = 1 << 20, hash_dim: int = 16):
        super().__init__()
        self.dilations = tuple(dilations)
        self.dim = int(dim)
        self.width = int(width)
        self.hash_orders = tuple(int(n) for n in hash_orders)
        self.hash_buckets = int(hash_buckets)
        self.hash_dim = int(hash_dim)
        self.embed = nn.Embedding(257, dim)  # 0 = pad, bytes shifted +1
        self.proj = nn.Conv1d(dim, width, 1)
        self.hash_embed = nn.Embedding(self.hash_buckets, self.hash_dim)
        nn.init.normal_(self.hash_embed.weight, std=0.05)
        self.hproj = nn.Conv1d(self.hash_dim, width, 1)
        blocks = []
        for d in self.dilations:
            blocks.append(nn.Sequential(
                nn.Conv1d(width, width, 3, padding=d, dilation=d),
                nn.BatchNorm1d(width), nn.GELU()))
        self.blocks = nn.ModuleList(blocks)
        self.head = nn.Conv1d(width, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(self.embed(x + 1).transpose(1, 2))  # (B, W, L)
        ids = byte_ngram_ids(x, self.hash_orders, self.hash_buckets)
        e = self.hash_embed(ids[0])
        for i in ids[1:]:
            e = e + self.hash_embed(i)
        h = h + self.hproj(e.transpose(1, 2))
        for blk in self.blocks:
            h = h + blk(h)
        return self.head(h).squeeze(1)

    def receptive_field(self) -> int:
        # symmetric declaration of the (left-only) n-gram reach, see
        # ByteStudentConfig.receptive_field
        return (1 + sum((3 - 1) * d for d in self.dilations)
                + 2 * (max(self.hash_orders) - 1))


class GatedByteFC(nn.Module):
    """ByteFC with a two-sided gated residual block (see ByteStudentConfig).
    Keeps the ByteFC forward contract: (B, L) int64 byte codes -> (B, L)
    logits per byte; receptive_field() as ByteFC."""

    def __init__(self, dim: int = 16, width: int = 48,
                 dilations=(1, 2, 4, 8, 16, 32, 64)):
        super().__init__()
        self.dilations = tuple(dilations)
        self.dim = int(dim)
        self.width = int(width)
        self.embed = nn.Embedding(257, dim)  # 0 = pad, bytes shifted +1
        self.proj = nn.Conv1d(dim, width, 1)
        blocks, gates = [], []
        for d in self.dilations:
            blocks.append(nn.Sequential(
                nn.Conv1d(width, width, 3, padding=d, dilation=d),
                nn.BatchNorm1d(width), nn.GELU()))
            gates.append(nn.Conv1d(width, width, 3, padding=d, dilation=d))
        self.blocks = nn.ModuleList(blocks)
        self.gates = nn.ModuleList(gates)
        self.head = nn.Conv1d(width, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(self.embed(x + 1).transpose(1, 2))  # (B, W, L)
        for blk, gate in zip(self.blocks, self.gates):
            h = h + blk(h) * torch.sigmoid(gate(h))
        return self.head(h).squeeze(1)

    def receptive_field(self) -> int:
        return 1 + sum((3 - 1) * d for d in self.dilations)


def save_checkpoint(model: nn.Module, cfg: ByteStudentConfig, path, *,
                    threshold: float = 0.5, state_dict: dict | None = None,
                    **meta) -> None:
    """Checkpoint with the REAL architecture and its receptive field.

    "arch" holds only the MicroSplit keys (dim/width/dilations) so a
    "res" checkpoint loads through ``MicroSplit.load`` unchanged; the full
    config (variant included) is under "byte_student" and read by
    :func:`load_checkpoint`.  `state_dict` lets the caller persist a
    deep-copied snapshot (the best-dev model) that is not the live model.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sd = state_dict if state_dict is not None else model.state_dict()
    doc = {
        "model": {k: v.detach().clone() for k, v in sd.items()},
        "arch": cfg.arch_dict(),
        "byte_student": cfg.to_dict(),
        "receptive_field": int(cfg.receptive_field),
        "threshold": float(threshold),
    }
    doc.update(meta)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(doc, tmp)
    tmp.replace(path)


def load_checkpoint(path, threshold: float | None = None):
    """-> (model, cfg, meta) with the stored architecture verified."""
    st = torch.load(path, map_location="cpu", weights_only=True)
    cfg = ByteStudentConfig.from_dict(st.get("byte_student",
                                            {"name": "bytefc", **st["arch"]}))
    model = build_model(cfg, seed=0)
    model.load_state_dict(st["model"])  # shapes/keys must match exactly
    actual = int(model.receptive_field())
    stored = st.get("receptive_field")
    if stored is not None and actual != int(stored):
        raise ValueError(
            f"{path}: checkpoint declares receptive field {stored} but "
            f"the stored arch rebuilds to {actual}; refusing to run")
    meta = {k: v for k, v in st.items()
            if k not in ("model", "arch", "byte_student",
                         "receptive_field")}
    meta["threshold"] = (float(st["threshold"]) if threshold is None
                         else float(threshold))
    return model, cfg, meta


# ---------------------------------------------------------------------------
# released PyTorch weights (package_model.py --byte-checkpoint)
# ---------------------------------------------------------------------------
#: the format tag of a release ``pytorch_model.pt`` (written by
#: scripts/release/package_model.py --byte-checkpoint): the state dict,
#: the ByteStudentConfig fields as a plain dict and the threshold that
#: matches the release's student.json - primitives and tensors only, so
#: the file loads with ``torch.load(..., weights_only=True)``.
RELEASE_WEIGHTS_FORMAT = "microsplit-byte-weights/1"


def load_release_weights(path):
    """-> (model, threshold): rebuild the byte student from a release
    directory's ``pytorch_model.pt`` (package_model.py --byte-checkpoint).

    The file holds only what rebuilds the model - the state dict, the
    :class:`ByteStudentConfig` fields as a plain dict and the release
    threshold - so it loads with ``torch.load(..., weights_only=True)``
    (no pickled classes, no optimizer or RNG state).  The model comes
    back in eval mode with the state dict loaded; ``threshold`` is the
    release's threshold (wrap as ``MicroSplit(model, threshold=...`` to
    segment).  Loading needs torch, i.e. the ``[research]`` extra: the
    torch-free inference package (Segmenter/ByteSegmenter) never reads
    this file.
    """
    st = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(st, dict) \
            or st.get("format") != RELEASE_WEIGHTS_FORMAT:
        raise ValueError(
            f"{path}: not a microsplit byte-weights release file "
            f"(expected format {RELEASE_WEIGHTS_FORMAT!r})")
    cfg = ByteStudentConfig.from_dict(st["config"])
    model = build_model(cfg, seed=0)
    model.load_state_dict(st["state_dict"])   # shapes/keys must match
    model.eval()
    return model, float(st["threshold"])


# ---------------------------------------------------------------------------
# byte windows: per-byte targets, per-byte last-byte mask
# ---------------------------------------------------------------------------
def byte_window_arrays(text: str, targets_u8: np.ndarray):
    """(enc, tbytes, lmask) for one text and its per-CHARACTER uint8 targets.

    enc:     uint8 [n_bytes] UTF-8 bytes.
    tbytes:  uint8 [n_bytes]; tbytes[b] = targets_u8[i] where b is the LAST
             byte of char i (the task's placement rule), 0 elsewhere.
    lmask:   bool   [n_bytes]; True exactly at those last-byte positions.
    The supervised READOUT for the boundary after char i is byte b + 1 =
    starts[i+1] - the byte MicroSplit gathers at inference.
    """
    targets_u8 = np.asarray(targets_u8, dtype=np.uint8)
    if len(targets_u8) != len(text):
        raise ValueError(f"targets len {len(targets_u8)} != text chars "
                         f"{len(text)}")
    enc = np.frombuffer(text.encode("utf-8"), dtype=np.uint8)
    starts = char_start_bytes(text)          # (n_chars + 1,)
    if int(starts[-1]) != len(enc):
        raise AssertionError("char_start bytes != encoded length")
    last_bytes = starts[1:] - 1
    tbytes = np.zeros(len(enc), dtype=np.uint8)
    tbytes[last_bytes] = targets_u8
    lmask = np.zeros(len(enc), dtype=bool)
    lmask[last_bytes] = True
    return enc, tbytes, lmask


def readout_bytes(text: str) -> np.ndarray:
    """Byte the model reads for the boundary after each char i (starts[i+1]);
    the last entry (the final boundary) is len(enc), excluded by the sampler
    because the assembly adds the final segment end for free."""
    starts = char_start_bytes(text)
    return starts[1:]


@dataclass
class WindowSample:
    """One sampled window: bytes row [o, end) padded to `window`,
    supervised readout bytes local to the row, target values, and the
    window's placement (o/end absolute; end == n means the real text end,
    o == 0 the real text start)."""

    __slots__ = ("row", "o", "end", "n", "pos", "vals")

    def __init__(self, row, o, end, n, pos, vals):
        self.row = row
        self.o = o
        self.end = end
        self.n = n
        self.pos = pos
        self.vals = vals

    @property
    def content(self) -> int:
        return self.end - self.o

    @property
    def pad_tail(self) -> int:
        return len(self.row) - self.content


@dataclass
class ByteDoc:
    """One training entry: a viewed piece with per-byte targets."""
    name: str
    lang: str
    source: int              # sdata.SOURCE_WEB / SOURCE_GOLD
    view: str
    enc: np.ndarray          # uint8 [n]
    tbytes: np.ndarray       # uint8 [n] target values at last bytes
    lmask: np.ndarray        # bool [n] last-byte mask

    @property
    def n_bytes(self) -> int:
        return int(len(self.enc))


# ---------------------------------------------------------------------------
# window sampler (train_lib.TrainCorpus semantics, dense soft targets)
# ---------------------------------------------------------------------------
class ByteDistillCorpus:
    """Samples byte windows with the pilot's edge semantics.

    Entries are weighted by their byte count (equivalent to uniform sampling
    of a byte position over the concatenated stream, but windows never cross
    an entry).  sample() returns a WindowSample; the caller pairs the logit
    at the readout byte with the value (the value is stored at readout-1,
    the character's last byte).

    D40 ablations (both default to today's behaviour, bit-identical):
    ``target_mode="hard"`` replaces every WEB (teacher) target value at
    SAMPLING time by 1.0 (stored 255) if its probability ``tbytes/255`` is
    >= ``hard_threshold``, else 0.0 - gold entries (source gold) are
    already 0/1 and are never touched, and the stored arrays (RAM or the
    disk cache) are never modified.
    """

    def __init__(self, entries: list[ByteDoc], receptive_field: int,
                 window: int, edge_frac: float = 0.05,
                 target_mode: str = "soft", hard_threshold: float = 0.25):
        if not entries:
            raise ValueError("empty corpus")
        if target_mode not in ("soft", "hard"):
            raise ValueError(f"target_mode must be 'soft' or 'hard', "
                             f"got {target_mode!r}")
        self.target_mode = str(target_mode)
        self.hard_threshold = float(hard_threshold)
        self.entries = list(entries)
        self.safe = safe_margin(receptive_field)   # asserts rf sanity
        self.half = self.safe
        need = min_chunk(self.safe)
        if window < need:
            raise ValueError(
                f"window {window} < 8 * safe = {need} for receptive field "
                f"{receptive_field}; windows must carry a full keep-region")
        self.window = int(window)
        if not 0.0 <= edge_frac < 1.0:
            raise ValueError(f"edge_frac must be in [0, 1), got {edge_frac}")
        self.edge_frac = float(edge_frac)
        w = np.asarray([e.n_bytes for e in self.entries], dtype=np.float64)
        self.cum_w = np.cumsum(w / w.sum())
        self.total_bytes = int(w.sum())

    def sample(self, rng: np.random.Generator) -> WindowSample:
        """One window; mirrors TrainCorpus.sample_chunk, with the keep rule
        applied to the READOUT byte (the same byte inference gathers)."""
        e = int(np.searchsorted(self.cum_w, rng.random(), side="right"))
        e = min(e, len(self.entries) - 1)
        doc = self.entries[e]
        enc, tbytes, lmask = doc.enc, doc.tbytes, doc.lmask
        n = len(enc)
        W, safe, half = self.window, self.safe, self.half
        focus = None
        if rng.random() < self.edge_frac:
            if rng.random() < 0.5 or n <= W:
                o = 0
                focus = "start"
            else:
                lo = max(0, n - W + half)   # >= half padding in the row
                hi = max(lo + 1, n - safe)  # keep-region stays non-degenerate
                o = int(rng.integers(lo, hi))
                focus = "end"
        else:
            o = int(rng.integers(0, max(1, n - W)))
        end = min(n, o + W)
        row = np.zeros(W, dtype=np.uint8)
        row[: end - o] = enc[o: end]
        lb = np.flatnonzero(lmask[o: end]) + o   # last-byte positions
        local_r = lb + 1 - o                      # readout bytes, local
        # identical to the inference keep rule (real edges allowed)
        left_ok = 0 if o == 0 else safe
        right_ok = (end - o) if end >= n else (end - o) - safe
        keep = (local_r >= left_ok) & (local_r < right_ok)
        keep &= (lb + 1) < n    # final boundary: free at inference, unsupervised
        pad_tail = W - (end - o)
        if focus == "start":
            keep &= (local_r < half) | (
                (end >= n) & (local_r >= (end - o) - half) & (pad_tail >= half))
        elif focus == "end":
            assert pad_tail >= half
            keep &= (local_r >= (end - o) - half)
        sel = np.flatnonzero(keep)
        vals = tbytes[lb[sel]]
        if self.target_mode == "hard" \
                and int(doc.source) == sdata.SOURCE_WEB:
            # D40 --target-mode hard: threshold the teacher's soft
            # targets (probability = tbytes/255) to 0/1 at SAMPLING time;
            # gold entries are 0/1 already and stay unchanged, and the
            # stored arrays (RAM or the disk cache) are never touched.
            probs = vals.astype(np.float64) / 255.0
            vals = np.where(probs >= self.hard_threshold, np.uint8(255),
                            np.uint8(0))
        return WindowSample(row, o, end, n, local_r[sel].astype(np.int64),
                            vals)

    def batch(self, rng: np.random.Generator, batch: int):
        """B windows -> (xs int64 [B, W], flat readout rows (K,), flat local
        readout bytes (K,), values uint8 (K,))."""
        xs = np.zeros((batch, self.window), dtype=np.int64)
        rows: list[np.ndarray] = []
        pos: list[np.ndarray] = []
        vals: list[np.ndarray] = []
        for b in range(batch):
            s = self.sample(rng)
            xs[b] = s.row
            rows.append(np.full(len(s.pos), b, dtype=np.int64))
            pos.append(s.pos)
            vals.append(s.vals)
        flat_rows = (np.concatenate(rows) if rows else
                     np.zeros(0, dtype=np.int64))
        flat_pos = (np.concatenate(pos) if pos else
                    np.zeros(0, dtype=np.int64))
        flat_vals = (np.concatenate(vals) if vals else
                     np.zeros(0, dtype=np.uint8))
        return xs, flat_rows, flat_pos, flat_vals


def soft_bce(logits: torch.Tensor, values_u8: np.ndarray) -> torch.Tensor:
    """BCE with soft targets (value/255) over the gathered readout logits;
    one mean over every supervised position of the batch (natural ratio)."""
    import torch.nn.functional as F

    tgt = torch.from_numpy(
        np.asarray(values_u8, dtype=np.float32) / 255.0).to(logits.device)
    return F.binary_cross_entropy_with_logits(logits, tgt)


# ---------------------------------------------------------------------------
# corpus building: teacher shards + gold UD -> viewed byte windows
# ---------------------------------------------------------------------------
def iter_web_docs(targets_dir, text_shard, chars_cap: int = 0,
                  skip_fn=None):
    """Yield (doc_id, text, pb, targets_u8) for one teacher shard.

    targets_dir: a ``<shard>.targets`` dir (corpus.TargetShard; per-doc
    uint8 probabilities, one per character).  text_shard: the matching
    jsonl(.zst) shard, read through ``corpus.iter_jsonl_zst`` (never
    reimplemented); document ids must match the target store's ids.json.
    chars_cap stops AFTER the doc that crosses it (doc-aligned cap).

    skip_fn (optional, D45): called with each document's text before it
    is yielded; a truthy return DROPS the document - it is not yielded
    and its characters do NOT count toward chars_cap, so the budget is
    filled by the following documents.  The trainer's web-document
    decontamination passes the same DecontamIndex.measure check the
    sampler applies, as a skip_fn."""
    from .corpus import TargetShard, iter_jsonl_zst

    ts = TargetShard(Path(targets_dir))
    wanted = set(ts.ids)
    got: dict[str, dict] = {}
    for _i, rec in iter_jsonl_zst(Path(text_shard)):
        did = str(rec.get("id"))
        if did in wanted and did not in got:
            got[did] = rec
            if len(got) == len(wanted):
                break
    missing = sorted(wanted - set(got))
    if missing:
        raise ValueError(f"{text_shard}: no record for target ids "
                         f"{missing[:5]} (of {len(missing)} missing)")
    total = 0
    for did in ts.ids:                      # target-store order
        rec = got[did]
        text = str(rec["text"])
        tgt = np.asarray(ts.probs(ts.doc_index(did)), dtype=np.uint8)
        if len(tgt) != len(text):
            raise ValueError(
                f"{did}: targets length {len(tgt)} != text length "
                f"{len(text)} (targets are per character)")
        if skip_fn is not None and skip_fn(text):
            continue                 # dropped: not yielded, not counted
        pb = list(rec.get("pb", []) or [])
        yield did, text, pb, tgt
        total += len(text)
        if chars_cap and total >= chars_cap:
            break
    ts.close()


def force_paragraph_targets(text: str, pb, targets_u8: np.ndarray
                            ) -> tuple[np.ndarray, int]:
    """Force 1.0 (255) at collapsed paragraph breaks (the corpus pipeline's
    pb offsets, the position of the inserted separator): the boundary after
    the last non-whitespace character at or before pb-1.  True boundaries by
    construction; the pilot excluded paragraph ends as free hard boundaries
    instead, but flat web text has no paragraph marker at inference, so the
    model must learn them."""
    targets_u8 = np.asarray(targets_u8, dtype=np.uint8).copy()
    forced = 0
    for p in pb:
        k = int(p) - 1
        while k >= 0 and text[k].isspace():
            k -= 1
        if k >= 0:
            targets_u8[k] = 255
            forced += 1
    return targets_u8, forced


def build_language_windows(lang: str, web_shards: list[dict],
                           gold_files, gold_weight: float,
                           views: dict[str, float], piece_chars: int,
                           chars_cap: int, seed: int,
                           decontam_index=None,
                           web_decontam_indices=None
                           ) -> tuple[list[ByteDoc], dict]:
    """All training entries for one language (web shards + gold UD).

    Mirrors student_data.build_language: pieces are cut at whitespace
    (cut_pieces), views drawn per piece i.i.d. from the mixing weights with
    a seeded RNG, each (language, view kind) built through ONE batched
    ``views.make_views`` call, and the clean-view targets mapped onto the
    view with the one fixed path (map_piece_targets).  Gold text repeats to
    the target gold:web char ratio (floor(r) whole repetitions plus a
    seeded-Bernoulli fractional pass), exactly like the subword builder.
    Returns (entries, manifest).

    D45 decontamination.  ``decontam_index`` (a single index, as before,
    or a list) and ``web_decontam_indices`` (a list) together form the
    GOLD index set: every one of them is applied to the gold sentences
    (a sentence survives only when no index flags it;
    ``student_data.decontam_gold_sentences[_multi]``), so the dev index
    also protects the gold supervision.  ``web_decontam_indices`` alone
    is additionally applied to every WEB DOCUMENT before it is cut into
    pieces - the same ``DecontamIndex.measure(text, lang)`` call the
    sampler applies - and a document flagged by any of them is skipped,
    the char budget being filled by the following documents (as for any
    skipped document; the MAIN index is deliberately NOT among them: the
    web corpus was already filtered against it at sampling time, which
    is why the trainer passes it only as ``decontam_index``).  The drop
    is attributed to the FIRST index that flags the document; the
    per-index counts (documents and chars dropped, gold sentences
    dropped) go to manifest["web"]["decontam"] and the gold decontam
    record.  With no ``web_decontam_indices`` and a single
    ``decontam_index`` the manifest is exactly today's (no new keys), so
    default builds are unchanged.
    """
    kinds = sdata.view_kinds_order(views)
    rng = np.random.default_rng(seed)
    jobs: dict[str, list] = {k: [] for k in kinds}
    manifest: dict = {"lang": lang, "seed": seed,
                      "piece_chars": piece_chars, "chars_cap": chars_cap,
                      "views": {k: float(views[k]) for k in kinds},
                      "view_kinds": kinds, "web": {}, "gold": {}}
    web_indices = list(web_decontam_indices or [])
    if decontam_index is None:
        gold_indices = []
    elif isinstance(decontam_index, (list, tuple)):
        gold_indices = list(decontam_index)
    else:
        gold_indices = [decontam_index]
    gold_indices = gold_indices + web_indices

    # ---- web documents from the teacher shards (single capped pass:
    # count, force paragraph targets, cut pieces, draw views)
    # chars_cap is the LANGUAGE's budget across all its shards (R3 issue 5):
    # each shard gets what is left; a spent budget ends the language
    n_docs = n_chars = n_pb = 0
    cap = int(chars_cap or 0)
    skip_fn = None
    drop_docs = [0] * len(web_indices)
    drop_chars = [0] * len(web_indices)
    if web_indices:
        def skip_fn(text, _indices=tuple(web_indices),
                    _docs=drop_docs, _chars=drop_chars):
            for j, widx in enumerate(_indices):
                if widx.measure(text, lang)["contaminated"]:
                    _docs[j] += 1
                    _chars[j] += len(text)
                    return True
            return False
    for shard in web_shards or []:
        if cap > 0 and n_chars >= cap:
            break
        for did, text, pb, tgt in iter_web_docs(
                shard["targets_dir"], shard["text_shard"],
                chars_cap=(cap - n_chars) if cap > 0 else 0,
                skip_fn=skip_fn):
            n_docs += 1
            n_chars += len(text)
            tgt, forced = force_paragraph_targets(text, pb, tgt)
            n_pb += forced
            pieces = sdata.cut_pieces(text, piece_chars)
            vids = sdata.draw_views_for_pieces(len(pieces), views, kinds, rng)
            for (s, e), vid in zip(pieces, vids):
                jobs[kinds[vid]].append((sdata.SOURCE_WEB, text, s, e, tgt))
        manifest["web"].setdefault("shards", []).append(
            {"targets_dir": str(shard["targets_dir"]),
             "text_shard": str(shard["text_shard"])})
    manifest["web"].update({"docs": n_docs, "chars": n_chars,
                            "paragraph_breaks_forced": n_pb})
    if web_indices:
        manifest["web"]["decontam"] = {
            "indices": [sdata.decontam_provenance(i, pins=True)
                        for i in web_indices],
            "docs_dropped": {str(Path(i.index_dir)): drop_docs[j]
                             for j, i in enumerate(web_indices)},
            "chars_dropped": {str(Path(i.index_dir)): drop_chars[j]
                              for j, i in enumerate(web_indices)},
            "docs_dropped_total": sum(drop_docs),
            "chars_dropped_total": sum(drop_chars),
        }

    # ---- gold UD (hard labels), decontaminated, repeated to the ratio
    gold_info: dict = {"files": [str(f) for f in (gold_files or [])],
                       "weight": float(gold_weight), "sentences": 0,
                       "chars": 0, "repetitions": 0.0,
                       "decontam": {"enabled": bool(gold_indices)}}
    if gold_files:
        sents: list[str] = []
        for fp in gold_files:
            sents.extend(sdata.read_conllu_sentences(Path(fp)))
        gold_info["sentences"] = len(sents)
        if len(gold_indices) == 1:
            # today's single-index path: flat stats + that index's
            # provenance (byte-identical manifest when no web indices)
            sents, dstats = sdata.decontam_gold_sentences(sents, lang,
                                                          gold_indices[0])
            gold_info["decontam"].update(dstats)
            gold_info["decontam"].update(
                sdata.decontam_provenance(gold_indices[0]))
        elif gold_indices:
            sents, gstats = sdata.decontam_gold_sentences_multi(
                sents, lang, gold_indices)
            gold_info["decontam"].update(gstats)
        else:
            gold_info["decontam"].update({
                "sentences_read": len(sents), "dropped_exact": 0,
                "dropped_ngram": 0, "kept": len(sents)})
        gtext, gtargets = sdata.gold_text_and_targets(sents, lang)
        gold_info["chars"] = len(gtext)
        if gtext:
            # gold:web target char ratio; with no web text (a gold-only
            # ablation, like the pilot's training data) one full pass
            ratio = (gold_weight * n_chars / len(gtext)) if n_chars else 1.0
            gold_info["repetitions"] = ratio
            reps = int(ratio)
            frac = ratio - reps
            gpieces = sdata.cut_pieces(gtext, piece_chars)
            for _ in range(reps):
                gvids = sdata.draw_views_for_pieces(len(gpieces), views,
                                                    kinds, rng)
                for (s, e), vid in zip(gpieces, gvids):
                    jobs[kinds[vid]].append(
                        (sdata.SOURCE_GOLD, gtext, s, e, gtargets))
            if frac > 0:
                gvids = sdata.draw_views_for_pieces(len(gpieces), views,
                                                    kinds, rng)
                keep = rng.random(len(gpieces)) < frac
                for (s, e), vid, kp in zip(gpieces, gvids, keep):
                    if kp:
                        jobs[kinds[vid]].append(
                            (sdata.SOURCE_GOLD, gtext, s, e, gtargets))
    manifest["gold"] = gold_info

    # ---- build every view kind through ONE make_views call, then map
    entries: list[ByteDoc] = []
    counts = {k: {"entries": 0, "chars": 0} for k in kinds}
    for kind in kinds:
        kind_jobs = jobs[kind]
        if not kind_jobs:
            continue
        kind_views = views_module.make_views(
            [t[s:e] for (_src, t, s, e, _tg) in kind_jobs], kind, lang,
            skip_misaligned=True)
        for (source, t, s, e, tg), view in zip(kind_jobs, kind_views):
            if view is None:        # alignment failed: piece dropped
                counts[kind]["skipped_misaligned"] = \
                    counts[kind].get("skipped_misaligned", 0) + 1
                continue
            vtext, vtarg = sdata.map_piece_targets(t, s, e, tg, view)
            if not vtext:
                continue
            enc, tbytes, lmask = byte_window_arrays(vtext, vtarg)
            entries.append(ByteDoc(name=f"{lang}/{kind}", lang=lang,
                                    source=source, view=kind, enc=enc,
                                    tbytes=tbytes, lmask=lmask))
            counts[kind]["entries"] += 1
            counts[kind]["chars"] += len(vtext)
    manifest["counts"] = counts
    manifest["entries"] = len(entries)
    manifest["total_bytes"] = int(sum(e.n_bytes for e in entries))
    return entries, manifest


# ---------------------------------------------------------------------------
# disk-backed corpus cache (Q29): Phase 2 scale on a 7.6 GB desktop
# ---------------------------------------------------------------------------
#: Bumped when the on-disk layout or the entry encoding changes; part of
#: the cache identity, so a cache written by an older builder is refused
#: instead of silently misread.
BYTE_CORPUS_CACHE_VERSION = 1


def data_spec_sha256(spec) -> str:
    """sha256 of ``--data`` as given: the JSON FILE's bytes when the string
    is a path, else the inline string's bytes - the same rule the trainer's
    ``run_spec`` uses, so a run resumed with other data and a cache built
    from other data are refused by the SAME notion of "the data"."""
    try:
        if spec and Path(spec).is_file():
            h = hashlib.sha256()
            with open(spec, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            return h.hexdigest()
    except OSError:                 # an inline JSON string too long/unusual
        pass                       # to be a path
    return hashlib.sha256(str(spec or "").encode("utf-8")).hexdigest()


def last_byte_mask_from_enc(enc: np.ndarray) -> np.ndarray:
    """bool [n]: True exactly at the LAST byte of each character - the
    positions ``byte_window_arrays`` marks in ``lmask`` - derived from the
    UTF-8 bytes alone (nothing else is stored on disk).

    A byte b ends a character iff the NEXT byte is a character-start byte
    (not a UTF-8 continuation byte ``0b10xxxxxx``, the rule
    ``datax.char_start_bytes`` uses) or b is the entry's last byte.  Equal
    to ``byte_window_arrays(text, ...)``'s ``lmask`` for every valid UTF-8
    ``enc`` (``enc`` is always ``text.encode("utf-8")`` there); proved by
    test over Latin/Cyrillic/CJK/Thai/emoji/combining texts."""
    enc = np.asarray(enc)
    n = int(len(enc))
    m = np.empty(n, dtype=bool)
    if n:
        if n > 1:
            m[: n - 1] = (enc[1:] & np.uint8(0xC0)) != np.uint8(0x80)
        m[n - 1] = True
    return m


class MemmapByteDoc:
    """One training entry served from the corpus cache: ``enc``/``tbytes``
    are ``np.load(..., mmap_mode="r")`` slice views of the language's flat
    arrays (no copy, nothing resident but the page cache) and ``lmask`` is
    DERIVED from ``enc`` on access (:func:`last_byte_mask_from_enc`) - the
    cache stores 2 bytes per corpus byte, not 3, and no mask is ever held
    for the whole corpus.  Field-compatible with :class:`ByteDoc` for
    :class:`ByteDistillCorpus` (n_bytes, enc, tbytes, lmask); the per-access
    mask costs one small pass over the entry (entries are pieces, about
    ``piece_chars`` characters), measured negligible against the training
    step (results/student/MEMMAP_CORPUS.md)."""

    __slots__ = ("name", "lang", "source", "view", "_enc_mm", "_tb_mm",
                 "offset", "length")

    def __init__(self, name, lang, source, view, enc_mm, tbytes_mm,
                 offset: int, length: int):
        self.name = name
        self.lang = lang
        self.source = int(source)
        self.view = view
        self._enc_mm = enc_mm
        self._tb_mm = tbytes_mm
        self.offset = int(offset)
        self.length = int(length)

    @property
    def enc(self) -> np.ndarray:
        return self._enc_mm[self.offset: self.offset + self.length]

    @property
    def tbytes(self) -> np.ndarray:
        return self._tb_mm[self.offset: self.offset + self.length]

    @property
    def lmask(self) -> np.ndarray:
        return last_byte_mask_from_enc(self.enc)

    @property
    def n_bytes(self) -> int:
        return int(self.length)


def split_data_spec(data_spec: dict) -> dict[str, dict]:
    """The trainer's language split of a loaded --data spec, unchanged:
    {lang: {"web": [shards], "gold": [files], "chars": cap}}.  ``chars`` is
    the LAST web entry's value for the language (exactly today's
    build_corpus, which overwrites rather than accumulates)."""
    jobs: dict[str, dict] = {}
    for e in data_spec["web"]:
        lang = e["lang"]
        job = jobs.setdefault(lang, {"web": [], "gold": [], "chars": 0})
        job["web"].extend(e.get("shards") or [])
        job["chars"] = int(e.get("chars", 0) or 0)
    for e in data_spec["gold"]:
        lang = e["lang"]
        job = jobs.setdefault(lang, {"web": [], "gold": [], "chars": 0})
        job["gold"].extend(e.get("files") or [])
    return jobs


def corpus_cache_identity(*, data_sha256: str, views: dict[str, float],
                           moses_backend: str, piece_chars: int,
                           gold_weight: float, seed: int,
                           decontam_index,
                           web_decontam_indices=None) -> dict:
    """The cache's identity: everything the corpus build is a function of.
    A cache is reused only when this matches field for field; the Moses
    backend is in it because it changes the viewed text (D19), and the
    decontamination provenance (index directory, built_at, sha256 of its
    index.json) because it changes which gold sentences are kept.

    D45: ``decontam_index`` (single index or list) plus
    ``web_decontam_indices`` form the index set, and EVERY index's
    provenance is part of the identity - the web-document indices
    change which web documents are kept, the gold indices which gold
    sentences - so a cache built without the dev index is never reused by
    a run that asks for it (and the reverse).  Each record pins the
    index by directory, built_at, index.json sha256, PINS.sha256 sha256
    and measure rules.  With ONE gold index and no web indices the
    ``decontam`` record is exactly the pre-D45 shape (and None everywhere
    gives ``{"enabled": False}``), so default identities are unchanged.
    """
    if decontam_index is None:
        gold = []
    elif isinstance(decontam_index, (list, tuple)):
        gold = list(decontam_index)
    else:
        gold = [decontam_index]
    web = list(web_decontam_indices or [])
    gold = gold + web
    if not gold and not web:
        decontam = {"enabled": False}
    elif len(gold) == 1 and not web:
        decontam = {"enabled": True,
                    **sdata.decontam_provenance(gold[0])}
    else:
        decontam = {"enabled": True,
                    "gold_indices": [sdata.decontam_provenance(i, pins=True)
                                     for i in gold],
                    "web_indices": [sdata.decontam_provenance(i, pins=True)
                                    for i in web]}
    kinds = sdata.view_kinds_order(views)
    return {
        "builder_version": int(BYTE_CORPUS_CACHE_VERSION),
        "data_sha256": str(data_sha256),
        "views": {k: float(views[k]) for k in kinds},
        "moses_backend": str(moses_backend),
        "piece_chars": int(piece_chars),
        "gold_weight": float(gold_weight),
        "seed": int(seed),
        "decontam": decontam,
    }


class ByteCorpusCacheMismatch(RuntimeError):
    """The cache directory holds a COMPLETE cache whose manifest identity
    differs from the requested build; the caller must refuse (never
    silently rebuild over a cache that might be another run's)."""


def _lang_dir_name(lang: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", str(lang))
    if not safe:
        safe = "_"
    if safe != str(lang):
        safe += "~" + hashlib.sha1(str(lang).encode()).hexdigest()[:8]
    return safe


def _write_json_atomic(path: Path, doc: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(doc, indent=1, ensure_ascii=False),
                   encoding="utf-8")
    os.replace(tmp, path)


def _save_npy_atomic(path: Path, arr: np.ndarray) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, arr)             # file handle: no .npy suffix munging
    os.replace(tmp, path)


def _read_done_record(d: Path, identity: dict) -> dict | None:
    """The language's completion record when its done.json exists, was
    written for THIS identity and its files are all present (a killed
    build leaves none of the three true); else None -> rebuild it."""
    p = d / "done.json"
    if not p.is_file():
        return None
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    if not isinstance(doc, dict) or doc.get("identity") != identity:
        return None
    rec = doc.get("record")
    if not isinstance(rec, dict) or "lang" not in rec or "dir" not in rec:
        return None
    for f in ("enc.npy", "tbytes.npy", "entries.json"):
        if not (d / f).is_file():
            return None
    return rec


def _write_lang_cache(lang_dir: Path, lang: str, entries: list[ByteDoc],
                      manifest: dict, identity: dict) -> dict:
    """Write one language's flat arrays + entries table + done marker.

    The entries are concatenated IN BUILD ORDER (the order the in-memory
    build would hand to ByteDistillCorpus), the table records each entry's
    (offset, length, language, source, view), and every file is written
    to a tmp name and renamed - so a done marker never points at files a
    killed process could have left half-written."""
    lang_dir.mkdir(parents=True, exist_ok=True)
    if entries:
        enc_cat = np.concatenate([e.enc for e in entries])
        tb_cat = np.concatenate([e.tbytes for e in entries])
    else:
        enc_cat = np.zeros(0, dtype=np.uint8)
        tb_cat = np.zeros(0, dtype=np.uint8)
    rows = []
    off = 0
    for e in entries:
        n = int(e.n_bytes)
        rows.append({"offset": int(off), "length": n, "lang": lang,
                     "source": int(e.source), "view": e.view})
        off += n
    if off != int(len(enc_cat)) or off != int(len(tb_cat)):
        raise AssertionError("entry lengths != concatenated arrays")
    _save_npy_atomic(lang_dir / "enc.npy", enc_cat)
    _save_npy_atomic(lang_dir / "tbytes.npy", tb_cat)
    _write_json_atomic(lang_dir / "entries.json", {"lang": lang, "rows": rows})
    rec = {"lang": lang,
           "dir": lang_dir.relative_to(lang_dir.parents[1]).as_posix(),
           "entries": len(rows), "bytes": int(off), "manifest": manifest}
    _write_json_atomic(lang_dir / "done.json",
                       {"identity": identity, "lang": lang, "record": rec})
    return rec


def _load_byte_corpus_cache(cache_dir: Path, manifest_doc: dict
                            ) -> list[MemmapByteDoc]:
    """docs in EXACTLY the in-memory build's order: the manifest's language
    order (sorted, like build_corpus), each language's entries in table
    order (the build's view-kind grouping).  enc/tbytes come back as
    np.load(..., mmap_mode='r') views - one open read-only memmap per
    array, nothing resident but the entries table."""
    docs: list[MemmapByteDoc] = []
    for rec in manifest_doc["langs"]:
        d = Path(cache_dir) / rec["dir"]
        enc = np.load(d / "enc.npy", mmap_mode="r")
        tbytes = np.load(d / "tbytes.npy", mmap_mode="r")
        table = json.loads((d / "entries.json").read_text(encoding="utf-8"))
        rows = table["rows"]
        if sum(int(r["length"]) for r in rows) != int(len(enc)) \
                or int(len(enc)) != int(rec["bytes"]):
            raise RuntimeError(
                f"corpus cache entry table for {rec['lang']} does not "
                f"match its arrays ({len(rows)} rows, "
                f"{sum(int(r['length']) for r in rows)} bytes vs "
                f"{len(enc)}); the cache is damaged - remove {cache_dir} "
                "to rebuild it")
        for row in rows:
            docs.append(MemmapByteDoc(
                name=f"{rec['lang']}/{row['view']}", lang=rec["lang"],
                source=int(row["source"]), view=row["view"],
                enc_mm=enc, tbytes_mm=tbytes,
                offset=int(row["offset"]), length=int(row["length"])))
    return docs


def build_or_load_byte_corpus_cache(cache_dir, *, data_spec: dict,
                                    views: dict[str, float],
                                    piece_chars: int, gold_weight: float,
                                    seed: int, decontam_index,
                                    moses_backend: str, data_sha256: str,
                                    web_decontam_indices=None,
                                    log=print) -> tuple[list[MemmapByteDoc],
                                                        dict]:
    """The trainer's corpus, disk-backed: build language by language into
    ``cache_dir`` (peak RAM = ONE language's pieces) or reuse a complete
    cache with a matching manifest identity.

    Returns (docs, manifest): docs feed :class:`ByteDistillCorpus`
    unchanged; the manifest carries the per-language build manifests (the
    trainer's corpus_manifest.json) and the cache's identity.  A complete
    cache with a DIFFERENT identity raises :class:`ByteCorpusCacheMismatch`
    (refuse, never rebuild over it); an ABSENT manifest (no cache yet, or
    a killed build) means the cache is incomplete: languages with a
    matching done marker are kept, the rest are rebuilt, and the manifest
    is written LAST and atomically - so a killed build never leaves a
    cache that looks complete.

    D45: ``web_decontam_indices`` are applied to every web document (see
    :func:`build_language_windows`) in addition to the gold-sentence
    filtering by ``decontam_index`` + ``web_decontam_indices``; both index
    sets are part of the identity."""
    cache_dir = Path(cache_dir)
    identity = corpus_cache_identity(
        data_sha256=data_sha256, views=views, moses_backend=moses_backend,
        piece_chars=piece_chars, gold_weight=gold_weight, seed=seed,
        decontam_index=decontam_index,
        web_decontam_indices=web_decontam_indices)
    lang_jobs = split_data_spec(data_spec)
    langs = sorted(lang_jobs)
    manifest_path = cache_dir / "manifest.json"

    if manifest_path.is_file():
        try:
            stored = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            stored = None
        if isinstance(stored, dict) and stored.get("identity") is not None:
            if stored.get("complete") is not True:
                stored = None          # never completed: rebuild below
            else:
                old = stored["identity"]
                diff = sorted(k for k in set(old) | set(identity)
                              if old.get(k) != identity.get(k))
                if diff:
                    raise ByteCorpusCacheMismatch(
                        f"REFUSING to reuse the corpus cache at "
                        f"{cache_dir}: its manifest identity differs in "
                        + ", ".join(diff) + " ("
                        + "; ".join(f"{k}: {old.get(k)!r} -> "
                                    f"{identity.get(k)!r}" for k in diff)
                        + "); use a different --corpus-cache directory or "
                          f"remove {cache_dir} on purpose")
                missing = []
                for rec in stored.get("langs") or []:
                    d = cache_dir / rec["dir"]
                    for f in ("enc.npy", "tbytes.npy", "entries.json"):
                        if not (d / f).is_file():
                            missing.append(f"{rec['lang']}/{f}")
                if missing:
                    raise RuntimeError(
                        f"the corpus cache at {cache_dir} claims to be "
                        f"complete but is missing {missing[:5]} (of "
                        f"{len(missing)}); remove {cache_dir} to rebuild it")
                log(f"corpus cache: reusing {cache_dir} "
                    f"({stored.get('entries')} entries, "
                    f"{stored.get('total_bytes'):,} bytes; identity matches)")
                return _load_byte_corpus_cache(cache_dir, stored), stored

    # ---- build / complete the cache (no manifest yet: fresh or killed)
    langs_root = cache_dir / "langs"
    langs_root.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    for lang in langs:
        job = lang_jobs[lang]
        lang_dir = langs_root / _lang_dir_name(lang)
        rec = _read_done_record(lang_dir, identity)
        if rec is not None:
            log(f"  {lang}: cache hit (identity matches; kept from an "
                f"interrupted build: {rec['entries']} entries)")
            records.append(rec)
            continue
        if lang_dir.exists():
            shutil.rmtree(lang_dir)   # stale files of another identity
        t0 = time.perf_counter()
        entries, manifest = build_language_windows(
            lang, job["web"], job["gold"], gold_weight=gold_weight,
            views=views, piece_chars=piece_chars, chars_cap=job["chars"],
            seed=seed, decontam_index=decontam_index,
            web_decontam_indices=web_decontam_indices)
        manifest["build_s"] = round(time.perf_counter() - t0, 1)
        rec = _write_lang_cache(lang_dir, lang, entries, manifest, identity)
        del entries                    # free ONE language before the next
        wd = manifest["web"].get("decontam") or {}
        log(f"  {lang}: {manifest['entries']} windows, "
            f"{manifest['total_bytes']:,} bytes, "
            f"web {manifest['web'].get('docs', 0)} docs / "
            f"{manifest['web'].get('chars', 0):,} chars"
            + (f", web-decontam dropped {wd.get('docs_dropped_total', 0)} "
               f"docs / {wd.get('chars_dropped_total', 0):,} chars"
               if wd else "")
            + f", gold {manifest['gold'].get('sentences', 0)} sentences "
            f"(cached, {manifest['build_s']}s)")
        records.append(rec)
    keep = {_lang_dir_name(l) for l in langs}
    for p in langs_root.iterdir():     # language dirs of another data spec
        if p.is_dir() and p.name not in keep:
            shutil.rmtree(p, ignore_errors=True)
    manifest_doc = {
        "builder_version": int(BYTE_CORPUS_CACHE_VERSION),
        "identity": identity,
        "complete": True,
        "created_utc": datetime.now(timezone.utc).isoformat(
            timespec="seconds"),
        "langs": records,
        "entries": int(sum(r["entries"] for r in records)),
        "total_bytes": int(sum(r["bytes"] for r in records)),
    }
    _write_json_atomic(manifest_path, manifest_doc)
    log(f"corpus cache: complete at {cache_dir} "
        f"({manifest_doc['entries']} entries, "
        f"{manifest_doc['total_bytes']:,} bytes)")
    return _load_byte_corpus_cache(cache_dir, manifest_doc), manifest_doc


# ---------------------------------------------------------------------------
# selection-set filter (D14) and UD dev packs
# ---------------------------------------------------------------------------
def load_selection_filter(strict: bool = True):
    """``microsplit.devsets.filter_selection_sentences`` (D14, written by run
    Q22), imported lazily.  Returns the function or (strict=False) None."""
    try:
        from microsplit import devsets
    except ImportError as e:
        if not strict:
            return None
        raise RuntimeError(
            "microsplit.devsets is required for dev evaluation: D14 filters "
            "every selection set against the benchmark, and "
            "filter_selection_sentences is the one sanctioned reader of the "
            "benchmark files for this.  It is written by run Q22; until it "
            "lands, run with --dev-filter off (ablation only, logged) or "
            "without --dev-langs.") from e
    fn = getattr(devsets, "filter_selection_sentences", None)
    if fn is None:
        if not strict:
            return None
        raise RuntimeError(
            "microsplit.devsets exists but has no filter_selection_sentences")
    return fn


def load_dev_pack(lang: str, ud_root: Path, views=("clean", "nopunct_lower",
                                                   "moses_lower"),
                  treebank: str | None = None, filter_fn=None,
                  dev_chars: int | None = None):
    """UD dev split as a dev pack: {view: {"text", "gold"}} + provenance.

    Sentences come from the dev conllu's ``# text = ...`` metadata,
    preprocessed exactly as SaT's evaluation does (the builder's
    preprocess_sentence through views._load_builder).  Every sentence then
    passes through the D14 selection filter (``filter_fn``: the
    microsplit.devsets function; the ONLY reader of benchmark files on this
    path); its report is returned in the provenance and logged by the
    trainer.  Gold = sentence-end offsets of the KEPT sentences; corrupted
    views are built by ``views.make_views`` and the gold offsets mapped
    with the same alignment the training targets use.

    Returns (pack, provenance) or None when the treebank has no dev file
    or no sentence survives.  The benchmark TEST files are never read here.
    """
    from . import student_train

    ud_root = Path(ud_root)
    treebank = treebank or student_train.ud_treebank_for_lang(lang)
    matches = sorted((ud_root / treebank).glob("*-ud-dev.conllu"))
    if not matches:
        return None
    path = matches[0]
    preprocess = student_train._preprocess_sentence_fn()
    sents = [preprocess(s) for s in sdata.read_conllu_sentences(path)]
    sents = [s for s in sents if s]
    if not sents:
        return None
    if filter_fn is None:
        filter_fn = load_selection_filter(strict=True)
    kept, report = filter_fn(sents, lang)
    kept = [s for s in kept if s]
    if not kept:
        return None
    separator = "" if lang in sdata.NO_SPACE_JOIN_LANGS else " "
    text = separator.join(kept)
    if dev_chars and len(text) > dev_chars:
        text = text[:dev_chars]
    gold = student_train._sentence_end_offsets(kept, separator)
    gold = [g for g in gold if g <= len(text)]
    views = [v for v in views if v in views_module.VIEW_KINDS]
    if "clean" not in views:
        views = ["clean"] + views
    pack: dict = {}
    for kind in views:
        if kind == "clean":
            pack["clean"] = {"text": text, "gold": gold}
            continue
        v = views_module.make_views([text], kind, lang)[0]
        pack[kind] = {"text": v.text,
                      "gold": d0.map_offsets_clean_to_corr(gold, v,
                                                           len(text))}
    provenance = {
        "lang": lang, "treebank": treebank, "file": str(path),
        "sentences_read": len(sents), "sentences_kept": len(kept),
        "filter": report, "chars": len(text), "separator": separator,
        "views": list(pack.keys()),
    }
    return pack, provenance


# ---------------------------------------------------------------------------
# inference (the true MicroSplit path, device-aware)
# ---------------------------------------------------------------------------
def byte_predict_proba(ms: MicroSplit, text: str, batch_windows: int = 8,
                      inf_win: int | None = None):
    """``MicroSplit.predict_proba`` semantics (candidates + probabilities)
    with the batch moved to the model's device, so dev evaluation runs on
    the training device (CPU or CUDA fp32).  Asserted equal to
    MicroSplit.predict_proba on CPU by tests."""
    from .datax import boundary_byte_offsets
    from .triggers import candidate_positions, paragraph_end_offsets

    win = int(inf_win) if inf_win is not None else ms.inf_win
    assert win >= ms.min_inf_win
    drop = paragraph_end_offsets(text)
    cand = [p for p in candidate_positions(text) if p not in drop]
    if not cand:
        return [], np.zeros(0)
    enc = np.frombuffer(text.encode("utf-8"), dtype=np.uint8)
    starts = char_start_bytes(text)
    bb = boundary_byte_offsets(starts, cand)
    n = len(enc)
    probs = np.zeros(len(bb), dtype=np.float32)
    device = next(ms.model.parameters()).device
    windows = ms._windows(n, win)
    ms.model.eval()
    with torch.no_grad():
        for wi in range(0, len(windows), batch_windows):
            batch = windows[wi: wi + batch_windows]
            maxlen = max(we - ws for ws, we in batch)
            if batch[-1][1] >= n:
                maxlen = max(maxlen, (batch[-1][1] - batch[-1][0]) + ms.safe)
            xs = torch.zeros((len(batch), maxlen), dtype=torch.int64)
            for k, (ws, we) in enumerate(batch):
                xs[k, : we - ws] = torch.from_numpy(
                    enc[ws:we].astype(np.int64))
            logits = ms.model(xs.to(device))
            logits = logits.float().cpu()
            for k, (ws, we) in enumerate(batch):
                is_first = ws == 0
                is_last = we >= n
                lo = int(np.searchsorted(bb, ws, side="left"))
                hi = int(np.searchsorted(bb, we, side="left"))
                if hi <= lo:
                    continue
                local = bb[lo:hi] - ws
                left_ok = 0 if is_first else ms.safe
                right_ok = (we - ws) if is_last else (we - ws) - ms.safe
                keep = (local >= left_ok) & (local < right_ok)
                if not keep.any():
                    continue
                sel = np.flatnonzero(keep)
                q = torch.sigmoid(
                    logits[k, torch.from_numpy(local[sel])]).numpy()
                probs[lo + sel] = q
    return cand, probs


def dev_char_probs(ms: MicroSplit, text: str) -> np.ndarray:
    """Per-character probabilities [len(text)] at candidate positions (0
    elsewhere) - the input the dev scorer thresholds."""
    cand, probs = byte_predict_proba(ms, text)
    cp = np.zeros(len(text), dtype=np.float32)
    if cand:
        cp[np.asarray(cand, dtype=np.int64) - 1] = probs
    return cp


# ---------------------------------------------------------------------------
# dev scoring: the benchmark's scorer logic (non-paragraph boundary F1)
# ---------------------------------------------------------------------------
THRESHOLD_GRID = [round(0.05 * k, 2) for k in range(1, 20)]  # 0.05..0.95


def pack_grid_f1(ms: MicroSplit, pack: dict, grid=THRESHOLD_GRID) -> dict:
    """{view: {"chars", "f1_by_threshold"}} for one dev pack.

    Predictions: per-char probs through the true inference path ->
    ``d0.boundary_offsets(probs, thr)`` (the student dev convention used by
    the G0c arms and the subword trainer).  Counts: non-paragraph boundary
    F1 per 10k-char unit (``d0.counts_for_offsets`` -> metrics2 NONPARA),
    the benchmark's scorer logic.
    """
    from .metrics2 import f1_from_counts

    res = {}
    for view, entry in pack.items():
        text = entry["text"]
        cp = dev_char_probs(ms, text)
        f1s = []
        for thr in grid:
            pred = d0.boundary_offsets(cp, thr)
            tp, fp, fn = d0.counts_for_offsets(pred, entry["gold"],
                                               len(text))
            f1s.append(float(f1_from_counts(tp, fp, fn)))
        res[view] = {"chars": len(text), "f1_by_threshold": f1s}
    return res


def dev_criterion(per_lang_grid: dict, criterion_views: list[str],
                  grid=THRESHOLD_GRID) -> dict:
    """Macro over dev languages of the mean over `criterion_views` of the
    view F1, at the SINGLE best threshold of the grid (the selection
    criterion; the argmax threshold is exported with the model)."""
    if not per_lang_grid:
        raise ValueError("no dev languages")
    per_thr = []
    for ti in range(len(grid)):
        vals = []
        for lang, views in per_lang_grid.items():
            f1s = [views[v]["f1_by_threshold"][ti] for v in criterion_views
                   if v in views]
            if not f1s:
                raise ValueError(
                    f"{lang}: none of the criterion views {criterion_views} "
                    f"present (pack has {sorted(views)})")
            vals.append(float(np.mean(f1s)))
        per_thr.append(float(np.mean(vals)))
    best_i = int(np.argmax(per_thr))
    return {"criterion": per_thr[best_i], "threshold": grid[best_i],
            "criterion_by_threshold": per_thr, "threshold_grid": list(grid),
            "criterion_views": list(criterion_views)}


def evaluate_dev(ms: MicroSplit, packs: dict, criterion_views: list[str],
                 grid=THRESHOLD_GRID) -> dict:
    """Full dev evaluation over {lang: pack}: per-lang per-view grid F1 plus
    the combined criterion (JSON-ready)."""
    per_lang = {lang: pack_grid_f1(ms, pack, grid=grid)
                for lang, pack in packs.items()}
    crit = dev_criterion(per_lang, criterion_views, grid=grid)
    sel_i = grid.index(crit["threshold"])
    summary = {}
    for lang, views in per_lang.items():
        for view, r in views.items():
            f1s = r["f1_by_threshold"]
            summary[f"{lang}/{view}"] = {
                "best_f1": float(max(f1s)),
                "f1_at_selected_threshold": f1s[sel_i],
                "chars": r["chars"]}
    return {"per_lang": per_lang, **crit,
            "views_summary": summary, "grid": list(grid)}


# ---------------------------------------------------------------------------
# ONNX end-to-end student (the existing timing path, any variant)
# ---------------------------------------------------------------------------
class OnnxByteStudent(StudentS3):
    """The StudentS3 timing path (microsplit.students) for a model instance
    instead of a MicroSplit-loadable checkpoint, so any variant (including
    the gated one) times through the identical code.  predict_proba and
    boundary_offsets are StudentS3's own methods (inherited); only
    construction differs: no checkpoint round-trip, no MicroSplit.load
    restriction."""

    def __init__(self, ms: MicroSplit, onnx_path, threads: int = 2,
                 batch: int = 8):
        self.ms = ms
        self.ort = _Onnx(onnx_path, threads)
        self.batch = batch
