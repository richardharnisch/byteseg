"""Microsplit v2: fully-convolutional byte-level boundary scorer.

The model runs a dilated-residual conv stack over the raw UTF-8 byte stream
and emits one logit per byte position: `logit[b]` scores "a sentence boundary
sits immediately before byte b". Candidate positions (terminal punctuation /
word gaps) have their boundary byte `b = starts[p]` (the first byte of the
char after the candidate), so prediction is a simple gather. One forward
pass labels every candidate in a chunk - no per-candidate windowing.

This fixes the v1 defect (global max/mean pooling destroyed position
information: windows around positives and neighboring negatives pooled to
the same features, so the model could only learn the class prior).

Correctness invariants (v3; see tests/test_model_correctness.py):

1. Checkpoints store the REAL architecture and its receptive field, and
   `MicroSplit.load` refuses to run when the stored receptive field does not
   match the rebuilt model. (v2 saved a hard-coded `arch` dict; conv weight
   shapes do not depend on dilation, so a checkpoint trained with different
   dilations silently loaded and ran with the default RF-255.)

2. Every inference margin is derived from the model's receptive field:
       half = (rf - 1) // 2
       safe    >= half        readouts must be this far from an artificial window edge
       overlap >= 2 * safe     adjacent windows' keep-regions tile the text without a gap
       min_inf_win = overlap + MIN_WINDOW_STRIDE
       chunk   >= 8 * safe     (training; src/microsplit/train_lib.py)
   The v2 constants (SAFE_MARGIN 256, INF_OVERLAP 512, CHUNK 2048) were only
   valid for the default RF-255 model; with dilations up to 256 (RF 1023)
   they produced window-dependent probabilities (up to ~0.05 off).

3. Training must score candidates near REAL text edges, exactly as the
   inference path scores them; only artificial chunk cuts are masked
   (implemented in train_lib.py). The two text edges have two FIXED
   semantics, both matching what the v2 checkpoint always saw in training
   chunks and inference batches:
   - text START: the first window/chunk row begins at byte 0 of the text
     (implicit conv zero padding before it);
   - text END: >= `safe` explicit pad bytes (code 0) always follow the text
     (v2 left this to the accidental batch maxlen; when that ran shorter
     than the receptive field, end probabilities became window-dependent -
     pinned by the window-invariance test).

4. Timing uses time.perf_counter over the full path string -> boundary
   offsets, candidate extraction and paragraph-end assembly included
   (`MicroSplit.benchmark`).
"""

from __future__ import annotations

import statistics
import time

import numpy as np
import torch
import torch.nn as nn

# minimum advance between consecutive inference windows, in bytes
MIN_WINDOW_STRIDE = 64

# legacy v2 constants, kept ONLY so that frozen v2 scripts keep importing them
# (scripts/train_micro.py imports CHUNK; scripts/export_onnx.py hard-codes the
# others against the RF-255 checkpoint). New code must derive margins from the
# model with safe_margin()/inf_overlap()/min_inf_win()/min_chunk() below.
INF_WIN = 65_536
INF_OVERLAP = 512
SAFE_MARGIN = 256  # >= receptive field; readouts must be this far from a window edge
CHUNK = 2048


def safe_margin(receptive_field: int) -> int:
    """Half the receptive field: the distance a readout must keep from an
    artificial window/chunk edge.

    The logit at byte p is a function of input bytes [p - half, p + half]
    exactly (kernel 3, dilated, RF odd). Inside the margin that context
    would fall outside the window and become FAKE: implicit zero padding
    where the real text continues, or a chunk cut.
    """
    rf = int(receptive_field)
    half = (rf - 1) // 2
    if half < 1:
        raise ValueError(f"degenerate receptive field {rf} (must be >= 3)")
    assert 2 * half + 1 == rf, "receptive field must be odd"
    assert half >= (rf - 1) // 2
    return half


def inf_overlap(safe: int) -> int:
    """Window overlap that lets adjacent keep-regions tile the byte axis.

    Window k keeps [ws_k + safe, we_k - safe); the next window's keep-region
    starts at ws_{k+1} + safe = ws_k + win - overlap + safe. No gap and no
    double-scored byte requires overlap >= 2 * safe (equality is flush).
    """
    ov = 2 * int(safe)
    assert ov >= 2 * safe
    return ov


def min_inf_win(safe: int) -> int:
    """Smallest legal inference window: the overlap plus a minimum stride."""
    return inf_overlap(safe) + MIN_WINDOW_STRIDE


def min_chunk(safe: int) -> int:
    """Smallest training chunk: comfortably more context than one keep-region."""
    return 8 * int(safe)


class ByteFC(nn.Module):
    def __init__(self, dim: int = 16, width: int = 48,
                 dilations=(1, 2, 4, 8, 16, 32, 64)):
        super().__init__()
        self.dilations = tuple(dilations)
        self.dim = int(dim)
        self.width = int(width)
        self.embed = nn.Embedding(257, dim)  # 0 = pad, bytes shifted +1
        self.proj = nn.Conv1d(dim, width, 1)
        blocks = []
        for d in self.dilations:
            blocks.append(
                nn.Sequential(
                    nn.Conv1d(width, width, 3, padding=d, dilation=d),
                    nn.BatchNorm1d(width),
                    nn.GELU(),
                )
            )
        self.blocks = nn.ModuleList(blocks)
        self.head = nn.Conv1d(width, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L) int64 byte codes (0 = pad)
        h = self.proj(self.embed(x + 1).transpose(1, 2))  # (B, W, L)
        for blk in self.blocks:
            h = h + blk(h)  # residual
        return self.head(h).squeeze(1)  # (B, L) logits per byte

    def receptive_field(self) -> int:
        return 1 + sum((3 - 1) * d for d in self.dilations)


def save_checkpoint(model: ByteFC, path, *, threshold: float = 0.5,
                    state_dict: dict | None = None, **meta) -> None:
    """Save with the REAL architecture and its receptive field (fix 1).

    `state_dict` lets the caller persist a deep-copied snapshot (e.g. the
    best-dev model) that is not the live training model.
    """
    arch = {"dim": int(model.dim), "width": int(model.width),
            "dilations": tuple(int(d) for d in model.dilations)}
    state = {
        "model": {k: v.detach().clone() for k, v in
                  (state_dict if state_dict is not None
                   else model.state_dict()).items()},
        "arch": arch,
        "receptive_field": int(model.receptive_field()),
        "threshold": float(threshold),
    }
    state.update(meta)
    torch.save(state, path)


class MicroSplit:
    """Inference wrapper: text -> (candidate char offsets, boundary probs).

    All margins are derived per instance from the wrapped model's receptive
    field, so every architecture runs with correct window coverage (the v2
    hard-coded constants only matched the default RF-255 model).
    """

    def __init__(self, model: ByteFC, threshold: float = 0.5,
                 inf_win: int | None = None):
        self.model = model
        self.threshold = threshold
        self.receptive_field = int(model.receptive_field())
        self.safe = safe_margin(self.receptive_field)
        self.overlap = inf_overlap(self.safe)
        self.min_inf_win = min_inf_win(self.safe)
        self.inf_win = (int(inf_win) if inf_win is not None
                        else max(INF_WIN, self.min_inf_win))
        # margins must satisfy the derived relations (fix 2)
        assert self.safe >= (self.receptive_field - 1) // 2
        assert self.overlap >= 2 * self.safe
        assert self.inf_win >= self.min_inf_win, (
            f"inf_win {self.inf_win} < minimum {self.min_inf_win} "
            f"(rf {self.receptive_field}, safe {self.safe})")

    def _windows(self, n: int, inf_win: int) -> list[tuple[int, int]]:
        windows: list[tuple[int, int]] = []
        s = 0
        while True:
            we = min(s + inf_win, n)
            windows.append((s, we))
            if we >= n:
                break
            s += inf_win - self.overlap
        return windows

    def predict_proba(self, text: str, batch_windows: int = 8,
                      inf_win: int | None = None):
        """Candidate char offsets + boundary probabilities.

        Each candidate is scored in exactly one window whose keep-region
        [ws + safe, we - safe) contains its boundary byte; the first window
        extends to the real text start (row byte 0 = text byte 0) and the
        last window extends to the real text end with >= safe explicit pad
        bytes after it. Every readout therefore sees the same real-or-pad
        bytes around it in every windowing - the output is window-invariant
        (tests/test_model_correctness.py) and matches what training scores
        (train_lib.TrainCorpus).
        """
        from .datax import boundary_byte_offsets, char_start_bytes
        from .triggers import candidate_positions, paragraph_end_offsets

        win = int(inf_win) if inf_win is not None else self.inf_win
        assert win >= self.min_inf_win, (
            f"inf_win {win} < minimum {self.min_inf_win} "
            f"(rf {self.receptive_field}, safe {self.safe})")

        drop = paragraph_end_offsets(text)
        cand = [p for p in candidate_positions(text) if p not in drop]
        if not cand:
            return [], np.zeros(0)
        enc = np.frombuffer(text.encode("utf-8"), dtype=np.uint8)
        starts = char_start_bytes(text)  # (n_chars+1,)
        bb = boundary_byte_offsets(starts, cand)  # (N,) boundary bytes, sorted
        n = len(enc)
        probs = np.zeros(len(bb), dtype=np.float32)

        windows = self._windows(n, win)
        self.model.eval()
        with torch.no_grad():
            for wi in range(0, len(windows), batch_windows):
                batch = windows[wi: wi + batch_windows]
                maxlen = max(we - ws for ws, we in batch)
                # Edge semantics (must equal the training condition exactly):
                # - text START is the row start: byte 0 of the first window
                #   sits at position 0 of the tensor, so candidates near the
                #   start see implicit conv zero padding (v2 semantics, the
                #   one the old checkpoint was trained with).
                # - text END is followed by >= safe explicit pad bytes in the
                #   last window's row, so candidates near the end see the same
                #   pad-byte condition in EVERY windowing. The v2 code left
                #   that to the accidental batch maxlen, which could be
                #   shorter than the receptive field -> window-dependent
                #   probabilities; that is the bug the invariance test pins.
                if batch[-1][1] >= n:
                    maxlen = max(maxlen, (batch[-1][1] - batch[-1][0]) + self.safe)
                xs = torch.zeros((len(batch), maxlen), dtype=torch.int64)
                for k, (ws, we) in enumerate(batch):
                    xs[k, : we - ws] = torch.from_numpy(enc[ws:we].astype(np.int64))
                logits = self.model(xs)  # (B, maxlen)
                for k, (ws, we) in enumerate(batch):
                    is_first = ws == 0          # real text start: padding is true edge
                    is_last = we >= n           # real text end: padding is true edge
                    lo = int(np.searchsorted(bb, ws, side="left"))
                    hi = int(np.searchsorted(bb, we, side="left"))
                    if hi <= lo:
                        continue
                    local = bb[lo:hi] - ws
                    left_ok = 0 if is_first else self.safe   # artificial cuts
                    right_ok = (we - ws) if is_last else (we - ws) - self.safe
                    keep = (local >= left_ok) & (local < right_ok)
                    if not keep.any():
                        continue
                    sel = np.flatnonzero(keep)
                    q = torch.sigmoid(logits[k, torch.from_numpy(local[sel])]).numpy()
                    probs[lo + sel] = q
        return cand, probs

    def boundaries(self, text: str, batch_windows: int = 8) -> set[int]:
        from .triggers import paragraph_end_offsets

        cand, probs = self.predict_proba(text, batch_windows=batch_windows)
        preds = {p for p, q in zip(cand, probs) if q >= self.threshold}
        return preds | paragraph_end_offsets(text)

    def benchmark(self, text: str, warmup: int = 1, repeats: int = 3,
                  batch_windows: int = 8) -> dict:
        """End-to-end timing, string -> boundary offsets (PLAN.md protocol).

        time.perf_counter (monotonic, high-resolution; v2 benchmark scripts
        used time.time), warm-up, `repeats` repetitions, median. The timed
        path is boundaries(): candidate extraction, windowed scoring,
        thresholding AND paragraph-end assembly are all inside the timed
        region.
        """
        for _ in range(max(1, warmup)):
            self.boundaries(text, batch_windows=batch_windows)
        times = []
        out: set[int] = set()
        n = len(text)
        for _ in range(repeats):
            t0 = time.perf_counter()
            out = self.boundaries(text, batch_windows=batch_windows)
            times.append(time.perf_counter() - t0)
        med = float(statistics.median(times))
        return {
            "times_s": [float(t) for t in times],
            "median_s": med,
            "chars": n,
            "chars_per_s": (n / med) if med > 0 else None,
            "repeats": len(times),
            "n_offsets": len(out),
        }

    def save(self, path, **meta) -> None:
        save_checkpoint(self.model, path, threshold=self.threshold, **meta)

    @classmethod
    def load(cls, path, threshold: float = 0.5):
        """Load a checkpoint and rebuild EXACTLY the stored architecture.

        New-format checkpoints record `receptive_field`; if the rebuilt model
        disagrees with the stored value, loading raises (fix 1). Old v2
        checkpoints (no `receptive_field` key) are accepted unchanged for
        backward compatibility - their hard-coded arch is all we know.
        """
        state = torch.load(path, map_location="cpu", weights_only=True)
        model = ByteFC(**state.get("arch", {}))
        model.load_state_dict(state["model"])  # shapes/keys must match exactly
        stored_rf = state.get("receptive_field")
        if stored_rf is not None:
            actual = int(model.receptive_field())
            if actual != int(stored_rf):
                raise ValueError(
                    f"{path}: checkpoint declares receptive field "
                    f"{stored_rf} but the stored arch {state['arch']} "
                    f"rebuilds to {actual}; refusing to run a checkpoint "
                    f"whose architecture does not match its metadata")
        return cls(model, threshold=float(state.get("threshold", threshold)))
