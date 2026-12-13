"""Fully convolutional byte-level boundary scorer (ByteFC) and its
window plan (ByteScorer).

The model runs a dilated-residual conv stack over the raw UTF-8 byte stream
and emits one logit per byte position: `logit[b]` scores "a sentence boundary
sits immediately before byte b". Candidate positions (terminal punctuation /
word gaps) have their boundary byte `b = starts[p]` (the first byte of the
char after the candidate), so prediction is a simple gather. One forward
pass labels every candidate in a chunk - no per-candidate windowing.

Per-byte logits keep position information: a classifier that pools a
window around each candidate (global max/mean pooling) maps a positive
and its neighbouring negatives to nearly the same features and can only
learn the class prior.

Correctness invariants:

1. Checkpoints store the REAL architecture and its receptive field
   (byte_student.save_checkpoint), and `ByteScorer.load` refuses to run when the stored receptive field does not
   match the rebuilt model. (Conv weight shapes do not depend on the
   dilation, so without this check a checkpoint trained with other
   dilations would load silently and run with the wrong receptive field.)

2. Every inference margin is derived from the model's receptive field:
       half = (rf - 1) // 2
       safe    >= half        readouts must be this far from an artificial window edge
       overlap >= 2 * safe     adjacent windows' keep-regions tile the text without a gap
       min_inf_win = overlap + MIN_WINDOW_STRIDE
       chunk   >= 8 * safe     (training chunks; min_chunk)
   Fixed margins are valid for one receptive field only; margins that are
   too small for the model make the probabilities depend on the windowing.

3. Training must score candidates near REAL text edges, exactly as the
   inference path scores them; only artificial chunk cuts are masked
   (implemented in byte_student.ByteDistillCorpus). The two text edges
   have two FIXED semantics, the same in training chunks and inference
   batches:
   - text START: the first window/chunk row begins at byte 0 of the text
     (implicit conv zero padding before it);
   - text END: >= `safe` explicit pad bytes (code 0) always follow the text
     (otherwise the batch's longest row decides the padding; when that is
     shorter than the receptive field, the probabilities near the end
     depend on the windowing).

The inference paths that apply this plan are students.StudentS3 (ONNX),
byte_student.byte_predict_proba (torch, for dev evaluation during
training) and byteseg.segmenter (numpy + ONNX Runtime, the package).
"""

from __future__ import annotations

import torch
import torch.nn as nn

# minimum advance between consecutive inference windows, in bytes
MIN_WINDOW_STRIDE = 64

# the default inference window in bytes (ByteScorer's inf_win); derive
# every margin from the model with safe_margin()/inf_overlap()/
# min_inf_win()/min_chunk() below
INF_WIN = 65_536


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


class ByteScorer:
    """The window plan of a ByteFC-family model, with the model and its
    threshold.

    All margins (safe, overlap, min_inf_win, inf_win) are derived per
    instance from the wrapped model's receptive field, so every
    architecture runs with correct window coverage (invariant 2).  Each
    candidate is scored in exactly one window whose keep-region
    [ws + safe, we - safe) contains its boundary byte; the first window
    starts at the real text start and the last one ends at the real text
    end, followed by >= safe pad bytes (invariant 3).  The inference
    paths named in the module docstring read the plan from here.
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
        # margins must satisfy the derived relations (invariant 2)
        assert self.safe >= (self.receptive_field - 1) // 2
        assert self.overlap >= 2 * self.safe
        assert self.inf_win >= self.min_inf_win, (
            f"inf_win {self.inf_win} < minimum {self.min_inf_win} "
            f"(rf {self.receptive_field}, safe {self.safe})")

    def _windows(self, n: int, inf_win: int) -> list[tuple[int, int]]:
        """(start, end) byte windows: starts at 0, steps inf_win - overlap,
        the last window ends at n."""
        windows: list[tuple[int, int]] = []
        s = 0
        while True:
            we = min(s + inf_win, n)
            windows.append((s, we))
            if we >= n:
                break
            s += inf_win - self.overlap
        return windows

    @classmethod
    def load(cls, path, threshold: float = 0.5):
        """Load a checkpoint and rebuild EXACTLY the stored architecture.

        Checkpoints that record `receptive_field` are checked: if the
        rebuilt model disagrees with the stored value, loading raises
        (invariant 1). Checkpoints without the key (the first format) load
        without the check - their stored arch is all there is.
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
