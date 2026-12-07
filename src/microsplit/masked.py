"""Masked-context scoring: boundary probability from a controlled visible
window of L bytes left and R bytes right of the candidate (RQ1/RQ2 of
PLAN.md). One candidate per forward pass; the model sees NOTHING outside
[t-L, t+R).

Buffer layout and readout (the invariant this module guarantees):

- The architecture is a ByteFC (the same dilated residual byte CNN as the
  dense model), by default with dilations (1, 2, 4, 8, 16, 32, 64, 128,
  256, 512, 1): sum = 1024, receptive field 2049, half = (rf-1)//2 = 1024.
- half >= L_max = 1024 (and >= R_max = 256), so the leftmost visible byte
  t-L lies exactly at the receptive-field boundary and L = 1024 is fully
  used.
- Every example is a fixed byte buffer of length buf = 2*half + 1 = 2049.
  Readout index q = half = 1024. Buffer index i holds text byte (t + i - q).
  The readout's whole receptive field [q - half, q + half] = [0, buf-1] lies
  INSIDE the buffer: every byte the logit can see is either a visible
  window byte or an explicit pad byte (code 0). No implicit conv padding
  participates in any readout (deviating buffers would silently mix the
  two; that is why the buffer carries the extra (half - L_max) +
  (half - R_max) margin bytes of pad).
- The candidate's logit is logits[q]: ByteFC's logits[i] mean "a boundary
  sits immediately before the byte at index i"; buffer index q == text byte
  t, so logits[q] scores the boundary immediately before t.
- Why the readout is CORRECT FOR R = 0: the visible window is [t-L, t), so
  buffer index q - which would hold byte t - is a pad byte, and all real
  bytes sit at indices < q. The logit at q can only depend on bytes at
  indices <= q, i.e. exactly on what R = 0 permits: the byte AT the
  boundary and everything after it are invisible, and the position being
  scored (before byte t) is anchored by the index, not by the byte's value.

Sampling and calibration:

- Training examples are drawn at a documented positive rate pos_frac
  (default 0.25, i.e. positives oversampled ~4.4x over the natural ~5.7%
  rate for signal); at evaluation the logit is corrected for that prior
  shift: logit_nat = logit - log(pos_frac / (1 - pos_frac)), and the
  corrected probability is compared to the threshold.
- Bytes of the visible window that fall outside the text (candidate nearer
  than L bytes to the text start, or R bytes to the end) are pad too: the
  masked protocol defines its own self-contained input, so a short-context
  candidate is represented the same way at every (L, R). This is a stated
  deviation from the dense model's text-start convention (implicit conv
  padding); the masked pipeline cannot reproduce activation-zero walls
  mid-buffer.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .datax import boundary_byte_offsets, char_start_bytes
from .model import ByteFC, save_checkpoint
from .train_lib import load_entry_raw, load_spec
from .triggers import candidate_positions

GRID_L = (16, 64, 256, 1024)
GRID_R = (0, 4, 16, 64, 256)
DEFAULT_L_MAX = 1024
DEFAULT_R_MAX = 256
DEFAULT_BATCH = 512
# half receptive field >= L_max = 1024: 1+2+...+512 = 1023, plus one more
# block (dilation 1) -> sum 1024, rf 2049
DEFAULT_DILATIONS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1)


def grid_points(l_values=tuple(GRID_L), r_values=tuple(GRID_R)) -> list[tuple[int, int]]:
    """The 4x5 evaluation grid; (1024, 256) is the PLAN's 'full' point."""
    return [(L, R) for L in l_values for R in r_values]


def make_lr_draw(rng: np.random.Generator,
                 grid: list[tuple[int, int]] | None = None,
                 mix_full: float = 0.2,
                 fixed_lr: tuple[int, int] | None = None):
    """Per-example (L, R) sampler for training.

    fixed_lr: constant point (check models); otherwise, with probability
    mix_full the full point (L_max, R_max), else uniform over the grid
    (which itself contains the full point).
    """
    grid = grid or grid_points()
    if fixed_lr is not None:
        point = (int(fixed_lr[0]), int(fixed_lr[1]))
        return lambda: point
    # the grid's maximum point is the "full" training anchor; with the
    # default grid that is (1024, 256) = PLAN's full point
    full = grid[-1]

    def draw():
        if rng.random() < mix_full:
            return full
        return grid[int(rng.integers(0, len(grid)))]
    return draw


class MaskedScorer:
    """ByteFC over masked candidate buffers; one logit per candidate."""

    def __init__(self, model: ByteFC, l_max: int = DEFAULT_L_MAX,
                 r_max: int = DEFAULT_R_MAX, pos_frac: float = 0.25,
                 threshold: float = 0.5, batch: int = DEFAULT_BATCH):
        self.model = model
        self.l_max = int(l_max)
        self.r_max = int(r_max)
        self.pos_frac = float(pos_frac)
        self.threshold = float(threshold)
        self.batch = int(batch)
        self.receptive_field = int(model.receptive_field())
        self.half = (self.receptive_field - 1) // 2
        if self.half < self.l_max or self.half < self.r_max:
            raise ValueError(
                f"half receptive field {self.half} < L_max {self.l_max} or "
                f"R_max {self.r_max}: the grid would not be fully visible; "
                f"add dilations (need sum(dilations) >= max(L_max, R_max))")
        # readout index / buffer length: the buffer covers the whole
        # receptive field with explicit pads (see module docstring)
        self.q = self.half
        self.buf = 2 * self.half + 1
        assert 0 <= self.q < self.buf
        assert self.half >= (self.receptive_field - 1) // 2

    # ------------------------------------------------------------ buffers --
    def build_windows(self, enc: np.ndarray, bb, L: int, R: int,
                      chunk: int = 512) -> np.ndarray:
        """(N, buf) uint8: masked buffers for boundary bytes `bb` at (L, R).

        Buffer index i <- text byte (t + i - q) iff inside [t-L, t+R) and
        inside the text; explicit pad (0) otherwise.
        """
        bb = np.asarray(bb, dtype=np.int64).reshape(-1)
        if len(bb) == 0:
            return np.zeros((0, self.buf), dtype=np.uint8)
        assert 0 <= L <= self.l_max and 0 <= R <= self.r_max, (L, R)
        n = len(enc)
        out = np.zeros((len(bb), self.buf), dtype=np.uint8)
        offsets = np.arange(self.buf, dtype=np.int64)[None, :]
        for s in range(0, len(bb), chunk):
            t = bb[s: s + chunk][:, None]  # (c, 1)
            src = t + offsets - self.q     # (c, buf) text byte at each index
            vis = (src >= t - L) & (src < t + R)
            if n:
                take = vis & (src >= 0) & (src < n)
                idx = np.clip(src, 0, n - 1)
                out[s: s + len(t)][take] = enc[idx[take]]
            else:
                take = vis & (src >= 0)
                out[s: s + len(t)][take] = 0
        return out

    def train_windows(self, batch_windows, ys: np.ndarray) -> torch.Tensor:
        """Cross-entropy of raw logits at q against labels (loss)."""
        x = torch.from_numpy(batch_windows.astype(np.int64))
        logits = self.model(x)
        return torch.nn.functional.binary_cross_entropy_with_logits(
            logits[:, self.q], torch.from_numpy(ys.astype(np.float32)))

    def score_windows(self, windows: np.ndarray,
                      batch: int | None = None) -> np.ndarray:
        """Raw logits at the readout index, eval mode, batched."""
        batch = int(batch or self.batch)
        out = np.empty(len(windows), dtype=np.float32)
        self.model.eval()
        with torch.no_grad():
            for i in range(0, len(windows), batch):
                x = torch.from_numpy(windows[i: i + batch].astype(np.int64))
                out[i: i + len(x)] = (
                    self.model(x)[:, self.q].numpy().astype(np.float32))
        return out

    # -------------------------------------------------- calibration / io ---
    def correct_logits(self, logits: np.ndarray) -> np.ndarray:
        """Remove the training prior shift (see module docstring)."""
        pi = self.pos_frac
        return np.asarray(logits, dtype=np.float64) - math.log(pi / (1.0 - pi))

    def proba(self, logits: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-self.correct_logits(logits)))

    def save(self, path, **meta) -> None:
        save_checkpoint(self.model, path, threshold=self.threshold,
                        pos_frac=self.pos_frac, l_max=self.l_max,
                        r_max=self.r_max, **meta)

    @classmethod
    def load(cls, path):
        """Rebuild exactly the stored model; refuse RF metadata mismatches."""
        state = torch.load(path, map_location="cpu", weights_only=True)
        model = ByteFC(**state["arch"])
        model.load_state_dict(state["model"])
        stored_rf = state.get("receptive_field")
        if stored_rf is not None and int(stored_rf) != int(model.receptive_field()):
            raise ValueError(
                f"{path}: checkpoint declares receptive field {stored_rf} "
                f"but the stored arch {state['arch']} rebuilds to "
                f"{model.receptive_field()}; refusing a mismatched checkpoint")
        return cls(model, l_max=state.get("l_max", DEFAULT_L_MAX),
                   r_max=state.get("r_max", DEFAULT_R_MAX),
                   pos_frac=state.get("pos_frac", 0.25),
                   threshold=state.get("threshold", 0.5))


# --------------------------------------------------------------------------
# candidate data + stratified sampling + reweighted evaluation
# --------------------------------------------------------------------------

@dataclass
class CandData:
    """Prepared evaluation/training data of one corpus entry."""
    name: str
    text: str
    para: set[int]
    cand: list[int]          # non-paragraph candidate char offsets
    bb: np.ndarray           # boundary byte of each candidate, sorted
    y: np.ndarray            # uint8: candidate is a (non-para) gold boundary
    enc: np.ndarray          # uint8 bytes
    gold_np: set[int]        # gold minus paragraph ends
    gold_all: set[int]       # gold as loaded
    weight: float = 1.0      # corpus spec weight (training pool only)

    @property
    def n_pos(self) -> int:
        return int(self.y.sum())

    @property
    def n_neg(self) -> int:
        return len(self.y) - int(self.y.sum())


def prepare_text(name: str, text: str, gold: set[int],
                para: set[int] | None = None, weight: float = 1.0) -> CandData:
    from .triggers import paragraph_end_offsets
    para = paragraph_end_offsets(text) if para is None else set(para)
    cand = [p for p in candidate_positions(text) if p not in para]
    enc = np.frombuffer(text.encode("utf-8"), dtype=np.uint8)
    gold_np = set(gold) - para
    if cand:
        bb = boundary_byte_offsets(char_start_bytes(text), cand)
        y = np.fromiter((int(p in gold_np) for p in cand),
                        dtype=np.uint8, count=len(cand))
    else:
        bb = np.zeros(0, dtype=np.int64)
        y = np.zeros(0, dtype=np.uint8)
    return CandData(name=name, text=text, para=set(para), cand=cand, bb=bb,
                    y=y, enc=enc, gold_np=gold_np, gold_all=set(gold),
                    weight=float(weight))


def prepare_entry(entry: dict) -> CandData:
    """From a spec entry {text_path, gold_path, para_path?, weight}."""
    raw = load_entry_raw(entry)
    return prepare_text(entry["name"], raw["text"], raw["gold"], raw["para"],
                        weight=float(entry.get("weight", 1.0)))


def prepare_spec(spec) -> list[CandData]:
    return [prepare_entry(e) for e in load_spec(spec)]


def stratified_select(y: np.ndarray, rng: np.random.Generator,
                      max_total: int | None):
    """Keep every positive candidate; take a seeded SRS of the negatives.

    Returns (idx sorted ascending, weights, rho):
    - rho: fraction of negatives kept (1.0 = exhaustive);
    - weights: 1 for positives, 1/rho for negatives (inverse-probability
      weights for estimating full-set counts).
    """
    pos = np.flatnonzero(y == 1)
    neg_pool = np.flatnonzero(y == 0)
    n_neg = len(neg_pool)
    if max_total is not None and max_total < len(pos):
        raise ValueError(
            f"max_total {max_total} < number of positives {len(pos)}: no "
            f"negatives would be sampled and FP could not be estimated")
    if max_total is None or n_neg <= max(0, max_total - len(pos)):
        neg = neg_pool
        rho = 1.0
    else:
        b = max_total - len(pos)
        neg = np.sort(rng.choice(neg_pool, size=b, replace=False))
        rho = b / n_neg
    idx = np.sort(np.concatenate([pos, neg])) if len(pos) + len(neg) else \
        np.zeros(0, dtype=np.int64)
    w = np.where(y[idx] == 1, 1.0, 1.0 / rho)
    return idx.astype(np.int64), w, rho


def _prf(tp: float, fp: float, fn: float) -> dict:
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return {"precision": p, "recall": r, "f1": f}


def eval_point(scorer: MaskedScorer, cd: CandData, L: int, R: int,
               rng: np.random.Generator, max_total: int | None,
               threshold: float | None = None,
               batch: int | None = None,
               star_grid: tuple[float, ...] | None = None) -> dict:
    """Reweighted F1 of one entry at one (L, R) grid point.

    Counts: TP exact (all positives are sampled), FP/TN estimated with
    inverse-probability weights (unbiased), FN = |gold_np| - TP (gold
    boundaries that are not candidates can never be predicted; they are
    counted fully, not sampled).
    """
    idx, w, rho = stratified_select(cd.y, rng, max_total)
    if len(idx) == 0:
        return {"L": L, "R": R, "n_windows": 0, "rho": 1.0,
                "counts": {"tp": 0, "fp_hat": 0.0, "fn": len(cd.gold_np),
                           "tn_hat": 0.0},
                "prf": _prf(0, 0, len(cd.gold_np)), "prf_std": _prf(0, 0, 0),
                "sampled": {"pos": 0, "neg": 0, "neg_total": 0}}
    windows = scorer.build_windows(cd.enc, cd.bb[idx], L, R)
    logits = scorer.score_windows(windows, batch=batch)
    proba = scorer.proba(logits)
    tau = float(threshold if threshold is not None else scorer.threshold)
    pred = proba >= tau
    pos_mask = cd.y[idx] == 1
    tp = int(pred[pos_mask].sum())
    fp_hat = float(w[~pos_mask & pred].sum())
    tn_hat = float(w[~pos_mask & ~pred].sum())
    fn = len(cd.gold_np) - tp
    prf = _prf(tp, fp_hat, fn)
    # standard F1 (paragraph ends are free predicted boundaries)
    para_gold = len(cd.para & cd.gold_all)
    tp_s = tp + para_gold
    fp_s = fp_hat + len(cd.para - cd.gold_all)
    fn_s = len(cd.gold_all) - tp_s
    res = {
        "L": L, "R": R, "n_windows": len(idx),
        "rho": rho,
        "counts": {"tp": tp, "fp_hat": fp_hat, "fn": fn,
                   "tn_hat": tn_hat},
        "prf": prf,
        "prf_std": _prf(tp_s, fp_s, fn_s),
        "sampled": {"pos": int(pos_mask.sum()),
                    "neg": int((~pos_mask).sum()),
                    "neg_total": cd.n_neg,
                    "n_cand": len(cd.y)},
    }
    if star_grid:  # diagnostic: F1 at the best fixed threshold on this sample
        best = (-1.0, None)
        for t in star_grid:
            pr = proba >= t
            t_k = int(pr[pos_mask].sum())
            fp_k = float(w[~pos_mask & pr].sum())
            f = _prf(t_k, fp_k, len(cd.gold_np) - t_k)["f1"]
            if f > best[0]:
                best = (f, float(t))
        res["f1_star"], res["tau_star"] = best[0], best[1]
    return res


def eval_grid(scorer: MaskedScorer, entries: list[CandData],
              grid: list[tuple[int, int]] | None = None,
              max_total: int | None = None, seed: int = 0,
              threshold: float | None = None,
              batch: int | None = None,
              star_grid: tuple[float, ...] | None = None) -> dict:
    """Evaluate every entry at every grid point (fresh sampler per point)."""
    grid = grid or grid_points()
    out = {}
    for cd in entries:
        rows = []
        for (L, R) in grid:
            rng = np.random.default_rng(seed)  # same sample across points
            r = eval_point(scorer, cd, L, R, rng, max_total,
                           threshold=threshold, batch=batch,
                           star_grid=star_grid)
            rows.append(r)
        out[cd.name] = rows
    return out


# --------------------------------------------------------------------------
# training pool (balanced-ish sampling from weighted corpus entries)
# --------------------------------------------------------------------------

class MaskedPool:
    """Positives/negatives per entry; examples drawn by entry weight."""

    def __init__(self, entries: list[CandData], scorer: MaskedScorer):
        self.scorer = scorer
        self.entries = entries
        for cd in entries:
            if len(cd.y) == 0 and cd.n_pos == 0:
                raise ValueError(f"entry {cd.name}: no candidates")
        self.enc = [cd.enc for cd in entries]
        self.pos = [cd.bb[cd.y == 1] for cd in entries]
        self.neg = [cd.bb[cd.y == 0] for cd in entries]
        # examples are drawn from entries in proportion to their spec weight
        w = np.asarray([max(cd.weight, 0.0) for cd in entries], dtype=np.float64)
        usable = np.asarray([len(cd.y) > 0 for cd in entries])
        w = np.where(usable, w, 0.0)
        if w.sum() == 0:
            raise ValueError("training corpus has no usable entry")
        self.cum_w = np.cumsum(w / w.sum())
        self.tot_pos = int(sum(len(p) for p in self.pos))
        self.tot_neg = int(sum(len(p) for p in self.neg))
        self.total_bytes = sum(len(e) for e in self.enc)

    def sample_batch(self, rng: np.random.Generator, n: int, pos_frac: float,
                     lr_draw) -> tuple[np.ndarray, np.ndarray]:
        """(windows (n, buf) uint8, labels (n,) float32)."""
        rows = []
        for _ in range(n):
            e = int(np.searchsorted(self.cum_w, rng.random(), side="right"))
            e = min(e, len(self.entries) - 1)
            y = 1 if rng.random() < pos_frac else 0
            pool = self.pos[e] if y else self.neg[e]
            if len(pool) == 0:  # class absent in this entry -> other class
                pool = self.neg[e] if y else self.pos[e]
                y = 1 - y
            t = pool[int(rng.integers(0, len(pool)))]
            L, R = lr_draw()
            rows.append((e, t, y, L, R))
        groups: dict[tuple[int, int, int], list[tuple[int, int]]] = defaultdict(list)
        order = []
        for (e, t, y, L, R) in rows:
            key = (e, L, R)
            if key not in groups:
                order.append(key)
            groups[key].append((t, y))
        xs, ys = [], []
        for key in order:
            e, L, R = key
            k = len(groups[key])
            ts = np.fromiter((t for t, _ in groups[key]), dtype=np.int64,
                             count=k)
            xs.append(self.scorer.build_windows(self.enc[e], ts, L, R))
            ys.append(np.fromiter((y for _, y in groups[key]), np.float32,
                                  count=k))
        return np.concatenate(xs), np.concatenate(ys)
