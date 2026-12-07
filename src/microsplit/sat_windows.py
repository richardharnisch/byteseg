"""SaT scored on matched masked windows (RQ1: context, not knowledge).

A candidate t (byte offset of its boundary) and (L, R) define the visible
byte range [t-L, t+R). SaT must see exactly the characters that lie FULLY
inside that byte range - a UTF-8 character is never split:

    c_lo = first char whose byte span starts at >= max(t-L, 0)
    c_hi = last char whose byte span ends at <= min(t+R, n_bytes)
    window text = text[c_lo:c_hi]

"Fully inside" is conservative: the visible bytes can shrink by at most
3 bytes (= half a multi-byte character) on each side vs the ideal range,
and by construction text[c_lo:c_hi].encode() == bytes[starts[c_lo]:
starts[c_hi] of the original text - no byte outside [t-L, t+R) is ever
shown and no character is cut in half.

The candidate's probability is read at wtpsplit's own char convention:
wtpsplit maps every subword's boundary logit to the LAST CHARACTER of that
subword's span (`token_to_char_probs`: utils/__init__.py "char_probs[
valid_offsets[:, 1] - 1] = token_logits[valid_indices]") and `probs[i]`
means "a sentence boundary sits after character i" (their
indices_to_sentences cuts at i+1). Our boundary sits immediately before
text byte t = the start of candidate char p, i.e. after char p-1, so the
position to read inside the window is:

    sat_pos = (p - 1) - c_lo

which is always >= 0 for the study grid (char p-1 spans at most 4 of the
L >= 16 visible bytes, and is clipped in at the text start since p >= 1).
R = 0 is correct WITHOUT special-casing: the window contains chars up to
p-1, so sat_pos = len(window) - 1, the end-of-string position; SaT's
probability there exists because the last subword always emits a logit.

Predict parameters are wtpsplit's split() library defaults (stride=64,
block_size=512, batch_size=32), the same the pilot validated against
split() via indices_to_sentences; inference uses ONNX
(ort_providers=["CPUExecutionProvider"]) with explicit thread caps.

Default thresholds replicate wtpsplit/__init__.py `SaT._split` ->
`get_default_threshold(model_str)`:
    use_lora              -> 0.5
    "sm" in model_str     -> 0.25      # e.g. sat-3l-sm
    "no-limited-lookahead" in model_str and no "sm" -> 0.01
    otherwise             -> 0.025     # e.g. sat-3l
(wtpsplit 2.2.2, wtpsplit/__init__.py lines ~1213-1224 of the installed
package.) Raw probabilities are always returned so oracle thresholds can
be computed identically for every system.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

SAT_SPLIT_KWARGS = {"stride": 64, "block_size": 512, "batch_size": 32}


def sat_default_threshold(model_name: str) -> float:
    name = str(model_name)
    if "sm" in name:
        return 0.25
    if "no-limited-lookahead" in name:
        return 0.01
    return 0.025


def window_char_range(starts: np.ndarray, t: int, L: int, R: int,
                      n_bytes: int | None = None) -> tuple[int, int]:
    """(c_lo, c_hi) char range of all characters fully inside bytes [t-L, t+R).

    `starts` is the (n_chars+1,) byte offset of every char start (the last
    entry = n_bytes). Text edges clamp the range. Raises on degenerate
    windows (only possible for L < 4 or empty text).
    """
    starts = np.asarray(starts)
    if n_bytes is None:
        n_bytes = int(starts[-1])
    n_chars = len(starts) - 1
    if n_chars == 0:
        raise ValueError("empty text: no window")
    lo_b = max(int(t) - int(L), 0)
    hi_b = min(int(t) + int(R), n_bytes)
    if hi_b <= lo_b:
        raise ValueError(f"empty byte window [{t - L}, {t + R})")
    # first char starting at/after lo_b: starts is sorted
    c_lo = int(np.searchsorted(starts, lo_b, side="left"))
    # exclusive upper bound: chars whose END starts[c+1] <= hi_b; the ends
    # array is starts[1:] (sorted), so count ends <= hi_b
    c_hi = int(np.searchsorted(starts[1:], hi_b, side="right"))
    if c_lo >= c_hi:
        raise ValueError(
            f"byte window [{lo_b}, {hi_b}) contains no full character")
    return c_lo, c_hi


def sat_position(c_lo: int, p: int) -> int:
    """Char index inside the window whose probability SaT must provide:
    the boundary after candidate char p-1 (see module docstring)."""
    pos = int(p) - 1 - int(c_lo)
    if pos < 0:
        raise ValueError(
            f"candidate char {p} is the first char of the window (L too small "
            f"to hold char {p - 1}); position {pos} < 0")
    return pos


class SaTWindowScorer:
    """SaT on masked windows; one probability per candidate."""

    def __init__(self, model_name: str = "sat-3l-sm", threads: int = 4,
                 sat=None):
        self.model_name = str(model_name)
        self.threshold = sat_default_threshold(self.model_name)
        self.threads = threads
        if sat is not None:
            self.sat = sat
        else:
            import onnxruntime as ort
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = int(threads)
            opts.inter_op_num_threads = 1
            from wtpsplit import SaT
            self.sat = SaT(self.model_name,
                           ort_providers=["CPUExecutionProvider"],
                           ort_kwargs={"sess_options": opts})

    # ------------------------------------------------------------ scoring --
    def window_texts(self, text: str, starts: np.ndarray, cand: list[int],
                     bb: np.ndarray, L: int, R: int):
        """Per candidate: (window text, sat position, c_lo, c_hi)."""
        out = []
        cn = len(starts) - 1
        for p, t in zip(cand, np.asarray(bb, dtype=np.int64).tolist()):
            c_lo, c_hi = window_char_range(starts, int(t), L, R,
                                           n_bytes=int(starts[-1]))
            pos = sat_position(c_lo, int(p))
            assert pos < c_hi - c_lo, (p, t, L, R, pos, c_hi - c_lo)
            out.append((text[c_lo:c_hi], pos, c_lo, c_hi))
        return out

    def score_positions(self, texts: list[str], positions: list[int],
                        batch_texts: int = 512) -> np.ndarray:
        """probabilities at the given char position of each text."""
        probs = np.empty(len(texts), dtype=np.float64)
        for s in range(0, len(texts), batch_texts):
            chunk = texts[s: s + batch_texts]
            gen = self.sat.predict_proba(chunk, **SAT_SPLIT_KWARGS)
            for k, arr in enumerate(gen):
                arr = np.asarray(arr) if not isinstance(arr, np.ndarray) \
                    else arr
                pos = positions[s + k]
                if arr.ndim == 2:
                    arr = arr[:, 0]  # (unreachable guard) safety
                if pos < len(arr):
                    val = float(arr[pos])
                    if np.isneginf(val):
                        val = 0.0  # char not a subword end -> no evidence
                else:
                    val = 0.0   # text dropped by wtpsplit (whitespace-only)
                probs[s + k] = val
        return probs

    def score(self, text: str, starts: np.ndarray, cand: list[int],
              bb: np.ndarray, L: int, R: int) -> np.ndarray:
        ws = self.window_texts(text, starts, cand, bb, L, R)
        return self.score_positions([w[0] for w in ws], [w[1] for w in ws])

    def score_canddata(self, cd, L: int, R: int, idx=None) -> np.ndarray:
        """Score a prepared CandData (microsplit.masked) at (L, R); optional
        paired sample indices (from microsplit.paired.sample_counts)."""
        from .datax import char_start_bytes
        starts = char_start_bytes(cd.text)
        cand = cd.cand if idx is None else [cd.cand[i] for i in idx]
        bb = cd.bb if idx is None else cd.bb[np.asarray(idx, dtype=np.int64)]
        return self.score(cd.text, starts, cand, bb, L, R)
