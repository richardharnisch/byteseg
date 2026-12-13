"""Clean-view target projection, text corruption, and quantization helpers.

Shared utilities of the byte-student training pipeline (``views.py``,
``student_data.py``, ``byte_student.py``):

- Text corruption (``corrupt_text``): drops Unicode punctuation, lowercases
  per character (with Turkish İ/I handling), and collapses whitespace.
- Clean-to-corrupted probability projection (``map_clean_probs``,
  ``spread_full``): maps clean-view teacher probabilities onto corrupted views
  by taking the maximum over merged positions.
- uint8 probability quantization (``quantize_u8``, ``dequantize_u8``) and
  offset-mapping helpers (``map_offsets_clean_to_corr``, ``boundary_offsets``)
  and the dev-set boundary counts (``counts_for_offsets``).
"""
from __future__ import annotations

import unicodedata

import numpy as np

TURKISH = {"tr"}            # languages with Turkish dotted/dotless i casing

THRESHOLD = 0.25            # wtpsplit default for *-sm models
UNIT_CHARS = 10_000         # metrics2 units for dev-text F1

_TR_MAP = {"İ": "i", "I": "ı"}


# ---------------------------------------------------------------------------
# corruption (nopunct_all_lower on flat text) + clean->corrupted mapping
# ---------------------------------------------------------------------------
class CorruptView:
    """Result of corrupting one flat (no newlines) text.

    ``kept_clean_idx`` / ``corr_pos_of_kept`` are aligned arrays: the k-th
    kept non-space character of the clean text sits at clean index
    ``kept_clean_idx[k]`` and at corrupted position ``corr_pos_of_kept[k]``.
    Space positions in the corrupted text are single and always both
    preceded and followed by a kept character (leading/trailing whitespace
    is dropped, runs collapse to one space).
    """

    def __init__(self, text: str, kept_clean_idx, corr_pos_of_kept,
                 n_dropped_punct: int):
        self.text = text
        self.kept_clean_idx = np.asarray(kept_clean_idx, dtype=np.int64)
        self.corr_pos_of_kept = np.asarray(corr_pos_of_kept, dtype=np.int64)
        self.n_dropped_punct = int(n_dropped_punct)


def corrupt_text(text: str, turkish: bool = False) -> CorruptView:
    """nopunct_all_lower for flat text (the ``nopunct_lower`` view kind).

    - drop every character whose unicodedata category starts with ``P``;
    - lowercase character by character (Turkish İ->i, I->ı when ``turkish``;
      any other character whose lowercase is not exactly one code point
      stays unchanged);
    - whitespace: if the clean text had whitespace anywhere between two
      surviving characters, exactly one space is emitted between them;
      otherwise the characters stay glued; whitespace never appears at the
      start, trailing whitespace is dropped, and a whitespace run collapses
      to one space (pending gaps survive dropped punctuation).
    """
    out: list[str] = []
    kept_clean_idx: list[int] = []
    corr_pos: list[int] = []
    pending = False
    n_dropped_punct = 0
    cat = unicodedata.category
    for i, ch in enumerate(text):
        if ch.isspace():
            pending = True
        elif cat(ch)[0] == "P":
            n_dropped_punct += 1
        else:
            if turkish and ch in _TR_MAP:
                low = _TR_MAP[ch]
            else:
                low = ch.lower()
                if len(low) != 1:
                    low = ch
            if pending:
                if out:
                    out.append(" ")
                pending = False
            kept_clean_idx.append(i)
            corr_pos.append(len(out))
            out.append(low)
    return CorruptView("".join(out), kept_clean_idx, corr_pos,
                       n_dropped_punct)


def map_clean_probs(clean_probs: np.ndarray, view: CorruptView,
                    n_clean: int) -> np.ndarray:
    """Map clean-view per-character probabilities onto the corrupted text.

    Boundary after clean char i -> boundary after the last kept non-space
    char at or before i; merged positions take the maximum. Returns a float
    array of length ``len(view.text)`` with values only at kept positions
    (spaces left at 0; use :func:`spread_full` to fill them).
    """
    probs = np.asarray(clean_probs, dtype=np.float64)
    if len(probs) != n_clean:
        raise ValueError(f"probs len {len(probs)} != n_clean {n_clean}")
    k = len(view.kept_clean_idx)
    out = np.zeros(len(view.text), dtype=np.float64)
    if k == 0:
        return out
    # segment k covers clean [kept[k], kept[k+1]) ; last runs to n_clean:
    # exactly the "positions whose last kept non-space char at or before
    # them is kept[k]" set. np.maximum.reduceat implements the max rule.
    mapped = np.maximum.reduceat(probs, view.kept_clean_idx)
    out[view.corr_pos_of_kept] = mapped
    return out


def spread_full(values: np.ndarray, text: str) -> np.ndarray:
    """Canonicalise a per-position array over `text`: every position j takes
    the value of the last NON-SPACE position at or before j (0 before the
    first non-space character). Non-space positions keep their own value.
    Rationale: a boundary after a space is the same physical boundary as
    after the preceding non-space character (segments_to_offsets snaps
    segment ends to the last non-whitespace character)."""
    values = np.asarray(values)
    n = len(text)
    if len(values) != n:
        raise ValueError(f"values len {len(values)} != text len {n}")
    if n == 0:
        return values.astype(np.float64)
    non_space = np.fromiter((not c.isspace() for c in text), dtype=bool,
                            count=n)
    pos = np.where(non_space, np.arange(n), -1)
    canon = np.maximum.accumulate(pos)
    out = np.zeros(n, dtype=np.float64)
    valid = canon >= 0
    out[valid] = values[canon[valid]]
    return out


def quantize_u8(probs: np.ndarray) -> np.ndarray:
    """uint8 storage: round(p*255), p clipped to [0, 1]."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    return np.rint(p * 255.0).astype(np.uint8)


def dequantize_u8(arr: np.ndarray) -> np.ndarray:
    return np.asarray(arr, dtype=np.float32) / 255.0


def boundary_offsets(probs: np.ndarray, threshold: float = THRESHOLD):
    """Sentence-end offsets from per-char probabilities, wtpsplit
    convention: probs[i] = P(boundary after char i) -> offset i+1.
    Uses strict ``>`` like SaT._split (np.where(probs > threshold))."""
    probs = np.asarray(probs)
    return (np.where(probs > threshold)[0] + 1).tolist()


def map_offsets_clean_to_corr(offsets, view: CorruptView, n_clean: int):
    """Clean-text boundary offsets -> corrupted-text offsets.

    offset i+1 (boundary after clean char i) maps to the corrupted offset
    after the last kept non-space char at or before i. Offsets before the
    first kept character are dropped (cannot happen for normalized text).
    """
    if len(view.kept_clean_idx) == 0:
        return []
    clean_idx = np.asarray(offsets, dtype=np.int64) - 1  # boundary char
    # last kept position at or before each boundary char
    k = np.searchsorted(view.kept_clean_idx, clean_idx, side="right") - 1
    out = []
    for pos, kk in zip(offsets, k):
        if kk >= 0:
            out.append(int(view.corr_pos_of_kept[kk]) + 1)
    return out


# ---------------------------------------------------------------------------
# dev-set scoring (checkpoint selection)
# ---------------------------------------------------------------------------
def unit_ranges(n: int, unit_chars: int = UNIT_CHARS):
    """[start, end) ranges partitioning [0, n) for metrics2."""
    return [[s, min(s + unit_chars, n)] for s in range(0, n, unit_chars)]


def counts_for_offsets(pred_offsets, gold_offsets, n_chars: int,
                       unit_chars: int = UNIT_CHARS):
    """nonpara counts (tp, fp, fn) for two offset sets on a text of
    n_chars chars, units = fixed char ranges (no paragraph boundaries in
    flat web text, so NONPARA == STANDARD here; para = empty)."""
    from . import metrics2

    units = unit_ranges(n_chars, unit_chars)
    if not units:  # empty text: no counts
        return (np.zeros(0, dtype=np.int64),) * 3
    pred = {p for p in pred_offsets if 0 < p <= n_chars}
    gold = {g for g in gold_offsets if 0 < g <= n_chars}
    return metrics2.counts_per_unit(pred, gold, set(), units,
                                    mode=metrics2.NONPARA)
