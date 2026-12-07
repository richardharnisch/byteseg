"""Byte-level window extraction over a text, vectorized.

Char offset (after-char position) is mapped to a byte offset via the UTF-8
structure: continuation bytes are 10xxxxxx, so char starts are found with one
byte-level scan. `starts[p]` is the byte where char p begins == the byte
right after char p-1 ends, which is exactly where a boundary after char p-1
sits. For gap candidates (p = first char of a whitespace run), the same
formula holds: the boundary sits right before that whitespace.
"""

from __future__ import annotations

import numpy as np

# legacy per-window constants (used by probes / ONNX benchmarks)
LEFT_BYTES = 160
RIGHT_BYTES = 80
WINDOW = LEFT_BYTES + RIGHT_BYTES


def char_start_bytes(text: str) -> np.ndarray:
    """(len(text)+1,) int64: byte offset of each char start; last = n_bytes."""
    enc = np.frombuffer(text.encode("utf-8"), dtype=np.uint8)
    is_start = (enc & 0xC0) != 0x80
    starts = np.flatnonzero(is_start)
    return np.concatenate([starts, [len(enc)]])


def window_matrix(enc_bytes: np.ndarray, boundary_bytes: np.ndarray) -> np.ndarray:
    """(N, WINDOW) uint8, zero-padded at both edges of the text."""
    n = len(enc_bytes)
    rel = np.arange(-LEFT_BYTES, RIGHT_BYTES, dtype=np.int64)
    idx = boundary_bytes[:, None] + rel[None, :]
    valid = (idx >= 0) & (idx < n)
    out = np.zeros((len(boundary_bytes), WINDOW), dtype=np.uint8)
    out[valid] = enc_bytes[np.clip(idx, 0, n - 1)[valid]]
    return out


def boundary_byte_offsets(starts: np.ndarray, char_offsets) -> np.ndarray:
    return starts[np.asarray(char_offsets, dtype=np.int64)]


def examples_from_text(text: str, gold: set[int], exclude: set[int] | None = None):
    """Return (windows (N,W) uint8, labels (N,) uint8, char_offsets list).

    `exclude` (e.g., paragraph ends) are dropped: they are hard boundaries.
    """
    from .triggers import candidate_positions

    cand = [p for p in candidate_positions(text) if p not in (exclude or ())]
    if not cand:
        return np.zeros((0, WINDOW), dtype=np.uint8), np.zeros(0, dtype=np.uint8), []
    enc = np.frombuffer(text.encode("utf-8"), dtype=np.uint8)
    starts = char_start_bytes(text)
    bb = boundary_byte_offsets(starts, cand)
    windows = window_matrix(enc, bb)
    labels = np.fromiter((int(p in gold) for p in cand), dtype=np.uint8, count=len(cand))
    return windows, labels, cand
