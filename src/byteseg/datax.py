"""Character-to-byte offsets of a text, vectorized.

Char offset (after-char position) is mapped to a byte offset via the UTF-8
structure: continuation bytes are 10xxxxxx, so char starts are found with one
byte-level scan. `starts[p]` is the byte where char p begins == the byte
right after char p-1 ends, which is exactly where a boundary after char p-1
sits. For gap candidates (p = first char of a whitespace run), the same
formula holds: the boundary sits right before that whitespace.
"""

from __future__ import annotations

import numpy as np


def char_start_bytes(text: str) -> np.ndarray:
    """(len(text)+1,) int64: byte offset of each char start; last = n_bytes."""
    enc = np.frombuffer(text.encode("utf-8"), dtype=np.uint8)
    is_start = (enc & 0xC0) != 0x80
    starts = np.flatnonzero(is_start)
    return np.concatenate([starts, [len(enc)]])


def boundary_byte_offsets(starts: np.ndarray, char_offsets) -> np.ndarray:
    """The boundary byte of each candidate char offset p: starts[p]."""
    return starts[np.asarray(char_offsets, dtype=np.int64)]
