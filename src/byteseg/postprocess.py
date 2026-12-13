"""Post-processing shared by the segmenters: per-character boundary
probabilities to sentence-end offsets, and offsets to sentences or spans.

The conventions follow wtpsplit's ``SaT.split``: a sentence includes the
whitespace that follows its boundary, and every input newline also ends a
sentence.
"""
from __future__ import annotations

import numpy as np

__all__ = ["CONFIG_FILE", "MODEL_FILE", "char_codes", "whitespace_mask",
           "offsets_from_probs", "newline_only_offsets",
           "offsets_to_sentences", "offsets_to_spans"]

CONFIG_FILE = "config.json"
MODEL_FILE = "model.onnx"


def char_codes(text: str) -> np.ndarray:
    """Per-character Unicode code points (utf-32-le view, no Python loop)."""
    return np.frombuffer(text.encode("utf-32-le"), dtype=np.int32)


def whitespace_mask(text: str) -> np.ndarray:
    """bool mask, True where str.isspace() - vectorized over unique chars."""
    codes = char_codes(text)
    if codes.size == 0:
        return np.zeros(0, dtype=bool)
    uniq, inv = np.unique(codes, return_inverse=True)
    is_ws = np.array([chr(int(c)).isspace() for c in uniq])
    return is_ws[inv]


def offsets_from_probs(text: str, char_probs: np.ndarray,
                       threshold: float) -> set[int]:
    """Sentence-end offsets of the segments wtpsplit's SaT.split would
    return for these probabilities.

    `char_probs[i]` = probability that a sentence ends AFTER character i
    (0 where the model makes no prediction).  Three rules: every
    probability above `threshold` ends a segment; every input newline
    ends one; the end of the last non-whitespace character always does.
    Each offset is the position after the segment's last non-whitespace
    character.
    """
    n = len(text)
    if n == 0:
        return set()
    probs = np.asarray(char_probs)
    assert probs.shape == (n,), (probs.shape, n)
    ws = whitespace_mask(text)
    nonws = np.flatnonzero(~ws)
    if nonws.size == 0:
        return set()
    # model boundaries: indices_to_sentences cuts after the boundary char
    # and attaches the following whitespace run to the LEFT segment, so the
    # segment's end is the last non-whitespace character at or before b
    # (for real SaT outputs b is always non-whitespace; the scan makes the
    # rule exact for any probability pattern).
    b = np.flatnonzero(probs > threshold)
    offs = set()
    if b.size:
        ii = np.searchsorted(nonws, b, side="right")
        ok = ii > 0
        if ok.any():
            offs.update((nonws[ii[ok] - 1] + 1).tolist())
    # newline cuts: offset after the last non-whitespace char before each \n
    nl = np.flatnonzero(char_codes(text) == 10)
    if nl.size:
        ii = np.searchsorted(nonws, nl, side="left")
        ok = ii > 0
        if ok.any():
            offs.update((nonws[ii[ok] - 1] + 1).tolist())
    # the final segment always contributes its end offset
    offs.add(int(nonws[-1]) + 1)
    return offs


def newline_only_offsets(text: str) -> set[int]:
    """Offsets of the newline + final rules with all-zero model probs."""
    return offsets_from_probs(text, np.zeros(len(text)), 2.0)


def offsets_to_sentences(text: str, offsets) -> list[str]:
    """Sentence strings in wtpsplit's SaT.split convention from the model's
    sentence-end offsets (the output of offsets_from_probs).

    Segments are rebuilt by scanning forward over whitespace from each
    offset (wtpsplit's indices_to_sentences attaches that whitespace run to
    the LEFT segment), then wtpsplit's split_on_input_newlines rule is
    applied: strip one trailing "\n" from every non-final segment, split
    every segment on "\n" (paragraph breaks yield empty sentences).
    """
    n = len(text)
    offs = sorted({int(o) for o in offsets})
    segments: list[str] = []
    if not offs:
        segments = [text] if text else []
    else:
        cuts: list[int] = []
        prev = -1
        for o in offs:
            j = o
            while j < n and text[j].isspace():
                j += 1
            if j > prev:                 # duplicate cuts -> empty segments
                cuts.append(j)
                prev = j
        start = 0
        for c in cuts:
            segments.append(text[start:c])
            start = c
        if start < n:
            segments.append(text[start:])
    sentences: list[str] = []
    last = len(segments) - 1
    for k, seg in enumerate(segments):
        if k < last and seg.endswith("\n"):
            seg = seg[:-1]
        sentences.extend(seg.split("\n"))
    return sentences


def offsets_to_spans(text: str, offsets) -> list[tuple[int, int]]:
    """Model boundary offsets -> tiling (start, end) character spans.

    One span per MODEL segment (newline splitting is NOT applied): spans
    are consecutive, tile [0, last_offset), end = the segment's boundary
    offset (position after its last non-whitespace character - exactly the
    offsets a segmenter's boundary_offsets returns), start = the previous
    segment's end, 0 for the first.  `text[start:end]` therefore starts
    with the whitespace that follows the previous sentence (the string
    convention attaches it to the LEFT segment); use `split` for the
    sentence strings.  Trailing whitespace after the last offset is in no
    span.
    """
    ends = sorted({int(o) for o in offsets})
    spans: list[tuple[int, int]] = []
    prev = 0
    for e in ends:
        spans.append((prev, e))
        prev = e
    return spans
