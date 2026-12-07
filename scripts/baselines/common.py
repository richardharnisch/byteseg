"""Common harness for baseline sentence-segmenter smoke tests.

Smoke protocol (NOT the full benchmark):
- take the first 20,000 characters of data/built/<TB>/test/text.txt; cut the
  slice at the last paragraph boundary ("\n\n") that ends <= 20,000 chars if
  one lies within the last 1,000 chars, else right after the last whitespace
  char <= 20,000. So no sentence in the slice is truncated mid-word;
- gold = sentence-end offsets restricted to < cut (satisfies "restrict gold
  to offsets < 20000" for every test set: paragraphs are dense, the cut lands
  within 1,000 chars of the limit everywhere);
- a predicted boundary is correct iff its exact char offset is in gold
  (micro-split/evalx.prf, anySeg/SEPP boundary protocol);
- offset semantics everywhere: "position after the last non-whitespace
  character of the sentence" - the same definition the gold builder and
  microsplit.ud_text.segments_to_offsets use.

Thread caps (machine rule): every env var is pinned to 4 before any native
library loads; adapters that import torch call torch.set_num_threads(4).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "4")

ROOT = Path(__file__).resolve().parents[2]          # sat-cascade/
SRC = ROOT / "src"
DATA = ROOT / "data" / "built"
OUT = ROOT / "results" / "baselines"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from microsplit.evalx import prf  # noqa: E402  (local, read-only import)

TREEBANKS = {
    "English-EWT": "en", "English-GUM": "en", "English-PUD": "en",
    "French-GSD": "fr", "German-GSD": "de", "Italian-ISDT": "it",
    "Polish-PDB": "pl", "Russian-PUD": "ru", "Russian-SynTagRus": "ru",
    "Russian-Taiga": "ru", "Spanish-AnCora": "es", "Spanish-GSD": "es",
    "Spanish-PUD": "es", "Turkish-IMST": "tr",
}
LANG_ORDER = ["en", "de", "fr", "it", "pl", "ru", "es", "tr"]
LIMIT = 20000
SUPPORT_QUERY_WINDOW = 1000  # paragraph boundary must be within this many chars of LIMIT

_cache: dict[tuple, tuple] = {}


def load_slice(treebank: str, split: str = "test", limit: int = LIMIT):
    """Return (text_slice, gold_offsets, info) for treebank/split."""
    key = (treebank, split, limit)
    if key in _cache:
        return _cache[key]
    d = DATA / treebank / split
    text = (d / "text.txt").read_text(encoding="utf-8")
    gold_all = set(json.loads((d / "gold.json").read_text(encoding="utf-8")))
    n = len(text)
    if n <= limit:
        cut, mode = n, "full"
    else:
        p = text.rfind("\n\n", 0, limit - 1)
        if p != -1 and (limit - p) <= SUPPORT_QUERY_WINDOW + 2:
            cut, mode = p + 2, "paragraph"
        else:
            w = limit - 1
            while w > 0 and not text[w].isspace():
                w -= 1
            cut, mode = w + 1, "whitespace"
    sliced = text[:cut]
    gold = {g for g in gold_all if g < cut}
    info = {"treebank": treebank, "lang": TREEBANKS[treebank], "split": split,
            "chars": cut, "cut_mode": mode, "gold_n": len(gold), "origin_len": n}
    out = (sliced, gold, info)
    _cache[key] = out
    return out


def offsets_from_segments(text: str, segments) -> set[int]:
    """Strict whitespace-tolerant mapping (microsplit.ud_text.segments_to_offsets).

    Raises ValueError when the tool altered the text.
    """
    from microsplit.ud_text import segments_to_offsets
    return segments_to_offsets(text, [s if isinstance(s, str) else str(s) for s in segments])


def snap_end(text: str, end: int) -> int:
    """Map an end index (exclusive, e.g. a token/native sentence end) to the
    gold offset semantics: position after the last non-whitespace character."""
    end = min(end, len(text))
    while end > 0 and text[end - 1].isspace():
        end -= 1
    return end


def offsets_from_spans(text: str, spans) -> set[int]:
    """spans = iterable of (start, end) exclusive char spans in `text`
    (native positions). Prefer this over string matching when a tool gives it."""
    return {snap_end(text, end) for _, end in spans}


def offsets_aligned(text: str, segments) -> set[int]:
    """Robust alignment adapter for tools that ALTER the text (Unicode
    normalization, quote replacement, ...).

    Joins segments with '\n', diff-aligns the join against the text with
    difflib (equal blocks only), and defines a segment's boundary as
    1 + the text position of the last segment char matched to a
    non-whitespace text char, floored at the previous boundary (monotone).
    Segments with no match at all contribute no boundary (counted in
    ERRORS["aligned_unmatched"] for the report).
    """
    import difflib
    segs = [s if isinstance(s, str) else str(s) for s in segments]
    joined = "\n".join(segs)
    fwd: dict[int, int] = {}
    sm = difflib.SequenceMatcher(None, text, joined, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(j2 - j1):
                fwd[j1 + k] = i1 + k
    offs: set[int] = set()
    last = 0
    unmatched = 0
    pos = 0
    for seg in segs:
        j_end = pos + len(seg)
        bound = -1
        for j in range(j_end - 1, pos - 1, -1):
            if j in fwd and not joined[j].isspace():
                cand = snap_end(text, fwd[j] + 1)
                if cand > last:
                    bound = cand
                    break
                bound = cand  # exact but non-monotone; keep max below
                break
        pos = j_end + 1  # skip the '\n' separator
        if bound <= 0:
            unmatched += 1
            continue
        b = max(bound, last)
        offs.add(b)
        last = b
    if unmatched:
        ERRORS.setdefault("aligned_unmatched", 0)
        ERRORS["aligned_unmatched"] += unmatched
    return offs


ERRORS: dict[str, int] = {}


def check_map(text: str, segments) -> set[int]:
    """Strict mapping; on ValueError (tool altered text) fall back to
    diff-based alignment. Records which path was used in MMAP_MODE."""
    try:
        offs = offsets_from_segments(text, segments)
        MAP_MODE.append("strict")
        return offs
    except ValueError as e:
        ERRORS.setdefault("strict_map_errors", 0)
        ERRORS["strict_map_errors"] += 1
        ERRORS.setdefault("first_map_error", str(e)[:300])
        offs = offsets_aligned(text, segments)
        MAP_MODE.append("aligned")
        return offs


MAP_MODE: list[str] = []


def evaluate(text: str, pred: set[int], gold: set[int]) -> dict:
    """Snap predicted offsets to gold semantics, drop out-of-range, score."""
    pred = {snap_end(text, p) for p in pred if 0 < p <= len(text)}
    m = prf(pred, gold)
    m["pred"] = len(pred)
    return m
