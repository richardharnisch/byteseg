"""Text corruption variants for the v219 study data.

Each variant is an `on_token` hook for ``microsplit.ud_text.ConlluToText``
(strategy class, not instances): the hook receives a :class:`TokenCtx` per
surface token and returns the form to emit, or ``None`` to drop the token.

Variants
--------
clean            identity (must reproduce the unhooked builder byte-for-byte).
nopunct_tok      drop tokens whose UPOS is PUNCT; a multiword-token surface
                 is dropped only if ALL its covered words are PUNCT.
nopunct_all      remove every character whose unicodedata category starts
                 with ``P`` from every surface form; drop empty results.
lower            length-preserving character-wise lowercasing; ``İ`` and
                 ``I`` use the Turkish map (İ→i, I→ı) for Turkish treebanks;
                 a character whose lowercase form is more than one code
                 point stays unchanged.
nopunct_all_lower nopunct_all followed by lower.

Spacing rule (implemented by ConlluToText with an on_token hook; stated here
because the variant data depends on it): if the uncorrupted text had
whitespace anywhere between two surviving characters, exactly one space is
emitted between them; if not, the characters stay glued. Whitespace never
appears at the start of a line, two or more dropped tokens in a gap
collapse to one space, and a paragraph break always erases the pending gap.
A sentence whose tokens are all dropped disappears (counted), and so does
a paragraph left empty (counted).

Layouts
-------
para  one paragraph per line, paragraphs separated by one blank line
      (ConlluToText(wrap=False)).
flat  all surviving paragraphs joined by a single space, no newlines: the
      paragraph cells of the para layout are rstripped and joined with
      one space (the join never introduces double spaces).
"""

from __future__ import annotations

import unicodedata
from bisect import bisect_right
from dataclasses import dataclass, field

from . import ud_text

VARIANTS = ["clean", "nopunct_tok", "nopunct_all", "lower", "nopunct_all_lower"]
LAYOUTS = VARIANTS + [v + "_flat" for v in VARIANTS]

# Turkish-aware lowercase per character; other characters use ch.lower()
_TR_MAP = {"İ": "i", "I": "ı"}


def strip_punct(form: str) -> str:
    """Remove every character whose unicode category starts with P."""
    return "".join(ch for ch in form
                   if unicodedata.category(ch)[0] != "P")


def lower_form(form: str, turkish: bool = False) -> str:
    """Length-preserving lowercasing of one form.

    İ (U+0130) lowercases to two code points in Python; for Turkish it maps
    to plain i, for other languages it stays unchanged. Any other character
    whose lowercase form is not exactly one code point stays unchanged.
    """
    out: list[str] = []
    for ch in form:
        if turkish and ch in _TR_MAP:
            out.append(_TR_MAP[ch])
            continue
        low = ch.lower()
        out.append(low if len(low) == 1 else ch)
    res = "".join(out)
    assert len(res) == len(form), f"lower changed length: {form!r} -> {res!r}"
    return res


def make_hook(variant: str, turkish: bool = False):
    """Return an on_token hook implementing `variant`."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}")

    def hook(ctx: "ud_text.TokenCtx"):
        form = ctx.form
        if variant == "nopunct_tok":
            if ctx.covered_upos and all(u == "PUNCT" for u in ctx.covered_upos):
                return None
        elif variant in ("nopunct_all", "nopunct_all_lower"):
            form = strip_punct(form)
            if not form:
                return None
        if variant in ("lower", "nopunct_all_lower"):
            form = lower_form(form, turkish)
        return form

    return hook


@dataclass
class VariantText:
    """Built variant in the paragraph layout, plus the flat projection."""

    text: str                       # paragraph-layout text
    sentences: list[str]            # surviving sentences (both layouts)
    gold: list[int]                 # sorted sentence-end offsets (para layout)
    positions: list[int | None]     # per original sentence: end offset or None
    dropped_sentences: int
    dropped_paragraphs: int
    flat_text: str = ""
    flat_gold: list[int] = field(default_factory=list)
    # (src_start, kept_len, flat_start) per kept paragraph cell:
    flat_cells: list = field(default_factory=list)


def run_builder(files, on_token=None) -> VariantText:
    """Feed the same line stream the unhooked builder would see.

    Identical semantics to ud_text.build_from_conllu(wrap=False), but keeps
    the converter object so the extra corruption bookkeeping is available.
    """
    conv = ud_text.ConlluToText(wrap=False, on_token=on_token)
    for path in files:
        with open(path, encoding="utf-8") as f:
            for raw in f:
                conv.feed(raw.rstrip("\n"))
    text, sentences, gold = conv.finish()
    vt = VariantText(text=text, sentences=sentences, gold=sorted(gold),
                     positions=conv.sentence_positions,
                     dropped_sentences=conv.dropped_sentences,
                     dropped_paragraphs=conv.dropped_paragraphs)
    vt.flat_text, vt.flat_gold, vt.flat_cells = to_flat(text, sorted(gold))
    return vt


def to_flat(text: str, gold):
    """Join the paragraph cells of a para-layout text by one space.

    Returns (flat_text, flat_gold_offsets, cells) where cells is a list of
    (src_start, kept_len, flat_start) describing where each kept cell's
    characters came from / went to (used to remap arbitrary offsets).
    Whitespace-only cells carry no characters and vanish.
    """
    cells = text.split("\n\n")
    kept: list[str] = []
    cell_map: list[tuple[int, int, int]] = []
    src = 0
    nflat = 0
    for cell in cells:
        lead = len(cell) - len(cell.lstrip())
        k = cell.strip()
        if k:
            kept.append(k)
            cell_map.append((src + lead, len(k), nflat))
            nflat += len(k) + 1
        src += len(cell) + 2
    flat = " ".join(kept)
    src_starts = [c[0] for c in cell_map]
    out: list[int] = []
    for g in sorted(gold):
        i = bisect_right(src_starts, g) - 1
        if i < 0:
            raise AssertionError(f"flat mapping failed for offset {g}")
        s0, klen, f0 = cell_map[i]
        if not (s0 <= g <= s0 + klen):
            raise AssertionError(
                f"gold offset {g} not inside kept cell {i}: {cell_map[i]}")
        out.append(f0 + (g - s0))
    res = set(out)
    if len(res) != len(out):
        raise AssertionError("flat gold offsets collided")
    return flat, sorted(res), cell_map


def remap_flat_offsets(offsets, cell_map):
    """Map para-layout content offsets to flat-layout offsets."""
    src_starts = [c[0] for c in cell_map]
    res = []
    for g in sorted(set(offsets)):
        i = bisect_right(src_starts, g) - 1
        if i < 0:
            raise AssertionError(f"flat mapping failed for offset {g}")
        s0, klen, f0 = cell_map[i]
        if not (s0 <= g <= s0 + klen):
            raise AssertionError(
                f"offset {g} not inside kept cell {i}: {cell_map[i]}")
        res.append(f0 + (g - s0))
    return res
