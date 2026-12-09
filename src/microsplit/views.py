"""Training views of web text, built with SaT's exact benchmark corruption.

The student is trained on several "views" of the same text: the clean
text and corrupted versions without punctuation and/or casing.  The
benchmark's corrupted test sets were produced by
``corrupt_asr_moses(sentences, lang, no_escape=True)`` in
``scripts/sateval/build_evalsets.py`` (Moses tokenize without HTML
escaping -> drop punctuation tokens -> detokenize -> lowercase ->
``preprocess_sentence``).  That corruption is not a plain deletion of
punctuation characters, so the training views are produced by the SAME
imported functions, never by a reimplementation:

- Korean detokenization removes spaces inside words; Hindi combining
  marks are split off as tokens; ``@-@`` is restored to ``-`` by the
  detokenizer; kept dot runs shift a space; currency symbols glue to
  the next token; ``preprocess_sentence`` NFKC-normalizes (which can
  expand ``ﬁ`` -> ``fi`` or compose ``e`` + U+0301 -> ``é``);
  apostrophe tokens like ``'s`` survive in en/fr/it while a bare ``'``
  token is dropped; the final ``.lower()`` can expand a character
  (Turkish ``İ`` -> ``i`` + U+0307).

Every view returned by :func:`make_views` is a plain ``str`` (a
:class:`ViewText`) that ALSO carries the clean->view alignment (task
Q6): ``kept_clean_idx`` / ``corr_pos_of_kept`` in the
``distill0.CorruptView`` convention, so the existing target rule
(``distill0.map_clean_probs`` + ``distill0.spread_full``) applies to all
kinds unchanged - except that ``np.maximum.reduceat`` writes a repeated
(expansion) entry's value to EVERY view character of the expansion, not
just the last, which is why :func:`map_clean_probs_view` exists: the
same rule with the merged maximum kept only on the LAST view character
of each expansion run.

Kinds (student_data.VIEW_KINDS order) and how their alignment is
obtained:

- ``clean``         identity (value-identical; the identity alignment).
- ``nopunct_lower`` the G0c corruption: ``distill0.corrupt_text`` - its
                    own exact alignment arrays.
- ``moses_lower``   SaT's benchmark corruption verbatim, under the
                    backend ``MOSES_BACKEND``: ``"perl"`` (default) =
                    ``corrupt_asr_moses(texts, lang, no_escape=True)``
                    imported from ``build_evalsets`` — equals the
                    ``-corrupted-asr-mosesne`` eval sets sentence for
                    sentence (verified on all ud/opus100/ersatz files
                    of en de ru tr hi ko zh); ``"sacre"`` =
                    ``corrupt_asr_sacrene(texts, lang)`` — the
                    ``-corrupted-asr-sacrene`` eval sets (Q26b), which
                    keep the Devanagari conjuncts and the Korean spaces.
                    Alignment computed by :func:`_align_view` either way.
- ``lower``         exactly the lowercasing step the benchmark
                    corruption uses: ``text.lower()`` (Python's
                    whole-string lower, so Turkish ``İ`` becomes the
                    two-code-point ``i̇``; no ``preprocess_sentence``,
                    matching ``clean`` = identity).  The alignment is
                    exact without a scan: the view is the per-character
                    lowercase of the clean text, so every expansion of
                    clean character i maps back to i.
- ``moses_nopunct`` the same Moses steps as ``moses_lower`` without the
                    final ``.lower()`` (under ``MOSES_BACKEND``); alignment
                    via :func:`_align_view`.

The alignment scan (:func:`_align_view`) compares the view's NON-SPACE
characters to the clean text under the per-character key
``kd(ch) = NFKD(ch).casefold()`` with whitespace removed
(normalization- and case-insensitive; both directions of
case/normalization change are covered because the key decomposes AND
casefolds, and the whitespace removal is what makes the
spacing-modifier family comparable: NFKD of U+02DB OGONEK is a space
plus the combining ogonek, and view spaces are excluded from the
alignment):

- clean whitespace, the right-to-left mark (removed verbatim by
  ``preprocess_sentence`` before NFKC) and characters with an empty key
  (NFKC removes them) produce no view character and are skipped;
- characters are grouped into UNITS: a starter (canonical combining
  class 0) plus the following combining marks.  NFKC composition never
  crosses a unit boundary, so units are the pieces a composition of
  ``e`` + U+0301 -> ``é`` can happen inside;
- a BLOCK is a minimal pair (run of clean units, run of view units)
  whose concatenated keys are EQUAL, grown one unit at a time on the
  side whose key is a proper prefix of the other's (two prefixes of the
  same string are ordered, so the growth always finds the minimal block
  if one exists);
- a clean unit that cannot start a matching block is dropped exactly
  when all its characters are in the builder's ``PUNCT_CHARS`` - the
  only characters the pipeline can drop (whole punctuation tokens);
  matching is always tried first, so a kept ``...`` token still aligns;
  anything else is a hard error: ValueError with lang, position and
  context;
- inside a block both sides' per-character keys tile the same key
  string, and every view character maps to the clean character covering
  its LAST key position: 1:1 characters map to themselves, EXPANSIONS
  (one clean character -> several view characters: ``İ`` -> ``i`` +
  U+0307, ``ﬁ`` -> ``fi``) map all their view characters to the one
  clean index, and CONTRACTIONS (several clean characters -> one view
  character: ``e`` + U+0301 -> ``é``, Hangul jamo -> syllable) map the
  view character to the LAST clean character it absorbed - exactly the
  CorruptView and target conventions.

Performance: ``corrupt_asr_moses`` starts a Perl tokenizer and a Perl
detokenizer per call, so batch: ``make_views`` processes a whole list
in ONE call per (kind, lang).  ``make_view`` is the single-text
convenience wrapper (one Perl pair per call for the Moses kinds).
"""
from __future__ import annotations

import importlib.util
import sys
import unicodedata
from pathlib import Path

import numpy as np

from . import distill0 as d0
from .distill0 import TURKISH, corrupt_text

_REPO_ROOT = Path(__file__).resolve().parents[2]
_BUILD_EVALSETS_PATH = _REPO_ROOT / "scripts" / "sateval" / "build_evalsets.py"

#: View kinds, in student_data.VIEW_KINDS order.
VIEW_KINDS = ("clean", "nopunct_lower", "moses_lower", "lower",
              "moses_nopunct")

#: Which Moses implementation the Moses view kinds (``moses_lower``,
#: ``moses_nopunct``) use: ``"perl"`` = the mosestokenizer Perl wrapper,
#: i.e. the ``mosesne`` build (D16's decided corrupted benchmark; the
#: default, unchanged) or ``"sacre"`` = sacremoses 0.1.0 without
#: escaping, i.e. the ``sacrene`` build (Q26b; keeps Devanagari
#: conjuncts and Korean spaces).  The trainer overrides this module
#: constant (``train_byte_student.py --moses-backend``); the lead decides
#: the default (D16 keeps ``"perl"``).
MOSES_BACKEND = "perl"

_builder = None  # cached build_evalsets module (see _load_builder)


class ViewText(str):
    """The view text: a plain ``str`` carrying the clean->view alignment.

    It IS the view text (``str`` subclass: ``v == "..."``, ``len(v)``,
    ``v[i]``, slicing, tokenization all behave exactly like the
    underlying string), and ``v.text`` is the view text itself.
    ``kept_clean_idx`` / ``corr_pos_of_kept`` follow the
    ``distill0.CorruptView`` convention: entry k is the k-th NON-SPACE
    view character, sitting at view position ``corr_pos_of_kept[k]``
    and deriving from clean index ``kept_clean_idx[k]`` (expansions
    repeat a clean index; contractions take the last absorbed clean
    index).  Every kind returned by :func:`make_views` carries them
    (task Q6); :func:`map_clean_probs_view` maps targets through them.
    """

    __slots__ = ("kept_clean_idx", "corr_pos_of_kept")

    def __new__(cls, text, kept_clean_idx=None, corr_pos_of_kept=None):
        self = super().__new__(cls, text)
        if kept_clean_idx is not None:
            self.kept_clean_idx = np.asarray(kept_clean_idx, dtype=np.int64)
        if corr_pos_of_kept is not None:
            self.corr_pos_of_kept = np.asarray(corr_pos_of_kept,
                                               dtype=np.int64)
        return self

    @property
    def text(self) -> str:
        """The view text (this object)."""
        return self


def _exec_builder(spec):
    """Execute the builder module spec once; return the module."""
    module = importlib.util.module_from_spec(spec)
    sys.modules["build_evalsets"] = module
    try:
        spec.loader.exec_module(module)
        return module
    except BaseException:
        sys.modules.pop("build_evalsets", None)
        raise


def _load_builder():
    """Import ``scripts/sateval/build_evalsets.py`` once and cache it.

    Loaded by file path (no sys.path changes) and registered as
    ``build_evalsets`` in ``sys.modules`` so that any later import gets
    the same module object.  The corruption functions
    (``corrupt_asr_moses``, ``corrupt_asr_char``,
    ``preprocess_sentence``, ``PUNCT_CHARS``, ``MosesTokenizer``,
    ``MosesDetokenizer``) are used from it directly - importing, not
    copying, is what makes training views and benchmark eval sets the
    same function.

    The builder imports pyarrow lazily inside ``build_opus100`` (task
    Q6), so importing it needs no pyarrow in any environment.
    """
    global _builder
    if _builder is not None:
        return _builder
    spec = importlib.util.spec_from_file_location(
        "build_evalsets", _BUILD_EVALSETS_PATH)
    module = _exec_builder(spec)
    _builder = module
    return module


# ---------------------------------------------------------------------------
# clean -> view alignment (task Q6)
# ---------------------------------------------------------------------------
#: removed verbatim by preprocess_sentence (chr(8207), the right-to-left
#: mark) before NFKC; NFKD keeps it, so the key cannot skip it.
_REMOVED_BY_PREPROCESS = frozenset({chr(8207)})

_kd_cache: dict[str, str] = {}


def _kd(ch: str) -> str:
    """Alignment key of one character: NFKD then casefold, with any
    whitespace REMOVED, cached.

    The whitespace removal matters for the spacing-modifier family:
    NFKD(U+02DB OGONEK) is ``' ' + U+0328`` (a space plus the combining
    ogonek), and preprocess_sentence's NFKC therefore turns a clean
    U+02DB into a view SPACE followed by the combining mark - and view
    spaces are exactly the characters the alignment excludes, so a key
    containing a space could never match.  Stripping whitespace from
    the key compares precisely the non-space character content.
    """
    k = _kd_cache.get(ch)
    if k is None:
        k = "".join(c for c in unicodedata.normalize("NFKD", ch).casefold()
                    if not c.isspace())
        _kd_cache[ch] = k
    return k


def _align_error(clean: str, view: str, lang: str, kind: str, ci, vpos,
                 why: str) -> str:
    """Readable alignment failure message with position and context."""
    def ctx(s: str, p) -> str:
        if p is None:
            return "<end>"
        return ascii(s[max(0, p - 25):p + 25])

    return (f"clean->view alignment failed ({why}) for lang={lang!r} "
            f"kind={kind!r}: clean index {ci}, view position {vpos}; "
            f"clean context {ctx(clean, ci)}, view context "
            f"{ctx(view, vpos)}")


def _clean_units(clean: str, punct) -> list:
    """Units of the clean side: [(char_indices, char_keys, key, droppable)].

    A unit is a starter (canonical combining class 0) plus the
    following combining marks; ``key`` is the concatenation of the
    per-character keys.  Whitespace, the right-to-left mark and
    characters with an empty key (NFKC removes them) produce no view
    character: they break the current unit and are skipped.
    ``droppable``: every character of the unit is in ``punct`` (only
    punctuation tokens can be dropped).
    """
    units = []
    n = len(clean)
    i = 0
    while i < n:
        ch = clean[i]
        if ch.isspace() or ch in _REMOVED_BY_PREPROCESS:
            i += 1
            continue
        key = _kd(ch)
        if not key:
            i += 1
            continue
        start = i
        keys = [key]
        droppable = ch in punct
        i += 1
        while i < n:
            c2 = clean[i]
            if unicodedata.combining(c2) == 0 or c2.isspace() \
                    or c2 in _REMOVED_BY_PREPROCESS:
                break
            k2 = _kd(c2)
            if not k2:
                break
            keys.append(k2)
            droppable = droppable and c2 in punct
            i += 1
        units.append((list(range(start, i)), keys, "".join(keys), droppable))
    return units


def _view_units(view: str) -> list:
    """Units of the view side over its NON-SPACE characters:
    [(positions, char_keys, key)] with positions indexing ``view``.

    A unit is a starter plus the following combining marks (view spaces
    break units; they are not part of the alignment anyway).
    """
    units = []
    n = len(view)
    i = 0
    while i < n:
        ch = view[i]
        if ch.isspace():
            i += 1
            continue
        start = i
        keys = [_kd(ch)]
        i += 1
        while i < n:
            c2 = view[i]
            if c2.isspace() or unicodedata.combining(c2) == 0:
                break
            keys.append(_kd(c2))
            i += 1
        units.append((list(range(start, i)), keys, "".join(keys)))
    return units


def _match_block(cu, i, vu, j):
    """Minimal block (i2, j2) starting at clean unit i / view unit j:
    the unit runs [i..i2] and [j..j2] have EQUAL keys (None if none).

    Grows the side whose key is a proper prefix of the other's, one
    unit at a time.  Two prefixes of the same string are prefix-ordered,
    so any existing block is found, and the first equality along the
    growth path is the minimal one.
    """
    ck = cu[i][2]
    vk = vu[j][2]
    i2, j2 = i, j
    while True:
        if ck == vk:
            return i2, j2
        if ck.startswith(vk):
            j2 += 1
            if j2 >= len(vu):
                return None
            vk += vu[j2][2]
        elif vk.startswith(ck):
            i2 += 1
            if i2 >= len(cu):
                return None
            ck += cu[i2][2]
        else:
            return None


def _emit_block(cu, i0, i2, vu, j0, j2, kept: list, corr: list) -> None:
    """Append the per-view-character mapping of one matched block.

    Both sides' per-character keys tile the block's common key string;
    every view character maps to the clean character covering its LAST
    key position: expansions repeat the one clean index, contractions
    take the last absorbed clean index.
    """
    c_entries = []  # (clean_index, key_start, key_end)
    p = 0
    for i in range(i0, i2 + 1):
        for cidx, key in zip(cu[i][0], cu[i][1]):
            c_entries.append((cidx, p, p + len(key)))
            p += len(key)
    v_entries = []  # (view_position, key_start, key_end)
    p = 0
    for j in range(j0, j2 + 1):
        for vpos, key in zip(vu[j][0], vu[j][1]):
            v_entries.append((vpos, p, p + len(key)))
            p += len(key)
    ci = 0
    n_ce = len(c_entries)
    for vpos, s, e in v_entries:
        last = e - 1 if e > s else (s - 1 if s > 0 else 0)
        while c_entries[ci][2] <= last:
            ci += 1
            if ci >= n_ce:
                raise AssertionError("block key tiling mismatch")
        kept.append(c_entries[ci][0])
        corr.append(vpos)


def _align_view(clean: str, view: str, lang: str, kind: str):
    """(kept_clean_idx, corr_pos_of_kept): align ``view``'s non-space
    characters to ``clean`` (see the module docstring for the
    algorithm).  Raises ValueError with lang, position and context when
    a view character cannot be aligned.
    """
    punct = _load_builder().PUNCT_CHARS
    cu = _clean_units(clean, punct)
    vu = _view_units(view)
    kept: list[int] = []
    corr: list[int] = []
    i = j = 0
    ncu, nvu = len(cu), len(vu)
    while j < nvu:
        if i >= ncu:
            raise ValueError(_align_error(
                clean, view, lang, kind, None, vu[j][0][0],
                "clean text exhausted before the view"))
        # fast path: single-character units with equal keys (the
        # overwhelming majority of blocks)
        u = cu[i]
        v = vu[j]
        if u[2] == v[2] and len(u[0]) == 1 and len(v[0]) == 1:
            kept.append(u[0][0])
            corr.append(v[0][0])
            i += 1
            j += 1
            continue
        m = _match_block(cu, i, vu, j)
        if m is not None:
            i2, j2 = m
            _emit_block(cu, i, i2, vu, j, j2, kept, corr)
            i, j = i2 + 1, j2 + 1
            continue
        if cu[i][3]:        # all characters punct: a dropped token
            i += 1
            continue
        raise ValueError(_align_error(
            clean, view, lang, kind, cu[i][0][0], vu[j][0][0],
            "keys do not match and the clean character is not droppable"))
    while i < ncu:         # view exhausted: the rest must be droppable
        if not cu[i][3]:
            raise ValueError(_align_error(
                clean, view, lang, kind, cu[i][0][0], None,
                "clean characters left over after the view ended"))
        i += 1
    kci = np.asarray(kept, dtype=np.int64)
    cpk = np.asarray(corr, dtype=np.int64)
    n_ns = sum(1 for ch in view if not ch.isspace())
    if len(cpk) != n_ns:
        raise AssertionError(
            f"alignment produced {len(cpk)} entries for {n_ns} "
            f"non-space view characters (view {ascii(view[:40])})")
    if len(kci) > 1 and (np.diff(kci) < 0).any():
        raise AssertionError("kept_clean_idx must be non-decreasing")
    return kci, cpk


def _with_alignment(clean: str, view: str, lang: str, kind: str) -> ViewText:
    """Wrap one Moses-kind view text as a ViewText with its alignment."""
    kept, corr = _align_view(clean, view, lang, kind)
    return ViewText(view, kept, corr)


# ---------------------------------------------------------------------------
# the views
# ---------------------------------------------------------------------------
def _clean_view(text: str) -> ViewText:
    """Clean view with the identity alignment over the NON-SPACE view
    characters (same arrays as student_data._fallback_make_view's clean
    view).

    Spaces carry no entry, exactly like the corrupted views: a CANONICAL
    target array already gives a space the value of the last non-space
    character at or before it, so mapping through these arrays (each
    kept character absorbs the following spaces, max rule) and applying
    ``spread_full`` reproduces the plain identity mapping.
    """
    keep = np.asarray(
        [p for p, ch in enumerate(text) if not ch.isspace()],
        dtype=np.int64)
    return ViewText(text, keep, keep)


def _lower_view(text: str) -> ViewText:
    """``lower`` view with the exact alignment (no scan needed).

    The view is ``text.lower()`` - Python's whole-string lower, which is
    the per-character full lowercase mapping (the only contextual rule,
    Greek final sigma, replaces one character by one character, so
    positions are unaffected; the length check below guards that claim).
    Every lowercase expansion of clean character i (Turkish ``İ`` ->
    ``i`` + U+0307) therefore maps back to i.
    """
    view = text.lower()
    kept: list[int] = []
    corr: list[int] = []
    pos = 0
    for i, ch in enumerate(text):
        for c2 in ch.lower():
            if not c2.isspace():
                kept.append(i)
                corr.append(pos)
            pos += 1
    if pos != len(view):
        raise AssertionError(
            f"lower view length {len(view)} != per-character lowercase "
            f"length {pos} for {ascii(text[:40])}")
    return ViewText(view, kept, corr)


def _moses_nopunct(texts: list[str], lang: str) -> list[str]:
    """``corrupt_asr_moses``'s pipeline minus the final ``.lower()``.

    The imported function has no switch for the lowercasing, so this
    walks the same imported building blocks in the same order without
    it: ``MosesTokenizer(lang, no_escape=True)`` -> drop
    ``PUNCT_CHARS`` tokens -> ``MosesDetokenizer`` ->
    ``preprocess_sentence``.  ``make_views(t, "moses_lower", lang)``
    therefore equals ``[s.lower() for s in
    _moses_nopunct(t, lang)]`` whenever ``.lower()`` commutes with
    ``preprocess_sentence`` (it did on all 40,463 benchmark test
    sentences of the seven Q5 languages; tested).

    If the Moses tools cannot be constructed, the fallback mirrors
    ``corrupt_asr_char`` minus ``.lower()`` (character removal +
    ``preprocess_sentence``), just as ``corrupt_asr_moses`` falls back
    to ``corrupt_asr_char``.  The Perl processes are closed afterwards
    (``corrupt_asr_moses`` itself relies on garbage collection).
    """
    be = _load_builder()
    try:
        tokenizer = be.MosesTokenizer(lang, no_escape=True)
        try:
            detokenizer = be.MosesDetokenizer(lang)
        except Exception:
            tokenizer.close()
            raise
    except Exception:
        return [
            be.preprocess_sentence(
                "".join(c for c in s if c not in be.PUNCT_CHARS))
            for s in texts
        ]
    out = []
    try:
        for s in texts:
            kept = [t for t in tokenizer(s) if t not in be.PUNCT_CHARS]
            out.append(be.preprocess_sentence(detokenizer(kept)))
    finally:
        tokenizer.close()
        detokenizer.close()
    return out


def _moses_backend_texts(texts: list, lang: str, kind: str) -> list[str]:
    """The Moses corruption of one view kind under ``MOSES_BACKEND``.

    ``moses_lower`` runs the benchmark corruption verbatim (perl =
    ``corrupt_asr_moses(no_escape=True)``, the mosesne build; sacre =
    ``corrupt_asr_sacrene``, the sacrene build); ``moses_nopunct`` the
    same pipeline minus the final ``.lower()``.
    """
    backend = MOSES_BACKEND
    if backend == "perl":
        if kind == "moses_lower":
            return _load_builder().corrupt_asr_moses(texts, lang,
                                                     no_escape=True)
        if kind == "moses_nopunct":
            return _moses_nopunct(texts, lang)
    elif backend == "sacre":
        be = _load_builder()
        if kind == "moses_lower":
            return be.corrupt_asr_sacrene(texts, lang)
        if kind == "moses_nopunct":
            return be.corrupt_asr_sacrene(texts, lang, lower=False)
    else:
        raise ValueError(
            f"unknown MOSES_BACKEND {backend!r}: expected 'perl' or 'sacre'")
    raise AssertionError(f"unreachable: kind={kind!r} backend={backend!r}")


def make_views(texts, kind: str, lang: str,
               skip_misaligned: bool = False) -> list[str]:
    """Apply one view kind to every text; ONE batched call per (kind, lang).

    ``texts``: any iterable of flat (newline-free) strings - Moses
    refuses newlines.  Returns the list of view texts (every one a
    :class:`ViewText`, i.e. a plain ``str`` that also carries
    ``kept_clean_idx`` / ``corr_pos_of_kept``), same order and length.
    The Moses kinds start one Perl tokenizer/detokenizer pair for the
    whole list, so batch here rather than calling :func:`make_view` per
    text.

    ``skip_misaligned`` (training data only, 9 Dec): a Moses-kind text whose
    clean->view alignment fails (``_align_view`` raises ValueError; seen on
    Arabic web text where a comma precedes a combining mark) becomes
    ``None`` instead of failing the whole batch; the caller drops it and
    counts it.  Evaluation never sets it.
    """
    texts = list(texts)
    if kind == "clean":
        return [_clean_view(t) for t in texts]
    if kind == "lower":
        return [_lower_view(t) for t in texts]
    if kind == "nopunct_lower":
        turkish = lang in TURKISH
        out = []
        for t in texts:
            cv = corrupt_text(t, turkish=turkish)
            out.append(ViewText(cv.text, cv.kept_clean_idx,
                                cv.corr_pos_of_kept))
        return out
    if kind in ("moses_lower", "moses_nopunct"):
        # moses_lower: SaT's benchmark corruption verbatim, under
        # MOSES_BACKEND (perl = the mosesne build; sacre = the sacrene
        # build).
        out = _moses_backend_texts(texts, lang, kind)
        if not skip_misaligned:
            return [_with_alignment(c, v, lang, kind)
                    for c, v in zip(texts, out)]
        res = []
        for c, v in zip(texts, out):
            try:
                res.append(_with_alignment(c, v, lang, kind))
            except ValueError:
                res.append(None)
        return res
    raise ValueError(
        f"unknown view kind {kind!r}; expected one of {VIEW_KINDS}")


def make_view(text: str, kind: str, lang: str) -> str:
    """View text of one text: ``make_views([text], kind, lang)[0]``.

    Convenience wrapper (student_data's per-piece path probes it); in
    hot paths use :func:`make_views` - the Moses kinds start a Perl
    tokenizer/detokenizer pair per call.
    """
    return make_views([text], kind, lang)[0]


def map_clean_probs_view(clean_probs, view, n_clean: int) -> np.ndarray:
    """``distill0.map_clean_probs`` correct for repeated ``kept_clean_idx``
    entries (expansions: one clean character became several view
    characters, e.g. Turkish ``İ`` -> ``i`` + U+0307 or NFKC ``ﬁ`` ->
    ``fi``).

    ``np.maximum.reduceat`` - the reduction inside
    ``distill0.map_clean_probs`` - reduces the EMPTY slice
    ``probs[indices[k]:indices[k+1]]`` to ``probs[indices[k]]`` when two
    entries repeat a clean index, so a boundary probability lands on
    EVERY view character of the expansion instead of only the last.
    The target rule (boundary after clean character i -> last kept view
    character at or before i) wants it on the LAST one only, so this
    function keeps the merged maximum of each repeated run on its last
    view character and sets the earlier run members to 0.  Without
    repeats it is identical to ``distill0.map_clean_probs``.

    Returns the raw mapped array (values only at kept positions, spaces
    left at 0; apply ``distill0.spread_full`` afterwards, exactly as for
    ``map_clean_probs``).
    """
    if not (hasattr(view, "kept_clean_idx")
            and hasattr(view, "corr_pos_of_kept")):
        raise TypeError(
            "map_clean_probs_view needs a view carrying the alignment "
            "arrays (kept_clean_idx / corr_pos_of_kept), got "
            f"{type(view).__name__}")
    mapped = d0.map_clean_probs(clean_probs, view, n_clean)
    kci = np.asarray(view.kept_clean_idx, dtype=np.int64)
    cpk = np.asarray(view.corr_pos_of_kept, dtype=np.int64)
    if len(kci) > 1:
        not_last = np.zeros(len(kci), dtype=bool)
        not_last[:-1] = kci[1:] == kci[:-1]
        mapped[cpk[not_last]] = 0.0
    return mapped
