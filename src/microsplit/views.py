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
  expand characters); apostrophe tokens like ``'s`` survive in en/fr/it
  while a bare ``'`` token is dropped.

This module (task Q5) builds the view text: every returned value IS a
``str`` (equality, slicing, tokenization are plain-string).  For the two
kinds whose clean->view alignment is already defined by distill0
(``clean``, ``nopunct_lower``) :class:`ViewText` also carries the
CorruptView-style alignment arrays, because the consumer
(``student_data.piece_targets``) reads ``view.text`` and, absent a
dedicated mapper, maps targets via ``distill0.map_clean_probs`` - with
these arrays the consumer keeps working and produces blocks identical
to its distill0 fallback (verified in tests).  The alignment for the
other kinds (``lower``, ``moses_lower``, ``moses_nopunct``) and the
``map_clean_probs_view`` mapper are task Q6; those kinds are returned
as plain ``str`` until then.

Kinds (student_data.VIEW_KINDS order):

- ``clean``         identity (value-identical; a ViewText carrying the
                    identity alignment).
- ``nopunct_lower`` the G0c corruption: the text of
                    ``distill0.corrupt_text(text, turkish=lang in
                    distill0.TURKISH)``.
- ``moses_lower``   SaT's benchmark corruption verbatim:
                    ``corrupt_asr_moses(texts, lang, no_escape=True)``
                    imported from ``build_evalsets``.  Equals the
                    ``-corrupted-asr-mosesne`` eval sets sentence for
                    sentence (verified in tests on all ud/opus100/ersatz
                    files of en de ru tr hi ko zh).
- ``lower``         exactly the lowercasing step the benchmark
                    corruption uses: ``text.lower()`` (Python's
                    whole-string lower, so Turkish ``İ`` becomes the
                    two-code-point ``i̇``; no ``preprocess_sentence``,
                    matching ``clean`` = identity).
- ``moses_nopunct`` the same Moses steps as ``moses_lower`` without
                    the final ``.lower()``.

Performance: ``corrupt_asr_moses`` starts a Perl tokenizer and a Perl
detokenizer per call, so batch: ``make_views`` processes a whole list
in ONE call per (kind, lang).  ``make_view`` is the single-text
convenience wrapper (one Perl pair per call for the Moses kinds).
"""
from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np

from .distill0 import TURKISH, corrupt_text

_REPO_ROOT = Path(__file__).resolve().parents[2]
_BUILD_EVALSETS_PATH = _REPO_ROOT / "scripts" / "sateval" / "build_evalsets.py"

#: View kinds, in student_data.VIEW_KINDS order.
VIEW_KINDS = ("clean", "nopunct_lower", "moses_lower", "lower",
              "moses_nopunct")

_builder = None  # cached build_evalsets module (see _load_builder)


class ViewText(str):
    """The view text: a plain ``str`` that may also carry the
    clean->view alignment.

    It IS the view text (``str`` subclass: ``v == "..."``, ``len(v)``,
    ``v[i]``, slicing, tokenization all behave exactly like the
    underlying string), and ``v.text`` is the view text itself.
    ``kept_clean_idx`` / ``corr_pos_of_kept`` follow the
    ``distill0.CorruptView`` convention: the k-th kept non-space clean
    character sits at clean index ``kept_clean_idx[k]`` and at view
    position ``corr_pos_of_kept[k]``.  They are present exactly for
    the kinds whose alignment distill0 already defines (``clean``,
    ``nopunct_lower``); for the other kinds they are absent until Q6
    provides ``map_clean_probs_view``.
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


def _exec_builder(spec, pyarrow_stub: bool):
    """Execute the builder module spec once; return the module.

    With ``pyarrow_stub``: satisfy its module-level
    ``import pyarrow.parquet`` with throwaway stub modules that are
    removed again afterwards - the stub must never stay in
    ``sys.modules``, because packages imported later (transformers
    probes ``pyarrow.__version__``) treat a versionless stub as a
    broken pyarrow, while a missing pyarrow they handle fine.
    """
    module = importlib.util.module_from_spec(spec)
    sys.modules["build_evalsets"] = module
    if pyarrow_stub:
        stub = types.ModuleType("pyarrow")
        stub.parquet = types.ModuleType("pyarrow.parquet")
        sys.modules["pyarrow"] = stub
        sys.modules["pyarrow.parquet"] = stub.parquet
    try:
        spec.loader.exec_module(module)
        return module
    except BaseException:
        sys.modules.pop("build_evalsets", None)
        raise
    finally:
        if pyarrow_stub:
            sys.modules.pop("pyarrow", None)
            sys.modules.pop("pyarrow.parquet", None)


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

    The builder also imports pyarrow at module level, but uses it only
    in ``build_opus100`` (the HF parquet downloader), which nothing here
    calls.  In environments without pyarrow (e.g. .venv) the import is
    retried with a throwaway stub (see :func:`_exec_builder`);
    environments that have pyarrow (e.g. envs/sateval) import normally.
    """
    global _builder
    if _builder is not None:
        return _builder
    spec = importlib.util.spec_from_file_location(
        "build_evalsets", _BUILD_EVALSETS_PATH)
    try:
        module = _exec_builder(spec, pyarrow_stub=False)
    except ModuleNotFoundError as exc:
        if exc.name != "pyarrow":
            raise
        module = _exec_builder(spec, pyarrow_stub=True)
    _builder = module
    return _builder


def _clean_view(text: str) -> ViewText:
    """Clean view with the identity alignment (same arrays as
    student_data._fallback_make_view's clean CorruptView)."""
    idx = np.arange(len(text), dtype=np.int64)
    return ViewText(text, idx, idx)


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


def make_views(texts, kind: str, lang: str) -> list[str]:
    """Apply one view kind to every text; ONE batched call per (kind, lang).

    ``texts``: any iterable of flat (newline-free) strings - Moses
    refuses newlines.  Returns the list of view texts (``ViewText``
    for ``clean`` / ``nopunct_lower``, plain ``str`` for the other
    kinds), same order and length.  The Moses kinds start one Perl
    tokenizer/detokenizer pair for the whole list, so batch here
    rather than calling :func:`make_view` per text.
    """
    texts = list(texts)
    if kind == "clean":
        return [_clean_view(t) for t in texts]
    if kind == "lower":
        return [t.lower() for t in texts]
    if kind == "nopunct_lower":
        turkish = lang in TURKISH
        out = []
        for t in texts:
            cv = corrupt_text(t, turkish=turkish)
            out.append(ViewText(cv.text, cv.kept_clean_idx,
                                cv.corr_pos_of_kept))
        return out
    if kind == "moses_lower":
        # SaT's benchmark corruption (the mosesne variant), verbatim.
        return _load_builder().corrupt_asr_moses(texts, lang,
                                                 no_escape=True)
    if kind == "moses_nopunct":
        return _moses_nopunct(texts, lang)
    raise ValueError(
        f"unknown view kind {kind!r}; expected one of {VIEW_KINDS}")


def make_view(text: str, kind: str, lang: str) -> str:
    """View text of one text: ``make_views([text], kind, lang)[0]``.

    Convenience wrapper (student_data's per-piece fallback probes it);
    in hot paths use :func:`make_views` - the Moses kinds start a Perl
    tokenizer/detokenizer pair per call.
    """
    return make_views([text], kind, lang)[0]
