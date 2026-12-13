"""anySeg adapter (anyseg PyPI wheel; Rust implementation, ru + es only).

anyseg.sentenize(text, lang=...) -> list[Span(start, end, text)] with EXACT
char offsets into the unaltered text (native offsets; prefer these).
Rules + lexicon based; see AUDIT notes for training-data provenance.
"""
from __future__ import annotations

import common

NAME = "anyseg"
TOOL_VERSION_PACKAGES = ["anyseg"]
LANGS = {"ru", "es"}


def variants() -> list[str]:
    return ["default"]


def supports(variant: str, lang: str, treebank: str) -> bool:
    return lang in LANGS


def load(variant: str, lang: str, treebank: str):
    from anyseg import sentenize

    def segment(text: str) -> set[int]:
        spans = sentenize(text, lang=lang)
        return {common.snap_end(text, s.end) for s in spans}

    return segment


# ---- final_eval path (additive) -----------------------------------------

def bench_langs(variant: str, bench_langs=None) -> list[str]:
    """Languages anyseg itself accepts: probe Segmenter(lang) for every
    benchmark code (raises ValueError for unsupported languages)."""
    from anyseg import Segmenter
    bench = list(bench_langs) if bench_langs is not None else []
    ok = []
    for l in bench:
        try:
            Segmenter(l)
            ok.append(l)
        except Exception:
            pass
    return ok


def bench_load(variant: str, lang: str, threads: int = 1):
    """(segment_fn, model_files); rules + per-language lists, no model
    files."""
    return load(variant, lang, None), []
