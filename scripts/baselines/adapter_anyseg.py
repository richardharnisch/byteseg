"""anySeg adapter (anyseg PyPI wheel; Rust implementation, ru + es only).

anyseg.sentenize(text, lang=...) -> list[Span(start, end, text)] with EXACT
char offsets into the unaltered text (native offsets; prefer these).
Rules + lexicon based; see AUDIT notes for training-data provenance.
"""
from __future__ import annotations

import common

NAME = "anyseg"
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
