"""segtok adapter - regex sentence splitter with per-language-ish rules
(hand-written regexes; supports many largely European languages).
segtok.segmenter.split_sentences(text) -> list of sentence strings.
segtok is known to occasionally rewrite quote characters - strict mapping
first, aligned diff fallback.
"""
from __future__ import annotations

import common

NAME = "segtok"
TOOL_VERSION_PACKAGES = ["segtok"]
LANGS = {"en", "de", "fr", "it", "pl", "ru", "es", "tr"}  # regexes are latin-script oriented


def variants() -> list[str]:
    return ["default"]


def supports(variant: str, lang: str, treebank: str) -> bool:
    return lang in LANGS


def load(variant: str, lang: str, treebank: str):
    from segtok.segmenter import split_single, split_multi

    def segment(text: str) -> set[int]:
        sents = split_single(text)
        return common.check_map(text, sents)

    return segment


# ---- final_eval path (additive) -----------------------------------------

def bench_langs(variant: str, bench_langs=None) -> list[str]:
    """Hand-written regexes with no language selection (AUDIT.md): runs on
    every benchmark language (latin-script oriented, noted there)."""
    return list(bench_langs) if bench_langs is not None else []


def bench_load(variant: str, lang: str, threads: int = 1):
    """(segment_fn, model_files); regexes, no model files."""
    return load(variant, lang, None), []
