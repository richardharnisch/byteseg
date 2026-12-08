"""Blingfire adapter (Microsoft BlingFire LD sentence model).

Default sentence splitter: blingfire.textToSentence (built-in LD model
trained on Microsoft data - details unpublished, "2.5B sentences" claim in
their README; treat training data as unverified).
Blingfire may return sentences WITHOUT the inter-sentence whitespace, so the
strict mapping can fail - then fall back to the aligned diff mapper.
If the Python binding exposes textToSentencesWithOffsets, prefer it.
"""
from __future__ import annotations

import common

NAME = "blingfire"
TOOL_VERSION_PACKAGES = ["blingfire"]
LANGS = {"en", "de", "fr", "it", "pl", "ru", "es", "tr"}  # one generic model


def variants() -> list[str]:
    return ["default"]


def supports(variant: str, lang: str, treebank: str) -> bool:
    return lang in LANGS


def load(variant: str, lang: str, treebank: str):
    import blingfire

    def segment(text: str) -> set[int]:
        out = blingfire.text_to_sentences(text)
        sents = out.split("\n") if isinstance(out, str) else list(out)
        return common.check_map(text, sents)

    return segment


# ---- final_eval path (additive) -----------------------------------------

def bench_langs(variant: str, bench_langs=None) -> list[str]:
    """One generic model, no language selection (AUDIT.md): every benchmark
    language."""
    return list(bench_langs) if bench_langs is not None else []


def bench_load(variant: str, lang: str, threads: int = 1):
    """(segment_fn, model_files); generic sbd.bin, no per-language files."""
    return load(variant, lang, None), []
