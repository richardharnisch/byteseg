"""syntok adapter - generic tokenizer/segmenter (language-agnostic rules).

syntok.segmenter.process(text) yields paragraphs -> sentences -> tokens; the
Token.offset docstring claims "position in the original text", but offsets
RESTART at 0 for every paragraph (verified empirically; known upstream
quirk). Workaround: run process() on each "\\n\\n"-separated paragraph
separately and add a base offset = the paragraph's start in the full slice.
Token offsets inside a paragraph are then absolute, so the sentence-end
offset = base + last token offset + len(last token value).
syntok has a single generic rule set (hand-written; no training data, no
per-language models).
"""
from __future__ import annotations

import common

NAME = "syntok"
TOOL_VERSION_PACKAGES = ["syntok"]
LANGS = {"en", "de", "fr", "it", "pl", "ru", "es", "tr"}


def variants() -> list[str]:
    return ["default"]


def supports(variant: str, lang: str, treebank: str) -> bool:
    return lang in LANGS


def load(variant: str, lang: str, treebank: str):
    import syntok.segmenter as segmenter

    def segment(text: str) -> set[int]:
        offs = set()
        base = 0
        for para in text.split("\n\n"):
            for paragraph in segmenter.process(para):
                for sentence in paragraph:
                    toks = list(sentence)
                    if toks:
                        t = toks[-1]
                        offs.add(base + t.offset + len(t.value))
            base += len(para) + 2  # the "\n\n" separator
        return {common.snap_end(text, o) for o in offs}

    return segment


# ---- final_eval path (additive) -----------------------------------------

def bench_langs(variant: str, bench_langs=None) -> list[str]:
    """One generic rule set, no language selection (AUDIT.md): every
    benchmark language."""
    return list(bench_langs) if bench_langs is not None else []


def bench_load(variant: str, lang: str, threads: int = 1):
    """(segment_fn, model_files); hand-written rules, no model files."""
    return load(variant, lang, None), []
