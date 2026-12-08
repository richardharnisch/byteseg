"""razdel adapter - Russian segmenter (uses rules + a Russian sentence corpus
statistics; docs: trained on 'OpenCorpora... ' - the quoted training set is
the Russian part of the "sentence corpus" maintained in natasha/razdel repo).
razdel.segment(text) yields Span objects with .start/.stop char offsets
(native offsets).
"""
from __future__ import annotations

import common

NAME = "razdel"
TOOL_VERSION_PACKAGES = ["razdel"]
LANGS = {"ru"}


def variants() -> list[str]:
    return ["default"]


def supports(variant: str, lang: str, treebank: str) -> bool:
    return lang in LANGS


def load(variant: str, lang: str, treebank: str):
    import razdel

    def segment(text: str) -> set[int]:
        return {common.snap_end(text, s.stop) for s in razdel.sentenize(text)}

    return segment


# ---- final_eval path (additive) -----------------------------------------

def bench_langs(variant: str, bench_langs=None) -> list[str]:
    bench = list(bench_langs) if bench_langs is not None else []
    return [l for l in bench if l in LANGS]


def bench_load(variant: str, lang: str, threads: int = 1):
    """(segment_fn, model_files); rule-based, no model files."""
    return load(variant, lang, None), []
