"""PySBD adapter (rule-based, pretrained rules per language).

Runs per paragraph, language-specific rules, clean=False - identical settings
to scripts/run_eval.py run_pysbd.

Smoke protocol: load(variant, lang, treebank) with the 8 smoke languages.
final_eval protocol (additive): bench_langs()/bench_load() key everything by
the benchmark language; support is pysbd's own language registry
(pysbd.languages.LANGUAGE_CODES), not the smoke subset.
"""
from __future__ import annotations

import common

NAME = "pysbd"
TOOL_VERSION_PACKAGES = ["pysbd"]
# Verified at runtime (pysbd Psycholinguistic... no - the `pysbd.lang` modules);
# pysbd ships rule sets per language, check module presence.
_langs = None


def _available() -> set[str]:
    global _langs
    if _langs is None:
        import pysbd.languages as PL
        # languages with a dedicated pysbd rule module
        have = set()
        for code, name in {"en": "English", "de": "Deutsch", "fr": "French",
                           "it": "Italian", "pl": "Polish", "ru": "Russian",
                           "es": "Spanish", "tr": "Turkish"}.items():
            if hasattr(PL, name):
                have.add(code)
        _langs = have
    return _langs


def variants() -> list[str]:
    return ["default"]


def supports(variant: str, lang: str, treebank: str) -> bool:
    return lang in _available()


def bench_langs(variant: str, bench_langs=None) -> list[str]:
    """Benchmark languages pysbd itself declares rules for (its registry,
    pysbd.languages.LANGUAGE_CODES; all 23 codes instantiate and segment)."""
    import pysbd.languages as PL
    bench = list(bench_langs) if bench_langs is not None else []
    return [l for l in bench if l in PL.LANGUAGE_CODES]


_cache = {}


def load(variant: str, lang: str, treebank: str):
    import pysbd

    if lang not in _cache:
        _cache[lang] = pysbd.Segmenter(language=lang, clean=False, char_span=False)

    seg = _cache[lang]

    def segment(text: str) -> set[int]:
        out = []
        for para in text.split("\n\n"):
            out.extend(seg.segment(para))
        return common.check_map(text, out)

    return segment


def bench_load(variant: str, lang: str, threads: int = 1):
    """final_eval path: (segment_fn, model_files).  Same settings as the
    smoke protocol (per-paragraph, clean=False); rule-based, no model
    files."""
    return load(variant, lang, None), []
