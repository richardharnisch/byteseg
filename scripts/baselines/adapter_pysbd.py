"""PySBD adapter (rule-based, pretrained rules per language).

Runs per paragraph, language-specific rules, clean=False - identical settings
to scripts/run_eval.py run_pysbd.
"""
from __future__ import annotations

import common

NAME = "pysbd"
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
