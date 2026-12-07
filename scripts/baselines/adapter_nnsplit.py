"""nnsplit adapter (fnl/nnsplit; Rust+ONNX GRU model).

Supported prebuilt models cover {de, en, fr, ru, tr} of our languages
(no es, it, pl models - verified at runtime).
Runs under sat-cascade/envs/nnsplit (Python 3.10): nnsplit ships wheels only
up to cp310 and <=0.2.2 was yanked from PyPI, so py3.12 is impossible.
split() returns nested Split objects; str(Split) yields the exact substring,
so strict mapping applies.
"""
from __future__ import annotations

import common

NAME = "nnsplit"
CODES = {"en": "en", "de": "de", "fr": "fr", "ru": "ru", "tr": "tr"}


def _available() -> set[str]:
    try:
        from nnsplit import NNSplit
        have = set()
        for code in CODES.values():
            try:
                NNSplit.load(code)
                have.add(code)
            except Exception:
                pass
        return have
    except Exception:
        return set()


AVAILABLE = None


def variants() -> list[str]:
    return ["default"]


def supports(variant: str, lang: str, treebank: str) -> bool:
    global AVAILABLE
    if AVAILABLE is None:
        AVAILABLE = _available()
    return lang in AVAILABLE and {lang: lang}.get(lang) in CODES


_cache = {}


def load(variant: str, lang: str, treebank: str):
    from nnsplit import NNSplit

    if lang not in _cache:
        _cache[lang] = NNSplit.load(CODES[lang])

    splitter = _cache[lang]

    def segment(text: str) -> set[int]:
        out = splitter.split([text])[0]
        return common.check_map(text, [str(s) for s in out])

    return segment
