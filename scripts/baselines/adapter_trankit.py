"""Trankit adapter ( transformer-based multilingual pipeline).

Runs under sat-cascade/envs/trankit (own venv: trankit pins an older
transformers/tokenizers than the main venv).
p.sentence_split(text) -> list of sentence strings; Trankit's returned text
may differ from the input (character-level normalization), so strict mapping
first, diff alignment fallback.
"""
from __future__ import annotations

import common

NAME = "trankit"
LANGS = {"en", "de", "fr", "it", "pl", "ru", "es", "tr"}  # verified at load time
_cache = {}
INFO: dict[str, str] = {}


def variants() -> list[str]:
    return ["sentence_split"]


def supports(variant: str, lang: str, treebank: str) -> bool:
    return lang in LANGS


def load(variant: str, lang: str, treebank: str):
    from trankit import Pipeline

    name = {"en": "english", "de": "german", "fr": "french", "it": "italian",
            "pl": "polish", "ru": "russian", "es": "spanish",
            "tr": "turkish"}[lang]
    if lang not in _cache:
        import torch
        torch.set_num_threads(4)
        # trankit 1.1.2: Pipeline(lang=..., gpu=..., cache_dir=...);
        # language arg is the FULL name, not the ISO code.
        p = Pipeline(lang=name, gpu=False, cache_dir=str(common.OUT / "trankit_models"))
        INFO[f"model_{lang}"] = name
        _cache[lang] = p
    p = _cache[lang]

    def segment(text: str) -> set[int]:
        # trankit 1.1.2 has no sentence_split(); ssplit(text) returns a dict
        # with sentences[].dspan = (start, end) native char offsets in `text`.
        out = p.ssplit(text)
        return {common.snap_end(text, s["dspan"][1]) for s in out["sentences"]}

    return segment
