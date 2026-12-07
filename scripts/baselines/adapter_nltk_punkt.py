"""NLTK Punkt adapter.

Variants:
- "fit": PunktTrainer trained unsupervised on the treebank's OWN train split
  (data/built/<TB>/train/text.txt) by scripts/baselines/fit_punkt.py, which
  mirrors scripts/run_eval.py run_punkt: PunktTrainer().train(train_text,
  finalize=True, verbose=False). Same training recipe as the study's
  existing "Punkt (fit per treebank)" row.
- "pretrained": the NLTK-distributed per-language Punkt pickle
  (nltk.download('punkt_tab')), used where it exists for our languages.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import common

NAME = "punkt"

MODEL_DIR = common.OUT / "punkt_models"

# NLTK pretrained Punkt language pickles that exist for our 8 languages
# (verified at runtime from nltk.data; filled by find_pretrained()).
LANG2NAMES = {
    "en": "english", "de": "german", "fr": "french", "it": "italian",
    "pl": "polish", "ru": "russian", "es": "spanish", "tr": "turkish",
}


def find_pretrained() -> set[str]:
    """Which of our languages have a pretrained NLTK Punkt model installed."""
    try:
        from nltk.tokenize.punkt import PunktTokenizer
        import nltk
        avail = set()
        for lang, name in LANG2NAMES.items():
            try:
                PunktTokenizer(name)  # raises LookupError if missing
                avail.add(lang)
            except LookupError:
                pass
        return avail
    except Exception:
        return set()


AVAILABLE_PRETRAINED = find_pretrained()


def variants() -> list[str]:
    return ["fit", "pretrained"]


def supports(variant: str, lang: str, treebank: str) -> bool:
    if variant == "fit":
        return (MODEL_DIR / f"{treebank}.pkl").exists()
    return lang in AVAILABLE_PRETRAINED


_cache = {}


def load(variant: str, lang: str, treebank: str):
    from nltk.tokenize.punkt import PunktSentenceTokenizer, PunktTokenizer

    key = (variant, lang, treebank)
    if key not in _cache:
        if variant == "fit":
            with open(MODEL_DIR / f"{treebank}.pkl", "rb") as f:
                tok = pickle.load(f)
            if not isinstance(tok, PunktSentenceTokenizer):
                tok = PunktSentenceTokenizer(tok)
        else:
            tok = PunktTokenizer(LANG2NAMES[lang])
        _cache[key] = tok

    tok = _cache[key]

    def segment(text: str) -> set[int]:
        sents = tok.tokenize(text)
        return common.check_map(text, sents)

    return segment
