"""spaCy adapter.

Variants:
- "sentencizer": the rule-based spaCy sentencizer on spacy.blank(lang) +
  add_pipe("sentencizer"). No training data; uses lang-specific tokenizer rules.
- "pipeline": the per-language core/news *_sm pipeline (sentence boundaries
  from senter or parser, whatever the model ships). Languages with an sm
  pipeline: en, de, fr, it, pl, ru, es. (No Turkish pipeline exists.)
- "xx_sent_ud": the multilingual xx_sent_ud_sm model (senter trained on UD).
Native char offsets from doc.sents (sent.end_char), the preferred source.
"""
from __future__ import annotations

import common

NAME = "spacy"

PIPE_MODELS = {
    "en": "en_core_web_sm", "de": "de_core_news_sm", "fr": "fr_core_news_sm",
    "it": "it_core_news_sm", "pl": "pl_core_news_sm", "ru": "ru_core_news_sm",
    "es": "es_core_news_sm",
}
INFO: dict[str, str] = {}


def variants() -> list[str]:
    return ["sentencizer", "senter", "pipeline", "xx_sent_ud"]


def supports(variant: str, lang: str, treebank: str) -> bool:
    if variant == "sentencizer":
        return lang in {"en", "de", "fr", "it", "pl", "ru", "es", "tr"}
    if variant in ("pipeline", "senter"):
        return lang in PIPE_MODELS
    return lang in {"en", "de", "fr", "it", "pl", "ru", "es", "tr"}


_cache = {}


def load(variant: str, lang: str, treebank: str):
    import spacy

    key = (variant, lang)
    if key not in _cache:
        if variant == "sentencizer":
            nlp = spacy.blank(lang)
            nlp.add_pipe("sentencizer")
            INFO[f"components_{lang}"] = ",".join(nlp.pipe_names)
        elif variant in ("pipeline", "senter"):
            model = PIPE_MODELS[lang]
            if variant == "senter":
                # parser excluded; the model ships a senter but it sits in the
                # config's disabled list - enable it explicitly.
                nlp = spacy.load(model, exclude=["ner", "tagger", "lemmatizer",
                                                 "attribute_ruler", "morphologizer",
                                                 "parser"])
                if "senter" in nlp.component_names:
                    nlp.enable_pipe("senter")
            else:
                nlp = spacy.load(model, exclude=["ner", "tagger", "lemmatizer",
                                                 "attribute_ruler", "morphologizer"])
            INFO[f"components_{lang}"] = ",".join(nlp.pipe_names)
            if variant == "senter" and "senter" not in nlp.pipe_names:
                raise RuntimeError(f"{model} ships no senter component")
        else:
            nlp = spacy.load("xx_sent_ud_sm")
            INFO[f"components_{lang}"] = ",".join(nlp.pipe_names)
        nlp.max_length = max(2_000_000, nlp.max_length)
        _cache[key] = nlp
    nlp = _cache[key]

    def segment(text: str) -> set[int]:
        doc = nlp(text)
        return {common.snap_end(text, s.end_char) for s in doc.sents}

    return segment
