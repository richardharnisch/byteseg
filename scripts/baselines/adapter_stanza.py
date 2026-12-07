"""Stanza adapter - tokenize processor, default per-language packages.

Variant "tokenize": stanza.Pipeline(lang, processors="tokenize",
use_gpu=False). The default package per language is whatever stanza's
resources.json says (downloaded to ~/stanza_resources); the exact model dir
is recorded in INFO["model_dir_<lang>"] so the underlying UD treebank is
auditable. Native char offsets from token.start_char/end_char.
"""
from __future__ import annotations

import common

NAME = "stanza"
LANGS = {"en", "de", "fr", "it", "pl", "ru", "es", "tr"}
INFO: dict[str, str] = {}


def variants() -> list[str]:
    return ["tokenize"]


def supports(variant: str, lang: str, treebank: str) -> bool:
    return lang in LANGS


_cache = {}


def _record_model_dir(lang: str) -> None:
    """Record which UD treebank the DEFAULT tokenize package for `lang` is -
    authoritative source: stanza's own downloaded resources.json."""
    try:
        import json
        from stanza.resources.common import load_resources_json
        res = load_resources_json()
        default_model = res[lang]["default_processors"]["tokenize"]["model"]
        INFO[f"default_model_{lang}"] = default_model
        procs = res[lang].get("tokenize_processors", {})
        if default_model in procs:
            INFO[f"model_path_{lang}"] = procs[default_model]["model_path"]
    except Exception as e:  # noqa: BLE001
        INFO[f"model_path_{lang}"] = f"lookup-failed: {type(e).__name__}"


def load(variant: str, lang: str, treebank: str):
    import stanza

    if lang not in _cache:
        import torch
        torch.set_num_threads(4)
        nlp = stanza.Pipeline(
            lang=lang, processors="tokenize", use_gpu=False,
            logging_level="WARN", verbose=False)
        try:
            model_dir = str(nlp.processors["tokenize"]._pipeline[0].model_dict["save_dir"])
        except Exception:
            model_dir = "?"
        INFO[f"model_dir_{lang}"] = str(model_dir)
        try:
            _record_model_dir(lang)
        except Exception:
            pass
        _cache[lang] = nlp
    nlp = _cache[lang]

    def segment(text: str) -> set[int]:
        doc = nlp(text)
        offs = set()
        for sent in doc.sentences:
            toks = [t for t in sent.tokens if t is not None]
            if toks:
                offs.add(toks[-1].end_char)
        return {common.snap_end(text, o) for o in offs}

    return segment
