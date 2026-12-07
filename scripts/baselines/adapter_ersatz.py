"""Ersatz adapter (Wicks & Post, ACL 2021; pip `ersatz` 1.0.0).

Runs under sat-cascade/envs/ersatz (Python 3.9): ersatz pins torch==1.7.1 which
has no wheels for Python >= 3.10, so it CANNOT go into the main venv.

Per-language monolingual models {en, de, es, fr, pl, ru, tr} as listed in
ersatz.utils.MODELS (each with documented training data); for languages with
no monolingual model (it) falls back to default-multilingual ("wmtlangs").
Model selection records which model file was used.
"""
from __future__ import annotations

import common

NAME = "ersatz"
MONO = {"en", "de", "es", "fr", "pl", "ru", "tr"}
LANGS = MONO | {"it"}  # 'it' via the multilingual model

INFO: dict[str, str] = {}


def variants() -> list[str]:
    return ["default"]


def supports(variant: str, lang: str, treebank: str) -> bool:
    return lang in LANGS


_cache = {}


def load(variant: str, lang: str, treebank: str):
    # NOTE: `ersatz.split` is ambiguous - the package attribute resolves to
    # the SUBMODULE ersatz.split (a module), not the wrapper function from
    # ersatz/__init__.py (TypeError: 'module' object is not callable).
    # Call the inner split implementation directly with a filled DummyArgs.
    from ersatz import DummyArgs
    from ersatz.split import split as ersatz_split_impl
    from ersatz.utils import get_model_path

    model = lang if lang in MONO else "default-multilingual"
    INFO["model_used"] = model
    INFO["model_path"] = get_model_path(model)  # downloads on first use

    def segment(text: str) -> set[int]:
        args = DummyArgs()
        args.model = model
        args.text = text
        args.input = None
        args.output = None
        args.batch_size = 16
        args.candidates = "multilingual"
        args.cpu = True
        args.columns = None
        args.delimiter = "\t"
        args.list = True
        sents = ersatz_split_impl(args)
        return common.check_map(text, sents)

    return segment
