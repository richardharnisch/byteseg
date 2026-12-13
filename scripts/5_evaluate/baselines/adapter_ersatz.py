"""Ersatz adapter (Wicks & Post, ACL 2021; pip `ersatz` 1.0.0).

Runs under envs/ersatz (Python 3.9): ersatz pins torch==1.7.1 which
has no wheels for Python >= 3.10, so it CANNOT go into the main venv.

Per-language monolingual models {en, de, es, fr, pl, ru, tr} as listed in
ersatz.utils.MODELS (each with documented training data); for languages with
no monolingual model (it) falls back to default-multilingual ("wmtlangs").
Model selection records which model file was used.

final_eval path (additive, OFFLINE): support and model choice are decided by
the model files that are actually ON DISK in $ERSATZ (fetch_assets.sh
pre-fetches the .gz archives and checks their md5s; ersatz's own
download_model then only gunzips them - no network).  bench_load performs
exactly that gunzip when the unzipped destination is missing.
"""
from __future__ import annotations

import common

NAME = "ersatz"
TOOL_VERSION_PACKAGES = ["ersatz", "torch"]
MONO = {"en", "de", "es", "fr", "pl", "ru", "tr"}
LANGS = MONO | {"it"}  # 'it' via the multilingual model

INFO: dict[str, str] = {}


def variants() -> list[str]:
    return ["default"]


def supports(variant: str, lang: str, treebank: str) -> bool:
    return lang in LANGS


_cache = {}


def _model_name(lang: str) -> str:
    return lang if lang in MONO else "default-multilingual"


def _model_available(lang: str) -> bool:
    """True if ersatz's model for the language is on disk: the unzipped
    destination, or the fetched .gz archive (which download_model would
    gunzip; fetching is forbidden, gunzipping is local)."""
    from ersatz.utils import ERSATZ_DIR, MODELS
    import os
    name = _model_name(lang)
    dest = os.path.join(ERSATZ_DIR, MODELS[name]["destination"])
    if os.path.exists(dest):
        return True
    archive = os.path.join(ERSATZ_DIR,
                           os.path.basename(MODELS[name]["source"]))
    return os.path.exists(archive)


def _materialize(lang: str) -> str:
    """Ensure the unzipped model file exists; ersatz's own download_model
    skips the download when the .gz archive is already in the cache and
    only gunzips (md5-checked) - the no-network materialization."""
    from ersatz.utils import ERSATZ_DIR, MODELS, get_model_path
    import os
    name = _model_name(lang)
    dest = os.path.join(ERSATZ_DIR, MODELS[name]["destination"])
    if not os.path.exists(dest):
        from ersatz.utils import download_model
        download_model(name)
    return get_model_path(name)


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


# ---- final_eval path (additive, offline) --------------------------------

def bench_langs(variant: str, bench_langs=None) -> list[str]:
    """Benchmark languages whose ersatz model is on disk (the
    monolingual models + it via the multilingual model; the other
    declared models of ersatz.utils.MODELS were never fetched and cannot be
    without network access)."""
    bench = list(bench_langs) if bench_langs is not None else []
    return [l for l in bench if l in LANGS and _model_available(l)]


def bench_load(variant: str, lang: str, threads: int = 1):
    """(segment_fn, [model_file]); materializes the model file from the
    fetched .gz archive if needed (ersatz's own gunzip step)."""
    if lang not in LANGS or not _model_available(lang):
        raise FileNotFoundError(
            f"no ersatz model on disk for {lang!r} (and fetching is "
            "forbidden); fetch it with scripts/0_setup/fetch_assets.sh "
            "home-models")
    import torch
    torch.set_num_threads(int(threads))
    path = _materialize(lang)
    INFO["model_used"] = _model_name(lang)
    INFO["model_path"] = path
    return load(variant, lang, None), [path]
