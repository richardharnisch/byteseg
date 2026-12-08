"""Stanza adapter - tokenize processor, default per-language packages.

Variant "tokenize": stanza.Pipeline(lang, processors="tokenize",
use_gpu=False). The default package per language is whatever stanza's
resources.json says (downloaded to ~/stanza_resources); the exact model dir
is recorded in INFO["model_dir_<lang>"] so the underlying UD treebank is
auditable. Native char offsets from token.start_char/end_char.

final_eval path (additive, OFFLINE): this machine rebuild has no stanza
cache (stanza downloads resources.json from GitHub on first use, and the
task forbids network access), but scripts/setup/fetch_assets.sh pinned the
stanfordnlp/stanza-<lang> HF snapshots that hold the very model files.  The
bench path therefore loads the AUDIT.md-recorded default tokenize model of
the language DIRECTLY from that snapshot, through a minimal stanza
resources.json written to a temp dir (Pipeline(dir=..., download_method=
None)); stanza's own loader then does all the work.  The model file is
recorded so every cell JSON names the exact weights that ran.
"""
from __future__ import annotations

import atexit
import glob
import json
import os
import tempfile

import common

NAME = "stanza"
TOOL_VERSION_PACKAGES = ["stanza"]
LANGS = {"en", "de", "fr", "it", "pl", "ru", "es", "tr"}
INFO: dict[str, str] = {}

# The default tokenize package per language, as recorded in AUDIT.md note 12
# from stanza's own downloaded resources.json at smoke time
# (en/de/fr/it/es "combined_nocharlm", pl pdb_nocharlm, ru syntagrus_nocharlm,
# tr imst_nocharlm).
BENCH_MODEL_PACKAGE = {
    "en": "combined_nocharlm", "de": "combined_nocharlm",
    "fr": "combined_nocharlm", "it": "combined_nocharlm",
    "es": "combined_nocharlm", "pl": "pdb_nocharlm",
    "ru": "syntagrus_nocharlm", "tr": "imst_nocharlm",
}


def variants() -> list[str]:
    return ["tokenize"]


def supports(variant: str, lang: str, treebank: str) -> bool:
    return lang in LANGS


_cache = {}


def _record_model_dir(lang: str) -> None:
    """Record which UD treebank the DEFAULT tokenize package for `lang` is -
    authoritative source: stanza's own downloaded resources.json."""
    try:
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


# ---- final_eval path (additive, offline) --------------------------------

def _bench_model_path(lang: str) -> str:
    """The pinned HF snapshot .pt of the language's AUDIT-recorded default
    tokenize model (fetch_assets.sh 'stanza' section)."""
    pkg = BENCH_MODEL_PACKAGE.get(lang)
    if pkg is None:
        return ""
    hub = os.environ.get("HF_HUB_CACHE",
                         os.path.expanduser("~/.cache/huggingface/hub"))
    pattern = os.path.join(
        hub, f"models--stanfordnlp--stanza-{lang}", "snapshots", "*",
        "models", "tokenize", f"{pkg}.pt")
    hits = sorted(glob.glob(pattern))
    return hits[0] if hits else ""


_bench_tmpdirs = []


def _cleanup_tmpdirs():
    for d in _bench_tmpdirs:
        try:
            for f in os.listdir(d):
                os.remove(os.path.join(d, f))
            os.rmdir(d)
        except OSError:
            pass


atexit.register(_cleanup_tmpdirs)


def bench_langs(variant: str, bench_langs=None) -> list[str]:
    bench = list(bench_langs) if bench_langs is not None else []
    return [l for l in bench if _bench_model_path(l)]


def bench_load(variant: str, lang: str, threads: int = 1):
    """(segment_fn, [model_file]) via the pinned HF snapshot model and a
    minimal stanza resources.json in a temp dir (no network)."""
    import stanza

    pt = _bench_model_path(lang)
    if not pt:
        raise FileNotFoundError(
            f"no pinned stanza snapshot model for {lang!r} "
            f"(expected models--stanfordnlp--stanza-{lang}/snapshots/*/"
            f"models/tokenize/{BENCH_MODEL_PACKAGE.get(lang)}.pt)")
    import torch
    torch.set_num_threads(int(threads))
    d = tempfile.mkdtemp(prefix="tool_stanza_")
    _bench_tmpdirs.append(d)
    # minimal stanza resources.json: language entry with a package stanza's
    # pipeline machinery accepts (the real model comes in via
    # tokenize_model_path); built here because stanza fetches its own
    # resources.json from the network on first use, which is forbidden
    with open(os.path.join(d, "resources.json"), "w", encoding="utf-8") as f:
        json.dump({lang: {"lang_name": lang, "packages": {},
                          "tokenize": {"local": {}}}}, f)
    nlp = stanza.Pipeline(
        lang=lang, dir=d, processors={"tokenize": "local"},
        tokenize_model_path=pt, download_method=None, use_gpu=False,
        logging_level="WARN", verbose=False)
    INFO[f"bench_model_{lang}"] = pt
    _cache[lang] = nlp

    def segment(text: str) -> set[int]:
        doc = nlp(text)
        offs = set()
        for sent in doc.sentences:
            toks = [t for t in sent.tokens if t is not None]
            if toks:
                offs.add(toks[-1].end_char)
        return {common.snap_end(text, o) for o in offs}

    return segment, [pt]
