"""Trankit adapter ( transformer-based multilingual pipeline).

Runs under sat-cascade/envs/trankit (own venv: trankit pins an older
transformers/tokenizers than the main venv).
p.sentence_split(text) -> list of sentence strings; Trankit's returned text
may differ from the input (character-level normalization), so strict mapping
first, diff alignment fallback.

final_eval path (additive, OFFLINE): runs against a $TMPDIR cache view that
symlinks the downloaded language adapters (results/baselines/trankit_models,
read-only) and the cached xlm-roberta-base tokenizer, so no network and no
writes outside $TMPDIR - see bench_load.
"""
from __future__ import annotations

import atexit
import os
import tempfile

import common

NAME = "trankit"
TOOL_VERSION_PACKAGES = ["trankit", "transformers"]
LANGS = {"en", "de", "fr", "it", "pl", "ru", "es", "tr"}  # verified at load time
_cache = {}
INFO: dict[str, str] = {}

# trankit Pipeline language names by ISO code
ISO2NAME = {"en": "english", "de": "german", "fr": "french", "it": "italian",
            "pl": "polish", "ru": "russian", "es": "spanish",
            "tr": "turkish"}


def _model_dir(lang: str):
    name = ISO2NAME.get(lang)
    if name is None:
        return None
    return common.OUT / "trankit_models" / "xlm-roberta-base" / name


def _model_files(lang: str) -> list:
    """The downloaded adapter/tokenizer files of the language (the XLM-R
    adapter checkpoint and the tokenizer the ssplit path uses)."""
    d = _model_dir(lang)
    if d is None or not d.is_dir():
        return []
    files = []
    for pattern in ("*.pt", "*.mdl", "*.downloaded"):
        files.extend(sorted(str(p) for p in d.glob(pattern)))
    return files


def variants() -> list[str]:
    return ["sentence_split"]


def supports(variant: str, lang: str, treebank: str) -> bool:
    return lang in LANGS


def load(variant: str, lang: str, treebank: str):
    from trankit import Pipeline

    name = ISO2NAME[lang]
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


# ---- final_eval path (additive) -----------------------------------------

def bench_langs(variant: str, bench_langs=None) -> list[str]:
    """Benchmark languages with downloaded trankit adapters
    (download_trankit_models.py; the model server is down and fetching is
    forbidden, so the local cache decides)."""
    bench = list(bench_langs) if bench_langs is not None else []
    return [l for l in bench if _model_dir(l) is not None
            and _model_dir(l).is_dir()]


def bench_load(variant: str, lang: str, threads: int = 1):
    """(segment_fn, model_files) via the locally cached XLM-R adapters.

    The pipeline runs against a $TMPDIR cache VIEW: trankit resolves both
    the language adapters (<cache>/xlm-roberta-base/<lang>/..., read-only
    symlinks to the downloaded models) and the XLM-R tokenizer through its
    own cache_dir (trankit/pipeline.py:164-166 passes
    from_pretrained('xlm-roberta-base', cache_dir=<cache>/xlm-roberta-base)),
    so the tokenizer repo must appear there in HF-hub layout; offline it is
    symlinked from the cached facebookAI/xlm-roberta-base snapshot.  Nothing
    is written outside $TMPDIR and no network is touched."""
    import torch
    from trankit import Pipeline

    name = ISO2NAME[lang]
    cache = _bench_cache_view()
    torch.set_num_threads(int(threads))
    p = Pipeline(lang=name, gpu=False, cache_dir=cache)
    INFO[f"model_{lang}"] = name
    INFO[f"bench_cache_{lang}"] = cache
    _cache[lang] = p

    def segment(text: str) -> set[int]:
        # trankit 1.1.2 has no sentence_split(); ssplit(text) returns a dict
        # with sentences[].dspan = (start, end) native char offsets in `text`.
        out = p.ssplit(text)
        return {common.snap_end(text, s["dspan"][1]) for s in out["sentences"]}

    return segment, _model_files(lang)


# ---- offline cache view ---------------------------------------------------
#
# trankit's Pipeline needs, inside its cache_dir:
#   xlm-roberta-base/<lang>/<lang>.tokenizer.mdl ...   (the language adapters)
#   xlm-roberta-base/ as a TRANSFORMERS cache for the tokenizer
# (trankit passes cache_dir=<cache>/xlm-roberta-base to
# XLMRobertaTokenizer.from_pretrained('xlm-roberta-base')).  The adapters
# live where download_trankit_models.py put them (results/baselines/
# trankit_models, read-only); the tokenizer repo is cached under its current
# org name (models--facebookAI--xlm-roberta-base) which from_pretrained
# cannot resolve by the unqualified id.  The view in $TMPDIR symlinks both.

_tmp_caches = []


def _hub_root() -> str:
    return os.environ.get(
        "HF_HUB_CACHE", os.path.expanduser("~/.cache/huggingface/hub"))


def _bench_cache_view() -> str:
    import tempfile
    src = common.OUT / "trankit_models" / "xlm-roberta-base"
    if not src.is_dir():
        raise FileNotFoundError(
            f"no downloaded trankit adapters at {src} (see "
            "scripts/baselines/download_trankit_models.py)")
    cache = tempfile.mkdtemp(prefix="tool_trankit_cache_")
    emb = os.path.join(cache, "xlm-roberta-base")
    os.makedirs(emb)
    for entry in sorted(os.listdir(src)):
        if os.path.isdir(os.path.join(src, entry)):
            os.symlink(os.path.join(src, entry), os.path.join(emb, entry))
    tok_repo = os.path.join(_hub_root(), "models--xlm-roberta-base")
    if not os.path.isdir(tok_repo):
        tok_repo = os.path.join(_hub_root(),
                                "models--facebookAI--xlm-roberta-base")
    if not os.path.isdir(tok_repo):
        raise FileNotFoundError(
            "no cached xlm-roberta-base tokenizer (expected "
            f"{os.path.join(_hub_root(), 'models--xlm-roberta-base')} or "
            "models--facebookAI--xlm-roberta-base; fetch_assets.sh 'hf')")
    os.symlink(tok_repo, os.path.join(emb, "models--xlm-roberta-base"))
    _tmp_caches.append(cache)
    return cache


def _cleanup_caches():
    for c in _tmp_caches:
        emb = os.path.join(c, "xlm-roberta-base")
        try:
            for entry in os.listdir(emb):
                os.remove(os.path.join(emb, entry))
            os.rmdir(emb)
            os.rmdir(c)
        except OSError:
            pass


atexit.register(_cleanup_caches)
