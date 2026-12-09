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
TOOL_VERSION_PACKAGES = ["nnsplit", "onnxruntime"]
CODES = {"en": "en", "de": "de", "fr": "fr", "ru": "ru", "tr": "tr"}


def _cache_root() -> str:
    import os
    return os.environ.get("NNSPLIT_CACHE",
                          os.path.expanduser("~/.cache/nnsplit"))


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
        # final_eval's bench_langs probes the model cache (e.g. zh is
        # cached but not in the smoke-era CODES): load by the code itself
        _cache[lang] = NNSplit.load(CODES.get(lang, lang))

    splitter = _cache[lang]

    def segment(text: str) -> set[int]:
        out = splitter.split([text])[0]
        return common.check_map(text, [str(s) for s in out])

    return segment


# ---- final_eval path (additive) -----------------------------------------

def bench_langs(variant: str, bench_langs=None) -> list[str]:
    """Benchmark languages with a locally cached nnsplit model.  Probed,
    not hardcoded (the smoke-era CODES list is the 8-language subset):
    a language is supported when its model is in the nnsplit cache
    (fetching is forbidden, so an uncached model counts as unsupported)."""
    import os
    bench = list(bench_langs) if bench_langs is not None else []
    ok = []
    for l in bench:
        model = os.path.join(_cache_root(), l, "model.onnx")
        if os.path.exists(model):
            ok.append(l)
    return ok


def bench_load(variant: str, lang: str, threads: int = 1):
    """(segment_fn, [model_file]); the model file is the cached ONNX file
    of the language (nnsplit keeps no versioned model metadata)."""
    import os
    model_file = os.path.join(_cache_root(), lang, "model.onnx")
    if not os.path.exists(model_file):
        raise FileNotFoundError(
            f"no cached nnsplit model for {lang!r} at {model_file} "
            "(and fetching is forbidden)")
    seg = load(variant, lang, None)
    return seg, [model_file]
