"""NLTK Punkt adapter.

Variants:
- "fit": PunktTrainer trained unsupervised on the treebank's OWN train split
  (data/built/<TB>/train/text.txt) by scripts/baselines/fit_punkt.py, which
  mirrors scripts/run_eval.py run_punkt: PunktTrainer().train(train_text,
  finalize=True, verbose=False). Same training recipe as the study's
  existing "Punkt (fit per treebank)" row.
- "pretrained": the NLTK-distributed per-language Punkt pickle
  (nltk.download('punkt_tab')), used where it exists for our languages.

final_eval protocol (additive): bench_langs()/bench_load() key everything by
the BENCHMARK language.  The benchmark's per-language UD evalset treebank
(data/sateval/evalsets/MANIFEST.json, UD 2.13) picks the fitted model:
the "fit" variant uses the pickle fitted on the same treebank (all 8
benchmark languages have one); "pretrained" uses the NLTK pickle of the
language, wherever NLTK data has one.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import common

NAME = "punkt"
TOOL_VERSION_PACKAGES = ["nltk"]

MODEL_DIR = common.OUT / "punkt_models"

# NLTK pretrained Punkt language pickles that exist for our 8 languages
# (verified at runtime from nltk.data; filled by find_pretrained()).
# Benchmark-language additions (UD v2.13 evalset languages with a punkt_tab
# pickle) are additive; the smoke set above is unchanged.
LANG2NAMES = {
    "en": "english", "de": "german", "fr": "french", "it": "italian",
    "pl": "polish", "ru": "russian", "es": "spanish", "tr": "turkish",
    "cs": "czech", "da": "danish", "el": "greek", "et": "estonian",
    "fi": "finnish", "ml": "malayalam", "nl": "dutch", "no": "norwegian",
    "pt": "portuguese", "sl": "slovene", "sv": "swedish",
}

# benchmark language -> the UD 2.13 evalset treebank of that language
# (data/sateval/evalsets/MANIFEST.json); the "fit" variant uses the pickle
# fitted on this treebank's train split
BENCH_TREEBANK = {
    "en": "English-GUM", "de": "German-GSD", "fr": "French-GSD",
    "it": "Italian-ISDT", "pl": "Polish-PDB", "ru": "Russian-Taiga",
    "es": "Spanish-AnCora", "tr": "Turkish-IMST",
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


# ---- final_eval path (additive) -----------------------------------------

def _pretrained_model_files(lang: str) -> list:
    """The punkt_tab files of the language's pretrained pickle."""
    import nltk
    try:
        d = nltk.data.find(f"tokenizers/punkt_tab/{LANG2NAMES[lang]}")
    except LookupError:
        return []
    d = Path(str(d))
    if not d.is_dir():
        return []
    return sorted(str(p) for p in d.iterdir() if p.is_file())


def bench_langs(variant: str, bench_langs=None) -> list[str]:
    bench = list(bench_langs) if bench_langs is not None else []
    if variant == "fit":
        return [l for l in bench if l in BENCH_TREEBANK
                and (MODEL_DIR / f"{BENCH_TREEBANK[l]}.pkl").exists()]
    if variant == "pretrained":
        avail = find_pretrained()
        return [l for l in bench if l in avail]
    raise ValueError(f"unknown variant {variant!r}")


def bench_load(variant: str, lang: str, threads: int = 1):
    """(segment_fn, model_files) for the benchmark language."""
    if variant == "fit":
        tb = BENCH_TREEBANK.get(lang)
        if tb is None:
            raise ValueError(f"no benchmark treebank for language {lang!r}")
        pkl = MODEL_DIR / f"{tb}.pkl"
        if not pkl.exists():
            raise FileNotFoundError(f"fitted Punkt model missing: {pkl}")
        return load(variant, lang, tb), [str(pkl)]
    if variant == "pretrained":
        if lang not in find_pretrained():
            raise LookupError(f"no pretrained Punkt pickle for {lang!r}")
        return load(variant, lang, None), _pretrained_model_files(lang)
    raise ValueError(f"unknown variant {variant!r}")
