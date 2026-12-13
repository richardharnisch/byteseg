#!/usr/bin/env python3
"""Build the SaT evaluation sets (test) and their development mirror (dev).

Ports of the wtpsplit (SaT) authors' data extraction (wtpsplit 2.2.2,
repo commit 3ef928c):

- ``preprocess_sentence``  (wtpsplit/evaluation/__init__.py:16-20)
- UD extraction           (wtpsplit/data_acquisition/extract_all_data.py:284-320,
                           glob "*-ud-test.conllu", conllu metadata["text"])
- OPUS100 extraction      (extract_all_data.py:217-254, HF "opus100" <pair> test
                           split, keep only samples where the two languages
                           differ after .strip(), no test split -> train split)
- Ersatz extraction       (extract_all_data.py:153-176, test files per
                           ERSATZ_TEST_DATASETS, one sentence per line)
- TED2020 extraction      (extract_all_data.py:338-365, OPUS mono .txt.gz,
                           first 20000 lines, test = second half)
- tweets                  (extract_all_data.py:496-581, document mode)
- code-switching          (extract_all_data.py:407-490)
- corrupt_asr             (extract_all_data.py:80-113), in four variants.
                           The authors' code calls MosesTokenizer.tokenize(),
                           which no released mosestokenizer package has (all
                           versions use __call__), so the Moses wrapper they
                           ran is not determinable; we build:
                             -corrupted-asr-char: remove every char in
                              wtpsplit's punctuation.txt -> lower
                             -corrupted-asr-moses: Moses tokenize (HTML
                              escaping on) -> drop punctuation tokens ->
                              detokenize -> lower
                             -corrupted-asr-mosesne: the same without HTML
                              escaping (the variant within +-0.25 F1 points
                              of the authors' released corrupted results)
                             -corrupted-asr-sacrene: sacremoses 0.1.0 without
                              escaping (keeps Devanagari conjuncts and Korean
                              inter-word spaces, which the Perl Moses wrapper
                              does not)
                           All apply preprocess_sentence afterwards, as
                           extract_all_data.py does.

Test split (default): <out-root>/<lang>/<dataset>.jsonl (one JSON string
per line; tweets: one JSON array of sentences per line) plus
<dataset>-corrupted-asr-<variant>.jsonl, and MANIFEST.json (sources,
licences, sizes, sha256 per file). TED2020 cells get corrupted variants
only (the benchmark uses TED2020 only for the corrupted "speeches" column).

Dev split (--split dev): the development mirror of the benchmark, with
the same languages, file names, formats and corrupted variants, from the
development splits and built by the same code:
- UD: the *-ud-dev.conllu of the SAME v2.13 treebanks (a treebank with
  no dev file contributes nothing);
- OPUS100: the pair's validation split with the authors' filter, NO
  fallback to train (a pair without a validation split has no dev cell);
- Ersatz: the suite's dev file (`*.dev.*` under segmented/<lang>/);
- every sentence whose normalized form occurs in ANY benchmark file of
  the language (--evalsets-root) is removed from all variants of the
  cell, also when only a CORRUPTED form matches; every written file is
  asserted overlap-free (byteseg.research.devsets);
- TED2020, tweets and code-switching are not built (not in the main
  table).

Inputs (fetched by scripts/1_data/run.sh): data/sateval/wtpsplit_repo
(language_info.csv), data/sateval/external/{ud/v2.13,ersatz-test-suite,
short-sequences,code-switching}; OPUS100 parquets are downloaded at the
pinned revision into data/sateval/hf_home, TED2020 files into
data/sateval/external/hf_cache/ted2020. Reading a parquet needs pyarrow:
when the running interpreter lacks it, --pyarrow-python names one that
has it (envs/corpus/bin/python); only the parquet's rows pass through it.

    .venv/bin/python -I scripts/1_data/build_evalsets.py --langs de fr \\
        --datasets ud opus100 ersatz --out-root data/sateval/evalsets \\
        --pyarrow-python envs/corpus/bin/python

scripts/1_data/run.sh runs the exact sequence that produced the
committed trees.
"""

import argparse
import glob
import gzip
import hashlib
import importlib.util
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import unicodedata

import conllu
import requests
from mosestokenizer import MosesDetokenizer, MosesTokenizer

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_ROOT = os.path.join(REPO_ROOT, "data", "sateval")
EXTERNAL = os.path.join(DATA_ROOT, "external")
# UD release of the benchmark (extract_all_data.py and the SaT paper,
# Table 15); its released per-language results agree with v2.13 better
# than with the v2.10 path in the older extract_eval_data.py.
UD_VERSION = "2.13"
OPUS100_REPO = "opus100"
# HF hub revision of the opus100 dataset every committed cell was built from
OPUS100_REVISION = "805090dc28bf78897da9641cdf08b61287580df9"
OPUS100_CACHE = os.path.join(DATA_ROOT, "hf_home")
CORRUPTION_VARIANTS = ("char", "moses", "mosesne", "sacrene")


def _rel(path):
    """`path` relative to the repository root when it lies inside it."""
    path = os.path.abspath(path)
    if path == REPO_ROOT or path.startswith(REPO_ROOT + os.sep):
        return os.path.relpath(path, REPO_ROOT)
    return path


def _wtpsplit_data_file(name):
    """Path of one of wtpsplit's bundled data files (e.g. punctuation.txt),
    resolved from the INSTALLED package."""
    spec = importlib.util.find_spec("wtpsplit")
    if spec is None or not spec.submodule_search_locations:
        raise ImportError(
            "the wtpsplit package is not importable, but its data file "
            f"{name!r} is required; install wtpsplit (e.g. pip install "
            "wtpsplit==2.2.2) into the running environment")
    pkg_root = list(spec.submodule_search_locations)[0]
    return os.path.join(pkg_root, "data", name)


PUNCTUATION_FILE = _wtpsplit_data_file("punctuation.txt")

# ---------------------------------------------------------------------------
# Faithful ports of the authors' functions.
# ---------------------------------------------------------------------------


def preprocess_sentence(sentence):
    """Verbatim port of wtpsplit.evaluation.preprocess_sentence (evaluation/__init__.py:16-20).

    (c) wtpsplit authors, MIT license. Right-to-left-mark removal, NFKC,
    lstrip("-"), strip, whitespace collapsing.
    """
    sentence = sentence.replace(chr(8207), "")
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", sentence.lstrip("-").strip()))


def load_punctuation_chars():
    """Constants.PUNCTUATION_CHARS (wtpsplit/utils/__init__.py:47-52)."""
    with open(PUNCTUATION_FILE, encoding="utf-8") as f:
        return [x.strip() for x in f.readlines()]


PUNCT_CHARS = set(load_punctuation_chars())

# Languages whose SaT separator is "" (wtpsplit Constants.SEPARATORS /
# language_info.csv no_whitespace == True: ja, km, my, zh).  The authors'
# corrupt_asr applies character removal to them (extract_all_data.py:84-92)
# instead of Moses tokenization; byteseg.research.sateval._NO_WHITESPACE is the
# same set.
NO_WHITESPACE_LANGS = frozenset({"ja", "km", "my", "zh"})

# ERSATZ_TEST_DATASETS, verbatim from extract_all_data.py:25-49.
ERSATZ_TEST_DATASETS = {
    "ar": "iwsltt2017.ar",
    "cs": "wmt20.cs-en.cs",
    "de": "wmt20.de-en.de",
    "en": "wsj.03-06.en",
    "es": "wmt13.es-en.es",
    "et": "wmt18.et-en.et",
    "fi": "wmt19.fi-en.fi",
    "fr": "wmt20.fr-de.fr",
    "gu": "wmt19.gu-en.gu",
    "hi": "wmt14.hi-en.hi",
    "iu": "wmt20.iu-en.iu",
    "ja": "wmt20.ja-en.ja",
    "kk": "wmt19.kk-en.kk",
    "km": "wmt20.km-en.km",
    "lt": "wmt19.lt-en.lt",
    "lv": "wmt17.lv-en.lv",
    "pl": "wmt20.pl-en.pl",
    "ps": "wmt20.ps-en.ps",
    "ro": "wmt16.ro-en.ro",
    "ru": "wmt20.ru-en.ru",
    "ta": "wmt20.ta-en.ta",
    "tr": "wmt18.tr-en.tr",
    "zh": "wmt20.zh-en.zh",
}


def corrupt_asr_char(sentences, lang):
    """Fallback corruption: remove all punctuation characters + lowercase.

    This is what wtpsplit/utils corrupt_asr effectively does for every
    language with the released mosestokenizer package (no .tokenize method,
    bare except around the Moses block), and what extract_all_data.py does
    for no-whitespace languages and Moses construction failures.
    """
    if sentences is None:
        return None
    return [preprocess_sentence("".join(c for c in s if c not in PUNCT_CHARS).lower()) for s in sentences]


def corrupt_asr_moses(sentences, lang, no_escape=False):
    """Moses corruption: tokenize, drop punctuation tokens, detokenize, lowercase.

    Mirrors extract_all_data.py:80-113 assuming MosesTokenizer(lang).tokenize
    exists (it does not in mosestokenizer 1.2.1; we use the package's __call__
    API). Construction failure falls back to character removal, as in the
    authors' code. ``no_escape=True`` disables Moses HTML escaping, so raw
    ' " - tokens are removed as single punctuation characters.
    """
    if sentences is None:
        return None
    try:
        tokenizer = MosesTokenizer(lang, no_escape=no_escape)
        detokenizer = MosesDetokenizer(lang)
    except Exception:
        return corrupt_asr_char(sentences, lang)

    corrupted = []
    for s in sentences:
        tokens = tokenizer(s)
        kept = [t for t in tokens if t not in PUNCT_CHARS]
        corrupted.append(preprocess_sentence(detokenizer(kept).lower()))

    return corrupted


def corrupt_asr_sacrene(sentences, lang, lower=True, _cache={}):
    """sacrene corruption: sacremoses 0.1.0, no escaping.

    The authors' pipeline shape (extract_all_data.py:80-113) with
    sacremoses objects: ``MosesTokenizer(lang).tokenize(s, escape=False)``
    -> drop tokens in wtpsplit's punctuation list ->
    ``MosesDetokenizer(lang).detokenize(kept, return_str=True,
    unescape=False)`` (the 0.1.0 method name) -> lowercase ->
    ``preprocess_sentence``.  Unlike the Perl-Moses mosesne variant this
    keeps Devanagari conjuncts intact (VIRAMAS+NUKTAS are in sacremoses'
    IsAlnum) and keeps Korean inter-word spaces (the CJK left-shift only
    applies to zh/ja, not ko).

    As in the authors' code: languages whose separator is ""
    (NO_WHITESPACE_LANGS) use character removal, and a language whose
    sacremoses objects fail to construct falls back to character removal
    (the language is printed).  ``lower=False`` walks the same pipeline
    without the final ``.lower()`` (the moses_nopunct training view under
    the sacre backend, byteseg.research.views; the eval sets always
    lowercase).  The tokenizer/detokenizer pair is cached per language
    (module import is lazy: environments without sacremoses can still
    import this module for the other variants).
    """
    if sentences is None:
        return None
    if lang in NO_WHITESPACE_LANGS:
        if lower:
            return corrupt_asr_char(sentences, lang)
        return [preprocess_sentence(
            "".join(c for c in s if c not in PUNCT_CHARS)) for s in sentences]
    try:
        pair = _cache.get(lang)
    except TypeError:                        # unhashable lang: no cache
        pair = None
    if pair is None:
        try:
            from sacremoses.tokenize import (
                MosesDetokenizer as SacreDetokenizer,
                MosesTokenizer as SacreTokenizer,
            )
            pair = (SacreTokenizer(lang=lang), SacreDetokenizer(lang=lang))
            try:
                _cache[lang] = pair
            except TypeError:
                pass
        except Exception as e:
            print(f"[sacrene {lang}] sacremoses objects failed to construct "
                  f"({type(e).__name__}: {e}); falling back to character "
                  f"removal, as in the authors' code")
            if lower:
                return corrupt_asr_char(sentences, lang)
            return [preprocess_sentence(
                "".join(c for c in s if c not in PUNCT_CHARS))
                for s in sentences]
    tokenizer, detokenizer = pair

    corrupted = []
    for s in sentences:
        tokens = tokenizer.tokenize(s, escape=False)
        kept = [t for t in tokens if t not in PUNCT_CHARS]
        detoked = detokenizer.detokenize(kept, return_str=True, unescape=False)
        if lower:
            detoked = detoked.lower()
        corrupted.append(preprocess_sentence(detoked))

    return corrupted


def corrupt_evalset(cr, sentences, lang):
    """Dispatch a corruption variant by name."""
    if cr == "char":
        return corrupt_asr_char(sentences, lang)
    if cr == "moses":
        return corrupt_asr_moses(sentences, lang, no_escape=False)
    if cr == "mosesne":
        return corrupt_asr_moses(sentences, lang, no_escape=True)
    if cr == "sacrene":
        return corrupt_asr_sacrene(sentences, lang)
    raise ValueError(cr)


# ---------------------------------------------------------------------------
# Dataset builders.
# ---------------------------------------------------------------------------


def build_ersatz(lang, external_ersatz):
    fname = ERSATZ_TEST_DATASETS.get(lang)
    if fname is None:
        return None
    path = os.path.join(external_ersatz, "segmented", lang, fname)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return [preprocess_sentence(line.rstrip("\n")) for line in f]


def find_ersatz_dev_file(lang, external_ersatz):
    """The Ersatz test suite's dev file of `lang`: the single file under
    segmented/<lang>/ whose name has `dev` as a dot-separated component
    (e.g. newscrawl.2019.dev.et, news-commentary-v15.dev.ar,
    wikimatrix.dev.km). Most languages' only files are test files
    (wmt20.<pair>.<lang> etc.) - they have no dev data."""
    d = os.path.join(external_ersatz, "segmented", lang)
    if not os.path.isdir(d):
        return None
    cands = sorted(f for f in os.listdir(d)
                   if f.startswith("dev.") or ".dev." in f or f.endswith(".dev"))
    if not cands:
        return None
    if len(cands) > 1:
        raise SystemExit(f"[ersatz {lang}] ambiguous dev files: {cands}")
    return cands[0]


def build_ersatz_dev(lang, external_ersatz):
    fname = find_ersatz_dev_file(lang, external_ersatz)
    if fname is None:
        return None
    path = os.path.join(external_ersatz, "segmented", lang, fname)
    with open(path, encoding="utf-8") as f:
        return [preprocess_sentence(line.rstrip("\n")) for line in f], fname


def build_ud(lang, treebank, ud_root, split="test"):
    """conllu metadata["text"] of the treebank's split file (the authors'
    extract_all_data.py globs *-ud-test.conllu; --split dev uses the
    *-ud-dev.conllu of the same treebank)."""
    matches = sorted(glob.glob(os.path.join(ud_root, treebank, f"*-ud-{split}.conllu")))
    if not matches:
        return None
    with open(matches[0], encoding="utf-8") as f:
        data = conllu.parse(f.read())
    return [preprocess_sentence(sentence.metadata["text"]) for sentence in data]


# -- OPUS100 ----------------------------------------------------------------

# Reads a parquet's `translation` column in an interpreter that has
# pyarrow; json.dump's default ASCII escaping round-trips every string
# exactly, so the rows are those pyarrow's to_pylist() returns.
_PARQUET_ROWS_CODE = (
    "import json, sys\n"
    "import pyarrow.parquet as pq\n"
    "rows = pq.read_table(sys.argv[1]).column('translation').to_pylist()\n"
    "with open(sys.argv[2], 'w', encoding='utf-8') as f:\n"
    "    json.dump(rows, f)\n"
)


def parquet_translation_rows(path, pyarrow_python=None):
    """The `translation` column of an opus100 parquet as a list of
    {lang: text} dicts: in-process when pyarrow is importable, else via
    `pyarrow_python`."""
    try:
        import pyarrow.parquet as pq
    except ImportError:
        pq = None
    if pq is not None:
        return pq.read_table(path).column("translation").to_pylist()
    if not pyarrow_python:
        raise SystemExit("pyarrow is not importable here; pass --pyarrow-python "
                         "with an interpreter that has it (envs/corpus/bin/python)")
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "rows.json")
        subprocess.run([pyarrow_python, "-I", "-c", _PARQUET_ROWS_CODE, path, out],
                       check=True)
        with open(out, encoding="utf-8") as f:
            return json.load(f)


_OPUS100_FILES = []


def opus100_repo_files():
    """File list of the opus100 dataset at OPUS100_REVISION (one API call
    per process)."""
    if not _OPUS100_FILES:
        from huggingface_hub import HfApi

        _OPUS100_FILES.extend(HfApi().list_repo_files(
            OPUS100_REPO, repo_type="dataset", revision=OPUS100_REVISION))
    return _OPUS100_FILES


def opus100_split(lang, pair, split, pyarrow_python=None):
    """The `lang` side of one split of an opus100 pair at the pinned
    revision, keeping only samples where the two languages differ after
    .strip() (the authors' filter, extract_all_data.py:217-254), each
    sentence through preprocess_sentence. Returns (sentences, meta), or
    None when the pair has no such split."""
    other = set(pair.split("-")) - {lang}
    assert len(other) == 1, pair
    other = other.pop()
    shards = sorted(f for f in opus100_repo_files()
                    if f.startswith(f"{pair}/{split}-") and f.endswith(".parquet"))
    if not shards:
        return None
    from huggingface_hub import hf_hub_download

    sentences, files, shas = [], [], []
    for fname in shards:  # one shard per split in opus100
        local = hf_hub_download(OPUS100_REPO, fname, repo_type="dataset",
                                revision=OPUS100_REVISION, cache_dir=OPUS100_CACHE)
        rows = parquet_translation_rows(local, pyarrow_python)
        sentences.extend(preprocess_sentence(row[lang]) for row in rows
                         if row[lang].strip() != row[other].strip())
        files.append(os.path.basename(fname))
        with open(local, "rb") as f:
            shas.append(hashlib.sha256(f.read()).hexdigest())
    meta = {"pair": pair, "split_used": split, "parquet_file": files[0],
            "parquet_sha256": shas[0], "hub_revision": OPUS100_REVISION}
    if len(files) > 1:
        meta["parquet_files"] = files
        meta["parquet_sha256s"] = shas
    return sentences, meta


def build_opus100(lang, pair, pyarrow_python=None):
    """The pair's test split; a pair without one uses its train split, as
    the authors' code does (their load of the test split raises)."""
    res = opus100_split(lang, pair, "test", pyarrow_python)
    if res is None:
        print(f"[opus100 {pair}] no test split; using the train split")
        res = opus100_split(lang, pair, "train", pyarrow_python)
    if res is None:
        raise RuntimeError(f"opus100 pair {pair} has neither a test nor a train split")
    return res


def build_ted2020(lang, cache_dir):
    """OPUS TED2020 monolingual .txt.gz, first 20000 lines (extract_all_data.py:338-365)."""
    url = f"https://object.pouta.csc.fi/OPUS-TED2020/v1/mono/{lang}.txt.gz"
    os.makedirs(os.path.join(cache_dir, "ted2020"), exist_ok=True)
    local = os.path.join(cache_dir, "ted2020", f"{lang}.txt.gz")
    if not os.path.exists(local):
        r = requests.get(url, timeout=300)
        if r.status_code != 200:
            return None
        with open(local + ".part", "wb") as f:
            f.write(r.content)
        os.replace(local + ".part", local)
    with gzip.open(local, "rt", encoding="utf-8") as f:
        sentences = f.read().splitlines()[:20000]
    sentences = [preprocess_sentence(s) for s in sentences]
    test = sentences[len(sentences) // 2:]
    return test


# -- short sequences: tweets (extract_all_data.py:496-581) -------------------


def _group_tweets(conllu_sents):
    """Group conllu sentences into documents by 'newdoc id' metadata."""
    tweets, current = [], []
    for sentence in conllu_sents:
        if "newdoc id" in sentence.metadata:
            if current:
                tweets.append(current)
            current = []
        current.append(preprocess_sentence(sentence.metadata["text"]))
    if current:
        tweets.append(current)
    return [t for t in tweets if len(t) > 1]  # keep only if more than one sentence


def build_tweets_sr(external_shortseq):
    """Serbian: ReLDI-NormTagNER-sr train/test files (extract_all_data.py:496-525)."""
    root = os.path.join(external_shortseq, "serbian")
    train_tweets, test_tweets = [], []
    for fname, target in (("reldi-normtagner-sr-train.conllu.gz", "train"),
                          ("reldi-normtagner-sr-test.conllu.gz", "test")):
        path = os.path.join(root, fname)
        with gzip.open(path, "rt", encoding="utf-8") as f:
            data = conllu.parse(f.read())
        tweets = _group_tweets(data)
        if target == "train":
            train_tweets = tweets
        else:
            test_tweets = tweets
    return train_tweets, test_tweets


def build_tweets_sl(external_shortseq, seed=42):
    """Slovenian: Janes-Tag 3.0 janes-rsdo corpus, shuffled + 50/50 split.

    NOTE: the authors' script calls random.shuffle WITHOUT a seed
    (extract_all_data.py:560), so their exact train/test split is not
    reproducible; we seed for our own reproducibility.
    """
    path = os.path.join(external_shortseq, "slovenian", "Janes-Tag.3.0.CoNLL-U",
                        "janes-rsdo.ud.connlu")  # (sic) 'connlu' as in the authors' script
    with open(path, encoding="utf-8") as f:
        data = conllu.parse(f.read())
    tweets = _group_tweets(data)
    random.seed(seed)
    random.shuffle(tweets)
    return tweets[: len(tweets) // 2], tweets[len(tweets) // 2:]


# -- code-switching (extract_all_data.py:407-490) ----------------------------


def build_code_switching(pair, external_root, ud_root):
    """UD-based code-switching corpora, exactly as in extract_all_data.py.

    - tr-de: UD_Turkish_German-SAGT test conllu.
    - es-en: UD_Spanish_English-Miami. The treebank is NOT part of official UD
      releases; we use the 'annotating'-branch file
      (en-spa_codeswitched_sentences.conllu, 2669 sentences == the 1335 train +
      1334 test sizes in the paper's Table 10), test = first half, as in
      extract_all_data.py:470-472.
    Corruption language codes as in extract_all_data.py: tr-de -> "en",
    es-en -> "es". Returns (test sentences, corruption language).
    """
    if pair == "tr-de":
        tb = os.path.join(ud_root, "UD_Turkish_German-SAGT")
        test_file = sorted(glob.glob(os.path.join(tb, "*-ud-test.conllu")))[0]
        with open(test_file, encoding="utf-8") as f:
            test = [preprocess_sentence(s.metadata["text"]) for s in conllu.parse(f.read())]
        return test, "en"
    if pair == "es-en":
        path = os.path.join(external_root, "code-switching", "UD_Spanish_English-Miami",
                            "en-spa_codeswitched_sentences.conllu")
        with open(path, encoding="utf-8") as f:
            sentences = [preprocess_sentence(s.metadata["text"]) for s in conllu.parse(f.read())]
        return sentences[: len(sentences) // 2], "es"
    raise ValueError(f"no builder for {pair} (vi-en CanVEC / en-de Denglisch need manual "
                     "assembly; the authors' exact preprocessing is not public)")


# ---------------------------------------------------------------------------
# Output helpers.
# ---------------------------------------------------------------------------


def _sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def write_jsonl(path, sentences):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for s in sentences:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    return {
        "n_sentences": len(sentences),
        "n_chars": sum(len(s) for s in sentences),
        "sha256": _sha256(path),
    }


def write_docs_jsonl(path, docs):
    """Document-mode JSONL: one JSON list of sentences per line."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    return {
        "n_documents": len(docs),
        "n_sentences": sum(len(d) for d in docs),
        "n_chars": sum(len(s) for d in docs for s in d),
        "sha256": _sha256(path),
    }


def write_cell(lang_dir, name, rows, corruptions, corrupt_lang, docs=False,
               write_clean=True):
    """Write <name>.jsonl (unless write_clean is False) and
    <name>-corrupted-asr-<variant>.jsonl for every variant. `rows` are
    sentences, or (docs=True) documents as lists of sentences, which are
    corrupted sentence by sentence and keep their document structure.
    Returns {file stem: stats}."""
    blocks = {}
    writer = write_docs_jsonl if docs else write_jsonl
    if write_clean:
        blocks[name] = writer(os.path.join(lang_dir, f"{name}.jsonl"), rows)
    for cr in corruptions:
        if docs:
            flat = corrupt_evalset(cr, [s for d in rows for s in d], corrupt_lang)
            out, k = [], 0
            for d in rows:
                out.append(flat[k:k + len(d)])
                k += len(d)
        else:
            out = corrupt_evalset(cr, rows, corrupt_lang)
        stem = f"{name}-corrupted-asr-{cr}"
        blocks[stem] = {**writer(os.path.join(lang_dir, f"{stem}.jsonl"), out),
                        "corruption": cr}
    return blocks


def read_language_info():
    """language_info.csv from the cloned wtpsplit repo (index,ud,opus100,ersatz,mc4,...)."""
    path = os.path.join(DATA_ROOT, "wtpsplit_repo", "wtpsplit", "data", "language_info.csv")
    with open(path, newline="", encoding="utf-8") as f:
        rows = [line.rstrip("\n").split(",") for line in f]
    header = rows[0]
    info = {}
    for row in rows[1:]:
        d = dict(zip(header, row))
        info[d.pop("")] = d
    return info


def load_manifest(path, defaults):
    """The tree's MANIFEST.json (created from `defaults` when missing)."""
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            manifest = json.load(f)
    else:
        manifest = dict(defaults)
    manifest.setdefault("builds", [])
    return manifest


def record_build(manifest, lang, datasets, **fields):
    """Merge one run's dataset entries into the language's build entry, so
    a tree built in several runs keeps every file's record."""
    for b in manifest["builds"]:
        if b.get("lang") == lang:
            b.update(fields)
            b.setdefault("datasets", {}).update(datasets)
            return
    manifest["builds"].append({"lang": lang, **fields, "datasets": dict(datasets)})


def save_manifest(path, manifest):
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    os.replace(path + ".tmp", path)


def punctuation_record():
    return {"path": _rel(PUNCTUATION_FILE), "sha256": _sha256(PUNCTUATION_FILE),
            "n_chars": len(PUNCT_CHARS)}


def _languages(args, li):
    if args.langs == ["all"]:
        return list(li)
    missing = [l for l in args.langs if l not in li]
    if missing:
        sys.exit(f"unknown languages: {missing}")
    return [l for l in li if l in args.langs]


def _abs(path):
    return path if os.path.isabs(path) else os.path.join(REPO_ROOT, path)


UD_SOURCE = {"source": "https://universaldependencies.org/",
             "license": "per-treebank (see treebank README)"}
OPUS100_SOURCE = {"source": "https://huggingface.co/datasets/opus100",
                  "license": "see HF dataset card (OPUS100, CC-BY-SA per Zhang et al. "
                             "2020; unverified)"}
ERSATZ_SOURCE = {"source": "https://github.com/rewicks/ersatz-test-suite (commit 062b4dc)",
                 "license": "no LICENSE file in repo; derived from WMT news test sets "
                            "(research use)"}


# ---------------------------------------------------------------------------
# --split dev: the development mirror, filtered against the benchmark
# ---------------------------------------------------------------------------

def load_devsets_module():
    """byteseg.research.devsets (the benchmark-overlap filter)."""
    src = os.path.join(REPO_ROOT, "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    import byteseg.research.devsets as devsets

    return devsets


def write_dev_cell(lang, dataset, clean, out_dir, corruptions, norms, devsets):
    """Filter one dev cell against the benchmark and write clean +
    corrupted variants.

    The removal decision is made ONCE per sentence and applied to every
    variant, so the written files stay aligned sentence by sentence:
    1. clean pass: filter_selection_sentences removes every dev sentence
       whose normalized form occurs in any benchmark file of the language
       (eligible or short);
    2. corrupted pass: among the kept sentences, remove additionally
       every index whose CORRUPTED form occurs in the benchmark norms
       (normalize_eval_text replaces punctuation with spaces while the
       corruptions delete it, so the corrupted view of a dev sentence can
       equal the corrupted view of a benchmark sentence without the clean
       forms matching).
    Returns {file stem: stats}; every entry carries the filter counts
    (n_input, n_kept, n_removed, removed_eligible, removed_short,
    removed_by_corrupted_form, n_benchmark_norms) plus write_jsonl's
    n_sentences / n_chars / sha256."""
    from byteseg.research.corpus import _exact_sent_eligible, normalize_eval_text

    kept, rep = devsets.filter_selection_sentences(clean, lang, norms=norms)

    variants = {cr: corrupt_evalset(cr, kept, lang) for cr in corruptions}
    bad = set()
    for vlist in variants.values():
        for j, s in enumerate(vlist):
            n = normalize_eval_text(s)
            if n and n in norms:
                bad.add(j)
    extra_eligible = extra_short = 0
    if bad:
        for j in sorted(bad):
            n = normalize_eval_text(kept[j])
            if _exact_sent_eligible(n, lang):
                extra_eligible += 1
            else:
                extra_short += 1
        kept = [s for j, s in enumerate(kept) if j not in bad]
        variants = {cr: [s for j, s in enumerate(v) if j not in bad]
                    for cr, v in variants.items()}

    # after the union removal none of the written files may hold a
    # benchmark sentence
    devsets.assert_no_benchmark_overlap(kept, lang, norms=norms)
    for vlist in variants.values():
        devsets.assert_no_benchmark_overlap(vlist, lang, norms=norms)

    filt = {
        "n_input": rep["n_input"],
        "n_kept": len(kept),
        "n_removed": rep["n_removed"] + len(bad),
        "removed_eligible": rep["removed_eligible"] + extra_eligible,
        "removed_short": rep["removed_short"] + extra_short,
        "removed_by_corrupted_form": len(bad),
        "n_benchmark_norms": rep["n_benchmark_norms"],
    }

    blocks = {}
    st = write_jsonl(os.path.join(out_dir, f"{dataset}.jsonl"), kept)
    blocks[dataset] = {**st, **filt}
    for cr in corruptions:
        cst = write_jsonl(os.path.join(out_dir, f"{dataset}-corrupted-asr-{cr}.jsonl"),
                          variants[cr])
        blocks[f"{dataset}-corrupted-asr-{cr}"] = {**cst, "corruption": cr, **filt}
    return blocks


def print_dev_cell(dataset, lang, f0):
    print(f"[{dataset} {lang}] dev {f0['n_input']} sentences, kept "
          f"{f0['n_kept']} (removed {f0['n_removed']}: "
          f"{f0['removed_eligible']} eligible, {f0['removed_short']} short, "
          f"{f0['removed_by_corrupted_form']} by corrupted form)")


def dev_filter_record(evalsets_dir):
    from byteseg.research.corpus import EVAL_NORM_VERSION

    return {"rule": "every sentence whose normalized form (clean or any corrupted "
                    "variant) occurs in any benchmark file of the language is "
                    "removed from all variants of the cell "
                    "(byteseg.research.devsets.filter_selection_sentences)",
            "benchmark_tree": _rel(evalsets_dir),
            "eval_norm_version": EVAL_NORM_VERSION}


def _variant_name(stem):
    return stem.split("-corrupted-asr-")[-1] if "-corrupted-asr-" in stem else "clean"


def main_dev(args, li, out_root):
    """Build the development mirror of the benchmark."""
    devsets = load_devsets_module()
    evalsets_dir = _abs(args.evalsets_root)
    manifest_path = os.path.join(out_root, "MANIFEST.json")
    manifest = load_manifest(manifest_path, {"split": "dev"})
    manifest["punctuation_file"] = punctuation_record()
    manifest["benchmark_overlap_filter"] = dev_filter_record(evalsets_dir)
    dev_missing = manifest.setdefault("dev_missing", {"ud": [], "opus100": [], "ersatz": []})
    ud_root = os.path.join(EXTERNAL, "ud", f"v{UD_VERSION}")

    def missing(kind, rec):
        if rec not in dev_missing[kind]:
            dev_missing[kind].append(rec)

    for lang in _languages(args, li):
        row = li[lang]
        lang_dir = os.path.join(out_root, lang)
        datasets = {}
        norms = None   # benchmark norms of the language, read once

        def get_norms():
            nonlocal norms
            if norms is None:
                norms = devsets.benchmark_norms(lang, evalsets_dir)
            return norms

        if "ud" in args.datasets and (row.get("ud") or "").strip():
            tb = row["ud"].strip()
            sents = build_ud(lang, tb, ud_root, split="dev")
            if sents is None:
                missing("ud", {"lang": lang, "treebank": tb,
                               "reason": f"no *-ud-dev.conllu in the treebank (v{UD_VERSION})"})
                print(f"[ud {lang}] treebank {tb} has no dev split")
            else:
                devf = sorted(glob.glob(os.path.join(ud_root, tb, "*-ud-dev.conllu")))[0]
                blocks = write_dev_cell(lang, "ud", sents, lang_dir,
                                        args.corruptions, get_norms(), devsets)
                for name, blk in blocks.items():
                    datasets[name] = {**blk, "treebank": tb, "version": f"v{UD_VERSION}",
                                      **UD_SOURCE, "split": "dev",
                                      "source_file": _rel(devf),
                                      "corruption": _variant_name(name)}
                print_dev_cell("ud", lang, blocks["ud"])

        if "opus100" in args.datasets and (row.get("opus100") or "").strip():
            pair = row["opus100"].strip()
            res = opus100_split(lang, pair, "validation", args.pyarrow_python)
            if res is None:
                reason = f"opus100 pair {pair} has no validation split at revision " \
                         f"{OPUS100_REVISION[:12]}"
                missing("opus100", {"lang": lang, "pair": pair, "reason": reason})
                print(f"[opus100 {lang}] {reason}")
            else:
                sents, meta = res
                blocks = write_dev_cell(lang, "opus100", sents, lang_dir,
                                        args.corruptions, get_norms(), devsets)
                for name, blk in blocks.items():
                    datasets[name] = {**blk, **meta, **OPUS100_SOURCE, "split": "dev",
                                      "corruption": _variant_name(name)}
                print_dev_cell("opus100", lang, blocks["opus100"])

        if "ersatz" in args.datasets and lang in ERSATZ_TEST_DATASETS:
            res = build_ersatz_dev(lang, os.path.join(EXTERNAL, "ersatz-test-suite"))
            if res is None:
                missing("ersatz", {"lang": lang, "test_file": ERSATZ_TEST_DATASETS[lang],
                                   "reason": "the Ersatz test suite provides no dev file "
                                             "for this language (only test files)"})
                print(f"[ersatz {lang}] no dev file in the test suite")
            else:
                sents, devf = res
                blocks = write_dev_cell(lang, "ersatz", sents, lang_dir,
                                        args.corruptions, get_norms(), devsets)
                for name, blk in blocks.items():
                    datasets[name] = {**blk, "dev_file": devf, **ERSATZ_SOURCE,
                                      "split": "dev", "corruption": _variant_name(name)}
                print_dev_cell("ersatz", lang, blocks["ersatz"])

        if datasets:
            record_build(manifest, lang, datasets, ud_version=UD_VERSION, split="dev")
        # written after every language, also when the language contributed
        # nothing but dev_missing entries
        save_manifest(manifest_path, manifest)

    print(f"manifest -> {manifest_path}")


# ---------------------------------------------------------------------------
# --split test: the benchmark
# ---------------------------------------------------------------------------

def main_test(args, li, out_root):
    manifest_path = os.path.join(out_root, "MANIFEST.json")
    manifest = load_manifest(manifest_path, {})
    manifest["punctuation_file"] = punctuation_record()
    ud_root = os.path.join(EXTERNAL, "ud", f"v{UD_VERSION}")
    cr = args.corruptions

    for lang in _languages(args, li):
        row = li[lang]
        lang_dir = os.path.join(out_root, lang)
        datasets = {}

        if "ud" in args.datasets and (row.get("ud") or "").strip():
            tb = row["ud"].strip()
            sents = build_ud(lang, tb, ud_root)
            if sents is None:
                print(f"[ud {lang}] treebank {tb} not found under {ud_root}")
            else:
                for name, st in write_cell(lang_dir, "ud", sents, cr, lang).items():
                    datasets[name] = {**st, "treebank": tb, "version": f"v{UD_VERSION}",
                                      **UD_SOURCE}
                print(f"[ud {lang}] {len(sents)} sentences")

        if "opus100" in args.datasets and (row.get("opus100") or "").strip():
            pair = row["opus100"].strip()
            sents, meta = build_opus100(lang, pair, args.pyarrow_python)
            for name, st in write_cell(lang_dir, "opus100", sents, cr, lang).items():
                datasets[name] = {**st, **meta, **OPUS100_SOURCE}
            print(f"[opus100 {lang}] {len(sents)} sentences")

        if "ersatz" in args.datasets and lang in ERSATZ_TEST_DATASETS:
            sents = build_ersatz(lang, os.path.join(EXTERNAL, "ersatz-test-suite"))
            if sents is None:
                print(f"[ersatz {lang}] test file missing")
            else:
                for name, st in write_cell(lang_dir, "ersatz", sents, cr, lang).items():
                    datasets[name] = {**st, "test_file": ERSATZ_TEST_DATASETS[lang],
                                      **ERSATZ_SOURCE}
                print(f"[ersatz {lang}] {len(sents)} sentences")

        if "ted2020" in args.datasets:
            test = build_ted2020(lang, os.path.join(EXTERNAL, "hf_cache"))
            if test is None:
                print(f"[ted2020 {lang}] not available")
            else:
                for name, st in write_cell(lang_dir, "ted2020", test, cr, lang,
                                           write_clean=False).items():
                    datasets[name] = {
                        **st, "source": "https://opus.nlpl.eu/TED2020.php (OPUS TED2020 v1, mono)",
                        "license": "TED content under CC BY-NC-ND 4.0 (evaluation only)"}
                print(f"[ted2020 {lang}] {len(test)} test sentences (corrupted variants)")

        if "tweets" in args.datasets and lang in ("sr", "sl"):
            ss_root = os.path.join(EXTERNAL, "short-sequences")
            if lang == "sr":
                _, test_docs = build_tweets_sr(ss_root)
                split_info = {"train_file": "reldi-normtagner-sr-train.conllu.gz",
                              "test_file": "reldi-normtagner-sr-test.conllu.gz",
                              "split": "official ReLDI train/test"}
            else:
                _, test_docs = build_tweets_sl(ss_root, seed=args.tweets_seed)
                split_info = {"file": "janes-rsdo.ud.connlu (Janes-Tag 3.0)",
                              "split": "random 50/50 (authors shuffle unseeded; "
                                       f"we seed {args.tweets_seed})"}
            for name, st in write_cell(lang_dir, "short-sequences", test_docs, cr, lang,
                                       docs=True).items():
                datasets[name] = {
                    **st, **split_info,
                    "source": "CLARIN.SI (ReLDI-NormTagNER-sr 3.0 / Janes-Tag 3.0), "
                              "public download",
                    "license": "see CLARIN.SI repository records (CC BY-NC-SA family)"}
            print(f"[tweets {lang}] {len(test_docs)} documents")

        if datasets:
            record_build(manifest, lang, datasets, ud_version=UD_VERSION)
            save_manifest(manifest_path, manifest)

    # code-switching pseudo-languages (not in language_info.csv)
    if "code-switching" in args.datasets:
        for pair in args.code_switching_pairs:
            test, corrupt_lang = build_code_switching(pair, EXTERNAL, ud_root)
            src = ("UD_Turkish_German-SAGT (official UD v2.13)" if pair == "tr-de" else
                   "UD_Spanish_English-Miami 'annotating' branch, "
                   "en-spa_codeswitched_sentences.conllu (not in official UD releases)")
            datasets = {}
            for name, st in write_cell(os.path.join(out_root, pair), "code-switching",
                                       test, cr, corrupt_lang).items():
                datasets[name] = {**st, "source": src, "corrupt_lang": corrupt_lang,
                                  "license": "per-treebank (UD); Miami corpus CC BY 3.0 "
                                             "per treebank README"}
            print(f"[code-switching {pair}] {len(test)} test sentences")
            record_build(manifest, pair, datasets, ud_version=UD_VERSION)
            save_manifest(manifest_path, manifest)

    print(f"manifest -> {manifest_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--langs", nargs="+", required=True, help="ISO codes, or 'all'")
    ap.add_argument("--split", choices=["test", "dev"], default="test",
                    help="test = the benchmark (the authors' test splits); dev = the "
                         "development mirror (UD dev conllu, opus100 validation, the "
                         "Ersatz dev files, filtered against the benchmark)")
    ap.add_argument("--datasets", nargs="+", default=["ud", "opus100", "ersatz"],
                    choices=["ud", "opus100", "ersatz", "ted2020", "tweets", "code-switching"],
                    help="default: ud opus100 ersatz (the main table); --split dev "
                         "builds only these three")
    ap.add_argument("--corruptions", nargs="*", default=list(CORRUPTION_VARIANTS),
                    choices=list(CORRUPTION_VARIANTS),
                    help="corrupted variants to write (default: all four); "
                         "--split dev needs all four")
    ap.add_argument("--code-switching-pairs", nargs="+", default=["es-en", "tr-de"],
                    choices=["es-en", "tr-de"])
    ap.add_argument("--tweets-seed", type=int, default=42,
                    help="shuffle seed for the Slovenian tweets 50/50 split (authors: unseeded)")
    ap.add_argument("--out-root", default=None,
                    help="default: data/sateval/evalsets (test) / data/sateval/devsets (dev)")
    ap.add_argument("--evalsets-root", default=os.path.join("data", "sateval", "evalsets"),
                    help="--split dev: the benchmark tree the dev cells are filtered "
                         "against (default: data/sateval/evalsets)")
    ap.add_argument("--pyarrow-python", default=None,
                    help="interpreter with pyarrow for reading opus100 parquets when "
                         "the running one has none (envs/corpus/bin/python)")
    args = ap.parse_args()

    if args.pyarrow_python:
        args.pyarrow_python = _abs(args.pyarrow_python)
    li = read_language_info()
    if args.split == "dev":
        bad = [d for d in args.datasets if d not in ("ud", "opus100", "ersatz")]
        if bad:
            sys.exit(f"--split dev builds only ud/opus100/ersatz (TED2020, tweets and "
                     f"code-switching are not in the main table): refused {bad}")
        if sorted(args.corruptions) != sorted(CORRUPTION_VARIANTS):
            sys.exit("--split dev builds every corrupted variant the benchmark has "
                     f"({' '.join(CORRUPTION_VARIANTS)})")
    out_root = _abs(args.out_root or os.path.join(
        "data", "sateval", "evalsets" if args.split == "test" else "devsets"))
    os.makedirs(out_root, exist_ok=True)
    if args.split == "dev":
        main_dev(args, li, out_root)
    else:
        main_test(args, li, out_root)


if __name__ == "__main__":
    main()
