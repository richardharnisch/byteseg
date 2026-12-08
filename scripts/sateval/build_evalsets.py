#!/usr/bin/env python3
"""Build the SaT evaluation data exactly as the wtpsplit (SaT) authors do.

Faithful ports of the relevant pieces of the authors' code (wtpsplit 2.2.2,
repo commit 3ef928c):

- ``preprocess_sentence``  (wtpsplit/evaluation/__init__.py:16-20)
- UD extraction           (wtpsplit/data_acquisition/extract_all_data.py:284-320,
                           glob "*-ud-test.conllu", conllu metadata["text"])
- OPUS100 extraction      (extract_all_data.py:217-254, HF "opus100" <pair> test
                           split, keep only samples where the two languages
                           differ after .strip(), ValueError -> load train split)
- Ersatz extraction       (extract_all_data.py:153-176, test files per
                           ERSATZ_TEST_DATASETS, one sentence per line)
- corrupt_asr             (extract_all_data.py:80-113) -- TWO variants, because
                           the authors' code calls MosesTokenizer.tokenize(),
                           which does not exist in any released mosestokenizer
                           package (all versions use __call__); with the PyPI
                           mosestokenizer the code would crash in
                           extract_all_data.py (try only wraps construction) and
                           always fall back to character removal in
                           wtpsplit/utils/__init__.py corrupt_asr (bare except).
                           We build BOTH variants and let the released
                           per-language JSONs decide (smoke test):
                             -corrupted-asr-moses: Moses tokenize -> drop
                              punctuation tokens -> detokenize -> lower
                             -corrupted-asr-char: remove every char in
                              wtpsplit punctuation.txt -> lower
                           Both apply preprocess_sentence afterwards, as
                           extract_all_data.py does.
- corrupt_asr sacrene     (Q26b) sacremoses 0.1.0, no escaping, the authors'
                           pipeline shape with sacremoses objects:
                           MosesTokenizer(lang).tokenize(s, escape=False)
                           -> drop punctuation tokens ->
                           MosesDetokenizer(lang).detokenize(kept,
                           return_str=True, unescape=False) -> lower ->
                           preprocess_sentence.  Languages whose separator
                           is "" (ja km my zh, extract_all_data.py:84-92)
                           use character removal, as in the authors' code;
                           a language whose sacremoses objects fail to
                           construct falls back to character removal (the
                           language is printed).  sacremoses keeps the
                           Devanagari conjuncts intact and the Korean
                           inter-word spaces (results/sateval/q26/
                           Q26_CORRUPTED.md), which our Perl-Moses
                           mosesne build does not.  Files are named
                           -corrupted-asr-sacrene; --add-corruption
                           sacrene adds them to an existing tree without
                           touching any existing file.
- TED2020 extraction      (extract_all_data.py:338-365, OPUS mono .txt.gz,
                           first 20000 lines, test = second half)

Output: JSONL files under data/sateval/evalsets/<lang>/<dataset>.jsonl
(one JSON-escaped sentence per line) + MANIFEST.json (sources, versions,
licences, sizes, checksums).

Run with the isolated environment and -I (reads downloaded data):
    envs/sateval/bin/python -I scripts/sateval/build_evalsets.py \
        --langs en de --datasets ersatz ud opus100

--split dev (Q25) builds the DEVELOPMENT mirror of the benchmark at
data/sateval/devsets: the same languages, datasets, file names, formats
and corrupted variants as the test tree, from the development splits and
built by the same code:
- UD: the *-ud-dev.conllu of the SAME v2.13 treebanks (a treebank with
  no dev file contributes nothing; official UD v2.13 has none for the
  nine treebanks listed in the manifest's dev_missing.ud);
- OPUS100: the pair's `validation` split with the authors' filter, NO
  fallback to train (a pair without a validation split has no dev cell);
- Ersatz: the suite's dev files (`*.dev.*` under segmented/<lang>/,
  e.g. newscrawl.2019.dev.<lang>); languages whose only files are test
  files have no dev cell;
- every corrupted variant the test side has (char, moses, mosesne,
  sacrene) is produced from the dev clean sentences by the same
  functions, so the variants stay aligned sentence by sentence;
- D14 (docs/STATUS.md): before writing, every sentence whose normalized
  form occurs in ANY benchmark file of the language is removed from all
  variants of the dataset (clean pass with
  microsplit.devsets.filter_selection_sentences, then the same removal
  for indices whose CORRUPTED form matches, so every written file is
  overlap-free); assert_no_benchmark_overlap runs on every written file;
- TED-2020, tweets and code-switching are not built (D4: not in the main
  table).
"""

import argparse
import conllu
import gzip
import hashlib
import importlib.util
import json
import os
import random
import re
import sys
import time
import unicodedata

import requests
from mosestokenizer import MosesDetokenizer, MosesTokenizer

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_ROOT = os.path.join(REPO_ROOT, "data", "sateval")
EXTERNAL = os.path.join(DATA_ROOT, "external")


def _wtpsplit_data_file(name):
    """Path of one of wtpsplit's bundled data files (e.g. punctuation.txt).

    Resolved from the INSTALLED package via importlib.util.find_spec, not
    from a constructed ``.venv/lib/python3.12/...`` path (review R3 issue 8:
    the hard-coded venv layout is why every Moses-view code path failed in
    the R3 export snapshot, which has no .venv).
    """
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
# instead of Moses tokenization; microsplit.sateval._NO_WHITESPACE is the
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
    """sacrene corruption (Q26b): sacremoses 0.1.0, no escaping.

    The authors' pipeline shape (extract_all_data.py:80-113) with the
    sacremoses objects Q26 probed (results/sateval/q26/build_variants.py,
    variant ``sacre``): ``MosesTokenizer(lang).tokenize(s, escape=False)``
    -> drop tokens in wtpsplit's punctuation list ->
    ``MosesDetokenizer(lang).detokenize(kept, return_str=True,
    unescape=False)`` (the 0.1.0 method name; it duck-types ``tokenize``)
    -> lowercase -> ``preprocess_sentence``.  Unlike our Perl-Moses
    mosesne build this keeps Devanagari conjuncts intact (VIRAMAS+NUKTAS
    are in sacremoses' IsAlnum) and keeps Korean inter-word spaces (the
    CJK left-shift only applies to zh/ja, not ko).

    As in the authors' code: languages whose separator is ""
    (NO_WHITESPACE_LANGS) use character removal, and a language whose
    sacremoses objects fail to construct falls back to character removal
    (the language is printed).  ``lower=False`` walks the same pipeline
    without the final ``.lower()`` (the moses_nopunct training view under
    the sacre backend, microsplit/views.py; the eval sets always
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
    import glob

    matches = sorted(glob.glob(os.path.join(ud_root, treebank, f"*-ud-{split}.conllu")))
    if not matches:
        return None
    with open(matches[0], encoding="utf-8") as f:
        data = conllu.parse(f.read())
    return [preprocess_sentence(sentence.metadata["text"]) for sentence in data]


def _opus100_load_split(pair, lang, other, split, revision, cache_dir):
    """Download (via the HF cache) and read one opus100 parquet split of
    `pair`, keeping only samples where the two languages differ after
    .strip() - the authors' filter (extract_all_data.py:217-254). Returns
    (sentences, parquet_file, parquet_sha256)."""
    import pyarrow.parquet as pq

    from huggingface_hub import hf_hub_download

    fname = f"{pair}/{split}-00000-of-00001.parquet"
    local = hf_hub_download(
        "opus100", fname, repo_type="dataset", revision=revision, cache_dir=cache_dir
    )
    tbl = pq.read_table(local)
    col = tbl.column("translation").to_pylist()
    kept = [preprocess_sentence(row[lang]) for row in col if row[lang].strip() != row[other].strip()]
    return kept, os.path.basename(local), hashlib.sha256(open(local, "rb").read()).hexdigest()


def build_opus100(lang, pair, cache_dir):
    """HF opus100 <pair> test split with the authors' parallel-sample filter."""
    from huggingface_hub import HfApi

    other = set(pair.split("-")) - {lang}
    assert len(other) == 1, pair
    other = other.pop()

    api = HfApi()
    rev = api.dataset_info("opus100").sha

    try:
        sentences, fname, sha = _opus100_load_split(pair, lang, other, "test", rev, cache_dir)
        split_used = "test"
    except Exception as e:  # no test split: authors load train instead
        print(f"[opus100 {pair}] test split failed ({type(e).__name__}: {e}); using train split")
        sentences, fname, sha = _opus100_load_split(pair, lang, other, "train", rev, cache_dir)
        split_used = "train"
    return sentences, {"pair": pair, "split_used": split_used, "parquet_file": fname,
                       "parquet_sha256": sha, "hub_revision": rev}


class Opus100NoValidationSplit(Exception):
    """The pair has no validation split (no fallback to train for dev)."""


def build_opus100_dev(lang, pair, cache_dir, revision=None, repo_files=None):
    """HF opus100 <pair> VALIDATION split with the authors' filter; no
    fallback to train (Q25): a pair without a validation split raises
    Opus100NoValidationSplit and the language gets no opus100 dev cell."""
    other = set(pair.split("-")) - {lang}
    assert len(other) == 1, pair
    other = other.pop()

    if repo_files is None:
        revision, repo_files = opus100_repo_files(revision)
    elif revision is None:
        revision = opus100_repo_files(revision)[0]
    shards = sorted(f for f in repo_files
                    if f.startswith(f"{pair}/validation-") and f.endswith(".parquet"))
    if not shards:
        raise Opus100NoValidationSplit(
            f"opus100 pair {pair} has no validation split "
            f"({len(repo_files)} files at revision {revision[:12]})")

    sentences = []
    parquet_files, parquet_shas = [], []
    for fname in shards:  # one shard per pair in opus100; loop is defensive
        local_base = os.path.basename(fname)
        import pyarrow.parquet as pq
        from huggingface_hub import hf_hub_download
        local = hf_hub_download("opus100", fname, repo_type="dataset",
                                revision=revision, cache_dir=cache_dir)
        tbl = pq.read_table(local)
        col = tbl.column("translation").to_pylist()
        sentences.extend(
            preprocess_sentence(row[lang]) for row in col
            if row[lang].strip() != row[other].strip())
        parquet_files.append(local_base)
        parquet_shas.append(hashlib.sha256(open(local, "rb").read()).hexdigest())
    meta = {"pair": pair, "split_used": "validation",
            "parquet_file": parquet_files[0], "parquet_sha256": parquet_shas[0],
            "hub_revision": revision}
    if len(parquet_files) > 1:
        meta["parquet_files"] = parquet_files
        meta["parquet_sha256s"] = parquet_shas
    return sentences, meta


def build_ted2020(lang, cache_dir):
    """OPUS TED2020 monolingual .txt.gz, first 20000 lines (extract_all_data.py:338-365)."""
    url = f"https://object.pouta.csc.fi/OPUS-TED2020/v1/mono/{lang}.txt.gz"
    os.makedirs(os.path.join(cache_dir, "ted2020"), exist_ok=True)
    local = os.path.join(cache_dir, "ted2020", f"{lang}.txt.gz")
    if not os.path.exists(local):
        r = requests.get(url, timeout=300)
        if r.status_code != 200:
            return None
        with open(local, "wb") as f:
            f.write(r.content)
    with gzip.open(local, "rt", encoding="utf-8") as f:
        sentences = f.read().splitlines()[:20000]
    sentences = [preprocess_sentence(s) for s in sentences]
    test = sentences[len(sentences) // 2:]
    return test


# ---------------------------------------------------------------------------
# Output helpers.
# ---------------------------------------------------------------------------


def write_jsonl(path, sentences):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for s in sentences:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    return {
        "n_sentences": len(sentences),
        "n_chars": sum(len(s) for s in sentences),
        "sha256": hashlib.sha256(open(path, "rb").read()).hexdigest(),
    }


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


# ---------------------------------------------------------------------------
# Short sequences: tweets (extract_all_data.py:496-581)
# ---------------------------------------------------------------------------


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
    import gzip

    root = os.path.join(external_shortseq, "serbian")
    train_tweets, test_tweets = [], []
    for fname, target in (("reldi-normtagner-sr-train.conllu.gz", "train"),
                          ("reldi-normtagner-sr-test.conllu.gz", "test")):
        path = os.path.join(root, fname)
        opener = gzip.open if fname.endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8") as f:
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
    reproducible; we seed for our own reproducibility and record the caveat.
    """
    path = os.path.join(external_shortseq, "slovenian", "Janes-Tag.3.0.CoNLL-U",
                        "janes-rsdo.ud.connlu")  # (sic) 'connlu' as in the authors' script
    with open(path, encoding="utf-8") as f:
        data = conllu.parse(f.read())
    tweets = _group_tweets(data)
    random.seed(seed)
    random.shuffle(tweets)
    return tweets[: len(tweets) // 2], tweets[len(tweets) // 2:]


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
        "sha256": hashlib.sha256(open(path, "rb").read()).hexdigest(),
    }


# ---------------------------------------------------------------------------
# Code-switching (extract_all_data.py:407-490)
# ---------------------------------------------------------------------------


def build_code_switching(pair, external_root, ud_root_213):
    """UD-based code-switching corpora, exactly as in extract_all_data.py.

    - tr-de: UD_Turkish_German-SAGT test conllu (train = train conllu).
    - es-en: UD_Spanish_English-Miami. The treebank is NOT part of official UD
      releases; we use the 'annotating'-branch file
      (en-spa_codeswitched_sentences.conllu, 2669 sentences == the 1335 train +
      1334 test sizes in the paper's Table 10), test = first half, train =
      second half, as in extract_all_data.py:470-472.
    Corruption language codes as in extract_all_data.py: tr-de -> "en",
    es-en -> "es".
    """
    if pair == "tr-de":
        tb = os.path.join(ud_root_213, "UD_Turkish_German-SAGT")
        import glob as _glob

        test_file = sorted(_glob.glob(os.path.join(tb, "*-ud-test.conllu")))[0]
        train_file = sorted(_glob.glob(os.path.join(tb, "*-ud-train.conllu")))
        with open(test_file, encoding="utf-8") as f:
            test = [preprocess_sentence(s.metadata["text"]) for s in conllu.parse(f.read())]
        train = None
        if train_file:
            with open(train_file[0], encoding="utf-8") as f:
                train = [preprocess_sentence(s.metadata["text"]) for s in conllu.parse(f.read())]
        corrupt_lang = "en"
        return test, train, corrupt_lang
    elif pair == "es-en":
        path = os.path.join(external_root, "code-switching", "UD_Spanish_English-Miami",
                           "en-spa_codeswitched_sentences.conllu")
        with open(path, encoding="utf-8") as f:
            sentences = [preprocess_sentence(s.metadata["text"]) for s in conllu.parse(f.read())]
        test = sentences[: len(sentences) // 2]
        train = sentences[len(sentences) // 2:]
        return test, train, "es"
    else:
        raise ValueError(f"no builder for {pair} (vi-en CanVEC / en-de Denglisch need manual "
                         "assembly; the authors' exact preprocessing is not public)")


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
# --split dev: the development mirror (Q25), with the D14 filter
# ---------------------------------------------------------------------------

def _load_devsets():
    """microsplit.devsets (D14 filter) + microsplit.corpus helpers.

    Normally a plain import; in envs/sateval (no onnxruntime) the
    microsplit package __init__ cannot run (it imports .segmenter ->
    .fastinfer -> onnxruntime), so register a bare package module with
    the microsplit source directory on its __path__ and import only the
    two submodules the filter needs (microsplit.corpus needs numpy only).
    Both paths run the same filter code."""
    import types

    if "microsplit.devsets" in sys.modules:
        return sys.modules["microsplit.devsets"]
    try:
        import microsplit.devsets  # noqa: F401
        return sys.modules["microsplit.devsets"]
    except ImportError:
        mp = os.path.join(REPO_ROOT, "src", "microsplit")
        if "microsplit" not in sys.modules:
            pkg = types.ModuleType("microsplit")
            pkg.__path__ = [mp]
            sys.modules["microsplit"] = pkg
        import microsplit.corpus  # noqa: F401
        import microsplit.devsets  # noqa: F401
        return sys.modules["microsplit.devsets"]


_OPUS100_LISTING = {}


def opus100_repo_files(revision=None):
    """(revision, file list) of the HF opus100 dataset, fetched once per
    process (the dev build needs the file list to decide which pairs have
    a validation split; one API call, not one per language)."""
    if "files" not in _OPUS100_LISTING:
        from huggingface_hub import HfApi

        api = HfApi()
        rev = revision or api.dataset_info("opus100").sha
        _OPUS100_LISTING["rev"] = rev
        _OPUS100_LISTING["files"] = api.list_repo_files(
            "opus100", repo_type="dataset", revision=rev)
    return _OPUS100_LISTING["rev"], _OPUS100_LISTING["files"]


def write_dev_cell(lang, dataset, clean, out_dir, corruptions, norms, devsets):
    """D14-filter one dev cell and write clean + corrupted variants.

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
       forms matching; D14 covers every sentence of the selection set).
    Returns {file dataset name: stats}; every entry carries the filter
    counts (n_input, n_kept, n_removed, removed_eligible, removed_short,
    removed_by_corrupted_form, n_benchmark_norms) plus write_jsonl's
    n_sentences / n_chars / sha256."""
    from microsplit.corpus import _exact_sent_eligible, normalize_eval_text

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

    # D14 assertion on every written file (clean AND corrupted: after the
    # union removal none of them may hold a benchmark sentence)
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


def _print_dev_cell(dataset, lang, f0):
    print(f"[{dataset} {lang}] dev {f0['n_input']} sentences, D14 kept "
          f"{f0['n_kept']} (removed {f0['n_removed']}: "
          f"{f0['removed_eligible']} eligible, {f0['removed_short']} short, "
          f"{f0['removed_by_corrupted_form']} by corrupted form)")


def main_dev(args):
    """Build data/sateval/devsets: the development mirror of the benchmark
    (same languages, datasets, file names, formats and corrupted variants
    as the test tree, from the development splits, D14-filtered)."""
    li = read_language_info()
    langs = [l for l in li.keys() if args.langs == ["all"] or l in args.langs]
    if args.langs != ["all"]:
        missing = [l for l in args.langs if l not in li]
        if missing:
            sys.exit(f"unknown languages: {missing}")

    out_root = os.path.join(DATA_ROOT, "devsets")
    if args.out_root:
        out_root = args.out_root if os.path.isabs(args.out_root) else os.path.join(REPO_ROOT, args.out_root)
    manifest_path = os.path.join(out_root, "MANIFEST.json")
    manifest = {"split": "dev", "builds": [], "punctuation_file": {
        "path": PUNCTUATION_FILE,
        "sha256": hashlib.sha256(open(PUNCTUATION_FILE, "rb").read()).hexdigest(),
        "n_chars": len(PUNCT_CHARS),
    }, "d14": {
        "rule": "every sentence whose normalized form occurs in ANY benchmark "
                "file of the language is removed from all variants of the "
                "dataset (docs/STATUS.md D14); clean pass with "
                "microsplit.devsets.filter_selection_sentences, plus the "
                "same removal for indices whose corrupted form matches",
    }}
    if os.path.exists(manifest_path):
        manifest = json.load(open(manifest_path, encoding="utf-8"))
        manifest["split"] = "dev"
        manifest.setdefault("builds", [])

    devsets = _load_devsets()
    from microsplit.corpus import EVAL_NORM_VERSION
    manifest["d14"]["eval_norm_version"] = EVAL_NORM_VERSION
    # the benchmark tree the D14 filter runs against (the REAL test tree;
    # read only through microsplit.devsets - hash-level, no test sentence
    # is printed, copied or stored)
    evalsets_dir = os.path.join(DATA_ROOT, "evalsets")

    os.makedirs(out_root, exist_ok=True)
    ud_root = os.path.join(EXTERNAL, "ud", f"v{args.ud_version}")
    hf_cache = os.path.join(DATA_ROOT, "hf_home")   # dev downloads (Q25)
    dev_missing = manifest.setdefault(
        "dev_missing", {"ud": [], "opus100": [], "ersatz": []})

    for lang in langs:
        row = li[lang]
        lang_dir = os.path.join(out_root, lang)
        built = {"lang": lang, "ud_version": args.ud_version, "split": "dev",
                 "datasets": {}}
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
                rec = {"lang": lang, "treebank": tb,
                       "reason": "no *-ud-dev.conllu in the treebank "
                                 f"(v{args.ud_version}); contributes nothing"}
                if rec not in dev_missing["ud"]:
                    dev_missing["ud"].append(rec)
                print(f"[ud {lang}] treebank {tb} has no dev split")
            else:
                import glob as _g
                devf = sorted(_g.glob(os.path.join(ud_root, tb, "*-ud-dev.conllu")))[0]
                blocks = write_dev_cell(lang, "ud", sents, lang_dir,
                                        args.corruptions, get_norms(), devsets)
                for name, blk in blocks.items():
                    built["datasets"][name] = {
                        **blk, "treebank": tb,
                        "version": f"v{args.ud_version}",
                        "source": "https://universaldependencies.org/",
                        "license": "per-treebank (see treebank README)",
                        "split": "dev",
                        "source_file": os.path.relpath(devf, REPO_ROOT),
                        "corruption": name.split("-corrupted-asr-")[-1]
                                      if "-corrupted-asr-" in name else "clean",
                    }
                _print_dev_cell("ud", lang, blocks["ud"])

        if "opus100" in args.datasets and (row.get("opus100") or "").strip():
            pair = row["opus100"].strip()
            try:
                sents, meta = build_opus100_dev(lang, pair, hf_cache)
            except Opus100NoValidationSplit as e:
                rec = {"lang": lang, "pair": pair, "reason": str(e)}
                if rec not in dev_missing["opus100"]:
                    dev_missing["opus100"].append(rec)
                print(f"[opus100 {lang}] {e}")
                sents = None
            except Exception as e:
                print(f"[opus100 {lang}] FAILED: {type(e).__name__}: {e}")
                sents = None
            if sents is not None:
                blocks = write_dev_cell(lang, "opus100", sents, lang_dir,
                                        args.corruptions, get_norms(), devsets)
                for name, blk in blocks.items():
                    built["datasets"][name] = {
                        **blk, **meta,
                        "source": "https://huggingface.co/datasets/opus100",
                        "license": "see HF dataset card (OPUS100, CC-BY-SA "
                                   "per Zhang et al. 2020; unverified)",
                        "split": "dev",
                        "corruption": name.split("-corrupted-asr-")[-1]
                                      if "-corrupted-asr-" in name else "clean",
                    }
                _print_dev_cell("opus100", lang, blocks["opus100"])

        if "ersatz" in args.datasets and lang in ERSATZ_TEST_DATASETS:
            res = build_ersatz_dev(lang, os.path.join(EXTERNAL, "ersatz-test-suite"))
            if res is None:
                rec = {"lang": lang,
                       "test_file": ERSATZ_TEST_DATASETS[lang],
                       "reason": "the Ersatz test suite provides no dev file "
                                 "for this language (only test files)"}
                if rec not in dev_missing["ersatz"]:
                    dev_missing["ersatz"].append(rec)
                print(f"[ersatz {lang}] no dev file in the test suite")
            else:
                sents, devf = res
                blocks = write_dev_cell(lang, "ersatz", sents, lang_dir,
                                        args.corruptions, get_norms(), devsets)
                for name, blk in blocks.items():
                    built["datasets"][name] = {
                        **blk, "dev_file": devf,
                        "source": "https://github.com/rewicks/ersatz-test-suite (commit 062b4dc)",
                        "license": "no LICENSE file in repo; derived from WMT "
                                   "news test sets (research use)",
                        "split": "dev",
                        "corruption": name.split("-corrupted-asr-")[-1]
                                      if "-corrupted-asr-" in name else "clean",
                    }
                _print_dev_cell("ersatz", lang, blocks["ersatz"])

        if built["datasets"]:
            manifest["builds"] = [b for b in manifest["builds"]
                                  if b.get("lang") != lang]
            manifest["builds"].append(built)
        # write the manifest after every language, also when the language
        # contributed nothing but dev_missing entries
        json.dump(manifest, open(manifest_path, "w", encoding="utf-8"),
                  indent=2, ensure_ascii=False)

    print(f"manifest -> {manifest_path}")


# ---------------------------------------------------------------------------
# --add-corruption: add ONE variant's files to an existing tree (Q26b)
# ---------------------------------------------------------------------------

CORRUPTION_VARIANTS = ("char", "moses", "mosesne", "sacrene")


def _read_cell_jsonl(path):
    """Parse one JSONL cell: ('sentences', [str]) or ('docs', [[str]]).

    Document-mode files (short-sequences) hold one JSON array of
    sentences per line; every other cell holds one JSON string per line.
    """
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if rows and isinstance(rows[0], list):
        return "docs", rows
    return "sentences", rows


def _sacremoses_version():
    try:
        from importlib.metadata import version
        return version("sacremoses")
    except Exception:
        return None


def main_add_corruption(args):
    """--add-corruption VARIANT: add ONE corruption variant's files for
    every cell of the split's tree that already has a
    -corrupted-asr-mosesne file, corrupting the EXISTING clean files; no
    existing file is modified, and the manifest only GAINS the new
    variant's entries (every existing entry is kept as is).  The written
    files are aligned sentence by sentence with the mosesne files of the
    same cells (the sentence counts must match; a mismatch aborts).

    The corruption language of a code-switching cell is the cell's
    recorded corrupt_lang; every other cell uses the language directory.
    --datasets and --corruptions do not apply (the cell set is the
    mosesne inventory); --langs selects languages or 'all'."""
    variant = args.add_corruption
    if variant not in CORRUPTION_VARIANTS:
        sys.exit(f"unknown corruption variant {variant!r}: expected one of "
                 f"{CORRUPTION_VARIANTS}")

    out_root = os.path.join(DATA_ROOT,
                            "evalsets" if args.split == "test" else "devsets")
    if args.out_root:
        out_root = args.out_root if os.path.isabs(args.out_root) \
            else os.path.join(REPO_ROOT, args.out_root)
    manifest_path = os.path.join(out_root, "MANIFEST.json")
    if not os.path.exists(manifest_path):
        sys.exit(f"no tree to add to: {manifest_path} does not exist "
                 f"(--add-corruption adds to a built tree)")
    manifest = json.load(open(manifest_path, encoding="utf-8"))
    builds = {b.get("lang"): b for b in manifest.get("builds", [])}

    if args.langs == ["all"]:
        langs = sorted(d for d in os.listdir(out_root)
                       if os.path.isdir(os.path.join(out_root, d)))
    else:
        langs = list(args.langs)
        missing = [l for l in langs if not os.path.isdir(os.path.join(out_root, l))]
        if missing:
            sys.exit(f"no language directory for {missing} under {out_root}")

    # D14 check for the dev tree: the sacrene forms of the kept dev
    # sentences must not hit the benchmark (the same corrupted-form pass
    # the normal dev build runs for its variants).  Counts only: the
    # add-only build never removes (its files must stay aligned with the
    # existing variants), so a nonzero count is reported, not acted on.
    devsets = _load_devsets() if args.split == "dev" else None
    norms_cache = {}

    added, existed, no_clean = [], [], []
    t0 = time.time()
    for lang in langs:
        lang_dir = os.path.join(out_root, lang)
        for fname in sorted(os.listdir(lang_dir)):
            m = re.match(r"^(.*)-corrupted-asr-mosesne\.jsonl$", fname)
            if not m:
                continue
            name = m.group(1)
            clean_path = os.path.join(lang_dir, f"{name}.jsonl")
            out_path = os.path.join(lang_dir,
                                    f"{name}-corrupted-asr-{variant}.jsonl")
            if os.path.exists(out_path):
                existed.append(out_path)
                continue
            if not os.path.exists(clean_path):
                # ted2020 cells were never given a clean file (the test
                # build writes only their corrupted variants) and the
                # OPUS source is not cached; skip with a clear reason
                # instead of aborting the whole run.
                no_clean.append((lang, name))
                continue

            corrupt_lang = lang
            build = builds.get(lang)
            if name == "code-switching" and build is not None:
                corrupt_lang = build["datasets"].get("code-switching", {}) \
                    .get("corrupt_lang") or lang

            mode, rows = _read_cell_jsonl(clean_path)
            _, ref_rows = _read_cell_jsonl(os.path.join(lang_dir, fname))
            if mode == "docs":
                flat = [s for doc in rows for s in doc]
                corrupted = corrupt_evalset(variant, flat, corrupt_lang)
                out_rows, k = [], 0
                for doc in rows:
                    out_rows.append(corrupted[k:k + len(doc)])
                    k += len(doc)
                stats = write_docs_jsonl(out_path, out_rows)
                ref_n_docs, ref_n_sents = len(ref_rows), sum(len(d) for d in ref_rows)
                if (stats["n_documents"], stats["n_sentences"]) != \
                        (ref_n_docs, ref_n_sents):
                    sys.exit(f"[{lang} {name}] doc/sentence counts "
                             f"{stats['n_documents']}/{stats['n_sentences']} "
                             f"!= mosesne {ref_n_docs}/{ref_n_sents}")
            else:
                corrupted = corrupt_evalset(variant, rows, corrupt_lang)
                stats = write_jsonl(out_path, corrupted)
                if stats["n_sentences"] != len(ref_rows):
                    sys.exit(f"[{lang} {name}] {stats['n_sentences']} "
                             f"sentences != mosesne {len(ref_rows)}")

            d14_extra = 0
            if devsets is not None:
                from microsplit.corpus import normalize_eval_text
                if lang not in norms_cache:
                    norms_cache[lang] = devsets.benchmark_norms(
                        lang, os.path.join(DATA_ROOT, "evalsets"))
                norms = norms_cache[lang]
                for s in ([x for d in out_rows for x in d] if mode == "docs"
                          else corrupted):
                    n = normalize_eval_text(s)
                    if n and n in norms:
                        d14_extra += 1
                if d14_extra:
                    print(f"[{lang} {name}] WARNING: {d14_extra} sacrene "
                          f"forms match benchmark norms (kept: the add-only "
                          f"build stays aligned with the existing variants)")

            entry = dict(build["datasets"][f"{name}-corrupted-asr-mosesne"]) \
                if build is not None and \
                f"{name}-corrupted-asr-mosesne" in build["datasets"] else {}
            entry.update(stats)
            entry["corruption"] = variant
            entry["corrupted_from"] = {
                "file": os.path.relpath(clean_path, REPO_ROOT),
                "sha256": hashlib.sha256(
                    open(clean_path, "rb").read()).hexdigest(),
            }
            if d14_extra:
                entry["d14_sacrene_form_matches"] = d14_extra
            if build is None:
                print(f"[{lang}] no manifest build entry; file written but "
                      f"not recorded in the manifest")
            else:
                build["datasets"][f"{name}-corrupted-asr-{variant}"] = entry
            added.append((lang, name, mode, stats, d14_extra))
            print(f"[{lang} {name}] {variant}: "
                  f"{stats['n_sentences']} sentences, "
                  f"{stats['n_chars']} chars -> {out_path}")

    if added:
        backends = manifest.setdefault("corruption_backends", {})
        if variant == "sacrene":
            backends["sacrene"] = {
                "package": "sacremoses",
                "version": _sacremoses_version(),
                "pipeline": "MosesTokenizer(lang).tokenize(s, escape=False) "
                            "-> drop punctuation.txt tokens -> "
                            "MosesDetokenizer(lang).detokenize(kept, "
                            "return_str=True, unescape=False) -> lower -> "
                            "preprocess_sentence; languages whose separator "
                            "is '' (ja km my zh) and sacremoses construction "
                            "failures use character removal (authors' code)",
                "added_by": f"--add-corruption sacrene --split {args.split}",
            }
        json.dump(manifest, open(manifest_path, "w", encoding="utf-8"),
                  indent=2, ensure_ascii=False)

    n_docs = sum(1 for a in added if a[2] == "docs")
    n_d14 = sum(a[4] for a in added)
    print(f"--add-corruption {variant} --split {args.split}: added "
          f"{len(added)} files ({n_docs} doc-mode, "
          f"{len(added) - n_docs} sentence-mode), {len(existed)} already "
          f"present, {len(no_clean)} skipped without a clean file "
          f"({', '.join(f'{l}/{n}' for l, n in no_clean[:8])}"
          f"{'...' if len(no_clean) > 8 else ''}), "
          f"{n_d14} sacrene-form benchmark matches; "
          f"{time.time() - t0:.1f}s")
    print(f"manifest -> {manifest_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", nargs="+", required=True, help="ISO codes, or 'all'")
    ap.add_argument("--ud-version", default="2.13", choices=["2.10", "2.13"])
    ap.add_argument("--split", choices=["test", "dev"], default="test",
                    help="test = the benchmark tree (data/sateval/evalsets, the "
                         "authors' test splits; default, unchanged); dev = the "
                         "development mirror (data/sateval/devsets: UD dev "
                         "conllu, opus100 validation, the Ersatz dev files, "
                         "D14-filtered against the benchmark)")
    ap.add_argument("--datasets", nargs="+", default=None,
                    choices=["ud", "opus100", "ersatz", "ted2020", "tweets", "code-switching"],
                    help="default: ud opus100 ersatz ted2020 (test) / "
                         "ud opus100 ersatz (dev; TED-2020, tweets and "
                         "code-switching are not part of the dev mirror, D4)")
    ap.add_argument("--code-switching-pairs", nargs="+", default=["es-en", "tr-de"],
                    choices=["es-en", "tr-de"])
    ap.add_argument("--tweets-seed", type=int, default=42,
                    help="shuffle seed for the Slovenian tweets 50/50 split (authors: unseeded)")
    ap.add_argument("--corruptions", nargs="+", default=None,
                    choices=["char", "moses", "mosesne", "sacrene", "none"],
                    help="default: char moses (test) / char moses mosesne "
                         "sacrene (dev = every corrupted variant the test "
                         "tree has)")
    ap.add_argument("--add-corruption", default=None, metavar="VARIANT",
                    help="add ONE corruption variant's files (Q26b: sacrene) "
                         "for every cell of the split's tree that already "
                         "has a -corrupted-asr-mosesne file, corrupting the "
                         "EXISTING clean files: no existing file is "
                         "modified, the manifest only gains the new entries, "
                         "and --datasets/--corruptions do not apply")
    ap.add_argument("--out-root", "--out", default=None,
                    help="default: data/sateval/evalsets (test) / "
                         "data/sateval/devsets (dev); use a separate root for "
                         "UD-version comparisons")
    args = ap.parse_args()

    if args.add_corruption:
        return main_add_corruption(args)

    if args.split == "dev":
        if args.datasets is None:
            args.datasets = ["ud", "opus100", "ersatz"]
        bad = [d for d in args.datasets if d not in ("ud", "opus100", "ersatz")]
        if bad:
            sys.exit(f"--split dev builds only ud/opus100/ersatz (TED-2020, "
                     f"tweets and code-switching are dropped from the main "
                     f"table by D4): refused {bad}")
        if args.corruptions is None:
            args.corruptions = ["char", "moses", "mosesne", "sacrene"]
        if "none" in args.corruptions:
            sys.exit("--split dev builds every corrupted variant the test side "
                     "has: --corruptions none is not valid for the dev mirror")
        return main_dev(args)

    if args.datasets is None:
        args.datasets = ["ud", "opus100", "ersatz", "ted2020"]
    if args.corruptions is None:
        args.corruptions = ["char", "moses"]

    li = read_language_info()
    langs = [l for l in li.keys() if args.langs == ["all"] or l in args.langs]
    if args.langs != ["all"]:
        missing = [l for l in args.langs if l not in li]
        if missing:
            sys.exit(f"unknown languages: {missing}")

    out_root = os.path.join(DATA_ROOT, "evalsets")
    if args.out_root:
        out_root = args.out_root if os.path.isabs(args.out_root) else os.path.join(REPO_ROOT, args.out_root)
    manifest_path = os.path.join(out_root, "MANIFEST.json")
    manifest = {"builds": [], "punctuation_file": {
        "path": PUNCTUATION_FILE,
        "sha256": hashlib.sha256(open(PUNCTUATION_FILE, "rb").read()).hexdigest(),
        "n_chars": len(PUNCT_CHARS),
    }}
    if os.path.exists(manifest_path):
        manifest = json.load(open(manifest_path, encoding="utf-8"))
        if not "builds" in manifest:
            manifest["builds"] = []

    os.makedirs(out_root, exist_ok=True)
    ud_root = os.path.join(EXTERNAL, "ud", f"v{args.ud_version}")

    for lang in langs:
        row = li[lang]
        lang_dir = os.path.join(out_root, lang)
        built = {"lang": lang, "ud_version": args.ud_version, "datasets": {}}

        if "ud" in args.datasets and (row.get("ud") or "").strip():
            tb = row["ud"].strip()
            sents = build_ud(lang, tb, ud_root)
            if sents is None:
                print(f"[ud {lang}] treebank {tb} not found under {ud_root}")
            else:
                st = write_jsonl(os.path.join(lang_dir, "ud.jsonl"), sents)
                built["datasets"]["ud"] = {**st, "treebank": tb, "version": f"v{args.ud_version}",
                                          "source": "https://universaldependencies.org/",
                                          "license": "per-treebank (see treebank README)"}
                for cr in args.corruptions:
                    cs = corrupt_evalset(cr, sents, lang)
                    cst = write_jsonl(os.path.join(lang_dir, f"ud-corrupted-asr-{cr}.jsonl"), cs)
                    built["datasets"][f"ud-corrupted-asr-{cr}"] = {**cst, "treebank": tb,
                                                                   "corruption": cr}
                print(f"[ud {lang}] {st['n_sentences']} sentences, {st['n_chars']} chars")

        if "opus100" in args.datasets and (row.get("opus100") or "").strip():
            pair = row["opus100"].strip()
            try:
                sents, meta = build_opus100(lang, pair, os.path.join(EXTERNAL, "hf_cache"))
            except Exception as e:
                print(f"[opus100 {lang}] FAILED: {type(e).__name__}: {e}")
                meta = None
            if meta:
                st = write_jsonl(os.path.join(lang_dir, "opus100.jsonl"), sents)
                built["datasets"]["opus100"] = {**st, **meta,
                    "source": "https://huggingface.co/datasets/opus100",
                    "license": "see HF dataset card (OPUS100, CC-BY-SA per Zhang et al. 2020; unverified)"}
                for cr in args.corruptions:
                    cs = corrupt_evalset(cr, sents, lang)
                    cst = write_jsonl(os.path.join(lang_dir, f"opus100-corrupted-asr-{cr}.jsonl"), cs)
                    built["datasets"][f"opus100-corrupted-asr-{cr}"] = {**cst, "pair": pair, "corruption": cr}
                print(f"[opus100 {lang}] {st['n_sentences']} sentences, {st['n_chars']} chars")

        if "ersatz" in args.datasets and lang in ERSATZ_TEST_DATASETS:
            sents = build_ersatz(lang, os.path.join(EXTERNAL, "ersatz-test-suite"))
            if sents is None:
                print(f"[ersatz {lang}] test file missing")
            else:
                st = write_jsonl(os.path.join(lang_dir, "ersatz.jsonl"), sents)
                built["datasets"]["ersatz"] = {**st,
                    "test_file": ERSATZ_TEST_DATASETS[lang],
                    "source": "https://github.com/rewicks/ersatz-test-suite (commit 062b4dc)",
                    "license": "no LICENSE file in repo; derived from WMT news test sets (research use)"}
                for cr in args.corruptions:
                    cs = corrupt_evalset(cr, sents, lang)
                    cst = write_jsonl(os.path.join(lang_dir, f"ersatz-corrupted-asr-{cr}.jsonl"), cs)
                    built["datasets"][f"ersatz-corrupted-asr-{cr}"] = {**cst, "corruption": cr}
                print(f"[ersatz {lang}] {st['n_sentences']} sentences, {st['n_chars']} chars")

        if "ted2020" in args.datasets:
            test = build_ted2020(lang, os.path.join(EXTERNAL, "hf_cache"))
            if test is None:
                print(f"[ted2020 {lang}] not available")
            else:
                for cr in args.corruptions:
                    cs = corrupt_evalset(cr, test, lang)
                    cst = write_jsonl(os.path.join(lang_dir, f"ted2020-corrupted-asr-{cr}.jsonl"), cs)
                    built["datasets"][f"ted2020-corrupted-asr-{cr}"] = {**cst, "corruption": cr,
                        "source": "https://opus.nlpl.eu/TED2020.php (OPUS TED2020 v1, mono)",
                        "license": "TED content under CC BY-NC-ND 4.0 (evaluation only)"}
                print(f"[ted2020 {lang}] {len(test)} test sentences (corrupted variants written)")

        if "tweets" in args.datasets:
            ss_root = os.path.join(EXTERNAL, "short-sequences")
            try:
                if lang == "sr":
                    train_docs, test_docs = build_tweets_sr(ss_root)
                    split_info = {"train_file": "reldi-normtagner-sr-train.conllu.gz",
                                  "test_file": "reldi-normtagner-sr-test.conllu.gz",
                                  "split": "official ReLDI train/test"}
                elif lang == "sl":
                    train_docs, test_docs = build_tweets_sl(ss_root, seed=args.tweets_seed)
                    split_info = {"file": "janes-rsdo.ud.connlu (Janes-Tag 3.0)",
                                  "split": "random 50/50 (authors shuffle unseeded; "
                                           f"we seed {args.tweets_seed})"}
                else:
                    train_docs = test_docs = None
            except FileNotFoundError as e:
                print(f"[tweets {lang}] missing source: {e}")
                train_docs = test_docs = None

            if test_docs:
                st = write_docs_jsonl(os.path.join(lang_dir, "short-sequences.jsonl"), test_docs)
                built["datasets"]["short-sequences"] = {**st, **split_info,
                    "source": "CLARIN.SI (ReLDI-NormTagNER-sr 3.0 / Janes-Tag 3.0), public download",
                    "license": "see CLARIN.SI repository records (CC BY-NC-SA family; check item)"}
                for cr in args.corruptions:
                    # doc mode: corrupt each sentence, keep tweet structure.
                    # One tokenizer per language (stateless; the authors spawn one
                    # per call in extract_all_data.py, which is equivalent).
                    if cr == "char":
                        corrupt_one = lambda s: preprocess_sentence(  # noqa: E731
                            "".join(c for c in s if c not in PUNCT_CHARS).lower())
                    else:
                        try:
                            tok = MosesTokenizer(lang, no_escape=(cr == "mosesne"))
                            detok = MosesDetokenizer(lang)

                            def corrupt_one(s, tok=tok, detok=detok):
                                kept = [t for t in tok(s) if t not in PUNCT_CHARS]
                                return preprocess_sentence(detok(kept).lower())
                        except Exception:
                            corrupt_one = lambda s: preprocess_sentence(  # noqa: E731
                                "".join(c for c in s if c not in PUNCT_CHARS).lower())
                    docs_out = [[corrupt_one(s) for s in doc] for doc in test_docs]
                    cst = write_docs_jsonl(os.path.join(lang_dir, f"short-sequences-corrupted-asr-{cr}.jsonl"), docs_out)
                    built["datasets"][f"short-sequences-corrupted-asr-{cr}"] = {**cst, "corruption": cr}
                print(f"[tweets {lang}] {st['n_documents']} docs, {st['n_sentences']} sentences")

        if built["datasets"]:
            manifest["builds"] = [b for b in manifest["builds"]
                                   if not (b.get("lang") == lang and b.get("ud_version") == args.ud_version)]
            manifest["builds"].append(built)
            json.dump(manifest, open(manifest_path, "w", encoding="utf-8"), indent=2, ensure_ascii=False)

    # code-switching pseudo-languages (not in language_info.csv)
    if "code-switching" in args.datasets:
        for pair in args.code_switching_pairs:
            built = {"lang": pair, "ud_version": args.ud_version, "datasets": {}}
            lang_dir = os.path.join(out_root, pair)
            try:
                test, train, corrupt_lang = build_code_switching(
                    pair, EXTERNAL, os.path.join(EXTERNAL, "ud", f"v{args.ud_version}"))
            except Exception as e:
                print(f"[code-switching {pair}] FAILED: {type(e).__name__}: {e}")
                continue
            st = write_jsonl(os.path.join(lang_dir, "code-switching.jsonl"), test)
            src = ("UD_Turkish_German-SAGT (official UD v2.13)"
                   if pair == "tr-de" else
                   "UD_Spanish_English-Miami 'annotating' branch, en-spa_codeswitched_sentences.conllu "
                   "(not in official UD releases; sha256 d0ad4938...)")
            built["datasets"]["code-switching"] = {**st, "source": src,
                "corrupt_lang": corrupt_lang,
                "license": "per-treebank (UD); Miami corpus CC BY 3.0 per treebank README"}
            for cr in args.corruptions:
                cs = corrupt_evalset(cr, test, corrupt_lang)
                cst = write_jsonl(os.path.join(lang_dir, f"code-switching-corrupted-asr-{cr}.jsonl"), cs)
                built["datasets"][f"code-switching-corrupted-asr-{cr}"] = {**cst, "corruption": cr}
            print(f"[code-switching {pair}] {st['n_sentences']} test sentences")
            manifest["builds"] = [b for b in manifest["builds"] if b.get("lang") != pair]
            manifest["builds"].append(built)
            json.dump(manifest, open(manifest_path, "w", encoding="utf-8"), indent=2, ensure_ascii=False)

    print(f"manifest -> {manifest_path}")


if __name__ == "__main__":
    main()
