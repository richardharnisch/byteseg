"""Corpus pipeline for the SaT distillation data (PLAN.md Phase 0, item 4).

This module owns:
- the language map: SaT's 85 languages (wtpsplit README list) -> FineWeb-2
  configs (ISO 639-3 + script), HPLT v3 codes, Wikipedia/MADLAD top-ups;
- the newline policy applied to every sampled document (see
  ``apply_newline_policy`` - the decision and its evidence are documented in
  results/corpus/CORPUS.md);
- basic document filters (min length, max non-letter fraction);
- document-level exact dedup (xxhash) with a crash-safe append-only hash log;
- the streaming sampler core that writes sharded ``jsonl.zst`` with document
  ids, source revision and paragraph-break offsets, resumable after a crash;
- the decontamination index: exact-hash (doc + sentence) and 13-gram overlap
  against every frozen evaluation sentence, with an extensible source
  registry (v219, sepp now; data/sateval once it exists);
- the teacher-target storage format: one uint8 probability per character,
  sharded alongside the text shards, with random-access reads.

Heavy dependencies (xxhash, zstandard) are optional: the module imports
without them so the language map and policies stay usable in the base .venv;
functions that need them raise a clear error. Hash values differ between
backends (xxh3_64 vs blake2b-8), so a dedup log built with one backend must
not be mixed with the other; the backend is recorded in every manifest.
"""

from __future__ import annotations

import bisect
import io
import json
import os
import re
import struct
import time
import unicodedata
from pathlib import Path

try:  # light extra, installed in envs/corpus
    import xxhash

    _HAS_XXHASH = True
except ImportError:  # pragma: no cover - fallback path
    xxhash = None
    _HAS_XXHASH = False

try:  # light extra, installed in envs/corpus
    import zstandard as zstd

    _HAS_ZSTD = True
except ImportError:  # pragma: no cover - fallback path
    zstd = None
    _HAS_ZSTD = False

import numpy as np

# --------------------------------------------------------------------------
# 1. Languages and sources
# --------------------------------------------------------------------------

# SaT's 85 supported languages, in wtpsplit README order (verified against
# wtpsplit 2.2.2 data/language_info.csv, installed at
# .venv/lib/python3.12/site-packages/wtpsplit/data/language_info.csv;
# the README list is cited in
# sat-cascade/research_notes/Tenfold faster sentence segmentation/
# distillation_corpora.md, Key Question 1).
SAT_LANGUAGES: list[str] = [
    "af", "am", "ar", "az", "be", "bg", "bn", "ca", "ceb", "cs", "cy", "da",
    "de", "el", "en", "eo", "es", "et", "eu", "fa", "fi", "fr", "fy", "ga",
    "gd", "gl", "gu", "ha", "he", "hi", "hu", "hy", "id", "ig", "is", "it",
    "ja", "jv", "ka", "kk", "km", "kn", "ko", "ku", "ky", "la", "lt", "lv",
    "mg", "mk", "ml", "mn", "mr", "ms", "mt", "my", "ne", "nl", "no", "pa",
    "pl", "ps", "pt", "ro", "ru", "si", "sk", "sl", "sq", "sr", "sv", "ta",
    "te", "tg", "th", "tr", "uk", "ur", "uz", "vi", "xh", "yi", "yo", "zh",
    "zu",
]
assert len(SAT_LANGUAGES) == 85 and len(set(SAT_LANGUAGES)) == 85

# Languages whose sentences are joined with "" (not " ") in SaT's evaluation
# (wtpsplit utils/__init__.py SEPARATORS, driven by the no_whitespace column
# of language_info.csv). Thai is the one language without sentence-final
# punctuation in the same table (no_punctuation column).
NO_WHITESPACE = frozenset({"ja", "km", "my", "zh"})
# Decontamination unit (13-grams and the exact-sentence eligibility rule):
# languages written without spaces between words use characters. Thai
# writes spaces between phrases and sentences but not between words, so it
# is character-level here, while NO_WHITESPACE (which also decides how
# sentences are joined, as in SaT's evaluation) excludes it. Measured on
# the Thai benchmark files, the word rule left 77.5% (UD) to 95.3%
# (OPUS100) of test sentences unprotected (docs/STATUS.md D12).
CHAR_GRAM_LANGS = NO_WHITESPACE | frozenset({"th"})
# Documents Thai's lack of sentence-final punctuation (wtpsplit
# language_info.csv, the no_punctuation column). Deliberately unused by
# any behaviour: nothing in the decontamination or view pipeline branches
# on it, because R2's Thai problem (M1/D12) was the gram UNIT, not
# punctuation handling - CHAR_GRAM_LANGS above is the fix. Kept as a
# recorded fact about the language set (R2 minor 4).
NO_PUNCTUATION = frozenset({"th"})

# D20 (docs/STATUS.md): in Thai, Khmer and Burmese, combining vowels and
# tone marks are code points, so 13 characters are about three words and
# any single 13-gram hit flags common phrases: D12's rule dropped 96.7% of
# Thai, 96.8% of Khmer and 54.3% of Burmese web documents
# (results/corpus/d20_probe). For these languages the n-gram channel
# flags a document only when it holds a run of at least NGRAM_RUN_MIN
# consecutive 13-character windows that are all benchmark n-grams, i.e. a
# span of NGRAM_RUN_MIN + 12 = 38 characters every 13-gram of which is in
# the benchmark (about 8-9 words). Exact-document and exact-sentence rules
# are unchanged. A measure-time rule: the index itself is unchanged.
RUN_RULE_LANGS = frozenset({"th", "km", "my"})
NGRAM_RUN_MIN = 26
#: recorded in the sampler's state.json and in decontam_provenance()
#: (student_data), so a cache or sample built under other rules is visible
DECONTAM_RULES = (f"ngram13 any-hit; run>={NGRAM_RUN_MIN} windows for "
                  + ",".join(sorted(RUN_RULE_LANGS)) + " (D20)")


def max_true_run(flags) -> int:
    """Length of the longest run of consecutive True values."""
    best = cur = 0
    for f in flags:
        cur = cur + 1 if f else 0
        if cur > best:
            best = cur
    return best

# SaT code -> FineWeb-2 config (ISO 639-3 + script). All values verified
# against the FineWeb-2 config list (results/corpus/config_sizes.json;
# scripts/corpus/verify_configs.py). English is NOT in FineWeb-2 (dataset
# card: "For English data, please refer to the original FineWeb") and is
# sampled from HuggingFaceFW/fineweb (config sample-10BT).
FW2_CONFIG: dict[str, str] = {
    "af": "afr_Latn", "am": "amh_Ethi", "ar": "arb_Arab", "az": "azj_Latn",
    "be": "bel_Cyrl", "bg": "bul_Cyrl", "bn": "ben_Beng", "ca": "cat_Latn",
    "ceb": "ceb_Latn", "cs": "ces_Latn", "cy": "cym_Latn", "da": "dan_Latn",
    "de": "deu_Latn", "el": "ell_Grek", "eo": "epo_Latn", "es": "spa_Latn",
    "et": "ekk_Latn", "eu": "eus_Latn", "fa": "fas_Arab", "fi": "fin_Latn",
    "fr": "fra_Latn", "fy": "fry_Latn", "ga": "gle_Latn", "gd": "gla_Latn",
    "gl": "glg_Latn", "gu": "guj_Gujr", "ha": "hau_Latn", "he": "heb_Hebr",
    "hi": "hin_Deva", "hu": "hun_Latn", "hy": "hye_Armn", "id": "ind_Latn",
    "ig": "ibo_Latn", "is": "isl_Latn", "it": "ita_Latn", "ja": "jpn_Jpan",
    "jv": "jav_Latn", "ka": "kat_Geor", "kk": "kaz_Cyrl", "km": "khm_Khmr",
    "kn": "kan_Knda", "ko": "kor_Hang", "ku": "kmr_Latn", "ky": "kir_Cyrl",
    "la": "lat_Latn", "lt": "lit_Latn", "lv": "lvs_Latn", "mg": "plt_Latn",
    "mk": "mkd_Cyrl", "ml": "mal_Mlym", "mn": "khk_Cyrl", "mr": "mar_Deva",
    "ms": "zsm_Latn", "mt": "mlt_Latn", "my": "mya_Mymr", "ne": "npi_Deva",
    "nl": "nld_Latn", "no": "nob_Latn", "pa": "pan_Guru", "pl": "pol_Latn",
    "ps": "pbt_Arab", "pt": "por_Latn", "ro": "ron_Latn", "ru": "rus_Cyrl",
    "si": "sin_Sinh", "sk": "slk_Latn", "sl": "slv_Latn", "sq": "als_Latn",
    "sr": "srp_Cyrl", "sv": "swe_Latn", "ta": "tam_Taml", "te": "tel_Telu",
    "tg": "tgk_Cyrl", "th": "tha_Thai", "tr": "tur_Latn", "uk": "ukr_Cyrl",
    "ur": "urd_Arab", "uz": "uzn_Latn", "vi": "vie_Latn", "xh": "xho_Latn",
    "yi": "ydd_Hebr", "yo": "yor_Latn", "zh": "cmn_Hani", "zu": "zul_Latn",
}
assert set(FW2_CONFIG) == set(SAT_LANGUAGES) - {"en"}

# Additional FineWeb-2 configs merged into the same language pool after the
# primary config is exhausted (script variants and macrolanguage splits).
FW2_EXTRA: dict[str, tuple[str, ...]] = {
    "az": ("azb_Arab",),            # South Azerbaijani (Arabic script)
    "ku": ("kmr_Cyrl", "ckb_Arab"),  # Kurmanji-Cyrl + Sorani
    "no": ("nno_Latn",),             # Norwegian Nynorsk
    "zh": ("yue_Hani",),             # Cantonese
}

# SaT code -> HPLT v3.0 language-script codes (data.hplt-project.org/three
# manifest, 198 languages). Differences vs FineWeb-2: fa -> pes (the modern
# standard variety HPLT uses), zh split by script, ku without the tiny
# kmr_Cyrl. HPLT v3 does NOT cover fy (Western Frisian) and la (Latin) -
# FineWeb-2 remains the only primary source for those two.
HPLT_CODES: dict[str, tuple[str, ...]] = {
    lang: (cfg,) for lang, cfg in FW2_CONFIG.items()
    if lang not in ("en", "fa", "zh", "az", "ku", "no", "fy", "la")
}
HPLT_CODES.update({
    "fa": ("pes_Arab",),
    "zh": ("cmn_Hans", "cmn_Hant"),
    "az": ("azj_Latn", "azb_Arab"),
    "ku": ("kmr_Latn", "ckb_Arab"),
    "no": ("nob_Latn", "nno_Latn"),
})
assert "en" not in HPLT_CODES and len(HPLT_CODES) == 82

# Wikipedia 20231101 configs (wikimedia/wikipedia), used only as top-up for
# tiny languages. Edition codes equal the SaT codes except Norwegian: the
# Norwegian Wikipedia edition is "no" (bokmal content), Nynorsk is "nn".
WIKI_CONFIG: dict[str, str] = {
    **{lang: f"20231101.{lang}" for lang in SAT_LANGUAGES},
}
WIKI_EXTRA: dict[str, tuple[str, ...]] = {"no": ("20231101.nn",)}

# Tier budgets (chars per language). Assignment follows the recipe in
# research_notes/.../distillation_corpora.md Key Question 6 (high/mid/low
# examples extended to all 85 languages; the per-language availability that
# justifies each assignment is in results/corpus/config_sizes.json).
TIER_HIGH = 200_000_000
TIER_MID = 100_000_000
TIER_LOW_MAX = 50_000_000
TIER_LOW_FLOOR = 20_000_000

TIERS: dict[str, str] = {}
for _lang in (
    "en de fr es ru it pt ja zh ar fa id pl nl tr vi uk cs ko sv no ro hu el hi"
).split():
    TIERS[_lang] = "high"
for _lang in (
    "ca he th bn ta te ml mr kn ms fi da bg sk sl lt lv et is ga cy gl eu ka"
    " kk hy az uz ky tg sr ur"
).split():
    TIERS[_lang] = "mid"
for _lang in (
    "af am be ceb eo fy gd gu ha ig jv km ku la mg mk mn mt my ne pa ps si sq"
    " xh yi yo zu"
).split():
    TIERS[_lang] = "low"
assert set(TIERS) == set(SAT_LANGUAGES) and len(TIERS) == 85


def tier_budget(lang: str) -> int:
    """Nominal char budget (low tier is capped by availability at sampling
    time, floored at TIER_LOW_FLOOR)."""
    return {"high": TIER_HIGH, "mid": TIER_MID, "low": TIER_LOW_MAX}[TIERS[lang]]


# --------------------------------------------------------------------------
# 2. Newline policy and filters
# --------------------------------------------------------------------------

# A "break" is a maximal run of whitespace containing at least one newline
# (after \r\n / lone \r are folded to \n). Tabs and plain spaces around the
# newlines belong to the break. Everything else is kept byte-faithfully.
RE_BREAK = re.compile(r"(?:[^\S\n]*\n)+[^\S\n]*")


def apply_newline_policy(text: str, lang: str) -> tuple[str, list[int]]:
    """Collapse every newline run (paragraph break) of `text`.

    Whitespace languages (SaT separator " "): the break becomes ONE space,
    exactly how SaT's evaluation joins gold sentences (wtpsplit
    evaluation/__init__.py get_labels) and how wtpsplit's training
    corruption replaces a newline with a space token (newline_remove_prob
    1.0, newline_whitespace_prob 0.99; research note
    sat_eval_suite_and_recipe.md Key Question 3). No-whitespace languages
    (ja/km/my/zh, separator ""): the break is removed, like the corrupt_
    training no-whitespace branch. Returns (new_text, pb) where pb lists
    the offsets in new_text at which a break was collapsed (for whitespace
    languages: the position of the inserted space).
    """
    if "\n" not in text and "\r" not in text:
        return text, []
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if "\n" not in text:
        return text, []
    sep = "" if lang in NO_WHITESPACE else " "
    out: list[str] = []
    pb: list[int] = []
    pos = 0
    length = 0
    for m in RE_BREAK.finditer(text):
        seg = text[pos : m.start()]
        out.append(seg)
        length += len(seg)
        pos = m.end()
        if pos < len(text) and length > 0:
            pb.append(length)
            out.append(sep)
            length += len(sep)
    out.append(text[pos:])
    return "".join(out), pb


# Junk filter. Letters = Unicode letters plus combining marks (categories
# Mn/Mc/Me). Marks must count as letters: scripts with vowel signs
# (Devanagari, Thai, Khmer, Myanmar...) are 30-50% marks per character and
# would otherwise be rejected as junk. Python's \w does not include marks,
# so the 2,450 mark characters (310 ranges, generated from unicodedata on
# Python 3.12.9) are listed explicitly below.
_MARKS = (
    "\u0300-\u036f\u0483-\u0489\u0591-\u05bd\u05bf\u05c1-\u05c2\u05c4-\u05c5"
    "\u05c7\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06dc\u06df-\u06e4"
    "\u06e7-\u06e8\u06ea-\u06ed\u0711\u0730-\u074a\u07a6-\u07b0\u07eb-\u07f3"
    "\u07fd\u0816-\u0819\u081b-\u0823\u0825-\u0827\u0829-\u082d\u0859-\u085b"
    "\u0898-\u089f\u08ca-\u08e1\u08e3-\u0903\u093a-\u093c\u093e-\u094f"
    "\u0951-\u0957\u0962-\u0963\u0981-\u0983\u09bc\u09be-\u09c4"
    "\u09c7-\u09c8\u09cb-\u09cd\u09d7\u09e2-\u09e3\u0a01-\u0a03\u0a3c"
    "\u0a3e-\u0a42\u0a47-\u0a48\u0a4b-\u0a4d\u0a51\u0a70-\u0a71\u0a75"
    "\u0a81-\u0a83\u0abc\u0abe-\u0ac5\u0ac7-\u0ac9\u0acb-\u0acd\u0ae2-\u0ae3"
    "\u0b01-\u0b03\u0b3c\u0b3e-\u0b44\u0b47-\u0b48\u0b4b-\u0b4d\u0b56-\u0b57"
    "\u0b62-\u0b63\u0b82\u0bbe-\u0bc2\u0bc6-\u0bc8\u0bca-\u0bcd\u0bd7"
    "\u0c00-\u0c03\u0c3e-\u0c44\u0c46-\u0c48\u0c4a-\u0c4d\u0c55-\u0c56"
    "\u0c62-\u0c63\u0c81-\u0c83\u0cbc\u0cbe-\u0cc4\u0cc6-\u0cc8\u0cca-\u0ccd"
    "\u0cd5-\u0cd6\u0ce2-\u0ce3\u0d01-\u0d03\u0d3e-\u0d44\u0d46-\u0d48"
    "\u0d4a-\u0d4d\u0d57\u0d62-\u0d63\u0d82-\u0d83\u0dca\u0dcf-\u0dd4"
    "\u0dd6\u0dd8-\u0ddf\u0df2-\u0df3\u0e31\u0e34-\u0e3a\u0e47-\u0e4e"
    "\u0eb1\u0eb4-\u0eb9\u0ebb-\u0ebc\u0ec8-\u0ecd\u0f18-\u0f19\u0f35"
    "\u0f37\u0f39\u0f3e-\u0f3f\u0f71-\u0f84\u0f86-\u0f87\u0f8d-\u0f97"
    "\u0f99-\u0fbc\u0fc6\u102b-\u103e\u1056-\u1059\u105e-\u1060\u1061-\u1064"
    "\u1067-\u106d\u1071-\u1074\u1082\u1085-\u1086\u108d\u109d\u135d-\u135f"
    "\u1712-\u1714\u1732-\u1734\u1752-\u1753\u1772-\u1773\u17b4-\u17d3"
    "\u17dd\u180b-\u180d\u18a9\u1920-\u1922\u1927-\u1928\u1932\u1939-\u193b"
    "\u1a17-\u1a18\u1a1b-\u1a1e\u1a56\u1a58-\u1a5e\u1a60\u1a62\u1a65-\u1a6c"
    "\u1a73-\u1a7c\u1a7f\u1ab0-\u1abd\u1abe\u1b00-\u1b03\u1b34\u1b36-\u1b3a"
    "\u1b3c\u1b42\u1b6b-\u1b73\u1b80-\u1b81\u1ba1-\u1bad\u1be6\u1be8-\u1be9"
    "\u1bed\u1bef-\u1bf1\u1c2c-\u1c33\u1c36-\u1c37\u1cd0-\u1cd2\u1cd4-\u1ce0"
    "\u1ce2-\u1ce8\u1ced\u1cf4\u1cf8-\u1cf9\u1dc0-\u1dff\u20d0-\u20f0"
    "\u2cef-\u2cf1\u2d7f\u2de0-\u2dff\u302a-\u302f\u3099-\u309a\ua66f-\ua672"
    "\ua674-\ua67d\ua69e-\ua69f\ua6f0-\ua6f1\ua802\ua806\ua80b\ua823-\ua827"
    "\ua82c\ua880-\ua881\ua8b4-\ua8c3\ua8f2-\ua8f7\ua8fb\ua8fd\ua8ff"
    "\ua90a-\ua925\ua930-\ua946\ua960-\ua97c\ua984-\ua9b2\ua9cf-\ua9d0"
    "\ua9e0-\ua9e4\ua9e6-\ua9ef\ua9fa-\ua9fe\uaa00-\uaa28\uaa40-\uaa42"
    "\uaa44-\uaa4b\uaa60-\uaa6f\uaa70-\uaa76\uaa7a\uaa7e-\uaaaf\uaab1"
    "\uaab5-\uaab6\uaab9-\uaabd\uaac0\uaac2\uaadb-\uaadd\uaae0-\uaaea"
    "\uaaf2-\uaaf4\uab01-\uab06\uab09-\uab0e\uab11-\uab16\uab20-\uab26"
    "\uab28-\uab2e\uab30-\uab5a\uab5c-\uab65\uab70-\uabe2\uac00-\ud7a3"
    "\ud7b0-\ud7c6\ud7cb-\ud7fb\ufb1e\ufe00-\ufe0f\ufe20-\ufe2f"
)
# everything that is neither a letter nor a mark (whitespace included)
RE_NON_LETTER = re.compile(r"[\W\d_]+", re.UNICODE)
# letters + marks (runs of either)
RE_LETTER_OR_MARK = re.compile(rf"(?:[^\W\d_]|[{_MARKS}])+")
RE_WHITESPACE = re.compile(r"\s+", re.UNICODE)


def nonletter_fraction(text: str) -> float:
    """Fraction of non-letter characters among non-whitespace characters.

    Digits, punctuation and symbols count as non-letters; Unicode letters
    and combining marks count as letters (see _MARKS).
    """
    stripped = RE_WHITESPACE.sub("", text)
    if not stripped:
        return 1.0
    n_letters = len(stripped) - len(RE_LETTER_OR_MARK.sub("", stripped))
    return 1.0 - n_letters / len(stripped)


def passes_basic_filters(
    text: str, min_chars: int = 500, max_nonletter: float = 0.25
) -> bool:
    """Min length + max non-letter fraction (documented defaults)."""
    if len(text) < min_chars:
        return False
    return nonletter_fraction(text) <= max_nonletter


# --------------------------------------------------------------------------
# 3. Hashing (dedup + decontamination)
# --------------------------------------------------------------------------

HASH_BACKEND = "xxh3_64" if _HAS_XXHASH else "blake2b8"


def hash64(data) -> int:
    """64-bit content hash used for dedup and decontamination.

    xxHash3 (64-bit) when available (envs/corpus), otherwise an 8-byte
    BLAKE2b digest (base .venv). Values are NOT interchangeable between
    backends; manifests record HASH_BACKEND.
    """
    if isinstance(data, str):
        data = data.encode("utf-8")
    if _HAS_XXHASH:
        return xxhash.xxh3_64_intdigest(data)
    import hashlib

    return int.from_bytes(
        hashlib.blake2b(data, digest_size=8).digest(), "little"
    )


# Decontamination normalization strips punctuation/symbols/whitespace but
# PRESERVES combining marks: Devanagari/Thai/Khmer vowel signs are part
# of words, and stripping them (marks are not Python \w) shreds e.g.
# Hindi into single consonants, making every "13-gram" a loose character
# sequence (measured on the distill pilot: 62/1647 hi docs flagged by
# degenerate grams like "भ रत य जनत प र ट क वर ष ठ न त").
RE_NONWORD = re.compile(rf"(?![{_MARKS}])[\W_]+", re.UNICODE)

# R2 minor 5: the modifier-letter apostrophes are LETTERS (category Lm),
# so NFKC+casefold leaves them and RE_NONWORD does not strip them, while
# every true apostrophe is punctuation and becomes a space. Folding them
# onto the apostrophe makes an eval sentence and a web document that
# differ only in apostrophe style ("itʼs" / "itʻs" vs "it's") normalize to
# the same string. U+2019 (') needs no fold: it is punctuation already.
APOSTROPHE_FOLDS = {0x02BC: ord("'"), 0x02BB: ord("'")}

# Version of the decontamination rules that build an index, recorded in
# index.json and enforced by DecontamIndex.load() exactly like
# char_gram_langs: an index built under another version is refused, so a
# pre-Q22 index can never be silently checked with these rules.
# v1 (implicit, pre-Q22): NFKC + casefold + punctuation strip; word/char
#     13-grams; fragment + pair candidates; D12's CHAR_GRAM_LANGS.
# v2 (Q22, review R2): U+02BC/U+02BB fold like apostrophes in
#     normalize_eval_text (minor 5, both sides); build-side evaluation
#     doc units of no-whitespace languages get the check-side newline
#     policy (minor 3); suffix-window candidates (minor 2, check side
#     only - no stored hash changes, but the version pins rule set and
#     index together).
EVAL_NORM_VERSION = 2


def normalize_eval_text(text: str) -> str:
    """Decontamination normalization: modifier-letter apostrophes (U+02BC,
    U+02BB) folded onto the apostrophe, then NFKC, casefold, punctuation
    and symbols stripped (keeping combining marks - see RE_NONWORD),
    whitespace collapsed, stripped.

    Clean and corrupted variants (lowercase / punctuation-stripped views)
    of the same sentence map to one string, so one index protects every
    evaluation variant.
    """
    s = text.translate(APOSTROPHE_FOLDS)
    s = unicodedata.normalize("NFKC", s).casefold()
    return RE_NONWORD.sub(" ", s).strip()


def ngrams(text_normalized: str, lang: str, n: int = 13) -> list[str]:
    """13-grams for the overlap check: word-level for whitespace languages,
    character-level for languages without spaces between words
    (CHAR_GRAM_LANGS: ja/km/my/th/zh), following GPT-3-style n-gram
    decontamination (Brown et al. 2020, Appendix C) as adopted by the data
    recipe (distillation_corpora.md, Step 3)."""
    if lang in CHAR_GRAM_LANGS:
        return [
            text_normalized[i : i + n]
            for i in range(len(text_normalized) - n + 1)
        ]
    words = text_normalized.split()
    return [" ".join(words[i : i + n]) for i in range(len(words) - n + 1)]


# --------------------------------------------------------------------------
# 4. Shard writer / sampler core
# --------------------------------------------------------------------------


def _require_zstd():
    if not _HAS_ZSTD:
        raise RuntimeError(
            "zstandard is required for jsonl.zst shards; it is installed in "
            "envs/corpus (uv pip install zstandard) but missing here"
        )
    return zstd


def iter_jsonl_zst(path):
    """Yield (line_index, obj) from a jsonl or jsonl.zst file."""
    path = Path(path)
    if path.suffix == ".zst":
        zstandard = _require_zstd()
        dctx = zstandard.ZstdDecompressor()
        with open(path, "rb") as fh, dctx.stream_reader(fh) as reader:
            text = io.TextIOWrapper(reader, encoding="utf-8")
            for i, line in enumerate(text):
                if line.strip():
                    yield i, json.loads(line)
    else:
        with open(path, encoding="utf-8") as fh:
            for i, line in enumerate(fh):
                if line.strip():
                    yield i, json.loads(line)


def closed_shards(out_dir: Path, prefix: str) -> list[Path]:
    """Shards of a run that have a sidecar (closed cleanly), in order."""
    out = []
    for p in sorted(Path(out_dir).glob(f"{prefix}-*.jsonl.zst")):
        if (p.parent / (p.name + ".json")).exists():
            out.append(p)
    return out


class ShardWriter:
    """Writes sharded jsonl.zst with a sidecar manifest per shard.

    A shard is closed (getting its sidecar .json with n_docs, n_chars and
    the dedup-log position) when the shard reaches `shard_chars`. An
    interrupted run leaves the last shard without a sidecar; resume drops
    it (if its zstd stream is broken) and rewinds the dedup log to the
    position recorded by the last closed shard.
    """

    def __init__(
        self,
        out_dir: Path,
        prefix: str,
        shard_chars: int = 100_000_000,
        dedup_bytes_fn=None,
        sidecar_extra: dict | None = None,
    ):
        """`dedup_bytes_fn` (optional) is queried at every shard close to
        record the durable dedup-log position in the shard sidecar; resume
        rewinds the log to the last closed shard's position.
        `sidecar_extra` (optional) is copied into every sidecar: the
        sampler records the decontamination settings each shard was
        filtered under there (lead fix after Q31), because a killed run
        leaves closed shards but no state file."""
        self.out_dir = Path(out_dir)
        self._sidecar_extra = dict(sidecar_extra or {})
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.prefix = prefix
        self.shard_chars = max(1, shard_chars)
        self._dedup_bytes_fn = dedup_bytes_fn
        self.index = 0
        self.n_docs = 0
        self.n_chars = 0
        self._shard_docs = 0
        self._shard_chars = 0
        self._fh = None
        self._writer = None
        # continue after the last closed shard (sidecar present) or the
        # last unterminated one (no sidecar: truncate and reopen it)
        # continue after the last closed shard (sidecar present); any
        # unterminated shard (no sidecar) is the resume point: earlier
        # unterminated shards are stale and removed
        closed = closed_shards(self.out_dir, prefix)
        all_shards = sorted(self.out_dir.glob(f"{prefix}-*.jsonl.zst"))
        unterminated = [
            p for p in all_shards
            if not (p.parent / (p.name + ".json")).exists()
        ]
        if closed:
            self.index = int(closed[-1].name.split("-")[-1].split(".")[0]) + 1
        if unterminated:
            self.index = int(unterminated[-1].name.split("-")[-1].split(".")[0])
            for p in unterminated[:-1]:
                p.unlink()
        # pre-existing closed-shard totals count toward the writer stats
        for p in closed:
            side = json.loads((p.parent / (p.name + ".json")).read_text())
            self.n_docs += side["n_docs"]
            self.n_chars += side["n_chars"]
        self._open(self.index)

    def _shard_path(self, i: int) -> Path:
        return self.out_dir / f"{self.prefix}-{i:05d}.jsonl.zst"

    def _open(self, i: int) -> None:
        zstandard = _require_zstd()
        path = self._shard_path(i)
        if path.exists() and not (path.parent / (path.name + ".json")).exists():
            # unterminated shard from a crashed run: restart it
            path.unlink()
        self._cmp = zstandard.ZstdCompressor(level=3)
        self._fh = open(path, "wb")
        self._writer = self._cmp.stream_writer(self._fh)
        self._shard_docs = 0
        self._shard_chars = 0

    def write(self, record: dict) -> None:
        assert self._writer is not None and self._fh is not None
        self._writer.write(
            (json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8")
        )
        n = len(record["text"])
        self._shard_docs += 1
        self._shard_chars += n
        self.n_docs += 1
        self.n_chars += n
        if self._shard_chars >= self.shard_chars:
            self.close_shard()

    def close_shard(
        self, dedup_log_bytes: int | None = None, open_next: bool = True
    ) -> Path:
        """Finish the current shard, write its sidecar, open the next one
        (unless open_next=False - used by close())."""
        assert self._writer is not None and self._fh is not None
        path = self._shard_path(self.index)
        self._writer.close()
        self._fh.close()
        if self._dedup_bytes_fn is not None and dedup_log_bytes is None:
            dedup_log_bytes = self._dedup_bytes_fn()
        sidecar = {
            "shard": path.name,
            "n_docs": self._shard_docs,
            "n_chars": self._shard_chars,
            "dedup_log_bytes": dedup_log_bytes,
            "closed_at": time.time(),
            **self._sidecar_extra,
        }
        (path.parent / (path.name + ".json")).write_text(
            json.dumps(sidecar), encoding="utf-8"
        )
        self.index += 1
        self._shard_docs = 0
        self._shard_chars = 0
        if open_next:
            self._open(self.index)
        return path

    def close(self, dedup_log_bytes: int | None = None) -> Path | None:
        """Close the final shard (an empty final shard is removed)."""
        path = self._shard_path(self.index)
        had_docs = self._shard_docs > 0
        self.close_shard(dedup_log_bytes, open_next=False)
        if not had_docs:
            path.unlink(missing_ok=True)
            (path.parent / (path.name + ".json")).unlink(missing_ok=True)
            closed = closed_shards(self.out_dir, self.prefix)
            return closed[-1] if closed else None
        return path

    @staticmethod
    def shard_ok(path: Path) -> bool:
        """True if the zst stream decodes completely (no torn write)."""
        try:
            zstandard = _require_zstd()
            dctx = zstandard.ZstdDecompressor()
            with open(path, "rb") as fh, dctx.stream_reader(fh) as reader:
                while reader.read(1 << 20):
                    pass
            return True
        except Exception:
            return False


class DedupLog:
    """Crash-safe append-only log of accepted-document hashes (uint64 LE).

    On resume the log is replayed into a set. The last closed shard's
    sidecar records how many log bytes are durable; `truncate_to` rewinds
    after a deleted torn shard so no document is lost to a stale hash."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.hashes: set[int] = set()
        self.n_bytes = 0
        if self.path.exists():
            buf = self.path.read_bytes()
            n, rem = divmod(len(buf), 8)
            self.hashes = set(struct.unpack_from(f"<{n}Q", buf))
            self.n_bytes = n * 8
            if rem:  # torn tail write: drop it
                with open(self.path, "r+b") as fh:
                    fh.truncate(n * 8)
        self._fh = open(self.path, "ab")

    def add(self, h: int) -> None:
        self.hashes.add(h)
        self.n_bytes += 8
        self._fh.write(struct.pack("<Q", h))

    def flush(self) -> None:
        self._fh.flush()
        os.fsync(self._fh.fileno())

    def truncate_to(self, nbytes: int) -> None:
        """Drop hashes beyond `nbytes` (after deleting a torn shard)."""
        self._fh.close()
        with open(self.path, "r+b") as fh:
            fh.truncate(nbytes)
        n = nbytes // 8
        buf = self.path.read_bytes()
        self.hashes = set(struct.unpack_from(f"<{n}Q", buf))
        self.n_bytes = nbytes
        self._fh = open(self.path, "ab")

    def close(self) -> None:
        self.flush()
        self._fh.close()


def _write_state_atomic(state_path: Path, stats: dict) -> None:
    """Atomic state.json write: a tmp file in the same directory, then
    os.replace (same filesystem, so the rename is atomic). A kill
    mid-write leaves either the old state or the new one, never a torn
    file the resume path would fail to parse (R4 minor issue)."""
    tmp = state_path.with_name(state_path.name + ".tmp")
    tmp.write_text(json.dumps(stats, indent=1), encoding="utf-8")
    os.replace(tmp, state_path)


def _refuse_resume_mismatch(
    state: dict, state_path: Path, decontam_index, on_contaminated: str
) -> None:
    """Refuse to resume a sample whose stored decontamination settings
    differ from the current ones (Q31, review R4 M1).

    Shards already closed by the stored run were filtered under the
    stored ``decontam_rules``, ``hash_backend`` and ``on_contaminated``;
    a resume under different values would measure only the new documents
    with them, while the state written at the end records only the new
    values - a silent mix inside one sample (the D20 attempt-2 ->
    attempt-4 scenario). Raises RuntimeError naming the differing field,
    the stored and the current value; the remedy is to move the
    language's outputs aside and restart the sample.

    A state written before ``decontam_rules`` was recorded (key missing)
    counts as a mismatch while an index is in use: the rules its shards
    were filtered under are unknown. Without an index nothing is or was
    filtered, so it resumes. ``on_contaminated`` is compared only with
    an index: without one no document is ever flagged, so the policy is
    never consulted.
    """
    current = {
        "decontam_rules": (DECONTAM_RULES if decontam_index is not None
                           else None),
        "hash_backend": HASH_BACKEND,
    }
    if decontam_index is not None:
        current["on_contaminated"] = on_contaminated
    for field, cur in current.items():
        missing = field not in state
        if missing and field == "decontam_rules" and cur is None:
            continue
        if not missing and state[field] == cur:
            continue
        if missing and field == "decontam_rules":
            why = ("the state was written before decontam_rules was "
                   "recorded, so the rules its already-written shards "
                   f"were filtered under are unknown (this run uses "
                   f"{cur!r})")
        else:
            stored = "<not recorded>" if missing else repr(state[field])
            why = (f"{field} differs between the stored run and this "
                   f"run (stored {stored}, current {cur!r})")
        raise RuntimeError(
            f"refusing to resume sampling with state {state_path}: "
            f"{why}; move this language's existing outputs (shards, "
            "dedup log and state file) aside and restart the sample"
        )


def sample_documents(
    lang: str,
    docs,
    budget_chars: int,
    out_dir: Path,
    source: str,
    config: str,
    revision: str,
    min_chars: int = 500,
    max_nonletter: float = 0.25,
    shard_chars: int = 100_000_000,
    decontam_index=None,
    on_contaminated: str = "drop",
    extra_state: dict | None = None,
) -> dict:
    """Sample `budget_chars` characters of `lang` from a document stream.

    `docs` yields dicts with at least {"id", "text"} and optional
    provenance keys (url, dump, lang_score). Every stored document has the
    newline policy applied, passes the basic filters, is exact-deduplicated
    against all previously accepted documents of this language, and (with
    a decontamination index and on_contaminated="drop") is checked against
    the frozen evaluation sets. Returns a stats dict; `state.json` marks
    the run done so a re-invocation skips it. A re-invocation refuses to
    resume when the stored decontamination settings differ from the
    current ones (see `_refuse_resume_mismatch`).
    """
    out_dir = Path(out_dir)
    state_path = out_dir / f"state.{lang}.{source}.json"
    if state_path.exists():
        state = json.loads(state_path.read_text())
        # Q31 / R4 M1: a resume must continue under the same
        # decontamination settings the closed shards were filtered with
        _refuse_resume_mismatch(state, state_path, decontam_index,
                                on_contaminated)
        if state.get("done") and state.get("config") == config:
            return state
    prefix = f"{lang}.{source}"
    closed = closed_shards(out_dir, prefix)
    # Lead fix after Q31: the state file is written only when an
    # invocation ends, so a killed run leaves closed shards and no state;
    # every closed shard's sidecar records the settings it was filtered
    # under and must match too (a sidecar from before this fix has none:
    # with an index that counts as unknown rules and is refused)
    for shard in closed:
        side_path = shard.parent / (shard.name + ".json")
        _refuse_resume_mismatch(json.loads(side_path.read_text()),
                                side_path, decontam_index, on_contaminated)
    log = DedupLog(out_dir / f"{prefix}.dedup.bin")
    if closed:
        # resume: rewind the dedup log to the last durable position
        side = json.loads(
            (closed[-1].parent / (closed[-1].name + ".json")).read_text()
        )
        if side.get("dedup_log_bytes") is not None:
            log.truncate_to(side["dedup_log_bytes"])
    writer = ShardWriter(
        out_dir,
        prefix,
        shard_chars=shard_chars,
        dedup_bytes_fn=lambda: log.n_bytes,
        sidecar_extra={
            "decontam_rules": (DECONTAM_RULES if decontam_index is not None
                               else None),
            "hash_backend": HASH_BACKEND,
            "on_contaminated": on_contaminated,
        },
    )
    stats = {
        "lang": lang,
        "source": source,
        "config": config,
        "revision": revision,
        "budget_chars": budget_chars,
        "min_chars": min_chars,
        "max_nonletter": max_nonletter,
        "hash_backend": HASH_BACKEND,
        # D20: measure-time rules, recorded because they changed without
        # an index rebuild (None: no decontamination)
        "decontam_rules": (DECONTAM_RULES if decontam_index is not None
                           else None),
        # Q31: compared on resume - the policy decides whether a flagged
        # document is dropped or written with a decontam flag, so a
        # resume under another policy would mix the two shard contents
        "on_contaminated": on_contaminated,
        "seen": 0,
        "accepted": 0,
        "skipped_short": 0,
        "skipped_junk": 0,
        "skipped_dup": 0,
        "skipped_contaminated": 0,
        "contaminated_flagged": 0,
        "chars": 0,
        "n_docs_out": 0,
        "done": False,
    }
    if extra_state:
        stats.update(extra_state)
    t0 = time.time()
    for doc in docs:
        stats["seen"] += 1
        text, pb = apply_newline_policy(doc["text"], lang)
        if len(text) < min_chars:
            stats["skipped_short"] += 1
            continue
        if nonletter_fraction(text) > max_nonletter:
            stats["skipped_junk"] += 1
            continue
        h = hash64(text)
        if h in log.hashes:
            stats["skipped_dup"] += 1
            continue
        flag = None
        if decontam_index is not None:
            m = decontam_index.measure(text, lang)
            if m["contaminated"]:
                stats["skipped_contaminated"] += 1
                log.add(h)  # decision is durable: do not re-examine on resume
                if on_contaminated == "drop":
                    continue
                flag = m["reason"]
                stats["contaminated_flagged"] += 1
        log.add(h)
        rec = {
            "id": doc["id"],
            "lang": lang,
            "text": text,
            "src": source,
            "cfg": config,
            "rev": revision,
            "n": len(text),
            "pb": pb,
        }
        if "url" in doc:
            rec["url"] = doc["url"]
        if "dump" in doc:
            rec["dump"] = doc["dump"]
        if flag:
            rec["decontam"] = flag
        writer.write(rec)
        log.flush()
        stats["accepted"] += 1
        stats["chars"] = writer.n_chars
        stats["n_docs_out"] = writer.n_docs
        if writer.n_chars >= budget_chars:
            break
    log.flush()
    last_path = writer.close(log.n_bytes)
    log.close()
    stats["done"] = writer.n_chars >= budget_chars
    stats["chars"] = writer.n_chars
    stats["n_docs_out"] = writer.n_docs
    stats["elapsed_s"] = round(time.time() - t0, 2)
    stats["dedup_hashes"] = len(log.hashes)
    if last_path is not None:
        stats["last_shard"] = last_path.name
    _write_state_atomic(state_path, stats)
    return stats


# --------------------------------------------------------------------------
# 5. Decontamination index
# --------------------------------------------------------------------------

RE_SENT_SPLIT = re.compile(r"\s*[.!?…。！？।؛؟۔]+\s*")

# Exact-sentence protection applies only to eval sentences informative
# enough to be worth protecting: shorter ones (":D", "2.", "Как бы не
# так.") are too generic - indexing them flags every web page containing
# "спасибо" as contaminated (measured: 60 of 67 false positives in the ru
# smoke sample came from <= 4-word eval sentences). The 13-gram rule
# remains the protection for everything longer.
EXACT_SENT_MIN_WORDS = 5        # whitespace languages
EXACT_SENT_MIN_CHARS_NOWS = 10  # CHAR_GRAM_LANGS (character-level unit)


def _exact_sent_eligible(norm: str, lang: str) -> bool:
    if lang in CHAR_GRAM_LANGS:
        return len(norm) >= EXACT_SENT_MIN_CHARS_NOWS
    return len(norm.split()) >= EXACT_SENT_MIN_WORDS


def candidate_sentences(
    text: str, lang: str = "", pairs: bool = True
) -> list[str]:
    """Normalized candidate sentence strings of a document: fragments split
    on runs of sentence-final punctuation, plus (with pairs=True) every
    adjacent fragment pair - this recovers eval sentences with internal
    periods (abbreviations, URLs, emails) that a plain split fragments.

    R2 minor 2 adds a window channel: for every fragment end (a
    sentence-final punctuation run) and the document end, every window
    of EXACT_SENT_MIN_WORDS..12 words (whitespace languages) or
    EXACT_SENT_MIN_CHARS_NOWS..12 characters (CHAR_GRAM_LANGS) ending
    there. It catches the two classes the fragment split misses (R2's
    computed examples): eligible eval sentences with an internal
    abbreviation period embedded with aligned start ("intro. He went to
    Washington D.C. yesterday morning. outro" - the sentence spans three
    fragments, so no fragment, pair or triple equals it) and eligible
    eval sentences embedded WITHOUT preceding sentence-final punctuation
    (their start is inside a fragment; only their end is marked). No
    window longer than 12 units is emitted: eval sentences of >= 13
    words/characters are protected by the 13-gram channel however they
    are embedded, and the window ending at their final punctuation is
    what an exact-sentence hit needs. The residual unprotected class is
    a sentence glued mid-sentence on BOTH sides (its own final
    punctuation also absent).

    Only candidates meeting the exact-sentence informativeness minimum
    (_exact_sent_eligible) are returned; shorter ones are too generic to
    protect (see EXACT_SENT_MIN_WORDS)."""
    out: list[str] = []
    frags = RE_SENT_SPLIT.split(text)
    norms = [normalize_eval_text(f) for f in frags]
    for n in norms:
        if n and _exact_sent_eligible(n, lang):
            out.append(n)
    if pairs:
        for na, nb in zip(norms, norms[1:], strict=False):
            if na and nb:
                j = f"{na} {nb}"
                if _exact_sent_eligible(j, lang):
                    out.append(j)
    # window channel: contiguous word/character windows ending at every
    # fragment end and at the document end. Words of the per-fragment
    # normalizations concatenate to exactly the whole document's
    # normalized words (the punctuation run between fragments and the
    # strip() edges both become the single separating space). One
    # pathological exception: a fragment starting with a bare combining
    # mark diverges (the whole-document \W+ run consumes it, the
    # per-fragment normalization keeps it); real evaluation text carries
    # marks attached to letters, and the invariant is test-pinned for
    # real-shaped text.
    n_max = DecontamIndex.NGRAM_N
    ends: list[int] = []
    if lang in CHAR_GRAM_LANGS:
        joined = " ".join(n for n in norms if n)
        pos = 0
        for n in norms:
            if n:
                pos += len(n)
                ends.append(pos)
                pos += 1  # the joining space
        for e in dict.fromkeys(ends):
            for k in range(EXACT_SENT_MIN_CHARS_NOWS, n_max):
                if e - k >= 0:
                    out.append(joined[e - k : e])
        if lang in RUN_RULE_LANGS:
            # D20: the n-gram channel protects only spans of >= 38
            # characters here, so every space-delimited span of
            # EXACT_SENT_MIN_CHARS_NOWS..37 characters is an exact-sentence
            # candidate (these scripts space phrases and sentences, and
            # Khmer/Burmese sentence marks are not in RE_SENT_SPLIT).
            max_len = NGRAM_RUN_MIN + n_max - 2
            sp = [i for i, ch in enumerate(joined) if ch == " "]
            starts = [0] + [i + 1 for i in sp]
            stops = sp + [len(joined)]
            for s in starts:
                j = bisect.bisect_right(stops, s)
                while j < len(stops) and stops[j] - s <= max_len:
                    if stops[j] - s >= EXACT_SENT_MIN_CHARS_NOWS:
                        out.append(joined[s : stops[j]])
                    j += 1
    else:
        words: list[str] = []
        for n in norms:
            words.extend(n.split())
            ends.append(len(words))
        for e in dict.fromkeys(ends):
            for k in range(EXACT_SENT_MIN_WORDS, n_max):
                if e - k >= 0:
                    out.append(" ".join(words[e - k : e]))
    # windows repeat fragments/pairs; dedupe, keeping first-seen order
    return list(dict.fromkeys(out))


class DecontamIndex:
    """Exact-hash + 13-gram overlap index over frozen evaluation text.

    Built by scripts/corpus/build_decontam_index.py from the sources
    registered in data/corpus/decontam/sources.json (extensible: adding a
    glob, e.g. for data/sateval, and rebuilding is the whole process).
    Parts are stored as sorted uint64 numpy arrays; queries use
    np.searchsorted over the concatenated array.
    """

    NGRAM_N = 13

    def __init__(self, index_dir: Path, load: bool = True):
        self.index_dir = Path(index_dir)
        self.meta: dict = {}
        self.ngram_hashes = np.array([], dtype=np.uint64)
        self.sentence_hashes = np.array([], dtype=np.uint64)
        self.doc_hashes = np.array([], dtype=np.uint64)
        if load:
            self.load()

    # -- building ---------------------------------------------------------
    @staticmethod
    def _collect_units(kind: str, path: Path, lang: str):
        """Yield ("doc"|"sentence", text) from one eval source path.

        kind "v219": `path` is a split dir with clean/{sentences,text}.json;
        contributes one doc (whole text) + every sentence.
        kind "sepp": `path` is a split dir with text.txt + para.json +
        gold.json; docs from para offsets, sentences from gold offsets.
        kind "sentences": `path` is a sentences.json (a plain list of
        sentences; sibling text.txt contributes the doc). This is the
        extension point for data/sateval eval files.
        """
        path = Path(path)
        if kind == "v219":
            sentences = json.loads(
                (path / "clean" / "sentences.json").read_text(encoding="utf-8")
            )
            yield "doc", (path / "clean" / "text.txt").read_text(encoding="utf-8")
            for s in sentences:
                yield "sentence", s
        elif kind == "sepp":
            text = (path / "text.txt").read_text(encoding="utf-8")
            para = json.loads((path / "para.json").read_text())
            gold = sorted(json.loads((path / "gold.json").read_text()))
            starts = [0] + [p + 1 for p in para]
            for i, end in enumerate(para):
                dstart, dend = starts[i], end + 1
                yield "doc", text[dstart:dend].strip("\n")
                prev = dstart
                for g in gold:
                    if dstart < g <= dend:
                        yield "sentence", text[prev:g]
                        prev = g
        elif kind == "sentences":
            sentences = json.loads(path.read_text(encoding="utf-8"))
            for s in sentences:
                yield "sentence", s
            sibling = path.parent / "text.txt"
            if sibling.exists():
                yield "doc", sibling.read_text(encoding="utf-8")
        elif kind == "sateval":
            # data/sateval/evalsets/<lang>/<dataset>[-corrupted-asr-...].jsonl
            # (built by scripts/sateval/build_evalsets.py). Sentence-mode
            # files hold one JSON string per line; document-mode files
            # (short-sequences) hold one JSON array of sentences per line.
            # The file-level join of sentence-mode files is indexed as one
            # doc so a page reproducing a whole eval file is caught.
            lines = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            strs: list[str] = []
            for obj in lines:
                if isinstance(obj, list):
                    yield "doc", "\n".join(obj)
                    for s in obj:
                        yield "sentence", s
                else:
                    strs.append(obj)
                    yield "sentence", obj
            if strs:
                yield "doc", "\n".join(strs)
        else:
            raise ValueError(f"unknown source kind {kind}")

    def build(self, sources: dict, index_dir: Path | None = None,
              root: Path | None = None) -> dict:
        """Build index parts for every registered source.

        `sources` maps a name to {"kind", "globs", "lang", "lang_from",
        "lang_map"}: globs are relative to the sat-cascade root (or
        `root`, used by tests); "lang" is a fixed language code;
        "lang_from" is "parent_dir" (the matched path's parent directory
        name, e.g. the treebank or language directory) or "fixed";
        "lang_map" translates directory names to SaT codes (e.g.
        English-EWT -> en). Returns the index meta (also written to
        index_dir/index.json).
        """
        index_dir = Path(index_dir or self.index_dir)
        parts_dir = index_dir / "parts"
        parts_dir.mkdir(parents=True, exist_ok=True)
        root = Path(root) if root is not None else Path(
            __file__
        ).resolve().parents[2]
        meta: dict = {
            "ngram_n": self.NGRAM_N,
            "normalization": "NFKC, casefold, [\\W_]+ -> ' ' (marks kept), "
                             "U+02BC/U+02BB -> apostrophe, strip",
            "normalization_version": EVAL_NORM_VERSION,
            "hash": HASH_BACKEND,
            "gram_unit": "word13 (whitespace langs) / char13 ("
                         + ",".join(sorted(CHAR_GRAM_LANGS)) + ")",
            "char_gram_langs": sorted(CHAR_GRAM_LANGS),
            "totals_note": "totals count DISTINCT hashes; the same normalized "
                           "sentence in clean and corrupted variants counts once",
            "sources": {},
            "built_at": time.time(),
        }
        all_ngrams: list[np.ndarray] = []
        all_sents: list[np.ndarray] = []
        all_docs: list[np.ndarray] = []
        for name, spec in sources.items():
            files: list[Path] = []
            for pat in spec["globs"]:
                files.extend(sorted(root.glob(pat)))
            n_docs = n_sents = 0
            doc_h: list[int] = []
            sent_h: list[int] = []
            grams_h: list[int] = []
            for f in files:
                if spec.get("lang_from") == "parent_dir":
                    key = f.parent.name
                    lang = spec.get("lang_map", {}).get(key, key)
                else:
                    lang = spec.get("lang", "")
                for unit_kind, unit_text in self._collect_units(
                    spec["kind"], f, lang
                ):
                    if unit_kind == "doc" and lang in NO_WHITESPACE:
                        # R2 minor 3: check-side text has paragraph breaks
                        # REMOVED (sample_documents applies
                        # apply_newline_policy before measuring), but a
                        # build-side doc unit keeps its newlines, which
                        # normalize_eval_text turns into a space - so the
                        # exact-doc hash and every char 13-gram spanning
                        # the break could never match (measured 0/7,
                        # R2). The same policy on both sides closes it.
                        unit_text = apply_newline_policy(unit_text, lang)[0]
                    norm = normalize_eval_text(unit_text)
                    if not norm:
                        continue
                    for g in ngrams(norm, lang, self.NGRAM_N):
                        grams_h.append(hash64(g))
                    if unit_kind == "doc":
                        doc_h.append(hash64(norm))
                        n_docs += 1
                    else:
                        if _exact_sent_eligible(norm, lang):
                            sent_h.append(hash64(norm))
                        n_sents += 1
            part = {
                "kind": spec["kind"],
                "globs": spec["globs"],
                "files": [str(f.relative_to(root)) for f in files],
                "n_docs": n_docs,
                "n_sentences": n_sents,
                "n_ngrams": len(grams_h),
            }
            np.save(
                parts_dir / f"{name}.ngrams.npy",
                np.sort(np.asarray(grams_h, dtype=np.uint64)),
            )
            np.save(
                parts_dir / f"{name}.sent.npy",
                np.sort(np.asarray(sent_h, dtype=np.uint64)),
            )
            np.save(
                parts_dir / f"{name}.doc.npy",
                np.sort(np.asarray(doc_h, dtype=np.uint64)),
            )
            meta["sources"][name] = part
            all_ngrams.append(np.asarray(grams_h, dtype=np.uint64))
            all_sents.append(np.asarray(sent_h, dtype=np.uint64))
            all_docs.append(np.asarray(doc_h, dtype=np.uint64))
        self.ngram_hashes = _sorted_cat(all_ngrams)
        self.sentence_hashes = _sorted_cat(all_sents)
        self.doc_hashes = _sorted_cat(all_docs)
        meta["totals"] = {
            "n_docs": int(len(self.doc_hashes)),
            "n_sentences": int(len(self.sentence_hashes)),
            "n_ngrams": int(len(self.ngram_hashes)),
        }
        (index_dir / "index.json").write_text(
            json.dumps(meta, indent=1), encoding="utf-8"
        )
        self.meta = meta
        # merged cache: memmap-able arrays so every Snellius array task
        # loads the index in milliseconds instead of re-merging the parts
        self._write_merged()
        return meta

    # -- loading / querying -----------------------------------------------
    def _merged_paths(self) -> dict[str, Path]:
        return {
            kind: self.index_dir / f"merged.{kind}.npy"
            for kind in ("ngrams", "sent", "doc")
        }

    def _merged_fresh(self) -> bool:
        """True when the merged cache is newer than every part file."""
        parts = self.index_dir / "parts"
        part_mtimes = [p.stat().st_mtime for p in parts.glob("*.npy")]
        merged = self._merged_paths()
        return all(
            p.exists() and part_mtimes
            and p.stat().st_mtime >= max(part_mtimes)
            for p in merged.values()
        )

    def _write_merged(self) -> None:
        for kind, arr in (
            ("ngrams", self.ngram_hashes),
            ("sent", self.sentence_hashes),
            ("doc", self.doc_hashes),
        ):
            np.save(self.index_dir / f"merged.{kind}.npy", arr)

    def load(self) -> None:
        index_json = self.index_dir / "index.json"
        if not index_json.exists():
            raise FileNotFoundError(
                f"no decontamination index at {index_json}; run "
                "scripts/corpus/build_decontam_index.py"
            )
        self.meta = json.loads(index_json.read_text(encoding="utf-8"))
        built_version = self.meta.get("normalization_version")
        if built_version != EVAL_NORM_VERSION:
            # an index built under another rule version would silently
            # miss everything the newer normalization folds together
            # (Q22, R2 minors 3 and 5)
            raise ValueError(
                f"decontamination index at {self.index_dir} was built with "
                f"normalization_version={built_version!r}, the code uses "
                f"{EVAL_NORM_VERSION!r}; rebuild it with "
                "scripts/corpus/build_decontam_index.py"
            )
        built_with = self.meta.get("char_gram_langs")
        if built_with != sorted(CHAR_GRAM_LANGS):
            # an index built under another character-level language set
            # would silently miss those languages' 13-grams (D12)
            raise ValueError(
                f"decontamination index at {self.index_dir} was built with "
                f"char_gram_langs={built_with!r}, the code uses "
                f"{sorted(CHAR_GRAM_LANGS)!r}; rebuild it with "
                "scripts/corpus/build_decontam_index.py"
            )
        merged = self._merged_paths()
        if self._merged_fresh():
            # cache written by build()/load(): memmap, millisecond startup
            self.ngram_hashes = np.load(merged["ngrams"], mmap_mode="r")
            self.sentence_hashes = np.load(merged["sent"], mmap_mode="r")
            self.doc_hashes = np.load(merged["doc"], mmap_mode="r")
            return
        parts = self.index_dir / "parts"
        grams, sents, docs_ = [], [], []
        for name in self.meta["sources"]:
            grams.append(np.load(parts / f"{name}.ngrams.npy"))
            sents.append(np.load(parts / f"{name}.sent.npy"))
            docs_.append(np.load(parts / f"{name}.doc.npy"))
        self.ngram_hashes = _sorted_cat(grams)
        self.sentence_hashes = _sorted_cat(sents)
        self.doc_hashes = _sorted_cat(docs_)
        self._write_merged()  # next load() is a memmap away

    @staticmethod
    def _contains(arr: np.ndarray, values: np.ndarray) -> np.ndarray:
        if len(arr) == 0 or len(values) == 0:
            return np.zeros(len(values), dtype=bool)
        pos = np.minimum(np.searchsorted(arr, values), len(arr) - 1)
        return arr[pos] == values

    def measure(
        self, text: str, lang: str, check_sentences: bool = True
    ) -> dict:
        """Contamination report for one document.

        exact_doc: the normalized doc text equals a frozen eval doc.
        exact_sentence: a normalized candidate sentence of the doc (see
        candidate_sentences) equals a frozen eval sentence - this catches
        eval sentences shorter than 13 words that the n-gram rule cannot
        see. ngram: any 13-gram overlap. `contaminated` follows the plan:
        drop on exact doc, exact sentence or any 13-gram hit.
        """
        norm = normalize_eval_text(text)
        reason = None
        if self._contains(
            self.doc_hashes, np.asarray([hash64(norm)], dtype=np.uint64)
        )[0]:
            reason = "exact_doc"
        n_hits = 0
        max_run = 0
        grams = ngrams(norm, lang, self.NGRAM_N)
        if grams:
            gvals = np.asarray([hash64(g) for g in grams], dtype=np.uint64)
            hit = self._contains(self.ngram_hashes, gvals)
            n_hits = int(hit.sum())
            if lang in RUN_RULE_LANGS:
                # D20: a run of NGRAM_RUN_MIN consecutive hitting windows
                max_run = max_true_run(hit.tolist()) if n_hits else 0
                ngram_flag = max_run >= NGRAM_RUN_MIN
            else:
                ngram_flag = n_hits > 0
            if ngram_flag and reason is None:
                reason = "ngram13"
        n_sent_hits = 0
        if check_sentences and reason != "exact_doc":
            cands = np.asarray(
                [hash64(c) for c in candidate_sentences(text, lang)],
                dtype=np.uint64,
            )
            if len(cands):
                n_sent_hits = int(
                    self._contains(self.sentence_hashes, cands).sum()
                )
            if n_sent_hits and reason is None:
                reason = "exact_sentence"
        return {
            "exact_doc": reason == "exact_doc",
            "exact_sentence_hits": n_sent_hits,
            "ngram_hits": n_hits,
            "ngram_max_run": max_run,
            "ngram_total": len(grams),
            "reason": reason,
            "contaminated": reason is not None,
        }


def _sorted_cat(arrays: list[np.ndarray]) -> np.ndarray:
    """Sorted concatenation with duplicates removed: identical normalized
    sentences/grams (e.g. a corrupted eval variant that maps onto the
    clean sentence) collapse to one hash, which keeps the in-memory index
    and searchsorted cheap."""
    if not arrays:
        return np.array([], dtype=np.uint64)
    return np.unique(np.concatenate(arrays))


# --------------------------------------------------------------------------
# 6. Teacher-target storage (uint8 per character)
# --------------------------------------------------------------------------

TARGETS_QUANT = "uint8: round(255*p); dequantize p = u8/255"


class TargetStoreWriter:
    """Write per-character teacher probabilities for one text shard.

    Layout (next to data/<lang>.<src>/<prefix>-NNNNN.jsonl.zst):
      <shard>.targets/probs.u8     raw uint8 stream, one per character,
                                   concatenated in document order
      <shard>.targets/offsets.npy  uint64[n_docs+1] start offsets
      <shard>.targets/ids.json     document ids in shard order
      <shard>.targets/meta.json    checksums, quantization, teacher info
    """

    def __init__(self, targets_dir: Path, teacher: str, shard_meta: dict):
        self.dir = Path(targets_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.teacher = teacher
        self.shard_meta = shard_meta
        self._probs = open(self.dir / "probs.u8", "wb")
        self._offsets = [0]
        self._ids: list[str] = []
        self._n_chars = 0

    def add(self, doc_id: str, probs) -> None:
        arr = np.asarray(probs)
        if arr.dtype.kind == "f":
            # float input = probabilities in [0, 1]: quantize; never cast
            # (a C cast truncates, so 0.999 would silently become 0)
            arr = np.clip(
                np.round(arr.astype(np.float64) * 255.0), 0, 255
            ).astype(np.uint8)
        else:
            arr = arr.astype(np.uint8).reshape(-1)
        arr = arr.reshape(-1)
        if arr.size:
            self._probs.write(memoryview(arr).cast("B"))
        self._offsets.append(self._offsets[-1] + arr.size)
        self._ids.append(str(doc_id))
        self._n_chars += arr.size

    def close(self, extra_meta: dict | None = None) -> dict:
        self._probs.close()
        offsets = np.asarray(self._offsets, dtype=np.uint64)
        np.save(self.dir / "offsets.npy", offsets)
        (self.dir / "ids.json").write_text(
            json.dumps(self._ids), encoding="utf-8"
        )
        h = hash64((self.dir / "probs.u8").read_bytes())
        meta = {
            "teacher": self.teacher,
            "quantization": TARGETS_QUANT,
            "n_docs": len(self._ids),
            "n_chars": int(self._n_chars),
            "probs_bytes": int(self._n_chars),
            "offsets_bytes": int(offsets.nbytes),
            "probs_checksum": f"{HASH_BACKEND}:{h:016x}",
            "shard": self.shard_meta.get("shard"),
            "shard_n_docs": self.shard_meta.get("n_docs"),
            "shard_n_chars": self.shard_meta.get("n_chars"),
            "created_at": time.time(),
        }
        if extra_meta:
            meta.update(extra_meta)
        (self.dir / "meta.json").write_text(
            json.dumps(meta, indent=1), encoding="utf-8"
        )
        return meta


class TargetShard:
    """Random-access reader for one teacher-target shard.

    probs(i) returns the uint8 array for document i without reading the
    rest of the shard; probs_float(i) dequantizes to [0, 1] float32.
    """

    def __init__(self, targets_dir: Path):
        self.dir = Path(targets_dir)
        self.meta = json.loads((self.dir / "meta.json").read_text())
        self.offsets = np.load(self.dir / "offsets.npy")
        self.ids = json.loads((self.dir / "ids.json").read_text())
        self._id_to_idx = {d: i for i, d in enumerate(self.ids)}
        self._fh = open(self.dir / "probs.u8", "rb")

    def __len__(self) -> int:
        return len(self.ids)

    def doc_index(self, doc_id: str) -> int:
        return self._id_to_idx[str(doc_id)]

    def probs(self, i: int) -> np.ndarray:
        start, end = int(self.offsets[i]), int(self.offsets[i + 1])
        self._fh.seek(start)
        return np.frombuffer(self._fh.read(end - start), dtype=np.uint8)

    def probs_float(self, i: int) -> np.ndarray:
        return self.probs(i).astype(np.float32) / np.float32(255.0)

    def iter_docs(self):
        for i in range(len(self.ids)):
            yield self.ids[i], self.probs(i)

    def verify(self) -> bool:
        h = hash64((self.dir / "probs.u8").read_bytes())
        backend, value = self.meta["probs_checksum"].split(":", 1)
        return backend == HASH_BACKEND and f"{h:016x}" == value

    def close(self) -> None:
        self._fh.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def estimate_target_disk(n_chars: int, n_docs: int) -> dict:
    """Disk estimate for the teacher-target store of `n_chars` characters
    across `n_docs` documents (probs.u8 + offsets.npy + ids.json)."""
    return {
        "probs_bytes": n_chars,                  # uint8 per character
        "offsets_bytes": (n_docs + 1) * 8,       # uint64 per doc boundary
        "ids_bytes": n_docs * 24,                # ~24 B per source id
        "total_bytes": n_chars + (n_docs + 1) * 8 + n_docs * 24,
    }
