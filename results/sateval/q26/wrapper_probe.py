#!/usr/bin/env python3
"""Q26: which Moses wrapper could the authors have run, and what does each do to hi/ko/ru?

Compares, on invented hi/ko/ru sentences and on the 10 benchmark languages:
  - char        our port of the fallback (remove every char in punctuation.txt, lower)
  - perl-moses  PyPI mosestokenizer 1.2.1 (Perl tokenizer-v1.1.perl, -q -l lang -b -a), WITH HTML escaping
  - perl-ne     same, -no-escape  (this is what our `mosesne` evalsets were built with)
  - sacre       sacremoses 0.1.0 MosesTokenizer/MosesDetokenizer, escape=False, unescape=False
  - sacre-esc   sacremoses 0.1.0 with defaults (escape=True, unescape=True)

Writes results/sateval/q26/wrapper_behaviour.json.
"""
import json
import os
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
SACRE = "/tmp/q26_src/sacremoses-0.1.0"
sys.path.insert(0, SACRE)
sys.path.insert(0, os.path.join(REPO, "scripts", "sateval"))

import importlib.util  # noqa: E402
spec = importlib.util.spec_from_file_location(
    "build_evalsets", os.path.join(REPO, "scripts", "sateval", "build_evalsets.py"))
be = importlib.util.module_from_spec(spec)
spec.loader.exec_module(be)
preprocess_sentence = be.preprocess_sentence
corrupt_asr_char = be.corrupt_asr_char
PUNCT_CHARS = be.PUNCT_CHARS

from mosestokenizer import MosesTokenizer, MosesDetokenizer  # noqa: E402
from sacremoses.tokenize import MosesTokenizer as SacreTokenizer  # noqa: E402
from sacremoses.tokenize import MosesDetokenizer as SacreDetokenizer  # noqa: E402

SENTENCES = {
    "hi": [
        "राम ने कहा कि वह घर जाएगा।",
        "इसके अतिरिक्त, \u201cक्षेत्रीय विकास\u201d की योजना बनी।",
        "वह आया-गया रहता है॥",
        "उसने 3.5 किलो चावल खरीदा।",
    ],
    "ko": [
        "그는 집에 갔다.",
        "너는 어디를 가니?",
        "\u201c한국어\u201d와 영어를 배운다.",
        "그렇게 말했다\u2014그리고 떠났다.",
        "2006년에 이러한 일들이 일어났다.",
    ],
    "ru": [
        "Он сказал: «Привет, мир!»",
        "Москва—Питер — это далеко.",
        "Что-то не так…",
        "Женщины-министры приехали в 3.5 часа.",
    ],
}

LANGS = ["en", "de", "fr", "es", "ru", "pl", "it", "tr", "hi", "ko"]


def perl_corrupt(sentences, lang, no_escape):
    out = []
    with MosesTokenizer(lang, no_escape=no_escape) as tok, MosesDetokenizer(lang) as detok:
        for s in sentences:
            toks = tok(s)
            kept = [t for t in toks if t not in PUNCT_CHARS]
            out.append((toks, kept, preprocess_sentence(detok(kept).lower())))
    return out


def sacre_corrupt(sentences, lang, escape):
    out = []
    tok = SacreTokenizer(lang=lang)
    detok = SacreDetokenizer(lang=lang)
    for s in sentences:
        toks = tok.tokenize(s, escape=escape)
        kept = [t for t in toks if t not in PUNCT_CHARS]
        detoked = detok.tokenize(kept, return_str=True, unescape=escape)
        out.append((toks, kept, preprocess_sentence(detoked.lower())))
    return out


def main():
    result = {"construction": {}, "languages": {}}

    for lang in LANGS:
        row = {}
        try:
            t = MosesTokenizer(lang)
            row["perl_1.2.1_constructs"] = True
            row["perl_1.2.1_has_tokenize_method"] = hasattr(t, "tokenize")
            t.close()
        except Exception as e:
            row["perl_1.2.1_constructs"] = f"RAISES {type(e).__name__}: {e}"
            row["perl_1.2.1_has_tokenize_method"] = False
        try:
            t = SacreTokenizer(lang=lang)
            row["sacremoses_0.1.0_constructs"] = True
            row["sacremoses_0.1.0_has_tokenize_method"] = hasattr(t, "tokenize")
        except Exception as e:
            row["sacremoses_0.1.0_constructs"] = f"RAISES {type(e).__name__}: {e}"
            row["sacremoses_0.1.0_has_tokenize_method"] = False
        result["construction"][lang] = row

    for lang, sents in SENTENCES.items():
        variants = {
            "clean": sents,
            "char": corrupt_asr_char(sents, lang),
            "perl_moses": [c for _, _, c in perl_corrupt(sents, lang, no_escape=False)],
            "perl_mosesne": [c for _, _, c in perl_corrupt(sents, lang, no_escape=True)],
            "sacre_ne": [c for _, _, c in sacre_corrupt(sents, lang, escape=False)],
            "sacre_esc": [c for _, _, c in sacre_corrupt(sents, lang, escape=True)],
        }
        tokens_ne = {
            "perl": [[a, b] for a, b, _ in perl_corrupt(sents, lang, no_escape=True)],
            "sacre": [[a, b] for a, b, _ in sacre_corrupt(sents, lang, escape=False)],
        }
        result["languages"][lang] = {"sentences": sents, "variants": variants, "tokens_ne": tokens_ne}

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wrapper_behaviour.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print("wrote", out)


if __name__ == "__main__":
    main()
