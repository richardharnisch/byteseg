#!/usr/bin/env python3
"""Q26: build experimental corruption variants for hi/ko/ru cells.

Variants (all sentence-level, exact authors' pipeline shape:
tokenize -> drop tokens in punctuation.txt -> detokenize -> lower -> preprocess_sentence):

  sacre    sacremoses 0.1.0 (from the PyPI sdist, sha256 recorded in the report),
           MosesTokenizer(lang).tokenize(s, escape=False),
           MosesDetokenizer(lang).tokenize(kept, return_str=True, unescape=False).
           Keeps Devanagari conjuncts intact (VIRAMAS+NUKTAS in IsAlnum) and
           KEEPS Korean inter-word spaces (detokenizer skips the CJK left-shift
           for lang == 'ko').

  sacrneo  same as sacre but with the aggressive dash splits on
           (sacremoses tokenize(aggressive_dash_splits=True)) -> 'x @-@ y' tokens
           survive (not single punct chars) and detok rejoins them to '-'; probes
           whether the authors' wrapper used Perl-like -a behaviour.

  mosesne-nohyph  our Perl mosesne pipeline followed by ALSO removing '-' characters
           (i.e. the char treatment of hyphens on top of mosesne) - probes whether
           the ru residual gap is the intra-word hyphens that mosesne keeps.

Reads the CLEAN cells from data/sateval/evalsets/<lang>/<ds>.jsonl (never modifies
them), writes data/sateval/q26_variants/<lang>/<ds>-corrupted-asr-<variant>.jsonl,
plus a per-cell diff summary to results/sateval/q26/variant_text_stats.json.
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
PUNCT_CHARS = be.PUNCT_CHARS

from sacremoses.tokenize import MosesTokenizer as SacreTokenizer  # noqa: E402
from sacremoses.tokenize import MosesDetokenizer as SacreDetokenizer  # noqa: E402

EVALSETS = os.path.join(REPO, "data", "sateval", "evalsets")
OUT_ROOT = os.path.join(REPO, "data", "sateval", "q26_variants")

CELLS = [(lang, ds) for lang in ("hi", "ko", "ru")
         for ds in ("ud", "opus100", "ersatz")]


def load(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def sacre_corrupt(sentences, lang, aggressive=False):
    tok = SacreTokenizer(lang=lang)
    detok = SacreDetokenizer(lang=lang)
    out = []
    for s in sentences:
        toks = tok.tokenize(s, escape=False, aggressive_dash_splits=aggressive)
        kept = [t for t in toks if t not in PUNCT_CHARS]
        detoked = detok.tokenize(kept, return_str=True, unescape=False)
        out.append(preprocess_sentence(detoked.lower()))
    return out


def mosesne_nohyph(sentences, lang):
    out = be.corrupt_asr_moses(sentences, lang, no_escape=True)
    return [preprocess_sentence(s.replace("-", "")) for s in out]


VARIANTS = {
    "sacre": lambda s, lang: sacre_corrupt(s, lang, aggressive=False),
    "sacrneo": lambda s, lang: sacre_corrupt(s, lang, aggressive=True),
    "mosesne-nohyph": mosesne_nohyph,
}


def main():
    stats = {}
    for lang, ds in CELLS:
        clean = load(os.path.join(EVALSETS, lang, f"{ds}.jsonl"))
        if clean is None:
            continue
        refs = {
            "char": load(os.path.join(EVALSETS, lang, f"{ds}-corrupted-asr-char.jsonl")),
            "mosesne": load(os.path.join(EVALSETS, lang, f"{ds}-corrupted-asr-mosesne.jsonl")),
        }
        stats[f"{lang}|{ds}"] = {"n_sentences": len(clean)}
        for vname, fn in VARIANTS.items():
            corrupted = fn(clean, lang)
            outdir = os.path.join(OUT_ROOT, lang)
            os.makedirs(outdir, exist_ok=True)
            outpath = os.path.join(outdir, f"{ds}-corrupted-asr-{vname}.jsonl")
            with open(outpath, "w", encoding="utf-8") as f:
                for s in corrupted:
                    f.write(json.dumps(s, ensure_ascii=False) + "\n")
            row = {"path": os.path.relpath(outpath, REPO)}
            for refname, ref in refs.items():
                same = sum(1 for a, b in zip(ref, corrupted) if a == b)
                row[f"identical_to_{refname}"] = f"{same}/{len(corrupted)}"
            stats[f"{lang}|{ds}"][vname] = row

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "variant_text_stats.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
