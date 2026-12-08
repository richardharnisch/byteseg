#!/usr/bin/env python3
"""Q26: build extreme degradation variants for hi (and ko) cells, to bracket
what text forms could plausibly underlie the released corrupted numbers.

  joined    our Perl-mosesne pipeline, but tokens joined with "" instead of
             detokenized (spaceless Devanagari/Hangul) - what a broken or
             CJK-joining detokenizer would produce.

  splitall  every character separated by a space (preprocess_sentence at the
             end), simulating a tokenizer whose alnum class covers no script
             characters (byte/ASCII-mode Moses), then detokenized by plain
             space join.

Both are sentence-level, from the CLEAN cells, into q26_variants.
"""
import json
import os
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "scripts", "sateval"))

import importlib.util  # noqa: E402
spec = importlib.util.spec_from_file_location(
    "build_evalsets", os.path.join(REPO, "scripts", "sateval", "build_evalsets.py"))
be = importlib.util.module_from_spec(spec)
spec.loader.exec_module(be)
preprocess_sentence = be.preprocess_sentence
PUNCT_CHARS = be.PUNCT_CHARS

from mosestokenizer import MosesTokenizer  # noqa: E402

EVALSETS = os.path.join(REPO, "data", "sateval", "evalsets")
OUT_ROOT = os.path.join(REPO, "data", "sateval", "q26_variants")


def load(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def joined(sentences, lang):
    out = []
    with MosesTokenizer(lang, no_escape=True) as tok:
        for s in sentences:
            toks = tok(s)
            kept = [t for t in toks if t not in PUNCT_CHARS]
            out.append(preprocess_sentence("".join(kept).lower()))
    return out


def splitall(sentences, lang):
    out = []
    for s in sentences:
        s2 = "".join(c for c in s if c not in PUNCT_CHARS).lower()
        out.append(preprocess_sentence(" ".join(s2)))
    return out


VARIANTS = {"joined": joined, "splitall": splitall}


def main():
    for lang in ("hi", "ko", "ru"):
        for ds in ("ud", "opus100", "ersatz"):
            clean = load(os.path.join(EVALSETS, lang, f"{ds}.jsonl"))
            if clean is None:
                continue
            for vname, fn in VARIANTS.items():
                corrupted = fn(clean, lang)
                outdir = os.path.join(OUT_ROOT, lang)
                os.makedirs(outdir, exist_ok=True)
                outpath = os.path.join(outdir, f"{ds}-corrupted-asr-{vname}.jsonl")
                with open(outpath, "w", encoding="utf-8") as f:
                    for s in corrupted:
                        f.write(json.dumps(s, ensure_ascii=False) + "\n")
                nsp = sum(s.count(" ") for s in corrupted)
                print(f"{lang}|{ds}|{vname}: {len(corrupted)} sents, {nsp} spaces, ex: {corrupted[0][:80]!r}")


if __name__ == "__main__":
    main()
