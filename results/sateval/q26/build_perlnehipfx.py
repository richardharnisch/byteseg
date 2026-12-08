#!/usr/bin/env python3
"""Q26: build the `perlnehipfx` variant - the Perl Moses pipeline (as our
`mosesne` build) but with a Hindi nonbreaking-prefixes file added to the
tokenizer's prefix directory, as the authors' private mosestokenizer fork may
have had (the paper: "the commonly used Moses tokenizer for languages where it
is available"; their April-2024 corrupt_asr falls back per language).

This isolates the mechanism: protected tokens ('ए.' initials, decimals) keep
their '.' in the corrupted text, which sacremoses-based corruption showed moves
sat-3l's hi F1 strongly toward the released values.

The Perl scripts are copied into data/sateval/q26_variants/perlmods/ together
with the bundled nonbreaking_prefixes; sacremoses 0.1.0's nonbreaking_prefix.hi
is added. Output: <lang>/<ds>-corrupted-asr-perlnehipfx.jsonl.
"""
import json
import os
import shutil
import subprocess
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

EVALSETS = os.path.join(REPO, "data", "sateval", "evalsets")
OUT_ROOT = os.path.join(REPO, "data", "sateval", "q26_variants")
PERLDIR = os.path.join(OUT_ROOT, "perlmods")
MT = "/home/richard/sat-cascade/.venv/lib/python3.12/site-packages/mosestokenizer"
SACRE_HI = "/tmp/q26_src/sacremoses-0.1.0/sacremoses/data/nonbreaking_prefixes/nonbreaking_prefix.hi"


def setup_perl():
    if os.path.exists(os.path.join(PERLDIR, "nonbreaking_prefixes", "nonbreaking_prefix.hi")):
        return
    os.makedirs(os.path.join(PERLDIR, "nonbreaking_prefixes"), exist_ok=True)
    for f in ["tokenizer-v1.1.perl", "detokenizer.perl"]:
        shutil.copy2(os.path.join(MT, f), os.path.join(PERLDIR, f))
    src = os.path.join(MT, "nonbreaking_prefixes")
    for f in os.listdir(src):
        shutil.copy2(os.path.join(src, f), os.path.join(PERLDIR, "nonbreaking_prefixes", f))
    shutil.copy2(SACRE_HI, os.path.join(PERLDIR, "nonbreaking_prefixes", "nonbreaking_prefix.hi"))


class PerlMoses:
    def __init__(self, lang):
        self.lang = lang
        self.tok = subprocess.Popen(
            ["perl", os.path.join(PERLDIR, "tokenizer-v1.1.perl"), "-q", "-b", "-a", "-no-escape", "-l", lang],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, encoding="utf-8", bufsize=1)
        self.detok = subprocess.Popen(
            ["perl", os.path.join(PERLDIR, "detokenizer.perl"), "-q", "-b", "-l", lang],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, encoding="utf-8", bufsize=1)

    def tokenize(self, sentence):
        self.tok.stdin.write(sentence + "\n")
        self.tok.stdin.flush()
        return self.tok.stdout.readline().rstrip("\n").split()

    def detokenize(self, tokens):
        self.detok.stdin.write(" ".join(tokens) + "\n")
        self.detok.stdin.flush()
        return self.detok.stdout.readline().rstrip("\n")

    def close(self):
        for p in (self.tok, self.detok):
            p.stdin.close()
            p.wait()


def perl_corrupt(sentences, lang):
    pm = PerlMoses(lang)
    out = []
    for s in sentences:
        toks = pm.tokenize(s)
        kept = [t for t in toks if t not in PUNCT_CHARS]
        out.append(preprocess_sentence(pm.detokenize(kept).lower()))
    pm.close()
    return out


def load(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main():
    setup_perl()
    for lang in ("hi", "ko", "ru"):
        for ds in ("ud", "opus100", "ersatz"):
            clean = load(os.path.join(EVALSETS, lang, f"{ds}.jsonl"))
            if clean is None:
                continue
            corrupted = perl_corrupt(clean, lang)
            outdir = os.path.join(OUT_ROOT, lang)
            os.makedirs(outdir, exist_ok=True)
            outpath = os.path.join(outdir, f"{ds}-corrupted-asr-perlnehipfx.jsonl")
            with open(outpath, "w", encoding="utf-8") as f:
                for s in corrupted:
                    f.write(json.dumps(s, ensure_ascii=False) + "\n")
            ndot = sum(s.count(".") for s in corrupted)
            print(f"{lang}|{ds}|perlnehipfx: {len(corrupted)} sents, {ndot} periods, ex: {corrupted[0][:70]!r}")


if __name__ == "__main__":
    main()
