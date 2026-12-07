"""UDPipe 1 adapter (ufal.udpipe Python binding, local inference only).

Package: ufal.udpipe 1.4.0.1 (main venv; wheel, no build).
Models: UDPipe 1.2 'UD 2.5' releases (LINDAT/CLARIAH handle 11234/1-3131,
udpipe-ud-2.5-191206; CC BY-NC-SA), downloaded per treebank into
results/baselines/udpipe_models/ by scripts/baselines/download_udpipe_models.py.

Model selection: where the UD 2.5 bundle ships a model for the SAME treebank
under test, that model is used (trained solely on that treebank's UD 2.5
train split => direct train-split overlap, like fitted Punkt). PUD treebanks
have no UDPipe model, so the language's principal model is borrowed
(en->ewt, ru->syntagrus, es->ancora - recorded per set by INFO).

Native offsets: model.newTokenizer(Model.TOKENIZER_RANGES); word.getTokenRangeStart/End
are CHARACTER offsets into the original text (verified empirically: 2-byte
chars span 1 range unit), so the sentence-end offset = last word's
getTokenRangeEnd().
"""
from __future__ import annotations

import common

NAME = "udpipe"

# treebank -> udpipe model short name (UD 2.5 bundle file names use these)
TREEBANK_MODEL = {
    "English-EWT": "english-ewt",
    "English-GUM": "english-gum",
    "English-PUD": "english-ewt",        # no PUD models in the bundle: borrow EWT
    "French-GSD": "french-gsd",
    "German-GSD": "german-gsd",
    "Italian-ISDT": "italian-isdt",
    "Polish-PDB": "polish-pdb",
    "Russian-PUD": "russian-syntagrus",  # borrow SynTagRus for ru-PUD
    "Russian-SynTagRus": "russian-syntagrus",
    "Russian-Taiga": "russian-taiga",
    "Spanish-AnCora": "spanish-ancora",
    "Spanish-GSD": "spanish-gsd",
    "Spanish-PUD": "spanish-ancora",    # borrow AnCora for es-PUD
    "Turkish-IMST": "turkish-imst",
}
INFO: dict[str, str] = {}


def variants() -> list[str]:
    return ["tokenize"]


def supports(variant: str, lang: str, treebank: str) -> bool:
    return treebank in TREEBANK_MODEL


_cache = {}


def load(variant: str, lang: str, treebank: str):
    from ufal import udpipe as ud

    short = TREEBANK_MODEL[treebank]
    fname = short + "-ud-2.5-191206.udpipe"
    fpath = common.OUT / "udpipe_models" / fname
    if not fpath.exists():
        raise FileNotFoundError(f"model file missing: {fpath}")
    INFO[f"model_{treebank}"] = fname

    if short not in _cache:
        model = ud.Model.load(str(fpath))
        if model is None:
            raise RuntimeError(f"cannot load {fpath}")
        _cache[short] = model
    model = _cache[short]

    def segment(text: str) -> set[int]:
        tok = model.newTokenizer(ud.Model.TOKENIZER_RANGES)
        if tok is None:
            raise RuntimeError("no tokenizer for model")
        tok.setText(text)
        s = ud.Sentence()
        offs = set()
        while tok.nextSentence(s):
            words = list(s.words[1:])
            if words:
                offs.add(words[-1].getTokenRangeEnd())
        return {common.snap_end(text, o) for o in offs}

    return segment
