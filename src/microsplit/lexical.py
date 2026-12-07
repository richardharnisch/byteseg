"""Local lexical baselines for sentence-boundary detection (v219 study).

Two baseline families over the study's candidate positions
(``microsplit.triggers.candidate_positions`` minus paragraph ends):

1. One-feature lookups (advisor probe): score a candidate by a single
   local feature value (last 1/2/3 chars of the previous word, the whole
   previous word, or the next word). Score of value ``f`` is
   ``(pos[f] + prior) / (tot[f] + 1)`` with the train-split positive rate
   as prior; unseen values score exactly the prior.

2. Hashed logistic regression ("lex-LR"): prefix-tagged word-local
   features hashed with sklearn HashingVectorizer (2**22 buckets,
   alternate_sign=False) and a natural-class-ratio LogisticRegression.
   Feature sides are separable ("left" / "right") for the ablation.

Operational definitions (candidate offset ``p`` = boundary sits right
before ``text[p]``; ``p`` is always >= 1, and for every candidate emitted
by ``triggers.candidate_positions`` the char at ``p-1`` is non-whitespace):

- previous word: the characters from the last whitespace before the
  candidate up to (not including) the candidate, i.e. ``text[qs:p]``
  where ``qs`` starts the maximal non-whitespace run containing char
  ``p-1``. For a candidate after punctuation this INCLUDES the
  punctuation glued to the word: in ``world." Next`` the candidate at
  ``"`` has previous word ``word.`` (stop before the quote; the quote is
  the candidate's own position), and the candidate at the space after
  ``"`` has previous word ``world."`` (the full non-whitespace run up to
  the whitespace run that starts at the candidate).
- next word: skip the whitespace run starting at ``p`` (empty when
  ``text[p]`` is not whitespace), then take the maximal non-whitespace
  run starting there; ``""`` when the text ends inside the skipped run.
  For the candidate at ``"`` above the next word is ``"`` (the run up to
  the next whitespace), for the candidate at the space it is ``Next``.
- w-2 / w+2: the whole non-whitespace run immediately before the
  previous word's run / immediately after the next word's run
  (``""`` at text edges). For glued candidates (whitespace run of
  length 0 at the candidate) the next word is a suffix of the previous
  word's run, so w+2 is that run's NEXT run.
- char after: ``text[p]`` (``""`` for ``p == len(text)``), i.e. the first
  character after the candidate position. In the para layout of the
  punctuation-free variants this is always the single inter-word space.

Degenerate inputs (``p == 0`` or whitespace at ``p-1``, which arise only
outside the real candidate set, e.g. hand-built calls or unit tests):
previous word and w-2 are ``""``; the next words keep their definition.

All functions are pure Python + unicodedata; none of them touches the
filesystem.
"""

from __future__ import annotations

import re
import unicodedata
from bisect import bisect_right

ONE_FEATURES = ("suf1", "suf2", "suf3", "word", "next")
#: left side features of lex-LR: prev-word suffixes 1-4, prev word, prev
#: word's last char class, word bigram left (w-2, w-1).
LEX_LR_LEFT = ("suf1", "suf2", "suf3", "suf4", "prev", "prevclass", "bigl")
#: right side features: next word, next-word prefixes 1-3, next word's
#: first char class and case pattern, word bigram right (w+1, w+2), and
#: the character immediately after the candidate.
LEX_LR_RIGHT = ("next", "npre1", "npre2", "npre3", "nextclass", "nextcase",
                "bigr", "after")

_RUN_RE = re.compile(r"\S+")


def char_class(ch: str) -> str:
    """Coarse Unicode class of one char: L / N / P / O, or NONE if empty."""
    if not ch:
        return "NONE"
    cat = unicodedata.category(ch)
    if cat.startswith("L"):
        return "L"
    if cat.startswith("N"):
        return "N"
    if cat.startswith("P"):
        return "P"
    return "O"


def case_pattern(word: str) -> str:
    """Case shape of a word (used for the next word).

    ONE OF: EMPTY (empty string), NONCASED (no cased letters at all,
    e.g. Korean or Hindi), Cap (upper first, rest non-upper), ALLCAPS
    (upper letters present, all of them upper), lower (cased, no upper),
    MIXED (upper somewhere but not Cap/ALLCAPS).
    """
    if not word:
        return "EMPTY"
    if not any(c.isupper() or c.islower() for c in word):
        return "NONCASED"
    first = word[0].isupper()
    rest_upper = [c.isupper() for c in word[1:]]
    if first and not any(rest_upper):
        return "Cap"
    if all([first] + rest_upper):
        return "ALLCAPS"
    if not any([first] + rest_upper):
        return "lower"
    return "MIXED"


class LocalWords:
    """Word-run index for one text; answers local queries per candidate.

    ``words_at(p)`` returns a
    ``(prev, w2, nxt, w1b, after)`` named tuple with the operational
    definitions from the module docstring.
    """

    __slots__ = ("text", "n", "runs", "_starts")

    def __init__(self, text: str):
        self.text = text
        self.n = len(text)
        self.runs = [(m.start(), m.end()) for m in _RUN_RE.finditer(text)]
        self._starts = [s for s, _ in self.runs]

    def _run_text(self, i: int) -> str:
        if i < 0 or i >= len(self.runs):
            return ""
        s, e = self.runs[i]
        return self.text[s:e]

    def words_at(self, p: int):
        """(prev, w2, nxt, w1b, after) at candidate offset p.

        prev = previous word (chars from last whitespace before p to p)
        w2   = the non-ws run before prev's run ("" if none)
        nxt  = next word (chars of the ws run that follows, skipped)
        w1b  = the non-ws run after nxt's run ("" if none) - this is w+2
        after= text[p] ("" when p == len(text))
        """
        text, n = self.text, self.n
        prev, w2, nxt, w1b = "", "", "", ""
        after = text[p] if 0 <= p < n else ""
        if 1 <= p <= n and (p == n or not text[p - 1].isspace()):
            i = bisect_right(self._starts, p - 1) - 1
            s, e = self.runs[i]
            prev = text[s:p]  # s <= p-1 < e  ->  len >= 1
            w2 = self._run_text(i - 1)
            if p < n and not text[p].isspace():
                # glued case: the ws run at p has length 0, prev and nxt
                # are two halves of the same non-ws run
                nxt = text[p:e]
                w1b = self._run_text(i + 1)
            else:
                nxt = self._run_text(i + 1)
                w1b = self._run_text(i + 2)
        elif p < n:
            # degenerate: p == 0 or whitespace at p-1; fall back to the
            # first non-ws run at or after p for the next-word side
            j = bisect_right(self._starts, p) - 1
            if j >= 0 and self.runs[j][0] >= p:
                nxt = self._run_text(j)
                w1b = self._run_text(j + 1)
            else:
                j2 = bisect_right(self._starts, p)
                if j2 < len(self.runs):
                    nxt = self._run_text(j2)
                    w1b = self._run_text(j2 + 1)
        return prev, w2, nxt, w1b, after

    def one_feature_values(self, p: int) -> dict:
        """The five one-feature values at candidate offset p."""
        prev, _, nxt, _, _ = self.words_at(p)
        return one_feature_values_from(prev, nxt)

    def lex_lr_tokens(self, p: int, side: str = "both") -> list[str]:
        """Prefix-tagged lex-LR feature tokens at candidate offset p.

        side: "left", "right" or "both". Missing context words are the
        empty string, so the bigram tokens carry start/end markers
        ("bigl=|foo", "bigr=bar|") that hash to their own buckets.
        """
        return lex_lr_tokens_from(self.words_at(p), side)


def one_feature_values_from(prev: str, nxt: str) -> dict:
    return {
        "suf1": prev[-1:] if prev else "",
        "suf2": prev[-2:] if prev else "",
        "suf3": prev[-3:] if prev else "",
        "word": prev,
        "next": nxt,
    }


def lex_lr_tokens_from(words, side: str = "both") -> list[str]:
    """lex-LR tokens from a (prev, w2, nxt, w1b, after) tuple."""
    prev, w2, nxt, w1b, after = words
    out: list[str] = []
    if side in ("left", "both"):
        out += [
            "suf1=" + (prev[-1:] if prev else ""),
            "suf2=" + (prev[-2:] if prev else ""),
            "suf3=" + (prev[-3:] if prev else ""),
            "suf4=" + (prev[-4:] if prev else ""),
            "prev=" + prev,
            "prevclass=" + char_class(prev[-1] if prev else ""),
            "bigl=" + w2 + "|" + prev,
        ]
    if side in ("right", "both"):
        out += [
            "next=" + nxt,
            "npre1=" + nxt[:1],
            "npre2=" + nxt[:2],
            "npre3=" + nxt[:3],
            "nextclass=" + char_class(nxt[:1]),
            "nextcase=" + case_pattern(nxt),
            "bigr=" + nxt + "|" + w1b,
            "after=" + after,
        ]
    return out


class OneFeatureLookup:
    """Add-one-smoothed lookup model for one local feature.

    score(value) = (pos[value] + prior) / (tot[value] + 1) with the train
    positive rate as prior; unseen values score exactly the prior.
    """

    def __init__(self, pos: dict = None, tot: dict = None, prior: float = 0.0):
        self.pos = pos or {}
        self.tot = tot or {}
        self.prior = prior

    def fit_update(self, values, labels) -> None:
        for v, y in zip(values, labels):
            self.tot[v] = self.tot.get(v, 0) + 1
            if y:
                self.pos[v] = self.pos.get(v, 0) + 1
        # prior is set by the caller from the final train counts

    def score(self, value):
        p = self.pos.get(value, 0)
        t = self.tot.get(value, 0)
        return (p + self.prior) / (t + 1)

    def to_dict(self) -> dict:
        return {"pos": self.pos, "tot": self.tot, "prior": self.prior}

    @classmethod
    def from_dict(cls, d: dict) -> "OneFeatureLookup":
        return cls(d["pos"], d["tot"], d["prior"])
