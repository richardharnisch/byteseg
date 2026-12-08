"""Candidate extraction for Microsplit.

Candidate positions are char offsets `p` such that the boundary may sit right
before text[p]:
1. After a terminal punctuation character (. ! ? … 。 ؟ ; : …).
2. At the start of every whitespace run between two non-whitespace chars
   (every word gap). Unpunctuated sentence ends land exactly here.
3. Between two adjacent characters of a script that is written without
   spaces (Han, Hiragana, Katakana, Thai, Lao, Khmer, Myanmar, Tibetan;
   :data:`NOSPACE_SCRIPT_RANGES`). Without this rule unpunctuated zh/ja/
   th/km/my text has NO candidate at all, so noisy recall is zero by
   construction (STATUS.md, the open item found while reviewing Q23):
   every interior position of a run of such characters becomes a
   candidate and the classifier does the disambiguation.

Paragraph ends (before blank lines) are hard boundaries, never modeled.
Empirically the punctuation+whitespace candidate set covers 99.99% of gold
sentence ends on our (space-separated) UD benchmark; rule 3 extends the
guarantee to the no-space scripts. The classifier does the disambiguation;
the candidate set only bounds recall.
"""

from __future__ import annotations

import re

TERMINALS = ".!?…。！؟؛،।։՜።۔;:"
_TERMINALS_RE = re.compile("[" + re.escape(TERMINALS) + "]")
_WS_RUN = re.compile(r"\s+")

# Scripts that are written without inter-word spaces (Unicode script
# properties). The table holds the exact inclusive codepoint ranges of each
# script's ASSIGNED characters, generated once from the `regex` module's
# Unicode script properties (regex 2026.11.19, Unicode 16.0): for every
# script the ranges of maximal runs of codepoints matching \\p{Script=<name>}
# over all assigned codepoints. tests/test_triggers.py cross-checks the
# table against the same properties, so a Unicode update that changes a
# script's membership fails the test rather than silently changing
# candidates. Small by construction: 71 ranges over 8 scripts.
NOSPACE_SCRIPT_RANGES: dict[str, tuple[tuple[int, int], ...]] = {
    "Han": (
        (0x2E80, 0x2E99), (0x2E9B, 0x2EF3), (0x2F00, 0x2FD5), (0x3005, 0x3005), (0x3007, 0x3007), (0x3021, 0x3029), (0x3038, 0x303B), (0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFA6D), (0xFA70, 0xFAD9), (0x16FE2, 0x16FE3), (0x16FF0, 0x16FF6), (0x20000, 0x2A6DF), (0x2A700, 0x2B81E), (0x2B820, 0x2CEAD), (0x2CEB0, 0x2EBE0), (0x2EBF0, 0x2EE5D), (0x2F800, 0x2FA1D), (0x30000, 0x3134A), (0x31350, 0x33479),
    ),
    "Hiragana": (
        (0x3041, 0x3096), (0x309D, 0x309F), (0x1B001, 0x1B11F), (0x1B123, 0x1B123), (0x1B132, 0x1B132), (0x1B150, 0x1B152), (0x1F200, 0x1F200),
    ),
    "Katakana": (
        (0x30A1, 0x30FA), (0x30FD, 0x30FF), (0x31F0, 0x31FF), (0x32D0, 0x32FE), (0x3300, 0x3357), (0xFF66, 0xFF6F), (0xFF71, 0xFF9D), (0x1AFF0, 0x1AFF3), (0x1AFF5, 0x1AFFB), (0x1AFFD, 0x1AFFE), (0x1B000, 0x1B000), (0x1B120, 0x1B122), (0x1B124, 0x1B128), (0x1B155, 0x1B155), (0x1B164, 0x1B168),
    ),
    "Thai": (
        (0x0E01, 0x0E3A), (0x0E40, 0x0E5B),
    ),
    "Lao": (
        (0x0E81, 0x0E82), (0x0E84, 0x0E84), (0x0E86, 0x0E8A), (0x0E8C, 0x0EA3), (0x0EA5, 0x0EA5), (0x0EA7, 0x0EBD), (0x0EC0, 0x0EC4), (0x0EC6, 0x0EC6), (0x0EC8, 0x0ECE), (0x0ED0, 0x0ED9), (0x0EDC, 0x0EDF),
    ),
    "Khmer": (
        (0x1780, 0x17DD), (0x17E0, 0x17E9), (0x17F0, 0x17F9), (0x19E0, 0x19FF),
    ),
    "Myanmar": (
        (0x1000, 0x109F), (0xA9E0, 0xA9FE), (0xAA60, 0xAA7F), (0x116D0, 0x116E3),
    ),
    "Tibetan": (
        (0x0F00, 0x0F47), (0x0F49, 0x0F6C), (0x0F71, 0x0F97), (0x0F99, 0x0FBC), (0x0FBE, 0x0FCC), (0x0FCE, 0x0FD4), (0x0FD9, 0x0FDA),
    ),
}

NOSPACE_SCRIPTS = tuple(NOSPACE_SCRIPT_RANGES)


def _class(ranges) -> str:
    out = []
    for a, b in ranges:
        out.append(f"\\U{a:08X}" if a > 0xFFFF else f"\\u{a:04X}")
        if a != b:
            out[-1] += f"-\\U{b:08X}" if b > 0xFFFF else f"-\\u{b:04X}"
    return "".join(out)


_NOSPACE_RUN_RE = re.compile(
    "[" + "".join(_class(rs) for rs in NOSPACE_SCRIPT_RANGES.values()) + "]+")


def in_nospace_script(ch: str) -> bool:
    """True when `ch` belongs to one of the no-space scripts (by the
    table's codepoint ranges)."""
    if len(ch) != 1:
        raise ValueError(f"expected a single character, got {ch!r}")
    cp = ord(ch)
    for ranges in NOSPACE_SCRIPT_RANGES.values():
        for a, b in ranges:
            if a <= cp <= b:
                return True
    return False


def paragraph_end_offsets(text: str) -> set[int]:
    """Hard boundaries: paragraph ends (before a blank line)."""
    offs: set[int] = set()
    start = 0
    while True:
        j = text.find("\n\n", start)
        if j == -1:
            break
        k = j - 1
        while k > 0 and text[k].isspace():
            k -= 1
        offs.add(k + 1)
        start = j + 2
    return offs


def candidate_positions(text: str) -> list[int]:
    """Sorted, deduplicated candidate char offsets."""
    out: set[int] = set()
    add = out.add
    for m in _TERMINALS_RE.finditer(text):
        add(m.start() + 1)
    n = len(text)
    for m in _WS_RUN.finditer(text):
        s, e = m.start(), m.end()
        if s > 0 and e < n:
            add(s)
    # rule 3: every interior position of a run of no-space-script
    # characters (p with text[p-1] and text[p] both in such a script)
    for m in _NOSPACE_RUN_RE.finditer(text):
        s, e = m.start(), m.end()
        if e - s > 1:
            out.update(range(s + 1, e))
    return sorted(out)


def trigger_stats(text: str, gold: set[int]) -> dict:
    cand = set(candidate_positions(text))
    par = paragraph_end_offsets(text)
    covered = len(gold & (cand | par))
    missing = sorted(gold - cand - par)
    return {
        "chars": len(text),
        "candidates": len(cand),
        "paragraph_ends": len(par),
        "gold": len(gold),
        "gold_in_candidates": len(gold & cand),
        "gold_in_paragraph_ends": len(gold & par),
        "candidate_recall": covered / max(1, len(gold)),
        "gold_missing_examples": [
            (text[max(0, p - 30): p],) for p in missing[:12]
        ],
    }
