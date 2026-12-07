#!/usr/bin/env python
"""Residual non-letter/non-digit/non-space characters after corruption.

For every test text in the nopunct_all and nopunct_all_lower
conditions: counts of characters that are not letters (L*), not
digits (N*) and not whitespace (str.isspace) by Unicode category
(unicodedata.category) and by character, plus a boundary-leak
diagnostic per residual character: the rate at which its occurrences
sit at a scored sentence-final position (the char at offset q with
q+1 in gold-minus-para - i.e. the char IS the last character of a
non-paragraph sentence) or sentence-initial position (the first
non-whitespace character after a scored boundary).

A residual character with a high sentence-final rate (and non-trivial
count) would behave like a leftover terminal and could leak boundary
information to the baselines; the report flags any such character.

Output: results/lexical/residual_symbols.json (+ printed summary).
"""
from __future__ import annotations

import json
import sys
import unicodedata
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import ALL_SETS, OUT, load_split  # noqa: E402

OUTPATH = OUT / "residual_symbols.json"
CONDITIONS = ("nopunct_all", "nopunct_all_lower")
MIN_COUNT_FOR_RATE = 10


def main() -> None:
    doc = {}
    for tb in ALL_SETS:
        doc[tb] = {}
        for cond in CONDITIONS:
            text, gold, para, units = load_split(tb, "test", cond)
            gold_n = gold - para
            para_starts = set()
            # first non-ws char position after each scored boundary
            finals = {}   # q+1 in gold_n -> q is sentence-final
            cat_counts = Counter()
            char_stats = {}   # char -> [n, n_final, n_initial]
            n = len(text)
            # precompute sentence-initial positions
            init_positions = set()
            for o in gold_n:
                q = o
                while q < n and text[q].isspace():
                    q += 1
                if q < n:
                    init_positions.add(q)
            for q, ch in enumerate(text):
                if ch.isalpha() or ch.isdigit() or ch.isspace():
                    continue
                cat_counts[unicodedata.category(ch)] += 1
                st = char_stats.setdefault(ch, [0, 0, 0])
                st[0] += 1
                if (q + 1) in gold_n:
                    st[1] += 1
                if q in init_positions:
                    st[2] += 1
            rows = []
            for ch, (cnt, n_fin, n_ini) in sorted(
                    char_stats.items(), key=lambda kv: -kv[1][0]):
                rows.append({
                    "char": ch, "codepoint": f"U+{ord(ch):04X}",
                    "category": unicodedata.category(ch),
                    "count": cnt,
                    "sentence_final": n_fin,
                    "sentence_initial": n_ini,
                    "final_rate": (n_fin / cnt if cnt else 0.0),
                    "initial_rate": (n_ini / cnt if cnt else 0.0),
                    "gold_coverage_final": (n_fin / len(gold_n)
                                            if gold_n else 0.0),
                })
            # leak candidates: rate >= 0.5 among chars with >= 10 counts
            leaks = [r["char"] for r in rows
                     if r["count"] >= MIN_COUNT_FOR_RATE
                     and (r["final_rate"] >= 0.5
                          or r["initial_rate"] >= 0.5)]
            doc[tb][cond] = {
                "chars_total": len(text),
                "residual_total": sum(cat_counts.values()),
                "by_category": dict(cat_counts.most_common()),
                "gold_nonpara": len(gold_n),
                "chars": rows,
                "leak_candidates": leaks,
                "note": ("leak_candidates = residual chars with >=10 "
                         "occurrences whose sentence-final or "
                         "sentence-initial rate >= 0.5"),
            }
    OUTPATH.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    for tb in ALL_SETS:
        for cond in CONDITIONS:
            d = doc[tb][cond]
            top = ", ".join(
                f"{r['char']!r}({r['codepoint']},{r['category']})x{r['count']}"
                for r in d["chars"][:3])
            print(f"{tb} {cond}: residual {d['residual_total']} "
                  f"cats {d['by_category']} leaks {d['leak_candidates']} "
                  f"| top: {top}")
    print(f"-> {OUTPATH}")


if __name__ == "__main__":
    main()
