#!/usr/bin/env python
"""Candidate recall of gold dev boundaries, before and after the no-space
script rule (Q24 deliverable A; STATUS.md's open item "inference candidates
for scripts without spaces").

For every (language, dataset, variant) cell of the DEVSETS tree
(data/sateval/devsets, built by run Q25 with the layout of the test tree;
dev data only, never the benchmark test files) this script joins the cell's
sentences exactly as the evaluation does (sateval.separator_for), takes the
gold sentence-end offsets (the boundary-after-char convention of
microsplit.triggers; the final text end is excluded - the assembly adds the
final segment end for free) and reports, COUNTS ONLY (no text):

  - gold boundary count;
  - candidates and trigger recall under the OLD rule (terminal punctuation
    + word gaps; the verbatim pre-Q24 candidate_positions);
  - candidates and trigger recall under the NEW rule (+ every interior
    position of a run of no-space-script characters);
  - candidates per character under both rules.

The corrupted variants are the cells' own files (-corrupted-asr-mosesne /
-corrupted-asr-moses / -corrupted-asr-sacrene): the same builds the dev
phase evaluates, so the recall numbers describe exactly the data the
Phase-1 students are scored on.

Also used by the training pipeline (scripts/student/run_pipeline.sh) as its
candidate-recall step; --out writes the JSON the driver stages.

Example (the measurement of results/student/PHASE1.md):
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 nice -n 19 \\
      .venv/bin/python scripts/student/phase1_candidate_recall.py \\
      --langs zh ja th km my --datasets ud opus100 --variants clean mosesne moses \\
      --out results/student/phase1_candidate_recall.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from microsplit import sateval  # noqa: E402
from microsplit import triggers  # noqa: E402
from microsplit.final_eval import load_sentences  # noqa: E402

# the OLD rule (pre-Q24), verbatim: terminals + word gaps.  Kept here, not
# in triggers.py, because it exists only to measure the effect of the new
# rule; the module ships one candidate rule.
_OLD_TERMINALS_RE = re.compile("[" + re.escape(triggers.TERMINALS) + "]")
_OLD_WS_RUN = re.compile(r"\s+")


def old_candidate_positions(text: str) -> list[int]:
    out: set[int] = set()
    add = out.add
    for m in _OLD_TERMINALS_RE.finditer(text):
        add(m.start() + 1)
    n = len(text)
    for m in _OLD_WS_RUN.finditer(text):
        s, e = m.start(), m.end()
        if s > 0 and e < n:
            add(s)
    return sorted(out)


def cell_path(devsets_root: Path, lang: str, dataset: str,
              variant: str) -> Path:
    if variant == "clean":
        return devsets_root / lang / f"{dataset}.jsonl"
    return devsets_root / lang / f"{dataset}-corrupted-asr-{variant}.jsonl"


def gold_label_offsets(sentences: list[str], separator: str) -> list[int]:
    """Official gold boundary positions (sateval.get_labels convention):
    the start (first character) of every sentence except the first; the
    final text end is excluded (added for free by the assembly and masked
    out by the scorer's last-position rule)."""
    offs = []
    pos = 0
    for i, s in enumerate(sentences):
        if i > 0:
            offs.append(pos)
        pos += len(s) + len(separator)
    return offs


def covers(cand: set[int], text: str, g: int) -> bool:
    """True when the candidate system can produce the official gold label
    position g: either g itself is a candidate (boundary directly before
    the next sentence's first character - the no-space-script case), or
    the whitespace run before g starts at a candidate (a word gap: the
    assembly charges the run to the left segment, so the run's start maps
    to exactly g through offsets_to_label_positions)."""
    if g in cand:
        return True
    a = g - 1
    if a < 0 or not text[a].isspace():
        return False
    while a > 0 and text[a - 1].isspace():
        a -= 1
    return a in cand


def measure_cell(sentences: list[str], separator: str) -> dict:
    text = separator.join(sentences)
    gold = gold_label_offsets(sentences, separator)
    para = triggers.paragraph_end_offsets(text)
    rows = {}
    for rule, fn in (("old", old_candidate_positions),
                     ("new", triggers.candidate_positions)):
        cand = set(fn(text))
        covered = sum(1 for g in gold
                      if g in para or covers(cand, text, g))
        rows[rule] = {
            "candidates": len(cand),
            "gold_covered": covered,
            "recall": covered / max(1, len(gold)),
            "candidates_per_char": len(cand) / max(1, len(text)),
        }
    return {
        "chars": len(text),
        "gold": len(gold),
        "paragraph_ends": len(para),
        **{f"{k}_{r}": v for r in rows for k, v in rows[r].items()},
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=
                                 argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--devsets-root", type=Path,
                    default=ROOT / "data" / "sateval" / "devsets")
    ap.add_argument("--langs", nargs="+", default=["zh", "ja", "th", "km",
                                                   "my"])
    ap.add_argument("--datasets", nargs="+", default=["ud", "opus100"])
    ap.add_argument("--variants", nargs="+",
                    default=["clean", "mosesne", "moses"])
    ap.add_argument("--out", type=Path, default=None,
                    help="write the JSON record here (counts only)")
    args = ap.parse_args(argv)

    root = Path(args.devsets_root)
    records = []
    for lang in args.langs:
        separator = sateval.separator_for(lang)
        for dataset in args.datasets:
            for variant in args.variants:
                path = cell_path(root, lang, dataset, variant)
                if not path.is_file():
                    records.append({"lang": lang, "dataset": dataset,
                                    "variant": variant,
                                    "missing": True})
                    continue
                sentences = load_sentences(path)
                m = measure_cell(sentences, separator)
                records.append({"lang": lang, "dataset": dataset,
                                "variant": variant, **m})
                print(f"[{lang}/{dataset}/{variant}] chars={m['chars']} "
                      f"gold={m['gold']} "
                      f"recall old={m['recall_old']:.4f} "
                      f"new={m['recall_new']:.4f} "
                      f"cand/char old={m['candidates_per_char_old']:.3f} "
                      f"new={m['candidates_per_char_new']:.3f}",
                      flush=True)

    header = (f"{'lang':4} {'dataset':7} {'variant':7} {'chars':>8} "
              f"{'gold':>6} {'rec_old':>8} {'rec_new':>8} "
              f"{'cpc_old':>8} {'cpc_new':>8}")
    print("\n" + header)
    for r in records:
        if r.get("missing"):
            print(f"{r['lang']:4} {r['dataset']:7} {r['variant']:7} "
                  "MISSING")
            continue
        print(f"{r['lang']:4} {r['dataset']:7} {r['variant']:7} "
              f"{r['chars']:8} {r['gold']:6} {r['recall_old']:8.4f} "
              f"{r['recall_new']:8.4f} "
              f"{r['candidates_per_char_old']:8.3f} "
              f"{r['candidates_per_char_new']:8.3f}")

    if args.out:
        doc = {
            "candidate_rule": {
                "old": "terminal punctuation + word gaps (pre-Q24)",
                "new": ("old + every interior position of a run of "
                        "no-space-script characters (Han, Hiragana, "
                        "Katakana, Thai, Lao, Khmer, Myanmar, Tibetan)"),
                "nospace_scripts": list(triggers.NOSPACE_SCRIPTS),
            },
            "gold_convention": (
                "official label positions (first character of every "
                "sentence but the first; the final text end is free); "
                "covered = the position itself is a candidate, or the "
                "whitespace run before it starts at a candidate (word "
                "gap: the assembly maps the run start to exactly this "
                "position).  Corrupted variants use the corrupted "
                "cell's own sentences"),
            "devsets_root": str(root),
            "records": records,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.out.with_suffix(args.out.suffix + ".tmp")
        tmp.write_text(json.dumps(doc, indent=1), encoding="utf-8")
        tmp.replace(args.out)
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
