"""Render per-language/split statistics from convert.py outputs.

Usage:
  <venv>/python -I stats.py --statsdir results/sepp/stats --out results/sepp/stats.md

Standard library only; safe with -I.
"""

import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--statsdir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    stats = []
    for p in sorted(Path(args.statsdir).glob("*.json")):
        stats.append(json.loads(p.read_text(encoding="utf-8")))

    langs = ["en", "de", "fr", "it"]
    splits = ["train", "dev", "test", "surprise_test"]
    by = {(s["lang"], s["split"]): s for s in stats}
    missing = [(l, s) for l in langs for s in splits if (l, s) not in by]
    if missing:
        raise SystemExit(f"missing stats for: {missing}")

    lines = [
        "| lang | split | documents | tokens | sentences | chars | label-1 tokens | avg sent len |",
        "|------|-------|----------:|-------:|----------:|------:|--------------:|-------------:|",
    ]
    total = {"documents": 0, "tokens": 0, "sentences": 0, "chars": 0}
    for l in langs:
        for s in splits:
            d = by[(l, s)]
            total["documents"] += d["documents"]
            total["tokens"] += d["tokens"]
            total["sentences"] += d["sentences"]
            total["chars"] += d["chars_file"]
            avg = d["tokens"] / d["sentences"]
            lines.append(
                f"| {l} | {s} | {d['documents']} | {d['tokens']} | {d['sentences']} "
                f"| {d['chars_file']} | {d['label1_tokens']} | {avg:.1f} |"
            )
    lines.append(
        f"| **all** | | {total['documents']} | {total['tokens']} | {total['sentences']} "
        f"| {total['chars']} | | |"
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
