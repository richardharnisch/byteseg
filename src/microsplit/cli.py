"""Command-line tool: ``microsplit split``.

    microsplit split [--model DIR] [--threads N] [--threshold T]
                     [--offsets] [FILE ...]

Reads FILEs (one document per file) or, with no FILE, stdin split into one
document per blank-line-separated block.  Writes one sentence per line,
with a blank line between documents; ``--offsets`` writes one JSON array
[start, end] of character offsets per line instead of the sentence text
(the spans of split_offsets, one per MODEL segment - newline splitting is
not applied to them).

The model directory defaults to $MICROSPLIT_MODEL when --model is not
given.  A directory holding ``routed.json`` is a ROUTED system (D45,
``microsplit.routed.RoutedSegmenter``): two byte students behind the
punct_density rule; the CLI handles it exactly like a single byte model
(each document is routed by its own punctuation density, empty or
whitespace-only documents go to the clean model).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def _stdin_blocks(content: str) -> list[str]:
    """One document per blank-line-separated block of stdin.

    A blank line (empty or whitespace-only) separates documents; runs of
    blank lines are one separator.  The lines of a block are joined with
    "\n" (the sentence convention splits on them again).
    """
    blocks: list[str] = []
    cur: list[str] = []
    for line in content.splitlines():
        if line.strip() == "":
            if cur:
                blocks.append("\n".join(cur))
                cur = []
        else:
            cur.append(line)
    if cur:
        blocks.append("\n".join(cur))
    return blocks


def _read_docs(paths: list[str]) -> list[str]:
    if not paths:
        return _stdin_blocks(sys.stdin.read())
    docs = []
    for p in paths:
        docs.append(Path(p).read_text(encoding="utf-8"))
    return docs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="microsplit",
        description="Fast multilingual sentence segmentation "
                    "(sat-cascade student, ONNX Runtime).")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("split", help="segment documents into sentences")
    p.add_argument("--model", metavar="DIR", default=None,
                    help="model directory (default: $MICROSPLIT_MODEL)")
    p.add_argument("--threads", type=int, default=1,
                   help="ONNX Runtime intra-op threads (default: 1)")
    p.add_argument("--threshold", type=float, default=None,
                   help="boundary threshold (default: the model's)")
    p.add_argument("--offsets", action="store_true",
                   help="write JSON lines [start, end] of character "
                        "offsets instead of sentence text")
    p.add_argument("files", nargs="*", metavar="FILE",
                   help="input files, one document per file (default: "
                        "stdin, one document per blank-line-separated "
                        "block)")

    args = ap.parse_args(argv)

    model = args.model or os.environ.get("MICROSPLIT_MODEL")
    if not model:
        print("microsplit: no model directory: pass --model DIR or set "
              "$MICROSPLIT_MODEL", file=sys.stderr)
        return 2

    docs = _read_docs(args.files)
    try:
        if (Path(model) / "routed.json").is_file():
            # a routed system (routed.json): same API, two byte students
            # behind the punct_density rule
            from .routed import RoutedSegmenter

            seg = RoutedSegmenter.load(model, threads=args.threads,
                                        threshold=args.threshold)
        else:
            from .segmenter import Segmenter

            seg = Segmenter.load(model, threads=args.threads,
                                 threshold=args.threshold)
    except (OSError, ValueError, NotImplementedError) as e:
        print(f"microsplit: cannot load model {model}: {e}",
              file=sys.stderr)
        return 1

    out = sys.stdout
    for i, doc in enumerate(docs):
        if i:
            out.write("\n")
        if args.offsets:
            spans = seg.split_offsets(doc)
            for start, end in spans:
                out.write(json.dumps([start, end]) + "\n")
        else:
            for sentence in seg.split(doc):
                out.write(sentence + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
