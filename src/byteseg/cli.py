"""Command-line tool: ``byteseg split``.

    byteseg split --model DIR [--threads N] [--threshold T] [--offsets]
                  [FILE ...]

Reads FILEs (one document per file) or, with no FILE, stdin split into
one document per blank-line-separated block.  Writes one sentence per
line, with a blank line between documents; ``--offsets`` writes one JSON
array [start, end] of character offsets per line instead (one span per
model segment; newlines inside a segment do not split it).

DIR is a model directory: a routed pair (it holds ``routed.json``; each
document is routed on its own) or a single byte-level model.  Without
--model, $BYTESEG_MODEL is used.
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
        prog="byteseg",
        description="Fast multilingual sentence segmentation on CPUs.")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("split", help="segment documents into sentences")
    p.add_argument("--model", metavar="DIR", default=None,
                    help="model directory (default: $BYTESEG_MODEL)")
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

    model = args.model or os.environ.get("BYTESEG_MODEL")
    if not model:
        print("byteseg: no model directory: pass --model DIR or set "
              "$BYTESEG_MODEL", file=sys.stderr)
        return 2

    docs = _read_docs(args.files)
    try:
        from . import load

        seg = load(model, threads=args.threads, threshold=args.threshold)
    except (OSError, ValueError, NotImplementedError) as e:
        print(f"byteseg: cannot load model {model}: {e}", file=sys.stderr)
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
