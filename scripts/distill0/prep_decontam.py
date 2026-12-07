#!/usr/bin/env python
"""Write the decontamination sentence files (UD 2.19 dev+test per language).

For each of the 10 languages: every sentence (>= 30 chars) of the dev and
test splits of ALL v219 treebanks of that language, one per line, to
<out>/<lang>.txt, plus a counts json. The fetch script (separate venv,
python -I) consumes the plain-text files; nothing else is shared with it.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as c  # noqa: E402

c.ensure_src()

from microsplit import distill0 as d0  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=c.DATA_ROOT / "decontam")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    counts = {}
    for lang in d0.LANGS:
        sents, sources = d0.v219_sentences(c.V219, lang, min_chars=30)
        p = args.out / f"{lang}.txt"
        p.write_text("\n".join(sents) + "\n", encoding="utf-8")
        counts[lang] = {
            "n_sentences_ge30": len(sents),
            "sources": [
                {"treebank": tb, "split": sp, "n_sentences": n}
                for tb, sp, n in sources],
        }
        print(f"{lang}: {len(sents)} sentences >= 30 chars from "
              f"{len(sources)} treebank splits", flush=True)
    c.dump_json_atomic(args.out / "counts.json", counts)


if __name__ == "__main__":
    main()
