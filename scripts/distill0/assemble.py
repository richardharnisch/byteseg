#!/usr/bin/env python
"""Assemble train/dev text streams from the fetched raw JSONL.

train.txt / dev.txt = documents joined by single spaces (one line, no
newlines: matching how evaluation text is fed to SaT, which splits on
newlines first and never lets the model see one). meta.json records the
document ids, the dataset revision/config and the char counts.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as c  # noqa: E402

c.set_thread_env(2)

from microsplit import distill0 as d0  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=c.DATA_ROOT)
    ap.add_argument("--langs", nargs="+", default=d0.LANGS)
    ap.add_argument("--train-chars", type=int, default=d0.TRAIN_CHARS)
    ap.add_argument("--dev-chars", type=int, default=d0.DEV_CHARS)
    args = ap.parse_args()

    raw = args.data_root / "raw"
    corpus = args.data_root / "corpus"
    corpus.mkdir(parents=True, exist_ok=True)
    progress = c.json.loads(
        (raw / "progress.json").read_text(encoding="utf-8"))
    for lang in args.langs:
        out = corpus / lang
        out.mkdir(parents=True, exist_ok=True)
        train, dev, meta = d0.assemble_language(
            raw / f"{lang}.jsonl", args.train_chars, args.dev_chars)
        (out / "train.txt").write_text(train, encoding="utf-8")
        (out / "dev.txt").write_text(dev, encoding="utf-8")
        meta.update({
            "lang": lang,
            "fetch": progress.get(lang, {}),
            "train_join_chars": meta["train_chars"] + max(
                0, meta["train_docs"] - 1),
            "dev_join_chars": meta["dev_chars"] + max(
                0, meta["dev_docs"] - 1),
        })
        c.dump_json_atomic(out / "meta.json", meta)
        assert "\n" not in train and "\n" not in dev, "newlines must be gone"
        print(f"{lang}: train {len(train):,} chars / {meta['train_docs']} "
              f"docs; dev {len(dev):,} chars / {meta['dev_docs']} docs",
              flush=True)


if __name__ == "__main__":
    main()
