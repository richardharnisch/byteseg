#!/usr/bin/env python
"""Stream FineWeb-2 / FineWeb training+dev text for the distill0 experiment.

Runs in its own venv (scripts/distill0/.venv_data, `datasets` + deps) with
`python -I` (downloaded content is untrusted: this script imports nothing
from the repository, reads only the decontamination text files, and writes
only normalized documents as JSONL).

Per language:
- stream the dataset config in parquet order (revision recorded);
- normalize each document: every whitespace run -> one space, stripped
  (FineWeb-2/FineWeb have no intra-document paragraph breaks; the study
  feeds text to SaT line-by-line after splitting on newlines, so the
  training convention is sentences joined by single spaces);
- skip documents with < 200 normalized chars or without any of ".!?"
  (the task wants clean, punctuated web text);
- DECONTAMINATION: drop a document if any UD 2.19 dev/test sentence
  (>= 30 chars) of that language occurs as an exact substring (30-char
  prefix scan; a hit triggers the full substring check);
- keep documents until train >= --train-chars and dev >= --dev-chars
  (join accounting: each document contributes len+1 characters, exactly
  like the assembly step).

Output: <out>/<lang>.jsonl (records: id, ordinal, text, chars) and
<out>/progress.json (per-language state; a finished language is skipped on
restart, an interrupted one restarts from its first document).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path


def load_decontam(path: Path) -> dict:
    prefixes: dict[str, list[str]] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            s = line.rstrip("\n")
            if s:
                prefixes.setdefault(s[:30], []).append(s)
    return prefixes


def contaminated(doc: str, prefixes: dict) -> bool:
    n = len(doc)
    if n < 30:
        return False
    get = prefixes.get
    for i in range(n - 29):
        lst = get(doc[i:i + 30])
        if lst is not None and any(s in doc for s in lst):
            return True
    return False


def normalize(text: str) -> str:
    return " ".join(text.split())


def fetch_language(lang: str, repo: str, config: str, train_chars: int,
                   dev_chars: int, out_dir: Path, decontam: dict,
                   min_chars: int) -> dict:
    from datasets import load_dataset
    from huggingface_hub import HfApi

    revision = HfApi().dataset_info(repo, revision="main").sha
    prefixes = load_decontam(decontam / f"{lang}.txt")
    jsonl = out_dir / f"{lang}.jsonl"
    tmp = jsonl.with_suffix(".jsonl.tmp")
    if tmp.exists():
        tmp.unlink()
    stats = {
        "lang": lang, "repo": repo, "config": config, "revision": revision,
        "docs_seen": 0, "docs_kept": 0, "docs_dropped_decontam": 0,
        "docs_dropped_short": 0, "docs_dropped_nopunct": 0,
        "train_chars": 0, "dev_chars": 0, "done": False,
    }
    t0 = time.perf_counter()
    n_tr = n_dev = 0
    ds = load_dataset(repo, config, split="train", streaming=True)
    with open(tmp, "w", encoding="utf-8") as f:
        for ordinal, rec in enumerate(ds):
            doc = normalize(rec["text"])
            stats["docs_seen"] += 1
            if len(doc) < min_chars:
                stats["docs_dropped_short"] += 1
                continue
            if not any(ch in doc for ch in ".!?"):
                stats["docs_dropped_nopunct"] += 1
                continue
            if contaminated(doc, prefixes):
                stats["docs_dropped_decontam"] += 1
                continue
            stats["docs_kept"] += 1
            f.write(json.dumps({
                "id": rec["id"], "ordinal": ordinal, "text": doc,
                "chars": len(doc)}, ensure_ascii=False) + "\n")
            if n_tr < train_chars:
                n_tr += len(doc) + 1
            elif n_dev < dev_chars:
                n_dev += len(doc) + 1
            else:
                break
    stats["train_chars"] = n_tr
    stats["dev_chars"] = n_dev
    stats["done"] = True
    stats["wall_s"] = time.perf_counter() - t0
    tmp.replace(jsonl)
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", nargs="+", required=True)
    ap.add_argument("--train-chars", type=int, required=True)
    ap.add_argument("--dev-chars", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--decontam", type=Path, required=True)
    ap.add_argument("--min-chars", type=int, default=200)
    args = ap.parse_args()

    fw2 = {"de": "deu_Latn", "fr": "fra_Latn", "es": "spa_Latn",
           "ru": "rus_Cyrl", "pl": "pol_Latn", "it": "ita_Latn",
           "tr": "tur_Latn", "hi": "hin_Deva", "ko": "kor_Hang"}
    args.out.mkdir(parents=True, exist_ok=True)
    progress_path = args.out / "progress.json"
    progress = {}
    if progress_path.exists():
        progress = json.loads(progress_path.read_text(encoding="utf-8"))

    for lang in args.langs:
        if lang in progress and progress[lang].get("done") and \
                (args.out / f"{lang}.jsonl").exists():
            print(f"{lang}: already fetched, skipping", flush=True)
            continue
        if lang == "en":
            repo, config = "HuggingFaceFW/fineweb", "sample-10BT"
        else:
            repo, config = "HuggingFaceFW/fineweb-2", fw2[lang]
        print(f"{lang}: streaming {repo} config {config} "
              f"(train {args.train_chars:,} / dev {args.dev_chars:,} chars)",
              flush=True)
        stats = fetch_language(lang, repo, config, args.train_chars,
                               args.dev_chars, args.out, args.decontam,
                               args.min_chars)
        progress[lang] = stats
        progress_path.write_text(json.dumps(progress, indent=1),
                                 encoding="utf-8")
        print(f"{lang}: kept {stats['docs_kept']} docs "
              f"(seen {stats['docs_seen']}, decontam-dropped "
              f"{stats['docs_dropped_decontam']}, short "
              f"{stats['docs_dropped_short']}, no-punct "
              f"{stats['docs_dropped_nopunct']}) in "
              f"{stats['wall_s']:.1f}s; revision {stats['revision']}",
              flush=True)


if __name__ == "__main__":
    rc = main()
    # pyarrow/datasets leave a background thread that can crash interpreter
    # finalization (PyGILState_Release during runtime finalizing); all
    # output is flushed by then, so exit without running atexit handlers.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0 if rc is None else rc)
