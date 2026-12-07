#!/usr/bin/env python
"""Measure the contamination rate of sampled corpora.

Reads every document of every shard under the given directories (the
pipeline's jsonl.zst shards, or any jsonl/jsonl.zst with {"text", "lang"}
records, e.g. data/distill_pilot/raw once it exists), runs the
decontamination index checks (exact doc, exact sentence, 13-gram overlap)
and writes a per-language report.

Usage:
  envs/corpus/bin/python scripts/corpus/measure_contamination.py \
      --index data/corpus/decontam --dirs data/corpus/samples/smoke1 \
      --name smoke1
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from microsplit.corpus import (  # noqa: E402
    DecontamIndex,
    candidate_sentences,
    hash64,
    iter_jsonl_zst,
    ngrams,
    normalize_eval_text,
)


def shard_files(d: Path):
    """Shards of a sample run: every jsonl(.zst) whose sidecar exists, plus
    any plain jsonl (e.g. a pilot directory written by another agent)."""
    out = []
    for p in sorted(d.rglob("*.jsonl.zst")):
        out.append(p)
    for p in sorted(d.rglob("*.jsonl")):
        out.append(p)
    # skip dedup logs / targets dirs
    return [p for p in out if ".dedup" not in p.name and ".targets" not in str(p)]


def measure_dir(index: DecontamIndex, d: Path, verbose: bool = False) -> dict:
    import numpy as np

    per_lang: dict[str, dict] = {}
    examples = []
    t0 = time.time()
    for path in shard_files(d):
        # a shard belongs to a language run if its records carry "lang";
        # fall back to the directory name
        for _, rec in iter_jsonl_zst(path):
            lang = rec.get("lang") or path.name.split(".")[0]
            text = rec["text"]
            norm = normalize_eval_text(text)
            grams = ngrams(norm, lang, index.NGRAM_N)
            gvals = (
                np.asarray([hash64(g) for g in grams], dtype=np.uint64)
                if grams else np.zeros(0, dtype=np.uint64)
            )
            reason = None
            if index._contains(
                index.doc_hashes, np.asarray([hash64(norm)], dtype=np.uint64)
            )[0]:
                reason = "exact_doc"
            n_hits = 0
            if len(gvals):
                n_hits = int(index._contains(index.ngram_hashes, gvals).sum())
                if n_hits and reason is None:
                    reason = "ngram13"
            n_sent_hits = 0
            if reason != "exact_doc":
                cands = np.asarray(
                    [hash64(c) for c in candidate_sentences(text, lang)],
                    dtype=np.uint64,
                )
                if len(cands):
                    n_sent_hits = int(
                        index._contains(index.sentence_hashes, cands).sum()
                    )
                if n_sent_hits and reason is None:
                    reason = "exact_sentence"
            st = per_lang.setdefault(
                lang,
                {"docs": 0, "chars": 0, "contaminated": 0, "by_reason": {},
                 "ngram_hits_total": 0, "ngram_total": 0},
            )
            st["docs"] += 1
            st["chars"] += len(text)
            st["ngram_total"] += len(grams)
            st["ngram_hits_total"] += n_hits
            if reason:
                st["contaminated"] += 1
                st["by_reason"][reason] = st["by_reason"].get(reason, 0) + 1
                if verbose and len(examples) < 20:
                    examples.append(
                        {"id": rec.get("id"), "lang": lang, "reason": reason,
                         "ngram_hits": n_hits,
                         "ngram_total": len(grams),
                         "head": text[:160]}
                    )
    return {
        "dir": str(d),
        "per_lang": per_lang,
        "examples": examples,
        "elapsed_s": round(time.time() - t0, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=Path,
                    default=ROOT / "data" / "corpus" / "decontam")
    ap.add_argument("--dirs", nargs="+", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    index = DecontamIndex(args.index)
    print(
        f"index: {index.meta['totals']['n_docs']:,} docs, "
        f"{index.meta['totals']['n_sentences']:,} sentences, "
        f"{index.meta['totals']['n_ngrams']:,} n-grams"
    )
    report = {}
    for d in args.dirs:
        res = measure_dir(index, d, args.verbose)
        report[str(d)] = res
        print(f"\n{d}")
        print(f"{'lang':6}{'docs':>8}{'chars':>12}{'contam':>8}"
              f"{'rate':>9}  reasons")
        tot_docs = tot_contam = 0
        for lang, st in sorted(res["per_lang"].items()):
            tot_docs += st["docs"]
            tot_contam += st["contaminated"]
            rate = st["contaminated"] / st["docs"] if st["docs"] else 0.0
            print(
                f"{lang:6}{st['docs']:>8}{st['chars']:>12}"
                f"{st['contaminated']:>8}{rate:>9.2%}  "
                f"{st['by_reason']} (ngram hits {st['ngram_hits_total']:,}/"
                f"{st['ngram_total']:,})"
            )
        overall = tot_contam / tot_docs if tot_docs else 0.0
        print(f"total: {tot_docs} docs, {tot_contam} contaminated "
              f"({overall:.2%}), {res['elapsed_s']}s")
        for ex in res["examples"]:
            print(f"  example: {ex['lang']} {ex['reason']} "
                  f"ngrams {ex['ngram_hits']}/{ex['ngram_total']} "
                  f"{ex['head']!r}")
    out = ROOT / "results" / "corpus" / f"contamination_{args.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
