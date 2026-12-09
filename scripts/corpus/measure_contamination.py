#!/usr/bin/env python
"""Measure the contamination rate of sampled corpora.

Reads every document of every shard under the given directories (the
pipeline's jsonl.zst shards, or any jsonl/jsonl.zst with {"text", "lang"}
records, e.g. data/distill_pilot/raw once it exists) and measures every
document with DecontamIndex.measure - the index's own channels (exact
doc, exact sentence, 13-gram overlap with the D20 run>=26 rule for
th/km/my), exactly the rule the sampler enforces (review R4 M2: this
script used to re-implement the channels inline with the old any-hit
rule for every language, so its th/km/my numbers did not describe what
the sampler filters). The report records the measure-time rules and the
index provenance, so every report says which rule produced it.

Usage:
  envs/corpus/bin/python scripts/corpus/measure_contamination.py \
      --index data/corpus/decontam --dirs data/corpus/samples/smoke1 \
      --name smoke1 [--out PATH] [--verbose]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from microsplit.corpus import (  # noqa: E402
    DECONTAM_RULES,
    DecontamIndex,
    iter_jsonl_zst,
)


def sha256_of_file(path: Path, chunk: int = 1 << 20) -> str:
    """sha256 of a file (microsplit.student_data.decontam_provenance's
    helper, replicated here so this light script does not import the
    heavy student_data module for one hash)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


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
    per_lang: dict[str, dict] = {}
    examples = []
    t0 = time.time()
    for path in shard_files(d):
        # a shard belongs to a language run if its records carry "lang";
        # fall back to the directory name
        for _, rec in iter_jsonl_zst(path):
            lang = rec.get("lang") or path.name.split(".")[0]
            text = rec["text"]
            # the index's own channels, the exact rule the sampler
            # enforces (exact doc, exact sentence, 13-grams with the D20
            # run>=26 requirement for th/km/my)
            m = index.measure(text, lang)
            st = per_lang.setdefault(
                lang,
                {"docs": 0, "chars": 0, "contaminated": 0, "by_reason": {},
                 "ngram_hits_total": 0, "ngram_total": 0},
            )
            st["docs"] += 1
            st["chars"] += len(text)
            st["ngram_total"] += m["ngram_total"]
            st["ngram_hits_total"] += m["ngram_hits"]
            if m["contaminated"]:
                st["contaminated"] += 1
                st["by_reason"][m["reason"]] = \
                    st["by_reason"].get(m["reason"], 0) + 1
                if verbose and len(examples) < 20:
                    examples.append(
                        {"id": rec.get("id"), "lang": lang,
                         "reason": m["reason"],
                         "ngram_hits": m["ngram_hits"],
                         "ngram_total": m["ngram_total"],
                         "ngram_max_run": m["ngram_max_run"],
                         "head": text[:160]}
                    )
    return {
        "dir": str(d),
        "per_lang": per_lang,
        "examples": examples,
        "elapsed_s": round(time.time() - t0, 2),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=Path,
                    default=ROOT / "data" / "corpus" / "decontam")
    ap.add_argument("--dirs", nargs="+", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", type=Path, default=None,
                    help="report path (default "
                         "results/corpus/contamination_<name>.json)")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)

    index = DecontamIndex(args.index)
    print(
        f"index: {index.meta['totals']['n_docs']:,} docs, "
        f"{index.meta['totals']['n_sentences']:,} sentences, "
        f"{index.meta['totals']['n_ngrams']:,} n-grams"
    )
    # the rules these numbers were produced with + the index provenance
    # (the same fields microsplit.student_data.decontam_provenance
    # records in the gold manifests)
    report = {
        "decontam": {
            "measure_rules": DECONTAM_RULES,
            "index_dir": str(args.index),
            "index_built_at": index.meta.get("built_at"),
            "index_sha256": sha256_of_file(args.index / "index.json"),
        },
    }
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
                  f"(max run {ex['ngram_max_run']}) "
                  f"{ex['head']!r}")
    out = args.out or (ROOT / "results" / "corpus"
                       / f"contamination_{args.name}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
