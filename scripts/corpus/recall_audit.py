#!/usr/bin/env python
"""Recall self-audit of the decontamination index under the CURRENT rules.

The paper's recall number ("applied to a sample of N eligible test
sentences, each treated as a standalone document, the rule flags X%")
came from an audit run on an older index under the rules of that time
(review R4, lead's response to M2). This tool re-measures it: it
samples benchmark sentences from the index's OWN sources (the same
sources.json scripts/corpus/build_decontam_index.py reads), measures
each sampled sentence as a standalone document with
DecontamIndex.measure - the exact rule the sampler enforces, D20 run
rule included - and reports how many eligible ones are flagged.

The output JSON contains NO sentence text: only counts, proportions
and, for the eligible misses, per-language shape statistics (normalized
length bucket, word count, number of candidate sentences), so it can be
committed without leaking benchmark content.

Run by the lead on the real index after logging the access
(TEST_ACCESS B12); the tests use synthetic trees only:

  envs/corpus/bin/python scripts/corpus/recall_audit.py \
      --index-dir data/corpus/decontam \
      --out results/corpus/recall_audit_<date>.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from microsplit.corpus import (  # noqa: E402
    DECONTAM_RULES,
    HASH_BACKEND,
    DecontamIndex,
    _exact_sent_eligible,
    candidate_sentences,
    normalize_eval_text,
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


def _len_bucket(n: int) -> str:
    """Character-length bucket for the eligible-miss shape statistics.
    The boundaries follow the rules: below 38 normalized characters a
    copied span is under the D20 run-rule threshold (and a space-
    delimited 10..37 span is an exact-sentence candidate), 38+ is the
    run-rule regime; 64/128 add coarser tails."""
    if n < 20:
        return "<20"
    if n < 38:
        return "20-37"
    if n < 64:
        return "38-63"
    if n < 128:
        return "64-127"
    return ">=128"


def _new_counts() -> dict:
    return {"n_sampled": 0, "n_eligible": 0, "n_flagged_eligible": 0,
            "n_ineligible": 0, "n_flagged_ineligible": 0}


def _add_sample(counts: dict, eligible: bool, flagged: bool) -> None:
    counts["n_sampled"] += 1
    if eligible:
        counts["n_eligible"] += 1
        counts["n_flagged_eligible"] += 1 if flagged else 0
    else:
        counts["n_ineligible"] += 1
        counts["n_flagged_ineligible"] += 1 if flagged else 0


def _with_recall(counts: dict) -> dict:
    out = dict(counts)
    n = counts["n_eligible"]
    out["recall"] = (counts["n_flagged_eligible"] / n) if n else None
    return out


def _empty_miss_stats() -> dict:
    return {"n": 0, "norm_len_chars_hist": {}, "norm_words_hist": {},
            "n_candidates": {"total": 0, "mean": 0.0, "max": 0}}


def _source_files(spec: dict, root: Path) -> list[Path]:
    """File enumeration exactly as DecontamIndex.build /
    build_decontam_index.py --verify do it: sorted matches per glob,
    concatenated. A file matched by overlapping globs is sampled once."""
    files: list[Path] = []
    for pat in spec["globs"]:
        files.extend(sorted(root.glob(pat)))
    return list(dict.fromkeys(files))


def _file_lang(spec: dict, f: Path) -> str:
    """Language resolution exactly as build_decontam_index.py --verify:
    the parent directory name through lang_map, else the fixed spec
    lang."""
    if spec.get("lang_from") == "parent_dir":
        key = f.parent.name
        return spec.get("lang_map", {}).get(key, key)
    return spec.get("lang", "") or "en"


def _file_sentences(spec: dict, f: Path, lang: str) -> list[str]:
    """Sentence units of one file, exactly as build_decontam_index.py
    --verify extracts them: DecontamIndex._collect_units with
    kind == "sentence", empty texts skipped."""
    return [
        t for kind, t in DecontamIndex._collect_units(spec["kind"], f,
                                                      lang)
        if kind == "sentence" and t.strip()
    ]


def audit(index: DecontamIndex, sources: dict, root: Path,
          files_per_source: int, sents_per_file: int, seed: int) -> dict:
    """Sample benchmark sentences from the index's own sources and
    measure each as a standalone document. Returns the counts section of
    the report (no sentence text anywhere)."""
    totals = _new_counts()
    by_source: dict[str, dict] = {}
    by_language: dict[str, dict] = {}
    flagged_by_reason: dict[str, int] = {}
    misses: dict[str, dict] = {}

    for name, spec in sources.items():
        files = _source_files(spec, root)
        src = {**_new_counts(), "n_files_matched": len(files),
               "n_files_sampled": 0}
        if len(files) > files_per_source:
            file_rng = random.Random(f"{seed}:{name}")
            chosen = file_rng.sample(files, files_per_source)
        else:
            chosen = files
        src["n_files_sampled"] = len(chosen)
        for f in sorted(chosen):
            lang = _file_lang(spec, f)
            sents = _file_sentences(spec, f, lang)
            # per file, a seeded choice of up to sents_per_file
            # sentences (stable for the same seed and inputs)
            if len(sents) > sents_per_file:
                # keyed by the path relative to the root, so the sample
                # does not depend on where the repository lives
                try:
                    key = f.relative_to(root).as_posix()
                except ValueError:
                    key = str(f)
                sents = random.Random(
                    f"{seed}:{name}:{key}").sample(sents, sents_per_file)
            for s in sents:
                norm = normalize_eval_text(s)
                eligible = bool(norm) and _exact_sent_eligible(norm, lang)
                m = index.measure(s, lang)
                _add_sample(totals, eligible, m["contaminated"])
                _add_sample(src, eligible, m["contaminated"])
                _add_sample(by_language.setdefault(lang, _new_counts()),
                            eligible, m["contaminated"])
                if eligible and m["contaminated"]:
                    flagged_by_reason[m["reason"]] = \
                        flagged_by_reason.get(m["reason"], 0) + 1
                elif eligible:
                    # shape statistics for eligible misses only
                    sh = misses.setdefault(lang, _empty_miss_stats())
                    sh["n"] += 1
                    bucket = _len_bucket(len(norm))
                    sh["norm_len_chars_hist"][bucket] = \
                        sh["norm_len_chars_hist"].get(bucket, 0) + 1
                    w = str(len(norm.split()))
                    sh["norm_words_hist"][w] = \
                        sh["norm_words_hist"].get(w, 0) + 1
                    nc = len(candidate_sentences(s, lang))
                    c = sh["n_candidates"]
                    c["total"] += nc
                    c["max"] = max(c["max"], nc)
                    c["mean"] = round(c["total"] / sh["n"], 2)
        by_source[name] = _with_recall(src)
    return {
        "totals": _with_recall(totals),
        "by_source": by_source,
        "by_language": {k: _with_recall(v)
                        for k, v in by_language.items()},
        "flagged_eligible_by_reason": flagged_by_reason,
        "eligible_misses": misses,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--index-dir", type=Path,
                    default=ROOT / "data" / "corpus" / "decontam")
    ap.add_argument("--sources", type=Path, default=None,
                    help="sources.json (default: <index-dir>/sources.json,"
                         " the file build_decontam_index.py reads)")
    ap.add_argument("--files-per-source", type=int, default=30)
    ap.add_argument("--sents-per-file", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True,
                    help="output JSON path (written atomically)")
    ap.add_argument("--root", type=Path, default=ROOT,
                    help="repo root the source globs are relative to")
    args = ap.parse_args(argv)

    index = DecontamIndex(args.index_dir)
    backend = index.meta.get("hash")
    if backend != HASH_BACKEND:
        # a wrong backend would make every measure silently miss and
        # the audit would report a meaningless recall
        raise SystemExit(
            f"decontamination index {args.index_dir} was built with "
            f"hash backend {backend!r} but this interpreter hashes with "
            f"{HASH_BACKEND!r}; the values are not interchangeable - "
            "run the audit in the environment that built the index "
            "(envs/corpus)"
        )
    sources_path = args.sources or (args.index_dir / "sources.json")
    sources = json.loads(sources_path.read_text(encoding="utf-8"))
    counts = audit(index, sources, args.root, args.files_per_source,
                   args.sents_per_file, args.seed)
    report = {
        "parameters": {
            "index_dir": str(args.index_dir),
            "sources": str(sources_path),
            "root": str(args.root),
            "files_per_source": args.files_per_source,
            "sents_per_file": args.sents_per_file,
            "seed": args.seed,
        },
        "index": {
            "dir": str(args.index_dir),
            "built_at": index.meta.get("built_at"),
            "index_json_sha256": sha256_of_file(
                args.index_dir / "index.json"),
        },
        "decontam_rules": DECONTAM_RULES,
        **counts,
    }
    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(report, indent=1), encoding="utf-8")
    os.replace(tmp, out)
    t = report["totals"]
    recall = "n/a" if t["recall"] is None else f"{t['recall']:.4f}"
    print(f"recall_audit: {t['n_flagged_eligible']}/{t['n_eligible']} "
          f"eligible sentences flagged (recall {recall}), "
          f"{t['n_sampled']} sampled ({t['n_ineligible']} ineligible, "
          f"{t['n_flagged_ineligible']} flagged among them) -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
