#!/usr/bin/env python
"""Build a decontamination index over frozen evaluation sentences.

Two source sets, the same rules, normalization, n-gram unit and
eligibility (byteseg.research.corpus.DecontamIndex):

- main (default; output data/corpus/decontam): what the web sampler and
  the trainer's gold sentences are checked against.
  - sateval: <evalsets>/*/*.jsonl - the SaT evaluation suite (UD v2.13,
    OPUS100, Ersatz, TED2020, tweets, code-switching; clean and every
    corrupted-asr variant; document-mode short-sequences). Corrupted
    variants are indexed separately: measured on 8 languages, only 64%
    (char) / 80% (moses/mosesne) of corrupted sentences normalize to the
    same string as their clean source (char corruption deletes
    punctuation without a space, e.g. "don't" -> "dont").
  - sepp: <sepp>/{en,de,fr,it}/{dev,test,surprise_test} - SEPP-NLG
    documents and sentences (converted by scripts/5_evaluate/sepp/convert.py;
    scripts/1_data/run.sh converts the splits that are missing); the SEPP
    train split is a permitted training source and is not indexed.
- devsets2 (output data/corpus/decontam_dev): <devsets2>/*/*.jsonl, the
  dev cells (data/sateval/devsets + devsets_sib, clean and every
  corrupted variant). The trainer drops web documents and gold sentences
  that overlap them (train_byte_student.py --web-decontam-index).

The index directory gets index.json (sources, files, totals),
sources.json (the source registry the build used), parts/ and the
merged arrays merged.{ngrams,sent,doc}.npy, whose sha256 go to
PINS.sha256 (sha256sum format, paths relative to the repository root;
`sha256sum -c` it from there).

    .venv/bin/python scripts/1_data/build_decontam_index.py
    .venv/bin/python scripts/1_data/build_decontam_index.py --sources devsets2
    .venv/bin/python scripts/1_data/build_decontam_index.py --verify
        # self-check an existing index (load-only, never rebuilt)

The hash backend (xxh3_64) needs xxhash, which .venv and envs/corpus
both have; an index is only valid with the backend recorded in its
index.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from byteseg.research.corpus import (  # noqa: E402
    DecontamIndex,
    _exact_sent_eligible,
    normalize_eval_text,
    source_files,
)

DEFAULT_OUT = {"main": "data/corpus/decontam", "devsets2": "data/corpus/decontam_dev"}
SEPP_LANGS = ("en", "de", "fr", "it")
SEPP_SPLITS = ("dev", "test", "surprise_test")


def _glob_base(path: Path) -> str:
    """A directory as a glob prefix: relative to the repository root when
    inside it (the index then records repository-relative file names)."""
    path = path.resolve()
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _abs(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def source_set(args) -> dict:
    if args.sources == "devsets2":
        return {"devsets2": {
            "kind": "sateval",
            "globs": [f"{_glob_base(_abs(args.devsets2))}/*/*.jsonl"],
            "lang_from": "parent_dir",
            "note": "dev cells (data/sateval/devsets2 = devsets + devsets_sib, "
                    "symlinked; every variant, clean and corrupted, is "
                    "indexed), with the main index's rules",
        }}
    sources = {}
    sepp = _glob_base(_abs(args.sepp))
    if args.sepp_langs:
        sources["sepp"] = {
            "kind": "sepp",
            "globs": [f"{sepp}/{lang}/{split}" for lang in args.sepp_langs
                      for split in SEPP_SPLITS],
            "lang_from": "parent_dir",
            "note": "SEPP-NLG dev/test/surprise docs+sentences; the train "
                    "split is a permitted training source",
        }
    sources["sateval"] = {
        "kind": "sateval",
        "globs": [f"{_glob_base(_abs(args.evalsets))}/*/*.jsonl"],
        "lang_from": "parent_dir",
        "note": "SaT evaluation suite: clean and every corrupted-asr variant "
                "per language directory, indexed separately because the "
                "normalization collapses only 64-80% of corrupted sentences "
                "onto their clean source",
    }
    return sources


def _self_check(idx: DecontamIndex, sources: dict) -> int:
    """Every ELIGIBLE indexed eval sentence (>= 5 words / >= 10 chars for
    no-whitespace languages) of the first file of each glob must be
    flagged when measured as a standalone document (up to 30 sentences);
    ineligible short sentences are intentionally unprotected (see
    EXACT_SENT_MIN_WORDS). Returns the exit code (1 on any miss)."""
    n_ok = n_tested = n_ineligible = 0
    for spec in sources.values():
        for pat in spec["globs"]:
            for f in source_files({"globs": [pat]}, ROOT)[:1]:
                if spec.get("lang_from") == "parent_dir":
                    lang = spec.get("lang_map", {}).get(f.parent.name, f.parent.name)
                else:
                    lang = spec.get("lang", "") or "en"
                for kind, text in DecontamIndex._collect_units(spec["kind"], f, lang):
                    if kind != "sentence" or not text.strip():
                        continue
                    norm = normalize_eval_text(text)
                    if not norm or not _exact_sent_eligible(norm, lang):
                        n_ineligible += 1
                        continue
                    n_tested += 1
                    if idx.measure(text, lang)["contaminated"]:
                        n_ok += 1
                    if n_tested >= 30:
                        break
                if n_tested >= 30:
                    break
            if n_tested >= 30:
                break
        if n_tested >= 30:
            break
    print(f"self-check: {n_ok}/{n_tested} eligible eval sentences flagged "
          f"(expect all); {n_ineligible} ineligible short sentences skipped")
    return 0 if n_ok == n_tested else 1


def write_pins(index_dir: Path) -> Path:
    lines = []
    for kind in ("ngrams", "sent", "doc"):
        p = index_dir / f"merged.{kind}.npy"
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        lines.append(f"{h.hexdigest()}  {_glob_base(p)}\n")
    pins = index_dir / "PINS.sha256"
    pins.write_text("".join(lines), encoding="utf-8")
    return pins


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sources", default="main", choices=sorted(DEFAULT_OUT),
                    help="source set (default: main)")
    ap.add_argument("--out", type=Path, default=None,
                    help="index directory (default: data/corpus/decontam for main, "
                         "data/corpus/decontam_dev for devsets2)")
    ap.add_argument("--evalsets", default="data/sateval/evalsets",
                    help="main: the evaluation-set tree")
    ap.add_argument("--sepp", default="data/sepp",
                    help="main: the converted SEPP-NLG splits")
    ap.add_argument("--sepp-langs", nargs="*", default=list(SEPP_LANGS),
                    help="main: SEPP languages to index (none: leave SEPP out)")
    ap.add_argument("--devsets2", default="data/sateval/devsets2",
                    help="devsets2: the dev union tree")
    ap.add_argument("--verify", action="store_true",
                    help="self-check the EXISTING index (load-only)")
    args = ap.parse_args(argv)
    index_dir = _abs(args.out or DEFAULT_OUT[args.sources])

    if args.verify:
        idx = DecontamIndex(index_dir)
        print(f"verifying index at {index_dir} (load-only)")
        sources = json.loads((index_dir / "sources.json").read_text())
        return _self_check(idx, sources)

    sources = source_set(args)
    for name, spec in sources.items():
        if not source_files(spec, ROOT):
            sys.exit(f"source {name!r} matches no files ({spec['globs']}); "
                     "build or fetch it first")
    index_dir.mkdir(parents=True, exist_ok=True)
    (index_dir / "sources.json").write_text(json.dumps(sources, indent=1))
    idx = DecontamIndex(index_dir, load=False)
    meta = idx.build(sources, index_dir)
    pins = write_pins(index_dir)
    print(f"index built at {index_dir} (source set {args.sources!r}); pins -> {pins}")
    for name, part in meta["sources"].items():
        print(f"  {name}: {len(part['files'])} files -> {part['n_docs']:,} docs, "
              f"{part['n_sentences']:,} sentences, {part['n_ngrams']:,} n-grams")
    t = meta["totals"]
    print(f"  totals: {t['n_docs']:,} docs, {t['n_sentences']:,} sentences, "
          f"{t['n_ngrams']:,} n-grams")
    return _self_check(idx, sources)


if __name__ == "__main__":
    sys.exit(main())
