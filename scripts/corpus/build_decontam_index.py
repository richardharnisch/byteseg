#!/usr/bin/env python
"""Build the decontamination index over every frozen evaluation sentence.

Sources are registered in the index directory's sources.json (owned by
this pipeline; extensible). The MAIN index (data/corpus/decontam/) has
three registered sources:

- v219:  data/v219/<Treebank>/{dev,test}/clean/ - gold sentences and whole
  split text of every UD 2.19 treebank we use, including the PUD treebanks.
  Train splits are NOT indexed: UD train is legitimate gold supervision
  for the student's supervised mixture (plan section 3, "Gold supervision").
- sepp:  data/sepp/{en,de,fr,it}/{dev,test,surprise_test}/ - SEPP-NLG
  documents and sentences (already lowercase / unpunctuated; the index
  normalization maps them onto the same space as clean text). The SEPP
  train split is not indexed (it is a permitted training source).
- sateval: data/sateval/evalsets/*/*.jsonl - the SaT evaluation suite
  (UD v2.13, OPUS100, Ersatz, TED-2020, tweets, code-switching; 87
  language directories, clean + all corrupted-asr variants; document-mode
  short-sequences). Corrupted variants are indexed separately because the
  normalization collapses only 64-80% of them onto their clean source.

Named source sets (D45, docs/STATUS.md): the same rules, normalization,
n-gram unit, eligibility and DECONTAM_RULES (the same library code in
microsplit.corpus) build a SEPARATE index for another source list, into
another output directory with its OWN sources.json registry:

- devsets2: data/sateval/devsets2/*/*.jsonl - the D45 dev cells (the union
  of data/sateval/devsets and data/sateval/devsets_sib; clean + every
  corrupted variant). Every NEW training run excludes training documents
  and gold sentences that overlap any of them; the trainer applies this
  index to web documents and gold sentences
  (train_byte_student.py --web-decontam-index data/corpus/decontam_dev).
  The main index does NOT contain the dev cells, so it cannot provide
  that protection.

Run (light job):
  envs/corpus/bin/python scripts/corpus/build_decontam_index.py
      # rebuild the MAIN index (default source set; byte-identical
      # behaviour to before D45)
  envs/corpus/bin/python scripts/corpus/build_decontam_index.py --verify
      # self-check the EXISTING main index on disk (load-only: the frozen
      # index is never rebuilt or rewritten by --verify)
  envs/corpus/bin/python scripts/corpus/build_decontam_index.py \
      --sources devsets2 [--out data/corpus/decontam_dev]
      # build the dev index
  envs/corpus/bin/python scripts/corpus/build_decontam_index.py \
      --sources devsets2 --verify
      # self-check the existing dev index (load-only)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from microsplit.corpus import DecontamIndex, normalize_eval_text  # noqa: E402

INDEX_DIR = ROOT / "data" / "corpus" / "decontam"
SOURCES_JSON = INDEX_DIR / "sources.json"
#: D45: the dev index over data/sateval/devsets2 (default output
#: directory; --out overrides). Same kind as the main index's sateval
#: source: sentence-mode jsonl (one JSON string per line) and document
#: mode (one JSON array per line).
DEV_INDEX_DIR = ROOT / "data" / "corpus" / "decontam_dev"

DEFAULT_SOURCES = {
    "v219": {
        "kind": "v219",
        "globs": ["data/v219/*/dev", "data/v219/*/test"],
        "lang_from": "parent_dir",
        "lang_map": {
            "English-EWT": "en", "English-GUM": "en", "English-PUD": "en",
            "French-GSD": "fr", "French-PUD": "fr",
            "German-GSD": "de", "German-PUD": "de",
            "Hindi-HDTB": "hi", "Hindi-PUD": "hi",
            "Italian-ISDT": "it", "Italian-PUD": "it",
            "Korean-Kaist": "ko", "Korean-PUD": "ko",
            "Polish-PDB": "pl", "Polish-PUD": "pl",
            "Russian-PUD": "ru", "Russian-SynTagRus": "ru",
            "Russian-Taiga": "ru",
            "Spanish-AnCora": "es", "Spanish-GSD": "es", "Spanish-PUD": "es",
            "Turkish-BOUN": "tr", "Turkish-IMST": "tr", "Turkish-PUD": "tr",
        },
        "note": "UD 2.19 dev+test gold sentences incl. PUD; train not "
                "indexed (legitimate gold supervision)",
    },
    "sepp": {
        "kind": "sepp",
        "globs": [
            "data/sepp/en/dev", "data/sepp/en/test",
            "data/sepp/en/surprise_test",
            "data/sepp/de/dev", "data/sepp/de/test",
            "data/sepp/de/surprise_test",
            "data/sepp/fr/dev", "data/sepp/fr/test",
            "data/sepp/fr/surprise_test",
            "data/sepp/it/dev", "data/sepp/it/test",
            "data/sepp/it/surprise_test",
        ],
        "lang_from": "parent_dir",
        "note": "SEPP-NLG dev/test/surprise docs+sentences "
                "(en/de/fr/it); train split is a permitted training source",
    },
    "sateval": {
        "kind": "sateval",
        "globs": ["data/sateval/evalsets/*/*.jsonl"],
        "lang_from": "parent_dir",
        "note": "SaT evaluation suite (results/sateval/SATEVAL.md): clean "
                "ud/opus100/ersatz/code-switching/short-sequences files, "
                "all corrupted-asr variants (char/moses/mosesne) and the "
                "corrupted ted2020 files, per language directory. Corrupted "
                "variants are indexed separately: measured on 8 languages, "
                "only 64% (char) / 80% (moses/mosesne) of corrupted "
                "sentences normalize to the same string as their clean "
                "source (char corruption deletes punctuation without a "
                "space, e.g. \"don't\" -> \"dont\"), so clean-only entries "
                "would leave the corrupted tables partially unprotected.",
    },
}

DEV_SOURCES = {
    "devsets2": {
        "kind": "sateval",
        "globs": ["data/sateval/devsets2/*/*.jsonl"],
        "lang_from": "parent_dir",
        "note": "D45 dev cells (docs/STATUS.md D45): data/sateval/devsets2, "
                "the union of data/sateval/devsets and the new "
                "data/sateval/devsets_sib (symlinked; every variant, clean "
                "and corrupted, is indexed). Every new training run "
                "excludes training documents and gold sentences that "
                "overlap any of these sentences or any benchmark file. "
                "Built with exactly the main index's rules, normalization, "
                "n-gram unit, eligibility and DECONTAM_RULES (the same "
                "library code, microsplit.corpus); the loader refuses an "
                "index built under other rules.",
    },
}

#: Named source sets (D45): a set name -> its default sources and default
#: output directory. ``main`` is the pre-D45 behaviour, unchanged.
SOURCE_SETS = {
    "main": {"sources": DEFAULT_SOURCES, "index_dir": INDEX_DIR},
    "devsets2": {"sources": DEV_SOURCES, "index_dir": DEV_INDEX_DIR},
}


def check_lang_maps(sources: dict, root: Path,
                    sources_json: Path = SOURCES_JSON) -> None:
    """R2 minor 7: every directory-named unit of a source that HAS a
    lang_map must be listed in it. An unmapped treebank directory would
    otherwise silently become ``lang = <directory name>`` in
    corpus.DecontamIndex.build (e.g. a future ``data/v219/Viet-VLC``
    would be treated as a whitespace language and get word-level rules
    for a no-space script). Sources without a lang_map (sateval, sepp,
    devsets2) are exempt: their directory names ARE the SaT codes by
    design.

    Raises SystemExit listing every unmapped directory.
    """
    problems: list[str] = []
    for name, spec in sources.items():
        lang_map = spec.get("lang_map") or {}
        if not lang_map or spec.get("lang_from") != "parent_dir":
            continue
        for pat in spec["globs"]:
            for f in sorted(root.glob(pat)):
                if f.parent.name not in lang_map:
                    problems.append(f"{name}: {f.relative_to(root)}")
    if problems:
        raise SystemExit(
            "unmapped treebank directories (R2 minor 7) - add them to "
            "lang_map in " + str(sources_json) + " or remove the "
            "directories, then rebuild:\n  " + "\n  ".join(problems)
        )


def _self_check(idx: DecontamIndex, sources: dict) -> int:
    """Self-check: every ELIGIBLE indexed eval sentence (>= 5 words /
    >= 10 chars for no-whitespace languages) must be flagged when
    measured as a standalone document; ineligible short sentences are
    intentionally unprotected (see EXACT_SENT_MIN_WORDS).
    Returns the process exit code (1 when any eligible sentence is
    missed)."""
    from microsplit.corpus import _exact_sent_eligible

    n_ok = n_tested = n_ineligible = 0
    for _name, spec in sources.items():
        for pat in spec["globs"]:
            for f in sorted(ROOT.glob(pat))[:1]:
                if spec.get("lang_from") == "parent_dir":
                    lang = spec.get("lang_map", {}).get(
                        f.parent.name, f.parent.name
                    )
                else:
                    lang = spec.get("lang", "") or "en"
                for kind, text in DecontamIndex._collect_units(
                    spec["kind"], f, lang
                ):
                    if kind != "sentence" or not text.strip():
                        continue
                    norm = normalize_eval_text(text)
                    if not norm or not _exact_sent_eligible(norm, lang):
                        n_ineligible += 1
                        continue
                    n_tested += 1
                    m = idx.measure(text, lang)
                    if m["contaminated"]:
                        n_ok += 1
                    if n_tested >= 30:
                        break
                if n_tested >= 30:
                    break
        # (the inner break exits the file loop; the outer caps at 30 too)
        if n_tested >= 30:
            break
    print(
        f"self-check: {n_ok}/{n_tested} eligible eval sentences "
        f"flagged (expect all); {n_ineligible} ineligible short "
        f"sentences skipped"
    )
    return 0 if n_ok == n_tested else 1


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sources", default="main", choices=sorted(SOURCE_SETS),
                    help="named source set to build/verify (default: main, "
                         "the pre-D45 index over v219+sepp+sateval; "
                         "devsets2 = the D45 dev cells, "
                         "data/sateval/devsets2)")
    ap.add_argument("--out", type=Path, default=None,
                    help="output index directory (default: the source "
                         "set's directory - data/corpus/decontam for main, "
                         "data/corpus/decontam_dev for devsets2)")
    ap.add_argument("--verify", action="store_true",
                    help="self-check the EXISTING index at --out (or the "
                         "set's directory): load-only, the index is never "
                         "rebuilt or rewritten; without --verify the "
                         "index is (re)built")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    set_spec = SOURCE_SETS[args.sources]
    index_dir = Path(args.out) if args.out else set_spec["index_dir"]
    sources_json = index_dir / "sources.json"

    if args.verify:
        # load-only: the frozen index on disk is verified, never rebuilt
        # (a plain run without --verify builds it, as before D45)
        idx = DecontamIndex(index_dir)
        print(f"verifying index at {index_dir} (load-only)")
        sources = json.loads(sources_json.read_text())
        return _self_check(idx, sources)

    index_dir.mkdir(parents=True, exist_ok=True)
    if not sources_json.exists():
        sources_json.write_text(json.dumps(set_spec["sources"], indent=1))
        print(f"wrote {sources_json} (defaults of source set "
              f"{args.sources!r})")
    sources = json.loads(sources_json.read_text())
    check_lang_maps(sources, ROOT, sources_json)
    idx = DecontamIndex(index_dir, load=False)
    meta = idx.build(sources, index_dir)
    print(f"index built at {index_dir} (source set {args.sources!r})")
    for name, part in meta["sources"].items():
        print(
            f"  {name}: {len(part['files'])} files -> "
            f"{part['n_docs']:,} docs, {part['n_sentences']:,} sentences, "
            f"{part['n_ngrams']:,} n-grams"
        )
    print(
        f"  totals: {meta['totals']['n_docs']:,} docs, "
        f"{meta['totals']['n_sentences']:,} sentences, "
        f"{meta['totals']['n_ngrams']:,} n-grams"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
