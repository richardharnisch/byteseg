#!/usr/bin/env python
"""Build the decontamination index over every frozen evaluation sentence.

Sources are registered in data/corpus/decontam/sources.json (owned by this
pipeline; extensible). Currently registered:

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

Run (light job):
  envs/corpus/bin/python scripts/corpus/build_decontam_index.py [--verify]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from microsplit.corpus import DecontamIndex, normalize_eval_text  # noqa: E402

INDEX_DIR = ROOT / "data" / "corpus" / "decontam"
SOURCES_JSON = INDEX_DIR / "sources.json"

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


def check_lang_maps(sources: dict, root: Path) -> None:
    """R2 minor 7: every directory-named unit of a source that HAS a
    lang_map must be listed in it. An unmapped treebank directory would
    otherwise silently become ``lang = <directory name>`` in
    corpus.DecontamIndex.build (e.g. a future ``data/v219/Viet-VLC``
    would be treated as a whitespace language and get word-level rules
    for a no-space script). Sources without a lang_map (sateval, sepp)
    are exempt: their directory names ARE the SaT codes by design.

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
            "lang_map in " + str(SOURCES_JSON) + " or remove the "
            "directories, then rebuild:\n  " + "\n  ".join(problems)
        )


def main() -> int:
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    if not SOURCES_JSON.exists():
        SOURCES_JSON.write_text(json.dumps(DEFAULT_SOURCES, indent=1))
        print(f"wrote {SOURCES_JSON} (defaults)")
    sources = json.loads(SOURCES_JSON.read_text())
    check_lang_maps(sources, ROOT)
    idx = DecontamIndex(INDEX_DIR, load=False)
    meta = idx.build(sources, INDEX_DIR)
    print(f"index built at {INDEX_DIR}")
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
    if "--verify" in sys.argv:
        # self-check: every ELIGIBLE indexed eval sentence (>= 5 words /
        # >= 10 chars for no-whitespace languages) must be flagged when
        # measured as a standalone document; ineligible short sentences
        # are intentionally unprotected (see EXACT_SENT_MIN_WORDS).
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
                if n_tested >= 30:
                    break
        print(
            f"self-check: {n_ok}/{n_tested} eligible eval sentences "
            f"flagged (expect all); {n_ineligible} ineligible short "
            f"sentences skipped"
        )
        if n_ok != n_tested:
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
