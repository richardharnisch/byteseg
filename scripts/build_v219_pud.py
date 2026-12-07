#!/usr/bin/env python
"""Build the 7 new PUD treebanks (parallel-content control) and analyze.

1. Builds data/v219/<Treebank>/test/<variant>/ for the PUD treebanks that
   are NOT yet built (German/French/Italian/Polish/Korean/Hindi/Turkish
   PUD), with the same code paths, assertions and meta.json (bootstrap
   units) as scripts/build_v219.py. Existing directories are never
   modified: only new treebank directories are created, and stats go to a
   separate results/data_v219/stats_pud.json.
2. Verifies PUD parallelism across all 10 PUDs (new + existing
   en/ru/es): shared sent_ids, sentence order, document/paragraph
   structure.
3. Residual-symbol census for nopunct_all and nopunct_all_lower over ALL
   test sets (old and new): remaining characters that are not letters,
   digits or whitespace, by Unicode category, with top characters.

Turkish-PUD gets the Turkish-aware lowercasing (same as IMST/BOUN).
"""
from __future__ import annotations

import json
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import build_v219 as B  # noqa: E402

RESULTS_DIR = ROOT / "results" / "data_v219"
NEW_PUDS = ["German-PUD", "French-PUD", "Italian-PUD", "Polish-PUD",
            "Korean-PUD", "Hindi-PUD", "Turkish-PUD"]
# Turkish-aware lowercase must also apply to the new Turkish treebank
B.TURKISH.add("Turkish-PUD")

# PUDs that exist before this task (already built under data/v219)
OLD_PUDS = ["English-PUD", "Russian-PUD", "Spanish-PUD"]


def clone_info(treebank: str) -> dict:
    import subprocess
    repo = B.UD_DIR / f"UD_{treebank}"
    tag = subprocess.run(["git", "-C", str(repo), "describe", "--tags",
                          "--exact"], capture_output=True, text=True
                         ).stdout.strip()
    commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    return {"tag": tag, "commit": commit}


def light_rows(tb: str, split: str) -> dict:
    """Recompute the DATA.md per-variant rows from built files (read-only,
    no rebuild). Used when the treebank was already built by a previous
    run of this script or by build_v219."""
    per = {}
    clean_sents = None
    clean_paras = None
    meta = json.loads((B.OUT_DIR / tb / split / "meta.json").read_text())
    for v in B.variants.VARIANTS:
        d = B.OUT_DIR / tb / split / v
        text = (d / "text.txt").read_text(encoding="utf-8")
        gold = json.loads((d / "gold.json").read_text())
        sents = json.loads((d / "sentences.json").read_text())
        para = json.loads((d / "para.json").read_text())
        if v == "clean":
            clean_sents = len(sents)
            clean_paras = text.count("\n\n") + 1 if text else 0
        per[v] = {
            "chars": len(text),
            "chars_flat": len((d.with_name(v + "_flat") / "text.txt")
                              .read_text(encoding="utf-8")),
            "sentences": len(sents),
            "dropped_sentences": clean_sents - len(sents)
                                 if clean_sents is not None else None,
            "dropped_paragraphs": clean_paras - (text.count("\n\n") + 1
                                                if text else 0)
                                  if clean_paras is not None else None,
            "paragraphs": text.count("\n\n") + 1 if text else 0,
            "paragraph_ends": len(para),
            "terminal_before_gold": B.terminal_preceding_fraction(
                text, gold),
            "candidate_recall": B.candidate_recall(text, gold),
            "candidate_recall_flat": B.candidate_recall(
                (d.with_name(v + "_flat") / "text.txt").read_text(
                    encoding="utf-8"),
                json.loads(
                    (d.with_name(v + "_flat") / "gold.json").read_text())),
            "double_spaces": text.count("  "),
            "units": meta["unit_counts"][v],
        }
    return {"treebank": tb, "n_docs": meta["n_docs"],
            "n_paras": meta["n_paras"],
            "n_scan_sentences": meta["sentences"],
            "unit_type": meta["unit_type"],
            "doc_ordered": meta["doc_ordered"],
            "variants": per}


def build_new_puds(stat: dict) -> None:
    missing_repos = []
    for tb in NEW_PUDS:
        repo = B.UD_DIR / f"UD_{tb}"
        if not repo.is_dir():
            print(f"MISSING REPO: UD_{tb}")
            missing_repos.append(tb)
            continue
        stat["provenance"][tb] = clone_info(tb)
        if (B.OUT_DIR / tb / "test").exists():
            print(f"SKIP {tb}: data/v219/{tb}/test already built; "
                  f"computing read-only stats")
            stat["splits"][f"{tb}/test"] = light_rows(tb, "test")
            continue
        files = B.conllu_files(repo, "test")
        assert files, f"{tb}: no test conllu"
        st = B.build_split(tb, "test", files)
        st["split"] = "test"
        stat["splits"][f"{tb}/test"] = st
        v = st["variants"]["clean"]
        print(f"{tb:14s} test chars={v['chars']:>9,} "
              f"sents={v['sentences']:>6,} paras={v['paragraphs']:>4,} "
              f"docs={st['n_docs']:>4} "
              f"ordered={st['doc_ordered']['value']!s:5s} "
              f"units={st['unit_type']}", flush=True)
    stat["missing_repos"] = missing_repos


# ------------------------------------------------------------ parallelism
def parallelism_report() -> dict:
    def sent_ids(tb: str):
        repo = B.UD_DIR / f"UD_{tb}"
        files = B.conllu_files(repo, "test")
        scan = B.scan_structure(files)
        return scan

    ref_tb = "English-PUD"
    ref = sent_ids(ref_tb)
    ref_ids = [s.sent_id for s in ref]
    ref_set = set(ref_ids)
    ref_docs = [s.newdoc for s in ref]
    out = {"reference": ref_tb, "n_reference_sentences": len(ref_ids)}
    per_lang = {}
    for tb in OLD_PUDS + NEW_PUDS:
        repo = B.UD_DIR / f"UD_{tb}"
        if not repo.is_dir():
            continue
        scan = sent_ids(tb)
        ids = [s.sent_id for s in scan]
        same_order = ids == ref_ids
        per_lang[tb] = {
            "sentences": len(ids),
            "sent_ids_matching_english": sum(1 for i in ids if i in ref_set),
            "order_identical_to_english": same_order,
            "newdoc_markers": sum(1 for s in scan if s.newdoc),
            "newpar_markers": sum(1 for s in scan if s.newpar),
            "n_docs": (scan[-1].doc_idx + 1) if scan else 0,
            "doc_markers_aligned":
                [s.sent_id for s in scan if s.newdoc]
                == [s.sent_id for s in ref if s.newdoc],
            "first_sent_id": ids[0] if ids else None,
            "last_sent_id": ids[-1] if ids else None,
        }
    out["per_language"] = per_lang
    return out


# ------------------------------------------------------- residual symbols
def is_excluded(ch: str) -> bool:
    """letters, digits, whitespace"""
    cat = unicodedata.category(ch)
    return cat[0] == "L" or cat == "Nd" or cat[0] == "Z" or ch.isspace()


def residual_census() -> dict:
    """Per test set: residual non-letter/digit/whitespace chars in
    nopunct_all and nopunct_all_lower, by category, with top chars."""
    test_sets = sorted(
        {p.parents[2].name
         for p in (B.OUT_DIR).glob("*/test/nopunct_all/text.txt")},
    )
    out = {}
    for tb in test_sets:
        row = {}
        for variant in ("nopunct_all", "nopunct_all_lower"):
            text = (B.OUT_DIR / tb / "test" / variant /
                    "text.txt").read_text(encoding="utf-8")
            by_cat: dict[str, int] = {}
            by_char: dict[str, int] = {}
            for ch in text:
                if is_excluded(ch):
                    continue
                if ch in "\n":
                    continue
                cat = unicodedata.category(ch)
                by_cat[cat] = by_cat.get(cat, 0) + 1
                by_char[ch] = by_char.get(ch, 0) + 1
            total = sum(by_cat.values())
            top = sorted(by_char.items(), key=lambda kv: -kv[1])[:6]
            row[variant] = {
                "total_residual": total,
                "chars": len(text),
                "per_category": dict(sorted(by_cat.items())),
                "top_chars": [{"char": c, "count": n,
                               "name": unicodedata.name(c, "?"),
                               "category": unicodedata.category(c)}
                              for c, n in top],
            }
        out[tb] = row
    return out


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stat = {"provenance": {}, "splits": {}}
    build_new_puds(stat)
    stat["parallelism"] = parallelism_report()
    stat["residual_symbols"] = residual_census()
    (RESULTS_DIR / "stats_pud.json").write_text(
        json.dumps(stat, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nWrote {RESULTS_DIR / 'stats_pud.json'}")
    n_built = len(stat["splits"])
    print(f"built {n_built} new splits; parallelism table over "
          f"{len(stat['parallelism']['per_language'])} PUDs; residual "
          f"census over {len(stat['residual_symbols'])} test sets")


if __name__ == "__main__":
    main()
