#!/usr/bin/env python
"""Cuts for the advisor-review follow-up (dev threshold tuning + case control).

Writes (all under results/pilot/):
- dev_cuts.json: for the 13 treebanks with a dev split (Russian-Taiga dev
  excluded - anomalous per the pilot instruction), cap each dev text at its
  first 60,000 characters at a paragraph/sentence boundary. Conditions:
  clean, nopunct_all_lower, nopunct_all. Same boundary rule as the pilot
  (results/pilot/test_cuts.json): keep whole if <= LIMIT; else cut at the
  largest paragraph end within [LIMIT/2, LIMIT]; else at the largest gold
  sentence end <= LIMIT. Never above the cap.
- cuts_nopunct_all.json: pilot rule (LIMIT=150,000) applied to the test
  splits in variant nopunct_all (punctuation removed, case kept).
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "v219"
OUT = ROOT / "results" / "pilot"

TREEBANKS_17 = [
    "English-EWT", "English-GUM", "English-PUD",
    "French-GSD", "German-GSD", "Hindi-HDTB", "Italian-ISDT",
    "Korean-Kaist", "Polish-PDB", "Russian-PUD", "Russian-SynTagRus",
    "Russian-Taiga", "Spanish-AnCora", "Spanish-GSD", "Spanish-PUD",
    "Turkish-BOUN", "Turkish-IMST",
]
DEV_TBS = [tb for tb in TREEBANKS_17
           if (DATA / tb / "dev").is_dir() and tb != "Russian-Taiga"]
CONDITIONS = ["clean", "nopunct_all_lower", "nopunct_all"]
DEV_LIMIT = 60_000
TEST_LIMIT = 150_000


def read_set(tb: str, split: str, variant: str):
    d = DATA / tb / split / variant
    text = (d / "text.txt").read_text(encoding="utf-8")
    gold = set(json.loads((d / "gold.json").read_text(encoding="utf-8")))
    para = set(json.loads((d / "para.json").read_text(encoding="utf-8")))
    units = json.loads(
        (DATA / tb / split / "meta.json").read_text(encoding="utf-8")
    )["units"][variant]
    return text, gold, para, units


def pilot_cut(text, gold, para, limit):
    """Pilot rule (scripts/pilot/build_pilot_meta.py): whole if <= limit;
    else largest paragraph end in [limit/2, limit]; else largest sentence
    end <= limit. Returns (cut, mode) or (None, "none_kept_full")."""
    n = len(text)
    if n <= limit:
        return None, "none_kept_full"
    para_near = [p for p in para if limit // 2 <= p <= limit]
    if para_near:
        return max(para_near), "paragraph_end"
    sent_near = [g for g in gold if 0 < g <= limit]
    assert sent_near, "no sentence end below the cap"
    return max(sent_near), "sentence_end"


def make_cut_record(tb, split, variant, limit):
    text, gold, para, units = read_set(tb, split, variant)
    n = len(text)
    cut, mode = pilot_cut(text, gold, para, limit)
    rec = {"treebank": tb, "split": split, "variant": variant,
           "orig_chars": n, "orig_gold": len(gold),
           "orig_para": len(para), "orig_units": len(units),
           "cut": cut, "cut_mode": mode}
    if cut is not None:
        assert 0 < cut < n
        kept_units = [list(u) for u in units if u[1] <= cut]
        kept_units += [[u[0], cut] for u in units if u[0] < cut < u[1]]
        kept_units.sort()
        assert kept_units[0][0] == 0 and kept_units[-1][1] == cut
        assert all(kept_units[i][1] == kept_units[i + 1][0]
                   for i in range(len(kept_units) - 1))
        kept_gold = {g for g in gold if g < cut}
        rec.update({"kept_chars": cut, "kept_gold": len(kept_gold),
                    "kept_para": len({p for p in para if p < cut}),
                    "kept_units": len(kept_units),
                    "dropped_chars": n - cut,
                    "dropped_gold": len(gold) - len(kept_gold)})
    else:
        rec.update({"kept_chars": n, "kept_gold": len(gold)})
    return rec


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    dev_cuts = {}
    for tb in DEV_TBS:
        for var in CONDITIONS:
            key = f"{tb}__dev__{var}"
            dev_cuts[key] = make_cut_record(tb, "dev", var, DEV_LIMIT)
    (OUT / "dev_cuts.json").write_text(
        json.dumps(dev_cuts, indent=1), encoding="utf-8")

    case_cuts = {}
    for tb in TREEBANKS_17:
        key = f"{tb}__test__nopunct_all"
        case_cuts[key] = make_cut_record(tb, "test", "nopunct_all", TEST_LIMIT)
    (OUT / "cuts_nopunct_all.json").write_text(
        json.dumps(case_cuts, indent=1), encoding="utf-8")

    print(f"dev cuts: {len(dev_cuts)} records over {len(DEV_TBS)} treebanks "
          f"x {len(CONDITIONS)} conditions (cap {DEV_LIMIT})")
    for k, v in dev_cuts.items():
        print(f"  {k}: {v['orig_chars']:>8} -> {v['kept_chars']:>6} "
              f"({v['cut_mode']})")
    print(f"case cuts: {len(case_cuts)} test records (cap {TEST_LIMIT})")
    for k, v in case_cuts.items():
        if v["cut"] is not None:
            print(f"  TRUNC {k}: {v['orig_chars']:>8} -> {v['kept_chars']:>7} "
                  f"({v['cut_mode']}, dropped_gold {v['dropped_gold']})")


if __name__ == "__main__":
    main()
