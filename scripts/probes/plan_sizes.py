#!/usr/bin/env python
"""Plan the full probe extraction: exact char volumes per split/variant.

No models loaded; pure CPU candidate counting.  For train, runs the same
seeded window selection the extraction will use (identical caps), so the
char volumes are exact; dev uses the 60k pilot cut rule; test uses the
pilot's kept test chars (from results/pilot/test_cuts.json).

Writes results/probes/plan.json.  Used with the smoke run's measured
chars/s to estimate the full run before launching it.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from microsplit import probes  # noqa: E402

DATA = ROOT / "data" / "v219"
OUT = ROOT / "results" / "probes"
PILOT = ROOT / "results" / "pilot"

TRAIN_TBS = [
    "English-EWT", "English-GUM", "French-GSD", "German-GSD", "Hindi-HDTB",
    "Italian-ISDT", "Korean-Kaist", "Polish-PDB", "Russian-SynTagRus",
    "Russian-Taiga", "Spanish-AnCora", "Spanish-GSD", "Turkish-BOUN",
    "Turkish-IMST",
]
DEV_TBS = [
    "English-EWT", "English-GUM", "French-GSD", "German-GSD", "Hindi-HDTB",
    "Italian-ISDT", "Korean-Kaist", "Polish-PDB", "Russian-SynTagRus",
    "Spanish-AnCora", "Spanish-GSD", "Turkish-BOUN", "Turkish-IMST",
]
DEV_LIMIT = 60_000
SEED_ROOT = 123456


def main() -> None:
    out = {"train": {}, "dev": {}, "test": {}}
    totals = {}
    for var in ("nopunct_all_lower", "clean"):
        chars = 0
        for tb in TRAIN_TBS:
            text, gold, para, _ = probes.load_set(DATA, tb, "train", var)
            seed = probes.stable_seed("train-windows", SEED_ROOT, tb, var)
            sel, stats = probes.train_window_plan(
                text, gold, para, window_chars=probes.TRAIN_WINDOW,
                want_cand=probes.TRAIN_CAP_CAND,
                want_pos=probes.TRAIN_CAP_POS, seed=seed)
            c = sum(e - s for s, e in sel)
            out["train"][f"{tb}__{var}"] = {
                "chars": c, **stats}
            chars += c
        totals[f"train__{var}"] = chars

        chars = 0
        for tb in DEV_TBS:
            text, gold, para, _ = probes.load_set(DATA, tb, "dev", var)
            cut, mode, kept = probes.compute_cut(text, gold, para, DEV_LIMIT)
            out["dev"][f"{tb}__{var}"] = {"cut": cut, "cut_mode": mode,
                                          "chars": kept if cut else len(text)}
            chars += kept if cut else len(text)
        totals[f"dev__{var}"] = chars

    cuts = json.loads((PILOT / "test_cuts.json").read_text(encoding="utf-8"))
    for var in ("nopunct_all_lower", "clean"):
        chars = 0
        for k, rec in cuts.items():
            if not k.endswith(f"__{var}"):
                continue
            out["test"][k] = {"chars": rec["cut"] or rec["orig_chars"]}
            chars += rec["cut"] or rec["orig_chars"]
        totals[f"test__{var}"] = chars

    doc = {"per_set": out, "totals": totals,
           "grand_total_one_encoder": sum(totals.values())}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "plan.json").write_text(json.dumps(doc, indent=1),
                                  encoding="utf-8")
    print(json.dumps(totals, indent=1))
    print(f"grand total per encoder: "
          f"{doc['grand_total_one_encoder']:,} chars")


if __name__ == "__main__":
    main()
