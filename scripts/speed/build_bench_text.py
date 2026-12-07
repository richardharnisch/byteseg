#!/usr/bin/env python
"""Build the fixed multilingual benchmark text (task spec, measurement 0).

For each of the 10 test sets x {clean, nopunct_all_lower}: take the first
~20,000 characters of data/v219/<tb>/test/<variant>/text.txt, cut at the
project's cut rule (paragraph boundary within the last 1,000 chars, else
after the last whitespace <= 20,000; scripts/baselines/common.py:load_slice).
Exact cuts are recorded.  The cut slices are saved to
results/speed/bench_texts/<tb>__<variant>.txt so every speed script times
byte-identical text.

Also records gold/para/units restricted to the cut (sanity counts only; the
accuracy scripts rebuild them with microsplit.probes.load_set).

Output: results/speed/bench_text.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_speed import (DATA, LANGS, OUT, TEXTS_DIR, VARIANTS,  # noqa: E402
                          TREEBANKS10, compute_slice, dump_json, ensure_src)

ensure_src()


def main() -> None:
    TEXTS_DIR.mkdir(parents=True, exist_ok=True)
    records = {}
    for tb in TREEBANKS10:
        for var in VARIANTS:
            d = DATA / tb / "test" / var
            text = (d / "text.txt").read_text(encoding="utf-8")
            cut, mode = compute_slice(text)
            sliced = text[:cut]
            key = f"{tb}__{var}"
            (TEXTS_DIR / f"{key}.txt").write_text(sliced, encoding="utf-8")

            gold_all = set(json.loads(
                (d / "gold.json").read_text(encoding="utf-8")))
            para_all = set(json.loads(
                (d / "para.json").read_text(encoding="utf-8")))
            units_all = json.loads(
                (DATA / tb / "test" / "meta.json").read_text(
                    encoding="utf-8"))["units"][var]
            gold = {g for g in gold_all if g < cut}
            para = {p for p in para_all if p < cut}
            units = [u for u in units_all if u[1] <= cut]
            units += [[u[0], cut] for u in units_all if u[0] < cut < u[1]]
            units.sort()
            # partition sanity (metrics2.counts_per_unit requirements)
            assert units[0][0] == 0, key
            assert all(units[i][1] == units[i + 1][0]
                       for i in range(len(units) - 1)), key
            assert units[-1][1] == cut, key
            assert gold, f"{key}: empty gold after cut"
            records[key] = {
                "treebank": tb, "lang": LANGS[tb], "variant": var,
                "origin_chars": len(text), "cut": cut, "cut_mode": mode,
                "chars": cut,
                "gold_n": len(gold), "para_n": len(para),
                "units_n": len(units), "unit_type": json.loads(
                    (DATA / tb / "test" / "meta.json").read_text(
                        encoding="utf-8"))["unit_type"],
                "slice_file": str((TEXTS_DIR / f"{key}.txt")
                                  .relative_to(OUT)),
            }
            print(f"{key}: cut {cut} ({mode}) chars {cut} "
                  f"gold {len(gold)} para {len(para)} units {len(units)}",
                  flush=True)
    doc = {
        "rule": ("first ~20000 chars; cut at last '\\n\\n' fully inside the "
                 "limit if within the last 1000 chars, else after the last "
                 "whitespace char <= 20000 (scripts/baselines/common.py:"
                 "load_slice); gold/para/units restricted to < cut; a "
                 "whitespace-mode cut leaves one trailing fragment whose "
                 "gold end (>= cut) is excluded, as intended"),
        "limit": 20000,
        "time_text": ["English-EWT__clean", "Korean-Kaist__clean"],
        "sub12_text": ["Russian-SynTagRus__clean"],
        "records": records,
    }
    dump_json(OUT / "bench_text.json", doc)
    tot = sum(r["chars"] for r in records.values())
    print(f"total benchmark chars: {tot} over {len(records)} slices")


if __name__ == "__main__":
    main()
