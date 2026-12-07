#!/usr/bin/env python
"""Pilot go/no-go: build the training spec, dev spec and test truncation cuts.

Outputs (all under results/pilot/):
- train_spec.json  : corpus spec for scripts/train_v3.py (14 treebanks with a
  train split x 7 variants; weight = clean-train chars x variant share).
  NOTE: English-PUD, Russian-PUD, Spanish-PUD are test-only in UD 2.19, so
  "all 17 treebanks" resolves to the 14 that have a train split.
- dev_spec.json    : 13 dev splits (all with dev minus Russian-Taiga, whose
  dev set is anomalous) x variants {clean, nopunct_all_lower}, para layout.
- test_cuts.json   : per (treebank, variant) truncation of test texts to the
  boundary (paragraph end; sentence end for single-paragraph sets) closest
  to 150,000 chars (ties -> the smaller offset; no cut if the text is
  <= 150,000 chars).
- train_config.json: train_v3.py config for the pilot-aug run.
- meta_summary.json: the numbers behind the spec (sizes, shares, cut table).
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "v219"
OUT = ROOT / "results" / "pilot"

TREEBANKS = [
    "English-EWT", "English-GUM", "English-PUD",
    "French-GSD", "German-GSD", "Hindi-HDTB", "Italian-ISDT",
    "Korean-Kaist", "Polish-PDB", "Russian-PUD", "Russian-SynTagRus",
    "Russian-Taiga", "Spanish-AnCora", "Spanish-GSD", "Spanish-PUD",
    "Turkish-BOUN", "Turkish-IMST",
]

# ~half clean-type text, ~half corrupted (group share 0.5 each, split evenly
# inside each group -> clean-type variants 1/6 each, corrupted 1/8 each).
TRAIN_VARIANTS = {
    "clean":                 (1 / 6, "clean-type"),
    "clean_flat":            (1 / 6, "clean-type"),
    "lower":                 (1 / 6, "clean-type"),
    "nopunct_all_lower":     (1 / 8, "corrupted"),
    "nopunct_all_lower_flat": (1 / 8, "corrupted"),
    "nopunct_all":           (1 / 8, "corrupted"),
    "nopunct_tok":           (1 / 8, "corrupted"),
}
TEST_VARIANTS = ["clean", "nopunct_all_lower"]
LIMIT = 150_000


def read_set(tb: str, split: str, variant: str):
    d = DATA / tb / split / variant
    text = (d / "text.txt").read_text(encoding="utf-8")
    gold = set(json.loads((d / "gold.json").read_text(encoding="utf-8")))
    para = set(json.loads((d / "para.json").read_text(encoding="utf-8")))
    units = json.loads(
        (DATA / tb / split / "meta.json").read_text(encoding="utf-8")
    )["units"][variant]
    return text, gold, para, units


def rel(p: Path) -> str:
    return str(p.relative_to(ROOT))


def variant_dir(tb: str, split: str, variant: str) -> Path:
    return DATA / tb / split / variant


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    # ---- train spec: all treebanks that HAVE a train split -----------------
    train_tbs, sizes = [], {}
    for tb in TREEBANKS:
        tdir = DATA / tb / "train"
        if not tdir.is_dir():
            continue
        train_tbs.append(tb)
        sizes[tb] = len((tdir / "clean" / "text.txt").read_text(encoding="utf-8"))

    train_spec, train_meta = [], []
    for tb in train_tbs:
        for var, (share, group) in TRAIN_VARIANTS.items():
            d = variant_dir(tb, "train", var)
            train_spec.append({
                "name": f"{tb}__{var}",
                "text_path": rel(d / "text.txt"),
                "gold_path": rel(d / "gold.json"),
                "para_path": rel(d / "para.json"),
                "weight": round(sizes[tb] * share, 3),
            })
            train_meta.append({
                "treebank": tb, "variant": var, "group": group,
                "variant_share": share, "size_chars_clean_train": sizes[tb],
                "weight": sizes[tb] * share,
            })
    (OUT / "train_spec.json").write_text(
        json.dumps(train_spec, indent=1), encoding="utf-8")

    # sanity: per-group weight share must be ~0.5 over the whole spec
    gtot = {"clean-type": sum(sizes.values()) * 0.5,
            "corrupted": sum(sizes.values()) * 0.5}
    gsum = {g: 0.0 for g in gtot}
    for m in train_meta:
        gsum[m["group"]] += m["weight"]
    for g in gtot:
        assert abs(gsum[g] - gtot[g]) < 1.0, (g, gsum[g], gtot[g])

    # ---- dev spec: dev splits except Russian-Taiga ------------------------
    dev_tbs = [tb for tb in TREEBANKS
               if (DATA / tb / "dev").is_dir() and tb != "Russian-Taiga"]
    dev_spec = []
    for tb in dev_tbs:
        for var in TEST_VARIANTS:
            d = variant_dir(tb, "dev", var)
            dev_spec.append({
                "name": f"{tb}__dev__{var}",
                "text_path": rel(d / "text.txt"),
                "gold_path": rel(d / "gold.json"),
                "para_path": rel(d / "para.json"),
                "weight": 1.0,
            })
    (OUT / "dev_spec.json").write_text(
        json.dumps(dev_spec, indent=1), encoding="utf-8")

    # ---- test cuts ---------------------------------------------------------
    cuts = {}
    for tb in TREEBANKS:
        tdir = DATA / tb / "test"
        assert tdir.is_dir(), tb
        for var in TEST_VARIANTS:
            text, gold, para, units = read_set(tb, "test", var)
            n = len(text)
            rec = {
                "treebank": tb, "variant": var,
                "orig_chars": n, "orig_gold": len(gold),
                "orig_para": len(para), "orig_units": len(units),
            }
            if n <= LIMIT:
                rec.update({"cut": None, "cut_mode": "none_kept_full",
                            "kept_chars": n, "kept_gold": len(gold)})
            else:
                # Prefer a paragraph boundary within [LIMIT/2, LIMIT] (largest
                # one); paragraph structure only helps if it exists near the
                # cap (Russian-SynTagRus test's first paragraph spans ~685k
                # chars, so no paragraph end is anywhere near 150k). Fallback:
                # the largest sentence end <= LIMIT (sentence ends are dense:
                # within a few chars of the cap). Never cut ABOVE the cap.
                para_near = [p for p in para if LIMIT // 2 <= p <= LIMIT]
                if para_near:
                    cut, bmode = max(para_near), "paragraph_end"
                else:
                    sent_near = [g for g in gold if 0 < g <= LIMIT]
                    assert sent_near, (tb, var)
                    cut, bmode = max(sent_near), "sentence_end"
                assert 0 < cut < n, (tb, var, cut, n)
                kept_units = [list(u) for u in units if u[1] <= cut]
                for u in units:
                    if u[0] < cut < u[1]:           # clip the straddling unit
                        kept_units.append([u[0], cut])
                kept_units.sort()
                assert kept_units[0][0] == 0 and kept_units[-1][1] == cut
                assert all(kept_units[i][1] == kept_units[i + 1][0]
                           for i in range(len(kept_units) - 1))
                rec.update({
                    "cut": cut, "cut_mode": bmode,
                    "kept_chars": cut,
                    "kept_gold": len({g for g in gold if g < cut}),
                    "kept_para": len({p for p in para if p < cut}),
                    "kept_units": len(kept_units),
                    "dropped_chars": n - cut,
                    "dropped_gold": len(gold) - len({g for g in gold if g < cut}),
                })
            cuts[f"{tb}__{var}"] = rec
    (OUT / "test_cuts.json").write_text(
        json.dumps(cuts, indent=1), encoding="utf-8")

    # ---- train_v3 config ----------------------------------------------------
    cfg = {
        "name": "pilot-aug",
        "steps": 12000,            # 8 epochs x 1500 steps (the earlier model's budget)
        "epochs": 8,
        "batch": 8,
        "lr": 0.001,
        "weight_decay": 0.0001,
        "seed": 0,
        "threads": 4,
        "threshold": 0.5,
        "edge_frac": 0.05,
        "arch": {"dim": 16, "width": 48,
                 "dilations": [1, 2, 4, 8, 16, 32, 64]},   # RF 255 (default)
        "train": rel(OUT / "train_spec.json"),
        "dev": rel(OUT / "dev_spec.json"),
        "out_root": rel(ROOT / "results" / "runs"),
    }
    (OUT / "train_config.json").write_text(
        json.dumps(cfg, indent=1), encoding="utf-8")

    summary = {
        "train_treebanks": train_tbs,
        "train_entries": len(train_spec),
        "group_weight_share": {g: gsum[g] / sum(gsum.values()) for g in gsum},
        "sizes_chars_clean_train": sizes,
        "dev_treebanks": dev_tbs,
        "dev_entries": len(dev_spec),
        "test_sets": len(cuts),
        "truncated": [k for k, v in cuts.items() if v["cut"] is not None],
        "cut_table": [
            {"treebank": v["treebank"], "variant": v["variant"],
             "orig_chars": v["orig_chars"], "cut": v["cut"],
             "kept_chars": v["kept_chars"], "cut_mode": v["cut_mode"],
             "dropped_gold": v.get("dropped_gold", 0)}
            for v in cuts.values()
        ],
    }
    (OUT / "meta_summary.json").write_text(
        json.dumps(summary, indent=1), encoding="utf-8")

    print(f"train spec: {len(train_spec)} entries over {len(train_tbs)} treebanks")
    for g in gsum:
        print(f"  {g}: weight share {gsum[g] / sum(gsum.values()):.4f}")
    print(f"dev spec: {len(dev_spec)} entries over {len(dev_tbs)} treebanks")
    print(f"test sets: {len(cuts)}")
    for v in cuts.values():
        if v["cut"] is not None:
            print(f"  TRUNC {v['treebank']:>18} {v['variant']:<18} "
                  f"{v['orig_chars']:>8} -> {v['kept_chars']:>7} "
                  f"({v['cut_mode']}, dropped_gold {v['dropped_gold']})")


if __name__ == "__main__":
    main()
