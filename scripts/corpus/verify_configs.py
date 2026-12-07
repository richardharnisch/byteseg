#!/usr/bin/env python
"""Verify the language map against live Hugging Face / HPLT metadata.

Task 1 of the Phase 0 data pipeline (PLAN.md item 4): for every one of
SaT's 85 languages, check that the mapped FineWeb-2 config (ISO 639-3 +
script), HPLT v3 code and Wikipedia config exist, and record the published
size per language (rows / bytes). Downloads are metadata only (dataset
cards, per-config size JSON, the FineWeb-2 language-distribution CSV, the
HPLT manifest): about 2.5 MB total, cached in data/corpus/meta/.

Output: results/corpus/config_sizes.json plus a printed table. Tiny
languages (where FineWeb-2 + HPLT cannot comfortably fill even the low
tier budget) are marked and their top-up sources (Wikipedia 20231101,
MADLAD-400 audit-table counts) are recorded.

Run (light job, <= 2 threads):
  envs/corpus/bin/python scripts/corpus/verify_configs.py
"""

from __future__ import annotations

import csv
import io
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from microsplit import corpus  # noqa: E402

META_DIR = ROOT / "data" / "corpus" / "meta"
OUT_JSON = ROOT / "results" / "corpus" / "config_sizes.json"

# MADLAD-400 clean-split document counts for tiny SaT languages, from the
# dataset card audit table (verified 26 Nov 2026; research note
# distillation_corpora.md, Key Question 2). Used only as top-up proposals.
MADLAD_DOCS = {
    "ha": 173_485, "ig": 54_410, "xh": 53_672, "yo": 52_067, "zu": 53_809,
    "ceb": 66_164, "jv": 69_473, "km": 285_740, "my": 172_401, "ku": 218_850,
    "ps": 252_888, "gd": 94_275, "fy": 210_025, "ga": 285_999, "cy": 430_719,
    "is": 1_560_913, "mt": 265_388, "mg": 115_387, "si": 349_220,
    "eo": 259_971, "la": 319_178, "yi": 64_949, "te": 1_682_441,
}

URLS = {
    "fw2_size.json": (
        "https://datasets-server.huggingface.co/size?dataset=HuggingFaceFW/fineweb-2"
    ),
    "fw2_langdist.csv": (
        "https://raw.githubusercontent.com/huggingface/fineweb-2/main/"
        "fineweb2-language-distribution.csv"
    ),
    "fw2_info.json": "https://huggingface.co/api/datasets/HuggingFaceFW/fineweb-2",
    "fw2_refs.json": (
        "https://huggingface.co/api/datasets/HuggingFaceFW/fineweb-2/refs"
    ),
    "fineweb_size.json": (
        "https://datasets-server.huggingface.co/size?dataset=HuggingFaceFW/fineweb"
    ),
    "fineweb_info.json": (
        "https://huggingface.co/api/datasets/HuggingFaceFW/fineweb"
    ),
    "hplt3_manifest.jsonl": (
        "https://data.hplt-project.org/three/sorted/manifest.json"
    ),
    "wiki_size.json": (
        "https://datasets-server.huggingface.co/size?dataset=wikimedia/wikipedia"
    ),
}


def _ratio(dist: dict, key: str) -> float | None:
    v = dist.get(key)
    return float(v) if v not in (None, "", "-") else None


def fetch(name: str, force: bool = False) -> bytes:
    META_DIR.mkdir(parents=True, exist_ok=True)
    path = META_DIR / name
    if path.exists() and not force:
        return path.read_bytes()
    req = urllib.request.Request(
        URLS[name], headers={"User-Agent": "sat-cascade-corpus-check/0.1"}
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        data = r.read()
    tmp = path.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.rename(path)
    print(f"fetched {name}: {len(data):,} bytes")
    return data


def main() -> int:
    fw2_size = json.loads(fetch("fw2_size.json"))
    fw2_info = json.loads(fetch("fw2_info.json"))
    fw2_refs = json.loads(fetch("fw2_refs.json"))
    fw_size = json.loads(fetch("fineweb_size.json"))
    fw_info = json.loads(fetch("fineweb_info.json"))
    wiki_size = json.loads(fetch("wiki_size.json"))

    fw2_configs = {c["config"]: c for c in fw2_size["size"]["configs"]}
    fw2_card_configs = {
        c["config_name"] for c in fw2_info["cardData"]["configs"]
    }
    assert set(fw2_configs) <= fw2_card_configs, "hub API and viewer disagree"

    fw_configs = {c["config"]: c for c in fw_size["size"]["configs"]}
    wiki_configs = {c["config"]: c for c in wiki_size["size"]["configs"]}

    # FineWeb-2 per-language table (train split rows)
    fw2_rows = {}
    for row in csv.DictReader(io.StringIO(fetch("fw2_langdist.csv").decode())):
        if row["split"] == "train":
            fw2_rows[row["subset"]] = row

    # HPLT v3 manifest (jsonl)
    hplt = {}
    for line in fetch("hplt3_manifest.jsonl").decode().splitlines():
        e = json.loads(line)
        hplt[e["name"]] = e

    missing: list[str] = []
    table: dict[str, dict] = {}
    for lang in corpus.SAT_LANGUAGES:
        entry = {
            "sat": lang,
            "tier": corpus.TIERS[lang],
            "budget_chars": corpus.tier_budget(lang),
            "no_whitespace": lang in corpus.NO_WHITESPACE,
        }
        if lang == "en":
            entry["fineweb"] = {
                "config": "sample-10BT",
                "num_rows": fw_configs["sample-10BT"]["num_rows"],
                "parquet_bytes": fw_configs["sample-10BT"][
                    "num_bytes_parquet_files"
                ],
                "revision": fw_info["sha"],
            }
            entry["fw2"] = None
        else:
            cfg = corpus.FW2_CONFIG[lang]
            # Existence is checked against the dataset card's configs list
            # (hub API cardData) and the official language-distribution CSV;
            # the datasets-server size endpoint does not index every huge
            # config (spa_Latn and tur_Latn were missing from it on
            # 26 Nov 2026 although both exist - verified in the CSV).
            exists = cfg in fw2_card_configs
            dist = fw2_rows.get(cfg, {})
            if dist:
                exists = exists or True
            if not exists:
                missing.append(f"FW2 {lang}->{cfg}")
            entry["fw2"] = {
                "config": cfg,
                "exists": exists,
                "in_viewer_index": cfg in fw2_configs,
                "num_rows_train": int(dist["documents"]) if dist else None,
                "words_train": int(dist["words"]) if dist else None,
                "utf8_bytes_train": int(dist["utf8_bytes"]) if dist else None,
                "parquet_bytes_train": int(dist["parquet_bytes"]) if dist else None,
                "bible_ratio": _ratio(dist, "bible_ratio"),
                "wiki_ratio": _ratio(dist, "wiki_ratio"),
                "extras": [c for c in corpus.FW2_EXTRA.get(lang, ())],
            }
            for c in corpus.FW2_EXTRA.get(lang, ()):
                if c not in fw2_card_configs and c not in fw2_rows:
                    missing.append(f"FW2-extra {lang}->{c}")
            entry["hplt"] = {}
            for c in corpus.HPLT_CODES.get(lang, ()):
                if c not in hplt:
                    # informational: HPLT v3 has 198 languages and lacks
                    # e.g. fry_Latn (fy) and lat_Latn (la); FineWeb-2 still
                    # covers the language.
                    entry["hplt"][c] = None
                else:
                    entry["hplt"][c] = {
                        "documents": hplt[c]["documents"],
                        "characters": hplt[c]["characters"],
                        "tokens": hplt[c]["tokens"],
                        "segments": hplt[c]["segments"],
                    }
            wcfg = corpus.WIKI_CONFIG[lang]
            if wcfg not in wiki_configs:
                missing.append(f"wiki {lang}->{wcfg}")
            entry["wiki"] = {
                "config": wcfg,
                "exists": wcfg in wiki_configs,
                "num_rows": wiki_configs.get(wcfg, {}).get("num_rows"),
                "parquet_bytes": wiki_configs.get(wcfg, {}).get(
                    "num_bytes_parquet_files"
                ),
            }
        table[lang] = entry

    # availability: approx chars from FineWeb-2 utf8 bytes (upper bound of
    # chars for non-Latin scripts: 1 utf8 byte >= 1 char) + HPLT characters
    tiny_threshold = 3 * corpus.TIER_LOW_MAX  # cannot fill low tier 3x over
    for lang, entry in table.items():
        fw2_b = (entry["fw2"] or {}).get("utf8_bytes_train") if entry["fw2"] else None
        hplt_chars = sum(
            (v or {}).get("characters", 0) for v in entry.get("hplt", {}).values()
        ) if entry.get("hplt") else 0
        avail = (fw2_b or 0) + hplt_chars
        entry["approx_available_chars"] = avail
        entry["tiny"] = bool(entry["tier"] == "low" and avail < tiny_threshold)
        if entry["tiny"]:
            entry["topup"] = {
                "madlad400_clean_docs": MADLAD_DOCS.get(lang),
                "note": (
                    "stack Wikipedia 20231101 + MADLAD-400 clean "
                    "(accepting bible/jw-heavy content flagged by its audit) "
                    "per distillation_corpora.md Step 1.3"
                ),
            }
    # English: FineWeb sample-10BT is effectively unbounded vs its budget
    table["en"]["approx_available_chars"] = None
    table["en"]["tiny"] = False

    meta = {
        "fetched_at_urls": URLS,
        "fw2_revision": fw2_info["sha"],
        "fw2_branches": [b["name"] for b in fw2_refs["branches"]],
        "fineweb_revision": fw_info["sha"],
        "fw2_configs_total": len(fw2_configs),
        "hplt_languages_total": len(hplt),
        "wiki_configs_total": len(wiki_configs),
        "tiny_threshold_chars": tiny_threshold,
        "languages": table,
        "missing": missing,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(meta, indent=1), encoding="utf-8")

    # report
    print(f"\nchecked {len(table)} SaT languages")
    print(f"FineWeb-2 revision {fw2_info['sha']} branches "
          f"{[b['name'] for b in fw2_refs['branches']]}")
    if missing:
        print("MISSING CONFIGS:")
        for m in missing:
            print("  -", m)
        return 1
    print("all mapped configs exist\n")
    hdr = (
        f"{'lang':5} {'tier':4} {'budget':>9} {'fw2 cfg':12} "
        f"{'fw2 rows':>12} {'fw2 utf8':>12} {'hplt chars':>14} "
        f"{'wiki rows':>9} tiny"
    )
    print(hdr)
    for lang in corpus.SAT_LANGUAGES:
        e = table[lang]
        if e["fw2"]:
            cfg = e["fw2"]["config"]
            rows = f"{e['fw2']['num_rows_train']:,}"
            utf8 = f"{e['fw2']['utf8_bytes_train']:,}"
        else:
            cfg = "fineweb:sample-10BT"
            rows = f"{e['fineweb']['num_rows']:,}"
            utf8 = "-"
        hplt_c = sum(
            (v or {}).get("characters", 0) for v in e.get("hplt", {}).values()
        ) if e.get("hplt") else 0
        wr = e.get("wiki", {}).get("num_rows") if e.get("wiki") else None
        print(
            f"{lang:5} {e['tier']:4} {e['budget_chars']:>9,} {cfg:12} "
            f"{rows:>12} {utf8:>12} {hplt_c:>14,} "
            f"{(str(wr) if wr else '-'):>9} {'TINY' if e['tiny'] else ''}"
        )
    tiny = [lang for lang, e in table.items() if e["tiny"]]
    print("\ntiny languages (FW2+HPLT < 3x low-tier budget):", tiny or "none")
    print(f"wrote {OUT_JSON}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
