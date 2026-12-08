#!/usr/bin/env python
"""Build the Chinese and Japanese clean speed slices (Q30 deliverable C).

The 10 existing slices (results/speed/bench_texts, built by
scripts/speed/build_bench_text.py) come from data/v219/<tb>/test/clean/
text.txt - the clean text built from the UD 2.19 test conllu by
scripts/build_v219.py's builder (microsplit.ud_text.build_from_conllu,
wrap=False) and cut with common_speed.compute_slice (first ~20,000 chars;
paragraph boundary in the last 1,000 chars, else last whitespace).

data/v219 has no Chinese or Japanese treebanks, so the zh/ja slices are
built here from the pinned UD v2.13 test conllu (the sateval external
data) through the SAME two code paths: the same conllu->text builder and
the same cut rule, giving the same ~20k size per slice.

These slices are TIMING INPUTS ONLY (BRIEF section 4: per-script
throughput).  Like the other 10, they are cut from benchmark test text,
but no accuracy number is ever computed from them: no gold labels are
recorded here, and no model evaluation runs on them.  bench10clean stays
byte-identical (nothing existing is touched); the new set is
bench12clean = the 10 + Chinese-GSDSimp__clean + Japanese-GSD__clean.

Output: results/speed/bench_texts/<tb>__clean.txt (new files only)
        results/speed2/bench12.json (metadata; results/speed/bench_text.json
        is NOT modified - it belongs to the earlier speed work package)
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common2 as c2  # noqa: E402

c2.ensure_src()

# reuse the bench_texts build path: the cut rule lives in common_speed
sys.path.insert(0, str(c2.ROOT / "scripts" / "speed"))
from common_speed import compute_slice  # noqa: E402

UD_V213 = c2.ROOT / "data" / "sateval" / "external" / "ud" / "v2.13"

# (slice treebank name, UD v2.13 treebank dir, test conllu, language)
CJK = [
    ("Chinese-GSDSimp", "UD_Chinese-GSDSimp", "zh_gsdsimp-ud-test.conllu", "zh"),
    ("Japanese-GSD", "UD_Japanese-GSD", "ja_gsd-ud-test.conllu", "ja"),
]


def sha256_of_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    from microsplit import ud_text

    c2.SCRIPT_OF.update({"zh": "CJK", "ja": "CJK"})  # module-level for callers
    records = {}
    for tb_name, tb_dir, conllu, lang in CJK:
        src = UD_V213 / tb_dir / conllu
        if not src.is_file():
            raise SystemExit(f"missing source conllu: {src}")
        # the SAME conllu->clean-text builder as data/v219's clean variant
        # (scripts/build_v219.py: build_from_conllu(files, wrap=False))
        built = ud_text.build_from_conllu([src], wrap=False)
        text = built.text
        cut, mode = compute_slice(text)
        sliced = text[:cut]
        key = f"{tb_name}__clean"
        out = c2.SPEED / "bench_texts" / f"{key}.txt"
        if out.exists():
            raise SystemExit(
                f"refusing to overwrite {out} (existing slices are frozen)")
        out.write_text(sliced, encoding="utf-8")
        # sanity counts only (like build_bench_text.py's); NO gold labels are
        # recorded - these slices are timing inputs, never evaluations
        gold_n = sum(1 for g in built.gold if g < cut)
        records[key] = {
            "treebank": tb_name, "lang": lang, "variant": "clean",
            "source_conllu": str(src.relative_to(c2.ROOT)),
            "origin_chars": len(text), "cut": cut, "cut_mode": mode,
            "chars": len(sliced),
            "sentence_ends_in_slice": gold_n,
            "slice_file": str(out.relative_to(c2.ROOT)),
            "sha256": sha256_of_file(out),
        }
        print(f"{key}: cut {cut} ({mode}) chars {len(sliced)} "
              f"sentences {gold_n} sha256 {records[key]['sha256'][:12]}",
              flush=True)

    doc = {
        "note": ("Chinese and Japanese clean speed slices (Q30 deliverable "
                  "C): timing inputs only, never used for accuracy; built "
                  "from the pinned UD v2.13 test conllu through the SAME "
                  "builder (microsplit.ud_text.build_from_conllu, "
                  "wrap=False) and the SAME cut rule "
                  "(common_speed.compute_slice, ~20k chars) as the 10 "
                  "existing slices; bench10clean is unchanged"),
        "records": records,
    }
    c2.dump_json(c2.OUT / "bench12.json", doc)
    total12 = sum(records[k]["chars"] for k in records)
    ten = sum(len(c2.read_slice(f"{tb}__clean")) for tb in c2.TREEBANKS10)
    print(f"bench12clean total chars: {ten + total12:,} "
          f"(bench10clean {ten:,} + CJK {total12:,})")
    print(f"wrote {c2.OUT / 'bench12.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
