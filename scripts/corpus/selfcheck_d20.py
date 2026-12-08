"""B8: D20 self-check; B9: sacrene coverage by the v2 index. Counts only.
usage: python -I selfcheck.py <repo> <index_dir> <out.json>
"""
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

repo = Path(sys.argv[1])
sys.path.insert(0, str(repo / "src"))
from microsplit import corpus as C  # noqa: E402

idx = C.DecontamIndex(Path(sys.argv[2]))
ev = repo / "data" / "sateval" / "evalsets"
FILL = {"th": "ข้อความอื่นที่ไม่เกี่ยวข้องกับเรื่องนี้ " * 6,
        "km": "Lorem ipsum dolor sit amet consectetur adipiscing elit " * 4,
        "my": "Lorem ipsum dolor sit amet consectetur adipiscing elit " * 4}
out = {"B8": {}, "B9": {}}
L = C.NGRAM_RUN_MIN + C.DecontamIndex.NGRAM_N - 1   # 38
for lang in ("th", "km", "my"):
    for f in sorted(glob.glob(str(ev / lang / "*.jsonl"))):
        sents = [json.loads(x) for x in open(f, encoding="utf-8") if x.strip()]
        sents = [s for s in sents if isinstance(s, str)]
        c = defaultdict(int)
        for s in sents:
            norm = C.normalize_eval_text(s)
            cls = "long" if len(norm) >= L else "short"
            c[cls] += 1
            emb = idx.measure(FILL[lang] + s + " " + FILL[lang], lang)
            if emb["contaminated"]:
                c[cls + "_flag_embedded"] += 1
            if cls == "short":
                alone = idx.measure(s, lang)
                if alone["contaminated"]:
                    c["short_flag_standalone"] += 1
        out["B8"][f"{lang}/{Path(f).name}"] = dict(c)
        print("B8", lang, Path(f).name, dict(c), flush=True)
def cover(path):
    sents = [json.loads(x) for x in open(path, encoding="utf-8") if x.strip()]
    sents = [s if isinstance(s, str) else " ".join(map(str, s)) for s in sents]
    hs = np.asarray([C.hash64(C.normalize_eval_text(s)) for s in sents],
                    dtype=np.uint64)
    return idx._contains(idx.sentence_hashes, hs)


agg = defaultdict(lambda: np.zeros(4, dtype=np.int64))
for f in sorted(glob.glob(str(ev / "*" / "*-corrupted-asr-sacrene.jsonl"))):
    lang = Path(f).parent.name
    ds = Path(f).name.split("-corrupted")[0]
    sac = cover(f)
    mos_p = ev / lang / f"{ds}-corrupted-asr-mosesne.jsonl"
    cln_p = ev / lang / f"{ds}.jsonl"
    mos = cover(mos_p) if mos_p.exists() else None
    cln = cover(cln_p) if cln_p.exists() else None
    row = {"n": int(len(sac)), "sacrene_in": int(sac.sum())}
    if mos is not None and len(mos) == len(sac):
        row["mosesne_in"] = int(mos.sum())
        # sacrene form unindexed although the aligned mosesne or clean form is
        any_other = mos.copy()
        if cln is not None and len(cln) == len(sac):
            any_other |= cln
        row["sacrene_new_unindexed_but_aligned_indexed"] = int((~sac & any_other).sum())
    out["B9"][f"{lang}/{Path(f).name}"] = row
    a = agg[lang]
    a += [row["n"], row["sacrene_in"], row.get("mosesne_in", 0),
          row.get("sacrene_new_unindexed_but_aligned_indexed", 0)]
Path(sys.argv[3]).write_text(json.dumps(out, indent=1))
rows = sorted(((int(v[3]), l, int(v[0]), int(v[1]), int(v[2])) for l, v in agg.items()), reverse=True)[:12]
print("B9 most sacrene sentences unindexed while their aligned form is indexed "
      "(count, lang, n, sacrene_in, mosesne_in):", rows)
tot = sum(agg.values())
print("B9 total n, sacrene_in, mosesne_in, gap:", [int(x) for x in tot])
