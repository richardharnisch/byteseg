"""Probe: how many FineWeb-2 web documents the decontamination index drops
for the character-unit languages (D12), and why. Prints counts and hit
statistics only - never benchmark text. Light job: 1 thread.

usage: envs/corpus/bin/python -I probe.py <repo> <index_dir> <out.json> <lang:n_docs>...
"""
import json
import sys
import time
from collections import Counter
from pathlib import Path

repo = Path(sys.argv[1])
sys.path.insert(0, str(repo / "src"))
sys.path.insert(0, str(repo / "scripts" / "corpus"))
from microsplit import corpus  # noqa: E402
import sample  # noqa: E402  (fw2_stream, same as the sampler)

index = corpus.DecontamIndex(Path(sys.argv[2]))
out = {"index_dir": sys.argv[2], "langs": {}}
for spec in sys.argv[4:]:
    lang, n = spec.split(":")
    n = int(n)
    cfg = corpus.FW2_CONFIG[lang]
    t0 = time.time()
    reasons = Counter()
    hits_hist = Counter()
    frac = []
    chars_total = chars_kept = 0
    seen = 0
    for doc in sample.fw2_stream(cfg, None):
        text, _pb = corpus.apply_newline_policy(doc["text"], lang)
        if len(text) < 200:
            continue
        seen += 1
        m = index.measure(text, lang)
        reasons[m["reason"] or "kept"] += 1
        chars_total += len(text)
        if not m["contaminated"]:
            chars_kept += len(text)
        h = m["ngram_hits"]
        hits_hist["0" if h == 0 else "1" if h == 1 else "2-4" if h < 5 else "5-19" if h < 20 else "20+"] += 1
        if m["ngram_total"]:
            frac.append(h / m["ngram_total"])
        if seen >= n:
            break
    frac.sort()
    out["langs"][lang] = {
        "config": cfg, "docs": seen, "reasons": dict(reasons),
        "ngram_hit_docs_hist": dict(hits_hist),
        "hit_fraction_p50_p90_p99": [frac[int(q * (len(frac) - 1))] for q in (0.5, 0.9, 0.99)] if frac else None,
        "chars_kept_share": round(chars_kept / max(1, chars_total), 4),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(lang, json.dumps(out["langs"][lang]), flush=True)
Path(sys.argv[3]).write_text(json.dumps(out, indent=1))
