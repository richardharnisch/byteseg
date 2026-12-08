"""Probe 2: for character-unit languages, the longest run of consecutive
13-gram windows of a web document that hit the decontamination index
(a run of r windows = a substring of r+12 characters whose every 13-gram
occurs in the benchmark). Drop rates per run threshold. Counts only,
never benchmark text. Light job: 1 thread.

usage: envs/corpus/bin/python -I probe2.py <repo> <index_dir> <out.json> <lang:n_docs>...
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

repo = Path(sys.argv[1])
sys.path.insert(0, str(repo / "src"))
sys.path.insert(0, str(repo / "scripts" / "corpus"))
from microsplit import corpus  # noqa: E402
import sample  # noqa: E402

THRESH = [1, 2, 6, 13, 26, 38, 50, 88]
index = corpus.DecontamIndex(Path(sys.argv[2]))
out = {"index_dir": sys.argv[2], "thresholds_windows": THRESH, "langs": {}}


def max_run(b: np.ndarray) -> int:
    if not b.any():
        return 0
    x = np.concatenate([[0], b.astype(np.int8), [0]])
    d = np.diff(x)
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1)
    return int((ends - starts).max())


for spec in sys.argv[4:]:
    lang, n = spec.split(":")
    n = int(n)
    t0 = time.time()
    runs, lens, sent_hit = [], [], []
    for doc in sample.fw2_stream(corpus.FW2_CONFIG[lang], None):
        text, _pb = corpus.apply_newline_policy(doc["text"], lang)
        if len(text) < 200:
            continue
        norm = corpus.normalize_eval_text(text)
        grams = corpus.ngrams(norm, lang, index.NGRAM_N)
        if grams:
            g = np.asarray([corpus.hash64(x) for x in grams], dtype=np.uint64)
            b = index._contains(index.ngram_hashes, g)
            runs.append(max_run(b))
        else:
            runs.append(0)
        m = index.measure(text, lang)
        sent_hit.append(1 if m["exact_sentence_hits"] else 0)
        lens.append(len(text))
        if len(runs) >= n:
            break
    runs_a = np.asarray(runs)
    lens_a = np.asarray(lens)
    sent_a = np.asarray(sent_hit, dtype=bool)
    rows = {}
    for t in THRESH:
        drop = (runs_a >= t) | sent_a
        rows[str(t)] = {"docs_dropped": round(float(drop.mean()), 4),
                        "chars_dropped": round(float(lens_a[drop].sum() / lens_a.sum()), 4)}
    out["langs"][lang] = {
        "docs": len(runs), "exact_sentence_docs": int(sent_a.sum()),
        "max_run_p50_p90_p99_max": [int(np.percentile(runs_a, q)) for q in (50, 90, 99, 100)],
        "drop_by_run_threshold": rows, "elapsed_s": round(time.time() - t0, 1),
    }
    print(lang, json.dumps(out["langs"][lang]), flush=True)
Path(sys.argv[3]).write_text(json.dumps(out, indent=1))
