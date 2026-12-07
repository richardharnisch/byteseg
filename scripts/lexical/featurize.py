#!/usr/bin/env python
"""Featurize the v219 data for the lexical baselines.

Per (treebank, split, condition):
- candidates = candidate_positions(text) - para ends; labels vs gold-para;
- lex-LR features hashed with HashingVectorizer(n_features=2**22,
  alternate_sign=False, lowercase=False, token_pattern="\\S+") -> CSR
  matrix + candidate offsets + labels saved to results/lexical/cache/
  <TB>__<split>__<condition>.npz (resumable: existing files are skipped);
- train splits additionally count the five one-feature values
  (pos/tot/prior per feature) into
  <TB>__train__<condition>__onefeat.json.

Featurization verifies along the way:
- para.json == paragraph_end_offsets(text) (in common.candidates_labels);
- no candidate sits at a paragraph end, no label check against para;
- hashed nnz within the collision slack of 15 tokens per candidate.

Usage (from sat-cascade/, nice'd, 2 threads):
  nice -n 5 .venv/bin/python scripts/lexical/featurize.py --all
  nice -n 5 .venv/bin/python scripts/lexical/featurize.py \
      --treebank Russian-Taiga --split dev --condition clean
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import HashingVectorizer

from common import (CACHE, CONDITIONS, PUD_ALL10, SPLITS,  # noqa: E402
                    TRAIN_TREEBANKS, env_threads)
from microsplit.lexical import (  # noqa: E402
    LocalWords, lex_lr_tokens_from, one_feature_values_from)

N_FEATURES = 2 ** 22
CHUNK = 200_000


def make_vectorizer() -> HashingVectorizer:
    return HashingVectorizer(
        n_features=N_FEATURES, alternate_sign=False, lowercase=False,
        analyzer="word", token_pattern=r"\S+", norm="l2",
        dtype=np.float64)


def cases(args):
    """Yield (treebank, split, condition) triples to featurize.

    Covers the 14 train treebanks (train/dev/test) plus ALL test-only
    PUD treebanks (their test split): core 3 + 7 new parallel sets.
    """
    data = Path(__file__).resolve().parents[2] / "data" / "v219"
    tbs = list(TRAIN_TREEBANKS) + PUD_ALL10
    if args.treebank:
        tbs = [args.treebank]
    conds = [args.condition] if args.condition else list(CONDITIONS)
    for tb in tbs:
        have = [s for s in SPLITS if (data / tb / s).is_dir()]
        want = [s for s in have
                if (not args.split or s == args.split)
                and (not args.all or True)]
        for cond in conds:
            for split in want:
                yield tb, split, cond


def featurize_case(tb: str, split: str, cond: str, side: str = "both") -> None:
    from common import candidates_labels, load_split
    suffix = "" if side == "both" else f"__side_{side}"
    out_path = CACHE / f"{tb}__{split}__{cond}{suffix}.npz"
    if out_path.exists():
        print(f"skip {tb} {split} {cond} side={side} (cache exists)",
              flush=True)
        return
    t0 = time.time()
    text, gold, para, _ = load_split(tb, split, cond)
    cand, y = candidates_labels(text, gold, para)
    lw = LocalWords(text)
    vec = make_vectorizer()
    X_parts = []
    count_pos = {f: {} for f in ("suf1", "suf2", "suf3", "word", "next")}
    count_tot = {f: {} for f in ("suf1", "suf2", "suf3", "word", "next")}
    n = len(cand)
    join = " ".join
    for i in range(0, n, CHUNK):
        block = cand[i:i + CHUNK]
        yb = y[i:i + CHUNK]
        docs = []
        if split == "train":
            for p, yi in zip(block, yb):
                w = lw.words_at(p)
                docs.append(join(lex_lr_tokens_from(w, side)))
                vals = one_feature_values_from(w[0], w[2])
                for f, v in vals.items():
                    count_tot[f][v] = count_tot[f].get(v, 0) + 1
                    if yi:
                        count_pos[f][v] = count_pos[f].get(v, 0) + 1
        else:
            for p in block:
                docs.append(join(lex_lr_tokens_from(lw.words_at(p),
                                                    side)))
        X_parts.append(vec.transform(docs))
    X = sparse.vstack(X_parts, format="csr")
    del X_parts
    n_toks = 15 if side == "both" else (7 if side == "left" else 8)
    nnz_expected = n_toks * n
    slack = max(100, int(0.0005 * nnz_expected))
    assert nnz_expected - X.nnz <= slack, \
        f"nnz {X.nnz} vs expected {nnz_expected} (slack {slack})"
    assert X.shape == (n, N_FEATURES)
    np.savez(out_path,
             data=X.data, indices=X.indices, indptr=X.indptr,
             shape=np.asarray(X.shape, dtype=np.int64),
             cand=np.asarray(cand, dtype=np.int64),
             y=np.asarray(y, dtype=np.int8))
    if split == "train":
        import json
        prior = float(np.mean(y)) if n else 0.0
        doc = {"prior": prior,
               "n_candidates": n,
               "pos": count_pos, "tot": count_tot}
        (CACHE / f"{tb}__train__{cond}__onefeat.json").write_text(
            json.dumps(doc), encoding="utf-8")
    print(f"featurized {tb} {split} {cond}: {n} candidates, nnz {X.nnz} "
          f"({time.time() - t0:.0f}s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--treebank")
    ap.add_argument("--split", choices=SPLITS)
    ap.add_argument("--condition", choices=CONDITIONS)
    ap.add_argument("--side", default="both",
                    choices=["both", "left", "right"],
                    help="feature side(s) for the lex-LR matrix")
    args = ap.parse_args()
    env_threads(2)
    CACHE.mkdir(parents=True, exist_ok=True)
    if not args.all and not args.treebank:
        ap.error("use --all (all cases) or --treebank (with optional "
                 "--split/--condition)")
    for tb, split, cond in cases(args):
        featurize_case(tb, split, cond, args.side)


if __name__ == "__main__":
    main()
