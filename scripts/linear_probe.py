#!/usr/bin/env python
"""Linear probe: can candidate-local features solve the task at all?

Logistic regression over hand-crafted local features at the same candidate
positions the CNN uses. If this hits high dev F1, the framing is sound and
the CNN is the problem; if it caps low, the local framing itself is wrong.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sparse
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from microsplit.evalx import prf_multi  # noqa: E402
from microsplit.triggers import candidate_positions, paragraph_end_offsets  # noqa: E402
from microsplit.ud_text import load_built  # noqa: E402

TBS = ["English-EWT", "German-GSD", "Spanish-GSD", "Russian-Taiga", "Italian-ISDT"]
PER_TB = 80_000
PREV_C = ".!?…。！？؟؛،।։՜።۔;:"


def featurize(text, cand):
    rows = []
    for p in cand:
        L = max(0, p - 30)
        left = text[L:p]
        right = text[p: p + 31]
        prev = text[p - 1] if p > 0 else ""
        nxt = right[0] if right else ""
        nxt2 = right[1:2]
        feats = {}
        if prev:
            feats[f"prev:{prev}"] = 1.0
        if nxt:
            feats[f"next:{nxt}"] = 1.0
        if nxt2:
            feats[f"next2:{'U' if nxt2.isupper() else nxt2}"] = 1.0
        feats["next_upper"] = float(nxt.isupper() if nxt else False)
        feats["next_digit"] = float(nxt.isdigit() if nxt else False)
        feats["next_lower"] = float(nxt.islower() if nxt else False)
        feats["prev_dot"] = float(prev in PREV_C)
        feats["prev_alpha"] = float(prev.isalpha() if prev else False)
        feats["prev_digit"] = float(prev.isdigit() if prev else False)
        feats["prev_upper"] = float(prev.isupper() if prev else False)
        lw = left.strip().split(" ")[-1] if left.strip() else ""
        feats["lastword_len"] = float(min(len(lw), 12))
        feats["lastword_upper"] = float(lw[:1].isupper() if lw else False)
        # second char of the next word
        feats["prev2"] = float(text[p - 2:p - 1].isalpha() if p > 1 else False)
        rows.append(feats)
    return rows


def csr32(X):
    return sparse.csr_matrix(
        (X.data.astype(np.float32), X.indices.astype(np.int32), X.indptr.astype(np.int32)),
        shape=X.shape,
    )


def main():
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import LogisticRegression

    t0 = time.time()
    rows, ys = [], []
    for tb in TBS:
        b = load_built(ROOT / "data/built" / tb / "train")
        par = paragraph_end_offsets(b.text)
        cand = [c for c in candidate_positions(b.text) if c not in par][:PER_TB]
        rows += featurize(b.text, cand)
        ys += [int(c in b.gold) for c in cand]
        print(f"{tb} train features done", flush=True)
    vec = DictVectorizer(sparse=True)
    X = csr32(vec.fit_transform(rows))
    y = np.array(ys)
    print(f"train: {X.shape} pos rate {y.mean():.4f} ({time.time() - t0:.0f}s)", flush=True)
    clf = LogisticRegression(C=1.0, max_iter=200, class_weight="balanced", solver="liblinear")
    clf.fit(X, y)
    print("fit done", flush=True)

    tot = []
    for tb in TBS:
        b = load_built(ROOT / "data/built" / tb / "dev")
        par = paragraph_end_offsets(b.text)
        cand = [c for c in candidate_positions(b.text) if c not in par]
        r = featurize(b.text, cand)
        q = clf.predict_proba(csr32(vec.transform(r)))[:, 1]
        preds = {p for p, s in zip(cand, q) if s >= 0.5} | par
        m = prf_multi([(preds, b.gold)])
        tot.append((preds, b.gold))
        print(f"{tb} dev boundary-F1 {m['f1']:.4f}", flush=True)
    m = prf_multi(tot)
    print(f"POOLED dev boundary-F1 {m['f1']:.4f} P {m['precision']:.4f} R {m['recall']:.4f}", flush=True)


if __name__ == "__main__":
    main()
