#!/usr/bin/env python
"""Rebuild the clean->corrupted index maps (corr_{train,dev}_map.npz).

The teacher pass (teacher.py --view clean) stores, next to the probability
targets, a deterministic map from clean-text positions to corrupted-view
positions. The map depends only on the corpus text (corrupt_text /
nopunct_all_lower), NOT on the teacher model, so it can be rebuilt exactly
without GPU-heavy inference:

    .venv/bin/python scripts/distill0/rebuild_corr_maps.py --langs de en fr

The train maps are excluded from git (61-63 MB each, over the 50 MB file
limit); this script recreates them on a fresh clone. With --verify (or when
a map file already exists) the rebuilt arrays are compared element-wise
against the existing file and the result is reported - the rebuild is
expected to be bit-identical.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as c  # noqa: E402

c.set_thread_env(2)  # light job (PLAN.md engineering rules)

from microsplit import distill0 as d0  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=c.DATA_ROOT)
    ap.add_argument("--langs", nargs="+", default=d0.LANGS)
    ap.add_argument("--splits", nargs="+", default=["train", "dev"])
    ap.add_argument("--verify", action="store_true",
                    help="only compare against existing files, never write")
    args = ap.parse_args()

    corpus = args.data_root / "corpus"
    tdir = args.data_root / "targets"
    n_ok = n_mismatch = n_missing = 0

    for lang in args.langs:
        out = tdir / lang
        if not (corpus / lang).exists():
            print(f"{lang}: no corpus at {corpus / lang}, skipping")
            continue
        turkish = lang in d0.TURKISH
        for split in args.splits:
            path = out / f"corr_{split}_map.npz"
            text = (corpus / lang / f"{split}.txt").read_text(
                encoding="utf-8")
            view = d0.corrupt_text(text, turkish=turkish)
            rebuilt = {
                "kept_clean_idx": np.asarray(view.kept_clean_idx,
                                             dtype=np.int64),
                "corr_pos_of_kept": np.asarray(view.corr_pos_of_kept,
                                               dtype=np.int64),
            }
            if not path.exists():
                if args.verify:
                    print(f"{lang}/{split}: MISSING {path}")
                    n_missing += 1
                    continue
                out.mkdir(parents=True, exist_ok=True)
                np.savez(path, **rebuilt)
                print(f"{lang}/{split}: wrote {path} "
                      f"({len(rebuilt['kept_clean_idx']):,} kept positions)")
                n_ok += 1
                continue
            with np.load(path) as z:
                same = set(z.files) == set(rebuilt) and all(
                    np.array_equal(z[k], rebuilt[k]) for k in rebuilt)
            if same:
                print(f"{lang}/{split}: VERIFIED identical to {path}")
                n_ok += 1
            else:
                print(f"{lang}/{split}: MISMATCH vs {path}")
                n_mismatch += 1

    print(f"ok={n_ok} mismatch={n_mismatch} missing={n_missing}")
    if n_mismatch:
        sys.exit(1)


if __name__ == "__main__":
    main()
