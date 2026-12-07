#!/usr/bin/env python
"""Build training blocks: 256-token blocks of token ids with per-token
uint8 soft targets.

View split per language (each character seen exactly once, 1:2 by
characters): the first n//3 clean characters contribute CLEAN-view blocks
(targets = teacher probs on the clean text, canonical space rule); the
remaining 2/3 contribute CORRUPTED-view blocks (targets = mapped
clean-view probs for A1; --a2 attaches a2_corr_targets = teacher probs on
the corrupted view itself, aligned to the same corrupted blocks).

A block is a matrix of 256 consecutive token ids (int32) + targets uint8.
The trailing partial block of each stream is dropped.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as c  # noqa: E402

c.set_thread_env(2)

from microsplit import distill0 as d0  # noqa: E402


def load_u8(path: Path, n: int) -> np.ndarray:
    arr = np.fromfile(path, dtype=np.uint8)
    if len(arr) != n:
        raise ValueError(f"{path}: {len(arr)} != expected {n}")
    return arr


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=c.DATA_ROOT)
    ap.add_argument("--langs", nargs="+", default=d0.LANGS)
    ap.add_argument("--a2", action="store_true",
                    help="attach A2 targets (needs a2_corr_train_targets)")
    args = ap.parse_args()

    corpus = args.data_root / "corpus"
    tdir = args.data_root / "targets"
    bdir = args.data_root / "blocks"
    bdir.mkdir(parents=True, exist_ok=True)
    total = {"clean_blocks": 0, "corr_blocks": 0, "clean_tokens": 0,
             "corr_tokens": 0}
    for lang in args.langs:
        t_lang = c.Timer(f"{lang} blocks")
        out = tdir / lang
        train = (corpus / lang / "train.txt").read_text(encoding="utf-8")
        corr_text = (out / "corr_train_text.txt").read_text(
            encoding="utf-8")
        with np.load(out / "corr_train_map.npz") as z:
            view = d0.CorruptView(corr_text, z["kept_clean_idx"],
                                  z["corr_pos_of_kept"], 0)
        clean_u8 = load_u8(out / "clean_train_targets.u8", len(train))
        corr_u8 = load_u8(out / "corr_train_targets.u8", len(corr_text))
        b = d0.view_split_position(len(train))
        c0 = d0.corr_split_position(view, len(train))
        ids_c, ends_c, info_c = d0.select_tokens(train, max_start=b)
        ids_v, ends_v, info_v = d0.select_tokens(corr_text, min_start=c0)
        blocks_c, tgt_c, ib_c = d0.blocks_from_tokens(
            ids_c, ends_c, clean_u8)
        blocks_v, tgt_v, ib_v = d0.blocks_from_tokens(
            ids_v, ends_v, corr_u8)
        info_c.update(ib_c)
        info_v.update(ib_v)
        arrays = {
            "clean_ids": blocks_c, "clean_targets": tgt_c,
            "corr_ids": blocks_v, "corr_targets": tgt_v,
        }
        if args.a2:
            a2_u8 = load_u8(out / "a2_corr_train_targets.u8",
                            len(corr_text))
            # identical token selection as the corrupted blocks: A2
            # differs only in the targets
            _, tgt_a2, _ = d0.blocks_from_tokens(ids_v, ends_v, a2_u8)
            arrays["a2_corr_targets"] = tgt_a2
        c.savez_atomic(bdir / f"{lang}.npz", **arrays)
        c.dump_json_atomic(bdir / f"{lang}_info.json", {
            "lang": lang, "info_clean": info_c, "info_corr": info_v,
            "clean_start_max": b, "corr_start_min": c0,
            "n_clean_chars": len(train), "n_corr_chars": len(corr_text),
        })
        total["clean_blocks"] += info_c["n_blocks"]
        total["corr_blocks"] += info_v["n_blocks"]
        total["clean_tokens"] += info_c["n_tokens_kept"]
        total["corr_tokens"] += info_v["n_tokens_kept"]
        t_lang.stop()
        print(f"{lang}: clean {info_c['n_blocks']} blocks "
              f"(< char {b}), corr {info_v['n_blocks']} blocks "
              f"(>= corr char {c0})", flush=True)
    print(f"TOTAL: {total}", flush=True)
    c.dump_json_atomic(bdir / "total.json", total)


if __name__ == "__main__":
    main()
