#!/usr/bin/env python
"""Extract frozen-encoder candidate features for the probe ladder.

Writes one cache file per (encoder, treebank, split, variant) to
  results/probes/features/<encoder>/<treebank>__<split>__<variant>.npz

Resume: existing cache files (from an interrupted run / laptop suspend) are
skipped unless --overwrite.

Splits:
  train  14 treebanks with a train split; text sampled in seeded-shuffled
          order over fixed windows (probes.train_window_plan) until
          >= TRAIN_CAP_CAND candidates and >= TRAIN_CAP_POS positives are in
          the sample; then candidate features are downselected to
          (all positives up to TRAIN_CAP_POS) + negatives to TRAIN_CAP_CAND
          (seeded per set; probes.downselect).  Laptops can suspend; every
          set file is written atomically on completion.
  dev    13 dev splits (Russian-Taiga excluded), capped at 60k chars with the
          pilot cut rule (results/probes/dev_cuts.json, built once).
  test   17 treebanks, truncated EXACTLY like the pilot
          (results/pilot/test_cuts.json) so probe results pair with the
          pilot numbers.

--smoke uses small caps (2 windows-equivalent) for the throughput report.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "3")

sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from microsplit import probes  # noqa: E402
from microsplit.triggers import paragraph_end_offsets  # noqa: E402

DATA = ROOT / "data" / "v219"
OUT = ROOT / "results" / "probes"
PILOT = ROOT / "results" / "pilot"

TRAIN_TBS = [
    "English-EWT", "English-GUM", "French-GSD", "German-GSD", "Hindi-HDTB",
    "Italian-ISDT", "Korean-Kaist", "Polish-PDB", "Russian-SynTagRus",
    "Russian-Taiga", "Spanish-AnCora", "Spanish-GSD", "Turkish-BOUN",
    "Turkish-IMST",
]
DEV_TBS = [  # treebanks with a dev split, Russian-Taiga excluded
    "English-EWT", "English-GUM", "French-GSD", "German-GSD", "Hindi-HDTB",
    "Italian-ISDT", "Korean-Kaist", "Polish-PDB", "Russian-SynTagRus",
    "Spanish-AnCora", "Spanish-GSD", "Turkish-BOUN", "Turkish-IMST",
]
DEV_LIMIT = 60_000


def test_treebanks() -> list[str]:
    cuts = json.loads((PILOT / "test_cuts.json").read_text(encoding="utf-8"))
    return sorted({rec["treebank"] for rec in cuts.values()})


def build_dev_cuts(dev_limit: int, smoke: bool) -> dict:
    path = (OUT / "dev_cuts_smoke.json") if smoke else (OUT / "dev_cuts.json")
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    cuts = {}
    for tb in DEV_TBS:
        for var in ("clean", "nopunct_all_lower"):
            text, gold, para, _ = probes.load_set(DATA, tb, "dev", var)
            cut, mode, kept = probes.compute_cut(text, gold, para, dev_limit)
            cuts[f"{tb}__{var}"] = {
                "treebank": tb, "variant": var, "orig_chars": len(text),
                "cut": cut, "cut_mode": mode, "kept_chars": kept,
                "kept_gold": len({g for g in gold if g < cut}) if cut
                else len(gold),
            }
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(cuts, indent=1), encoding="utf-8")
    tmp.replace(path)
    return cuts


def feat_dir(smoke: bool) -> Path:
    return (OUT / "features_smoke") if smoke else (OUT / "features")


def feat_path(encoder: str, tb: str, split: str, var: str,
              smoke: bool) -> Path:
    return feat_dir(smoke) / encoder / f"{tb}__{split}__{var}.npz"


def sweep_set(forward, enc_info, encoder: str, tb: str, split: str,
              var: str, cut, over: dict, smoke: bool) -> dict:
    """Extract features for one full text (dev/test)."""
    text, gold, para, units = probes.load_set(DATA, tb, split, var, cut)
    cand = probes.candidate_positions_subset(text, para)
    y = np.asarray([1 if c in gold else 0 for c in cand], dtype=np.int8)
    t0 = time.perf_counter()
    X, stats, tok, cat, _ = probes.feature_pass(forward, text, cand, **over)
    dt = time.perf_counter() - t0
    meta = {
        "encoder": encoder, "treebank": tb, "split": split, "variant": var,
        "cut": cut, "chars": len(text), "units": len(units),
        "n_cand": len(cand), "n_pos": int(y.sum()), **stats,
        "forward_wall_s": dt,
        "chars_per_s": len(text) / dt if dt > 0 else None,
        "enc_info": enc_info,
    }
    probes.save_features(
        feat_path(encoder, tb, split, var, smoke), cand, X, y, meta)
    return meta


def sweep_train(forward, enc_info, encoder: str, tb: str, var: str,
                cap_cand: int, cap_pos: int, window: int,
                seed_root: int, over: dict, smoke: bool) -> dict:
    """Extract features for the sampled train windows of one set."""
    text, gold, para, _ = probes.load_set(DATA, tb, "train", var, None)
    # window selection is a pure (text, seed) function: resumable and
    # reproducible for the smoke and full runs alike.
    win_seed = probes.stable_seed("train-windows", seed_root, tb, var)
    sel, plan_stats = probes.train_window_plan(
        text, gold, para, window_chars=window,
        want_cand=cap_cand, want_pos=cap_pos, seed=win_seed)
    xs, ys, cats, cs = [], [], [], []
    n_chars = 0
    t0 = time.perf_counter()
    for i, (ws, we) in enumerate(sel):
        wtext = text[ws:we]
        n_chars += len(wtext)
        wpara = paragraph_end_offsets(wtext)
        wcand = probes.candidate_positions_subset(wtext, wpara)
        if not wcand:
            continue
        wy = np.asarray([1 if (ws + c) in gold else 0 for c in wcand],
                         dtype=np.int8)
        X, _, tok, cat, _ = probes.feature_pass(forward, wtext, wcand, **over)
        xs.append(X)
        ys.append(wy)
        cats.append(cat)
        cs.append(np.asarray(wcand, dtype=np.int64))
    dt = time.perf_counter() - t0
    if not xs:
        meta = {**plan_stats, "encoder": encoder, "treebank": tb,
                "variant": var, "no_candidates": True}
        return meta
    X = np.concatenate(xs)
    y = np.concatenate(ys)
    cat = np.concatenate(cats)
    cand_all = np.concatenate(cs)
    sel_seed = probes.stable_seed("train-select", seed_root, tb, var)
    idx, sel_info = probes.downselect(y, sel_seed, want_cand=cap_cand,
                                      want_pos=cap_pos)
    X = X[idx]
    cand_sel = cand_all[idx]
    meta = {
        "encoder": encoder, "treebank": tb, "split": "train", "variant": var,
        "windows_selected": len(sel), **plan_stats, **sel_info,
        "chars_sampled": n_chars, **probes.category_counts(cat),
        "forward_wall_s": dt,
        "chars_per_s": n_chars / dt if dt > 0 else None,
        "enc_info": enc_info,
    }
    # offsets window-local; selected sample features only
    probes.save_features(
        feat_path(encoder, tb, "train", var, smoke), cand_sel, X, y[idx],
        meta)
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", required=True, choices=list(probes.ENCODERS))
    ap.add_argument("--variants", default="clean,nopunct_all_lower")
    ap.add_argument("--splits", default="train,dev,test")
    ap.add_argument("--treebanks", default=None,
                    help="comma list overriding the per-split defaults")
    ap.add_argument("--smoke", action="store_true",
                    help="tiny caps + separate caches for the throughput "
                         "report (features_smoke/, dev_cuts_smoke.json)")
    ap.add_argument("--dev-limit", type=int, default=DEV_LIMIT,
                    help="dev truncation cap (chars; smoke default 20000)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--batch-size", type=int, default=probes.BATCH_SIZE)
    args = ap.parse_args()

    variants = args.variants.split(",")
    splits = args.splits.split(",")
    dev_limit = 20_000 if (args.smoke and args.dev_limit == DEV_LIMIT) \
        else args.dev_limit
    over = {"batch_size": args.batch_size}

    t_load = time.perf_counter()
    forward, enc_info = probes.load_forward(args.encoder)
    load_s = time.perf_counter() - t_load
    print(f"encoder {args.encoder} loaded in {load_s:.1f}s info={enc_info}",
          flush=True)

    summary_path = (OUT / "extraction_log"
                    / f"{args.encoder}__{'-'.join(variants)}__"
                      f"{'-'.join(splits)}{'__smoke' if args.smoke else ''}.md")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"# extraction log {args.encoder} {variants} {splits}",
             f"`--smoke` = {args.smoke}; batch {args.batch_size}",
             f"dev_limit {dev_limit}; load {load_s:.1f}s; info {enc_info}",
             ""]

    for split in splits:
        if split == "train":
            if args.smoke:
                cap_cand, cap_pos, seed_root = 4000, 1000, 654321
            else:
                cap_cand, cap_pos, seed_root = (probes.TRAIN_CAP_CAND,
                                                probes.TRAIN_CAP_POS, 123456)
            window = probes.TRAIN_WINDOW
            tbs = args.treebanks.split(",") if args.treebanks else TRAIN_TBS
        elif split == "dev":
            tbs = args.treebanks.split(",") if args.treebanks else DEV_TBS
            cuts = build_dev_cuts(dev_limit, smoke=args.smoke)
        elif split == "test":
            tbs = args.treebanks.split(",") if args.treebanks else test_treebanks()
            cuts = json.loads((PILOT / "test_cuts.json").read_text(
                encoding="utf-8"))
        for var in variants:
            for tb in tbs:
                path = feat_path(args.encoder, tb, split, var, smoke=args.smoke)
                if path.exists() and not args.overwrite:
                    print(f"skip {tb}/{split}/{var} (cached)", flush=True)
                    continue
                if split == "train":
                    if not (DATA / tb / "train").is_dir():
                        print(f"skip {tb}/train ({tb} has no train)")
                        continue
                    meta = sweep_train(forward, enc_info, args.encoder, tb,
                                       var, cap_cand, cap_pos, window,
                                       seed_root, over=over, smoke=args.smoke)
                else:
                    key = f"{tb}__{var}"
                    cut = cuts[key]["cut"] if key in cuts else None
                    meta = sweep_set(forward, enc_info, args.encoder, tb,
                                     split, var, cut, over=over,
                                     smoke=args.smoke)
                print(f"[{args.encoder}] {tb}/{split}/{var}: "
                      f"{json.dumps({k: v for k, v in meta.items() if k not in ('enc_info',)})}",
                      flush=True)
                lines.append(f"- {tb}/{split}/{var}: {json.dumps(meta)}")

    summary_path.write_text("\n".join(lines), encoding="utf-8")
    print("log ->", summary_path)


if __name__ == "__main__":
    main()
