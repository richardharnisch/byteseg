#!/usr/bin/env python3
"""Smoke-run one (model, language, dataset) cell of the SaT evaluation and
compare with the authors' released per-language value.

Runs a wtpsplit SaT model (installed package, trusted) with the authors'
inference settings (SaT.split defaults = the evaluate_mixture path:
block_size 512, stride 64, batch 32, uniform weighting, char probabilities
thresholded with > at the model's fixed default threshold), scores the output
with microsplit.sateval (our port), cross-checks against wtpsplit's own
evaluate_sentences, and prints the released JSON value for the cell.

Usage (2 threads, nice 10):
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 nice -n 10 .venv/bin/python \
        scripts/sateval/run_sat_cell.py --model sat-1l-sm --lang en --dataset ersatz
"""

import argparse
import json
import os
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.environ.setdefault("HF_HOME", os.path.join(ROOT, "data", "sateval", "hf_home"))
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np
import torch

from microsplit import sateval

RELEASED_DIR = os.path.join(ROOT, "data", "sateval", "wtpsplit_repo",
                             "wtpsplit", "evaluation", "evaluation_results")
EVALSETS_DIR = os.path.join(ROOT, "data", "sateval", "evalsets")


def load_sentences(lang, dataset):
    path = os.path.join(EVALSETS_DIR, lang, f"{dataset}.jsonl")
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def released_value(model_file, lang, dataset, metric="u"):
    name = model_file.replace("-sm", "-sm") if model_file.startswith("sat-1l-sm") else model_file
    path = os.path.join(RELEASED_DIR, "main", f"{model_file}.json")
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    cell = d.get(lang, {}).get(dataset, {})
    return cell.get(metric)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="e.g. sat-1l-sm, sat-1l, sat-3l-sm")
    ap.add_argument("--lang", required=True)
    ap.add_argument("--dataset", required=True,
                    help="evalsets file stem, e.g. ersatz, ersatz-corrupted-asr-char, ud")
    ap.add_argument("--exclude-k", type=int, default=10)
    ap.add_argument("--released-model", default=None,
                    help="released JSON stem to compare against (default: --model)")
    ap.add_argument("--released-dataset", default=None,
                    help="dataset key in the released JSON (default: --dataset with -char/-moses stripped)")
    ap.add_argument("--out", default=None, help="output JSON path (default: print only)")
    ap.add_argument("--evalsets-root", default=EVALSETS_DIR,
                    help="root of the per-language <lang>/<dataset>.jsonl tree")
    args = ap.parse_args()

    torch.set_num_threads(2)

    from wtpsplit import SaT

    def _load(root, lang, dataset):
        path = os.path.join(root, lang, f"{dataset}.jsonl")
        with open(path, encoding="utf-8") as f:
            return [json.loads(line) for line in f]

    sentences = _load(args.evalsets_root, args.lang, args.dataset)
    text = sateval.separator_for(args.lang).join(sentences)
    print(f"loaded {args.lang}/{args.dataset}: {len(sentences)} sentences, {len(text)} chars")

    sat = SaT(args.model)
    threshold = 0.25 if "sm" in args.model else 0.025
    print(f"model {args.model} loaded; threshold {threshold}")

    t0 = time.perf_counter()
    predicted = sat.split(text, threshold=threshold, verbose=False)
    elapsed = time.perf_counter() - t0
    predicted = list(predicted)
    print(f"split done in {elapsed:.1f}s -> {len(predicted)} sentences")

    results = {}
    for k in ([args.exclude_k] if args.exclude_k >= 0 else [0, 10]):
        f1, info = sateval.evaluate_sentences(args.lang, sentences, predicted, exclude_every_k=k)
        results[f"ours_k{k}"] = {"f1": f1, "recall": info["recall"], "precision": info["precision"]}
        print(f"  ours, exclude_every_k={k}: f1 = {f1:.4f}")

    # cross-check with the authors' own function
    from wtpsplit.evaluation import evaluate_sentences as wtp_eval

    f1_wtp, _ = wtp_eval(args.lang, sentences, predicted, exclude_every_k=args.exclude_k)
    print(f"  wtpsplit evaluate_sentences (k={args.exclude_k}): f1 = {f1_wtp:.4f}")

    rel_model = args.released_model or args.model
    rel_ds = args.released_dataset or (
        args.dataset
        .replace("-corrupted-asr-mosesne", "-corrupted-asr")
        .replace("-corrupted-asr-moses", "-corrupted-asr")
        .replace("-corrupted-asr-char", "-corrupted-asr")
    )
    released = released_value(rel_model, args.lang, rel_ds)
    print(f"  released {rel_model}/{args.lang}/{rel_ds}: u = {released}")

    out = {
        "model": args.model,
        "lang": args.lang,
        "dataset": args.dataset,
        "threshold": threshold,
        "n_sentences": len(sentences),
        "n_chars": len(text),
        "n_predicted": len(predicted),
        "seconds": elapsed,
        "exact_join": "".join(predicted) == text,
        "ours": results,
        "wtpsplit_f1_k%d" % args.exclude_k: f1_wtp,
        "released": {"model": rel_model, "lang": args.lang, "dataset": rel_ds, "u": released},
    }
    print("exact join:", out["exact_join"])
    print(json.dumps(out, indent=2))
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        json.dump(out, open(args.out, "w"), indent=2)
        print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
