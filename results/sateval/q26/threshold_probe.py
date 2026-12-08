#!/usr/bin/env python3
"""Q26: threshold probe - score single cells with sat-3l at a custom threshold.

run_repro.py hardcodes the wtpsplit default threshold (0.025 for base models).
adapt.py's own Args default is threshold=0.01; if the authors' corrupted evals
ran at a different threshold than the clean evals, the corrupted-half referee
inherits a systematic offset. This probe scores chosen cells at a given
threshold (and optionally a small sweep) with the same inference settings and
scorer as run_repro.py main mode.

Writes results/sateval/q26/threshold_probe.json (appends).
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

import torch  # noqa: E402

from microsplit import sateval  # noqa: E402


def load_sentences(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="sat-3l")
    ap.add_argument("--lang", required=True)
    ap.add_argument("--evalsets", required=True, help="jsonl file with the sentences")
    ap.add_argument("--dataset", required=True, help="dataset key for the results file")
    ap.add_argument("--thresholds", nargs="+", type=float, required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "threshold_probe.json"))
    args = ap.parse_args()

    torch.set_num_threads(args.threads)

    from wtpsplit import SaT

    results = {}
    if os.path.exists(args.out):
        results = json.load(open(args.out, encoding="utf-8"))

    sat = SaT(args.model)
    sentences = load_sentences(args.evalsets)
    text = sateval.separator_for(args.lang).join(sentences)

    for thr in args.thresholds:
        key = f"{args.model}|{args.lang}|{args.dataset}|thr{thr}"
        if key in results:
            print(f"skip {key}: {results[key]}")
            continue
        t0 = time.perf_counter()
        predicted = list(sat.split(text, threshold=thr, verbose=False))
        elapsed = time.perf_counter() - t0
        f1, info = sateval.evaluate_sentences(args.lang, sentences, predicted, exclude_every_k=10)
        results[key] = {
            "f1": f1,
            "recall": info["recall"],
            "precision": info["precision"],
            "threshold": thr,
            "n_sentences": len(sentences),
            "n_chars": len(text),
            "seconds": elapsed,
            "evalsets": os.path.relpath(args.evalsets, ROOT),
        }
        print(f"[done] {key}: f1={f1:.4f} prec={info['precision']:.4f} rec={info['recall']:.4f} ({elapsed:.1f}s)")
        json.dump(results, open(args.out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)

    print("wrote", args.out)


if __name__ == "__main__":
    main()
