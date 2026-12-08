#!/usr/bin/env python3
"""Q26: batch cell runner - score SaT models on arbitrary evalset files
(variants under data/sateval/q26_variants/, or threshold probes on the
existing variants), with the same inference settings and scorer as
run_repro.py main mode (SaT.split defaults, exclude_every_k=10).

Cells are given as arguments: <lang> <relpath-to-jsonl> <dataset-key> <threshold>
The model is loaded once. Results append to --out.

Usage:
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 nice -n 10 .venv/bin/python \
      results/sateval/q26/cell_runner.py --model sat-3l --out results/sateval/q26/referee_sat3l_sacre_hikoru.json -- \
      hi data/sateval/q26_variants/hi/ud-corrupted-asr-sacre.jsonl ud-corrupted-asr 0.025 \
      ...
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
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--exclude-k", type=int, default=10)
    ap.add_argument("--out", required=True)
    ap.add_argument("cells", nargs=argparse.REMAINDER,
                    help="cells: <lang> <jsonl-path> <dataset-key> <threshold> (repeat; '--' to separate)")
    args = ap.parse_args()

    cells = [c for c in args.cells if c != "--"]
    if len(cells) % 4 != 0:
        sys.exit("cells must be groups of: <lang> <jsonl-path> <dataset-key> <threshold>")

    torch.set_num_threads(args.threads)

    from wtpsplit import SaT

    results = {}
    out_abs = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out_abs), exist_ok=True)
    if os.path.exists(out_abs):
        results = json.load(open(out_abs, encoding="utf-8"))

    sat = SaT(args.model)

    for i in range(0, len(cells), 4):
        lang, path, dataset, thr = cells[i], cells[i + 1], cells[i + 2], float(cells[i + 3])
        key = f"{args.model}|{lang}|{dataset}|thr{thr}"
        if key in results:
            print(f"skip {key}: f1={results[key]['f1']:.4f}")
            continue
        full = path if os.path.isabs(path) else os.path.join(ROOT, path)
        sentences = load_sentences(full)
        text = sateval.separator_for(lang).join(sentences)
        t0 = time.perf_counter()
        predicted = list(sat.split(text, threshold=thr, verbose=False))
        elapsed = time.perf_counter() - t0
        f1, info = sateval.evaluate_sentences(lang, sentences, predicted, exclude_every_k=args.exclude_k)
        results[key] = {
            "f1": f1,
            "recall": info["recall"],
            "precision": info["precision"],
            "threshold": thr,
            "n_sentences": len(sentences),
            "n_chars": len(text),
            "seconds": elapsed,
            "evalsets": os.path.relpath(full, ROOT),
        }
        json.dump(results, open(out_abs, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
        print(f"[done] {key}: f1={f1:.4f} prec={info['precision']:.4f} rec={info['recall']:.4f} "
              f"({elapsed:.1f}s, {len(text)} chars)", flush=True)

    print("wrote", out_abs)


if __name__ == "__main__":
    main()
