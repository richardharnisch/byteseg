#!/usr/bin/env python3
"""Reproduction driver: score SaT models (or any wtpsplit model) on the rebuilt
evaluation data, cell by cell, resumable, with PID file.

Each cell = (model, language, dataset). Results are appended to a JSON results
file; existing cells are skipped on resume. Runs with the authors' inference
settings (SaT.split defaults: block 512, stride 64, batch 32, uniform
weighting; fixed per-model default threshold) and scores with microsplit.sateval
(exclude_every_k=10 for main datasets, 0 for short sequences), matching the
conventions verified by the smoke test against the released JSONs.

Modes:
  main   -- full-text cells (ud, opus100, ersatz, + -corrupted-asr variants,
            ted2020-corrupted-asr for the Speeches column of the short table)
  pairs  -- short-sequence protocol (k=2 sentence pairs, sample_pct=0.5) per
            dataset, reporting u (mean pair F1) and u_acc (proportion of
            perfectly segmented pairs), as in the released short/*.json

Usage (laptop subset, corrupt variant decided by the smoke test):
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 nice -n 10 .venv/bin/python \
        scripts/sateval/run_repro.py --models sat-1l-sm sat-3l-sm sat-12l-sm \
        --langs en de fr es ru pl it tr hi ko --mode main \
        --corrupt-suffix moses --results results/sateval/repro/subset10.json

All languages (for Snellius later): --langs all
"""

import argparse
import json
import os
import signal
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import torch

from microsplit import sateval

LANGINFO_CSV = os.path.join(ROOT, "data", "sateval", "wtpsplit_repo",
                            "wtpsplit", "data", "language_info.csv")

CLEAN_DATASETS = ["ud", "opus100", "ersatz"]


def read_language_info():
    with open(LANGINFO_CSV, newline="", encoding="utf-8") as f:
        rows = [line.rstrip("\n").split(",") for line in f]
    header = rows[0]
    info = {}
    for row in rows[1:]:
        d = dict(zip(header, row))
        info[d.pop("")] = d
    return info


def iter_cells(langs, datasets, evalsets_root, corrupt_suffix):
    for lang in langs:
        for ds in datasets:
            name = ds
            if ds == "corrupted":
                continue
            if ds.endswith("-corrupted-asr"):
                name = f"{ds}-{corrupt_suffix}"
            path = os.path.join(evalsets_root, lang, f"{name}.jsonl")
            if os.path.exists(path):
                yield lang, ds, path


def load_sentences(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--langs", nargs="+", required=True, help="ISO codes or 'all'")
    ap.add_argument("--mode", choices=["main", "pairs"], default="main")
    ap.add_argument("--datasets", nargs="+", default=None,
                    help="main mode default: ud opus100 ersatz ud-corrupted-asr opus100-corrupted-asr ersatz-corrupted-asr ted2020-corrupted-asr")
    ap.add_argument("--corrupt-suffix", default="mosesne",
                    choices=["char", "moses", "mosesne", "sacrene"],
                    help="which corruption variant to use; mosesne = Moses without HTML escaping, "
                         "verified against the released corrupted cells (see SATEVAL.md); "
                         "sacrene = sacremoses 0.1.0, no escaping (Q26b)")
    ap.add_argument("--evalsets-root", default=os.path.join(ROOT, "data", "sateval", "evalsets"))
    ap.add_argument("--results", required=True)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--exclude-k", type=int, default=10)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)

    results_path = os.path.abspath(args.results)
    os.makedirs(os.path.dirname(results_path), exist_ok=True)
    pid_path = results_path.replace(".json", ".pid")
    if os.path.exists(pid_path):
        old = open(pid_path).read().strip()
        if old and os.path.exists("/proc/" + old):
            sys.exit(f"another run appears active (pid {old}); refusing to start")
    with open(pid_path, "w") as f:
        f.write(str(os.getpid()))

    results = {}
    if os.path.exists(results_path):
        results = json.load(open(results_path, encoding="utf-8"))

    li = read_language_info()
    langs = list(li.keys()) if args.langs == ["all"] else args.langs

    if args.datasets is None:
        datasets = CLEAN_DATASETS + [f"{d}-corrupted-asr" for d in CLEAN_DATASETS] + ["ted2020-corrupted-asr"]
    else:
        datasets = args.datasets

    from wtpsplit import SaT

    models = {}
    for model_name in args.models:
        threshold = 0.25 if "sm" in model_name else 0.025
        models[model_name] = threshold

    def save():
        json.dump(results, open(results_path, "w", encoding="utf-8"), indent=2, ensure_ascii=False)

    stop = {"now": False}

    def on_sigterm(signum, frame):
        stop["now"] = True

    signal.signal(signal.SIGTERM, on_sigterm)
    signal.signal(signal.SIGINT, on_sigterm)

    sat_cache = {}

    for model_name, threshold in models.items():
        if model_name not in sat_cache:
            sat_cache[model_name] = SaT(model_name)
        sat = sat_cache[model_name]

        for lang, ds, path in iter_cells(langs, datasets, args.evalsets_root, args.corrupt_suffix):
            key = f"{model_name}|{lang}|{ds}"
            if key in results and results[key].get("done"):
                continue
            if stop["now"]:
                save()
                os.remove(pid_path)
                print("stopped; results saved (resume by re-running)")
                return

            sentences = load_sentences(path)

            if args.mode == "main":
                text = sateval.separator_for(lang).join(sentences)
                t0 = time.perf_counter()
                predicted = list(sat.split(text, threshold=threshold, verbose=False))
                elapsed = time.perf_counter() - t0
                f1, info = sateval.evaluate_sentences(
                    lang, sentences, predicted, exclude_every_k=args.exclude_k
                )
                cell = {
                    "f1": f1,
                    "recall": info["recall"],
                    "precision": info["precision"],
                    "n_sentences": len(sentences),
                    "n_chars": len(text),
                    "seconds": elapsed,
                    "done": True,
                }
            else:  # pairs (batched, like the authors' extract_batched calls)
                pairs = sateval.generate_k_mers(sentences, k=2, sample_pct=0.5)
                if pairs:
                    pair_texts = [sateval.separator_for(lang).join(p) for p in pairs]
                    t0 = time.perf_counter()
                    preds = list(sat.split(pair_texts, threshold=threshold, verbose=False))
                    elapsed = time.perf_counter() - t0
                    f1s, accs = [], []
                    for pair, ptext, ppred in zip(pairs, pair_texts, preds):
                        repaired = ptext if "".join(ppred) == ptext else sateval.reconstruct_sentences(ptext, ppred)
                        f1, info = sateval.evaluate_sentences(lang, list(pair), repaired, exclude_every_k=0)
                        f1s.append(f1)
                        accs.append(int(info["correct_pairwise"]))
                    u, u_acc = float(np.mean(f1s)), float(np.mean(accs))
                else:
                    u = u_acc = None
                cell = {
                    "u": u,
                    "u_acc": u_acc,
                    "n_pairs": len(pairs),
                    "n_sentences": len(sentences),
                    "seconds": elapsed,
                    "done": True,
                }

            results[key] = cell
            save()
            print(f"[done] {key}: f1={cell.get('f1', cell.get('u')):.4f} ({elapsed:.1f}s, "
                  f"{len(text)} chars)", flush=True)

    os.remove(pid_path)
    print(f"all cells done -> {results_path}")


if __name__ == "__main__":
    main()
