#!/usr/bin/env python
"""Evaluate SaT on masked windows over an (L, R) grid - paired with the
masked byte model by construction (same seeds -> same candidate samples via
microsplit.paired.sample_counts, same reweighted F1 estimator).

Per entry and grid point: sample n_pos gold + n_neg negative candidates
(seedable, reproducible), build each candidate's masked window
(microsplit.sat_windows.window_char_range: chars fully inside bytes
[t-L, t+R)), batch them through wtpsplit SaT (ONNX, split()-default
predict parameters), read the probability at the boundary position, and
report reweighted P/R/F1 at the model's wtpsplit default threshold
(sat-3l-sm: 0.25, sat-3l: 0.025; source cited in sat_windows.py) plus an
oracle-threshold F1* on the same sample. Raw probabilities are stored to
JSON for offline paired analyses.

Examples:
    .venv/bin/python scripts/eval_sat_windows.py --model sat-3l-sm \
        --spec '[{"text_path": "data/v219/English-EWT/dev/clean/text.txt",
                  "gold_path": "data/v219/English-EWT/dev/clean/gold.json",
                  "para_path": "data/v219/English-EWT/dev/clean/para.json"}]' \
        --grid 16x4,256x64,1024x256 --n-pos 200 --n-neg 200
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("OMP_NUM_THREADS", "4")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="sat-3l-sm",
                    help="wtpsplit SaT model, ONNX (e.g. sat-3l-sm, sat-3l)")
    ap.add_argument("--spec", required=True,
                    help="JSON list of entries or a path to such a JSON file")
    ap.add_argument("--grid", default="16x4,256x64,1024x256",
                    help="comma-separated LxR points")
    ap.add_argument("--n-pos", type=int, default=300)
    ap.add_argument("--n-neg", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--batch-texts", type=int, default=512,
                    help="window texts per predict_proba call")
    ap.add_argument("--only", default=None,
                    help="restrict to entries whose name contains this string")
    ap.add_argument("--out-dir", type=Path,
                    default=ROOT / "results" / "sat_windows")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    sys.path.insert(0, str(ROOT / "src"))
    import numpy as np
    from microsplit.masked import prepare_spec
    from microsplit.paired import sample_counts, sampled_prf, prf_reweighted
    from microsplit.sat_windows import SaTWindowScorer, sat_default_threshold

    grid = [tuple(int(x) for x in p.split("x")) for p in args.grid.split(",")]

    spec = args.spec
    if isinstance(spec, str):
        p = Path(spec)
        spec = (json.loads(p.read_text(encoding="utf-8")) if p.is_file()
                else json.loads(spec))
    entries = prepare_spec(spec)
    if args.only:
        entries = [cd for cd in entries if args.only in cd.name]
    if not entries:
        sys.exit("error: no evaluation entries")

    print(f"loading SaT {args.model} (ONNX, threads {args.threads}) ...",
          flush=True)
    t0 = time.perf_counter()
    scorer = SaTWindowScorer(args.model, threads=args.threads)
    print(f"loaded in {time.perf_counter() - t0:.0f}s; default threshold "
          f"{scorer.threshold} (wtpsplit get_default_threshold: "
          f"{'0.25' if 'sm' in args.model else '0.025'} for {args.model})",
          flush=True)

    out_dir = args.out_dir / args.model
    out_dir.mkdir(parents=True, exist_ok=True)
    star_grid = tuple(round(0.05 * i, 2) for i in range(1, 20))

    hdr = (f"{'entry':<22} {'L':>5} {'R':>5} {'n_win':>6} {'TP~':>7} "
           f"{'FP~':>8} {'FN':>5} {'P':>7} {'R':>7} {'F1':>7} {'F1*':>7} "
           f"{'tau*':>5} {'win/s':>7}")
    all_rows = []
    for cd in entries:
        print(hdr, flush=True)
        for (L, R) in grid:
            rng = np.random.default_rng(args.seed)  # same sample per point
            # -> identical to the masked model's sample at this seed/caps
            idx, w, info = sample_counts(cd.y, rng, args.n_pos, args.n_neg)
            t0 = time.perf_counter()
            probs = scorer.score_canddata(cd, L, R, idx=idx)
            dt = time.perf_counter() - t0
            pred = probs >= scorer.threshold
            res = sampled_prf(cd.y[idx], pred, w, len(cd.gold_np),
                             cd.para, cd.gold_all)
            best = (-1.0, None)
            for tau in star_grid:
                pr = probs >= tau
                rr = sampled_prf(cd.y[idx], pr, w, len(cd.gold_np),
                                 cd.para, cd.gold_all)
                if rr["prf"]["f1"] > best[0]:
                    best = (rr["prf"]["f1"], float(tau))
            row = {"entry": cd.name, "L": L, "R": R, "n_windows": len(idx),
                   "time_s": dt,
                   "windows_per_s": len(idx) / dt if dt > 0 else None,
                   "sample": info, "threshold": scorer.threshold,
                   "counts": res["counts"], "prf": res["prf"],
                   "prf_std": res["prf_std"],
                   "f1_star": best[0], "tau_star": best[1]}
            all_rows.append(row)
            print(f"{cd.name[:22]:<22} {L:>5} {R:>5} {len(idx):>6} "
                  f"{res['counts']['tp']:>7.1f} "
                  f"{res['counts']['fp']:>8.1f} {res['counts']['fn']:>5.0f} "
                  f"{res['prf']['precision']:>7.4f} "
                  f"{res['prf']['recall']:>7.4f} "
                  f"{res['prf']['f1']:>7.4f} {best[0]:>7.4f} {best[1]:>5.2f} "
                  f"{row['windows_per_s']:>7.1f}", flush=True)
            # raw probabilities for offline paired / oracle-threshold work
            safe = cd.name.replace("/", "_")
            out = out_dir / f"{safe}__L{L}_R{R}.json"
            out.write_text(json.dumps({
                "model": args.model, "threshold": scorer.threshold,
                "L": L, "R": R, "seed": args.seed,
                "cand": [int(cd.cand[i]) for i in idx],
                "probs": [float(x) for x in probs],
                "y": [int(cd.y[i]) for i in idx],
                "weights": [float(x) for x in w],
            }, ensure_ascii=False), encoding="utf-8")
    if not all_rows:
        return
    wps = [r["windows_per_s"] for r in all_rows if r["windows_per_s"]]
    mean_f1 = sum(r["prf"]["f1"] for r in all_rows) / len(all_rows)
    mean_star = sum(r["f1_star"] for r in all_rows) / len(all_rows)
    print(f"MEAN over {len(all_rows)} (entry, L, R) rows: F1 {mean_f1:.4f} | "
          f"oracle F1* {mean_star:.4f}")
    print(f"throughput: median {sorted(wps)[len(wps) // 2]:.1f} win/s, "
          f"min {min(wps):.1f}, max {max(wps):.1f} (4-thread ONNX)")


if __name__ == "__main__":
    main()
