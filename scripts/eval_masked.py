#!/usr/bin/env python
"""Evaluate a trained masked-context model over the (L, R) grid.

For every grid point and every corpus entry: all non-paragraph gold
candidates are kept, negatives are kept as a seeded random sample up to
--max-total total candidates (or all of them with --all), and F1 is computed
from reweighted counts (FP/TN estimated with inverse-probability weights,
which is unbiased; see tests/test_masked.py). Raw timings use
time.perf_counter around the full per-candidate masked path (window build +
forward + threshold), so windows/s here is the deployment figure.

Examples:
    .venv/bin/python scripts/eval_masked.py --run results/runs/masked-smoke \
        --spec '[{"text_path": "data/built/English-EWT/dev/text.txt",
                  "gold_path": "data/built/English-EWT/dev/gold.json"}]' \
        --max-total 2000 --seed 0
    .venv/bin/python scripts/eval_masked.py --run ... --spec file.json --all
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
    ap.add_argument("--run", type=Path,
                    help="training run directory containing best.pt "
                         "(loads arch/RF/pos_frac/threshold from it)")
    ap.add_argument("--ckpt", type=Path, help="explicit checkpoint path instead of --run")
    ap.add_argument("--spec", required=True,
                    help="JSON list of entries or a path to such a JSON file")
    ap.add_argument("--grid", default="default",
                    help="'default' = the 4x5 grid, or 'L1xR1,L2xR2,...' e.g. "
                         "'1024x256,256x64'")
    ap.add_argument("--max-total", type=int, default=2000,
                    help="stratified sample size per entry and grid point "
                         "(all positives + negatives up to this total)")
    ap.add_argument("--all", action="store_true", help="exhaustive evaluation")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threshold", type=float, default=None,
                    help="override the checkpoint threshold (on the "
                         "prior-corrected probability)")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", type=Path, default=None,
                    help="output JSON (default <run>/eval_grid_<name>.json)")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    sys.path.insert(0, str(ROOT / "src"))
    import numpy as np
    import torch
    from microsplit.masked import (MaskedScorer, eval_point, grid_points,
                                   prepare_spec, stratified_select)

    torch.set_num_threads(args.threads)
    if not args.run and not args.ckpt:
        sys.exit("error: --run or --ckpt required")
    ckpt = args.ckpt or (args.run / "best.pt")
    scorer = MaskedScorer.load(ckpt)
    if args.threshold is not None:
        scorer.threshold = float(args.threshold)

    if args.grid == "default":
        grid = grid_points()
    else:
        grid = [tuple(int(x) for x in p.split("x")) for p in args.grid.split(",")]

    entries_spec = args.spec
    if isinstance(entries_spec, str):
        p = Path(entries_spec)
        entries_spec = (json.loads(p.read_text(encoding="utf-8"))
                        if p.is_file() else json.loads(entries_spec))
    entries = prepare_spec(entries_spec)
    max_total = None if args.all else args.max_total

    star_grid = tuple(round(0.05 * i, 2) for i in range(1, 20))  # 0.05..0.95
    print(f"checkpoint: {ckpt} (rf {scorer.receptive_field}, half "
          f"{scorer.half}, buffer {scorer.buf}, readout {scorer.q}, pos_frac "
          f"{scorer.pos_frac}, threshold {scorer.threshold})")
    print(f"threads {args.threads}; grid has {len(grid)} points; sample: "
          f"{'EXHAUSTIVE' if args.all else f'all positives + negatives up to {args.max_total}'}")
    hdr = (f"{'entry':<22} {'L':>5} {'R':>5} {'n_win':>6} {'rho':>6} {'TP':>6} "
           f"{'FP~':>8} {'FN':>5} {'P':>7} {'R':>7} {'F1':>7} {'F1std':>7} "
           f"{'F1*':>7} {'tau*':>5} {'win/s':>7}")
    results = {}
    all_rows = []
    for cd in entries:
        print(hdr)
        rows = []
        t_entry = 0.0
        for (L, R) in grid:
            rng = np.random.default_rng(args.seed)  # identical sample per point
            t0 = time.perf_counter()
            r = eval_point(scorer, cd, L, R, rng, max_total,
                           threshold=scorer.threshold,
                           batch=args.batch, star_grid=star_grid)
            dt = time.perf_counter() - t0
            r["time_s"] = dt
            r["windows_per_s"] = r["n_windows"] / dt if dt > 0 else None
            t_entry += dt
            rows.append(r)
            f1s = r.get("f1_star")
            tau = r.get("tau_star")
            print(f"{cd.name[:22]:<22} {L:>5} {R:>5} {r['n_windows']:>6} "
                  f"{r['rho']:>6.3f} {r['counts']['tp']:>6} "
                  f"{r['counts']['fp_hat']:>8.1f} {r['counts']['fn']:>5} "
                  f"{r['prf']['precision']:>7.4f} {r['prf']['recall']:>7.4f} "
                  f"{r['prf']['f1']:>7.4f} {r['prf_std']['f1']:>7.4f} "
                  f"{(f1s if f1s is not None else float('nan')):>7.4f} "
                  f"{(tau if tau is not None else float('nan')):>5.2f} "
                  f"{r['windows_per_s']:>7.1f}")
        results[cd.name] = rows
        all_rows.extend(rows)
        n_tot = sum(r["n_windows"] for r in rows)
        print(f"entry {cd.name}: {n_tot:,} windows in {t_entry:.1f}s "
              f"({n_tot / t_entry if t_entry else 0:.1f} win/s over the grid)")
    mean_f1 = (sum(r["prf"]["f1"] for r in all_rows) / len(all_rows)
               if all_rows else 0.0)
    mean_fstar = (sum(r.get("f1_star", 0.0) for r in all_rows) / len(all_rows)
                  if all_rows else 0.0)
    print(f"MEAN over {len(all_rows)} (entry, L, R) rows: F1 {mean_f1:.4f} | "
          f"oracle-threshold F1* {mean_fstar:.4f}")

    out = args.out or (args.run / f"eval_grid_{int(time.time())}.json")
    payload = {"checkpoint": str(ckpt), "threshold": scorer.threshold,
               "pos_frac": scorer.pos_frac, "grid": [list(g) for g in grid],
               "max_total": max_total, "seed": args.seed,
               "mean_f1": mean_f1, "mean_f1_star": mean_fstar,
               "results": results}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1, ensure_ascii=False),
                   encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
