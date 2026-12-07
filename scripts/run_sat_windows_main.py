#!/usr/bin/env python
"""Main experiment: SaT on matched masked windows over the v219 test sets.

Background, resumable (the laptop may suspend): one JSON per
(model, set, condition, point) cell under results/sat_windows/main/<model>/;
finished cells are skipped on restart; a compact line is appended to
results/sat_windows/main/summary.jsonl per cell.

Protocol:
- candidate samples: 400 gold + 400 negatives per (test set, condition),
  seeded SRS of non-paragraph candidates (microsplit.paired.sample_counts),
  written ONCE to results/sat_windows/samples/<set>__<cond>.json with seed
  and source paths so the masked-model evaluation reuses the exact same
  candidates (recorded in every cell JSON as sample_file).
- windowed cells: sat-3l-sm on the 12-point grid
  L in {16,64,256,1024} x R in {0,16,256}; sat-3l reduced to
  (16,16),(64,16),(256,16),(1024,256). Thresholds: wtpsplit defaults
  (sat-3l-sm 0.25, sat-3l 0.025); raw probabilities stored per cell so any
  threshold can be applied later; oracle-threshold F1* reported as
  diagnostic.
- full-text cells ("full"): SaT's probability at the same sampled
  candidates when segmenting the ENTIRE test text. The pilot's stored
  arrays (results/pilot/probs/<model>/<key>.npy) are per-char probability
  arrays over text[:cut]; for the 26/34 (set, condition) pairs whose cut is
  null (kept-full), the array covers the whole text and is reused verbatim
  (convention: prob[i] = boundary after char i == our candidate read at
  p-1). For the 8 truncated pairs the array covers only a prefix, so those
  cells compute the full-text probabilities fresh and store them as
  <set>__<cond>.full.npy for later reuse.
- metric: non-paragraph boundary F1 from inverse-probability reweighted
  counts over the sampled candidates (unbiased; identical estimator for
  every system).
- ordering: nopunct_all_lower before clean; priority points
  (16,16),(256,16),(1024,256) first, then the full-text anchor, then the
  rest of each model's grid.
- timing: time.perf_counter around every cell (sample prep excluded).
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

SM_GRID = [(L, R) for L in (16, 64, 256, 1024) for R in (0, 16, 256)]
NO_SM_GRID = [(16, 16), (64, 16), (256, 16), (1024, 256)]
PRIORITY = [(16, 16), (256, 16), (1024, 256)]


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--v219", type=Path, default=ROOT / "data/v219")
    ap.add_argument("--out", type=Path,
                    default=ROOT / "results/sat_windows/main")
    ap.add_argument("--samples-dir", type=Path,
                    default=ROOT / "results/sat_windows/samples")
    ap.add_argument("--pilot-probs", type=Path,
                    default=ROOT / "results/pilot/probs")
    ap.add_argument("--pilot-cuts", type=Path,
                    default=ROOT / "results/pilot/test_cuts.json")
    ap.add_argument("--n-pos", type=int, default=400)
    ap.add_argument("--n-neg", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--conditions", nargs="+",
                    default=["nopunct_all_lower", "clean"])
    ap.add_argument("--treebanks", nargs="*", default=None)
    return ap.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    sys.path.insert(0, str(ROOT / "src"))
    import numpy as np
    from microsplit.masked import prepare_entry
    from microsplit.paired import sample_counts, sampled_prf
    from microsplit.sat_windows import (SAT_SPLIT_KWARGS, SaTWindowScorer,
                                         sat_default_threshold)

    log_path = args.out / "run.log"
    args.out.mkdir(parents=True, exist_ok=True)
    args.samples_dir.mkdir(parents=True, exist_ok=True)

    def log(msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    tbs = args.treebanks or sorted(
        p.name for p in args.v219.iterdir() if p.is_dir())
    n_sets = 0
    for tb in tbs:
        for c in args.conditions:
            if not (args.v219 / tb / "test" / c).is_dir():
                sys.exit(f"missing {args.v219 / tb / 'test' / c}")
            n_sets += 1
    n_cells = (n_sets * (len(SM_GRID) + 1)    # sat-3l-sm: 12 points + full
               + n_sets * (len(NO_SM_GRID) + 1))  # sat-3l reduced grid + full
    log(f"plan: {len(tbs)} treebanks x {len(args.conditions)} conditions x 2 "
        f"models = {n_cells} result cells; samples {args.n_pos} gold + "
        f"{args.n_neg} negatives, seed {args.seed}; threads {args.threads}")

    # ---- 1. deterministic candidate samples, written ONCE up front
    # (masked-model eval reuses these exact files -> paired comparison)
    cd_cache: dict[tuple[str, str], object] = {}
    pilot_cuts = json.loads(args.pilot_cuts.read_text(encoding="utf-8"))

    def canddata(tb: str, cond: str):
        if (tb, cond) not in cd_cache:
            d = args.v219 / tb / "test" / cond
            entry = {"name": f"{tb}__{cond}",
                     "text_path": str(d / "text.txt"),
                     "gold_path": str(d / "gold.json"),
                     "para_path": str(d / "para.json")
                     if (d / "para.json").is_file() else None,
                     "weight": 1.0}
            cd_cache[(tb, cond)] = prepare_entry(entry)
        return cd_cache[(tb, cond)]

    def sample_file(tb: str, cond: str):
        path = args.samples_dir / f"{tb}__{cond}.json"
        if path.is_file():
            return path, canddata(tb, cond)
        cd = canddata(tb, cond)
        idx, w, info = sample_counts(cd.y, np.random.default_rng(args.seed),
                                     args.n_pos, args.n_neg)
        payload = {
            "seed": args.seed, "n_pos": args.n_pos, "n_neg": args.n_neg,
            "set": tb, "condition": cond,
            "text_path": str(args.v219 / tb / "test" / cond / "text.txt"),
            "gold_path": str(args.v219 / tb / "test" / cond / "gold.json"),
            "para_path": str(args.v219 / tb / "test" / cond / "para.json")
            if (args.v219 / tb / "test" / cond / "para.json").is_file() else None,
            "candidate_index": idx.tolist(),
            "y": [int(cd.y[i]) for i in idx],
            "weights": [float(x) for x in w],
            "n_candidates": int(len(cd.y)),
            "n_pos_pool": info["n_pos_pool"],
            "n_neg_pool": info["n_neg_pool"],
            "sampling": "SRS without replacement, both classes capped; "
                        "weights = pool/kept (inverse probability)",
        }
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
        return path, cd

    t0 = time.perf_counter()
    for tb in tbs:
        for cond in args.conditions:
            sample_file(tb, cond)
    log(f"wrote/verified {n_sets} sample files in {args.samples_dir} "
        f"(seed {args.seed}; {time.perf_counter() - t0:.0f}s) - the masked "
        f"model evaluation MUST reuse these sample_file paths")

    # ---- 2. cell execution, resumable
    scorers: dict[str, SaTWindowScorer] = {}
    full_cache: dict[tuple[str, str, str], np.ndarray] = {}

    def scorer(model: str) -> SaTWindowScorer:
        if model not in scorers:
            t0 = time.perf_counter()
            scorers[model] = SaTWindowScorer(model, threads=args.threads)
            log(f"loaded {model} ONNX in {time.perf_counter() - t0:.0f}s "
                f"(threshold {scorers[model].threshold})")
        return scorers[model]

    def full_probs(model: str, tb: str, cond: str, cd) -> tuple[np.ndarray, str]:
        """Per-char SaT probability array over the ENTIRE test text."""
        if (model, tb, cond) in full_cache:
            return full_cache[(model, tb, cond)], "cache"
        # (a) pilot reuse only when the pilot kept the FULL text
        key = f"{tb}__{cond}"
        npy = args.pilot_probs / model / f"{key}.npy"
        if key in pilot_cuts and pilot_cuts[key].get("cut") is None \
                and npy.is_file():
            arr = np.load(npy)
            if len(arr) == len(cd.text):
                full_cache[(model, tb, cond)] = arr
                return arr, f"pilot:{npy}"
            log(f"WARNING: pilot npy for {key} has {len(arr)} entries but "
                f"text has {len(cd.text)}; computing fresh")
        # (b) fresh full-text pass, cached on disk for restarts
        out_npy = args.out / model / f"{tb}__{cond}.full.npy"
        if out_npy.is_file():
            arr = np.load(out_npy)
            if len(arr) == len(cd.text):
                full_cache[(model, tb, cond)] = arr
                return arr, f"computed:{out_npy}"
        t0 = time.perf_counter()
        arr = np.asarray(next(scorer(model).sat.predict_proba(
            [cd.text], **SAT_SPLIT_KWARGS)))
        dt = time.perf_counter() - t0
        assert len(arr) == len(cd.text), (len(arr), len(cd.text))
        (args.out / model).mkdir(parents=True, exist_ok=True)
        tmp = out_npy.with_suffix(".tmp.npy")
        np.save(tmp, arr)
        tmp.replace(out_npy)
        full_cache[(model, tb, cond)] = arr
        log(f"   full-text pass {model}/{key}: {len(cd.text):,} chars in "
            f"{dt:.0f}s ({len(cd.text) / dt:,.0f} chars/s) -> {out_npy}")
        return arr, f"computed:{out_npy}"

    star_grid = tuple(round(0.05 * i, 2) for i in range(1, 20))

    def run_cell(model: str, tb: str, cond: str, point):
        point_name = "full" if point is None else f"L{point[0]}_R{point[1]}"
        cell_path = args.out / model / f"{tb}__{cond}__{point_name}.json"
        if cell_path.is_file():
            try:
                if "prf" in json.loads(cell_path.read_text(encoding="utf-8")):
                    return None
            except (ValueError, OSError):
                pass
        sf, cd = sample_file(tb, cond)
        sample = json.loads(sf.read_text(encoding="utf-8"))
        idx = np.asarray(sample["candidate_index"], dtype=np.int64)
        w = np.asarray(sample["weights"], dtype=np.float64)
        t0 = time.perf_counter()
        src = None
        if point is None:
            arr, src = full_probs(model, tb, cond, cd)
            cand_pos = [cd.cand[i] for i in idx]
            probs = np.asarray([arr[p - 1] for p in cand_pos], dtype=np.float64)
            kind = "full"
        else:
            probs = scorer(model).score_canddata(cd, point[0], point[1], idx=idx)
            kind = "window"
            src = f"window L={point[0]} R={point[1]}"
        dt = time.perf_counter() - t0
        thr = scorer(model).threshold
        pred = probs >= thr
        res = sampled_prf(cd.y[idx], pred, w, len(cd.gold_np))
        best = (-1.0, None)
        for tau in star_grid:
            rr = sampled_prf(cd.y[idx], probs >= tau, w, len(cd.gold_np))
            if rr["prf"]["f1"] > best[0]:
                best = (rr["prf"]["f1"], float(tau))
        payload = {
            "model": model, "set": tb, "condition": cond, "point": kind,
            **({"L": point[0], "R": point[1]} if point is not None else {}),
            "threshold": thr, "n_windows": int(len(idx)),
            "time_s": dt,
            "windows_per_s": (len(idx) / dt) if dt > 0 and kind == "window" else None,
            "full_source": src if kind == "full" else None,
            "sample_file": str(sf), "seed": args.seed,
            "prf": res["prf"], "counts": res["counts"],
            "f1_star": best[0], "tau_star": best[1],
            "cand": [int(cd.cand[i]) for i in idx],
            "y": [int(cd.y[i]) for i in idx],
            "weights": [float(x) for x in w],
            "probs": [float(x) for x in probs],
        }
        cell_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cell_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False),
                       encoding="utf-8")
        tmp.replace(cell_path)
        compact = {k: v for k, v in payload.items()
                   if k not in ("cand", "y", "weights", "probs")}
        with open(args.out / "summary.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(compact, ensure_ascii=False) + "\n")
        rate = f"{payload['windows_per_s']:.1f} win/s" if kind == "window" \
            else f"{len(cd.text) / dt:,.0f} chars/s full-text"
        log(f"DONE {model} {tb}__{cond} {point_name}: F1 "
            f"{res['prf']['f1']:.4f} (P {res['prf']['precision']:.4f} "
            f"R {res['prf']['recall']:.4f}) F1* {best[0]:.4f} [{rate}]")
        return payload

    # ---- 3. work plan in priority order (nopunct first, priority points
    # first, then the full-text anchors, then the remaining grid points)
    plan: list[tuple[str, str, str, object]] = []
    for model, grid in (("sat-3l-sm", SM_GRID), ("sat-3l", NO_SM_GRID)):
        done = [p for p in PRIORITY if p in grid]     # may miss (64,16)
        for cond in args.conditions:                  # nopunct_all_lower first
            for p in done:
                for tb in tbs:                       # all treebanks per point
                    plan.append((model, tb, cond, p))
        for cond in args.conditions:                  # full-text anchor
            for tb in tbs:
                plan.append((model, tb, cond, None))
        rest = [p for p in grid if p not in done]
        for cond in args.conditions:                  # remaining points
            for p in rest:
                for tb in tbs:
                    plan.append((model, tb, cond, p))

    log(f"executing {len(plan)} cells in priority order; finished cells are "
        f"skipped on restart")
    t_start = time.perf_counter()
    n_done = n_skipped = 0
    for i, (model, tb, cond, point) in enumerate(plan, 1):
        point_name = "full" if point is None else f"L{point[0]}_R{point[1]}"
        if run_cell(model, tb, cond, point) is None:
            n_skipped += 1
            continue
        n_done += 1
        if n_done % 10 == 0:
            with open(args.out / "summary.jsonl", encoding="utf-8") as f:
                finished = sum(1 for _ in f)
            log(f"PROGRESS {finished}/{len(plan)} cells "
                f"({time.perf_counter() - t_start:.0f}s active this run)")
    log(f"ALL DONE: {n_done} computed, {n_skipped} skipped (already "
        f"finished) of {len(plan)}")


if __name__ == "__main__":
    main()
