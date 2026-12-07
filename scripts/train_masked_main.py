#!/usr/bin/env python
"""Masked-context main training run (RQ1/RQ2 instrument training).

Same protocol as scripts/train_masked.py (random per-example (L,R) draw:
20% full + 80% uniform over the 4x5 grid, pos_frac 0.25, prior-corrected
logits at threshold 0.5, exact-total OneCycle), with the additions the main
run needs:

- architecture: dilations (1,2,4,8,16,32,64,128,256,512,256), half = 1279
  > L_max = 1024, so the leftmost window bytes are not stuck on the single
  boundary tap chain (v2 finding at half = 1024); buffer and readout index
  are derived and logged (buffer = 2*half+1 = 2559, readout at index half);
- dev selection: every epoch, a FIXED seeded stratified sample of
  n_pos gold + n_neg negative candidates per dev set (microsplit.paired),
  scored at (L, R) in {(16,4), (256,64), (1024,256)}; selection metric =
  mean reweighted F1 over sets x points (per-point means logged too);
- dev sets: data/v219 dev splits, variants `clean` and `nopunct_all_lower`
  (paragraph layout), every treebank that has a dev split EXCEPT
  Russian-Taiga; the built dev spec is copied into the run directory;
- training corpus: exactly the entries of the pilot's train spec
  (results/pilot/train_spec.json), copied into the run directory;
- budget: `steps` x `batch` windows, `epochs` = steps/epoch cuts so one
  epoch is ~100,000 windows.

Run layout: results/runs/<name>/ with best.pt, config.json, train_spec.json
(copied), dev_spec.json (built), train.log, metrics.json; PID of this
process is expected to be saved in <name>/PID by the caller.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("OMP_NUM_THREADS", "6")  # before torch import


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="masked-main-s0")
    ap.add_argument("--train-spec", type=Path,
                    default=ROOT / "results/pilot/train_spec.json")
    ap.add_argument("--dev-root", type=Path, default=ROOT / "data/v219")
    ap.add_argument("--dev-variants", nargs="+",
                    default=["clean", "nopunct_all_lower"])
    ap.add_argument("--dev-exclude", nargs="*", default=["Russian-Taiga"])
    ap.add_argument("--dev-n-pos", type=int, default=300)
    ap.add_argument("--dev-n-neg", type=int, default=300)
    ap.add_argument("--dev-grid", default="16x4,256x64,1024x256")
    ap.add_argument("--steps", type=int, default=18_750)  # 1.2M / batch 64
    ap.add_argument("--epochs", type=int, default=12)     # ~100k windows each
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--pos-frac", type=float, default=0.25)
    ap.add_argument("--mix-full", type=float, default=0.2)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--l-max", type=int, default=1024)
    ap.add_argument("--r-max", type=int, default=256)
    ap.add_argument("--dilations", default="1,2,4,8,16,32,64,128,256,512,256")
    ap.add_argument("--width", type=int, default=48)
    ap.add_argument("--dim", type=int, default=16)
    ap.add_argument("--eval-batch", type=int, default=256)
    ap.add_argument("--log-every", type=int, default=250)
    return ap.parse_args(argv)


def build_dev_spec(dev_root: Path, variants: list[str], exclude: set[str]) -> list[dict]:
    if not dev_root.is_dir():
        sys.exit(f"error: dev root {dev_root} not found (v219 data not built?)")
    entries = []
    for tb in sorted(p.name for p in dev_root.iterdir() if p.is_dir()):
        if tb in exclude:
            continue
        dev = dev_root / tb / "dev"
        if not dev.is_dir():
            continue
        for v in variants:
            d = dev / v
            if not (d / "text.txt").is_file():
                print(f"warning: missing {d}, skipping", file=sys.stderr)
                continue
            entries.append({
                "name": f"{tb}__{v}",
                "text_path": str(d / "text.txt"),
                "gold_path": str(d / "gold.json"),
                "para_path": str(d / "para.json"),
                "weight": 1.0,
            })
    if not entries:
        sys.exit("error: no dev sets found")
    return entries


def main(argv=None) -> None:
    args = parse_args(argv)
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    sys.path.insert(0, str(ROOT / "src"))

    import numpy as np
    import torch
    from microsplit.masked import (MaskedPool, MaskedScorer, grid_points,
                                    make_lr_draw, prepare_spec)
    from microsplit.model import ByteFC
    from microsplit.paired import sample_counts, sampled_prf
    from microsplit.train_lib import RunLog

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    dilations = tuple(int(d) for d in args.dilations.split(","))
    model = ByteFC(dim=args.dim, width=args.width, dilations=dilations)
    scorer = MaskedScorer(model, l_max=args.l_max, r_max=args.r_max,
                          pos_frac=args.pos_frac, threshold=args.threshold,
                          batch=args.batch)
    dev_grid = [tuple(int(x) for x in p.split("x")) for p in
                args.dev_grid.split(",")]

    run_dir = ROOT / "results" / "runs" / args.name
    if (run_dir / "best.pt").exists() or (run_dir / "DONE").exists():
        sys.exit(f"error: refusing to overwrite an existing run in {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    log = RunLog(run_dir / "train.log")
    pid = Path("/proc/self").readlink().name if Path("/proc/self").exists() else "?"
    log(f"masked-main run '{args.name}': PID {pid}, threads {args.threads}, "
        f"seed {args.seed}")

    # corpus spec: copy verbatim into the run dir
    train_spec_path = ROOT / "results/runs" / args.name / "train_spec.json"
    shutil.copyfile(args.train_spec, train_spec_path)
    train_spec = json.loads(train_spec_path.read_text(encoding="utf-8"))
    dev_spec = build_dev_spec(args.dev_root, args.dev_variants,
                              set(args.dev_exclude))
    (run_dir / "dev_spec.json").write_text(
        json.dumps(dev_spec, indent=1, ensure_ascii=False), encoding="utf-8")

    log(f"arch: dim {args.dim} width {args.width} dilations {dilations}")
    log(f"rf {scorer.receptive_field} half {scorer.half} -> readout index "
        f"{scorer.q}, buffer {scorer.buf} bytes (= 2*half+1; all non-window "
        f"bytes explicit pad), l_max {args.l_max} r_max {args.r_max}")
    assert scorer.half >= args.l_max, "half must cover L_max"
    log(f"train spec: {len(train_spec)} entries from {args.train_spec}")
    log(f"dev: {len(dev_spec)} sets x {len(dev_grid)} points "
        f"{dev_grid}; sample {args.dev_n_pos} gold + {args.dev_n_neg} negatives "
        f"per set (seeded, fixed across epochs); selection = mean F1")
    log(f"budget: {args.steps} steps x {args.batch} windows = "
        f"{args.steps * args.batch:,} windows over {args.epochs} epochs "
        f"(~{args.steps * args.batch // args.epochs:,} windows/epoch)")

    pool = MaskedPool(prepare_spec(train_spec), scorer)
    log(f"pool: {len(pool.entries)} entries, {pool.total_bytes:,} bytes, "
        f"{pool.tot_pos:,} positives, {pool.tot_neg:,} negatives; pos_frac "
        f"{args.pos_frac}; params "
        f"{sum(p.numel() for p in model.parameters()):,}")
    dev = prepare_spec(dev_spec)
    lr_draw = make_lr_draw(rng, grid_points(), mix_full=args.mix_full)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    total_steps = int(args.steps)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=total_steps)  # exact, no off-by-one
    per_epoch = [total_steps // args.epochs + (1 if i < total_steps % args.epochs else 0)
                 for i in range(args.epochs)]
    assert sum(per_epoch) == total_steps

    def dev_eval():
        per_point = {g: [] for g in dev_grid}
        per_set = {}
        for cd in dev:
            for g in dev_grid:
                rng_eval = np.random.default_rng(args.seed)  # fixed sample
                idx, w, _info = sample_counts(cd.y, rng_eval,
                                              args.dev_n_pos, args.dev_n_neg)
                wins = scorer.build_windows(cd.enc, cd.bb[idx], g[0], g[1])
                probs = scorer.proba(scorer.score_windows(wins,
                                                          batch=args.eval_batch))
                r = sampled_prf(cd.y[idx], probs >= scorer.threshold, w,
                                len(cd.gold_np), cd.para, cd.gold_all)
                per_point[g].append(r["prf"]["f1"])
                per_set.setdefault(cd.name, []).append(r["prf"]["f1"])
        means = {f"{L}x{R}": float(np.mean(v)) for (L, R), v in per_point.items()}
        overall = float(np.mean([x for v in per_point.values() for x in v]))
        return overall, means, per_set

    best = {"f1": -1.0, "epoch": -1, "state": None}
    metrics = []
    done, done_windows = 0, 0
    t_start = time.perf_counter()
    for ep, n_steps in enumerate(per_epoch):
        model.train()
        tot, nb, t0, ep_windows = 0.0, 0, time.perf_counter(), 0
        for _ in range(n_steps):
            windows, ys = pool.sample_batch(rng, args.batch, args.pos_frac, lr_draw)
            opt.zero_grad(set_to_none=True)
            loss = scorer.train_windows(windows, ys)
            loss.backward()
            opt.step()
            sched.step()  # exactly once per step
            done += 1
            done_windows += len(windows)
            ep_windows += len(windows)
            tot += float(loss.item())
            nb += 1
            if done % args.log_every == 0 or done == total_steps:
                dt = time.perf_counter() - t0
                log(f"  step {done}/{total_steps}: loss {tot / max(1, nb):.4f} "
                    f"({ep_windows:,} windows this epoch, "
                    f"{ep_windows / dt:.1f} train win/s, {dt / 60:.1f} min)")
        assert sched.last_epoch == done
        model.eval()
        overall, means, per_set = dev_eval()
        per_set_mean = " ".join(f"{k}:{np.mean(v):.4f}" for k, v in per_set.items())
        point_str = " ".join(f"{k} {v:.5f}" for k, v in means.items())
        log(f"epoch {ep + 1}/{args.epochs}: loss {tot / max(1, nb):.4f} | dev "
            f"mean F1 {overall:.5f} | per-point means {point_str} "
            f"({(time.perf_counter() - t0) / 60:.1f} min incl eval)")
        log(f"  per-set mean F1: {per_set_mean}")
        metrics.append({"epoch": ep, "steps_done": done,
                        "train_loss": tot / max(1, nb),
                        "dev_mean_f1": overall,
                        "dev_point_means": means,
                        "dev_per_set": {k: float(np.mean(v))
                                        for k, v in per_set.items()}})
        if overall > best["f1"]:
            best = {"f1": overall, "epoch": ep,
                    "state": {k: v.detach().clone() for k, v in
                              model.state_dict().items()}}
            scorer.save(run_dir / "best.pt", state_dict=best["state"],
                        dev_f1=overall, epoch=ep, dev_grid=dev_grid,
                        dev_n_pos=args.dev_n_pos, dev_n_neg=args.dev_n_neg)
            log(f"  saved best.pt (dev mean F1 {overall:.5f})")
        (run_dir / "metrics.json").write_text(
            json.dumps(metrics, indent=1), encoding="utf-8")
    assert done == total_steps

    config = {k: v for k, v in vars(args).items()}
    config["dilations"] = list(dilations)
    config["train_spec_source"] = str(args.train_spec)
    config["derived"] = {"receptive_field": scorer.receptive_field,
                         "half": scorer.half, "readout_index": scorer.q,
                         "buffer": scorer.buf}
    (run_dir / "config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    (run_dir / "DONE").write_text(
        f"best dev F1 {best['f1']:.5f} epoch {best['epoch']}\n"
        f"done {time.strftime('%Y-%m-%d %H:%M:%S')}\n",
        encoding="utf-8")
    rate = done_windows / (time.perf_counter() - t_start)
    log(f"done: best dev mean F1 {best['f1']:.5f} (epoch {best['epoch'] + 1}); "
        f"{done_windows:,} windows, {rate:.1f} win/s average including evals")


if __name__ == "__main__":
    main()
