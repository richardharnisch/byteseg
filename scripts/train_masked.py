#!/usr/bin/env python
"""Train the masked-context model (PLAN.md: "Masked-context model").

One ByteFC (dilated residual byte CNN, default dilations 1,2,...,512,+1 ->
half receptive field 1024) is trained on masked candidate windows: each
example sees only [t-L, t+R) around the candidate; everything outside is
pad. (L, R) is drawn at random per example ("random" mode) or fixed ("check
model" mode, --fixed-lr) so the SAME code trains check models for sanity
checks at single grid points.

Class balance is documented and corrected at evaluation: examples are drawn
at --pos-frac positives (default 0.25; natural rate ~5.7%), and the logit is
prior-corrected by -log(pos_frac / (1 - pos_frac)) before thresholding.

Config via JSON file (--config) or CLI flags; CLI wins. JSON form:

    {
      "name": "masked-r1", "steps": 12000, "epochs": 8, "batch": 32,
      "lr": 0.001, "seed": 0, "threads": 4,
      "arch": {"dim": 16, "width": 48,
               "dilations": [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1]},
      "pos_frac": 0.25, "mix_full": 0.2, "threshold": 0.5,
      "fixed_lr": null,            // or [256, 64] for a check model
      "eval_lr": [1024, 256],     // dev-eval grid point for model selection
      "eval_sample_total": 2000,
      "train": [{"text_path": "...", "gold_path": "...", "weight": 1.0}],
      "dev":   [{"text_path": "...", "gold_path": "..."}]
    }

`train`/`dev` also accept a path to a JSON file with such a list. Dev F1
per epoch is computed with the true masked eval path on a stratified sample
(all positives + negatives, reweighted); the best mean dev F1 checkpoint is
kept (deep-copied state). Artifacts in results/runs/<name>/: best.pt,
config.json, train.log, metrics.json, dev_probs.json. Existing run
directories are never overwritten.

Natural-class-ratio note: within a batch, BCE weights examples equally, so
the model's implicit positive rate is exactly pos_frac; the prior-shift
correction (scorer.correct_logits) removes it.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("OMP_NUM_THREADS", "4")  # before torch import


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path)
    ap.add_argument("--name")
    ap.add_argument("--steps", type=int)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch", type=int, help="masked windows per step")
    ap.add_argument("--lr", type=float)
    ap.add_argument("--weight-decay", type=float)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--threads", type=int, help="torch.set_num_threads (default 4)")
    ap.add_argument("--dim", type=int)
    ap.add_argument("--width", type=int)
    ap.add_argument("--dilations", help="comma-separated, e.g. 1,2,4,...,512,1")
    ap.add_argument("--pos-frac", type=float, dest="pos_frac")
    ap.add_argument("--mix-full", type=float, dest="mix_full")
    ap.add_argument("--fixed-lr", help="fixed (L,R) check model, e.g. 256,64")
    ap.add_argument("--threshold", type=float)
    ap.add_argument("--eval-lr", help="dev-eval point, e.g. 1024,256")
    ap.add_argument("--eval-sample-total", type=int, dest="eval_sample_total")
    ap.add_argument("--train")
    ap.add_argument("--dev")
    ap.add_argument("--log-every", type=int, dest="log_every")
    ap.add_argument("--out-root", type=Path, default=ROOT / "results" / "runs")
    return ap.parse_args(argv)


@dataclass
class MaskedTrainConfig:
    name: str = "masked-run"
    steps: int = 300
    epochs: int = 3
    batch: int = 32
    lr: float = 1e-3
    weight_decay: float = 1e-4
    seed: int = 0
    threads: int = 4
    arch: dict = field(default_factory=lambda: {
        "dim": 16, "width": 48,
        "dilations": [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1]})
    l_max: int = 1024
    r_max: int = 256
    pos_frac: float = 0.25
    mix_full: float = 0.2
    threshold: float = 0.5
    fixed_lr: list | None = None
    eval_lr: list | None = None   # default: the fixed point, or (1024, 256)
    eval_sample_total: int = 2000
    eval_batch: int = 512
    log_every: int = 50
    train: list = field(default_factory=list)
    dev: list = field(default_factory=list)


def build_raw_config(args) -> dict:
    cfg: dict = {}
    if args.config:
        cfg = json.loads(args.config.read_text(encoding="utf-8"))
    cli = {"name": args.name, "steps": args.steps, "epochs": args.epochs,
           "batch": args.batch, "lr": args.lr, "weight_decay": args.weight_decay,
           "seed": args.seed, "threads": args.threads, "pos_frac": args.pos_frac,
           "mix_full": args.mix_full, "threshold": args.threshold,
           "eval_sample_total": args.eval_sample_total,
           "log_every": args.log_every, "train": args.train, "dev": args.dev,
           "out_root": str(args.out_root)}
    if args.fixed_lr:
        cli["fixed_lr"] = [int(x) for x in args.fixed_lr.split(",")]
    if args.eval_lr:
        cli["eval_lr"] = [int(x) for x in args.eval_lr.split(",")]
    arch_cli: dict = {}
    if args.dim is not None:
        arch_cli["dim"] = args.dim
    if args.width is not None:
        arch_cli["width"] = args.width
    if args.dilations:
        arch_cli["dilations"] = [int(d) for d in args.dilations.split(",")]
    if arch_cli:
        cfg.setdefault("arch", {}).update(arch_cli)
    for k, v in cli.items():
        if v is not None:
            cfg[k] = v
    if not cfg.get("name"):
        sys.exit("error: --name (or config 'name') is required")
    if not cfg.get("train"):
        sys.exit("error: training corpus spec required (--train or config 'train')")
    if not cfg.get("dev"):
        sys.exit("error: dev corpus spec required (--dev or config 'dev')")
    return cfg


def to_spec(v):
    if isinstance(v, str):
        p = Path(v)
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() \
            else json.loads(v)
    return v


def main(argv=None) -> None:
    args = parse_args(argv)
    raw = build_raw_config(args)
    threads = int(raw.get("threads", 4) or 4)
    os.environ["OMP_NUM_THREADS"] = str(threads)

    sys.path.insert(0, str(ROOT / "src"))
    import numpy as np
    import torch
    from microsplit.masked import (MaskedPool, MaskedScorer, eval_point as
                                   eval_dev_point, grid_points, make_lr_draw,
                                   prepare_spec)
    from microsplit.model import ByteFC
    from microsplit.train_lib import RunLog

    torch.set_num_threads(threads)
    if "arch" in raw:
        a = dict(raw["arch"])
        a["dilations"] = list(a.get(
            "dilations", [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1]))
        raw["arch"] = a
    fields = {f.name for f in MaskedTrainConfig.__dataclass_fields__.values()}
    raw = {k: v for k, v in raw.items() if k in fields or k == "out_root"}
    cfg = MaskedTrainConfig(**{k: v for k, v in raw.items() if k in fields})
    cfg.train = to_spec(cfg.train)
    cfg.dev = to_spec(cfg.dev)

    out_root = Path(raw.get("out_root", ROOT / "results" / "runs"))
    run_dir = out_root / cfg.name
    if run_dir.exists():
        sys.exit(f"error: refusing to overwrite existing run directory {run_dir}")
    run_dir.mkdir(parents=True)
    log = RunLog(run_dir / "train.log")

    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    model = ByteFC(**cfg.arch)
    scorer = MaskedScorer(model, l_max=cfg.l_max, r_max=cfg.r_max,
                         pos_frac=cfg.pos_frac, threshold=cfg.threshold,
                         batch=cfg.batch)
    fixed = tuple(cfg.fixed_lr) if cfg.fixed_lr else None
    eval_lr = tuple(cfg.eval_lr) if cfg.eval_lr else (fixed or (1024, 256))
    cfg.eval_lr = [int(eval_lr[0]), int(eval_lr[1])]  # record the effective point
    lr_draw = make_lr_draw(rng, grid_points(), cfg.mix_full, fixed)
    pool = MaskedPool(prepare_spec(cfg.train), scorer)
    log(f"run '{cfg.name}': threads {threads}, seed {cfg.seed}, "
        f"batch {cfg.batch} windows/step, steps {cfg.steps} in {cfg.epochs} epochs")
    log(f"arch: dim {model.dim} width {model.width} dilations {model.dilations}")
    log(f"rf {scorer.receptive_field} half {scorer.half} -> readout index "
        f"{scorer.q}, buffer {scorer.buf} bytes "
        f"(= 2*half+1: full rf inside the buffer, all non-window bytes padded)")
    log(f"grid: {grid_points()}; mix_full {cfg.mix_full}; fixed_lr "
        f"{fixed if fixed else 'no (random draw)'}; dev eval at {eval_lr}")
    log(f"pool: {len(pool.entries)} entries, {pool.total_bytes:,} bytes, "
        f"{pool.tot_pos:,} positives, {pool.tot_neg:,} negatives; "
        f"pos_frac {cfg.pos_frac} (prior shift "
        f"{-float(np.log(cfg.pos_frac / (1 - cfg.pos_frac))):+.4f})")
    log(f"params: {sum(p.numel() for p in model.parameters()):,}")

    dev = prepare_spec(cfg.dev)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                            weight_decay=cfg.weight_decay)
    total_steps = int(cfg.steps)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=cfg.lr, total_steps=total_steps)  # exact, no off-by-one
    per_epoch = [total_steps // cfg.epochs + (1 if i < total_steps % cfg.epochs else 0)
                 for i in range(cfg.epochs)]
    assert sum(per_epoch) == total_steps

    best = {"f1": -1.0, "epoch": -1, "state": None}
    metrics = []
    done = 0
    done_windows = 0
    t_start = time.perf_counter()
    for ep, n_steps in enumerate(per_epoch):
        model.train()
        tot, nb, t0, ep_windows = 0.0, 0, time.perf_counter(), 0
        for _ in range(n_steps):
            windows, ys = pool.sample_batch(rng, cfg.batch, cfg.pos_frac, lr_draw)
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
            if done % cfg.log_every == 0 or done == total_steps:
                dt = time.perf_counter() - t0
                log(f"  step {done}/{total_steps}: loss {tot / max(1, nb):.4f} "
                    f"({ep_windows} windows this epoch, "
                    f"{ep_windows / dt:.1f} train win/s, {dt:.0f}s)")
        assert sched.last_epoch == done
        # dev eval on the true masked path at eval_lr (fixed sample)
        model.eval()
        per = {}
        for cd in dev:
            rng_eval = np.random.default_rng(cfg.seed)  # same sample each epoch
            r = eval_dev_point(scorer, cd, eval_lr[0], eval_lr[1], rng_eval,
                               max_total=cfg.eval_sample_total,
                               batch=cfg.eval_batch)
            per[cd.name] = r
        mean_f1 = sum(r["prf"]["f1"] for r in per.values()) / len(per)
        mean_std = sum(r["prf_std"]["f1"] for r in per.values()) / len(per)
        det = " ".join(
            f"{k} {v['prf']['f1']:.4f}" for k, v in per.items())
        log(f"epoch {ep + 1}/{cfg.epochs}: loss {tot / max(1, nb):.4f} | dev "
            f"mean F1 {mean_f1:.5f} (std-F1 {mean_std:.5f}) at L={eval_lr[0]} "
            f"R={eval_lr[1]} | {det}")
        metrics.append({"epoch": ep, "steps_done": done,
                        "train_loss": tot / max(1, nb), "dev_mean_f1": mean_f1,
                        "dev_mean_f1_std_metric": mean_std,
                        "per_entry": per})
        if mean_f1 > best["f1"]:
            best = {"f1": mean_f1, "epoch": ep,
                    "state": {k: v.detach().clone() for k, v in
                              model.state_dict().items()}}
            scorer.save(run_dir / "best.pt", state_dict=best["state"],
                        dev_f1=mean_f1, epoch=ep, fixed_lr=fixed,
                        eval_lr=list(eval_lr))
            log(f"  saved best.pt (dev mean F1 {mean_f1:.5f})")
    assert done == total_steps

    # dev probabilities of the best model at the eval point (sampled subset)
    scorer_best = MaskedScorer.load(run_dir / "best.pt")
    assert scorer_best.receptive_field == scorer.receptive_field
    dump = {"L": eval_lr[0], "R": eval_lr[1], "pos_frac": cfg.pos_frac,
            "sampled": {}}
    from microsplit.masked import stratified_select
    for cd in dev:
        rng_eval = np.random.default_rng(cfg.seed)
        idx, w, rho = stratified_select(cd.y, rng_eval, cfg.eval_sample_total)
        windows = scorer_best.build_windows(cd.enc, cd.bb[idx],
                                            eval_lr[0], eval_lr[1])
        probs = scorer_best.proba(scorer_best.score_windows(windows,
                                                            batch=cfg.eval_batch))
        dump["sampled"][cd.name] = {
            "cand": [int(cd.cand[i]) for i in idx],
            "probs": [float(p) for p in probs],
            "y": [int(cd.y[i]) for i in idx],
            "weights": [float(x) for x in w],
        }
    (run_dir / "dev_probs.json").write_text(
        json.dumps(dump, ensure_ascii=False), encoding="utf-8")

    total_t = time.perf_counter() - t_start
    cfg_out = {k: (list(v) if isinstance(v, tuple) else v)
               for k, v in vars(cfg).items()}
    cfg_out["train"] = [{k: str(v) for k, v in e.items()} for e in cfg.train]
    cfg_out["dev"] = [{k: str(v) for k, v in e.items()} for e in cfg.dev]
    cfg_out["margins"] = {"receptive_field": scorer.receptive_field,
                          "half": scorer.half, "readout_index": scorer.q,
                          "buffer": scorer.buf}
    cfg_out["out_root"] = str(out_root)
    (run_dir / "config.json").write_text(
        json.dumps(cfg_out, indent=2, ensure_ascii=False), encoding="utf-8")
    (run_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8")
    log(f"done: best dev F1 {best['f1']:.5f} (epoch {best['epoch'] + 1}); "
        f"{done_windows:,} windows in {total_t / 60:.1f} train min "
        f"({done_windows / (time.perf_counter() - t_start):.1f} win/s incl dev)")
    log(f"artifacts in {run_dir}")


if __name__ == "__main__":
    main()
