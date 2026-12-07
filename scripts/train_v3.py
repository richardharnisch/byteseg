#!/usr/bin/env python
"""Train Microsplit v3 (RF-aware margins, real-edge training, weighted corpora).

Configuration via CLI flags or a JSON file (--config); CLI flags override the
JSON. JSON format (all keys optional unless marked):

    {
      "name": "r128",                      # run dir: <out_root>/<name>
      "steps": 12000,                      # TOTAL optimizer steps (required)
      "epochs": 8,                         # dev-eval points; 150/8 steps each
      "batch": 8,
      "lr": 0.001,
      "seed": 0,
      "threads": 4,                        # torch.set_num_threads; capped by plan
      "arch": {"dim": 16, "width": 48, "dilations": [1, 2, 4, 8, 16, 32, 64]},
      "chunk": null,                       # default: max(2048, 8 * safe(rf))
      "edge_frac": 0.05,                   # chunks anchored at a real text edge
      "threshold": 0.5,                    # dev-F1 threshold
      "train": [                           # corpus spec (required)
        {"text_path": "data/built/English-EWT/train/text.txt",
         "gold_path": "data/built/English-EWT/train/gold.json",
         "para_path": "data/built/English-EWT/train/para.json",  # optional
         "weight": 1.0}
      ],
      "dev": [ ... same format ... ]
    }

`train`/`dev` also accept a path to a JSON file holding such a list. Entries
are sampled in proportion to their `weight`. Paragraph-end offsets are hard
boundaries: excluded from the loss, added for free at dev evaluation
(from para.json if present, else computed from the text). Relative paths
resolve against the working directory.

Artifacts (results/runs/<name> by default): best.pt (best mean dev F1,
deep-copied state dict, real arch + receptive field), config.json, train.log,
metrics.json, dev_probs.json. An existing run directory is NEVER
overwritten.

Examples:
    .venv/bin/python scripts/train_v3.py --config /tmp/smoke.json
    .venv/bin/python scripts/train_v3.py --name smoke --steps 150 --epochs 3 \
        --threads 4 \
        --train '[
          {"text_path": "data/built/English-EWT/train/text.txt",
           "gold_path": "data/built/English-EWT/train/gold.json", "weight": 1.0}]' \
        --dev '[{"text_path": "data/built/English-EWT/dev/text.txt",
                 "gold_path": "data/built/English-EWT/dev/gold.json"}]'
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# default thread cap per PLAN.md (engineering rules); must be set BEFORE
# torch is imported (train_lib imports torch).
os.environ.setdefault("OMP_NUM_THREADS", "4")


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, help="JSON config file")
    ap.add_argument("--name", help="run name -> <out_root>/<name>")
    ap.add_argument("--steps", type=int, help="total optimizer steps")
    ap.add_argument("--epochs", type=int, help="number of dev evals (per epoch)")
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--threads", type=int, default=None,
                    help="torch.set_num_threads (default 4, plan cap)")
    ap.add_argument("--dim", type=int, help="embedding dim")
    ap.add_argument("--width", type=int, help="conv width")
    ap.add_argument("--dilations", help="comma-separated, e.g. 1,2,4,...,256")
    ap.add_argument("--chunk", type=int, default=None,
                    help="training chunk bytes (default max(2048, 8*safe))")
    ap.add_argument("--edge-frac", type=float, default=None)
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--train", help="training corpus spec: JSON list or path")
    ap.add_argument("--dev", help="dev corpus spec: JSON list or path")
    ap.add_argument("--out-root", type=Path, default=ROOT / "results" / "runs",
                    help="run directory root (default results/runs)")
    return ap.parse_args(argv)


def build_config(args: argparse.Namespace) -> dict:
    cfg: dict = {}
    if args.config:
        cfg = json.loads(args.config.read_text(encoding="utf-8"))
    cli = {
        "name": args.name, "steps": args.steps, "epochs": args.epochs,
        "batch": args.batch, "lr": args.lr, "seed": args.seed,
        "threads": args.threads, "chunk": args.chunk,
        "edge_frac": args.edge_frac, "threshold": args.threshold,
        "train": args.train, "dev": args.dev, "out_root": str(args.out_root),
    }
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


def main(argv=None) -> None:
    args = parse_args(argv)
    raw_cfg = build_config(args)

    # resolve spec paths/strings WITHOUT importing torch (spec entries may be
    # inline JSON strings or file paths)
    def to_spec(v):
        if isinstance(v, str):
            p = Path(v)
            return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else json.loads(v)
        return v

    threads = int(raw_cfg.get("threads", 4) or 4)
    os.environ["OMP_NUM_THREADS"] = str(threads)

    sys.path.insert(0, str(ROOT / "src"))
    from microsplit.train_lib import TrainConfig, run_training

    if "arch" in raw_cfg:
        a = dict(raw_cfg["arch"])
        a["dilations"] = list(a.get("dilations", [1, 2, 4, 8, 16, 32, 64]))
        raw_cfg["arch"] = a

    fields = {f.name for f in TrainConfig.__dataclass_fields__.values()}
    cfg = TrainConfig(**{k: v for k, v in raw_cfg.items() if k in fields})
    cfg.train = to_spec(cfg.train)
    cfg.dev = to_spec(cfg.dev)
    cfg.name = str(cfg.name)

    out_root = Path(raw_cfg.get("out_root", ROOT / "results" / "runs"))
    run_dir = out_root / cfg.name
    if run_dir.exists():
        sys.exit(f"error: refusing to overwrite existing run directory {run_dir}")
    run_dir.mkdir(parents=True)
    run_training(cfg, run_dir)


if __name__ == "__main__":
    main()
