#!/usr/bin/env python
"""Train the S1 student (LocalSubwordTransformer) on view-mixed blocks.

CLI over microsplit/student_train.py.  Data: data/student/<name>/<lang>.npz
(built by scripts/student/build_blocks.py).  Loss: BCE with soft targets
(target/255) over unmasked (edge-masked) positions.  Optimizer AdamW with
linear warm-up then cosine decay.  Dev evaluation every --eval-every steps
on TWO dev sources (PHASE1_CPU_PLAN.md section 3 "Selection"): the
held-out web dev text (teacher clean-view boundaries as gold) and the UD
v2.13 dev split of the benchmark's treebank per language (gold = sentence
ends, asserted evaluation-clean against the benchmark test sets), in the
views clean/nopunct_lower/moses_lower (web) and clean + every trained
view (UD) through the one-pass inference chunk plan.  Criterion = the
documented combination (default --dev-criterion-mix mean: the mean of
the web-dev and UD-dev macro F1, each = mean over languages of (clean
F1 + mean noisy F1)/2 at the single best threshold of the 0.05..0.95
grid; "web" or "ud" or "web:W,ud:U" weights also accepted).
Resumable via last.pt.

Logs into <out>: train_log.jsonl, dev_log.jsonl, best.pt, best.json,
last.pt, train_summary.json.

Example:
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 nice -n 10 \\
        .venv/bin/python scripts/student/train_student.py \\
        --config s1_8L_d192_w128 --data data/student/pilot \\
        --out results/student/p1a --seed 0 --threads 2 --batch 16 \\
        --lr 6e-4 --warmup 1000 --epochs 1 --eval-every 500 \\
        --dev-langs en de fr --dev-chars 60000
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

THREAD_ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def set_thread_env(threads: int) -> None:
    for v in THREAD_ENV:
        os.environ[v] = str(int(threads))
    os.environ["TOKENIZERS_PARALLELISM"] = "false"


def resolve_device(spec: str) -> str:
    """Map {cpu, cuda, auto} to a concrete torch device string. Training
    is fp32 on every device (no autocast, no fp16 - the target GPU has
    no tensor cores)."""
    import torch

    if spec == "cpu":
        return "cpu"
    if spec == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if spec == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit(
                "--device cuda: torch.cuda.is_available() is False")
        return "cuda"
    raise SystemExit(f"--device: unknown device {spec!r}")


class GpuUtilSampler:
    """Samples nvidia-smi GPU utilization in a daemon thread (no extra
    dependencies); start() before training, stop() -> summary dict.

    The utilization samples back the starvation claim of deliverable A:
    if the data loading starved the GPU, util collapses between steps.
    """

    def __init__(self, interval_s: float = 1.0):
        self.interval_s = float(interval_s)
        self.samples: list[int] = []
        self._stop = threading.Event()
        self._th: threading.Thread | None = None

    def _sample_once(self) -> int | None:
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=utilization.gpu",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5)
            return int(out.stdout.strip().splitlines()[0])
        except Exception:
            return None

    def _loop(self):
        while not self._stop.is_set():
            v = self._sample_once()
            if v is not None:
                self.samples.append(v)
            self._stop.wait(self.interval_s)

    def start(self) -> None:
        if self._th is not None:
            return
        self._th = threading.Thread(target=self._loop, daemon=True,
                                    name="gpu-util")
        self._th.start()

    def stop(self) -> dict:
        self._stop.set()
        if self._th is not None:
            self._th.join(timeout=self.interval_s + 5.0)
            self._th = None
        s = self.samples
        return {"samples": len(s),
                "util_mean": (sum(s) / len(s)) if s else None,
                "util_max": max(s) if s else None,
                "interval_s": self.interval_s}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Train the S1 student (LocalSubwordTransformer) on "
                    "view-mixed blocks (see module docstring)")
    ap.add_argument("--config", required=True,
                    help="key of students.S1_CONFIGS")
    ap.add_argument("--data", type=Path, required=True,
                    help="data/student/<name> (with <lang>.npz files)")
    ap.add_argument("--out", type=Path, required=True,
                    help="results/student/<run>/ output directory")
    ap.add_argument("--langs", nargs="+", default=None,
                    help="train languages (default: all in the manifest)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--batch", type=int, default=16,
                    help="blocks per step")
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--max-steps", type=int, default=0,
                    help="override the step count (smoke/probe runs)")
    ap.add_argument("--epochs", type=float, default=1.0,
                    help="passes over the block set (with --max-steps "
                         "0; default 1)")
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--embed-init", choices=["pca", "random"],
                    default="pca")
    ap.add_argument("--freeze-embed-steps", type=int, default=0)
    ap.add_argument("--edge-mask", dest="edge_mask",
                    action=argparse.BooleanOptionalAction, default=True,
                    help="exclude the first W//2 and last W-1-W//2 "
                         "positions of every block from the loss "
                         "(default on)")
    ap.add_argument("--schedule", choices=["cosine", "linear"],
                    default="cosine")
    ap.add_argument("--pos-offsets", dest="pos_offsets",
                    action=argparse.BooleanOptionalAction, default=True,
                    help="random per-row position-offset augmentation "
                         "(default on)")
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--dev-langs", nargs="+", default=None)
    ap.add_argument("--dev-chars", type=int, default=120_000)
    ap.add_argument("--dev-views", nargs="+",
                    default=["clean", "nopunct_lower", "moses_lower"])
    ap.add_argument("--ud-dev", dest="ud_dev",
                    action=argparse.BooleanOptionalAction, default=True,
                    help="add the UD v2.13 dev splits of the benchmark "
                         "treebanks as a second dev source (default on)")
    ap.add_argument("--ud-dev-root", type=Path,
                    default=ROOT / "data" / "sateval" / "external" / "ud"
                    / "v2.13",
                    help="root of the benchmark UD v2.13 treebanks "
                         "(<root>/<treebank>/*-ud-dev.conllu)")
    ap.add_argument("--evalsets-dir", type=Path,
                    default=ROOT / "data" / "sateval" / "evalsets",
                    help="data/sateval/evalsets: used ONLY for the "
                         "assertion that no UD dev sentence occurs in "
                         "the benchmark test sets of its language")
    ap.add_argument("--dev-criterion-mix", default="mean",
                    help="combination of the web-dev and UD-dev macro "
                         "criteria: 'mean' (default), 'web', 'ud' or "
                         "'web:W,ud:U' weights")
    ap.add_argument("--dev-batch", type=int, default=16)
    ap.add_argument("--device", choices=["cpu", "cuda", "auto"],
                    default="cpu",
                    help="torch device for the model, batches, loss and "
                         "dev evaluation (fp32 everywhere; default cpu, "
                         "so codeserver behaviour is unchanged)")
    ap.add_argument("--prefetch", type=int, default=1,
                    help="batches read ahead by the background block "
                         "reader thread (0 = synchronous reads)")
    ap.add_argument("--resume", action="store_true",
                    help="resume from <out>/last.pt (default: auto if it "
                         "exists)")
    ap.add_argument("--fresh", action="store_true",
                    help="ignore/delete existing state and start over")
    return ap


def main() -> None:
    ap = build_parser()
    args = ap.parse_args()

    set_thread_env(args.threads)

    import numpy as np
    import torch

    from microsplit import student_data as sdata
    from microsplit import student_train as st
    from microsplit.students import S1_CONFIGS

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)

    device = resolve_device(args.device)
    if device == "cuda":
        print(f"device cuda: {torch.cuda.get_device_name(0)} "
              f"(compute {torch.cuda.get_device_capability(0)}), "
              f"torch {torch.__version__}, "
              f"cuda {torch.version.cuda}", flush=True)
    else:
        print(f"device {device} (torch {torch.__version__})", flush=True)

    cfg = S1_CONFIGS[args.config]
    data_dir = Path(args.data)
    manifest_path = data_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    langs = args.langs or [l for l in manifest["langs"]
                           if (data_dir / f"{l}.npz").exists()]
    block_tokens = manifest["block_tokens"]

    # ---- block store (lazy per-step reads) --------------------------
    specs = [(lang, data_dir / f"{lang}.npz") for lang in langs]
    store = st.BlockStore(specs, block_tokens)
    n_blocks = store.n_blocks
    steps_per_epoch = max(1, (n_blocks + args.batch - 1) // args.batch)
    if args.max_steps > 0:
        total_steps = args.max_steps
    else:
        total_steps = int(steps_per_epoch * args.epochs)
    print(f"{args.config}: {n_blocks} blocks over {len(langs)} langs, "
          f"batch {args.batch} -> {total_steps} steps", flush=True)

    # ---- model -------------------------------------------------------
    t0 = time.perf_counter()
    model = st.build_model(cfg, embed_init=args.embed_init, seed=args.seed)
    model = model.to(device)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    print(f"model built ({time.perf_counter() - t0:.1f}s, "
          f"embed-init {args.embed_init}, device {device})", flush=True)

    # ---- dev packs ---------------------------------------------------
    # data_root = the dir containing corpus/<lang>/ and targets/<lang>/
    # (the distill_pilot tree that build_blocks used)
    data_root = Path(manifest["corpus_root"]).parent
    dev_packs = {}
    dev_langs = args.dev_langs or []
    for lang in dev_langs:
        dev_packs[lang] = st.load_dev_pack(
            data_root, lang, args.dev_chars, views=args.dev_views)

    # ---- UD dev packs (second dev source, task B) ---------------------
    ud_dev_packs = {}
    ud_provenance = {}
    if args.ud_dev:
        ud_views = list(manifest.get("view_kinds") or [])
        for lang in dev_langs:
            got = st.load_ud_dev_pack(
                args.ud_dev_root, lang, views=ud_views,
                evalsets_dir=args.evalsets_dir)
            if got is None:
                print(f"[ud-dev {lang}] no *-ud-dev.conllu for the "
                      f"benchmark treebank under {args.ud_dev_root}; "
                      f"skipping UD dev for {lang}", flush=True)
                continue
            ud_dev_packs[lang], prov = got
            ud_provenance[lang] = prov
            ov = prov["evalset_overlap"]
            print(f"[ud-dev {lang}] {prov['treebank']} "
                  f"{prov['sentences']} sentences, {prov['chars']} chars, "
                  f"views {prov['views']}; benchmark-test overlap check: "
                  f"{ov['overlap_eligible']} eligible / {ov['overlap']} "
                  f"raw of {ov['ud_dev_sentences']} UD dev sentences in "
                  f"{ov['test_sentences']} clean test sentences over "
                  f"{len(ov['files'])} files", flush=True)

    def eval_fn(step: int) -> dict:
        if not dev_packs and not ud_dev_packs:
            return {"criterion": -1.0, "threshold": None}
        res = st.evaluate_dev(model, dev_packs, ud_dev_packs,
                              grid=st.THRESHOLD_GRID,
                              mix=args.dev_criterion_mix)
        return {"criterion": res["criterion"],
                "threshold": res["threshold"],
                "views_summary": res["views_summary"],
                "ud_views_summary": res["ud_views_summary"],
                "f1_by_threshold": res["criterion_by_threshold"],
                "per_source_f1_by_threshold":
                    res["per_source_criterion_by_threshold"],
                "grid": res["grid"]}

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if args.fresh:
        for f in ("last.pt", "best.pt", "best.json",
                  "train_log.jsonl", "dev_log.jsonl",
                  "train_summary.json"):
            (out / f).unlink(missing_ok=True)

    # persist the run configuration next to the logs
    run_cfg = {**vars(args), "config_name": args.config,
               "block_tokens": block_tokens, "n_blocks": n_blocks,
               "total_steps": total_steps, "langs": langs,
               "view_kinds": manifest.get("view_kinds"),
               "views": manifest.get("views"),
               "ud_dev_provenance": ud_provenance,
               "device": device,
               "gpu_name": (torch.cuda.get_device_name(0)
                            if device == "cuda" else None),
               "torch_version": torch.__version__,
               "cuda_version": (torch.version.cuda
                                if device == "cuda" else None)}
    run_cfg.pop("data", None)
    run_cfg["data"] = str(args.data)
    (out / "run_config.json").write_text(
        json.dumps(run_cfg, indent=1, ensure_ascii=False, default=str),
        encoding="utf-8")

    sampler = GpuUtilSampler() if device == "cuda" else None
    if sampler is not None:
        sampler.start()
    t0 = time.perf_counter()
    last, summary = st.train(
        model, store, out, seed=args.seed, threads=args.threads,
        batch=args.batch, lr=args.lr, warmup=args.warmup,
        schedule=args.schedule, weight_decay=args.weight_decay,
        clip=args.clip, total_steps=total_steps,
        edge_mask_on=args.edge_mask, pos_offsets=args.pos_offsets,
        save_every=args.save_every, eval_every=args.eval_every,
        eval_fn=eval_fn if (dev_packs or ud_dev_packs) else None,
        resume=not args.fresh, freeze_embed_steps=args.freeze_embed_steps,
        device=device, prefetch=args.prefetch)
    wall = time.perf_counter() - t0
    gpu_util = sampler.stop() if sampler is not None else None
    if gpu_util is not None:
        peak_mem = {}
        try:
            peak_mem = {
                "max_memory_allocated_mib":
                    round(torch.cuda.max_memory_allocated() / 2**20, 1),
                "max_memory_reserved_mib":
                    round(torch.cuda.max_memory_reserved() / 2**20, 1),
            }
        except Exception:
            pass
        doc = {"gpu_util": gpu_util, "cuda_peak_memory": peak_mem,
               "wall_s": round(wall, 1)}
        (out / "gpu_util.json").write_text(
            json.dumps(doc, indent=1), encoding="utf-8")
        print(f"gpu util: mean {gpu_util['util_mean']}% "
              f"max {gpu_util['util_max']}% over {gpu_util['samples']} "
              f"samples; cuda peak "
              f"{peak_mem.get('max_memory_reserved_mib')} MiB reserved",
              flush=True)
    print(f"done: {last} steps in {wall / 60:.1f} min "
          f"(data wait {summary.get('data_wait_s_total', 0):.1f}s); best "
          f"{summary['best']}", flush=True)


if __name__ == "__main__":
    main()
