#!/usr/bin/env python
"""Throughput probe: 10 training steps (after 2 warm-up) at 2 threads,
batch 16 x 512 tokens, for the point-A and point-B S1 configs.

These are 2-THREAD numbers on a BUSY machine (a long CPU-heavy
experiment is running concurrently); they are a lower bound on the
idle-machine step rate, adequate for sizing the pilot runs, NOT a
timing claim for the paper.

Writes results/student/probe/THROUGHPUT.json.
"""
from __future__ import annotations

import json
import os
import resource
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
          "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "2")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(2)

from microsplit import student_train as st  # noqa: E402
from microsplit.students import S1_CONFIGS  # noqa: E402


def peak_rss_mb() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return ru.ru_maxrss / 1024.0        # Linux: KiB -> MiB


def probe(config_name: str, data_dir: Path, out_dir: Path,
          batch: int = 16, warmup: int = 2, steps: int = 10,
          seed: int = 0, threads: int = 2) -> dict:
    cfg = S1_CONFIGS[config_name]
    manifest = json.loads(
        (data_dir / "manifest.json").read_text(encoding="utf-8"))
    block_tokens = manifest["block_tokens"]
    specs = [(l, data_dir / f"{l}.npz")
             for l in manifest["langs"]
             if (data_dir / f"{l}.npz").exists()]
    store = st.BlockStore(specs, block_tokens)
    torch.manual_seed(seed)
    model = st.build_model(cfg, embed_init="pca", seed=seed)
    n_params = sum(p.numel() for p in model.parameters())

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=6e-4, weight_decay=0.01,
                            betas=(0.9, 0.95))
    scored = st.edge_mask(block_tokens, cfg.window)
    pos_max = max(0, cfg.chunk - block_tokens)
    order = st.BlockOrder(store.n_blocks, seed)

    def one_step(step: int) -> float:
        t0 = time.perf_counter()
        lo, hi = step * batch, (step + 1) * batch
        blocks = order.blocks_for(lo % store.n_blocks,
                                  (lo % store.n_blocks) + batch)
        ids, tgt, view, source = store.get(blocks)
        ids_t = torch.from_numpy(ids)
        mask_t = torch.ones_like(ids_t, dtype=torch.float32)
        pos_off = (torch.randint(0, pos_max + 1, (ids_t.shape[0],),
                                 dtype=torch.int64)
                   if pos_max > 0 else None)
        logits = model.forward_pos(ids_t, mask_t, pos_off)
        loss = st.soft_bce_loss(logits, tgt, scored)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        return time.perf_counter() - t0

    for w in range(warmup):
        one_step(w)
    times = [one_step(warmup + i) for i in range(steps)]
    tokens_per_step = batch * block_tokens
    toks = [tokens_per_step / t for t in times]
    return {
        "config": config_name,
        "layers": cfg.layers, "d_model": cfg.d_model,
        "window": cfg.window, "chunk": cfg.chunk,
        "params_m": round(n_params / 1e6, 2),
        "batch": batch, "block_tokens": block_tokens,
        "warmup_steps": warmup, "timed_steps": steps,
        "threads": threads,
        "step_times_s": [round(t, 3) for t in times],
        "mean_step_s": round(float(np.mean(times)), 3),
        "median_step_s": round(float(np.median(times)), 3),
        "tokens_per_s_mean": round(float(np.mean(toks)), 1),
        "tokens_per_s_median": round(float(np.median(toks)), 1),
        "peak_rss_mb": round(peak_rss_mb(), 1),
    }


def main() -> None:
    data_dir = ROOT / "data" / "student" / "probe_en"
    out_dir = ROOT / "results" / "student" / "probe"
    out_dir.mkdir(parents=True, exist_ok=True)
    doc = {
        "note": ("2-thread numbers on a BUSY machine (another "
                 "CPU-heavy experiment runs concurrently; OMP=MKL=2, "
                 "torch.set_num_threads(2), nice -n 10). Lower bound "
                 "on the idle rate; for run sizing, not a timing "
                 "claim."),
        "protocol": ("batch 16 x 512 tokens, AdamW + clip, edge mask "
                     "on, PCA embed init from sat-3l-sm, 2 warm-up "
                     "steps then 10 timed steps; per-step wall by "
                     "time.perf_counter; peak RSS by ru_maxrss"),
        "configs": {},
    }
    for name in ("s1_8L_d192_w128", "s1_6L_d384_w256"):
        t0 = time.perf_counter()
        res = probe(name, data_dir, out_dir)
        res["probe_wall_s"] = round(time.perf_counter() - t0, 1)
        doc["configs"][name] = res
        print(f"{name}: {res['mean_step_s']}s/step "
              f"({res['tokens_per_s_mean']} tok/s), "
              f"peak RSS {res['peak_rss_mb']} MiB", flush=True)
    (out_dir / "THROUGHPUT.json").write_text(
        json.dumps(doc, indent=1), encoding="utf-8")
    print(f"wrote {out_dir / 'THROUGHPUT.json'}", flush=True)


if __name__ == "__main__":
    main()
