"""Prepare the Q17b bench inputs staged to the desktop (codeserver).

bench_gpu.sh needs two inputs that do not exist on the desktop and are
prepared here (one dpush, see results/gpu/README.md):

1. bench_text.txt: the FIXED text every teacher throughput variant
   runs on (300k chars of the en web dev corpus - dev/web text only).
   Fixed means byte-identical across variants, models and reruns.
2. student_blocks/: the bench training data for the point-A student
   config - real web-dev token ids (the XLM-R token stream of the same
   bench text, tiled to 4096 blocks of 512 tokens) with random uint8
   targets (seed 0; target VALUES do not affect speed) and zero
   view/source tags.  Same npz/manifest format
   microsplit.student_train.BlockStore and train_student.py read.

Usage (codeserver, light-job rules):
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 nice -n 19 .venv/bin/python \
        scripts/desktop/prepare_bench_inputs.py \
        --out results/gpu [--bench-chars 300000] [--n-blocks 4096]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

BENCH_SOURCE = "data/distill_pilot/corpus/en/dev.txt"
BLOCK_TOKENS = 512


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "gpu")
    ap.add_argument("--bench-chars", type=int, default=300_000)
    ap.add_argument("--n-blocks", type=int, default=4096,
                    help="blocks of the bench npz (>= batch x steps)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import numpy as np
    from microsplit import distill0 as d0

    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    # ---- 1. the fixed bench text ------------------------------------
    text = (ROOT / BENCH_SOURCE).read_text(encoding="utf-8")
    if len(text) < args.bench_chars:
        raise SystemExit(f"{BENCH_SOURCE}: only {len(text)} chars")
    bench_text = text[:args.bench_chars]
    bench_path = out / "bench_text.txt"
    bench_path.write_text(bench_text, encoding="utf-8")
    print(f"bench_text.txt: {len(bench_text):,} chars of {BENCH_SOURCE}"
          f" (sha256 {hashlib.sha256(bench_text.encode('utf-8')).hexdigest()[:16]},"
          f" {bench_path.stat().st_size:,} B)")

    # ---- 2. the student bench blocks --------------------------------
    t0 = time.perf_counter()
    ids, _starts, _ends = d0.tokenize(bench_text)
    ids = np.asarray(ids, dtype=np.int32).reshape(-1)
    n_tokens = int(ids.shape[0])
    chars_per_token = len(bench_text) / n_tokens
    base_blocks = n_tokens // BLOCK_TOKENS
    if base_blocks < 1:
        raise SystemExit("bench text too short for one block")
    tile = -(-args.n_blocks // base_blocks)      # ceil
    blocks = np.tile(ids[: base_blocks * BLOCK_TOKENS].reshape(
        base_blocks, BLOCK_TOKENS), (tile, 1))[: args.n_blocks]
    rng = np.random.default_rng(args.seed)
    targets = rng.integers(0, 256, blocks.shape, dtype=np.uint8)
    view = np.zeros(args.n_blocks, dtype=np.uint8)
    source = np.zeros(args.n_blocks, dtype=np.uint8)
    bdir = out / "student_blocks"
    bdir.mkdir(parents=True, exist_ok=True)
    np.savez(bdir / "bench.npz", ids=blocks, targets=targets,
             view=view, source=source)
    manifest = {
        "langs": ["bench"],
        "block_tokens": BLOCK_TOKENS,
        "corpus_root": str(out),
        "views": {},
        "view_kinds": [],
        "totals": {"blocks": int(args.n_blocks),
                   "tokens": int(args.n_blocks * BLOCK_TOKENS)},
        "chars_per_token": chars_per_token,
        "provenance": (
            "Q17b bench blocks: real XLM-R token ids of "
            f"{BENCH_SOURCE}[:{args.bench_chars}] ({n_tokens} tokens, "
            f"{chars_per_token:.3f} chars/token), tiled x{tile} to "
            f"{args.n_blocks} blocks of {BLOCK_TOKENS} tokens; random "
            f"uint8 targets (seed {args.seed}; values do not affect "
            "speed); view/source all zero (no view pipeline in the "
            "bench - it measures the training step, not view mixing)"),
    }
    (bdir / "manifest.json").write_text(
        json.dumps(manifest, indent=1, ensure_ascii=False),
        encoding="utf-8")
    dt = time.perf_counter() - t0
    print(f"student_blocks: {args.n_blocks} blocks x {BLOCK_TOKENS} "
          f"tokens (ids int32, tile x{tile}); tokenization of "
          f"{len(bench_text):,} chars -> {n_tokens} tokens in "
          f"{dt:.1f}s ({len(bench_text) / dt:,.0f} chars/s)")
    print(f"  bench.npz {((bdir / 'bench.npz').stat().st_size):,} B; "
          f"manifest.json "
          f"{(bdir / 'manifest.json').stat().st_size} B")


if __name__ == "__main__":
    main()
