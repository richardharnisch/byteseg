"""Q17 teacher profile: where does the time go per batch (desktop GPU).

BEFORE: teacher.py's exact computation through wtpsplit's SaT with the
CUDA execution provider (what the Q15 probe measured: 25,453 chars/s
for sat-3l-sm on this machine) - one chunk row batch of 64 per ORT run,
per-chunk Python accumulation, no stage instrumentation (wall only).

AFTER: microsplit.fastinfer_gpu.FastSatGPU - the same numeric pipeline
with many windows batched across the whole call, one background ORT
thread, vectorized fp32 accumulation, and a stage profiler
(tokenize / plan+fill / ort / accumulate / post).

For each engine and each onnx_batch the script reports wall chars/s and
the stage breakdown, so the bottleneck is measured, not guessed.  Both
ONNX files can be compared: the optimized export (com.microsoft fused
ops, what the CPU teacher uses) and the raw model.onnx.

Usage (desktop, GPU smoke window):
    PYTHONPATH=/home/richard/q17/src <ortgpu-venv>/bin/python \\
        scripts/desktop/profile_teacher_gpu.py \\
        --text <corpus train.txt> [--chars 150000] \\
        [--model sat-3l-sm] [--onnx optimized|raw|both] \\
        [--batches 32,64,128,256] [--naive] [--out profile.json]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if SRC.is_dir() and str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np  # noqa: E402

STRIDE = 256
BLOCK_SIZE = 512


def _hf_onnx(model: str, filename: str) -> str:
    from huggingface_hub import hf_hub_download

    return str(hf_hub_download(f"segment-any-text/{model}", filename))


def run_naive(text: str, model: str, providers: list[str]) -> dict:
    """wtpsplit SaT through the given providers (teacher.py's exact
    computation, the library default model_optimized.onnx): wall time
    only (wtpsplit's internals are not instrumented)."""
    import onnxruntime as ort
    from wtpsplit import SaT

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    t0 = time.perf_counter()
    sat = SaT(model, ort_providers=providers,
              ort_kwargs={"sess_options": so})
    load_s = time.perf_counter() - t0
    out = sat.predict_proba(text, stride=STRIDE, block_size=BLOCK_SIZE,
                            batch_size=64)
    p0 = np.asarray(out if isinstance(out, np.ndarray)
                    else list(out)[0], dtype=np.float64)
    t0 = time.perf_counter()
    out = sat.predict_proba(text, stride=STRIDE, block_size=BLOCK_SIZE,
                            batch_size=64)
    p1 = np.asarray(out if isinstance(out, np.ndarray)
                    else list(out)[0], dtype=np.float64)
    wall = time.perf_counter() - t0
    assert np.abs(p0 - p1).max() < 1e-9, "naive engine not deterministic"
    return {"engine": "wtpsplit SaT (CUDA EP)",
            "onnx": "model_optimized.onnx",
            "load_s": load_s, "wall_s": wall,
            "chars_per_s": len(text) / wall,
            "n_chars": len(text),
            "checksum": float(p1.sum())}


def run_engine(text: str, model: str, onnx_file: str, batch: int,
               tok_workers: int, dtype: str = "auto") -> dict:
    from microsplit.fastinfer_gpu import CUDA_PROVIDERS, FastSatGPU

    t0 = time.perf_counter()
    gpu = FastSatGPU(model, onnx_path=_hf_onnx(model, onnx_file),
                     providers=CUDA_PROVIDERS, onnx_batch=batch,
                     stride=STRIDE, block_size=BLOCK_SIZE,
                     tok_workers=tok_workers, dtype=dtype)
    load_s = time.perf_counter() - t0
    try:
        providers = gpu.sess.get_providers()
        assert "CUDAExecutionProvider" in providers, providers
        gpu.predict_proba(text, stride=STRIDE)     # warmup
        gpu.profile = {k: 0.0 if isinstance(v, float) else 0
                       for k, v in gpu.profile.items()}
        t0 = time.perf_counter()
        probs = gpu.predict_proba(text, stride=STRIDE)
        wall = time.perf_counter() - t0
        prof = gpu.profile_summary()
        return {"engine": "FastSatGPU", "onnx": onnx_file,
                "dtype": gpu.dtype,
                "ort_batch": batch, "load_s": load_s,
                "wall_s": wall, "chars_per_s": len(text) / wall,
                "n_chars": len(text), "providers": providers,
                "stage_s": {k: round(v, 4) for k, v in prof.items()
                            if isinstance(v, float)},
                "n_rows": prof["n_rows"],
                "checksum": float(np.asarray(probs, dtype=np.float64)
                                  .sum())}
    finally:
        gpu.close()


def run_ort_profile(text: str, model: str, onnx_file: str,
                    prefix: str) -> dict:
    """One FastSatGPU pass with ORT node-level profiling enabled and
    every chunk row in a single run; returns the per-op summary (where
    the time goes per batch, and which execution provider ran each op).
    """
    import collections
    import json as _json

    from microsplit.fastinfer_gpu import CUDA_PROVIDERS, FastSatGPU

    gpu = FastSatGPU(model, onnx_path=_hf_onnx(model, onnx_file),
                     providers=CUDA_PROVIDERS, onnx_batch=10 ** 9,
                     stride=STRIDE, block_size=BLOCK_SIZE,
                     ort_profile_prefix=prefix)
    try:
        t0 = time.perf_counter()
        gpu.predict_proba(text, stride=STRIDE)
        wall = time.perf_counter() - t0
    finally:
        gpu.close()
    files = sorted(gpu._ort_profile_files)
    assert files, "no ORT profile file written"
    doc = _json.loads(Path(files[-1]).read_text())
    ops = collections.defaultdict(lambda: [0, 0, set()])
    total = 0
    for ev in doc:
        if ev.get("cat") != "Node":
            continue
        dur = int(ev.get("dur", 0))
        name = ev.get("name", "?")
        op = name.split("_")[0] if name else "?"
        prov = (ev.get("args") or {}).get("provider", "?")
        rec = ops[op]
        rec[0] += dur
        rec[1] += 1
        rec[2].add(prov)
        total += dur
    rows = sorted(ops.items(), key=lambda kv: -kv[1][0])[:16]
    print(f"[ort-profile] {len(files)} file(s); pass wall {wall:.2f}s "
          f"for {len(text):,} chars; node time total "
          f"{total / 1e6:.2f}s")
    out = []
    for op, (us, n, provs) in rows:
        print(f"    {op:>24}: {us / 1e6:6.2f}s  n={n:6d}  "
              f"mean={us / max(1, n) / 1e3:6.1f}us  "
              f"providers={sorted(provs)}")
        out.append({"op": op, "total_s": us / 1e6, "n": n,
                    "providers": sorted(provs)})
    return {"wall_s": wall, "node_total_s": total / 1e6,
            "top_ops": out, "profile_file": files[-1]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", type=Path, required=True)
    ap.add_argument("--chars", type=int, default=150_000)
    ap.add_argument("--model", default="sat-3l-sm")
    ap.add_argument("--onnx", default="both",
                    choices=["optimized", "raw", "both"],
                    help="optimized = model_optimized.onnx (the CPU "
                         "teacher file), raw = model.onnx")
    ap.add_argument("--batches", default="32,64,128,256")
    ap.add_argument("--naive", action="store_true",
                    help="also measure the BEFORE engine (wtpsplit "
                         "SaT through the CUDA EP)")
    ap.add_argument("--tok-workers", type=int, default=0)
    ap.add_argument("--dtype", default="auto", choices=["auto", "fp32", "fp16"],
                    help="model dtype: auto = fp32 on CUDA (the SaT "
                         "exports are fp16 and fp16 CUDA-core GEMMs run "
                         "8x slower on this GPU), the original file on "
                         "CPU; fp16 forces the stock export")
    ap.add_argument("--ort-profile", action="store_true",
                    help="additionally run one ORT node-level profiled "
                         "pass (single run, all rows) and print the "
                         "per-op time breakdown with providers")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    batches = [int(x) for x in args.batches.split(",") if x.strip()]

    text = args.text.read_text(encoding="utf-8")[:args.chars]
    print(f"profile: {len(text):,} chars of {args.text}, "
          f"model {args.model}, stride {STRIDE}")
    results = []
    files = (["model_optimized.onnx", "model.onnx"]
             if args.onnx == "both"
             else [f"model_{args.onnx}.onnx"
                   if args.onnx == "optimized" else "model.onnx"])
    if args.naive:
        r = run_naive(text, args.model,
                      ["CUDAExecutionProvider", "CPUExecutionProvider"])
        results.append(r)
        print(f"[before] {r['engine']}: {r['chars_per_s']:,.0f} chars/s "
              f"(wall {r['wall_s']:.2f}s)")
    for f in files:
        for b in batches:
            try:
                r = run_engine(text, args.model, f, b, args.tok_workers,
                             dtype=args.dtype)
            except Exception as e:            # OOM etc: report and go on
                print(f"[engine {f} batch {b}] FAILED: "
                      f"{type(e).__name__}: {str(e)[:200]}")
                continue
            results.append(r)
            stages = " ".join(f"{k.replace('_s','')}={v:.3f}"
                              for k, v in r["stage_s"].items())
            print(f"[after] {f} batch {b} ({r['dtype']}): "
                  f"{r['chars_per_s']:,.0f} "
                  f"chars/s (wall {r['wall_s']:.2f}s; {stages}; "
                  f"rows {r['n_rows']})")
    best = max((r for r in results if r["engine"] == "FastSatGPU"),
               key=lambda r: r["chars_per_s"], default=None)
    if best:
        print(f"best: {best['chars_per_s']:,.0f} chars/s "
              f"({best['onnx']}, ort_batch {best['ort_batch']})")
    ort_prof = None
    if args.ort_profile:
        ort_prof = run_ort_profile(
            text, args.model, "model_optimized.onnx",
            f"{args.out.stem}_ort" if args.out
            else "/tmp/q17_ort_profile")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(
            {"n_chars": len(text), "model": args.model,
             "stride": STRIDE, "results": results,
             "ort_profile": ort_prof}, indent=1),
            encoding="utf-8")
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
