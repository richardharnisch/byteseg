"""Q17b teacher throughput on the GPU (bench_gpu.sh step 3).

Measures chars/s of the SaT teacher on a FIXED staged text, stride 256
(the distill0 pipeline), for sat-3l-sm and sat-12l-sm:

- naive fp16: wtpsplit SaT through the CUDA execution provider -
  scripts/distill0/teacher.py's exact computation on the stock fp16
  export (what Q15/Q17 measured: ~25k chars/s on this GPU).  If
  wtpsplit is not importable in the running venv, the row falls back
  to FastSatGPU with dtype="fp16" (the same stock fp16 file and
  session, batched) and the row says so.
- fp16 batched: FastSatGPU(dtype="fp16") - the stock fp16 export
  through the same batched pipeline as the fp32 engine, isolating the
  dtype effect from the pipelining effect.
- fp32 converted: FastSatGPU(dtype="auto") - the fp32-converted model
  (Turing has no tensor cores: fp16 CUDA-core GEMMs run at ~1/8 of
  fp32; the conversion is the fix).  One session per model, measured
  at several ort_batch values (onnx_batch is a run-time knob).

Every variant: warmup on a prefix, profile reset, timed run over the
full text, per-stage profile (tokenize / plan+fill / ort / accumulate
/ post), nvidia-smi utilisation + GPU memory sampled in a thread, and
the probability checksum (sanity: dtype rows must agree up to
numerics).  Variants are OOM-tolerant (a failed variant is recorded
and the bench goes on) and deadline-guarded (skipped variants are
recorded as skipped, keeping the whole bench under its time cap).

Providers default to CUDA + CPU fallback; --providers cpu runs the
same code on the CPU EP (codeserver validation of this script - its
numbers are CPU numbers, not measurements).

Usage (bench_gpu.sh runs this; manual, desktop):
    PYTHONPATH=<tree>/src <ortgpu-venv>/bin/python \
        scripts/desktop/bench_teacher_gpu.py --text bench_text.txt \
        --models sat-3l-sm sat-12l-sm --batches 64 128 256 \
        --out teacher.json [--deadline <unix-ts>] [--smoke] \
        [--chars N] [--providers cpu]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if SRC.is_dir() and str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

STRIDE = 256
BLOCK_SIZE = 512


class GpuSampler:
    """nvidia-smi utilisation/memory sampler thread (no deps)."""

    def __init__(self, interval: float = 1.0):
        self.interval = interval
        self.samples: list[dict] = []
        self._stop = threading.Event()
        self._th: threading.Thread | None = None

    def _loop(self):
        while not self._stop.is_set():
            try:
                q = subprocess.run(
                    ["nvidia-smi",
                     "--query-gpu=utilization.gpu,memory.used",
                     "--format=csv,noheader,nounits"],
                    capture_output=True, text=True,
                    timeout=5).stdout.strip().splitlines()[0]
                u, m = q.split(",")
                self.samples.append({"util": int(u), "mem_mib": int(m)})
            except Exception:
                pass
            self._stop.wait(self.interval)

    def start(self) -> "GpuSampler":
        self._th = threading.Thread(target=self._loop, daemon=True,
                                    name="gpu-sampler")
        self._th.start()
        return self

    def stop(self) -> dict:
        self._stop.set()
        if self._th is not None:
            self._th.join(timeout=self.interval + 5.0)
            self._th = None
        s = self.samples
        n = len(s)
        return {"samples": n,
                "util_mean": (sum(x["util"] for x in s) / n
                              if n else None),
                "util_max": (max(x["util"] for x in s) if n else None),
                "gpu_mem_mib_max": (max(x["mem_mib"] for x in s)
                                    if n else None)}


def _gpu_summary(sampler: GpuSampler | None) -> dict:
    return sampler.stop() if sampler is not None else {}


def _fmt_gpu(g: dict) -> str:
    if not g:
        return ""
    return (f"; gpu util mean {g['util_mean']}% max {g['util_max']}%, "
            f"vram {g['gpu_mem_mib_max']} MiB")


def run_naive_fp16(text: str, warm: str, model: str, batch: int,
                   providers: list[str]) -> dict:
    """wtpsplit SaT through the given providers (teacher.py's exact
    computation, the stock fp16 export): wall time only."""
    import numpy as np
    import onnxruntime as ort
    from wtpsplit import SaT

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    t0 = time.perf_counter()
    sat = SaT(model, ort_providers=providers,
              ort_kwargs={"sess_options": so})
    load_s = time.perf_counter() - t0
    sat.predict_proba(warm, stride=STRIDE, block_size=BLOCK_SIZE,
                      batch_size=batch)          # warmup
    t0 = time.perf_counter()
    out = sat.predict_proba(text, stride=STRIDE, block_size=BLOCK_SIZE,
                            batch_size=batch)
    wall = time.perf_counter() - t0
    p = np.asarray(out if isinstance(out, np.ndarray) else list(out)[0],
                   dtype=np.float64)
    return {"model": model, "engine": "wtpsplit SaT (naive)",
            "dtype": "fp16",
            "onnx": "model_optimized.onnx (stock fp16)",
            "wtp_batch": batch, "load_s": round(load_s, 2),
            "wall_s": round(wall, 3), "n_chars": len(text),
            "chars_per_s": round(len(text) / wall, 1),
            "prob_checksum": float(p.sum())}


def run_gpu_variant(gpu, text: str, warm: str, model: str) -> dict:
    """One timed pass of an existing FastSatGPU session (warmup on a
    prefix, profile reset, timed run over the full text)."""
    import numpy as np

    gpu.predict_proba(warm, stride=STRIDE)          # warmup
    gpu.profile = {k: (0.0 if isinstance(v, float) else 0)
                   for k, v in gpu.profile.items()}
    t0 = time.perf_counter()
    probs = gpu.predict_proba(text, stride=STRIDE)
    wall = time.perf_counter() - t0
    prof = gpu.profile_summary()
    p = np.asarray(probs if isinstance(probs, np.ndarray)
                   else probs[0], dtype=np.float64)
    return {"model": model, "engine": "FastSatGPU (batched)",
            "dtype": gpu.dtype, "onnx": str(gpu.onnx_path),
            "ort_batch": int(gpu.onnx_batch),
            "wall_s": round(wall, 3), "n_chars": len(text),
            "chars_per_s": round(len(text) / wall, 1),
            "n_rows": int(prof["n_rows"]),
            "stage_s": {k: round(v, 3) for k, v in prof.items()
                        if isinstance(v, float)},
            "providers": gpu.sess.get_providers(),
            "prob_checksum": float(p.sum())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", type=Path, required=True,
                    help="fixed staged bench text")
    ap.add_argument("--chars", type=int, default=0,
                    help="run on the first N chars only (0 = all; "
                         "smoke mode)")
    ap.add_argument("--models", nargs="+",
                    default=["sat-3l-sm", "sat-12l-sm"])
    ap.add_argument("--batches", nargs="+", type=int,
                    default=[64, 128, 256],
                    help="ort_batch sweep for the fp32 engine")
    ap.add_argument("--naive-batch", type=int, default=64,
                    help="wtpsplit batch_size for the naive row")
    ap.add_argument("--warmup-chars", type=int, default=30_000)
    ap.add_argument("--providers", default="cuda",
                    choices=["cuda", "cpu"])
    ap.add_argument("--dtype-mode", default="auto",
                    choices=["auto", "fp32"],
                    help="auto = the wired behaviour (fp32 when CUDA "
                         "is requested, stock fp16 on CPU); fp32 = "
                         "force the fp32-converted model even on the "
                         "CPU EP (codeserver validation of the "
                         "conversion path)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--deadline", type=float, default=0,
                    help="unix ts: skip remaining variants past it")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    from microsplit.fastinfer_gpu import FastSatGPU

    providers = (["CUDAExecutionProvider", "CPUExecutionProvider"]
                 if args.providers == "cuda"
                 else ["CPUExecutionProvider"])
    have_gpu = providers != ["CPUExecutionProvider"]
    text = args.text.read_text(encoding="utf-8")
    if args.chars:
        text = text[:args.chars]
    warm = text[:min(args.warmup_chars, max(1, len(text) // 4))]
    print(f"teacher bench: {len(text):,} chars ({args.text.name}), "
          f"models {args.models}, providers {providers}, fp32 "
          f"batches {args.batches}, warmup {len(warm):,} chars, "
          f"deadline {'set' if args.deadline else 'none'}"
          f"{' (SMOKE)' if args.smoke else ''}")

    results: list[dict] = []

    def save():
        doc = {"n_chars": len(text), "stride": STRIDE,
               "block_size": BLOCK_SIZE, "providers": providers,
               "naive_batch": args.naive_batch,
               "warmup_chars": len(warm), "smoke": bool(args.smoke),
               "variants": results}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(doc, indent=1), encoding="utf-8")

    def deadline_ok() -> bool:
        return (not args.deadline) or time.time() < args.deadline

    for model in args.models:
        # ---- naive fp16 (the current teacher path) ------------------
        sampler = GpuSampler().start() if have_gpu else None
        try:
            r = run_naive_fp16(text, warm, model, args.naive_batch,
                               providers)
            r["gpu"] = _gpu_summary(sampler)
            results.append(r)
            print(f"  {model} naive fp16: "
                  f"{r['chars_per_s']:>12,.0f} chars/s "
                  f"(load {r['load_s']}s, wall {r['wall_s']}s"
                  f"{_fmt_gpu(r['gpu'])})")
        except ImportError as e:
            _gpu_summary(sampler)
            print(f"  {model} naive fp16: wtpsplit not importable "
                  f"({e}); fp16 rows fall back to FastSatGPU")
        except Exception as e:
            _gpu_summary(sampler)
            print(f"  {model} naive fp16: FAILED "
                  f"{type(e).__name__}: {str(e)[:160]}")
            results.append({"model": model, "dtype": "fp16",
                            "engine": "wtpsplit SaT (naive)",
                            "failed": f"{type(e).__name__}: "
                                      f"{str(e)[:160]}"})
        save()

        # ---- fp16 batched + fp32 converted (shared sessions) --------
        fp32_dtype = ("fp32" if args.dtype_mode == "fp32" else "auto")
        for dtype, batches in (("fp16", [128]),
                               (fp32_dtype, args.batches)):
            if not deadline_ok():
                for b in batches:
                    results.append({"model": model,
                                    "engine": "FastSatGPU (batched)",
                                    "dtype": dtype, "ort_batch": b,
                                    "skipped": "deadline"})
                save()
                continue
            t0 = time.perf_counter()
            try:
                gpu = FastSatGPU(model, providers=providers,
                                 onnx_batch=batches[0], stride=STRIDE,
                                 block_size=BLOCK_SIZE, dtype=dtype)
            except Exception as e:
                print(f"  {model} {dtype}: session FAILED "
                      f"{type(e).__name__}: {str(e)[:160]}")
                for b in batches:
                    results.append({"model": model, "dtype": dtype,
                                    "ort_batch": b,
                                    "failed": f"session: "
                                              f"{type(e).__name__}: "
                                              f"{str(e)[:160]}"})
                save()
                continue
            load_s = round(time.perf_counter() - t0, 2)
            try:
                for b in batches:
                    if not deadline_ok():
                        results.append({"model": model,
                                        "engine": "FastSatGPU (batched)",
                                        "dtype": gpu.dtype,
                                        "ort_batch": b,
                                        "skipped": "deadline"})
                        save()
                        continue
                    gpu.onnx_batch = b
                    sampler = GpuSampler().start() if have_gpu \
                        else None
                    try:
                        r = run_gpu_variant(gpu, text, warm, model)
                        r["load_s"] = load_s
                        r["gpu"] = _gpu_summary(sampler)
                        results.append(r)
                        print(f"  {model} {r['dtype']} b{b}: "
                              f"{r['chars_per_s']:>12,.0f} chars/s "
                              f"(load {load_s}s, wall {r['wall_s']}s; "
                              f"ort {r['stage_s'].get('ort_s', 0)}s, "
                              f"tok "
                              f"{r['stage_s'].get('tokenize_s', 0)}s, "
                              f"accum "
                              f"{r['stage_s'].get('accum_s', 0)}s, "
                              f"rows {r['n_rows']}"
                              f"{_fmt_gpu(r['gpu'])})")
                    except Exception as e:
                        _gpu_summary(sampler)
                        print(f"  {model} {dtype} b{b}: FAILED "
                              f"{type(e).__name__}: {str(e)[:160]}")
                        results.append(
                            {"model": model, "dtype": gpu.dtype,
                             "ort_batch": b,
                             "failed": f"{type(e).__name__}: "
                                       f"{str(e)[:160]}"})
                    save()
            finally:
                gpu.close()

    for dtype in ("fp16", "fp32"):
        rows = [r for r in results if r.get("dtype") == dtype
                and "chars_per_s" in r]
        if rows:
            b = max(rows, key=lambda r: r["chars_per_s"])
            print(f"best {dtype}: {b['model']} "
                  + (f"b{b['ort_batch']}: " if "ort_batch" in b
                     else f"(wtp batch {b.get('wtp_batch')}): ")
                  + f"{b['chars_per_s']:,.0f} chars/s")
    save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
