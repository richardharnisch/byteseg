#!/usr/bin/env python
"""Throwaway thread-count benchmark for the distill0 teacher computation.

Measures the throughput of teacher.py's exact computation (sat-3l-sm via
wtpsplit's predict_proba, stride 256, block 512, batch 64, ONNX
CPUExecutionProvider, inter_op_num_threads=1) on the first 150,000
characters of data/distill_pilot/corpus/es/train.txt, for intra-op thread
counts 4, 6 and 8 (i7-1195G7: 4 cores / 8 hardware threads).

Per thread count: one fresh SaT session, one warm-up pass, then 2 timed
repetitions with time.perf_counter. All outputs are consumed (summed) so
nothing is skipped. Run with HF_HUB_OFFLINE=1 on an idle machine.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]      # sat-cascade/
sys.path.insert(0, str(ROOT / "scripts" / "distill0"))
import _common as c                              # noqa: E402

from microsplit import distill0 as d0            # noqa: E402  (after _common: src on path)

N_THREADS = [4, 6, 8]
CHARS = 150_000
REPS = 2


def teacher_probs(sat, text: str) -> np.ndarray:
    """Identical to teacher.py's teacher_probs (sat-3l-sm ONNX, stride 256,
    block 512, batch 64) -> float64 per-char probabilities."""
    out = sat.predict_proba(
        text, stride=d0.STRIDE, block_size=d0.BLOCK_SIZE,
        batch_size=d0.TEACHER_BATCH)
    return np.asarray(out if isinstance(out, np.ndarray) else list(out)[0],
                      dtype=np.float64)


def main() -> None:
    loadavg = open("/proc/loadavg").read().split()
    text = (ROOT / "data" / "distill_pilot" / "corpus" / "es" / "train.txt"
            ).read_text(encoding="utf-8")[:CHARS]
    print(f"text: {len(text)} chars of es/train.txt; "
          f"loadavg(1min) at start: {loadavg[0]}", flush=True)

    runs = []
    for n in N_THREADS:
        c.set_thread_env(n)          # same env pinning teacher.py applies
        import onnxruntime as ort   # noqa: F401  (import order as teacher.py)
        from wtpsplit import SaT
        so = ort.SessionOptions()
        so.intra_op_num_threads = n
        so.inter_op_num_threads = 1
        sat = SaT(d0.TEACHER_MODEL, ort_providers=["CPUExecutionProvider"],
                   ort_kwargs={"sess_options": so})
        eff = sat.model.ort_session.get_session_options().intra_op_num_threads
        assert eff == n, "ONNX thread setting did not take effect"

        t0 = time.perf_counter()            # warm-up (consumed)
        p = teacher_probs(sat, text)
        warm_s = time.perf_counter() - t0
        checksum = float(p.sum())

        times, rep_sums = [], []
        for _ in range(REPS):
            t0 = time.perf_counter()
            p = teacher_probs(sat, text)
            times.append(time.perf_counter() - t0)
            checksum += float(p.sum())       # consume the output
            rep_sums.append(float(p.sum()))
        del sat

        rec = {
            "threads": n,
            "warmup_s": round(warm_s, 3),
            "rep_times_s": [round(t, 3) for t in times],
            "chars_per_s": [round(len(text) / t, 1) for t in times],
            "chars_per_s_mean": round(
                len(text) * REPS / sum(times), 1),
            "output_checksum_total": checksum,
        }
        runs.append(rec)
        print(f"[{n} threads] warm-up {warm_s:.1f}s; "
              f"reps {[f'{t:.1f}s' for t in times]} -> "
              f"{rec['chars_per_s_mean']:.0f} chars/s", flush=True)

    doc = {
        "benchmark": "distill0 teacher sat-3l-sm predict_proba thread sweep",
        "model": d0.TEACHER_MODEL,
        "stride": d0.STRIDE, "block_size": d0.BLOCK_SIZE,
        "batch_size": d0.TEACHER_BATCH,
        "text": "first 150000 chars of data/distill_pilot/corpus/es/train.txt",
        "n_chars": len(text),
        "warmups": 1, "timed_reps": REPS,
        "loadavg_1min_at_start": loadavg[0],
        "loadavg_5min_at_start": loadavg[1],
        "cpu": "Intel i7-1195G7, 4 cores / 8 hardware threads",
        "runs": runs,
    }
    out = Path(__file__).resolve().parent / "teacher_threadbench.json"
    out.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
