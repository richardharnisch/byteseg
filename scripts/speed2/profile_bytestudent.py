#!/usr/bin/env python3
"""profile_bytestudent.py - where a byte student's end-to-end time goes
(the paper's "Why bytes" paragraph: model vs pre/post-processing).

Runs the exact timed path of run_timing.py's `bytestudent` kind
(run_timing._load_bytestudent -> OnnxByteStudent.boundary_offsets) on the
bench12clean slices and splits each pass into the time inside ONNX
Runtime's session.run (the model) and everything else (candidate
positions, byte encoding, windowing, sigmoid, offsets). The session's run
method is wrapped with time.perf_counter; the wrapper adds two clock reads
per batch, so the measured total is a hair above run_timing's.

    python scripts/speed2/profile_bytestudent.py --bytestudent DIR \
        [--onnx model.onnx] [--threads 1] [--passes 20] --out FILE.json

A timing job: run it alone on the machine, in the timing window (it does
not check the CPU power state itself; paper_timing.sh does).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "speed2"))
sys.path.insert(0, str(ROOT / "src"))


def profile(student, slices, passes: int, warmup: int = 3) -> dict:
    sess = student.ort
    inner = sess.run
    acc = {"model_s": 0.0, "calls": 0}

    def timed_run(*flat):
        t0 = time.perf_counter()
        out = inner(*flat)
        acc["model_s"] += time.perf_counter() - t0
        acc["calls"] += 1
        return out

    sess.run = timed_run
    try:
        for _ in range(warmup):
            for _k, text in slices:
                student.boundary_offsets(text)
        rows = []
        for _ in range(passes):
            acc["model_s"], acc["calls"] = 0.0, 0
            t0 = time.perf_counter()
            for _k, text in slices:
                student.boundary_offsets(text)
            total = time.perf_counter() - t0
            rows.append({"total_s": total, "model_s": acc["model_s"],
                         "calls": acc["calls"]})
    finally:
        sess.run = inner
    tot = sorted(r["total_s"] for r in rows)
    shares = sorted(r["model_s"] / r["total_s"] for r in rows)
    mid = len(rows) // 2
    return {"passes": rows, "median_total_s": tot[mid],
            "model_share_median": shares[mid],
            "model_share_min": shares[0], "model_share_max": shares[-1],
            "calls_per_pass": rows[0]["calls"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bytestudent", required=True, type=Path)
    ap.add_argument("--onnx", default="model.onnx")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--passes", type=int, default=20)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)
    import common2 as c2
    c2.set_thread_env(args.threads)
    import run_timing as rt

    stu = rt._load_bytestudent(args.bytestudent,
                               args.bytestudent / args.onnx, args.threads)
    slices = rt.bench12()
    res = profile(stu, slices, args.passes)
    chars = sum(len(t) for _k, t in slices)
    doc = {"bytestudent": str(args.bytestudent), "onnx": args.onnx,
           "threads": args.threads, "texts": "bench12clean", "chars": chars,
           "chars_per_s_median": chars / res["median_total_s"],
           "machine": c2.machine_info(), **res}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    print(f"model share {100 * res['model_share_median']:.1f}% "
          f"[{100 * res['model_share_min']:.1f}, "
          f"{100 * res['model_share_max']:.1f}], "
          f"{doc['chars_per_s_median']:.0f} chars/s -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
