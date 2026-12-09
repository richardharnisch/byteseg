#!/usr/bin/env python
"""Throwaway training-step thread benchmark for distill0 train.py.

Uses the SMOKE data (data/distill_pilot/smoke: en/ru/ko, 753 blocks) with
train.py's existing options only (--arm A1 --max-steps N --threads T
--out <dir>), timing 5+ training steps at intra-op thread counts 4 and 8.
No options are added; smoke blocks are small so each run costs seconds.
Reads the per-step rate from train_summary.json (train_s / steps) written
by train.py itself.
"""
from __future__ import annotations

import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]      # sat-cascade/
PY = ROOT / ".venv" / "bin" / "python"
TRAIN = ROOT / "scripts" / "distill0" / "train.py"
SMOKE = ROOT / "data" / "distill_pilot" / "smoke"
OUTDIR = Path(__file__).resolve().parent / "train_runs"

N_THREADS = [4, 8]
STEPS = 5          # train.py also evaluates at step 0 (excluded via summary math)


def main() -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    loadavg = open("/proc/loadavg").read().split()
    print(f"loadavg(1min) at start: {loadavg[0]}", flush=True)

    results = []
    for n in N_THREADS:
        out = OUTDIR / f"t{n}"
        cmd = [str(PY), str(TRAIN), "--arm", "A1",
               "--data-root", str(SMOKE), "--out", str(out),
               "--max-steps", str(STEPS), "--threads", str(n),
               "--eval-every", "1000", "--langs", "en", "ru", "ko"]
        t0 = time.perf_counter()
        r = subprocess.run(cmd, capture_output=True, text=True, check=False)
        wall = time.perf_counter() - t0
        if r.returncode != 0:
            print(f"[{n} threads] train.py FAILED:\n{r.stdout[-2000:]}\n"
                  f"{r.stderr[-2000:]}", flush=True)
            sys.exit(1)
        summary = json.loads((out / "train_summary.json").read_text())
        rec = {
            "threads": n,
            "steps": summary["steps"],
            "s_per_step_train": round(summary["s_per_step"], 3),
            "train_s": round(summary["train_s"], 3),
            "dev_s": round(summary["dev_s"], 3),
            "wall_s": round(wall, 1),
        }
        results.append(rec)
        print(f"[{n} threads] {rec['s_per_step_train']}s/step "
              f"(train {rec['train_s']}s, dev eval {rec['dev_s']}s, "
              f"wall {rec['wall_s']}s incl. model load)", flush=True)

    doc = {
        "benchmark": "distill0 train.py step rate, smoke data (en/ru/ko)",
        "data": "data/distill_pilot/smoke (753 blocks: 270 clean + 483 corr)",
        "steps": STEPS, "batch": 32,
        "command": "train.py --arm A1 --data-root <smoke> --max-steps 5 "
                   "--threads T --eval-every 1000 --langs en ru ko",
        "note": "train.py evaluates dev at step 0 and saves state; "
                "s_per_step from train_summary.json covers only the "
                "optimizer steps; wall_s includes sat-1l-sm load + "
                "step-0 dev eval.",
        "loadavg_1min_at_start": loadavg[0],
        "cpu": "Intel i7-1195G7, 4 cores / 8 hardware threads",
        "runs": results,
    }
    out = Path(__file__).resolve().parent / "train_threadbench.json"
    out.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
