"""Q17b student training throughput on CUDA (bench_gpu.sh step 4).

Runs scripts/student/train_student.py --device cuda (the deliverable-A
path) as subprocesses on the staged bench blocks, for the point-A
student config s1_8L_d192_w128 at several batch sizes, and reports
steady-state steps/s (+ tokens/s) per batch size with the starvation
metric (data_wait_s per step from the train log), the GPU utilisation
and peak CUDA memory (train_student.py's own sampler + torch peak
stats), and every per-step record.

Blocks: the staged student_blocks dir (built on codeserver from real
web-dev token ids, tiled; see prepare_bench_inputs.py).  Targets are
random uint8 - the values do not affect speed.

--device cpu runs the same code on CPU (codeserver validation of this
script; CPU numbers are not measurements).

Usage (bench_gpu.sh runs this; manual, desktop):
    <torch-venv>/bin/python scripts/desktop/bench_student_gpu.py \
        --blocks <inputs>/student_blocks --config s1_8L_d192_w128 \
        --batches 16 64 --steps 60 --device cuda \
        --out student.json [--deadline <unix-ts>]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", type=Path, required=True,
                    help="staged bench blocks dir (manifest.json + "
                         "bench.npz)")
    ap.add_argument("--config", default="s1_8L_d192_w128",
                    help="the point-A student config")
    ap.add_argument("--batches", nargs="+", type=int, default=[16, 64])
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--tmpdir", type=Path, default=None,
                    help="run dirs (default: a fresh dir under /tmp)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--deadline", type=float, default=0)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    runs_dir = args.tmpdir or Path(time.strftime(
        "/tmp/q17b_student_%Y%m%d_%H%M%S"))
    runs_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((args.blocks / "manifest.json").read_text(
        encoding="utf-8"))
    script = ROOT / "scripts" / "student" / "train_student.py"
    print(f"student bench: config {args.config}, batches {args.batches}, "
          f"{args.steps} steps, device {args.device}, blocks "
          f"{manifest['totals']['blocks']} x "
          f"{manifest['block_tokens']} tokens"
          f"{' (SMOKE)' if args.smoke else ''}")

    results: list[dict] = []

    def save():
        doc = {"config": args.config, "steps": args.steps,
               "device": args.device, "threads": args.threads,
               "blocks_manifest": manifest, "smoke": bool(args.smoke),
               "runs": results}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(doc, indent=1), encoding="utf-8")

    for b in args.batches:
        if args.deadline and time.time() > args.deadline:
            results.append({"batch": b, "skipped": "deadline"})
            save()
            continue
        run = runs_dir / f"run_b{b}"
        cmd = [sys.executable, str(script),
               "--config", args.config, "--data", str(args.blocks),
               "--out", str(run), "--seed", "0",
               "--threads", str(args.threads), "--batch", str(b),
               "--max-steps", str(args.steps), "--eval-every", "0",
               "--save-every", "0", "--embed-init", "random",
               "--device", args.device, "--fresh"]
        t0 = time.perf_counter()
        r = subprocess.run(cmd, capture_output=True, text=True)
        wall = time.perf_counter() - t0
        if r.returncode != 0:
            print(f"  batch {b}: FAILED (rc {r.returncode})\n"
                  f"{r.stdout[-400:]}\n{r.stderr[-600:]}")
            results.append({"batch": b, "failed": f"rc {r.returncode}",
                            "stderr_tail": r.stderr[-600:],
                            "stdout_tail": r.stdout[-400:]})
            save()
            continue
        log = [json.loads(l) for l in
               (run / "train_log.jsonl").read_text().splitlines()]
        # steady state: skip the first steps (warmup) but always keep
        # >= 2 records so the interval math below has a denominator
        steady = log[min(5, max(1, len(log) - 3)):]
        n_steady = len(steady)
        dt = (steady[-1]["elapsed_s"] - steady[0]["elapsed_s"]) \
            if n_steady > 1 else steady[0]["elapsed_s"]
        steps_per_s = ((n_steady - 1) / dt if n_steady > 1 and dt > 0
                       else (1 / dt if dt > 0 else 0.0))
        toks = sum(rec["tokens"] for rec in steady) / max(1, n_steady)
        row = {
            "batch": b, "steps_run": len(log), "wall_s": round(wall, 1),
            "steps_per_s": round(steps_per_s, 3),
            "tokens_per_step": toks,
            "tokens_per_s": round(toks * steps_per_s, 1),
            "data_wait_s_per_step": round(
                sum(rec["data_wait_s"] for rec in steady) / n_steady, 6),
            "train_summary": json.loads(
                (run / "train_summary.json").read_text()),
            "run_config": json.loads(
                (run / "run_config.json").read_text()),
            "per_step": log,
        }
        gpu_util_p = run / "gpu_util.json"
        if gpu_util_p.is_file():
            row["gpu_util"] = json.loads(gpu_util_p.read_text())
        device_line = next((l for l in r.stdout.splitlines()
                            if l.startswith("device ")), "")
        if device_line:
            row["device_line"] = device_line
        results.append(row)
        g = row.get("gpu_util", {}).get("gpu_util", {})
        print(f"  batch {b}: {row['steps_per_s']:.2f} steps/s "
              f"= {row['tokens_per_s']:,.0f} tokens/s "
              f"({row['wall_s']}s wall incl. startup; data wait "
              f"{row['data_wait_s_per_step'] * 1000:.1f} ms/step"
              + (f"; gpu util mean {g.get('util_mean')}% max "
                 f"{g.get('util_max')}%, cuda peak "
                 f"{row['gpu_util']['cuda_peak_memory'].get('max_memory_reserved_mib')} MiB"
                 if row.get("gpu_util") else "") + ")")
        save()

    best = max((r for r in results if "steps_per_s" in r),
               key=lambda r: r["steps_per_s"], default=None)
    if best:
        print(f"best: {best['steps_per_s']:.2f} steps/s at batch "
              f"{best['batch']}")
    save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
