"""Q17b bench merge: the ONE results JSON (bench_gpu.sh final step).

Reads the partials the bench steps wrote (env.json from the bash
checks, parity.json, teacher.json, student.json), the monitor series
from the bench log (MON lines; PHASE lines mark step boundaries) and
writes <results>/bench_gpu.json: environment, the RAM/GPU-refusal
check numbers, the parity result (pass/fail per script), the teacher
throughput variants (naive fp16 vs fp32-converted), the student
training steps/s with per-step records, peak host RSS and GPU memory
per bench step, and the wall-time estimates derived from the measured
numbers only.

Usage (bench_gpu.sh runs this):
    <py> scripts/desktop/bench_merge.py --results <dir> \
        --log <dir>/bench_gpu.log --tmp <tmpdir> \
        --start <unix-ts> [--smoke]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def hms(s: float) -> str:
    s = int(round(s))
    return f"{s // 3600}h{(s % 3600) // 60:02d}m{s % 60:02d}s"


def parse_monitor(log: Path, monitor_tsv: Path):
    """PHASE lines from the bench log + MON lines from the monitor tsv
    -> (samples, phases): samples sorted by ts; phases carry their
    [start, end) window and status."""
    samples = []
    open_phase: dict[str, dict] = {}
    phases: list[dict] = []
    for line in log.read_text(encoding="utf-8").splitlines():
        f = line.split()
        if not f or f[0] != "PHASE" or len(f) < 4:
            continue
        if f[2] == "start":
            open_phase[f[1]] = {"name": f[1], "t0": float(f[3]),
                                "t1": None, "status": None}
            phases.append(open_phase[f[1]])
        elif f[2] == "end":
            ph = open_phase.pop(f[1], None)
            if ph is not None:
                ph["t1"] = float(f[3])
                ph["status"] = f[4] if len(f) > 4 else "ok"
    for line in monitor_tsv.read_text(encoding="utf-8").splitlines():
        f = line.split()
        if len(f) >= 5:
            samples.append({"ts": float(f[0]),
                            "tree_rss_kib": int(f[1]),
                            "sys_used_mib": int(f[2]),
                            "gpu_mib": int(f[3]),
                            "gpu_util": int(f[4])})
    samples.sort(key=lambda s: s["ts"])
    return samples, phases


def phase_peaks(samples: list[dict], ph: dict) -> dict:
    t0, t1 = ph["t0"], ph["t1"] if ph["t1"] is not None else time.time()
    inside = [s for s in samples if t0 <= s["ts"] < t1]
    if not inside:
        return {"samples": 0}
    return {
        "samples": len(inside),
        "wall_s": round(t1 - t0, 1),
        "host_tree_rss_mib_peak":
            round(max(s["tree_rss_kib"] for s in inside) / 1024),
        "sys_ram_used_mib_peak":
            max(s["sys_used_mib"] for s in inside),
        "gpu_mem_mib_peak": max(s["gpu_mib"] for s in inside),
        "gpu_util_mean": round(
            sum(s["gpu_util"] for s in inside) / len(inside), 1),
        "gpu_util_max": max(s["gpu_util"] for s in inside),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--log", type=Path, required=True)
    ap.add_argument("--monitor", type=Path, required=True,
                    help="the monitor tsv (ts, tree_rss_kib, "
                         "sys_used_mib, gpu_mib, gpu_util)")
    ap.add_argument("--tmp", type=Path, required=True)
    ap.add_argument("--start", type=float, required=True,
                    help="bench start unix ts")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    def load(name: str) -> dict | None:
        p = args.tmp / name
        return (json.loads(p.read_text(encoding="utf-8"))
                if p.is_file() else None)

    env = load("env.json") or {}
    parity = load("parity.json")
    teacher = load("teacher.json")
    student = load("student.json")
    models = load("models.json")
    samples, phases = parse_monitor(args.log, args.monitor)
    per_phase = {ph["name"]: {**phase_peaks(samples, ph),
                              "status": ph["status"]}
                 for ph in phases}

    doc = {
        "bench": "q17b bench_gpu (GPU paths: teacher labelling + "
                 "student training)",
        "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "smoke": bool(args.smoke),
        "wall_s": round(time.time() - args.start, 1),
        "environment": env,
        "models": models,
        "monitor": {
            "n_samples": len(samples),
            "interval_s": env.get("monitor_interval_s"),
            "note": "the full series is appended to bench_gpu.log "
                    "(MON block at the end); peaks below are per "
                    "bench step (PHASE windows)",
            "per_phase": per_phase,
            "overall": {
                "host_tree_rss_mib_peak": round(
                    max((s["tree_rss_kib"] for s in samples), default=0)
                    / 1024),
                "sys_ram_used_mib_peak": max(
                    (s["sys_used_mib"] for s in samples), default=0),
                "gpu_mem_mib_peak": max(
                    (s["gpu_mib"] for s in samples), default=0),
                "gpu_util_max": max(
                    (s["gpu_util"] for s in samples), default=0),
            },
        },
    }

    # ---- parity -------------------------------------------------------
    if parity is not None:
        doc["parity"] = parity
    else:
        doc["parity"] = {"status": "MISSING (phase failed?)"}

    # ---- teacher throughput + estimates -------------------------------
    if teacher is not None:
        doc["teacher"] = teacher
        best_fp32 = max(
            (v for v in teacher.get("variants", [])
             if v.get("dtype") == "fp32" and "chars_per_s" in v),
            key=lambda v: v["chars_per_s"], default=None)
        best_naive = max(
            (v for v in teacher.get("variants", [])
             if v.get("dtype") == "fp16" and "chars_per_s" in v
             and "wtp" in str(v.get("engine", ""))),
            key=lambda v: v["chars_per_s"], default=None)
        est = {}
        for chars in (100_000_000, 500_000_000, 1_000_000_000):
            row = {}
            for tag, best in (("fp32", best_fp32),
                              ("naive_fp16", best_naive)):
                if best:
                    t = chars / best["chars_per_s"]
                    row[tag] = {
                        "model": best.get("model"),
                        "chars_per_s": best["chars_per_s"],
                        "wall": hms(t), "wall_s": round(t, 1)}
            est[str(chars)] = row
        doc["estimates"] = {
            "note": "single-process rates measured above, nothing else; "
                    "fp32 = best measured fp32-converted variant, "
                    "naive_fp16 = the wtpsplit CUDA path",
            "label_chars": est,
        }

    # ---- student throughput + estimates -------------------------------
    if student is not None:
        doc["student"] = student
        best = max((r for r in student.get("runs", [])
                    if "steps_per_s" in r),
                   key=lambda r: r["steps_per_s"], default=None)
        cpt = student.get("blocks_manifest", {}).get("chars_per_token")
        if best is not None and cpt:
            bt = student["blocks_manifest"]["block_tokens"]
            train_est = {}
            for chars in (100_000_000, 500_000_000, 1_000_000_000):
                blocks = chars / (cpt * bt)
                steps = blocks / best["batch"]
                t = steps / best["steps_per_s"]
                train_est[str(chars)] = {
                    "blocks": round(blocks), "steps": round(steps),
                    "steps_per_s": best["steps_per_s"],
                    "batch": best["batch"],
                    "wall": hms(t), "wall_s": round(t, 1)}
            doc["estimates"] = doc.get("estimates", {})
            doc["estimates"]["train_one_epoch"] = {
                "note": "pure optimizer-step time at the best measured "
                        "batch (no dev evals, no second view pass, no "
                        "checkpointing)",
                "chars_per_token": cpt, "block_tokens": bt,
                **train_est}

    out = args.results / "bench_gpu.json"
    out.write_text(json.dumps(doc, indent=1, ensure_ascii=False),
                   encoding="utf-8")
    print(f"wrote {out} "
          f"({out.stat().st_size / 1e3:.0f} kB, bench wall "
          f"{doc['wall_s']}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
