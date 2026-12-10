#!/usr/bin/env python3
"""Estimate the project's compute budget for the ARR checklist (C1) and the
paper's "Compute" paragraph, from the run logs and result files.

    python scripts/paper/compute_budget.py --desktop-logs DIR [DIR ...] \
        --out results/compute/budget.json

GPU (the desktop's GTX 1660 SUPER), from copies of the desktop's log
directories (results/phase1/logs, results/phase2/logs):
  - teacher labelling: every "[done] ... in <N>s" and "labelled ... in
    <N>s" line of a label log (each unit's GPU run; reruns after a restart
    are counted again, because they used the GPU again);
  - student training: per training log, the elapsed seconds of the last
    "step k/K ... (<N>s)" line after each "train start"/trainer restart
    (the trainer prints the seconds since its own start).
CPU (evaluation), from the result files on this machine:
  - every evaluation cell JSON (results/**/<dataset>__<variant>.json with
    a "seconds" field) contributes seconds x threads, the threads read
    from its command line (--threads N; 1 if absent);
  - every timing record (results/speed2/timing*/*.json with
    "reps_perf_s") contributes its preheat plus its repetitions' seconds
    times threads.
The numbers are lower bounds of the machine time used (idle waits, data
building and failed runs that left no record are not counted) and are
reported as rounded estimates.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LABEL_RE = re.compile(r"(?:^\[done\] .* in |^labelled .* in )([0-9.]+)s\b")
STEP_RE = re.compile(r"^step \d+/\d+ .*\(([0-9.]+)s\)\s*$")
THREADS_RE = re.compile(r"--threads[ =](\d+)")


def gpu_seconds(log_dirs: list[Path]) -> dict:
    label_s = 0.0
    label_units = 0
    train_s = 0.0
    train_runs = 0
    for d in log_dirs:
        for f in sorted(d.glob("*.log")):
            text = f.read_text(encoding="utf-8", errors="replace")
            if f.name.startswith("label"):
                # each unit logs the labeller's "labelled ... in Ns" and
                # then the driver's "[done] ... in Ns" (which includes it);
                # a "labelled" line counts only when no "[done]" line
                # follows it before the next unit (10 Dec: both were
                # counted, doubling the labelling time)
                pending = None
                for line in text.splitlines():
                    m = LABEL_RE.search(line)
                    if not m:
                        continue
                    if line.startswith("[done]"):
                        label_s += float(m.group(1))
                        label_units += 1
                        pending = None
                    else:
                        if pending is not None:
                            label_s += pending
                            label_units += 1
                        pending = float(m.group(1))
                if pending is not None:
                    label_s += pending
                    label_units += 1
            # train.log (the leg-1/leg-2 driver: several students) and
            # train_<name>.log
            if f.name == "train.log" or f.name.startswith("train_"):
                last = None
                for line in text.splitlines():
                    m = STEP_RE.match(line.strip())
                    if m:
                        s = float(m.group(1))
                        if last is not None and s < last:
                            # the trainer restarted: close the earlier run
                            train_s += last
                            train_runs += 1
                        last = s
                if last is not None:
                    train_s += last
                    train_runs += 1
    return {"labelling_s": label_s, "labelling_units": label_units,
            "training_s": train_s, "training_runs": train_runs}


def cpu_seconds(root: Path) -> dict:
    cells_s = 0.0
    n_cells = 0
    # os.walk without following symlinks: results/ holds symlinked
    # directories (e.g. results/phase1/g1root_d35) that would count the
    # same cells twice
    files = []
    for dirpath, _dirs, names in os.walk(root / "results", followlinks=False):
        files += [Path(dirpath) / n for n in names
                  if n.endswith(".json") and "__" in n]
    for f in sorted(files):
        if f.is_symlink() or f.name.endswith(".coverage.json") \
                or "__vs__" in f.name:
            continue
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            continue
        if not isinstance(d, dict) or "seconds" not in d or "f1" not in d:
            continue
        cl = d.get("command_line") or ""
        if isinstance(cl, list):
            cl = " ".join(map(str, cl))
        m = THREADS_RE.search(cl)
        threads = int(m.group(1)) if m else 1
        cells_s += float(d["seconds"]) * threads
        n_cells += 1
    timing_s = 0.0
    n_timing = 0
    for f in root.glob("results/speed2/timing*/*.json"):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(d, dict) or "reps_perf_s" not in d:
            continue
        per_pass = d.get("reps_perf_s") or []
        passes = d.get("passes_per_rep") or [1] * len(per_pass)
        reps = sum(float(s) * int(p) for s, p in zip(per_pass, passes))
        threads = int(d.get("threads") or 1)
        timing_s += (float(d.get("preheat_s") or 0.0) + reps) * threads
        n_timing += 1
    return {"evaluation_cells_core_s": cells_s, "evaluation_cells": n_cells,
            "timing_core_s": timing_s, "timing_records": n_timing}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Estimate the compute budget from logs and results.")
    ap.add_argument("--desktop-logs", type=Path, nargs="+", required=True)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    gpu = gpu_seconds(args.desktop_logs)
    cpu = cpu_seconds(args.root)
    doc = {
        "gpu": gpu,
        "cpu": cpu,
        "gpu_hours": round((gpu["labelling_s"] + gpu["training_s"]) / 3600, 1),
        "cpu_core_hours": round((cpu["evaluation_cells_core_s"]
                                 + cpu["timing_core_s"]) / 3600, 1),
        "desktop_logs": [str(d) for d in args.desktop_logs],
        "note": ("lower bounds from the run logs and result files; see "
                 "scripts/paper/compute_budget.py"),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(doc, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
