#!/usr/bin/env python
"""Driver: run the full SaT measurement matrix SEQUENTIALLY (one compute
process at a time, machine stays otherwise idle).

Matrix:
- accuracy (results/speed/acc/): 4 ONNX models x 5 stride/batch configs at
  12 threads (results are thread-independent; one config re-run at 1 and 4
  threads as a stability check), plus PyTorch sat-3l-sm x 5 configs.
- timing (results/speed/time/): every config x {1, 4, 12} threads on the
  fixed timing text (time2); sat-12l-sm at 1 thread uses the smaller sub12
  text (task-sanctioned); flagship config also timed on all 20 slices
  (bench20) at 4 and 12 threads as an extrapolation cross-check.

Retry: runs that fail (e.g. 20-minute load-gate timeout) are retried twice
at the end.  Existing output files are skipped (resume-safe).
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_speed as cs  # noqa: E402

PY = cs.ROOT / ".venv" / "bin" / "python"
LOGS = cs.OUT / "logs"
CONFIGS = [(64, 32), (128, 32), (256, 32), (512, 32), (64, 128)]
ONNX_MODELS = ["sat-3l-sm", "sat-1l-sm", "sat-3l", "sat-12l-sm"]
THREADS = [1, 4, 12]


def acc_name(model, backend, s, b, t):
    return (f"{model}__{backend}__s{s}b{b}__t{t}.json")


def time_name(model, backend, s, b, t, txt="time2"):
    return (f"{model}__{backend}__s{s}b{b}__t{t}__{txt}.json")


def run(cmd, log_name, results_path, state):
    t0 = time.time()
    with open(LOGS / log_name, "a", encoding="utf-8") as lf:
        lf.write(f"\n==== {' '.join(map(str, cmd))}\n")
        lf.flush()
        p = subprocess.run([str(c) for c in cmd], stdout=lf,
                           stderr=subprocess.STDOUT)
    dt = time.time() - t0
    ok = p.returncode == 0 and results_path.exists()
    state.append({"cmd": [str(c) for c in cmd], "ok": bool(ok),
                  "rc": p.returncode, "wall_s": dt,
                  "output": str(results_path)})
    print(f"[{time.strftime('%H:%M:%S')}] {'OK ' if ok else 'FAIL'} "
          f"{results_path.name} ({dt / 60:.1f} min)", flush=True)
    (cs.OUT / "matrix_state.json").write_text(
        json.dumps(state, indent=1), encoding="utf-8")
    return ok


def main() -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    (cs.OUT / "acc").mkdir(exist_ok=True)
    (cs.OUT / "time").mkdir(exist_ok=True)
    state = json.loads((cs.OUT / "matrix_state.json").read_text(
        encoding="utf-8")) if (cs.OUT / "matrix_state.json").exists() else []
    done = {s["output"] for s in state if s["ok"]}
    queue = []

    # ---- accuracy (thread-independent; 12 threads = fastest safe) -------
    for model in ONNX_MODELS:
        for s, b in CONFIGS:
            out = cs.OUT / "acc" / acc_name(model, "onnx", s, b, 12)
            if str(out) in done:
                continue
            extra = ["--verify-split"] if (
                model in ("sat-3l-sm", "sat-3l") and (s, b) == (64, 32)
            ) else []
            queue.append(([PY, "scripts/speed/sat_accuracy.py",
                           "--model", model, "--backend", "onnx",
                           "--stride", s, "--batch", b, "--threads", 12]
                          + extra, "acc.log", out))
    # torch sat-3l-sm accuracy
    for s, b in CONFIGS:
        out = cs.OUT / "acc" / acc_name("sat-3l-sm", "torch", s, b, 12)
        if str(out) not in done:
            queue.append(([PY, "scripts/speed/sat_accuracy.py",
                           "--model", "sat-3l-sm", "--backend", "torch",
                           "--stride", s, "--batch", b, "--threads", 12],
                          "acc.log", out))
    # thread stability check of one accuracy config
    for t in (1, 4):
        out = cs.OUT / "acc" / acc_name("sat-3l-sm", "onnx", 64, 32, t)
        if str(out) not in done:
            queue.append(([PY, "scripts/speed/sat_accuracy.py",
                           "--model", "sat-3l-sm", "--backend", "onnx",
                           "--stride", 64, "--batch", 32, "--threads", t],
                          "acc.log", out))

    # ---- timing -----------------------------------------------------------
    for model in ONNX_MODELS + ["sat-3l-sm__torch"]:
        backend = "torch" if model.endswith("__torch") else "onnx"
        m = model[:-7] if backend == "torch" else model
        for s, b in CONFIGS:
            for t in THREADS:
                txt = ("sub12"
                       if (m in ("sat-12l-sm",) and t == 1) else "time2")
                out = cs.OUT / "time" / time_name(m, backend, s, b, t, txt)
                if str(out) in done:
                    continue
                queue.append(([PY, "scripts/speed/sat_timing.py",
                               "--model", m, "--backend", backend,
                               "--stride", s, "--batch", b,
                               "--threads", t, "--text-set", txt],
                              "time.log", out))
    # full-benchmark-text cross-check for the flagship config
    for t in (4, 12):
        out = cs.OUT / "time" / time_name("sat-3l-sm", "onnx", 64, 32, t,
                                          "bench20")
        if str(out) not in done:
            queue.append(([PY, "scripts/speed/sat_timing.py",
                           "--model", "sat-3l-sm", "--backend", "onnx",
                           "--stride", 64, "--batch", 32, "--threads", t,
                           "--text-set", "bench20"], "time.log", out))

    print(f"queue: {len(queue)} runs (skipped {len(done)} already done)",
          flush=True)
    failures = []
    for i, (cmd, log, out) in enumerate(queue):
        print(f"[{time.strftime('%H:%M:%S')}] ({i + 1}/{len(queue)}) "
              f"starting {out.name}", flush=True)
        if not run(cmd, log, out, state):
            failures.append((cmd, log, out))

    # retry failures (e.g. load-gate timeouts) up to 2 more times
    for attempt in (1, 2):
        if not failures:
            break
        print(f"retrying {len(failures)} failed runs (attempt {attempt})",
              flush=True)
        retry, failures = failures, []
        for cmd, log, out in retry:
            time.sleep(60 * attempt)
            if not run(cmd, log, out, state):
                failures.append((cmd, log, out))

    print(f"DONE. ok={sum(1 for s in state if s['ok'])} "
          f"failed={len(failures)}", flush=True)
    for cmd, _, out in failures:
        print("FAILED:", " ".join(cmd), "->", out, flush=True)


if __name__ == "__main__":
    main()
