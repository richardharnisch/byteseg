#!/usr/bin/env python
"""End-to-end speed harness for the SaT pipeline, int8 SaT and students.

PREPARED FOR THE ORCHESTRATOR - DO NOT RUN ON A BUSY MACHINE.
Every number here is a timing; it is only valid on an idle machine
(PLAN.md protocol: 1-minute load < 1.5 excluding this job).

What is measured, per configuration (one OS process per configuration,
sequential, resumable, results/speed2/timing/<id>.json):

- throughput: end-to-end (string in -> sentence-end offsets out) over the
  10 clean benchmark slices (~200k chars, results/speed/bench_texts),
  per-slice times recorded for EVERY repetition so Latin / Cyrillic /
  Devanagari / Hangul chars/s come out of the SAME runs; 1 warm-up + N
  repetitions (default 5), time.perf_counter, median + min/max;
- latency: single-string end-to-end on a 100-char and a 1,000-char prefix
  of English-EWT__clean (median of 30, after warm-up; 1 thread);
- model size, model load time, peak RSS (ru_maxrss of the worker process);
- teacher mode: batched predict_proba over all 10 slices in ONE call (the
  corpus mode used for teacher-target generation), ONNX batch 64 and 128.

Configurations (per thread count 1 and 12):

- wtpsplit: SaT.split library default (sat-3l-sm, stride 64, batch 32) -
  the library-default reference line (never the headline);
- fastsat: this work's pipeline (microsplit.fastinfer), fp32 + int8
  (pertensor) at strides 64/128/256/512 in preset "full", stride 256
  (point A) in preset "headline"; perchannel in "full" only;
- students: every S1/S2/S3 ONNX, fp32 and int8;
- teacher: sat-12l-sm and sat-3l-sm through fastsat at batch 64/128,
  stride 256.

Idle gate: before warm-up and before every repetition the worker waits
until the 1-minute load average MINUS this harness's own recent activity
(EMA estimate over results/speed2/activity.jsonl, same rectangle-EMA
formula as scripts/speed/common_speed.py) is < 1.5, up to --max-wait
seconds; a repetition that spans a laptop suspend (wall - perf gap) is
redone (up to 3 times).

Usage (idle machine only):
    nice -n 10 .venv/bin/python scripts/speed2/run_timing.py --dry-run
    nice -n 10 .venv/bin/python scripts/speed2/run_timing.py \
        --preset headline            # see SPEED2_READY.md for duration
    nice -n 10 .venv/bin/python scripts/speed2/run_timing.py --preset full
"""
from __future__ import annotations

import argparse
import json
import math
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common2 as c2  # noqa: E402

c2.ensure_src()

TIMING_DIR = c2.OUT / "timing"
ACTIVITY = c2.OUT / "activity.jsonl"
LOAD_GATE = 1.5
SUSPEND_GAP_S = 2.0
LATENCY_KEYS = ("prefix100", "prefix1000")


# ---------------------------------------------------------------------------
# idle gate (own-activity-aware; rectangle-EMA, as scripts/speed/)
# ---------------------------------------------------------------------------
def read_loadavg() -> float:
    with open("/proc/loadavg", encoding="utf-8") as f:
        return float(f.read().split()[0])


def append_activity(t0: float, t1: float, nthreads: int) -> None:
    ACTIVITY.parent.mkdir(parents=True, exist_ok=True)
    with open(ACTIVITY, "a", encoding="utf-8") as f:
        f.write(json.dumps({"t0": t0, "t1": t1,
                            "threads": int(nthreads)}) + "\n")


def own_load_estimate() -> float:
    now = time.time()
    own = 0.0
    try:
        lines = ACTIVITY.read_text(encoding="utf-8").splitlines()
    except OSError:
        return 0.0
    for line in lines[-512:]:
        try:
            seg = json.loads(line)
        except json.JSONDecodeError:
            continue
        age = now - float(seg["t1"])
        if age < -5 or age > 240:
            continue
        dur = max(0.0, float(seg["t1"]) - float(seg["t0"]))
        own += (float(seg.get("threads", 1))
                * (1.0 - math.exp(-dur / 60.0))
                * math.exp(-max(0.0, age) / 60.0))
    return own


def gate(label: str, max_wait_s: float, poll_s: float = 15.0) -> dict:
    """Wait until external 1-min load (minus own activity) < LOAD_GATE."""
    polls = []
    waited = 0.0
    while True:
        load = read_loadavg()
        ext = max(0.0, load - own_load_estimate())
        polls.append({"t": time.time(), "load1": load, "external": ext,
                      "ok": ext < LOAD_GATE})
        if ext < LOAD_GATE:
            return {"label": label, "waited_s": waited, "polls": polls}
        if waited >= max_wait_s:
            raise RuntimeError(f"load gate never cleared for {label!r}: "
                               f"external {ext:.2f}")
        time.sleep(poll_s)
        waited += poll_s


# ---------------------------------------------------------------------------
# configuration matrix
# ---------------------------------------------------------------------------
def bench10() -> list[tuple[str, str]]:
    return [(f"{tb}__clean", c2.read_slice(f"{tb}__clean"))
            for tb in c2.TREEBANKS10]


def _student_configs(stu_dir: Path, threads: int, reps: int, texts: str,
                     ckpt: Path, latency: bool):
    from microsplit.students import S1_CONFIGS, S2_CONFIGS

    names = list(S1_CONFIGS) + list(S2_CONFIGS) + ["s3_bytefc_pilot"]
    out = []
    for name in names:
        base = "s3_bytefc_pilot" if name == "s3_bytefc_pilot" else name
        for q, tag in ((stu_dir / f"{base}.onnx", "fp32"),
                       (stu_dir / f"{base}.int8.onnx", "int8")):
            if not q.is_file():
                continue
            out.append(dict(
                kind="student", student=name, onnx_file=str(q),
                ckpt=str(ckpt) if name == "s3_bytefc_pilot" else None,
                threads=threads, reps=reps, texts=texts, onnx=tag,
                id=f"student__{name}__{tag}"
                   f"{'__latency' if latency else ''}__t{threads}"))
    return out


def configs(preset: str, threads_list: list[int], reps: int) -> list[dict]:
    out: list[dict] = []
    sat3 = "sat-3l-sm"
    stu_dir = c2.OUT / "students"
    ckpt = c2.ROOT / "results" / "runs" / "pilot-aug" / "best.pt"
    for threads in threads_list:
        # --- SaT library default (reference line, never the headline) ----
        out.append(dict(kind="wtpsplit", model=sat3, stride=64, batch=32,
                        threads=threads, reps=reps, texts="bench10clean",
                        onnx="fp32",
                        id=f"wtpsplit__{sat3}__s64b32__t{threads}"))
        # --- our pipeline --------------------------------------------------
        strides = [256] if preset == "headline" else [64, 128, 256, 512]
        variants = [("fp32", "fp32"), ("pertensor", "int8")]
        if preset == "full":
            variants.append(("perchannel", "int8pc"))
        for stride in strides:
            for onnx, tag in variants:
                out.append(dict(kind="fastsat", model=sat3, stride=stride,
                                batch=32, threads=threads, reps=reps,
                                texts="bench10clean", onnx=onnx,
                                id=f"fastsat__{sat3}__s{stride}b32{tag}"
                                f"__t{threads}"))
        # --- students ------------------------------------------------------
        out += _student_configs(stu_dir, threads, reps, "bench10clean",
                                ckpt, latency=False)
        # --- teacher throughput mode ---------------------------------------
        for model in ("sat-12l-sm", sat3):
            for batch in (64, 128):
                out.append(dict(kind="teacher", model=model, stride=256,
                                batch=batch, threads=threads, reps=reps,
                                texts="bench10clean_onecall", onnx="fp32",
                                id=f"teacher__{model}__s256b{batch}"
                                f"__t{threads}"))
        # --- latency (short inputs): 1 thread only -------------------------
        if threads == 1:
            for onnx, tag in (("fp32", "fp32"), ("pertensor", "int8")):
                out.append(dict(kind="fastsat", model=sat3, stride=256,
                                batch=32, threads=1, reps=30,
                                texts="latency", onnx=onnx,
                                id=f"fastsat__{sat3}__s256b32{tag}"
                                   f"__latency__t1"))
            out += _student_configs(stu_dir, 1, 30, "latency", ckpt,
                                   latency=True)
    return out


# ---------------------------------------------------------------------------
# worker: one configuration, one process
# ---------------------------------------------------------------------------
def _text_set(kind: str) -> list[tuple[str, str]]:
    if kind.startswith("bench10"):
        return bench10()
    if kind == "latency":
        base = c2.read_slice("English-EWT__clean")
        return [("prefix100", base[:100]), ("prefix1000", base[:1000])]
    raise SystemExit(f"unknown texts kind {kind}")


def _build_engine(cfg: dict, threads: int):
    """-> (model_info, one_pass(slices) -> list[(key, chars, seconds)])."""
    t0 = time.perf_counter()
    kind = cfg["kind"]
    if kind == "wtpsplit":
        import onnxruntime as ort
        from wtpsplit import SaT

        from microsplit.fastinfer import resolve_onnx

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        sat = SaT(cfg["model"], ort_providers=["CPUExecutionProvider"],
                  ort_kwargs={"sess_options": so})
        eff = sat.model.ort_session.get_session_options() \
            .intra_op_num_threads
        assert eff == threads, "ORT thread setting did not take effect"
        info = {"type": "wtpsplit SaT.split", "model": cfg["model"],
                "onnx": str(resolve_onnx(cfg["model"])),
                "onnx_size_mb":
                    resolve_onnx(cfg["model"]).stat().st_size / 1e6,
                "load_s": time.perf_counter() - t0}

        def one_pass(slices):
            per = []
            for key, text in slices:
                t1 = time.perf_counter()
                list(sat.split(text, stride=cfg["stride"], block_size=512,
                               batch_size=cfg["batch"]))
                per.append((key, len(text), time.perf_counter() - t1))
            return per
        return info, one_pass

    if kind in ("fastsat", "teacher"):
        from microsplit.fastinfer import FastSat, resolve_onnx

        onnx = (resolve_onnx(cfg["model"]) if cfg["onnx"] == "fp32"
                else c2.OUT / "int8" / f"{cfg['model']}.{cfg['onnx']}.onnx")
        fs = FastSat(cfg["model"], onnx_path=onnx, threads=threads,
                     onnx_batch=cfg["batch"], stride=cfg["stride"])
        info = {"type": "fastsat" + ("+teacher" if kind == "teacher"
                                     else ""),
                "model": cfg["model"], "onnx": str(onnx),
                "onnx_size_mb": onnx.stat().st_size / 1e6,
                "load_s": time.perf_counter() - t0}
        if kind == "teacher":
            def one_pass(slices):
                texts = [t for _k, t in slices]
                t1 = time.perf_counter()
                fs.predict_proba(texts)
                return [("bench10clean_onecall",
                         sum(len(t) for _k, t in slices),
                         time.perf_counter() - t1)]
        else:
            def one_pass(slices):
                per = []
                for key, text in slices:
                    t1 = time.perf_counter()
                    fs.boundary_offsets(text, stride=cfg["stride"])
                    per.append((key, len(text), time.perf_counter() - t1))
                return per
        return info, one_pass

    if kind == "student":
        from microsplit.students import (S1_CONFIGS, S2_CONFIGS,
                                         StudentS1, StudentS2, StudentS3)

        name = cfg["student"]
        if name in S1_CONFIGS:
            stu = StudentS1(S1_CONFIGS[name], cfg["onnx_file"],
                            threads=threads)
        elif name in S2_CONFIGS:
            stu = StudentS2(S2_CONFIGS[name], cfg["onnx_file"],
                            threads=threads)
        else:
            stu = StudentS3(cfg["ckpt"], cfg["onnx_file"], threads=threads)
        info = {"type": "student", "student": name,
                "onnx": cfg["onnx_file"],
                "onnx_size_mb":
                    Path(cfg["onnx_file"]).stat().st_size / 1e6,
                "load_s": time.perf_counter() - t0}

        def one_pass(slices):
            per = []
            for key, text in slices:
                t1 = time.perf_counter()
                stu.boundary_offsets(text)
                per.append((key, len(text), time.perf_counter() - t1))
            return per
        return info, one_pass

    raise SystemExit(f"unknown kind {kind}")


def run_worker(cfg_path: Path, args) -> None:
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    c2.set_thread_env(cfg["threads"])           # BEFORE heavy imports
    import numpy as np  # noqa: F401

    slices = _text_set(cfg["texts"])
    n_chars = sum(len(t) for _k, t in slices)
    threads = int(cfg["threads"])
    reps = int(cfg["reps"])
    model_info, one_pass = _build_engine(cfg, threads)

    # ---- warm-up + repetitions with the idle gate -------------------------
    gates = []
    gates.append(gate(f"{cfg['id']} warmup", args.max_wait))
    tw0, tp0 = time.time(), time.perf_counter()
    one_pass(slices)
    append_activity(tw0, time.time(), threads)
    warm_s = time.perf_counter() - tp0

    per_rep_perf: list[float] = []
    per_slice_perf: list[list[tuple[str, int, float]]] = []
    suspends = []
    for r in range(reps):
        redone = 0
        while True:
            gates.append(gate(f"{cfg['id']} rep{r + 1}", args.max_wait))
            tw0, tp0 = time.time(), time.perf_counter()
            per = one_pass(slices)
            perf = time.perf_counter() - tp0
            tw1 = time.time()
            append_activity(tw0, tw1, threads)
            gap = tw1 - tw0 - perf
            if gap > SUSPEND_GAP_S and redone < 3:
                suspends.append({"rep": r + 1, "gap_s": gap})
                redone += 1
                continue
            break
        per_rep_perf.append(perf)
        per_slice_perf.append(per)
    med = sorted(per_rep_perf)[len(per_rep_perf) // 2]

    # ---- per-slice medians + per-script aggregation -----------------------
    keys = [k for k, _n, _t in per_slice_perf[0]]
    chars = {k: n for k, n, _t in per_slice_perf[0]}
    slice_med = {}
    for i, key in enumerate(keys):
        ts = sorted(row[i][2] for row in per_slice_perf)
        slice_med[key] = ts[len(ts) // 2]
    per_script = {}
    if cfg["texts"] == "bench10clean":
        agg: dict[str, list[float]] = {}
        agg_chars: dict[str, int] = {}
        for key in keys:
            tb = key.split("__")[0]
            script = c2.SCRIPT_OF[c2.LANGS[tb]]
            agg.setdefault(script, []).append(slice_med[key])
            agg_chars[script] = agg_chars.get(script, 0) + chars[key]
        per_script = {s: agg_chars[s] / sum(ts)
                      for s, ts in agg.items()}

    doc = {
        **cfg,
        "machine": c2.machine_info(),
        "model_info": model_info,
        "chars": n_chars,
        "warmup_perf_s": warm_s,
        "reps_perf_s": per_rep_perf,
        "median_perf_s": med,
        "min_perf_s": min(per_rep_perf),
        "max_perf_s": max(per_rep_perf),
        "chars_per_s_median": n_chars / med if cfg["texts"] != "latency"
        else None,
        "chars_per_s_min": (n_chars / max(per_rep_perf)
                            if cfg["texts"] != "latency" else None),
        "chars_per_s_max": (n_chars / min(per_rep_perf)
                            if cfg["texts"] != "latency" else None),
        "per_slice_median_s": slice_med,
        "per_slice_chars": chars,
        "per_script_chars_per_s": per_script,
        "latency_ms": ({k: 1000.0 * slice_med[k] for k in keys}
                       if cfg["texts"] == "latency" else None),
        "suspends": suspends,
        "gates": [{"label": g["label"], "waited_s": g["waited_s"],
                   "n_polls": len(g["polls"]),
                   "last_external": g["polls"][-1]["external"]}
                  for g in gates],
        "peak_rss_kb": resource.getrusage(
            resource.RUSAGE_SELF).ru_maxrss,
    }
    c2.dump_json(TIMING_DIR / f"{cfg['id']}.json", doc)
    print(f"worker done: {cfg['id']}")


# ---------------------------------------------------------------------------
# orchestrator
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=["headline", "full"],
                    default="headline")
    ap.add_argument("--threads", nargs="+", type=int, default=[1, 12])
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--latency-reps", type=int, default=30)
    ap.add_argument("--max-wait", type=float, default=3600.0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--worker", type=str, default=None,
                    help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.worker:
        run_worker(Path(args.worker), args)
        return

    TIMING_DIR.mkdir(parents=True, exist_ok=True)
    (TIMING_DIR / "PID").write_text(str(os.getpid()))
    try:
        run_all(args)
    finally:
        (TIMING_DIR / "PID").unlink(missing_ok=True)


def run_all(args) -> None:
    cs = configs(args.preset, args.threads, args.reps)
    for cfg in cs:
        if cfg["texts"] == "latency":
            cfg["reps"] = args.latency_reps
    done = lambda cfg: (TIMING_DIR / f"{cfg['id']}.json").is_file()  # noqa: E731
    if args.dry_run:
        for cfg in cs:
            print(f"{'DONE ' if done(cfg) else 'todo '} {cfg['id']}")
        print(f"{len(cs)} configurations, "
              f"{sum(done(c) for c in cs)} already done")
        return
    pending = [c for c in cs if args.force or not done(c)]
    print(f"{len(cs)} configurations, {len(pending)} to run", flush=True)
    failures = []
    for i, cfg in enumerate(pending):
        cfg_path = TIMING_DIR / f"pending.{cfg['id']}.json"
        c2.dump_json(cfg_path, cfg)
        print(f"[{i + 1}/{len(pending)}] {cfg['id']}", flush=True)
        t0 = time.perf_counter()
        r = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()),
             "--worker", str(cfg_path)],
            capture_output=True, text=True)
        if r.returncode != 0:
            failures.append(cfg["id"])
            print(f"  FAILED ({time.perf_counter() - t0:.0f}s): "
                  f"{r.stderr[-400:]}", flush=True)
        else:
            print(f"  ok ({time.perf_counter() - t0:.0f}s)", flush=True)
        cfg_path.unlink(missing_ok=True)
    rows = []
    for cfg in cs:
        p = TIMING_DIR / f"{cfg['id']}.json"
        if not p.is_file():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        rows.append({
            "id": cfg["id"], "kind": cfg["kind"], "onnx": cfg.get("onnx"),
            "threads": cfg["threads"],
            "chars_per_s_median": d.get("chars_per_s_median"),
            "chars_per_s_min": d.get("chars_per_s_min"),
            "chars_per_s_max": d.get("chars_per_s_max"),
            "latency_ms": d.get("latency_ms"),
            "per_script_chars_per_s": d.get("per_script_chars_per_s"),
            "peak_rss_kb": d.get("peak_rss_kb"),
            "model_size_mb": (d.get("model_info") or {}).get(
                "onnx_size_mb"),
            "model_load_s": (d.get("model_info") or {}).get("load_s"),
        })
    c2.dump_json(TIMING_DIR / "summary.json",
                 {"rows": rows, "failures": failures,
                  "machine": c2.machine_info()})
    print(f"wrote {TIMING_DIR / 'summary.json'}; failures: {failures}")


if __name__ == "__main__":
    main()
