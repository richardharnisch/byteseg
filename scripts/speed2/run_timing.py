#!/usr/bin/env python
"""End-to-end speed harness for the SaT pipeline, int8 SaT and students.

PREPARED FOR THE ORCHESTRATOR - DO NOT RUN ON A BUSY MACHINE.
Every number here is a timing; it is only valid on an idle machine
(idle-machine protocol: 1-minute load < 1.5 excluding this job).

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

Configurations (per thread count; presets "headline"/"full" run threads 1
and 4 for the G0b gate, "final" adds 8):

- wtpsplit: SaT.split library default (sat-3l-sm, stride 64, batch 32) -
  the library-default reference line (never the headline);
- fastsat: this work's pipeline (microsplit.fastinfer), fp32 + int8
  (pertensor) at strides 64/128/256/512 in preset "full", stride 256
  (point A) in preset "headline"; perchannel in "full" only;
- students: every S1/S2/S3 ONNX, fp32 and int8;
- teacher: sat-12l-sm and sat-3l-sm through fastsat at batch 64/128,
  stride 256.

Q30 presets (the paper's speed table):

- "final-batchsweep": fastsat sat-1l-sm / sat-3l-sm / sat-12l-sm /
  sat-3l at stride 256, ONNX batch 4/8/16/32/64 (4 and 8 added by
  D27), fp32 + int8 per-channel
  (where the quantized model exists), bench10clean.  The final preset
  takes, per (model, threads), the batch with the smallest SUM of median
  fp32 + int8pc pass times from these JSONs (one batch per
  (model, threads), as the preset requires); 32 (G0b's choice) when the
  sweep has not run.
- "final": for threads 1, 4 and 8 - fastsat sat-1l-sm, sat-3l-sm,
  sat-12l-sm and sat-3l at strides 64/128/256/512, fp32 and int8
  per-channel where the quantized model exists, at the swept batch;
  wtpsplit library default (reference line only); every --bytestudent
  fp32 and int8; latency configs at 1 thread for the headline systems.
  Text set bench12clean (the 10 + zh + ja, so the per-script breakdown
  covers CJK).  --dry-run estimates each configuration's wall time from
  G0b's measured per-config times (results/speed2/timing/*.json).
- "final-reduced": the over-8h "final" matrix reduced so it fits one
  idle window while keeping every frontier model's fastest settings
  (see SPEED_FINAL_READY.md section D for the reasoning): sat-12l-sm
  and sat-3l at strides 256/512 only at threads 1/4, the t8 line only
  for the headline systems, batch sweep defaults inherited.

--bytestudent DIR (repeatable; the configuration name is the directory
name) times an exported byte student (model.onnx + student.json from
scripts/student/export_byte_student.py) end to end through EXACTLY the
inference path of final_eval's bytestudent: system: the same class
(byte_student.OnnxByteStudent over students.StudentS3's
predict_proba/boundary_offsets), the same construction (student.json's
arch -> build_model(seed=0) for the window plan only -> MicroSplit with
student.json's threshold), the same pre/post-processing, plus
model.int8.onnx when present.  --check-bytestudent-parity proves the
offsets equal final_eval's bytestudent: output on a few slices.

--routed DIR (repeatable; the configuration name is the directory name,
or its parent's name for build_routed.sh's NAME/routed layout)
times a ROUTED system (D45, microsplit.routed.RoutedSegmenter:
routed.json + two byte-student model subdirectories) END TO END with
the router inside the timed span.  Each model runs through EXACTLY the
--bytestudent path (_load_bytestudent over the subdir's student.json),
so the timed offsets equal final_eval's bytestudent: output of the
chosen model; the timing JSON records which model each slice routed
to, both models' sizes and thresholds and (like every config) the
worker's peak RSS.  Both models load before the warm-up (load_s covers
the two loads); only one runs per text.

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
    # Q30, the paper's speed table (SPEED_FINAL_READY.md section D):
    nice -n 10 .venv/bin/python scripts/speed2/run_timing.py \
        --preset final-batchsweep --threads 1 4 --reps 2
    nice -n 10 .venv/bin/python scripts/speed2/run_timing.py \
        --preset final-reduced --bytestudent <export_dir>   # or "final"
    # parity evidence (no timing; busy machine safe):
    .venv/bin/python scripts/speed2/run_timing.py \
        --check-bytestudent-parity --bytestudent <export_dir> --threads 2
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
# G0b's record; the anchors of the duration estimates always come from it
G0B_TIMING_DIR = c2.OUT / "timing"
# the final presets (and their batch sweep) write here, so a config id
# shared with G0b (e.g. fastsat__sat-3l-sm__s256b32fp32__t1, timed on
# bench10clean) is never taken as done for a bench12clean run - lead fix
FINAL_TIMING_DIR = c2.OUT / "timing_final"
ACTIVITY = c2.OUT / "activity.jsonl"
LOAD_GATE = 1.5
SUSPEND_GAP_S = 2.0
# D31 (9 Dec): steady-state timing.  The laptop's package runs at up to
# PL2 (60 W) until a 56 s moving average reaches PL1 (15 W), so a short
# measurement after idle gets a turbo burst that a long one does not (seen:
# sat-3l-sm int8pc b8 at 4 threads, 17,080 chars/s after a cool-down vs
# 15,153 on the same slices after a long run).  Every throughput
# configuration therefore runs continuously for PREHEAT_S (about 3 time
# windows) before its first measured repetition, and each repetition
# repeats whole passes until at least MIN_REP_S have elapsed, so fast and
# slow systems are measured in the same sustained power state.  Latency
# configurations are unchanged.
PREHEAT_S = 180.0
MIN_REP_S = 30.0
LATENCY_KEYS = ("prefix100", "prefix1000")

# CPU power state. The owner may cap codeserver's CPU at night (quiet
# hours: turbo off, frequency ceiling below 100%, EPP
# "power"); no timing taken then is valid. Same rule as
# ~/sat-cascade-staging/quiet.sh status, plus EPP "power". Read-only: this
# script never changes power settings. Checked before the run, before the
# warm-up, before every repetition and after the last one; a capped worker
# writes nothing (the configuration stays pending) and exits CAPPED_EXIT,
# which stops the orchestrator.
PSTATE_DIR = Path("/sys/devices/system/cpu/intel_pstate")
EPP_FILE = Path(
    "/sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference")
# The owner's cap may also lower the sustained package power limit (PL1,
# RAPL constraint 0; quiet.sh "on ... PL1_WATTS", seen at 4 W on 9 Dec).
# Normal values are the ones quiet.sh saves and restores on this machine
# (quiet.state / its "off" defaults): 15 W on intel-rapl-mmio, 200 W on
# intel-rapl. A readable limit below its normal value is a cap; an
# unreadable one (other machines) is recorded as None and not judged.
RAPL_PL1_FILES = {
    "rapl_mmio_pl1_uw": Path(
        "/sys/class/powercap/intel-rapl-mmio:0/constraint_0_power_limit_uw"),
    "rapl_pl1_uw": Path(
        "/sys/class/powercap/intel-rapl:0/constraint_0_power_limit_uw"),
}
RAPL_PL1_NORMAL_UW = {"rapl_mmio_pl1_uw": 15_000_000,
                      "rapl_pl1_uw": 200_000_000}
CAPPED_EXIT = 75


class CpuCapped(RuntimeError):
    """The CPU runs below its normal performance settings."""


def cpu_power_state() -> dict:
    def rd(path: Path) -> str | None:
        try:
            return path.read_text(encoding="utf-8").strip()
        except OSError:
            return None

    nt, pct, epp = (rd(PSTATE_DIR / "no_turbo"),
                    rd(PSTATE_DIR / "max_perf_pct"), rd(EPP_FILE))
    rapl = {}
    for key, path in RAPL_PL1_FILES.items():
        v = rd(path)
        rapl[key] = int(v) if v is not None and v.isdigit() else None
    rapl_capped = any(v is not None and v < RAPL_PL1_NORMAL_UW[k]
                      for k, v in rapl.items())
    if nt is None or pct is None:      # no intel_pstate (other machines)
        return {"available": False, "capped": rapl_capped, "epp": epp,
                **rapl, "t": time.time()}
    capped = (nt == "1" or int(pct) < 100 or epp == "power"
              or rapl_capped)
    return {"available": True, "no_turbo": int(nt),
            "max_perf_pct": int(pct), "epp": epp, **rapl,
            "capped": capped, "t": time.time()}


def require_uncapped(label: str) -> dict:
    st = cpu_power_state()
    if st["capped"]:
        raise CpuCapped(
            f"CPU capped at {label}: no_turbo={st.get('no_turbo')} "
            f"max_perf_pct={st.get('max_perf_pct')} epp={st.get('epp')} "
            f"PL1_uW={st.get('rapl_mmio_pl1_uw')}/{st.get('rapl_pl1_uw')}; "
            "no timing is valid under the cap (quiet hours) - run again "
            "once quiet.sh status says NORMAL")
    return st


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


def bench12() -> list[tuple[str, str]]:
    """bench12clean = bench10clean + Chinese-GSDSimp + Japanese-GSD
    (built by scripts/speed2/build_cjk_slices.py; timing inputs only)."""
    return [(f"{tb}__clean", c2.read_slice(f"{tb}__clean"))
            for tb in c2.TREEBANKS12]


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


# "final-subword" (paper, Analysis "Why bytes"): the cost of keeping SaT's
# subword tokenizer.  The XLM-R tokenizer alone -- exactly the call and the
# token-to-character mapping StudentS1.char_probs makes before its model
# runs -- bounds every student that keeps the tokenizer from above; the
# fastest S1 student of G0b (results/speed2/timing/summary.json, int8 at
# 1 thread) shows how close a real one gets.  Same text set and protocol
# as the final presets.
SUBWORD_FINAL = ["s1_4L_d256_w128"]


def _subword_configs(stu_dir: Path, threads_list: list[int],
                     reps: int) -> list[dict]:
    out = []
    for threads in threads_list:
        out.append(dict(kind="tokenizer", threads=threads, reps=reps,
                        texts="bench12clean", onnx="none",
                        id=f"tokenizer__xlmr-offsets__t{threads}"))
        for name in SUBWORD_FINAL:
            for q, tag in ((stu_dir / f"{name}.onnx", "fp32"),
                           (stu_dir / f"{name}.int8.onnx", "int8")):
                if not q.is_file():
                    continue
                out.append(dict(
                    kind="student", student=name, onnx_file=str(q),
                    ckpt=None, threads=threads, reps=reps,
                    texts="bench12clean", onnx=tag,
                    id=f"student__{name}__{tag}__t{threads}"))
    return out


FINAL_MODELS = ["sat-1l-sm", "sat-3l-sm", "sat-12l-sm", "sat-3l"]
FINAL_STRIDES = [64, 128, 256, 512]
SWEEP_BATCHES = [4, 8, 16, 32, 64]   # D27: 4 and 8 added
DEFAULT_BATCH = 32          # G0b's choice when the sweep has not run
BENCH_CHARS = {"bench10clean": 199_448, "bench12clean": 238_643}


def _int8_onnx(model: str) -> Path:
    return c2.OUT / "int8" / f"{model}.perchannel.onnx"


def best_batch(model: str, threads: int) -> tuple[int, str]:
    """The batch for (model, threads) in the final preset: the swept batch
    with the smallest sum of median fp32 + int8pc pass times (one batch
    per (model, threads), as the preset requires); (DEFAULT_BATCH,
    'default') when the sweep has not run or is incomplete."""
    import glob
    import re

    rows = {}
    for p in glob.glob(str(TIMING_DIR / f"sweep__{model}__s256b*"
                              f"__t{threads}.json")):
        m = re.match(rf"sweep__{model}__s256b(\d+)(fp32|int8pc)"
                     rf"__t{threads}", Path(p).name)
        if not m:
            continue
        batch, tag = int(m.group(1)), m.group(2)
        d = json.loads(Path(p).read_text(encoding="utf-8"))
        rows.setdefault(batch, {})[tag] = float(d["median_perf_s"])
    if not rows:
        return DEFAULT_BATCH, "default (no sweep yet; G0b used 32)"
    # require both precisions for a fair sum when both were swept
    full = {b: sum(t.values()) for b, t in rows.items()
            if len(t) >= 2 or all(len(x) == 1 for x in rows.values())}
    if not full:
        full = {b: sum(t.values()) for b, t in rows.items()}
    b = min(full, key=full.get)
    return b, f"batch sweep ({len(rows[b])} precision(s) measured)"


def _bytestudent_configs(dirs, threads, reps, texts, latency: bool):
    """One fp32 config per exported byte student dir (and one int8 config
    when the dir holds model.int8.onnx).  The name is the directory name."""
    out = []
    for d in dirs:
        d = Path(d)
        if not (d / "model.onnx").is_file():
            raise SystemExit(f"--bytestudent {d}: no model.onnx "
                             "(export with scripts/student/"
                             "export_byte_student.py)")
        sj = json.loads((d / "student.json").read_text(encoding="utf-8"))
        for key in ("arch", "receptive_field", "threshold"):
            if key not in sj:
                raise SystemExit(f"--bytestudent {d}: student.json "
                                 f"misses {key!r}")
        name = d.name
        for fname, tag in (("model.onnx", "fp32"),
                           ("model.int8.onnx", "int8")):
            if not (d / fname).is_file():
                continue
            out.append(dict(
                kind="bytestudent", student=name, dir=str(d),
                onnx_file=str(d / fname), onnx=tag,
                threshold=float(sj["threshold"]),
                threads=threads, reps=reps, texts=texts,
                id=f"bytestudent__{name}__{tag}"
                   f"{'__latency' if latency else ''}__t{threads}"))
    return out


def _routed_configs(dirs, threads, reps, texts, latency):
    """One fp32 config per routed system dir (routed.json + two
    byte-student subdirectories; the model files routed.json names -
    a release has model.onnx only).  The name is the directory name, or
    the parent's name when the directory is called "routed" (the
    build_routed.sh layout NAME/routed), so seeds get distinct ids."""
    out = []
    for d in dirs:
        d = Path(d)
        rj = d / "routed.json"
        if not rj.is_file():
            raise SystemExit(f"--routed {d}: no routed.json (build one "
                             "with scripts/release/make_routed.py)")
        doc = json.loads(rj.read_text(encoding="utf-8"))
        router = doc.get("router") or {}
        if router.get("kind") != "punct_density":
            raise SystemExit(
                f"--routed {d}: router kind {router.get('kind')!r} != "
                "'punct_density' (the only router this harness times)")
        name = d.parent.name if d.name == "routed" else d.name
        out.append(dict(
            kind="routed", student=name, dir=str(d),
            cutoff=float(router["cutoff"]), onnx="fp32",
            threads=threads, reps=reps, texts=texts,
            id=f"routed__{name}__fp32"
               f"{'__latency' if latency else ''}__t{threads}"))
    return out


def _final_configs(preset: str, threads_list: list[int], reps: int,
                   bytestudents: list, routed: list | None = None) -> list[dict]:
    """The paper's speed table (Q30 deliverable D).

    "final": threads 1/4/8 - fastsat sat-1l-sm, sat-3l-sm, sat-12l-sm,
    sat-3l at strides 64/128/256/512, fp32 + int8 per-channel where the
    quantized model exists, at the swept batch; wtpsplit library default
    (reference line); every --bytestudent fp32 + int8; latency at 1
    thread for the headline systems.  Text set bench12clean (per-script
    throughput incl. CJK).  "final-reduced" (the over-8h proposal, see
    SPEED_FINAL_READY.md): sat-12l-sm/sat-3l at strides 256/512 only, and
    the t8 line for the headline systems only; every frontier model's
    fastest settings are kept.
    """
    out: list[dict] = []
    sat3 = "sat-3l-sm"
    reduced = preset == "final-reduced"
    for threads in threads_list:
        out.append(dict(kind="wtpsplit", model=sat3, stride=64, batch=32,
                        threads=threads, reps=reps, texts="bench12clean",
                        onnx="fp32",
                        id=f"wtpsplit__{sat3}__s64b32__t{threads}"))
        for model in FINAL_MODELS:
            batch, src = best_batch(model, threads)
            headline_model = model in ("sat-1l-sm", sat3)
            if reduced and threads not in (1, 4) and not headline_model:
                continue            # t8: headline systems only
            if reduced and threads in (1, 4) and not headline_model:
                strides = [256, 512]     # never their fastest; s256 is
            else:                        # the accuracy-reference stride
                strides = FINAL_STRIDES
            precisions = [("fp32", "fp32")]
            if _int8_onnx(model).is_file():
                precisions.append(("perchannel", "int8pc"))
            for stride in strides:
                for onnx, tag in precisions:
                    out.append(dict(
                        kind="fastsat", model=model, stride=stride,
                        batch=batch, threads=threads, reps=reps,
                        texts="bench12clean", onnx=onnx, batch_source=src,
                        id=f"fastsat__{model}__s{stride}b{batch}{tag}"
                        f"__t{threads}"))
        out += _bytestudent_configs(bytestudents, threads, reps,
                                    "bench12clean", latency=False)
        out += _routed_configs(routed or [], threads, reps,
                               "bench12clean", latency=False)
    if 1 in threads_list:
        for model, tag in ((sat3, "fp32"), (sat3, "int8pc"),
                           ("sat-12l-sm", "fp32"), ("sat-12l-sm",
                                                    "int8pc")):
            if tag == "int8pc" and not _int8_onnx(model).is_file():
                continue
            onnx = "fp32" if tag == "fp32" else "perchannel"
            out.append(dict(kind="fastsat", model=model, stride=256,
                            batch=32, threads=1, reps=30,
                            texts="latency", onnx=onnx,
                            batch_source="latency protocol (fixed b32)",
                            id=f"fastsat__{model}__s256b32{tag}"
                            f"__latency__t1"))
        out += _bytestudent_configs(bytestudents, 1, 30, "latency",
                                    latency=True)
        out += _routed_configs(routed or [], 1, 30, "latency",
                               latency=True)
    return out


# D29 (9 Dec): the protocol cut to what the paper needs.
#   "paper-t4sweep": batch mini-sweep at 4 threads for the speed reference
#       (fastsat sat-3l-sm s256 int8pc, batches 8/16/32/64, bench10clean,
#       sweep__ ids so best_batch() picks it up).
#   "paper": the claim pair at 1 and 4 threads (sat-3l-sm s256 fp32 and
#       int8pc at the swept batch), the Pareto figure's 1-thread points
#       (sat-1l-sm and sat-3l s256 int8pc), the wtpsplit library default
#       as a 1-thread speed line, latency at 1 thread for sat-3l-sm int8pc,
#       D25's subword cost at 1 thread (tokenizer, s1_4L_d256_w128 int8),
#       plus every --bytestudent (fp32 + int8 at 1 and 4 threads, latency
#       at 1 thread).  Without --bytestudent it is the SaT side only.
# D31 sweep of the speed reference (sat-3l-sm int8pc), steady state.  The
# pre-D31 sweep had the best batch at the grid's lower edge (b4 at 1
# thread, b8 at 4 threads; b16 and up slower), so each grid brackets the
# old best from both sides.
TOOLS_ONLY: list = []          # --tool filter of the tools preset
PAPER_T4_BATCHES = [2, 4, 8, 16]
PAPER_T1_BATCHES = [1, 2, 4, 8]


def best_batch_prec(model: str, threads: int, tag: str) -> tuple[int, str]:
    """D29/D31: the batch for ONE precision: the swept batch with the
    smallest median pass time for (model, threads, tag), looked up in this
    run's timing directory first and then in the pre-D31 sweep
    (timing_final; batch rankings at a fixed thread count, not absolute
    speeds); if that precision was swept in neither, the other
    precision's best by the same order; else 32."""
    import glob
    import re

    def best(t):
        for d in dict.fromkeys([TIMING_DIR, FINAL_TIMING_DIR]):
            r = best_in(d, t)
            if r[0] is not None:
                return r[0], r[1], d
        return None, 0, None

    def best_in(d, t):
        rows = {}
        for p in glob.glob(str(d / f"sweep__{model}__s256b*{t}"
                                  f"__t{threads}.json")):
            m = re.match(rf"sweep__{model}__s256b(\d+){t}__t{threads}\.json$",
                         Path(p).name)
            if m:
                d = json.loads(Path(p).read_text(encoding="utf-8"))
                rows[int(m.group(1))] = float(d["median_perf_s"])
        return (min(rows, key=rows.get), len(rows)) if rows else (None, 0)

    b, n, d = best(tag)
    if b is not None:
        return b, f"batch sweep, {tag} ({n} batches, {d.name})"
    other = "fp32" if tag == "int8pc" else "int8pc"
    b, n, d = best(other)
    if b is not None:
        return b, (f"batch sweep, {other} ({n} batches, {d.name}; "
                   f"{tag} not swept)")
    return DEFAULT_BATCH, "default (no sweep)"


# The common tools (the Pareto figure's tool points),
# in their evaluated configurations (results/final/*/tool:*). Timed at 1
# thread on the bench12clean slices of the languages each tool supports
# (its coverage file; none = all twelve); the time is the adapter call
# alone, measured inside the tool's worker (tool_worker.py `adapter_s`),
# so pipe and JSON costs are not charged to the tool.
TOOL_TIMING = [("blingfire", "default"), ("punkt", "pretrained"),
               ("syntok", "default"), ("segtok", "default"),
               ("razdel", "default"), ("anyseg", "default"),
               ("nnsplit", "default"), ("spacy", "sentencizer"),
               ("spacy", "xx_sent_ud"), ("spacy", "senter"),
               ("pysbd", "default"), ("udpipe", "tokenize"),
               ("stanza", "tokenize"), ("ersatz", "default")]


def tool_bench_langs(name: str, variant: str) -> list[str]:
    """bench12 languages the tool supports, from its coverage file
    (results/final/<split>/tool_<name>_<variant>_<version>.coverage.json,
    dev first, else test: a tool evaluated on test only, such as spaCy's
    senter, has no dev coverage file); no coverage file on either split
    -> all twelve (language-agnostic tools)."""
    import glob
    bench = list(c2.LANGS.values())
    files = []
    for split in ("dev", "test"):
        files = sorted(glob.glob(str(c2.ROOT / "results" / "final" / split /
                                     f"tool_{name}_{variant}_*.coverage.json")))
        if files:
            break
    if not files:
        return bench
    sup = set(json.loads(Path(files[-1]).read_text(encoding="utf-8"))
              ["supported"])
    return [lang for lang in bench if lang in sup]


def _tool_configs(reps: int, only: list | None = None) -> list[dict]:
    out = []
    for name, variant in TOOL_TIMING:
        if only and f"{name}:{variant}" not in only:
            continue
        langs = tool_bench_langs(name, variant)
        if not langs:
            continue
        out.append(dict(kind="tool", adapter=name, variant=variant,
                        langs=langs, threads=1, reps=reps,
                        texts="bench12clean",
                        id=f"tool__{name}__{variant}__t1"))
    return out


# D39: the other two frontier models at 4 threads (D29 had them at 1
# thread only): a batch mini-sweep, then the best batch on bench12clean.
FRONTIER_T4_MODELS = ("sat-1l-sm", "sat-3l")
FRONTIER_T4_BATCHES = [2, 4, 8, 16]
FRONTIER_T4_EDGE_BATCHES = [1]
# D39 extension at one thread (10 Dec): the pre-D31 1-thread sweeps put
# sat-1l-sm's optimum at batch 4 and sat-3l's at batch 16, both the
# smallest batch of their grids. This sweep reruns them in this protocol
# from batch 1 up to and including the old optimum (batch rankings are
# compared within one directory only).
FRONTIER_T1_SWEEP = {"sat-1l-sm": [1, 2, 4, 8], "sat-3l": [1, 2, 4, 8, 16]}


def _paper_configs(preset: str, reps: int, bytestudents: list,
                   routed: list | None = None) -> list[dict]:
    out: list[dict] = []
    sat3 = "sat-3l-sm"
    if preset in ("frontier-t4sweep", "frontier-t4sweep-edge"):
        # -edge (D39: "an edge optimum extends the sweep"): batch 1, after
        # both models' 4-thread optimum fell on batch 2 (10 Dec)
        batches = (FRONTIER_T4_EDGE_BATCHES if preset.endswith("-edge")
                   else FRONTIER_T4_BATCHES)
        for model in FRONTIER_T4_MODELS:
            for batch in batches:
                out.append(dict(kind="fastsat", model=model, stride=256,
                                batch=batch, threads=4, reps=reps,
                                texts="bench10clean", onnx="perchannel",
                                id=f"sweep__{model}__s256b{batch}int8pc__t4"))
        return out
    if preset == "frontier-t1sweep":
        for model, batches in FRONTIER_T1_SWEEP.items():
            for batch in batches:
                out.append(dict(kind="fastsat", model=model, stride=256,
                                batch=batch, threads=1, reps=reps,
                                texts="bench10clean", onnx="perchannel",
                                id=f"sweep__{model}__s256b{batch}int8pc__t1"))
        return out
    if preset == "frontier-t1":
        for model in FRONTIER_T1_SWEEP:
            batch, src = best_batch_prec(model, 1, "int8pc")
            out.append(dict(kind="fastsat", model=model, stride=256,
                            batch=batch, threads=1, reps=reps,
                            texts="bench12clean", onnx="perchannel",
                            batch_source=src,
                            id=f"fastsat__{model}__s256b{batch}int8pc__t1"))
        return out
    if preset == "frontier-t4":
        for model in FRONTIER_T4_MODELS:
            batch, src = best_batch_prec(model, 4, "int8pc")
            out.append(dict(kind="fastsat", model=model, stride=256,
                            batch=batch, threads=4, reps=reps,
                            texts="bench12clean", onnx="perchannel",
                            batch_source=src,
                            id=f"fastsat__{model}__s256b{batch}int8pc__t4"))
        return out
    if preset == "paper-t4sweep":
        for threads, batches in ((4, PAPER_T4_BATCHES),
                                 (1, PAPER_T1_BATCHES)):
            for batch in batches:
                out.append(dict(kind="fastsat", model=sat3, stride=256,
                                batch=batch, threads=threads, reps=reps,
                                texts="bench10clean", onnx="perchannel",
                                id=f"sweep__{sat3}__s256b{batch}int8pc"
                                   f"__t{threads}"))
        return out
    if not bytestudents and not routed:
        out.append(dict(kind="wtpsplit", model=sat3, stride=64, batch=32,
                        threads=1, reps=reps, texts="bench12clean",
                        onnx="fp32", id=f"wtpsplit__{sat3}__s64b32__t1"))
        for threads in (1, 4):
            for onnx, tag in (("fp32", "fp32"), ("perchannel", "int8pc")):
                batch, src = best_batch_prec(sat3, threads, tag)
                out.append(dict(kind="fastsat", model=sat3, stride=256,
                                batch=batch, threads=threads, reps=reps,
                                texts="bench12clean", onnx=onnx,
                                batch_source=src,
                                id=f"fastsat__{sat3}__s256b{batch}{tag}"
                                   f"__t{threads}"))
        for model in ("sat-1l-sm", "sat-3l"):
            batch, src = best_batch_prec(model, 1, "int8pc")
            out.append(dict(kind="fastsat", model=model, stride=256,
                            batch=batch, threads=1, reps=reps,
                            texts="bench12clean", onnx="perchannel",
                            batch_source=src,
                            id=f"fastsat__{model}__s256b{batch}int8pc__t1"))
        out.append(dict(kind="fastsat", model=sat3, stride=256, batch=32,
                        threads=1, reps=30, texts="latency",
                        onnx="perchannel",
                        batch_source="latency protocol (fixed b32)",
                        id=f"fastsat__{sat3}__s256b32int8pc__latency__t1"))
        stu_dir = c2.OUT / "students"
        out += [c for c in _subword_configs(stu_dir, [1], reps)
                if c["onnx"] in ("none", "int8")]
        return out
    for threads in (1, 4):
        out += _bytestudent_configs(bytestudents, threads, reps,
                                    "bench12clean", latency=False)
        out += _routed_configs(routed or [], threads, reps,
                               "bench12clean", latency=False)
    out += _bytestudent_configs(bytestudents, 1, 30, "latency", latency=True)
    out += _routed_configs(routed or [], 1, 30, "latency", latency=True)
    return out


def configs(preset: str, threads_list: list[int], reps: int,
            bytestudents: list | None = None,
            routed: list | None = None) -> list[dict]:
    out: list[dict] = []
    sat3 = "sat-3l-sm"
    stu_dir = c2.OUT / "students"
    ckpt = c2.ROOT / "results" / "runs" / "pilot-aug" / "best.pt"
    bytestudents = bytestudents or []
    if preset in ("paper", "paper-t4sweep", "frontier-t4sweep",
                  "frontier-t4sweep-edge", "frontier-t4",
                  "frontier-t1sweep", "frontier-t1"):
        return _paper_configs(preset, reps, bytestudents, routed)
    if preset == "tools":
        return _tool_configs(reps, TOOLS_ONLY)
    if preset in ("final", "final-reduced"):
        return _final_configs(preset, threads_list, reps, bytestudents,
                              routed)
    if preset == "final-subword":
        return _subword_configs(stu_dir, threads_list, reps)
    if preset == "final-batchsweep":
        for threads in threads_list:
            for model in FINAL_MODELS:
                precisions = [("fp32", "fp32")]
                if _int8_onnx(model).is_file():
                    precisions.append(("perchannel", "int8pc"))
                for batch in SWEEP_BATCHES:
                    for onnx, tag in precisions:
                        out.append(dict(
                            kind="fastsat", model=model, stride=256,
                            batch=batch, threads=threads, reps=reps,
                            texts="bench10clean", onnx=onnx,
                            id=f"sweep__{model}__s256b{batch}{tag}"
                            f"__t{threads}"))
        return out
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
        # --- byte students (Q30 deliverable A) ------------------------------
        out += _bytestudent_configs(bytestudents, threads, reps,
                                    "bench10clean", latency=False)
        # --- routed systems (D45: two byte students + the router) ---------
        out += _routed_configs(routed or [], threads, reps,
                               "bench10clean", latency=False)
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
            out += _bytestudent_configs(bytestudents, 1, 30, "latency",
                                        latency=True)
            out += _routed_configs(routed or [], 1, 30, "latency",
                                   latency=True)
    return out


# ---------------------------------------------------------------------------
# worker: one configuration, one process
# ---------------------------------------------------------------------------
def _text_set(kind: str) -> list[tuple[str, str]]:
    if kind == "bench12clean":
        return bench12()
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

    if kind == "tokenizer":
        import numpy as np

        from microsplit.fastinfer import get_tokenizer

        tok = get_tokenizer()
        info = {"type": "XLM-R tokenizer + offset mapping only (the "
                        "first step of StudentS1.char_probs; no model)",
                "tokenizer": type(tok).__name__,
                "tokenizers_parallelism":
                    os.environ.get("TOKENIZERS_PARALLELISM"),
                "load_s": time.perf_counter() - t0}

        def one_pass(slices):
            per = []
            for key, text in slices:
                t1 = time.perf_counter()
                # identical call and array handling to StudentS1.char_probs
                enc = tok([text], return_offsets_mapping=True,
                          add_special_tokens=False, padding=True,
                          verbose=False)
                ids = np.asarray(enc["input_ids"], dtype=np.int64)
                offs = np.asarray(enc["offset_mapping"], dtype=np.int64)
                offs = offs.reshape(1, -1, 2)
                valid = offs[:, :, 1] > offs[:, :, 0]
                flat_pos = np.flatnonzero(valid.ravel())
                _ = ids.ravel()[flat_pos], offs[:, :, 1].ravel()[flat_pos]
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

    if kind == "bytestudent":
        # EXACTLY the inference path of final_eval's bytestudent: system:
        # byte_student.OnnxByteStudent (which inherits StudentS3's
        # predict_proba / boundary_offsets), constructed the same way from
        # student.json (arch -> build_model(seed=0), whose weights are
        # never run - only the receptive field drives the window plan ->
        # MicroSplit with student.json's threshold).  Mirrors
        # final_eval.system_boundary_segmenter's bytestudent branch;
        # --check-bytestudent-parity proves the offsets identical.
        stu = _load_bytestudent(cfg["dir"], cfg["onnx_file"], threads)
        info = {"type": "bytestudent (final_eval bytestudent: path)",
                "student": cfg["student"], "onnx": cfg["onnx_file"],
                "threshold": cfg["threshold"],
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

    if kind == "routed":
        # D45: the routed system end to end, the router INSIDE the timed
        # span.  Each model runs through EXACTLY the --bytestudent path
        # (_load_bytestudent over the subdir's student.json = final_
        # eval's bytestudent: path), so the timed offsets equal the
        # chosen model's bytestudent offsets.  Both models load here
        # (load_s covers the two loads); only one runs per text.
        # model_info records which model each slice routed to (the last
        # pass's choices), both models' files, sizes and thresholds;
        # peak RSS is recorded like every config (run_worker).
        from microsplit.routed import route_text

        d = Path(cfg["dir"])
        doc = json.loads((d / "routed.json").read_text(encoding="utf-8"))
        cutoff = float(doc["router"]["cutoff"])
        upper_min = doc["router"].get("upper_min")
        models = {}
        for mname, m in doc["models"].items():
            sub = d / str(m["dir"])
            models[mname] = _load_bytestudent(sub, sub / "model.onnx",
                                              threads)
        chosen: dict = {}

        info = {
            "type": "routed (punct_density router + the final_eval "
                    "bytestudent: path per model)",
            "student": cfg["student"],
            "dir": str(d),
            "router": doc["router"],
            "cutoff": cutoff,
            "models": {n: {
                "dir": str(m["dir"]),
                "onnx": str(d / str(m["dir"]) / "model.onnx"),
                "onnx_size_mb":
                    (d / str(m["dir"]) / "model.onnx").stat().st_size
                    / 1e6,
                "threshold": float(m["threshold"])}
                for n, m in doc["models"].items()},
            "per_slice_model": chosen,     # filled by each pass
            "load_s": time.perf_counter() - t0,
        }

        def one_pass(slices):
            per = []
            for key, text in slices:
                t1 = time.perf_counter()
                name = route_text(text, cutoff, upper_min)
                chosen[key] = name
                models[name].boundary_offsets(text)
                per.append((key, len(text), time.perf_counter() - t1))
            return per
        return info, one_pass

    if kind == "tool":
        # one worker per supported language, in the tool's own environment
        # (final_eval.ToolSegmenter, the evaluation path); the timed span is
        # the adapter call inside the worker (`adapter_s`)
        from microsplit.final_eval import ToolSegmenter

        workers = {lang: ToolSegmenter(cfg["adapter"], cfg["variant"], lang,
                                       threads)
                   for lang in cfg["langs"]}
        any_w = next(iter(workers.values()))
        info = {"type": "tool (final_eval ToolSegmenter worker; adapter "
                        "call timed inside the worker)",
                "adapter": cfg["adapter"], "variant": cfg["variant"],
                "versions": any_w.versions, "langs": cfg["langs"],
                "worker_pids": {k: w.pid for k, w in workers.items()},
                "load_s": time.perf_counter() - t0,
                "note": "peak_rss_kb is the timing process, not the "
                        "tool workers"}

        def timed(w, text):
            w.proc.stdin.write(json.dumps({"text": text}) + "\n")
            w.proc.stdin.flush()
            resp = json.loads(w._readline())
            if "error" in resp or "adapter_s" not in resp:
                raise RuntimeError(f"tool worker: {str(resp)[:400]}")
            return float(resp["adapter_s"])

        def one_pass(slices):
            per = []
            for key, text in slices:
                w = workers.get(c2.LANGS[key.split("__")[0]])
                if w is not None:
                    per.append((key, len(text), timed(w, text)))
            return per
        info["_workers"] = workers          # kept alive; dropped below
        return info, one_pass

    raise SystemExit(f"unknown kind {kind}")


# ---------------------------------------------------------------------------
# byte students: the final_eval bytestudent: inference path (Q30 deliverable A)
# ---------------------------------------------------------------------------
def _load_bytestudent(student_dir, onnx_file, threads: int):
    """OnnxByteStudent built EXACTLY like final_eval's bytestudent: system.

    Mirrors final_eval.system_boundary_segmenter's bytestudent branch
    (read-only there): student.json's arch -> ByteStudentConfig ->
    build_model(seed=0) - structural only, its random weights are never
    run; the receptive field is checked against student.json's
    declaration; MicroSplit gets student.json's threshold; all inference
    runs through byte_student.OnnxByteStudent over the given ONNX file.
    """
    from microsplit.byte_student import (ByteStudentConfig,
                                         OnnxByteStudent, build_model)
    from microsplit.model import MicroSplit

    d = Path(student_dir)
    sj = json.loads((d / "student.json").read_text(encoding="utf-8"))
    arch = dict(sj["arch"])
    cfg = ByteStudentConfig.from_dict({
        **arch, "name": str(sj.get("name", "bytestudent")),
        "variant": str(sj.get("variant", "res")),
        "threshold": float(sj["threshold"])})
    model = build_model(cfg, seed=0)
    declared = int(sj["receptive_field"])
    actual = int(model.receptive_field())
    if actual != declared:
        raise ValueError(
            f"{d}/student.json declares receptive field {declared} but "
            f"arch {arch} rebuilds to {actual}; refusing to run")
    ms = MicroSplit(model, threshold=float(cfg.threshold))
    return OnnxByteStudent(ms, Path(onnx_file), threads=threads)


def check_bytestudent_parity(dirs, threads: int,
                             slices: list[tuple[str, str]] | None = None,
                             out_json: Path | None = None) -> dict:
    """Q30 deliverable A: the offsets the harness times (boundary_offsets
    of _load_bytestudent) equal the offsets final_eval's bytestudent:
    system produces, on a few slices - exact equality.

    final_eval's segmenter returns OFFICIAL label positions
    (offsets_to_label_positions of the same underlying offsets), so the
    harness's raw offsets are converted with the same function and
    compared for exact equality; the conversion is injective for the
    canonical offsets offsets_from_probs produces (position after the
    last non-whitespace character), which the per-slice injectivity count
    asserts.  Slices are timing inputs: no gold labels are read and no
    accuracy is computed (the parity of two systems' outputs is not an
    evaluation).
    """
    c2.ensure_src()
    from microsplit.final_eval import (offsets_to_label_positions,
                                       parse_system,
                                       system_boundary_segmenter)

    if slices is None:
        slices = [(k, c2.read_slice(k)) for k in
                  ("English-EWT__clean", "Russian-SynTagRus__clean",
                   "Korean-Kaist__clean", "Chinese-GSDSimp__clean")]
    doc = {"threads": threads,
           "note": ("offsets timed by run_timing --bytestudent vs "
                    "final_eval bytestudent: output, exact equality; "
                    "timing slices, not accuracy evaluations"),
           "students": {}}
    for d in dirs:
        d = Path(d)
        spec = parse_system(f"bytestudent:{d}")
        seg = system_boundary_segmenter(spec, threads)
        stu = _load_bytestudent(d, d / "model.onnx", threads)
        rows = []
        for key, text in slices:
            raw = stu.boundary_offsets(text)
            via_harness = offsets_to_label_positions(text, raw)
            via_finaleval = seg(text)
            injective = len({tuple(offsets_to_label_positions(text, {o}))
                             for o in raw}) == len(raw)
            equal = list(sorted(via_harness)) == list(sorted(via_finaleval))
            rows.append({"slice": key, "chars": len(text),
                         "harness_raw_offsets": len(raw),
                         "harness_label_positions": len(via_harness),
                         "final_eval_positions": len(via_finaleval),
                         "offsets_equal": bool(equal),
                         "raw_to_positions_injective": bool(injective)})
            print(f"  {d.name} {key}: harness {len(via_harness)} vs "
                  f"final_eval {len(via_finaleval)} positions, equal="
                  f"{equal}", flush=True)
        ok = all(r["offsets_equal"] and r["raw_to_positions_injective"]
                 for r in rows)
        doc["students"][d.name] = {"dir": str(d),
                                   "threshold": float(spec.threshold),
                                   "all_slices_equal": bool(ok),
                                   "slices": rows}
        print(f"{d.name}: parity {'PASS' if ok else 'FAIL'} over "
              f"{len(rows)} slices", flush=True)
    if out_json is not None:
        c2.dump_json(out_json, doc)
    return doc


# ---------------------------------------------------------------------------
# duration estimates from G0b's measured per-config times (Q30 deliverable D)
# ---------------------------------------------------------------------------
# Anchor pass seconds on bench10clean (199,448 chars) read from G0b's
# results/speed2/timing/*.json; ratios: stride ratios measured per model on
# the previous laptop (results/speed/time, wtpsplit ONNX backend, used only
# as cps RATIOS stride/256); model cps ratios: sat-1l-sm = sat-3l-sm x2.87
# (old study), sat-12l-sm = sat-3l-sm x0.243 (G0b teacher t1/t4), sat-3l ~=
# sat-12l-sm (equal MACs/char: 3x768^2 vs 12x384^2, bigger embedding);
# int8pc ~ int8pt (G0b timed pertensor only); t8 = t4 cps x1.12 (the old
# study's t12/t4 saturation ratio); +30s process overhead, +load_s per
# config.  Extrapolations with roughly +/-30% uncertainty - enough to
# decide whether the matrix fits one idle window, never a result.
def _anchors() -> dict:
    def med(tid):
        p = G0B_TIMING_DIR / f"{tid}.json"
        if not p.is_file():
            return None
        d = json.loads(p.read_text(encoding="utf-8"))
        return {"pass_s": float(d["median_perf_s"]),
                "load_s": float(d["model_info"]["load_s"])}

    a = {}
    for t in (1, 4):
        a[("fastsat", "sat-3l-sm", "fp32", t)] = med(
            f"fastsat__sat-3l-sm__s256b32fp32__t{t}")
        a[("fastsat", "sat-3l-sm", "int8", t)] = med(
            f"fastsat__sat-3l-sm__s256b32int8__t{t}")
        a[("teacher12", "sat-12l-sm", "fp32", t)] = med(
            f"teacher__sat-12l-sm__s256b64__t{t}")
        a[("bytestudent", "fp32", t)] = med(
            f"student__s3_bytefc_pilot__fp32__t{t}")
        a[("bytestudent", "int8", t)] = med(
            f"student__s3_bytefc_pilot__int8__t{t}")
        a[("wtpsplit", t)] = med(f"wtpsplit__sat-3l-sm__s64b32__t{t}")
    return {k: v for k, v in a.items() if v}


STRIDE_RATIO = {   # cps(stride)/cps(256), per model (results/speed/time)
    "sat-1l-sm": {64: 0.269, 128: 0.510, 256: 1.0, 512: 1.919},
    "sat-3l-sm": {64: 0.258, 128: 0.530, 256: 1.0, 512: 1.907},
}
MODEL_CPS_RATIO = {"sat-1l-sm": 2.87, "sat-3l-sm": 1.0,
                   "sat-12l-sm": 0.243, "sat-3l": 0.243}
PROCESS_OVERHEAD_S = 30.0


def estimate_seconds(cfg: dict, anchors: dict | None = None) -> float:
    """Rough wall-seconds for one configuration (see the block comment)."""
    anchors = anchors or _anchors()
    threads = int(cfg["threads"])
    reps = int(cfg["reps"])
    chars = BENCH_CHARS.get(cfg["texts"], 199_448)
    if cfg["texts"] == "latency":
        return (60.0 if cfg["kind"] not in ("bytestudent", "routed")
                else 20.0)
    if cfg["kind"] == "wtpsplit":
        a = anchors.get(("wtpsplit", 1 if threads == 1 else 4))
        if not a:
            return 900.0
        pass_s = a["pass_s"] / 1.12 if threads >= 8 else a["pass_s"]
        return a["load_s"] + (reps + 1) * pass_s * chars / 199_448 \
            + PROCESS_OVERHEAD_S
    if cfg["kind"] == "bytestudent":
        a = anchors.get(("bytestudent", cfg["onnx"],
                         1 if threads == 1 else 4))
        if not a:
            return 120.0
        pass_s = a["pass_s"] / 1.12 if threads >= 8 else a["pass_s"]
        return a["load_s"] + (reps + 1) * pass_s * chars / 199_448 \
            + PROCESS_OVERHEAD_S
    if cfg["kind"] == "routed":
        # two byte-student loads (both models load; only one runs per
        # text), one byte student's pass cost + the O(n) router
        a = anchors.get(("bytestudent", "fp32", 1 if threads == 1 else 4))
        if not a:
            return 120.0
        pass_s = a["pass_s"] / 1.12 if threads >= 8 else a["pass_s"]
        return 2 * a["load_s"] + (reps + 1) * pass_s * chars / 199_448 \
            + PROCESS_OVERHEAD_S
    if cfg["kind"] == "fastsat":
        model = cfg["model"]
        prec = "int8" if cfg["onnx"] != "fp32" else "fp32"
        base = anchors.get(("fastsat", "sat-3l-sm", prec,
                            1 if threads == 1 else 4))
        own_anchor = False
        if model == "sat-12l-sm":
            # teacher mode's one-call batched pass measures sat-12l-sm's
            # own throughput - do NOT apply the model ratio again
            base = anchors.get(("teacher12", "sat-12l-sm", "fp32",
                                1 if threads == 1 else 4))
            own_anchor = True
            if prec == "int8":       # assume the int8 speedup carries over
                fs = anchors.get(("fastsat", "sat-3l-sm", "fp32",
                                  1 if threads == 1 else 4))
                fi = anchors.get(("fastsat", "sat-3l-sm", "int8",
                                  1 if threads == 1 else 4))
                if fs and fi:
                    base = {"pass_s": base["pass_s"] * fi["pass_s"]
                            / fs["pass_s"],
                            "load_s": base["load_s"]}
        if not base:
            return 900.0
        cps = 199_448 / base["pass_s"]
        if not own_anchor:
            cps *= MODEL_CPS_RATIO.get(model, 1.0)
        cps *= STRIDE_RATIO.get(model, STRIDE_RATIO["sat-3l-sm"])[
            int(cfg["stride"])]
        if threads >= 8:
            cps *= 1.12
        return base["load_s"] + (reps + 1) * chars / cps \
            + PROCESS_OVERHEAD_S
    return 900.0


def _ort_version() -> str:
    try:
        import onnxruntime

        return onnxruntime.__version__
    except Exception:  # noqa: BLE001
        return "unknown"


def run_worker(cfg_path: Path, args) -> None:
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    c2.set_thread_env(cfg["threads"])           # BEFORE heavy imports
    import numpy as np  # noqa: F401

    slices = _text_set(cfg["texts"])
    n_chars = sum(len(t) for _k, t in slices)
    threads = int(cfg["threads"])
    reps = int(cfg["reps"])
    model_info, one_pass = _build_engine(cfg, threads)
    is_tool = cfg["kind"] == "tool"
    if is_tool:
        # only the slices of the tool's languages; its time is the sum of
        # the adapter calls (worker-side), not the wall time of the pass
        keep = set(cfg["langs"])
        slices = [(k, x) for k, x in slices
                  if c2.LANGS[k.split("__")[0]] in keep]
        n_chars = sum(len(x) for _k, x in slices)
        workers_alive = model_info.pop("_workers")  # noqa: F841

    # ---- warm-up + repetitions with the idle gate -------------------------
    power = [require_uncapped(f"{cfg['id']} warmup")]
    gates = []
    gates.append(gate(f"{cfg['id']} warmup", args.max_wait))
    steady = cfg["texts"] != "latency"          # D31
    tw0, tp0 = time.time(), time.perf_counter()
    one_pass(slices)
    warm_s = time.perf_counter() - tp0
    preheat_passes = 1
    while steady and time.perf_counter() - tp0 < PREHEAT_S:
        one_pass(slices)
        preheat_passes += 1
    preheat_s = time.perf_counter() - tp0
    append_activity(tw0, time.time(), threads)
    passes_per_rep: list[int] = []

    per_rep_perf: list[float] = []
    per_slice_perf: list[list[tuple[str, int, float]]] = []
    suspends = []
    for r in range(reps):
        redone = 0
        while True:
            gates.append(gate(f"{cfg['id']} rep{r + 1}", args.max_wait))
            power.append(require_uncapped(f"{cfg['id']} rep{r + 1}"))
            tw0, tp0 = time.time(), time.perf_counter()
            per = one_pass(slices)
            n_pass = 1
            while steady and time.perf_counter() - tp0 < MIN_REP_S:
                more = one_pass(slices)
                per = [(k, n, t0 + t1) for (k, n, t0), (_k, _n, t1)
                       in zip(per, more)]
                n_pass += 1
            total = time.perf_counter() - tp0
            tw1 = time.time()
            append_activity(tw0, tw1, threads)
            gap = tw1 - tw0 - total
            perf = total / n_pass                   # seconds per pass
            per = [(k, n, s / n_pass) for k, n, s in per]
            if is_tool:
                perf = sum(s for _k, _n, s in per)
            if gap > SUSPEND_GAP_S and redone < 3:
                suspends.append({"rep": r + 1, "gap_s": gap})
                redone += 1
                continue
            break
        per_rep_perf.append(perf)
        per_slice_perf.append(per)
        passes_per_rep.append(n_pass)
    power.append(require_uncapped(f"{cfg['id']} end"))
    med = sorted(per_rep_perf)[len(per_rep_perf) // 2]

    # ---- per-slice medians + per-script aggregation -----------------------
    keys = [k for k, _n, _t in per_slice_perf[0]]
    chars = {k: n for k, n, _t in per_slice_perf[0]}
    slice_med = {}
    for i, key in enumerate(keys):
        ts = sorted(row[i][2] for row in per_slice_perf)
        slice_med[key] = ts[len(ts) // 2]
    per_script = {}
    if cfg["texts"] in ("bench10clean", "bench12clean"):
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
        "onnxruntime_version": _ort_version(),
        "model_info": model_info,
        "chars": n_chars,
        "warmup_perf_s": warm_s,
        "protocol": ("D31 steady-state" if steady else "latency"),
        "preheat_s": preheat_s,
        "preheat_passes": preheat_passes,
        "passes_per_rep": passes_per_rep,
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
        # first and last power-state check (all checks passed uncapped)
        "cpu_power": [power[0], power[-1]],
        "gates": [{"label": g["label"], "waited_s": g["waited_s"],
                   "n_polls": len(g["polls"]),
                   "last_external": (g["polls"][-1]["external"]
                                     if g["polls"] else None)}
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
    ap.add_argument("--preset", choices=["headline", "full", "final",
                                         "final-reduced",
                                         "final-batchsweep",
                                         "final-subword", "paper",
                                         "paper-t4sweep", "tools",
                                         "frontier-t4sweep",
                                         "frontier-t4sweep-edge",
                                         "frontier-t4",
                                         "frontier-t1sweep",
                                         "frontier-t1"],
                    default="headline")
    ap.add_argument("--threads", nargs="+", type=int, default=None,
                    help="thread counts (default: 1 4 8 for the final "
                         "presets, 1 4 otherwise - D2: the gate is 1 and "
                         "4 physical threads, 8 is the secondary line)")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--latency-reps", type=int, default=30)
    ap.add_argument("--max-wait", type=float, default=3600.0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--bytestudent", action="append", default=[],
                    metavar="DIR",
                    help="exported byte student dir (model.onnx + "
                         "student.json, from scripts/student/"
                         "export_byte_student.py; model.int8.onnx "
                         "optional); repeatable; the configuration name "
                         "is the directory name")
    ap.add_argument("--routed", action="append", default=[],
                    metavar="DIR",
                    help="routed system dir (routed.json + two "
                         "byte-student model subdirectories, e.g. a "
                         "make_routed.py output); repeatable; timed end "
                         "to end with the router inside the timed span, "
                         "each model through the --bytestudent path; "
                         "the configuration name is the directory name")
    ap.add_argument("--check-bytestudent-parity", action="store_true",
                    help="do not time anything: prove that the offsets "
                         "run_timing times equal final_eval's "
                         "bytestudent: output on a few slices (exact "
                         "equality), then exit; evidence JSON at "
                         "results/speed2/bytestudent_parity.json")
    ap.add_argument("--timing-dir", type=Path, default=None,
                    help="where per-config JSONs go (default: "
                         "results/speed2/timing for headline/full, "
                         "results/speed2/timing_final for the final "
                         "presets and the batch sweep)")
    ap.add_argument("--tool", action="append", default=[],
                    metavar="NAME:CONFIG",
                    help="tools preset: time only these (e.g. "
                         "punkt:pretrained); repeatable")
    ap.add_argument("--worker", type=str, default=None,
                    help=argparse.SUPPRESS)
    args = ap.parse_args()

    global TIMING_DIR, TOOLS_ONLY
    TOOLS_ONLY = list(args.tool)
    if args.timing_dir is not None:
        TIMING_DIR = args.timing_dir
    elif args.preset.startswith(("final", "paper")):
        TIMING_DIR = FINAL_TIMING_DIR

    if args.threads is None:
        args.threads = ([1, 4, 8] if args.preset in ("final", "final-reduced")
                        else [1, 4])

    if args.worker:
        try:
            run_worker(Path(args.worker), args)
        except CpuCapped as e:
            print(f"CPU CAPPED: {e}", file=sys.stderr, flush=True)
            sys.exit(CAPPED_EXIT)
        return

    if args.check_bytestudent_parity:
        if not args.bytestudent:
            raise SystemExit("--check-bytestudent-parity needs "
                             "--bytestudent DIR")
        check_bytestudent_parity(
            [Path(d) for d in args.bytestudent],
            threads=int(args.threads[0]) if args.threads else 2,
            out_json=c2.OUT / "bytestudent_parity.json")
        return

    TIMING_DIR.mkdir(parents=True, exist_ok=True)
    (TIMING_DIR / "PID").write_text(str(os.getpid()))
    try:
        run_all(args)
    finally:
        (TIMING_DIR / "PID").unlink(missing_ok=True)


def run_all(args) -> None:
    if not args.dry_run:
        try:
            st = require_uncapped("start")
        except CpuCapped as e:
            raise SystemExit(f"REFUSING to time: {e}") from None
        print(f"cpu power state: {st}", flush=True)
    cs = configs(args.preset, args.threads, args.reps,
                 bytestudents=args.bytestudent, routed=args.routed)
    for cfg in cs:
        if cfg["texts"] == "latency":
            cfg["reps"] = args.latency_reps
    done = lambda cfg: (TIMING_DIR / f"{cfg['id']}.json").is_file()  # noqa: E731
    if args.dry_run:
        anchors = _anchors()
        total = 0.0
        for cfg in cs:
            est = estimate_seconds(cfg, anchors)
            total += est if not done(cfg) else 0.0
            src = cfg.get("batch_source")
            extra = f"  [batch {cfg['batch']} {src}]" if src else ""
            print(f"{'DONE ' if done(cfg) else 'todo '} {cfg['id']}"
                  f"{extra}  ~{est:.0f}s")
        print(f"{len(cs)} configurations, "
              f"{sum(done(c) for c in cs)} already done")
        print(f"estimated wall time for the pending configurations: "
              f"{total / 3600:.1f} h (extrapolated from G0b's measured "
              f"per-config times; +/-30%)")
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
             "--worker", str(cfg_path), "--timing-dir", str(TIMING_DIR)],
            capture_output=True, text=True)
        if r.returncode == CAPPED_EXIT:
            cfg_path.unlink(missing_ok=True)
            print(f"  STOPPED: the CPU was capped during {cfg['id']} "
                  "(nothing written for it; it stays pending). "
                  f"{r.stderr[-300:]}", flush=True)
            raise SystemExit(CAPPED_EXIT)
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
    # the G0b-era presets keep writing summary.json (the committed G0b
    # record); the Q30 presets write their own summary so a sweep or
    # final run never rewrites the headline run's summary.json
    summary_name = ("summary.json"
                    if args.preset in ("headline", "full")
                    else f"summary__{args.preset}.json")
    c2.dump_json(TIMING_DIR / summary_name,
                 {"rows": rows, "failures": failures,
                  "machine": c2.machine_info()})
    print(f"wrote {TIMING_DIR / summary_name}; failures: {failures}")


if __name__ == "__main__":
    main()
