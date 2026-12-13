#!/usr/bin/env python
"""End-to-end speed harness: SaT (wtpsplit and this repository's fastsat
pipeline, fp32 and int8), the byte students, routed pairs, the subword
cost (XLM-R tokenizer and the S1 subword student) and the tool baselines.
scripts/5_evaluate/timing/run.sh runs every configuration the paper uses.

What is measured, per configuration (one OS process per configuration,
sequential, resumable: a configuration whose <timing-dir>/<id>.json exists
is skipped unless --force):

- throughput: end-to-end (string in -> sentence-end offsets out) over the
  12 clean benchmark slices (bench12clean: 10 UD treebanks + Chinese +
  Japanese, ~239k chars, results/speed/bench_texts); one warm-up pass,
  then the slices are processed continuously for PREHEAT_S before the
  first measured repetition, and every repetition repeats whole passes
  until at least MIN_REP_S have elapsed (seconds per pass = repetition
  time / passes), so fast and slow systems are measured in the same
  sustained CPU power state (a short run right after idle gets a turbo
  burst a long one does not); --reps repetitions, median + min/max;
  per-slice times of every repetition give the per-script chars/s;
- latency: single-string end-to-end on a 100-char and a 1,000-char prefix
  of English-EWT (median of --latency-reps, 1 thread, no preheat);
- model size, model load time, peak RSS (ru_maxrss of the worker).

Guards around every measurement: before the warm-up and every repetition
the worker waits until the 1-minute load average minus this harness's own
recent activity (an EMA over results/speed2/activity.jsonl) is below
LOAD_GATE, for up to --max-wait seconds; a repetition that spans a
suspend (wall-clock minus perf-counter gap) is redone (up to 3 times);
timing is refused while the CPU reports turbo off, a reduced
max_perf_pct or the "power" energy-performance preference (intel_pstate;
the RAPL package limits are recorded, not judged).

Presets:
  paper            without --bytestudent/--routed: the SaT side - wtpsplit
                   library default (sat-3l-sm, stride 64, batch 32, 1
                   thread), fastsat sat-3l-sm s256 fp32 and int8pc at 1 and
                   4 threads, sat-1l-sm and sat-3l s256 int8pc at 1 thread,
                   sat-3l-sm int8pc latency, the XLM-R tokenizer and the S1
                   subword student (int8) at 1 thread;
                   with --bytestudent/--routed: those systems at 1 and 4
                   threads (fp32, and int8 when the directory holds
                   model.int8.onnx) plus their latency at 1 thread
  paper-t4sweep    batch sweep of fastsat sat-3l-sm s256 int8pc (batches 2-16
                   at 4 threads, 1-8 at 1 thread; bench10clean, sweep__ ids)
  frontier-t1sweep / frontier-t4sweep / frontier-t4sweep-edge
                   the same for sat-1l-sm and sat-3l (1 thread: batches 1-8,
                   sat-3l up to 16; 4 threads: 2-16, edge: 1)
  frontier-t1 / frontier-t4
                   sat-1l-sm and sat-3l s256 int8pc at their best batch
  tools            the 14 tool baselines at 1 thread on the bench12clean
                   slices of the languages each tool supports (its coverage
                   file under results/final/<split>/); the time is the
                   adapter call alone, measured inside the tool's worker
A fastsat configuration's ONNX batch is the swept batch with the smallest
median pass time for (model, threads, precision) in the timing directory
(the other precision's best when that one was not swept; 32 without any
sweep), unless --batch MODEL:THREADS:PRECISION=N fixes it.

--bytestudent DIR (repeatable; the configuration name is the directory
name) times an exported byte student (model.onnx + student.json) through
exactly the inference path of final_eval's bytestudent: system.  --routed
DIR times a routed pair (routed.json + two byte-student directories) end
to end with the router inside the timed span; each model runs through the
--bytestudent path, both load before the warm-up, one runs per text, and
the record names the model each slice was routed to.  The configuration
name is the directory name, or its parent's for a directory called
"routed".

Usage (an otherwise idle machine; see scripts/5_evaluate/timing/run.sh):
    nice -n 10 .venv/bin/python scripts/5_evaluate/timing/run_timing.py \\
        --preset paper --reps 3 --timing-dir DIR [--bytestudent DIR] \\
        [--routed DIR] [--batch sat-3l-sm:1:fp32=4] [--dry-run]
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
LOAD_GATE = 1.5             # protocol value; --load-gate
SUSPEND_GAP_S = 2.0
PREHEAT_S = 180.0
MIN_REP_S = 30.0
LATENCY_KEYS = ("prefix100", "prefix1000")

# CPU power state: refuse timing while turbo is off, the frequency is
# capped, or the energy performance preference is "power". Read-only: this
# script never changes power settings. Checked before the run, before the
# warm-up, before every repetition and after the last one; a capped worker
# writes nothing (the configuration stays pending) and exits CAPPED_EXIT,
# stopping the runner.  The sustained package power limits (RAPL PL1) are
# recorded with every check.
PSTATE_DIR = Path("/sys/devices/system/cpu/intel_pstate")
EPP_FILE = Path(
    "/sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference")
RAPL_PL1_FILES = {
    "rapl_mmio_pl1_uw": Path(
        "/sys/class/powercap/intel-rapl-mmio:0/constraint_0_power_limit_uw"),
    "rapl_pl1_uw": Path(
        "/sys/class/powercap/intel-rapl:0/constraint_0_power_limit_uw"),
}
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
    if nt is None or pct is None:      # no intel_pstate driver
        return {"available": False, "capped": epp == "power", "epp": epp,
                **rapl, "t": time.time()}
    capped = nt == "1" or int(pct) < 100 or epp == "power"
    return {"available": True, "no_turbo": int(nt),
            "max_perf_pct": int(pct), "epp": epp, **rapl,
            "capped": capped, "t": time.time()}


def require_uncapped(label: str) -> dict:
    st = cpu_power_state()
    if st["capped"]:
        raise CpuCapped(
            f"CPU capped at {label}: no_turbo={st.get('no_turbo')} "
            f"max_perf_pct={st.get('max_perf_pct')} epp={st.get('epp')}; "
            "no timing is valid under the cap - restore the normal power "
            "settings and run again")
    return st


# ---------------------------------------------------------------------------
# idle gate (discounts this harness's own recent load: rectangle EMA)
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
    """bench12clean = bench10clean + Chinese-GSDSimp + Japanese-GSD."""
    return [(f"{tb}__clean", c2.read_slice(f"{tb}__clean"))
            for tb in c2.TREEBANKS12]


# The cost of keeping SaT's subword tokenizer: the XLM-R tokenizer alone
# (exactly the call and the token-to-character mapping StudentS1.char_probs
# makes before its model runs) bounds every student that keeps the
# tokenizer from above; the S1 subword student (random weights, built by
# students_prep.py) shows how close a real one gets.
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


DEFAULT_BATCH = 32          # without any sweep


def _bytestudent_configs(dirs, threads, reps, texts, latency: bool):
    """One fp32 config per exported byte student dir (and one int8 config
    when the dir holds model.int8.onnx).  The name is the directory name."""
    out = []
    for d in dirs:
        d = Path(d)
        if not (d / "model.onnx").is_file():
            raise SystemExit(f"--bytestudent {d}: no model.onnx "
                             "(export with scripts/4_export/"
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
    the parent's name when the directory is called "routed" (the layout
    NAME/routed that scripts/4_export/run.sh writes), so seeds get
    distinct ids."""
    out = []
    for d in dirs:
        d = Path(d)
        rj = d / "routed.json"
        if not rj.is_file():
            raise SystemExit(f"--routed {d}: no routed.json (build one "
                             "with scripts/4_export/make_routed.py)")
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


# Batch grids of the sweeps.  Each grid brackets the earlier optimum from
# both sides (an optimum on a grid edge extends the sweep: the -edge
# preset adds batch 1 at 4 threads).
TOOLS_ONLY: list = []          # --tool filter of the tools preset
BATCH_OVERRIDES: dict = {}     # --batch: (model, threads, tag) -> batch
PAPER_T4_BATCHES = [2, 4, 8, 16]
PAPER_T1_BATCHES = [1, 2, 4, 8]


def best_batch_prec(model: str, threads: int, tag: str) -> tuple[int, str]:
    """The ONNX batch for one (model, threads, precision): --batch if given,
    else the swept batch with the smallest median pass time in the timing
    directory; if that precision was not swept, the other precision's
    best; else DEFAULT_BATCH."""
    import glob
    import re

    fixed = BATCH_OVERRIDES.get((model, int(threads), tag))
    if fixed is not None:
        return fixed, "fixed by --batch"

    def best(t):
        rows = {}
        for p in glob.glob(str(TIMING_DIR / f"sweep__{model}__s256b*{t}"
                                            f"__t{threads}.json")):
            m = re.match(rf"sweep__{model}__s256b(\d+){t}__t{threads}\.json$",
                         Path(p).name)
            if m:
                d = json.loads(Path(p).read_text(encoding="utf-8"))
                rows[int(m.group(1))] = float(d["median_perf_s"])
        return (min(rows, key=rows.get), len(rows)) if rows else (None, 0)

    b, n = best(tag)
    if b is not None:
        return b, f"batch sweep, {tag} ({n} batches, {TIMING_DIR.name})"
    other = "fp32" if tag == "int8pc" else "int8pc"
    b, n = best(other)
    if b is not None:
        return b, (f"batch sweep, {other} ({n} batches, {TIMING_DIR.name}; "
                   f"{tag} not swept)")
    return DEFAULT_BATCH, "default (no sweep)"


# The common tools in their evaluated configurations (results/final/*/
# tool:*), timed at 1 thread on the bench12clean slices of the languages
# each tool supports; the time is the adapter call alone, measured inside
# the tool's worker (tool_worker.py `adapter_s`), so pipe and JSON costs
# are not charged to the tool.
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


# the other two models of the speed-accuracy frontier
FRONTIER_T4_MODELS = ("sat-1l-sm", "sat-3l")
FRONTIER_T4_BATCHES = [2, 4, 8, 16]
FRONTIER_T4_EDGE_BATCHES = [1]
FRONTIER_T1_SWEEP = {"sat-1l-sm": [1, 2, 4, 8], "sat-3l": [1, 2, 4, 8, 16]}


def _paper_configs(preset: str, reps: int, bytestudents: list,
                   routed: list | None = None) -> list[dict]:
    out: list[dict] = []
    sat3 = "sat-3l-sm"
    if preset in ("frontier-t4sweep", "frontier-t4sweep-edge"):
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


PRESETS = ("paper", "paper-t4sweep", "frontier-t4sweep",
           "frontier-t4sweep-edge", "frontier-t4", "frontier-t1sweep",
           "frontier-t1", "tools")


def configs(preset: str, reps: int, bytestudents: list | None = None,
            routed: list | None = None) -> list[dict]:
    if preset == "tools":
        return _tool_configs(reps, TOOLS_ONLY)
    return _paper_configs(preset, reps, bytestudents or [], routed)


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

        from byteseg.research.fastinfer import resolve_onnx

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

    if kind == "fastsat":
        from byteseg.research.fastinfer import FastSat, resolve_onnx

        onnx = (resolve_onnx(cfg["model"]) if cfg["onnx"] == "fp32"
                else c2.OUT / "int8" / f"{cfg['model']}.{cfg['onnx']}.onnx")
        fs = FastSat(cfg["model"], onnx_path=onnx, threads=threads,
                     onnx_batch=cfg["batch"], stride=cfg["stride"])
        info = {"type": "fastsat",
                "model": cfg["model"], "onnx": str(onnx),
                "onnx_size_mb": onnx.stat().st_size / 1e6,
                "load_s": time.perf_counter() - t0}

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

        from byteseg.research.fastinfer import get_tokenizer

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
        from byteseg.research.students import S1_CONFIGS, StudentS1

        name = cfg["student"]
        stu = StudentS1(S1_CONFIGS[name], cfg["onnx_file"], threads=threads)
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
        # exactly the inference path of final_eval's bytestudent: system
        # (_load_bytestudent mirrors its construction)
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
        # the routed system end to end, the router INSIDE the timed span;
        # each model runs through the --bytestudent path, so the timed
        # offsets equal the chosen model's bytestudent offsets.  Both
        # models load here (load_s covers the two loads); only one runs
        # per text.  model_info records the model each slice routed to
        # (the last pass's choices) and both models' files, sizes and
        # thresholds.
        from byteseg.routed import route_text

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
        from byteseg.research.final_eval import ToolSegmenter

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
# byte students: the final_eval bytestudent: inference path
# ---------------------------------------------------------------------------
def _load_bytestudent(student_dir, onnx_file, threads: int):
    """OnnxByteStudent built EXACTLY like final_eval's bytestudent: system.

    Mirrors final_eval.system_boundary_segmenter's bytestudent branch
    (read-only there): student.json's arch -> ByteStudentConfig ->
    build_model(seed=0) - structural only, its random weights are never
    run; the receptive field is checked against student.json's
    declaration; ByteScorer gets student.json's threshold; all inference
    runs through byte_student.OnnxByteStudent over the given ONNX file.
    """
    from byteseg.research.byte_student import (ByteStudentConfig,
                                               OnnxByteStudent, build_model)
    from byteseg.research.model import ByteScorer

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
    ms = ByteScorer(model, threshold=float(cfg.threshold))
    return OnnxByteStudent(ms, Path(onnx_file), threads=threads)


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
    steady = cfg["texts"] != "latency"
    tw0, tp0 = time.time(), time.perf_counter()
    one_pass(slices)
    warm_s = time.perf_counter() - tp0
    preheat_passes = 1
    while steady and time.perf_counter() - tp0 < args.preheat_s:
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
            while steady and time.perf_counter() - tp0 < args.min_rep_s:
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
        "protocol": ("steady-state" if steady else "latency"),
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
    if not args.protocol_values:
        doc["protocol"] = (f"shortened (preheat {args.preheat_s:g} s, "
                           f"repetition {args.min_rep_s:g} s, load gate "
                           f"{args.load_gate:g}): not a paper measurement")
    c2.dump_json(TIMING_DIR / f"{cfg['id']}.json", doc)
    print(f"worker done: {cfg['id']}")


# ---------------------------------------------------------------------------
# runner
# ---------------------------------------------------------------------------
def parse_batch(spec: str) -> tuple[tuple[str, int, str], int]:
    """MODEL:THREADS:PRECISION=N, e.g. sat-3l-sm:1:fp32=4."""
    try:
        key, batch = spec.split("=")
        model, threads, tag = key.split(":")
        if tag not in ("fp32", "int8pc"):
            raise ValueError
        return (model, int(threads), tag), int(batch)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"--batch {spec!r}: expected MODEL:THREADS:fp32|int8pc=N") from None


def main() -> None:
    global TIMING_DIR, TOOLS_ONLY, LOAD_GATE
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", choices=PRESETS, default="paper")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--latency-reps", type=int, default=30)
    ap.add_argument("--max-wait", type=float, default=3600.0,
                    help="seconds the idle gate waits before it gives up")
    ap.add_argument("--force", action="store_true",
                    help="re-time configurations whose record exists")
    ap.add_argument("--dry-run", action="store_true",
                    help="list the configurations (done / todo), time nothing")
    ap.add_argument("--bytestudent", action="append", default=[],
                    metavar="DIR",
                    help="exported byte student dir (model.onnx + "
                         "student.json; model.int8.onnx optional); "
                         "repeatable; the configuration name is the "
                         "directory name")
    ap.add_argument("--routed", action="append", default=[],
                    metavar="DIR",
                    help="routed system dir (routed.json + two "
                         "byte-student model subdirectories); repeatable")
    ap.add_argument("--timing-dir", type=Path, default=None,
                    help="where the per-configuration JSONs go (default "
                         "results/speed2/timing)")
    ap.add_argument("--batch", action="append", default=[], type=parse_batch,
                    metavar="MODEL:THREADS:PRECISION=N",
                    help="fix the ONNX batch of a fastsat configuration "
                         "instead of taking the sweep's best; repeatable")
    ap.add_argument("--tool", action="append", default=[],
                    metavar="NAME:CONFIG",
                    help="tools preset: time only these (e.g. "
                         "punkt:pretrained); repeatable")
    ap.add_argument("--preheat-s", type=float, default=PREHEAT_S,
                    help=f"protocol value {PREHEAT_S:g}; smaller values only "
                         "to test the harness (the record says so)")
    ap.add_argument("--min-rep-s", type=float, default=MIN_REP_S,
                    help=f"protocol value {MIN_REP_S:g}; smaller values only "
                         "to test the harness (the record says so)")
    ap.add_argument("--load-gate", type=float, default=LOAD_GATE,
                    help=f"idle gate: external 1-minute load below which a "
                         f"measurement may start (protocol value "
                         f"{LOAD_GATE:g}; larger values only to test the "
                         "harness on a busy machine; the record says so)")
    ap.add_argument("--worker", type=str, default=None,
                    help=argparse.SUPPRESS)
    args = ap.parse_args()

    TOOLS_ONLY = list(args.tool)
    protocol_load_gate = LOAD_GATE
    LOAD_GATE = args.load_gate
    args.protocol_values = (args.preheat_s, args.min_rep_s, args.load_gate) \
        == (PREHEAT_S, MIN_REP_S, protocol_load_gate)
    BATCH_OVERRIDES.update(dict(args.batch))
    if args.timing_dir is not None:
        TIMING_DIR = args.timing_dir

    if args.worker:
        try:
            run_worker(Path(args.worker), args)
        except CpuCapped as e:
            print(f"CPU CAPPED: {e}", file=sys.stderr, flush=True)
            sys.exit(CAPPED_EXIT)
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
    cs = configs(args.preset, args.reps, bytestudents=args.bytestudent,
                 routed=args.routed)
    for cfg in cs:
        if cfg["texts"] == "latency":
            cfg["reps"] = args.latency_reps
    done = lambda cfg: (TIMING_DIR / f"{cfg['id']}.json").is_file()  # noqa: E731
    if args.dry_run:
        for cfg in cs:
            src = cfg.get("batch_source")
            extra = f"  [batch {cfg['batch']} {src}]" if src else ""
            print(f"{'DONE ' if done(cfg) else 'todo '} {cfg['id']}{extra}")
        print(f"{len(cs)} configurations, "
              f"{sum(done(c) for c in cs)} already done")
        return
    pending = [c for c in cs if args.force or not done(c)]
    print(f"{len(cs)} configurations, {len(pending)} to run", flush=True)
    failures = []
    passthrough = ["--timing-dir", str(TIMING_DIR),
                   "--max-wait", str(args.max_wait),
                   "--preheat-s", str(args.preheat_s),
                   "--min-rep-s", str(args.min_rep_s),
                   "--load-gate", str(args.load_gate)]
    for i, cfg in enumerate(pending):
        cfg_path = TIMING_DIR / f"pending.{cfg['id']}.json"
        c2.dump_json(cfg_path, cfg)
        print(f"[{i + 1}/{len(pending)}] {cfg['id']}", flush=True)
        t0 = time.perf_counter()
        r = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()),
             "--worker", str(cfg_path), *passthrough],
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
    summary_name = f"summary__{args.preset}.json"
    c2.dump_json(TIMING_DIR / summary_name,
                 {"rows": rows, "failures": failures,
                  "machine": c2.machine_info()})
    print(f"wrote {TIMING_DIR / summary_name}; failures: {failures}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
