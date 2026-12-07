"""Common harness for the idle-machine speed profile (results/speed/).

Protocol (task spec + PLAN.md "Engineering rules"):

- Machine gate: before every timed run, check that the 1-minute load average
  EXCLUDING OUR OWN recent compute activity is < 1.5; otherwise wait and
  retry.  Own contribution to the 1-min EMA is estimated from the activity
  log (results/speed/activity.jsonl): for a segment of `n` busy threads that
  ran for `d` seconds and ended `a` seconds ago,

      contribution ~= n * (1 - exp(-d/60)) * exp(-a/60)

  which is exactly the response of a 1-minute exponential moving average to
  a rectangle of height n.  All segments of the last ~4 minutes are summed.
  external = max(0, loadavg_1min - own_estimate).

- Timing uses time.perf_counter (monotonic; unaffected by laptop suspend on
  Linux CLOCK_MONOTONIC).  time.time is captured alongside as a wall-clock
  watch: a large (wall - perf) gap inside one repetition means the laptop
  suspended mid-run and the repetition is redone (recorded in the JSON).

- Every timed quantity: 1 warm-up + 3 repetitions, report median + min/max.

- Threads: one OS process per (configuration, thread count).  Thread env
  vars (OMP/MKL/OPENBLAS/NUMEXPR/VECLIB) must be set before numpy/torch is
  imported -> call set_thread_env(...) at the very top of the script, before
  any heavy import.  ONNX Runtime threads are set via SessionOptions
  (intra_op_num_threads) and verified by reading the session options back.
  HF tokenizers are pinned to 1 thread (TOKENIZERS_PARALLELISM=false).

Nothing here commits, kills, or writes outside scripts/speed/ and
results/speed/.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # sat-cascade/
SRC = ROOT / "src"
DATA = ROOT / "data" / "v219"
OUT = ROOT / "results" / "speed"
TEXTS_DIR = OUT / "bench_texts"
ACTIVITY_FILE = OUT / "activity.jsonl"
SRC_INSERTED = False

# The 10 benchmark test sets (task spec).
TREEBANKS10 = [
    "English-EWT",
    "German-GSD",
    "French-GSD",
    "Spanish-AnCora",
    "Russian-SynTagRus",
    "Polish-PDB",
    "Italian-ISDT",
    "Turkish-IMST",
    "Hindi-HDTB",
    "Korean-Kaist",
]
LANGS = {
    "English-EWT": "en", "German-GSD": "de", "French-GSD": "fr",
    "Spanish-AnCora": "es", "Russian-SynTagRus": "ru", "Polish-PDB": "pl",
    "Italian-ISDT": "it", "Turkish-IMST": "tr", "Hindi-HDTB": "hi",
    "Korean-Kaist": "ko",
}
VARIANTS = ["clean", "nopunct_all_lower"]
LIMIT = 20000
SUPPORT_WINDOW = 1000  # paragraph boundary must be this close to the limit
LOAD_GATE = 1.5
# timing texts (fixed; slices are the full ~20k benchmark cuts)
TIME_TEXT = ["English-EWT__clean", "Korean-Kaist__clean"]
# sat-12l-sm at 1 thread is timed on this smaller subset instead (task clause)
SUB12_TEXT = ["Russian-SynTagRus__clean"]
SUSPEND_GAP_S = 2.0    # wall - perf gap larger than this => redo the rep

THREAD_ENV_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                   "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def ensure_src() -> None:
    global SRC_INSERTED
    if not SRC_INSERTED:
        import sys
        if str(SRC) not in sys.path:
            sys.path.insert(0, str(SRC))
        SRC_INSERTED = True


def set_thread_env(threads: int) -> None:
    """Set thread env BEFORE importing numpy/torch/onnxruntime."""
    for v in THREAD_ENV_VARS:
        os.environ[v] = str(int(threads))
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    ensure_src()


# ---------------------------------------------------------------------------
# machine / slices
# ---------------------------------------------------------------------------
def machine_info() -> dict:
    info = {"nproc": os.cpu_count()}
    try:
        out = subprocess.run(["lscpu"], capture_output=True, text=True,
                             timeout=10).stdout
        for line in out.splitlines():
            if line.startswith("Model name:"):
                info["model_name"] = line.split(":", 1)[1].strip()
            elif line.startswith("Thread(s) per core:"):
                info["threads_per_core"] = line.split(":", 1)[1].strip()
            elif line.startswith("Core(s) per socket:"):
                info["cores_per_socket"] = line.split(":", 1)[1].strip()
            elif line.startswith("CPU max MHz:"):
                info["cpu_max_mhz"] = line.split(":", 1)[1].strip()
    except Exception as e:  # noqa: BLE001
        info["lscpu_error"] = str(e)
    gov = "/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"
    try:
        info["scaling_governor"] = Path(gov).read_text().strip()
    except OSError:
        info["scaling_governor"] = "not readable"
    try:
        info["amd_pstate"] = Path(
            "/sys/devices/system/cpu/amd_pstate/status").read_text().strip()
    except OSError:
        pass
    return info


def compute_slice(text: str, limit: int = LIMIT, window: int = SUPPORT_WINDOW):
    """The project's ~20k cut rule (scripts/baselines/common.py:load_slice):
    keep text whole if <= limit; else cut at the last paragraph boundary
    ("\\n\\n") fully inside `limit` chars if it lies within the last
    `window` chars, else right after the last whitespace char < limit."""
    n = len(text)
    if n <= limit:
        return n, "full"
    p = text.rfind("\n\n", 0, limit - 1)
    if p != -1 and (limit - p) <= window + 2:
        return p + 2, "paragraph"
    w = limit - 1
    while w > 0 and not text[w].isspace():
        w -= 1
    return w + 1, "whitespace"


def load_bench_text() -> dict:
    doc = json.loads((OUT / "bench_text.json").read_text(encoding="utf-8"))
    return doc


def slice_path(key: str) -> Path:
    return TEXTS_DIR / f"{key}.txt"


def read_slice(key: str) -> str:
    return slice_path(key).read_text(encoding="utf-8")


def load_case(key: str):
    """text, gold, para, units for a benchmark slice (cut applied; mirrors
    microsplit.probes.load_set with the fixed cuts from bench_text.json)."""
    ensure_src()
    from microsplit import probes  # noqa: F401  (registers nothing; pure py)

    rec = load_bench_text()["records"][key]
    return probes.load_set(DATA, rec["treebank"], "test", rec["variant"],
                          cut=rec["cut"])


# ---------------------------------------------------------------------------
# load gate
# ---------------------------------------------------------------------------
def read_loadavg() -> float:
    with open("/proc/loadavg", encoding="utf-8") as f:
        return float(f.read().split()[0])


def append_activity(t0: float, t1: float, nthreads: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    line = json.dumps({"t0": t0, "t1": t1, "threads": int(nthreads)})
    with open(ACTIVITY_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def own_load_estimate() -> float:
    """Estimated own contribution to the current 1-minute load EMA.
    Activity timestamps use wall time (the same clock loadavg moves on)."""
    now_wall = time.time()
    own = 0.0
    try:
        lines = ACTIVITY_FILE.read_text(encoding="utf-8").splitlines()
    except OSError:
        return 0.0
    for line in lines[-512:]:
        try:
            seg = json.loads(line)
        except json.JSONDecodeError:
            continue
        t1 = float(seg["t1"])
        age = now_wall - t1
        if age < -5 or age > 240:
            continue  # too old to matter / clock skew: ignore
        dur = max(0.0, float(seg["t1"]) - float(seg["t0"]))
        n = float(seg.get("threads", 1))
        own += n * (1.0 - math.exp(-dur / 60.0)) * math.exp(-max(0.0, age) / 60.0)
    return own


def gate(label: str, nthreads: int, max_wait_s: float = 1800.0,
         poll_s: float = 15.0) -> dict:
    """Wait until the external 1-min load is < LOAD_GATE.  Returns the poll
    log.  The caller must have appended its own past activity BEFORE the
    gate call (the estimate subtracts it)."""
    polls = []
    waited = 0.0
    while True:
        load = read_loadavg()
        own = own_load_estimate()
        ext = max(0.0, load - own)
        polls.append({"t": time.time(), "load1": load, "own_estimate": own,
                      "external": ext, "ok": ext < LOAD_GATE})
        if ext < LOAD_GATE:
            break
        if waited >= max_wait_s:
            polls.append({"error": "gate timeout", "label": label})
            raise RuntimeError(
                f"load gate never cleared for {label!r}: "
                f"last external {ext:.2f}")
        time.sleep(poll_s)
        waited += poll_s
    return {"label": label, "threads_of_job": nthreads, "polls": polls,
            "waited_s": waited}


# ---------------------------------------------------------------------------
# timed repetitions with suspend detection
# ---------------------------------------------------------------------------
def timed_reps(fn, reps: int = 3, label: str = "",
               nthreads: int = 1, gate_each_rep: bool = True) -> dict:
    """Run `fn` (no args) `reps` times with the load gate; redo reps that
    span a laptop suspend.  Returns dict with per-rep (perf, wall, gap,
    redone) and activity segments appended."""
    out = {"label": label, "reps": [], "suspends": []}
    t_last = None
    for r in range(reps):
        redone = 0
        while True:
            if gate_each_rep:
                g = gate(f"{label} rep{r + 1}", nthreads)
                out.setdefault("gates", []).append(g)
            tw0 = time.time()
            tp0 = time.perf_counter()
            result = fn()
            tp1 = time.perf_counter()
            tw1 = time.time()
            append_activity(tw0, tw1, nthreads)
            perf = tp1 - tp0
            wall = tw1 - tw0
            gap = wall - perf
            if gap > SUSPEND_GAP_S and redone < 3:
                out["suspends"].append(
                    {"rep": r + 1, "gap_s": gap, "action": "redo",
                     "wall_s": wall, "perf_s": perf})
                redone += 1
                continue  # redo this rep
            break
        out["reps"].append({"perf_s": perf, "wall_s": wall, "gap_s": gap,
                            "redone": redone})
    perfs = [rep["perf_s"] for rep in out["reps"]]
    perfs_sorted = sorted(perfs)
    n = len(perfs)
    med = perfs_sorted[n // 2] if n % 2 else 0.5 * (
        perfs_sorted[n // 2 - 1] + perfs_sorted[n // 2])
    out["median_perf_s"] = med
    out["min_perf_s"] = min(perfs)
    out["max_perf_s"] = max(perfs)
    return out


def jsonable(obj):
    """Recursively convert numpy types for json.dump."""
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, (bool, int, float, str)) or obj is None:
        return obj
    try:  # numpy scalars/arrays
        import numpy as np

        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
    except Exception:  # noqa: BLE001
        pass
    return str(obj)


def dump_json(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(jsonable(doc), indent=1), encoding="utf-8")
    tmp.replace(path)


def default_threshold(model: str) -> float:
    """wtpsplit 2.2.2 SaT._split.get_default_threshold (style=None path)."""
    return 0.25 if "sm" in model else 0.025
