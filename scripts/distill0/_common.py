"""Shared helpers for the distill0 scripts (main venv).

Paths, thread pinning (PLAN.md engineering rules: heavy jobs use at most
10 threads; env vars must be set before numpy/torch/onnxruntime import),
atomic JSON dumps, simple perf_counter logging.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]     # sat-cascade/
SRC = ROOT / "src"
DATA_ROOT = ROOT / "data" / "distill_pilot"
V219 = ROOT / "data" / "v219"
RESULTS = ROOT / "results" / "distill0"
BENCH_TEXT = ROOT / "results" / "speed" / "bench_text.json"

THREAD_ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def set_thread_env(threads: int) -> None:
    for v in THREAD_ENV:
        os.environ[v] = str(int(threads))
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))


def ensure_src() -> None:
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))


def dump_json_atomic(path: Path, doc) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, indent=1, ensure_ascii=False),
                   encoding="utf-8")
    tmp.replace(path)


def write_text_atomic(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def save_u8_atomic(path: Path, arr) -> None:
    """uint8 array to a raw file, atomically (tmp + rename)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    import numpy as np
    np.asarray(arr, dtype=np.uint8).tofile(tmp)
    tmp.replace(path)


def savez_atomic(path: Path, **arrays) -> None:
    """np.savez_compressed to the final name atomically.

    numpy's savez appends '.npz' to filenames that lack it, so the tmp
    file must already end in '.npz' before the rename (a plain '.tmp'
    suffix breaks it - the rename then raises FileNotFoundError).  The
    data goes through an open file handle, which savez never renames.
    A failed write removes the tmp file and re-raises; the final path is
    only ever replaced by a complete archive.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    import numpy as np
    try:
        with open(tmp, "wb") as f:
            np.savez_compressed(f, **arrays)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(path)


def append_jsonl(path: Path, rec: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


class Timer:
    def __init__(self, label: str):
        self.label = label
        self.t0 = time.perf_counter()

    def stop(self) -> float:
        dt = time.perf_counter() - self.t0
        print(f"[timer] {self.label}: {dt:.2f}s", flush=True)
        return dt


def marker(state_dir: Path, name: str, doc: dict) -> None:
    dump_json_atomic(Path(state_dir) / f"{name}.done", doc)


def have_marker(state_dir: Path, name: str) -> bool:
    return (Path(state_dir) / f"{name}.done").exists()
