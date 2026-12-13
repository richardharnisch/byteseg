"""Shared helpers of scripts/5_evaluate/timing/: the benchmark slices the
speed measurements run on (results/speed/bench_texts, committed inputs),
thread pinning, JSON output and the machine record.  Outputs go to
results/speed2/.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src"
SPEED = ROOT / "results" / "speed"        # read-only inputs
OUT = ROOT / "results" / "speed2"        # outputs

TREEBANKS10 = [
    "English-EWT", "German-GSD", "French-GSD", "Spanish-AnCora",
    "Russian-SynTagRus", "Polish-PDB", "Italian-ISDT", "Turkish-IMST",
    "Hindi-HDTB", "Korean-Kaist",
]
# the 10 clean slices + Chinese + Japanese, so the per-script breakdown
# covers CJK; bench10clean stays as it was for the batch sweeps
TREEBANKS12 = TREEBANKS10 + ["Chinese-GSDSimp", "Japanese-GSD"]
LANGS = {
    "English-EWT": "en", "German-GSD": "de", "French-GSD": "fr",
    "Spanish-AnCora": "es", "Russian-SynTagRus": "ru", "Polish-PDB": "pl",
    "Italian-ISDT": "it", "Turkish-IMST": "tr", "Hindi-HDTB": "hi",
    "Korean-Kaist": "ko",
    "Chinese-GSDSimp": "zh", "Japanese-GSD": "ja",
}
SCRIPT_OF = {  # for the per-script timing breakdown
    "en": "Latin", "de": "Latin", "fr": "Latin", "es": "Latin",
    "pl": "Latin", "it": "Latin", "tr": "Latin",
    "ru": "Cyrillic", "hi": "Devanagari", "ko": "Hangul",
    "zh": "CJK", "ja": "CJK",
}


def ensure_src() -> None:
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))


def set_thread_env(threads: int) -> None:
    """Pin BLAS/tokenizer threads BEFORE numpy/torch/onnxruntime import."""
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
              "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS"):
        os.environ[v] = str(int(threads))
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    ensure_src()


def read_slice(key: str) -> str:
    return (SPEED / "bench_texts" / f"{key}.txt").read_text(encoding="utf-8")


def jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, (bool, int, float, str)) or obj is None:
        return obj
    try:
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


def machine_info() -> dict:
    import subprocess

    info = {"nproc": os.cpu_count()}
    try:
        out = subprocess.run(["lscpu"], capture_output=True, text=True,
                             timeout=10).stdout
        for line in out.splitlines():
            if line.startswith("Model name:"):
                info["model_name"] = line.split(":", 1)[1].strip()
    except Exception as e:  # noqa: BLE001
        info["lscpu_error"] = str(e)
    return info
