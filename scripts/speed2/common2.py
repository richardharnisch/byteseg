"""Shared helpers for scripts/speed2/ (Phase 0 speed work, results/speed2/).

Self-contained on purpose: scripts/speed/ (results/speed/) is not owned by
this work package; only its *data* (bench_texts, tok_stats, bench_text
metadata) is read.  All speed2 outputs go to results/speed2/.

Light-job rules (PLAN.md): at most 2 threads for anything run NOW;
run_timing.py (idle machine only) is the only script that may use more,
and it sets its own thread environment per configuration.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # sat-cascade/
SRC = ROOT / "src"
DATA = ROOT / "data" / "v219"
SPEED = ROOT / "results" / "speed"        # read-only inputs
OUT = ROOT / "results" / "speed2"        # our outputs

TREEBANKS10 = [
    "English-EWT", "German-GSD", "French-GSD", "Spanish-AnCora",
    "Russian-SynTagRus", "Polish-PDB", "Italian-ISDT", "Turkish-IMST",
    "Hindi-HDTB", "Korean-Kaist",
]
# Q30 deliverable C: the 10 clean slices + Chinese + Japanese (built by
# scripts/speed2/build_cjk_slices.py; results/speed2/bench12.json).
# bench10clean stays byte-identical for G0b comparability.
TREEBANKS12 = TREEBANKS10 + ["Chinese-GSDSimp", "Japanese-GSD"]
VARIANTS = ["clean", "nopunct_all_lower"]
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
# script group -> benchmark slice keys (clean variant)
SCRIPT_TEXTS = {
    "Latin": ["English-EWT__clean", "German-GSD__clean",
              "French-GSD__clean", "Spanish-AnCora__clean",
              "Polish-PDB__clean", "Italian-ISDT__clean",
              "Turkish-IMST__clean"],
    "Cyrillic": ["Russian-SynTagRus__clean"],
    "Devanagari": ["Hindi-HDTB__clean"],
    "Hangul": ["Korean-Kaist__clean"],
}

_LOAD_GATE = 1.5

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


def bench_keys() -> list[str]:
    doc = json.loads((SPEED / "bench_text.json").read_text(encoding="utf-8"))
    return sorted(doc["records"])


def load_case(key: str):
    """text, gold, para, units - the fixed benchmark cuts."""
    ensure_src()
    from microsplit import probes

    doc = json.loads((SPEED / "bench_text.json").read_text(encoding="utf-8"))
    rec = doc["records"][key]
    return probes.load_set(DATA, rec["treebank"], "test", rec["variant"],
                           cut=rec["cut"])


def read_slice(key: str) -> str:
    return (SPEED / "bench_texts" / f"{key}.txt").read_text(encoding="utf-8")


def tok_stats() -> dict:
    return json.loads((SPEED / "tok_stats.json").read_text(encoding="utf-8"))


def wtpsplit_assemble(text: str, probs, thr: float) -> set[int]:
    """Literal wtpsplit 2.2.2 SaT._split assembly (no model):
    indices_to_sentences + split_on_input_newlines + segments_to_offsets."""
    ensure_src()
    import numpy as np
    from microsplit.ud_text import segments_to_offsets
    from wtpsplit.utils import indices_to_sentences

    idx = np.where(np.asarray(probs) > thr)[0]
    sentences = indices_to_sentences(text, idx)
    new_sentences = []
    for i, sentence in enumerate(sentences):
        if i < len(sentences) - 1 and sentence.endswith("\n"):
            sentence = sentence[:-1]
        new_sentences.extend(sentence.split("\n"))
    return segments_to_offsets(text, new_sentences)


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
