#!/usr/bin/env python3
"""Generate the paper's tables (paper/tables/*.tex) from committed result files.

Contract (scripts/paper/README.md): every table in the paper is regenerated
by a committed script from committed result files; paper/tables/ is never
edited by hand.  This script and make_figures.py read ONE control file,
paper/generated.json, which holds

  config    the per-table inputs: which result files and systems each table
            is built from (hand-maintained like paper/number_allowlist.tsv;
            it names files and systems, never a measured number);
  outputs   the manifest: every generated file with its sha256 (rewritten by
            the generators on every run; check_numbers.py regenerates every
            named file into a temporary directory and fails if the
            committed file differs).

Until the real result files exist, inputs.kind is "synthetic": the inputs are
a SYNTHETIC placeholder tree written by this script (seeded, fully
deterministic) in the exact formats of the real result files -- per-cell
JSONs as scripts/final_eval/run_eval.py writes them, coverage JSONs for tool
systems, compare JSONs as scripts/final_eval/compare.py writes them, and
per-config timing JSONs as scripts/speed2/run_timing.py writes them.  Every
file built from them carries a SYNTHETIC marker.  Switching inputs.kind to
"results" and pointing inputs.results at the real files regenerates the same
tables from the real numbers with no other change.

Usage:
    python scripts/paper/make_tables.py                  # write paper/tables/
    python scripts/paper/make_tables.py --check          # compare, write nothing
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_numbers  # noqa: E402  (fmt_int: LaTeX-safe thousands separators)

REPO_ROOT = Path(__file__).resolve().parents[2]
PAPER_DIR = REPO_ROOT / "paper"
GENERATED_JSON = PAPER_DIR / "generated.json"
TABLES_DIR = PAPER_DIR / "tables"

TABLE_NAMES = ("main", "speed", "baselines", "perlang", "ablations", "repro")
# repro is the one table that never reads the shared input tree: it always
# reads the committed compare files named in its own config entry,
# whatever inputs.kind is, so it is never built from the synthetic
# placeholder tree and never marked SYNTHETIC (see build_repro)
REAL_INPUT_TABLES = frozenset({"repro"})
VARIANTS = ("clean", "corrupted")          # cell variants (corrupted = "noisy")
VARIANT_LABELS = {"clean": "clean", "corrupted": "noisy"}
# compare.py's --seed default; per-variant bootstrap seed = --seed + the
# variant's index in its VARIANT_ORDER ("clean", "corrupted") == VARIANTS
SYNTH_COMPARE_SEED = 0
CONTAMINATION_MARKER = "test treebank overlap"   # substring of the cell JSON's
# contamination field that marks a tool as trained on the eval treebanks

# ---------------------------------------------------------------- formatting
# EVERY cell value of every table is formatted by one of these functions;
# the builders never format a number inline.


def fmt_f1(frac: float) -> str:
    """Macro/cell F1 (a 0-1 fraction) in points, two decimals."""
    return f"{100.0 * frac:.2f}"


def fmt_diff(frac: float) -> str:
    """A difference of F1 fractions in points, signed, in math mode."""
    return f"${100.0 * frac:+.2f}$"


def fmt_ci(lo: float, hi: float) -> str:
    """A 95% CI of a difference (fractions) as '[lo, hi]' points, math mode."""
    return f"$[{100.0 * lo:+.2f}, {100.0 * hi:+.2f}]$"


def fmt_diff_ci(diff: float, lo: float, hi: float) -> str:
    """A difference with its 95% CI as one math group (main table cell)."""
    return (f"${100.0 * diff:+.2f}\\, [{100.0 * lo:+.2f}, "
            f"{100.0 * hi:+.2f}]$")


def fmt_verdict(verdict: str) -> str:
    """The compare JSON's verdict as the table's compact yes/no cell (a
    total 1:1 mapping, never recomputed; an unknown verdict string is an
    error, not a guess -- the caption states the criterion and the
    margins)."""
    try:
        return {
            "NON-INFERIOR": "yes",
            "NOT NON-INFERIOR": "no",
        }[verdict]
    except KeyError:
        raise ValueError(
            f"unknown non-inferiority verdict {verdict!r} in the compare JSON "
            "(expected NON-INFERIOR or NOT NON-INFERIOR as written by "
            "scripts/final_eval/compare.py)"
        ) from None


def fmt_claim(claim: str) -> str:
    """The compare JSON's overall claim as the main table's Overall cell
    (a total 1:1 mapping, never recomputed; an unknown claim string is an
    error, not a guess -- the caption states the criterion)."""
    try:
        return {
            "NON-INFERIOR": "yes",
            "NOT SHOWN": "no",
        }[claim]
    except KeyError:
        raise ValueError(
            f"unknown overall claim {claim!r} in the compare JSON (expected "
            "NON-INFERIOR or NOT SHOWN as written by "
            "scripts/final_eval/compare.py when both variants were compared)"
        ) from None


def fmt_margin(points: float) -> str:
    """A non-inferiority margin in F1 points, signed, math mode."""
    return f"${points:+.1f}$"


def fmt_speedup(x: float) -> str:
    """A throughput ratio, one decimal."""
    return f"{x:.1f}"


def fmt_chars(x: float) -> str:
    """Throughput in characters per second, integer, {,}-separated."""
    return make_numbers.fmt_int(int(round(x)))


def fmt_ms(x: float) -> str:
    """A latency in milliseconds, one decimal."""
    return f"{x:.1f}"


def fmt_mb(x: float) -> str:
    """A model size in megabytes, trailing zero dropped."""
    return make_numbers.fmt_float(x, 1)


def fmt_rss_mb(kb: float) -> str:
    """Peak resident set size (kB, as ru_maxrss reports) in MiB, integer."""
    return make_numbers.fmt_int(int(round(kb / 1024.0)))


def fmt_seconds(x: float) -> str:
    """A load time in seconds, two decimals, fixed (table column)."""
    return f"{x:.2f}"


def tex_escape(s: str) -> str:
    """Escape the LaTeX specials that occur in labels (system names)."""
    for ch, rep in (("\\", r"\textbackslash{}"), ("_", r"\_"), ("&", r"\&"),
                    ("%", r"\%"), ("$", r"\$"), ("#", r"\#")):
        s = s.replace(ch, rep)
    return s


# ------------------------------------------------------------------ config


def load_config(path: Path) -> dict:
    """Load the JSON or YAML control file (paper/generated.json)."""
    text = path.read_text(encoding="utf-8")
    if path.suffix in (".yaml", ".yml"):
        import yaml
        doc = yaml.safe_load(text)
    else:
        try:
            doc = json.loads(text)
        except json.JSONDecodeError:
            import yaml
            doc = yaml.safe_load(text)
    if not isinstance(doc, dict):
        raise ValueError(f"{path}: the control file must be a mapping")
    return doc


def validate_config(config: dict) -> None:
    """Fail with a precise message on any malformed config entry."""
    for key, types in (("threads", dict), ("inputs", dict), ("tables", dict),
                       ("datasets", list)):
        if key not in config:
            raise ValueError(f"config misses required key {key!r}")
        if not isinstance(config[key], types):
            raise ValueError(f"config key {key!r} must be a "
                             f"{'mapping' if types is dict else 'list'}")
    threads = config["threads"]
    for key in ("one", "all_cores"):
        if not isinstance(threads.get(key), int) or threads[key] < 1:
            raise ValueError(f"config threads.{key} must be a positive integer")
    if not config["datasets"] or not all(isinstance(d, str) for d in config["datasets"]):
        raise ValueError("config 'datasets' must be a non-empty list of names")
    unknown = set(config["tables"]) - set(TABLE_NAMES)
    if unknown:
        raise ValueError(f"unknown table name(s) {sorted(unknown)} in config; "
                        f"known: {list(TABLE_NAMES)}")
    inp = config["inputs"]
    kind = inp.get("kind")
    if kind not in ("synthetic", "results"):
        raise ValueError("inputs.kind must be 'synthetic' or 'results'")
    if kind == "synthetic":
        syn = inp.get("synthetic")
        if not isinstance(syn, dict) or not isinstance(syn.get("seed"), int):
            raise ValueError("inputs.synthetic needs an integer 'seed'")
        if not syn.get("langs"):
            raise ValueError("inputs.synthetic needs a non-empty 'langs' list")
    else:
        res = inp.get("results")
        if not isinstance(res, dict):
            raise ValueError("inputs.results must name cells_root, compare_dir "
                             "and timing_dir")
        for key in ("cells_root", "compare_dir", "timing_dir"):
            if not res.get(key):
                raise ValueError(f"inputs.results misses {key!r}")
    if "figures" in config and not isinstance(config["figures"], dict):
        raise ValueError("config 'figures' must be a mapping")


def table_config(config: dict, name: str) -> dict:
    cfg = config["tables"].get(name)
    if cfg is None:
        raise ValueError(f"config has no entry for table {name!r}")
    if not isinstance(cfg, dict):
        raise ValueError(f"config tables.{name} must be a mapping")
    return cfg


# ------------------------------------------------------- deterministic hashes


def _frac(*parts: str) -> float:
    """Deterministic uniform [0, 1) fraction from the given key parts."""
    h = hashlib.sha256("|".join(parts).encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big") / 2**64


def _sha(obj) -> str:
    return hashlib.sha256(obj).hexdigest()


# --------------------------------------------- synthetic placeholder inputs
# The values below imitate the shapes of the real numbers (SaT's released
# macro F1, the measured point-A throughput anchors of BRIEF.md Section 1)
# so the placeholder tables read like the real ones will; they are SYNTHETIC
# and every output built from them says so.

_SYNTH_F1 = {  # (system id, variant) -> target macro F1 (0-1)
    ("fastsat:sat-1l-sm:s64:fp32", "clean"): 0.9018,
    ("fastsat:sat-1l-sm:s64:fp32", "corrupted"): 0.5340,
    ("fastsat:sat-1l-sm:s256:fp32", "clean"): 0.9015,
    ("fastsat:sat-1l-sm:s256:fp32", "corrupted"): 0.5320,
    ("fastsat:sat-3l-sm:s64:fp32", "clean"): 0.9462,
    ("fastsat:sat-3l-sm:s64:fp32", "corrupted"): 0.7100,
    ("fastsat:sat-3l-sm:s256:fp32", "clean"): 0.9464,
    ("fastsat:sat-3l-sm:s256:fp32", "corrupted"): 0.7102,
    ("fastsat:sat-3l-sm:s256:int8pc", "clean"): 0.9455,
    ("fastsat:sat-3l-sm:s256:int8pc", "corrupted"): 0.7106,
    ("fastsat:sat-3l-sm:s512:fp32", "clean"): 0.9461,
    ("fastsat:sat-3l-sm:s512:fp32", "corrupted"): 0.7090,
    ("fastsat:sat-12l-sm:s256:fp32", "clean"): 0.9616,
    ("fastsat:sat-12l-sm:s256:fp32", "corrupted"): 0.7552,
    ("wtpsplit:sat-3l-sm", "clean"): 0.9460,
    ("wtpsplit:sat-3l-sm", "corrupted"): 0.7098,
    ("student:syn/student_a", "clean"): 0.9458,
    ("student:syn/student_a", "corrupted"): 0.6600,   # noisy gap -> NOT NON-INFERIOR
    ("student:syn/student_b", "clean"): 0.9610,
    ("student:syn/student_b", "corrupted"): 0.7510,
    ("student:syn/student_a_clean", "clean"): 0.9455,
    ("student:syn/student_a_clean", "corrupted"): 0.6050,
    ("tool:pysbd:default:pysbd-0.3.4", "clean"): 0.8000,
    ("tool:pysbd:default:pysbd-0.3.4", "corrupted"): 0.2900,
    ("tool:spacy:senter:spacy-3.8.4", "clean"): 0.8800,
    ("tool:spacy:senter:spacy-3.8.4", "corrupted"): 0.5500,
    ("tool:udpipe:tokenize:udpipe-1.2.0", "clean"): 0.9300,
    ("tool:udpipe:tokenize:udpipe-1.2.0", "corrupted"): 0.6100,
}

_SYNTH_RATE = {  # timing id -> chars/s at 1 thread
    "fastsat__sat-1l-sm__s64b32fp32": 733,
    "fastsat__sat-1l-sm__s256b32fp32": 2870,
    "fastsat__sat-3l-sm__s64b32fp32": 286,
    "fastsat__sat-3l-sm__s256b32fp32": 2210,
    "fastsat__sat-3l-sm__s256b32int8pc": 2380,
    "fastsat__sat-3l-sm__s512b32fp32": 2740,
    "fastsat__sat-12l-sm__s256b32fp32": 790,
    "wtpsplit__sat-3l-sm__s64b32": 570,
    "student__student_a__fp32": 24800,
    "student__student_b__fp32": 8100,
    "student__student_a_clean__fp32": 24600,
    "tool__pysbd__default": 9500,
    "tool__spacy__senter": 4800,
    "tool__udpipe__tokenize": 3200,
}

# synthetic supported-language sets of the tool systems (coverage JSONs)
_SYNTH_TOOL_SUPPORT = {
    "tool:pysbd:default:pysbd-0.3.4": ["de", "en", "hi", "ko", "ru"],
    "tool:spacy:senter:spacy-3.8.4": ["de", "en", "hi", "ko", "ru", "zh"],
    "tool:udpipe:tokenize:udpipe-1.2.0": ["de", "en", "hi", "ja", "ko", "ru",
                                         "th", "zh"],
}

# synthetic per-language contamination notes of the tool systems; entries
# containing CONTAMINATION_MARKER get the table's dagger
_SYNTH_CONTAM = {
    "tool:pysbd:default:pysbd-0.3.4":
        "none - rule-based (Pragmatic Segmenter port, AUDIT.md)",
    "tool:spacy:senter:spacy-3.8.4": {
        "_default": "spaCy per-language *_sm model; no UD overlap "
                    "(AUDIT.md sources)",
        "ru": "trained on UD-Taiga 2.8 (AUDIT.md) == eval treebank Taiga - "
              "UD-trained model, test treebank overlap",
    },
    "tool:udpipe:tokenize:udpipe-1.2.0":
        "UD 2.5 model trained solely on the evalset treebank's train split "
        "(AUDIT.md): UD-trained model, test treebank overlap",
}

_SYNTH_SLICES = [  # (lang, chars) of the synthetic 10-slice benchmark text
    ("en", 21400), ("de", 19800), ("ru", 22100), ("hi", 18900),
    ("ko", 17600), ("zh", 23400), ("ja", 21900), ("th", 16800),
    ("km", 15300), ("my", 17200),
]
_SYNTH_SCRIPT_OF = {"en": "Latin", "de": "Latin", "ru": "Cyrillic",
                    "hi": "Devanagari", "ko": "Hangul", "zh": "CJK",
                    "ja": "CJK", "th": "CJK", "km": "CJK", "my": "CJK"}
_SYNTH_SCRIPT_FACTOR = {"Latin": 1.03, "Cyrillic": 0.97, "Devanagari": 0.92,
                        "Hangul": 0.88, "CJK": 0.83}


def _synth_base_f1(system_id: str, variant: str) -> float:
    if (system_id, variant) in _SYNTH_F1:
        return _SYNTH_F1[(system_id, variant)]
    return 0.45 + 0.50 * _frac(system_id, variant, "f1")


def _synth_rate(timing_id: str) -> float:
    if timing_id in _SYNTH_RATE:
        return float(_SYNTH_RATE[timing_id])
    return 500.0 + (_frac(timing_id, "rate") ** 1.5) * 20000.0


def _synth_system_factor(timing_id: str) -> float:
    return 0.95 + 0.10 * _frac(timing_id, "system-factor")


def _synth_write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
        f.write("\n")


def _synth_cell_doc(system_id: str, lang: str, dataset: str,
                    variant: str) -> dict:
    """One per-cell JSON in the format of final_eval.write_cell_json."""
    parts = (system_id, lang, dataset, variant)
    target = _synth_base_f1(system_id, variant)
    target += (_frac(*parts, "cell") - 0.5) * 0.03       # +-0.015 cell noise
    # a per-language difficulty offset SHARED by every system (keyed by the
    # language alone), so per-language rows differ but the paired
    # student-minus-SaT differences keep their intended size
    target += (_frac("langbias", lang) - 0.5) * 0.06
    n_sentences = 600
    n_blocks = (n_sentences + 9) // 10
    tp = 400 + int(_frac(*parts, "tp") * 100)            # 400..499 true pos
    # distribute the total error (fp + fn) so the block sums reproduce the
    # target F1 (f1 = 2 tp / (2 tp + fp + fn)) within integer quantization
    err = max(2, round(2 * tp * (1.0 / max(target, 0.02) - 1.0)))
    fn = max(1, round(err * (0.35 + 0.30 * _frac(*parts, "split"))))
    fp = max(0, err - fn)
    blocks = []
    for b in range(n_blocks):
        blocks.append({
            "block": b,
            "first_sentence": b * 10,
            "n_sentences": min(10, n_sentences - b * 10),
            "tp": tp // n_blocks + (b < tp % n_blocks),
            "fp": fp // n_blocks + (b < fp % n_blocks),
            "fn": fn // n_blocks + (b < fn % n_blocks),
        })
    stp, sfp, sfn = (sum(bl[k] for bl in blocks) for k in ("tp", "fp", "fn"))
    f1 = 2 * stp / (2 * stp + sfp + sfn)
    precision = stp / (stp + sfp)
    recall = stp / (stp + sfn)
    n_chars = 9000 + int(_frac(*parts, "chars") * 9000)
    kind = system_id.split(":", 1)[0]
    doc = {
        "system": (f"tool:{system_id.split(':')[1]}:{system_id.split(':')[2]}"
                   if kind == "tool" else system_id),
        "system_id": system_id,
        "lang": lang,
        "dataset": dataset,
        "variant": variant,
        "threshold": 0.25 if kind in ("fastsat", "wtpsplit", "student") else None,
        "evalset": f"synthetic/evalsets/{lang}/{dataset}__{variant}.jsonl",
        "evalset_sha256": _sha(f"synthetic-evalset:{lang}:{dataset}:{variant}"
                               .encode()),
        "n_sentences": n_sentences,
        "n_chars": n_chars,
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "seconds": round(n_chars / 4000.0, 3),
        "exclude_every_k": 10,
        "block_size": 10,
        "model_files": {"synthetic/model.onnx": {
            "sha256": _sha(f"synthetic-model:{system_id}".encode()),
            "bytes": 123_456_789}},
        "predicted_offsets": [n_chars],
        "blocks": blocks,
        "split": "test",
        "git_commit": "synthetic",
        "command_line": "synthetic placeholder input",
    }
    if kind == "fastsat":
        precision_tok = system_id.rsplit(":", 1)[1]
        doc["model_precision"] = precision_tok
        doc["int8_variant"] = ("perchannel" if precision_tok == "int8pc"
                               else "pertensor" if precision_tok == "int8pt"
                               else None)
        doc["onnx_file"] = f"synthetic/{system_id.replace(':', '_')}.onnx"
    if kind == "tool":
        table = _SYNTH_CONTAM.get(system_id)
        if isinstance(table, dict):
            contamination = table.get(lang, table["_default"])
        else:
            contamination = table or "no contamination note recorded"
        doc.update({
            "tool": system_id.split(":")[1],
            "tool_variant": system_id.split(":")[2],
            "tool_version": system_id.split(":")[3],
            "tool_versions": {system_id.split(":")[1]: system_id.split(":")[3]},
            "tool_env": "synthetic",
            "tool_interpreter": "synthetic",
            "tool_model_files": {},
            "contamination": contamination,
        })
    return doc


def _synth_timing_doc(timing_id: str, threads: int, kind: str,
                      model: str, *, latency: bool) -> dict:
    """One per-config timing JSON in the format of run_timing.py's worker."""
    rate = _synth_rate(timing_id) * (
        1.0 if threads == 1 else 2.0 + _frac(timing_id, "t4f") * 0.7)
    sysf = _synth_system_factor(timing_id)
    onnx_size = 20 + _frac(timing_id, "size") * 420
    load_s = 0.3 + _frac(timing_id, "load") * 2.8
    peak_rss_kb = int((300 + _frac(timing_id, "rss") * 2200) * 1024)
    machine = {"nproc": 8, "model_name": "Synthetic CPU (placeholder)"}
    model_info = {
        "type": {"fastsat": "fastsat", "wtpsplit": "wtpsplit SaT.split",
                 "student": "student", "tool": "tool"}[kind],
        "model": model,
        "onnx": f"synthetic/{timing_id}.onnx",
        "onnx_size_mb": onnx_size,
        "load_s": load_s,
    }
    if latency:
        t100 = 1000.0 * (0.004 + _frac(timing_id, "lat100") * 0.025)
        t1000 = 1000.0 * (0.012 + _frac(timing_id, "lat1000") * 0.090)
        keys = ["prefix100", "prefix1000"]
        per_slice_s = {"prefix100": t100 / 1000.0,
                       "prefix1000": t1000 / 1000.0}
        doc = {
            "id": f"{timing_id}__latency__t{threads}", "kind": kind,
            "model": model, "threads": threads, "reps": 30, "texts": "latency",
            "onnx": "fp32", "machine": machine, "model_info": model_info,
            "chars": 1100, "warmup_perf_s": per_slice_s["prefix100"] * 1.2,
            "reps_perf_s": [per_slice_s[k] for k in keys],
            "median_perf_s": per_slice_s["prefix100"],
            "min_perf_s": per_slice_s["prefix100"] * 0.98,
            "max_perf_s": per_slice_s["prefix100"] * 1.04,
            "chars_per_s_median": None, "chars_per_s_min": None,
            "chars_per_s_max": None,
            "per_slice_median_s": per_slice_s,
            "per_slice_chars": {"prefix100": 100, "prefix1000": 1000},
            "per_script_chars_per_s": {},
            "latency_ms": {k: 1000.0 * per_slice_s[k] for k in keys},
            "suspends": [],
            "gates": [{"label": f"{timing_id} warmup", "waited_s": 0.0,
                       "n_polls": 1, "last_external": 0.1}],
            "peak_rss_kb": peak_rss_kb,
        }
        return doc
    total_chars = sum(c for _l, c in _SYNTH_SLICES)
    slice_s = {}
    slice_chars = {}
    for lang, chars in _SYNTH_SLICES:
        slice_rate = rate * _SYNTH_SCRIPT_FACTOR[_SYNTH_SCRIPT_OF[lang]] * sysf
        key = f"syn-{lang}__clean"
        slice_chars[key] = chars
        slice_s[key] = chars / slice_rate
    per_script: dict[str, float] = {}
    for script in sorted(set(_SYNTH_SCRIPT_OF.values())):
        s_chars = sum(c for l, c in _SYNTH_SLICES
                      if _SYNTH_SCRIPT_OF[l] == script)
        s_time = sum(slice_s[f"syn-{l}__clean"] for l, c in _SYNTH_SLICES
                     if _SYNTH_SCRIPT_OF[l] == script)
        per_script[script] = s_chars / s_time
    median = total_chars / rate
    reps = sorted([median * 1.04, median * 0.97, median * 1.0,
                   median * 1.02, median * 0.99])
    return {
        "id": f"{timing_id}__t{threads}", "kind": kind, "model": model,
        "stride": 256, "batch": 32, "threads": threads, "reps": 5,
        "texts": "bench10clean", "onnx": "fp32", "machine": machine,
        "model_info": model_info, "chars": total_chars,
        "warmup_perf_s": median * 1.1,
        "reps_perf_s": reps,
        "median_perf_s": reps[2],
        "min_perf_s": total_chars / max(reps),
        "max_perf_s": total_chars / min(reps),
        "chars_per_s_median": total_chars / reps[2],
        "chars_per_s_min": total_chars / max(reps),
        "chars_per_s_max": total_chars / min(reps),
        "per_slice_median_s": slice_s,
        "per_slice_chars": slice_chars,
        "per_script_chars_per_s": per_script,
        "latency_ms": None,
        "suspends": [],
        "gates": [{"label": f"{timing_id}__t{threads} warmup", "waited_s": 0.0,
                   "n_polls": 1, "last_external": 0.1}],
        "peak_rss_kb": peak_rss_kb,
    }


def collect_system_specs(config: dict) -> dict:
    """Every system named anywhere in the config, with the timing/latency ids
    and compare files the synthetic tree must provide for it.

    Returns {system_id: {"kind": ..., "timing": id|None, "latency": id|None,
    "model": str}} keyed by system id; tools additionally get "supported".
    """
    systems: dict[str, dict] = {}

    def add(system_id: str, timing: str | None = None,
            latency: str | None = None):
        entry = systems.setdefault(system_id, {"kind": system_id.split(":", 1)[0],
                                               "timing": None, "latency": None})
        if timing:
            entry["timing"] = timing
        if latency:
            entry["latency"] = latency

    for point in config["tables"].get("main", {}).get("points", {}).values():
        for side in ("sat", "student"):
            add(point[side]["system"], timing=point[side]["timing"])
    for row in config["tables"].get("baselines", {}).get("tools", []):
        add(row["system"])
    for row in config["tables"].get("baselines", {}).get("reference", []):
        add(row["system"])
    perlang = config["tables"].get("perlang", {})
    if perlang:
        add(perlang["sat"]["system"])
        add(perlang["student"]["system"])
    for row in config["tables"].get("ablations", {}).get("rows", []):
        for key in ("a", "b"):
            if row.get(key):
                add(row[key])
    for group in config.get("figures", {}).values():
        for row in group.get("groups", {}).values():
            for sysrow in row.get("systems", []):
                add(sysrow["system"], timing=sysrow.get("timing"))
    return systems


def collect_timing_specs(config: dict) -> list[tuple[str, str, str, bool]]:
    """(timing_id, kind, model, has_latency) of every timing config named."""
    timing: dict[str, dict] = {}

    def add(timing_id: str, latency: bool,
            system_id: str | None = None):
        entry = timing.setdefault(timing_id, {"latency": False,
                                              "system": None})
        if latency:
            entry["latency"] = True
        if system_id:
            entry["system"] = system_id

    for point in config["tables"].get("main", {}).get("points", {}).values():
        add(point["sat"]["timing"], False, point["sat"]["system"])
        add(point["student"]["timing"], False, point["student"]["system"])
    for row in config["tables"].get("speed", {}).get("systems", []):
        add(row["timing"], False)
        if row.get("latency"):
            add(row["latency"], True)
    for group in config.get("figures", {}).values():
        for grow in group.get("groups", {}).values():
            for sysrow in grow.get("systems", []):
                if sysrow.get("timing"):
                    add(sysrow["timing"], False, sysrow["system"])
    out = []
    for timing_id, entry in timing.items():
        system_id = entry["system"] or ""
        if system_id and ":" in system_id:
            kind = system_id.split(":", 1)[0]
            model = system_id.split(":", 1)[1]
        else:
            parts = timing_id.split("__")
            kind = parts[0]
            model = parts[1] if len(parts) > 1 else timing_id
        out.append((timing_id, kind, model, entry["latency"]))
    return out


def collect_compares(config: dict) -> list[tuple[str, str, str]]:
    """(compare file name, system id of a, system id of b) named in the config."""
    out = []
    for point in config["tables"].get("main", {}).get("points", {}).values():
        out.append((point["compare"], point["student"]["system"],
                    point["sat"]["system"]))
    for row in config["tables"].get("ablations", {}).get("rows", []):
        out.append((row["compare"], row["a"], row["b"]))
    seen = set()
    unique = []
    for item in out:
        if item[0] not in seen:
            seen.add(item[0])
            unique.append(item)
    return unique


def write_synthetic_inputs(dest: Path, config: dict) -> Path:
    """Write the synthetic placeholder results tree under dest.

    Layout (mirrors the real result layout so the readers are identical):
      cells/<system_id>/<lang>/<dataset>__<variant>.json
      cells/<system_id with ':'->'_'>.coverage.json     (tool systems)
      compare/<name>.json
      timing/<timing_id>__t<threads>.json (throughput; __latency__ for latency)
    """
    syn = config["inputs"]["synthetic"]
    langs = list(syn["langs"])
    datasets = list(syn.get("datasets") or config["datasets"])
    variants = list(syn.get("variants") or VARIANTS)
    threads = (config["threads"]["one"], config["threads"]["all_cores"])

    for system_id in sorted(collect_system_specs(config)):
        kind = system_id.split(":", 1)[0]
        supported = langs
        if kind == "tool":
            support_set = set(_SYNTH_TOOL_SUPPORT.get(system_id, langs[:5]))
            # supported languages of the benchmark only, as run_eval.py
            # computes them (fe.tool_supported_langs intersects LANGS_85)
            supported = [l for l in langs if l in support_set]
            coverage = {
                "system_id": system_id,
                "spec": system_id,
                "tool": system_id.split(":")[1],
                "variant": system_id.split(":")[2],
                "tool_version": system_id.split(":")[3],
                "tool_versions": {system_id.split(":")[1]:
                                  system_id.split(":")[3]},
                "venv": "synthetic",
                "interpreter": "synthetic",
                "benchmark_langs": langs,
                "supported": supported,
                "not_supported": [l for l in langs if l not in supported],
                "requested": langs,
            }
            _synth_write_json(
                dest / "cells" / f"{system_id.replace(':', '_')}.coverage.json",
                coverage)
        for lang in supported:
            for dataset in datasets:
                for variant in variants:
                    _synth_write_json(
                        dest / "cells" / system_id / lang
                        / f"{dataset}__{variant}.json",
                        _synth_cell_doc(system_id, lang, dataset, variant))

    for timing_id, kind, model, has_latency in collect_timing_specs(config):
        if timing_id.endswith("__latency"):
            # a latency configuration id (run_timing.py: <timing>__latency__t1)
            _synth_write_json(
                dest / "timing" / f"{timing_id}__t1.json",
                _synth_timing_doc(timing_id, 1, kind, model, latency=True))
            continue
        for t in threads:
            _synth_write_json(
                dest / "timing" / f"{timing_id}__t{t}.json",
                _synth_timing_doc(timing_id, t, kind, model, latency=False))
        if has_latency:
            _synth_write_json(
                dest / "timing" / f"{timing_id}__latency__t1.json",
                _synth_timing_doc(timing_id, 1, kind, model, latency=True))

    for name, a, b in collect_compares(config):
        _synth_write_json(dest / "compare" / name,
                          _synth_compare_doc(dest / "cells", name, a, b,
                                             config))
    return dest


def _synth_compare_doc(cells_root: Path, name: str, a: str, b: str,
                       config: dict) -> dict:
    """One compare JSON in the exact output format of
    scripts/final_eval/compare.py (key for key, in the order its main()
    writes them, so the placeholder tables exercise the real shape):
    compared_langs/n_compared_langs/partial from the grids actually
    present for both systems (never the requested list), provenance (the
    sorted git commits and the one threshold per system), per-variant
    cells/compared_grid/missing_cells, a per-variant seed of --seed plus
    the variant's index in (clean, corrupted), and the overall claim,
    emitted exactly as compare.py emits it.  Macros and CIs are computed
    from the synthetic cells (so cells and compare agree)."""
    if not a or not b:
        raise ValueError(
            f"the synthetic tree cannot provide compare file {name!r}: the "
            "config must name the two systems it compares (a and b)")
    syn = config["inputs"]["synthetic"]
    langs = list(syn["langs"])
    datasets = list(syn.get("datasets") or config["datasets"])
    variants = list(syn.get("variants") or VARIANTS)
    cells_a = _load_cells_unlogged(cells_root, a, langs, datasets, variants)
    cells_b = _load_cells_unlogged(cells_root, b, langs, datasets, variants)
    # the (lang, dataset) grids actually present for both systems, per
    # variant, and the cells missing on either side (compare.py computes
    # the same grid intersection before it bootstraps)
    grids = {}
    missing = {}
    for variant in variants:
        ga = {(l, d) for (l, d, v) in cells_a if v == variant}
        gb = {(l, d) for (l, d, v) in cells_b if v == variant}
        grids[variant] = sorted(ga & gb)
        missing[variant] = {
            "present_only_for_a": [list(k) for k in sorted(ga - gb)],
            "present_only_for_b": [list(k) for k in sorted(gb - ga)],
        }
    # the compared languages come from the grids, not from the config
    compared_langs = sorted({l for v in variants for (l, d) in grids[v]})
    partial = set(compared_langs) != set(langs)
    if partial:
        absent = [l for l in langs if l not in set(compared_langs)]
        raise ValueError(
            f"cannot build the synthetic compare {name!r}: only "
            f"{len(compared_langs)} of the {len(langs)} configured "
            "languages have cells for both systems ("
            + ", ".join(absent) + "); compare.py refuses such a grid "
            "without --allow-partial, and the synthetic tree refuses it "
            "too (give both systems a complete cell grid)")
    # provenance per system: the sorted git commits and the ONE threshold
    # across all its cells (compare.py refuses mixed thresholds)
    provenance = {}
    for sid, cells in ((a, cells_a), (b, cells_b)):
        commits = sorted({c.get("git_commit") for c in cells.values()},
                         key=lambda v: (v is None, str(v)))
        thresholds = {c.get("threshold") for c in cells.values()}
        if len(thresholds) > 1:
            raise ValueError(
                f"cannot build the synthetic compare {name!r}: system "
                f"{sid!r} has {len(thresholds)} different thresholds "
                "across its cells (compare.py requires one threshold per "
                "system)")
        provenance[sid] = {
            "git_commits": commits,
            "threshold": next(iter(thresholds)) if len(thresholds) == 1
            else None,
        }
    variants_out = {}
    for variant in variants:
        macro_a = _aggregate(cells_a, langs, datasets, variant)
        macro_b = _aggregate(cells_b, langs, datasets, variant)
        if macro_a is None or macro_b is None:
            missing_sys = a if macro_a is None else b
            raise ValueError(
                f"cannot build the synthetic compare {name!r}: system "
                f"{missing_sys!r} has no cells for variant {variant!r}")
        point = macro_a - macro_b
        w = 0.0004 + 0.06 * abs(point)
        margin = -0.5 if variant == "clean" else -1.0
        common = sorted(k for k in cells_a
                        if k in cells_b and k[2] == variant)
        per_language = {}
        for lang in langs:
            pl_a = _aggregate(cells_a, [lang], datasets, variant)
            pl_b = _aggregate(cells_b, [lang], datasets, variant)
            if pl_a is None or pl_b is None:
                continue
            d = pl_a - pl_b
            pw = 0.0002 + 0.05 * abs(d)
            per_language[lang] = {
                "macro_a": pl_a, "macro_b": pl_b, "point": d,
                "ci_low": d - pw, "ci_high": d + pw,
                "datasets": [d for (l, d) in grids[variant] if l == lang],
            }
        variants_out[variant] = {
            "macro_a": macro_a, "macro_b": macro_b, "point": point,
            "ci_low": point - w, "ci_high": point + w,
            "n_resamples": 10000,
            "seed": SYNTH_COMPARE_SEED + VARIANTS.index(variant),
            "cells": [list(k) for k in common],
            "compared_grid": [list(k) for k in grids[variant]],
            "missing_cells": missing[variant],
            "margin_points": margin,
            "verdict": ("NON-INFERIOR" if (point - w) * 100 > margin
                        else "NOT NON-INFERIOR"),
            "per_language": per_language,
        }
    # the overall claim needs BOTH variants, exactly as compare.py emits it
    claim = None
    if {"clean", "corrupted"} <= set(variants_out):
        claim = ("NON-INFERIOR"
                 if all(v["verdict"] == "NON-INFERIOR"
                        for v in variants_out.values())
                 else "NOT SHOWN")
    return {
        "a": a, "b": b, "split": "test", "n_resamples": 10000,
        "seed": SYNTH_COMPARE_SEED,
        "margins": {"clean": -0.5, "corrupted": -1.0},
        "results_root": "synthetic/cells",
        "langs": langs,
        "langs_source": "explicit --langs list",
        "datasets": datasets,
        "allow_partial": False,
        "compared_langs": compared_langs,
        "n_compared_langs": len(compared_langs),
        "partial": partial,
        "provenance": provenance,
        "variants": variants_out,
        "seconds": 12.3,
        "claim": claim,
    }


# ----------------------------------------------------------------- input tree


class Inputs:
    """The resolved result files the tables read, plus the log of every file
    read (for the generated tables' input comments)."""

    def __init__(self, cells_root: Path, compare_dir: Path, timing_dir: Path,
                 synthetic: bool, seed: int | None, root: Path,
                 tree: Path | None = None):
        self.cells_root = cells_root
        self.compare_dir = compare_dir
        self.timing_dir = timing_dir
        self.synthetic = synthetic
        self.seed = seed
        self.root = root
        self.tree = tree
        self.log: list[tuple[str, str]] = []   # (name, sha256), deduplicated

    # -- naming and logging ----------------------------------------------
    def _name(self, tag: str, path: Path) -> str:
        """How an input file is named in the generated tables' header:
        tree-relative ('cells/<system>/<lang>/<cell>.json') for the synthetic
        placeholder tree, repo-relative for the real result files."""
        if self.synthetic and self.tree is not None:
            return path.resolve().relative_to(self.tree.resolve()).as_posix()
        try:
            return path.resolve().relative_to(self.root.resolve()).as_posix()
        except ValueError:
            return str(path)

    def _read_json(self, path: Path, name: str):
        try:
            raw = path.read_bytes()
        except FileNotFoundError:
            raise ValueError(f"result file not found: {name}") from None
        entry = (name, _sha(raw))
        if entry not in self.log:
            self.log.append(entry)
        return json.loads(raw)

    # -- readers ---------------------------------------------------------
    def cell(self, system_id: str, lang: str, dataset: str,
             variant: str) -> dict | None:
        path = self.cells_root / system_id / lang / f"{dataset}__{variant}.json"
        if not path.is_file():
            return None
        name = self._name("cells", path)
        doc = self._read_json(path, name)
        self._check(doc, "system_id", system_id, name)
        return doc

    def coverage(self, system_id: str) -> dict:
        path = self.cells_root / f"{system_id.replace(':', '_')}.coverage.json"
        name = self._name("cells", path)
        doc = self._read_json(path, name)
        self._check(doc, "system_id", system_id, name)
        return doc

    def compare(self, name: str) -> dict:
        path = self.compare_dir / name
        return self._read_json(path, self._name("compare", path))

    def timing(self, timing_id: str, threads: int) -> dict:
        path = self.timing_dir / f"{timing_id}__t{threads}.json"
        return self._read_json(path, self._name("timing", path))

    def timing_latency(self, latency_id: str, threads: int) -> dict:
        path = self.timing_dir / f"{latency_id}__t{threads}.json"
        return self._read_json(path, self._name("timing", path))

    @staticmethod
    def _check(doc: dict, key: str, expected: str, name: str) -> None:
        if doc.get(key) != expected:
            raise ValueError(
                f"{name}: {key} is {doc.get(key)!r}, expected {expected!r} "
                "(the config names a different system than the tree holds)")


def resolve_inputs(config: dict, root: Path, workdir: Path) -> Inputs:
    """Materialize the input tree: synthetic (written under workdir, seeded)
    or the committed result files named by the config."""
    validate_config(config)
    kind = config["inputs"]["kind"]
    if kind == "synthetic":
        dest = workdir / "synthetic"
        if not (dest / "cells").is_dir():
            write_synthetic_inputs(dest, config)
        return Inputs(dest / "cells", dest / "compare", dest / "timing",
                      synthetic=True,
                      seed=config["inputs"]["synthetic"]["seed"],
                      root=root, tree=dest)
    res = config["inputs"]["results"]
    cells_root = root / res["cells_root"]
    compare_dir = root / res["compare_dir"]
    timing_dir = root / res["timing_dir"]
    for label, p in (("cells_root", cells_root), ("compare_dir", compare_dir),
                     ("timing_dir", timing_dir)):
        if not p.is_dir():
            raise ValueError(f"inputs.results.{label} is not a directory: {p}")
    return Inputs(cells_root, compare_dir, timing_dir, synthetic=False,
                  seed=None, root=root)


def _load_cells_unlogged(cells_root: Path, system_id: str, langs, datasets,
                         variants) -> dict:
    """Cells without logging (used by the synthetic compare generator)."""
    cells = {}
    for lang in langs:
        for ds in datasets:
            for v in variants:
                p = (cells_root / system_id / lang / f"{ds}__{v}.json")
                if p.is_file():
                    cells[(lang, ds, v)] = json.loads(
                        p.read_text(encoding="utf-8"))
    return cells


def read_cells(inputs: Inputs, system_id: str, langs, datasets,
               variants) -> dict:
    """{(lang, dataset, variant): cell doc} for the system, every file read
    logged; missing files are simply absent (tools are not scored on
    languages they do not support)."""
    cells = {}
    for lang in langs:
        for ds in datasets:
            for v in variants:
                doc = inputs.cell(system_id, lang, ds, v)
                if doc is not None:
                    cells[(lang, ds, v)] = doc
    return cells


def _aggregate(cells: dict, langs, datasets, variant) -> float | None:
    """SaT's aggregation: per-language mean over the datasets present, macro
    over the languages with at least one cell (sateval.per_language_score /
    macro_average, as scripts/final_eval/compare.py applies it)."""
    per_lang = []
    for lang in langs:
        vals = [cells[(lang, ds, variant)]["f1"]
                for ds in datasets if (lang, ds, variant) in cells]
        if vals:
            per_lang.append(sum(vals) / len(vals))
    if not per_lang:
        return None
    return sum(per_lang) / len(per_lang)


def macro_f1(inputs: Inputs, system_id: str, langs, datasets,
             variants) -> dict:
    """{variant: macro F1 fraction or None} of a system over its cells."""
    cells = read_cells(inputs, system_id, langs, datasets, variants)
    return {v: _aggregate(cells, langs, datasets, v) for v in variants}


# ------------------------------------------------------------------- tables


def _header(table: str, inputs: Inputs, extra: list[str] | None = None) -> str:
    """The comment header every table file starts with: generator, table
    name, SYNTHETIC marker (if any), and every input file with its sha256."""
    lines = ["% " + "=" * 75,
             "% GENERATED FILE -- DO NOT EDIT BY HAND.",
             f"% Table {table!r} generated by scripts/paper/make_tables.py "
             "from the inputs named in paper/generated.json.",
             "% Regenerate with: python scripts/paper/make_tables.py"]
    if inputs.synthetic:
        lines += [
            "% SYNTHETIC PLACEHOLDER -- built from the synthetic placeholder "
            f"tree (seed {inputs.seed}); these are NOT results.",
            "% Switch inputs.kind to \"results\" in paper/generated.json when "
            "the real result files exist.",
        ]
    if extra:
        lines += [f"% {e}" for e in extra]
    if inputs.log:
        lines.append("% Inputs (name, sha256):")
        lines += [f"%   {name}  sha256={sha}" for name, sha in inputs.log]
    lines.append("% " + "=" * 75)
    return "\n".join(lines)


# -- main table ------------------------------------------------------------


def _require(mapping: dict, keys: tuple, where: str) -> None:
    """Fail with a precise message if a config entry misses required keys."""
    if not isinstance(mapping, dict):
        raise ValueError(f"{where}: expected a mapping, got {type(mapping).__name__}")
    for key in keys:
        if key not in mapping:
            raise ValueError(f"{where}: misses required key {key!r}")


def _validate_main(cfg: dict) -> None:
    _require(cfg, ("points",), "config tables.main")
    if not cfg["points"]:
        raise ValueError("config tables.main.points is empty")
    for name, point in cfg["points"].items():
        for side in ("sat", "student"):
            _require(point, (side,), f"config tables.main.points.{name}")
            _require(point[side], ("system", "timing"),
                     f"config tables.main.points.{name}.{side}")
        _require(point, ("compare",), f"config tables.main.points.{name}")


def _validate_speed(cfg: dict) -> None:
    _require(cfg, ("systems",), "config tables.speed")
    if not cfg["systems"]:
        raise ValueError("config tables.speed.systems is empty")
    for i, row in enumerate(cfg["systems"]):
        _require(row, ("timing",), f"config tables.speed.systems[{i}]")


def _validate_baselines(cfg: dict) -> None:
    _require(cfg, ("tools",), "config tables.baselines")
    if not cfg["tools"]:
        raise ValueError("config tables.baselines.tools is empty")
    for i, row in enumerate(cfg["tools"]):
        _require(row, ("system",), f"config tables.baselines.tools[{i}]")
    for i, row in enumerate(cfg.get("reference", [])):
        _require(row, ("system",), f"config tables.baselines.reference[{i}]")


def _validate_perlang(cfg: dict) -> None:
    for side in ("sat", "student"):
        _require(cfg, (side,), "config tables.perlang")
        _require(cfg[side], ("system",), f"config tables.perlang.{side}")
    _require(cfg, ("langs",), "config tables.perlang")
    if not cfg["langs"]:
        raise ValueError("config tables.perlang.langs is empty")


def _validate_ablations(cfg: dict) -> None:
    _require(cfg, ("rows",), "config tables.ablations")
    if not cfg["rows"]:
        raise ValueError("config tables.ablations.rows is empty")
    for i, row in enumerate(cfg["rows"]):
        _require(row, ("compare",), f"config tables.ablations.rows[{i}]")


def _validate_repro(cfg: dict) -> None:
    _require(cfg, ("mosesne", "sacrene", "model"), "config tables.repro")
    for key in ("mosesne", "sacrene"):
        if not isinstance(cfg[key], str) or not cfg[key]:
            raise ValueError(f"config tables.repro.{key} must be a "
                             "non-empty path of a committed compare file")
    if not isinstance(cfg["model"], str) or not cfg["model"]:
        raise ValueError("config tables.repro.model must be a non-empty "
                         "model name")


TABLE_VALIDATORS = {
    "main": _validate_main,
    "speed": _validate_speed,
    "baselines": _validate_baselines,
    "perlang": _validate_perlang,
    "ablations": _validate_ablations,
    "repro": _validate_repro,
}


def compare_lang_count(cmp_doc: dict, name: str, *, allow_partial: bool) -> int:
    """The number of compared languages of a compare JSON: n_compared_langs
    (compared_langs), NEVER len(langs) -- 'langs' is the REQUESTED list.
    A partial comparison (partial: true, written when compare.py needed
    --allow-partial) is an error naming the file unless the config entry
    for it sets allow_partial: true."""
    n = cmp_doc.get("n_compared_langs")
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise ValueError(
            f"{name}: the compare JSON has no integer n_compared_langs "
            "(expected the output of scripts/final_eval/compare.py, which "
            "records the languages actually compared; the requested list "
            "'langs' is never a language count)")
    if cmp_doc.get("partial") and not allow_partial:
        raise ValueError(
            f"{name}: partial comparison -- only {n} of the "
            f"{len(cmp_doc.get('langs') or [])} requested languages have "
            "cells for both systems (compare.py was run with "
            "--allow-partial); refusing to build a table from it (set "
            "allow_partial: true for this entry to show the compared "
            "languages with a dagger)")
    return n


def compare_claim(cmp_doc: dict, name: str) -> str:
    """The overall claim of a compare JSON, copied verbatim; null (compare.py
    writes it only when BOTH the clean and the corrupted variant were
    compared) is an error for the main table, which states the overall
    verdict -- it must not be recomputed from the per-variant verdicts."""
    claim = cmp_doc.get("claim")
    if claim not in ("NON-INFERIOR", "NOT SHOWN"):
        raise ValueError(
            f"{name}: the overall claim is {claim!r}; the main table needs "
            "the compare JSON's overall claim (NON-INFERIOR or NOT SHOWN), "
            "which scripts/final_eval/compare.py writes only when BOTH the "
            "clean and the corrupted variant were compared -- re-run it "
            "with both variants")
    return claim


def build_main(cfg: dict, inputs: Inputs, config: dict) -> str:
    """Main table (full width): per operating point, the SaT reference and
    the student; macro F1 clean/noisy over the compared languages
    (n_compared_langs of the compare JSON, never the requested list); the
    student-minus-SaT difference with its 95% CI, the per-variant
    non-inferiority verdicts and the overall claim, all copied from the
    compare JSON; the throughput speed-up at 1 thread and all cores from the
    timing JSONs."""
    threads_one = config["threads"]["one"]
    threads_all = config["threads"]["all_cores"]
    blocks = []
    margins_used = {}
    n_langs = None
    any_partial = False
    for point_name, point in cfg["points"].items():
        cmp_doc = inputs.compare(point["compare"])
        for side, key in (("student", "a"), ("sat", "b")):
            if cmp_doc.get(key) != point[side]["system"]:
                raise ValueError(
                    f"{point['compare']}: compares {cmp_doc.get(key)!r}, "
                    f"config says the {side} is {point[side]['system']!r}")
        n_cmp = compare_lang_count(
            cmp_doc, point["compare"],
            allow_partial=bool(point.get("allow_partial")))
        claim = compare_claim(cmp_doc, point["compare"])
        if n_langs is None:
            n_langs = n_cmp
        elif n_cmp != n_langs:
            raise ValueError(
                f"{point['compare']}: compares {n_cmp} languages, but an "
                f"earlier point of this table compares {n_langs}; the "
                "caption states one compared-language count for the whole "
                "table")
        any_partial = any_partial or bool(cmp_doc.get("partial"))
        sat_label = point["sat"].get("label") or point["sat"]["system"]
        stu_label = point["student"].get("label") or point["student"]["system"]
        sat1 = inputs.timing(point["sat"]["timing"], threads_one)
        sat4 = inputs.timing(point["sat"]["timing"], threads_all)
        stu1 = inputs.timing(point["student"]["timing"], threads_one)
        stu4 = inputs.timing(point["student"]["timing"], threads_all)

        def cps(doc):
            return float(doc["chars_per_s_median"])

        clean = cmp_doc["variants"]["clean"]
        noisy = cmp_doc["variants"]["corrupted"]
        margins_used = {"clean": clean["margin_points"],
                        "corrupted": noisy["margin_points"]}
        sat_row = (
            f"\\multirow{{2}}{{*}}{{{tex_escape(point_name)}}} & "
            f"{tex_escape(sat_label)} & {fmt_f1(clean['macro_b'])} & "
            f"{fmt_f1(noisy['macro_b'])} & -- & -- & -- & -- & -- & -- "
            "& -- \\\\")
        stu_row = (
            f" & {tex_escape(stu_label)} & {fmt_f1(clean['macro_a'])} & "
            f"{fmt_f1(noisy['macro_a'])} & "
            f"{fmt_diff_ci(clean['point'], clean['ci_low'], clean['ci_high'])} & "
            f"{fmt_diff_ci(noisy['point'], noisy['ci_low'], noisy['ci_high'])} & "
            f"{fmt_verdict(clean['verdict'])} & {fmt_verdict(noisy['verdict'])} & "
            f"{fmt_claim(claim)} & "
            f"{fmt_speedup(cps(stu1) / cps(sat1))} & "
            f"{fmt_speedup(cps(stu4) / cps(sat4))} \\\\")
        blocks.append("\n".join([sat_row, stu_row]))
    margin_clean = margins_used["clean"]
    margin_noisy = margins_used["corrupted"]
    synthetic_note = ("\\textbf{Synthetic placeholder} --- not results. "
                      if inputs.synthetic else "")
    if any_partial:
        langs_note = f"{n_langs}$^{{\\dagger}}$-language"
        partial_note = (" A dagger marks a partial comparison: only the "
                        f"{n_langs} languages with cells for both systems "
                        "were compared (compare.py --allow-partial), not "
                        "all requested languages.")
    else:
        langs_note = (f"{n_langs}-language" if n_langs else "main-table")
        partial_note = ""
    body = "\n".join([
        _header("main", inputs),
        "\\begin{table*}[t]",
        "\\centering",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{2.5pt}",
        "\\begin{tabular}{llrrrrrrrrr}",
        "\\toprule",
        " & & \\multicolumn{2}{c}{Macro F1} & "
        "\\multicolumn{2}{c}{$\\Delta$ student $-$ SaT [95\\% CI]} & "
        "\\multicolumn{2}{c}{Non-inf.} & Overall & "
        "\\multicolumn{2}{c}{Speed-up ($\\times$)} \\\\",
        "\\cmidrule(lr){3-4} \\cmidrule(lr){5-6} "
        "\\cmidrule(lr){7-8} \\cmidrule(lr){10-11}",
        "Point & System & Clean & Noisy & Clean & Noisy & Clean & Noisy & "
        f"Overall & 1\\,thread & {threads_all}\\,threads \\\\",
        "\\midrule",
        "\n\\midrule\n".join(blocks),
        "\\bottomrule",
        "\\end{tabular}",
        "\\caption{" + synthetic_note +
        f"Macro F1 ({langs_note} main-table macro; per-language mean over "
        "the datasets, macro over languages) on the clean and noisy "
        "(corrupted) variants of SaT's benchmark. $\\Delta$ is the student "
        "minus the SaT reference with its 95\\% confidence interval from a "
        "paired bootstrap over blocks of ten sentences. "
        "The Non-inf.\\ columns give that bootstrap's verdict per variant: "
        "yes iff the lower bound of the confidence interval exceeds the "
        "margin of "
        f"{fmt_margin(margin_clean)} points on clean and "
        f"{fmt_margin(margin_noisy)} points on noisy text. Overall gives "
        "the comparison's overall claim (yes: NON-INFERIOR; no: NOT "
        "SHOWN), which is emitted only when both variants were compared. "
        "Speed-up is end-to-end throughput (characters per second) "
        "relative to the SaT reference at 1 thread and at all cores "
        f"({threads_all} threads). Differences, confidence intervals, "
        "verdicts, the overall claim and margins are copied from the "
        "paired-bootstrap output, never recomputed."
        + partial_note + "}",
        "\\label{tab:main}",
        "\\end{table*}",
        "",
    ])
    return body


# -- speed table ------------------------------------------------------------


def build_speed(cfg: dict, inputs: Inputs, config: dict) -> str:
    """Speed table (column): per system, end-to-end chars/s at 1 and all
    cores, per-script rates, 100- and 1,000-character latency, peak RSS,
    model size and load time -- all from the per-config timing JSONs."""
    threads_one = config["threads"]["one"]
    threads_all = config["threads"]["all_cores"]
    script_order = config.get("script_order", ["Latin", "Cyrillic",
                                              "Devanagari", "Hangul", "CJK"])
    systems = []
    for row in cfg["systems"]:
        t1 = inputs.timing(row["timing"], threads_one)
        tall = inputs.timing(row["timing"], threads_all)
        lat = (inputs.timing_latency(row["latency"], threads_one)
               if row.get("latency") else None)
        systems.append((row.get("label") or row["timing"], t1, tall, lat))
    head = " & ".join(tex_escape(label) for label, *_ in systems)

    def per_system(getter, default="--"):
        return " & ".join(getter(s) if getter(s) is not None else default
                          for s in systems)

    def chars_at(s):
        return fmt_chars(s[1]["chars_per_s_median"])

    def chars_all_at(s):
        return fmt_chars(s[2]["chars_per_s_median"])

    script_names = [sc for sc in script_order
                    if any(sc in s[1].get("per_script_chars_per_s", {})
                           for s in systems)]

    def script_rate(script):
        def get(s):
            v = s[1].get("per_script_chars_per_s", {}).get(script)
            return fmt_chars(v) if v is not None else None
        return get

    def lat100(s):
        return fmt_ms(s[3]["latency_ms"]["prefix100"]) if s[3] else None

    def lat1000(s):
        return fmt_ms(s[3]["latency_ms"]["prefix1000"]) if s[3] else None

    def rss(s):
        return fmt_rss_mb(s[1]["peak_rss_kb"])

    def size(s):
        return fmt_mb(s[1]["model_info"]["onnx_size_mb"])

    def load(s):
        return fmt_seconds(s[1]["model_info"]["load_s"])

    rows = [
        (f"chars/s ({threads_one} thread)", per_system(chars_at)),
        (f"chars/s ({threads_all} threads)", per_system(chars_all_at)),
    ]
    rows += [(f"{sc} (chars/s)", per_system(script_rate(sc)))
             for sc in script_names]
    rows += [
        ("Latency 100 chars (ms)", per_system(lat100)),
        ("Latency 1{,}000 chars (ms)", per_system(lat1000)),
        ("Peak RSS (MB)", per_system(rss)),
        ("Model size (MB)", per_system(size)),
        ("Load time (s)", per_system(load)),
    ]
    synthetic_note = ("\\textbf{Synthetic placeholder} --- not results. "
                      if inputs.synthetic else "")
    body = "\n".join([
        _header("speed", inputs),
        "\\begin{table}[t]",
        "\\centering",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{3pt}",
        f"\\begin{{tabular}}{{l{'r' * len(systems)}}}",
        "\\toprule",
        f"Measure & {head} \\\\",
        "\\midrule",
        "\n".join(f"{name} & {vals} \\\\" for name, vals in rows),
        "\\bottomrule",
        "\\end{tabular}",
        "\\caption{" + synthetic_note +
        "End-to-end throughput and cost per system: characters per second "
        "(median of five repetitions after warm-up) at 1 thread and at all "
        f"cores ({threads_all} threads); per-script rates and all remaining "
        "measures at 1 thread; single-string latency (median of 30 calls "
        "on a 100- and a 1{,}000-character prefix); peak resident set "
        "size of the worker process; ONNX model size; and model load time "
        "in a fresh process. From the per-configuration timing JSONs of "
        "the speed protocol (idle machine, one process per "
        "configuration).}",
        "\\label{tab:speed}",
        "\\end{table}",
        "",
    ])
    return body


# -- baselines table ---------------------------------------------------------


def build_baselines(cfg: dict, inputs: Inputs, config: dict) -> str:
    """Baselines table (column): per common tool, the macro F1 on clean and
    noisy over the languages the tool supports, the number of supported
    languages (coverage JSON) and a marker for tools whose models were
    trained on the test treebanks (the cell JSON's contamination field)."""
    datasets = config["datasets"]
    rows = []
    ref_rows = []
    n_bench = None
    for row in cfg["tools"]:
        system_id = row["system"]
        cov = inputs.coverage(system_id)
        supported = [l for l in cov["supported"]]
        n_bench = len(cov.get("benchmark_langs", [])) or n_bench
        cells = read_cells(inputs, system_id, supported, datasets, VARIANTS)
        f1s = {v: _aggregate(cells, supported, datasets, v) for v in VARIANTS}
        contaminated = any(
            CONTAMINATION_MARKER in doc.get("contamination", "")
            for doc in cells.values())
        rows.append((row.get("label") or system_id, len(supported),
                     f1s["clean"], f1s["corrupted"],
                     "$\\dagger$" if contaminated else ""))
    for row in cfg.get("reference", []):
        system_id = row["system"]
        cells = read_cells(inputs, system_id,
                           sorted({k[0] for k in
                                   _iter_langs(inputs, system_id)}),
                           datasets, VARIANTS)
        langs_used = sorted({k[0] for k in cells})
        f1s = {v: _aggregate(cells, langs_used, datasets, v) for v in VARIANTS}
        ref_rows.append((row.get("label") or system_id, len(langs_used),
                         f1s["clean"], f1s["corrupted"], ""))

    def render(rows_, italic=False):
        out = []
        for label, nlangs, clean, noisy, marker in rows_:
            clean_s = fmt_f1(clean) if clean is not None else "--"
            noisy_s = fmt_f1(noisy) if noisy is not None else "--"
            name = (f"\\emph{{{tex_escape(label)}}}" if italic
                    else tex_escape(label))
            out.append(f"{name} & {make_numbers.fmt_int(nlangs)} & "
                       f"{clean_s} & {noisy_s} & {marker} \\\\")
        return out

    synthetic_note = ("\\textbf{Synthetic placeholder} --- not results. "
                      if inputs.synthetic else "")
    bench_note = (f"{n_bench}-language" if n_bench else "")
    lines = [
        _header("baselines", inputs),
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\begin{tabular}{lrrrc}",
        "\\toprule",
        "Tool & Langs & Clean & Noisy & UD \\\\",
        "\\midrule",
    ]
    lines += render(rows)
    if ref_rows:
        lines += ["\\midrule",
                  "\\multicolumn{5}{l}{\\emph{Reference systems}} \\\\"]
        lines += render(ref_rows, italic=True)
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\caption{" + synthetic_note +
        "Macro F1 of the common tools on the clean and noisy (corrupted) "
        "variants, computed over the languages each tool supports (Langs: "
        f"supported languages of the {bench_note} benchmark; a tool is never "
        "scored as zero on a language it does not support). "
        "$\\dagger$ marks tools whose models were trained on the test "
        "treebanks, from the contamination field recorded in each cell "
        "(see Appendix~\\ref{app:baselines}); their scores are not "
        "comparable. Reference systems in italics.}",
        "\\label{tab:baselines}",
        "\\end{table}",
        "",
    ]
    return "\n".join(lines)


def _iter_langs(inputs: Inputs, system_id: str):
    """Yield the (lang, dataset, variant) keys present for the system
    (directory listing; a language set is not always known in advance)."""
    base = inputs.cells_root / system_id
    if not base.is_dir():
        return
    for langdir in sorted(base.iterdir()):
        if not langdir.is_dir():
            continue
        for cell in sorted(langdir.glob("*.json")):
            name = cell.stem  # <dataset>__<variant>
            dataset, _, variant = name.partition("__")
            yield (langdir.name, dataset, variant)


# -- per-language table (appendix, longtable) -------------------------------


def build_perlang(cfg: dict, inputs: Inputs, config: dict) -> str:
    """Per-language table (appendix, longtable): per language and dataset,
    SaT vs student F1 on the clean and noisy variants; the five languages
    without spaces in a separate block at the end."""
    datasets = config["datasets"]
    no_space = list(config.get("no_space_langs", ["zh", "ja", "th", "km", "my"]))
    langs = list(cfg["langs"])
    sat_id = cfg["sat"]["system"]
    stu_id = cfg["student"]["system"]
    sat_label = cfg["sat"].get("label") or "SaT"
    stu_label = cfg["student"].get("label") or "Student"

    def cell_or(inputs_, system_id, lang, ds, v):
        doc = inputs_.cell(system_id, lang, ds, v)
        return fmt_f1(doc["f1"]) if doc is not None else "--"

    def lang_rows(lang_list):
        out = []
        for lang in lang_list:
            for ds in datasets:
                out.append(
                    f"{tex_escape(lang)} & {tex_escape(ds)} & "
                    f"{cell_or(inputs, sat_id, lang, ds, 'clean')} & "
                    f"{cell_or(inputs, stu_id, lang, ds, 'clean')} & "
                    f"{cell_or(inputs, sat_id, lang, ds, 'corrupted')} & "
                    f"{cell_or(inputs, stu_id, lang, ds, 'corrupted')} \\\\")
        return out

    spaced = [l for l in langs if l not in no_space]
    unspaced = [l for l in langs if l in no_space]
    header_cells = (f"Lang & Dataset & {tex_escape(sat_label)} & "
                   f"{tex_escape(stu_label)} & {tex_escape(sat_label)} & "
                   f"{tex_escape(stu_label)}")
    header = (f"{header_cells} \\\\")
    synthetic_note = ("\\textbf{Synthetic placeholder} --- not results. "
                      if inputs.synthetic else "")
    # read every cell BEFORE the header is rendered, so the input log the
    # header lists is complete
    spaced_rows = lang_rows(spaced)
    unspaced_rows = lang_rows(unspaced) if unspaced else []
    lines = [
        _header("perlang", inputs),
        "\\begin{longtable}{llrrrr}",
        "\\caption{" + synthetic_note +
        "Per-language, per-dataset boundary F1 of the SaT reference and the "
        "student, on the clean and the noisy (corrupted) variant. The five "
        "languages without spaces are reported in a separate block at the "
        "end. A missing cell is shown as --.\\label{tab:perlang}}"
        "\\\\",
        "\\toprule",
        " & & \\multicolumn{2}{c}{Clean} & \\multicolumn{2}{c}{Noisy} \\\\",
        "\\cmidrule(lr){3-4} \\cmidrule(lr){5-6}",
        f"{header}",
        "\\midrule",
        "\\endfirsthead",
        "\\multicolumn{6}{l}{\\emph{(continued)}} \\\\",
        "\\toprule",
        " & & \\multicolumn{2}{c}{Clean} & \\multicolumn{2}{c}{Noisy} \\\\",
        "\\cmidrule(lr){3-4} \\cmidrule(lr){5-6}",
        f"{header}",
        "\\midrule",
        "\\endhead",
        "\\bottomrule",
        "\\endlastfoot",
    ]
    lines += spaced_rows
    if unspaced:
        lines += ["\\midrule",
                  "\\multicolumn{6}{l}{\\emph{Languages without spaces}} \\\\"]
        lines += unspaced_rows
    lines += ["\\end{longtable}", ""]
    return "\n".join(lines)


# -- ablations table ---------------------------------------------------------


def build_ablations(cfg: dict, inputs: Inputs, config: dict) -> str:
    """Ablations table: one row per compare JSON (an ablation against the
    main student), columns the ablation's clean/noisy macro F1 and the
    difference to the main student, all copied from the compare JSONs. A
    partial compare JSON needs allow_partial: true on its row and is then
    marked with a dagger the caption explains."""
    rows = cfg["rows"]
    if not rows:
        raise ValueError("config tables.ablations.rows is empty")
    ref_label = cfg.get("main_student", {}).get("label", "Main student")
    ref_row = None
    lines_rows = []
    any_partial = False
    for row in rows:
        cmp_doc = inputs.compare(row["compare"])
        for side, key in (("a", "a"), ("b", "b")):
            if row.get(side) and cmp_doc.get(key) != row[side]:
                raise ValueError(
                    f"{row['compare']}: compares {cmp_doc.get(key)!r}, "
                    f"config says {side} is {row[side]!r}")
        compare_lang_count(
            cmp_doc, row["compare"],
            allow_partial=bool(row.get("allow_partial")))
        if cmp_doc.get("partial"):
            any_partial = True
        clean = cmp_doc["variants"]["clean"]
        noisy = cmp_doc["variants"]["corrupted"]
        if ref_row is None:
            ref_row = (ref_label, clean["macro_b"], noisy["macro_b"])
        label = row.get("label") or row["compare"]
        lines_rows.append(
            (label,
             clean["macro_a"], noisy["macro_a"],
             clean["point"], noisy["point"],
             bool(cmp_doc.get("partial"))))
    synthetic_note = ("\\textbf{Synthetic placeholder} --- not results. "
                      if inputs.synthetic else "")
    out = [
        _header("ablations", inputs),
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\begin{tabular}{lrrrr}",
        "\\toprule",
        "Configuration & Clean F1 & Noisy F1 & $\\Delta$ clean & "
        "$\\Delta$ noisy \\\\",
        "\\midrule",
        f"\\emph{{{tex_escape(ref_row[0])}}} & {fmt_f1(ref_row[1])} & "
        f"{fmt_f1(ref_row[2])} & -- & -- \\\\",
        "\\midrule",
    ]
    for label, clean, noisy, dclean, dnoisy, dagger in lines_rows:
        marker = "$^{\\dagger}$" if dagger else ""
        out.append(
            f"{tex_escape(label)}{marker} & {fmt_f1(clean)} & {fmt_f1(noisy)} & "
            f"{fmt_diff(dclean)} & {fmt_diff(dnoisy)} \\\\")
    out += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\caption{" + synthetic_note +
        "Ablations: macro F1 of each ablated configuration and its "
        "difference to the main student (row 1), copied from the "
        "paired-bootstrap comparison of the ablation against the main "
        "student; negative differences are worse."
        + (" A dagger marks a partial comparison: only the languages "
           "with cells for both systems were compared "
           "(compare.py --allow-partial)." if any_partial else "")
        + "}",
        "\\label{tab:ablations}",
        "\\end{table}",
        "",
    ]
    return "\n".join(out)


# -- reproduction table (appendix, column) -----------------------------------

REPRO_CORPUS_ORDER = ("ud", "opus100", "ersatz")
# cell datasets are named '<corpus>-corrupted-asr' (compare_released.py);
# within a language the table orders them ud, opus100, ersatz -- NOT
# alphabetically
REPRO_CORPUS_LABELS = {"ud": "UD", "opus100": "OPUS-100", "ersatz": "Ersatz"}


def _repro_corpus(dataset: str) -> tuple[int, str]:
    """(row order, column label) of a cell's dataset name; an unknown
    corpus is an error, never a guess."""
    stem = dataset.split("-", 1)[0]
    if stem not in REPRO_CORPUS_ORDER:
        raise ValueError(
            f"repro table: cell dataset {dataset!r} is not one of the "
            f"known corpora {list(REPRO_CORPUS_ORDER)} (expected dataset "
            "names such as 'ud-corrupted-asr', as compare_released.py "
            "writes them)")
    return REPRO_CORPUS_ORDER.index(stem), REPRO_CORPUS_LABELS[stem]


def _repro_corrupted(doc: dict, model: str, name: str) -> dict:
    """The corrupted variant of the model's entry in a compare file, with
    a precise error when the model or the variant is missing -- never an
    empty table."""
    models = doc.get("models")
    if not isinstance(models, dict) or model not in models:
        held = sorted(models) if isinstance(models, dict) else []
        raise ValueError(
            f"{name}: the compare file holds no model {model!r}"
            + (f" (its models are {held})" if held else ""))
    variants = models[model].get("variants")
    if not isinstance(variants, dict) or "corrupted" not in variants:
        raise ValueError(
            f"{name}: model {model!r} has no corrupted variant (expected "
            "a compare file of the corrupted cells, as "
            "compare_released.py writes it)")
    return variants["corrupted"]


def build_repro(cfg: dict, inputs: Inputs, config: dict) -> str:
    """Reproduction table (appendix, column): every (language, corpus) cell
    of the corrupted-benchmark reproduction with SaT's sat-3l at threshold
    0.025 -- the released F1, the F1 on our two rebuilds of the corrupted
    sets without HTML escaping (the Perl Moses build and the sacremoses
    build) and the sacremoses minus released difference -- plus
    the final language-macro row.  UNLIKE EVERY OTHER TABLE this one never
    reads the shared input tree: it always reads the two committed compare
    files named in config.tables.repro, whatever inputs.kind is
    (generate_tables hands it an Inputs rooted at the repository root), so
    it is never built from the synthetic placeholder tree and never
    marked SYNTHETIC.  The released F1 of every cell must be identical in
    the two files; the builder asserts it."""
    model = cfg["model"]
    mos = _repro_corrupted(inputs.compare(cfg["mosesne"]), model,
                           cfg["mosesne"])
    sac = _repro_corrupted(inputs.compare(cfg["sacrene"]), model,
                           cfg["sacrene"])
    for where, var in ((cfg["mosesne"], mos), (cfg["sacrene"], sac)):
        _require(var, ("cells", "macro_ours", "macro_released",
                       "macro_delta"), where)
    cells_mos = {(c["lang"], c["dataset"]): c for c in mos["cells"]}
    cells_sac = {(c["lang"], c["dataset"]): c for c in sac["cells"]}
    if set(cells_mos) != set(cells_sac):
        extra = sorted(set(cells_mos) ^ set(cells_sac))
        raise ValueError(
            f"repro table: {cfg['mosesne']} and {cfg['sacrene']} cover "
            "different cells ("
            + ", ".join(f"{l}/{d}" for l, d in extra)
            + "); the table needs the same (language, dataset) grid")
    if mos["macro_released"] != sac["macro_released"]:
        raise ValueError(
            f"repro table: the released macro F1 differs between "
            f"{cfg['mosesne']} ({mos['macro_released']!r}) and "
            f"{cfg['sacrene']} ({sac['macro_released']!r}); the released "
            "results must be identical in both compare files")
    rows = []
    for lang, dataset in sorted(
            cells_sac, key=lambda k: (k[0], _repro_corpus(k[1])[0])):
        m, s = cells_mos[(lang, dataset)], cells_sac[(lang, dataset)]
        if m["released"] != s["released"]:
            raise ValueError(
                f"repro table: cell {lang}/{dataset}: the released F1 "
                f"differs between {cfg['mosesne']} ({m['released']!r}) "
                f"and {cfg['sacrene']} ({s['released']!r}); the released "
                "value of every cell must be identical in both compare "
                "files")
        rows.append(
            f"{tex_escape(lang)} & {_repro_corpus(dataset)[1]} & "
            f"{fmt_f1(s['released'])} & {fmt_f1(m['ours'])} & "
            f"{fmt_f1(s['ours'])} & {fmt_diff(s['delta'])} \\\\")
    body = "\n".join([
        _header("repro", inputs, extra=[
            "Unlike every other table this one does not depend on "
            "inputs.kind: it",
            "always reads the two committed compare files named in",
            "config.tables.repro, so it is never built from the synthetic",
            "placeholder tree.",
        ]),
        "\\begin{table}[t]",
        "\\centering",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{3pt}",
        "\\begin{tabular}{llrrrr}",
        "\\toprule",
        # 'Lang' (as the perlang table) and the stacked 'Perl Moses' header
        # keep the six columns within the ACL \\columnwidth (the full
        # headers 'Language' and 'Perl Moses' make the tabular 65 pt too
        # wide); the macro label then spans the Lang and Corpus columns
        "Lang & Corpus & Released & \\shortstack{Perl\\\\Moses} & "
        "sacremoses & $\\Delta$ \\\\",
        "\\midrule",
        "\n".join(rows),
        "\\midrule",
        f"\\multicolumn{{2}}{{l}}{{Macro}} & {fmt_f1(sac['macro_released'])}"
        f" & {fmt_f1(mos['macro_ours'])} & {fmt_f1(sac['macro_ours'])} & "
        f"{fmt_diff(sac['macro_delta'])} \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\caption{Every cell of the corrupted-benchmark reproduction with "
        f"SaT's {tex_escape(model)} model at threshold 0.025 on the "
        "corrupted variants of the three corpora: the F1 of the authors' "
        "released results and on our two rebuilds of the corrupted sets "
        "(Moses tokenization without HTML escaping, punctuation tokens "
        "removed, detokenization), with the Perl tokenizer, which splits "
        "Devanagari conjuncts and joins Korean words, and with "
        "sacremoses, which the paper uses. "
        "$\\Delta$ is the sacremoses build minus the released "
        "results. The final row is the language macro (per-language mean "
        "over the corpora, macro over the languages) as recorded in the "
        "comparison files.}",
        "\\label{tab:repro}",
        "\\end{table}",
        "",
    ])
    return body


BUILDERS = {
    "main": build_main,
    "speed": build_speed,
    "baselines": build_baselines,
    "perlang": build_perlang,
    "ablations": build_ablations,
    "repro": build_repro,
}


# ------------------------------------------------------------ generation API


def generate_tables(config: dict, root: Path, out_dir: Path) -> list[dict]:
    """Build every configured table, write it to out_dir/<name>.tex and
    return the manifest entries (paths relative to the repo root)."""
    entries = []
    for name in TABLE_NAMES:
        if name not in config["tables"]:
            continue
        TABLE_VALIDATORS[name](config["tables"][name])
        if name in REAL_INPUT_TABLES:
            # a table that always reads committed files named by its own
            # config entry, independent of inputs.kind: no shared input
            # tree to materialize, and never synthetic (see build_repro)
            inputs = Inputs(cells_root=root, compare_dir=root,
                            timing_dir=root, synthetic=False, seed=None,
                            root=root)
            content = BUILDERS[name](config["tables"][name], inputs, config)
        else:
            with tempfile.TemporaryDirectory(prefix="tables_inputs_") as td:
                inputs = resolve_inputs(config, root, Path(td))
                content = BUILDERS[name](config["tables"][name], inputs,
                                         config)
        rel = f"paper/tables/{name}.tex"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{name}.tex").write_text(content, encoding="utf-8")
        entries.append({
            "path": rel,
            "table": name,
            "synthetic": inputs.synthetic,
            "sha256": _sha(content.encode("utf-8")),
        })
    if not entries:
        raise ValueError("config tables: no table configured")
    return entries


def manifest_entries(doc: dict) -> list[dict]:
    """The output entries recorded in the manifest (tables + figures)."""
    outputs = doc.get("outputs", {})
    out = list(outputs.get("tables", []))
    for entry in outputs.get("figures", []):
        out.append(entry)
    return out


def update_manifest(doc: dict, path: Path, section: str,
                    entries: list[dict]) -> None:
    """Write the generated entries into the manifest's outputs.<section>,
    preserving the rest of the control file."""
    doc.setdefault("outputs", {})[section] = entries
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    os.replace(tmp, path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=GENERATED_JSON,
                        help="control file (JSON or YAML) that names, per "
                             "table, the result files and systems")
    parser.add_argument("--out-dir", type=Path, default=TABLES_DIR)
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    parser.add_argument("--check", action="store_true",
                        help="compare the committed tables with a fresh "
                             "regeneration; write nothing")
    args = parser.parse_args(argv)

    doc = load_config(args.config)
    config = doc.get("config")
    if config is None:
        raise SystemExit(f"{args.config}: misses the 'config' section")
    validate_config(config)
    entries = generate_tables(config, args.root, args.out_dir)

    if args.check:
        bad = 0
        for entry in entries:
            committed = args.root / entry["path"]
            regen = args.out_dir / Path(entry["path"]).name
            if not committed.is_file():
                print(f"FAIL {entry['path']} is missing")
                bad += 1
            elif committed.read_text(encoding="utf-8") != regen.read_text(
                    encoding="utf-8"):
                print(f"FAIL {entry['path']} does not match a fresh "
                      "regeneration (hand-edited, or an input changed; run "
                      "scripts/paper/make_tables.py and review the diff)")
                bad += 1
            else:
                print(f"OK   {entry['path']} matches a fresh regeneration")
        if bad:
            return 1
        print(f"\nAll {len(entries)} generated tables match a fresh "
              "regeneration.")
        return 0

    update_manifest(doc, args.config, "tables", entries)
    for entry in entries:
        print(f"wrote {entry['path']} (sha256 {entry['sha256'][:12]}..., "
              f"synthetic={entry['synthetic']})")
    print(f"updated manifest {args.config}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
