"""Tests for the paper's generated tables (scripts/paper/make_tables.py).

make_tables.py reads the REAL result files (per-cell JSONs as run_eval.py
writes them, compare JSONs as compare.py writes them, tools-gate summaries
as tools_gate.py writes them, secondary cells as run_secondary.py writes
them, per-config timing JSONs as run_timing.py writes them); the tests
build fixture trees in exactly those formats inside tmp_path and pin the
builders' arithmetic.  scripts/final_eval/compare.py is itself run on a
tiny synthetic cell tree and its real output feeds make_tables.py (no
hand-written compare JSON there).  The core test re-roots the committed
paper/tables_config_final.json at a fixture tree in the FINAL layout
(three seed exports' cells for 3 languages, compare and tools-gate files,
timing records, SEPP/tweets/pairs cells) and checks that every table and
the figure build from it, with the seed-mean, sd, seeds-clear and
speed-up values computed by hand in the test.  The last tests pin the real
repository state: every committed table and figure must regenerate byte
for byte from the config file paper/generated.json records.

The figure's own tests (sidecar, ACL column width, no overlapping text,
the missing-timing points) live in tests/test_paper_figures.py.
"""
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "paper"))

import check_numbers  # noqa: E402
import make_figures  # noqa: E402
import make_numbers  # noqa: E402
import make_tables as mt  # noqa: E402

FINAL_CONFIG = REPO / "paper" / "tables_config_final.json"
PREVIEW_CONFIG = REPO / "paper" / "tables_config_preview.json"


# --------------------------------------------------------- fixture writers
# Every writer emits EXACTLY the format of the real result file it mimics
# (the fields the builders read, plus the identity fields they check).

LANGS3 = ["en", "ru", "zh"]                 # zh = the no-space language
DATASETS = ["ud", "opus100", "ersatz"]


def write_json(path: Path, doc) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    return path


def write_eval_cell(cells_root: Path, system_id: str, lang: str,
                    dataset: str, variant: str, f1: float, *,
                    tp: int | None = None, fp: int | None = None,
                    fn: int | None = None, n_blocks: int = 3,
                    threshold: float = 0.25, git_commit: str = "testcommit",
                    contamination: str | None = None,
                    split: str = "test"):
    """One per-cell JSON in the format of final_eval.write_cell_json that
    compare.py accepts: the identity fields must match the path, the
    bootstrap protocol constants must be 10/10, and the block sums must
    reproduce the official f1.  By default the integer block counts are
    DERIVED from the requested f1 (every f1 in these tests has two
    decimals n/100, so tp = n and fp = fn = 100 - n give exactly
    2*tp/(2*tp + fp + fn) = f1): the builders, which read the doc's f1,
    and compare.py, which re-counts the blocks, then see the same score.
    A test that passes tp explicitly (compare.py's own run below) gets
    f1 from the counts, and the f1 argument is ignored."""
    if tp is None:
        n = int(round(f1 * 100))
        tp, fp, fn = n, 100 - n, 100 - n
    else:
        fp = 4 if fp is None else fp
        fn = 4 if fn is None else fn
    blocks = [{"block": b, "first_sentence": b * 10, "n_sentences": 10,
               "tp": tp, "fp": fp, "fn": fn} for b in range(n_blocks)]
    stp, sfp, sfn = (sum(bl[k] for bl in blocks) for k in ("tp", "fp", "fn"))
    doc = {
        "system": system_id, "system_id": system_id, "lang": lang,
        "dataset": dataset, "variant": variant, "threshold": threshold,
        "evalset": f"synthetic/evalsets/{lang}/{dataset}__{variant}.jsonl",
        "evalset_sha256": f"sha256:{lang}:{dataset}:{variant}",
        "n_sentences": 10 * n_blocks, "n_chars": 1000,
        "f1": 2 * stp / (2 * stp + sfp + sfn),
        "precision": stp / (stp + sfp), "recall": stp / (stp + sfn),
        "seconds": 0.1, "exclude_every_k": 10, "block_size": 10,
        "model_files": {}, "predicted_offsets": [], "blocks": blocks,
        "split": split, "git_commit": git_commit,
        "command_line": "test cell tree",
    }
    if contamination is not None:
        doc["contamination"] = contamination
    return write_json(cells_root / system_id / lang
                      / f"{dataset}__{variant}.json", doc)


def write_coverage(cells_root: Path, system_id: str, supported: list[str],
                   benchmark: list[str]):
    return write_json(
        cells_root / f"{system_id.replace(':', '_')}.coverage.json",
        {"system_id": system_id, "spec": system_id,
         "benchmark_langs": benchmark, "supported": supported,
         "not_supported": [l for l in benchmark if l not in supported],
         "requested": benchmark})


def write_compare(compare_dir: Path, name: str, a: str, b: str,
                  langs: list[str], datasets: list[str],
                  macro_a: dict, macro_b: dict,
                  variants: tuple = ("clean", "corrupted"),
                  *, ci: float = 0.01, partial: bool = False,
                  split: str = "test"):
    """A compare JSON in the shape scripts/final_eval/compare.py writes
    (test_compare_py_output_feeds_make_tables runs compare.py itself and
    pins that shape): compared languages/grid from the cells both systems
    have, per-variant macro_a/macro_b/point/CI, the per-variant bootstrap
    seeds, provenance and the overall claim.  macro_a/macro_b map the
    variant name to its macro F1 fraction."""
    compared = langs[:-1] if partial else list(langs)
    variants_out = {}
    for variant in variants:
        point = macro_a[variant] - macro_b[variant]
        variants_out[variant] = {
            "macro_a": macro_a[variant], "macro_b": macro_b[variant],
            "point": point, "ci_low": point - ci, "ci_high": point + ci,
            "n_resamples": 10000,
            "seed": ("clean", "corrupted", "sacrene").index(variant)
            if variant != "clean" else 0,
            "cells": [[l, d, variant] for l in compared for d in datasets],
            "compared_grid": [[l, d] for l in compared for d in datasets],
            "missing_cells": {"present_only_for_a": [],
                              "present_only_for_b": []},
            "margin_points": -0.5 if variant == "clean" else -1.0,
            "verdict": ("NON-INFERIOR" if (point - ci) * 100 >
                        (-0.5 if variant == "clean" else -1.0)
                        else "NOT NON-INFERIOR"),
            "per_language": {l: {"macro_a": macro_a[variant],
                                 "macro_b": macro_b[variant],
                                 "point": point, "ci_low": point - ci,
                                 "ci_high": point + ci,
                                 "datasets": list(datasets)}
                             for l in compared},
        }
    claim = None
    if {"clean", "corrupted"} <= set(variants_out):
        claim = ("NON-INFERIOR" if all(v["verdict"] == "NON-INFERIOR"
                                       for v in variants_out.values())
                 else "NOT SHOWN")
    doc = {
        "a": a, "b": b, "split": split, "n_resamples": 10000, "seed": 0,
        "margins": {v: (-0.5 if v == "clean" else -1.0)
                    for v in variants},
        "results_root": "results/final/test", "langs": langs,
        "langs_source": "explicit --langs list", "datasets": datasets,
        "allow_partial": partial,
        "compared_langs": sorted(compared),
        "n_compared_langs": len(compared),
        "partial": partial,
        "provenance": {a: {"git_commits": ["test"], "threshold": 0.25},
                       b: {"git_commits": ["test"], "threshold": 0.25}},
        "variants": variants_out, "seconds": 1.0, "claim": claim,
    }
    return write_json(compare_dir / name, doc)


def write_timing(timing_dir: Path, timing_id: str, cps: float, *,
                 batch: int | None = 32, kind: str = "fastsat",
                 model: str = "sat-3l-sm", onnx_size_mb: float = 100.0,
                 load_s: float = 1.5, peak_rss_kb: float = 1024 * 1024,
                 per_script: dict | None = None, latency: dict | None = None,
                 spread: float = 0.01, threads: int = 1):
    """One per-config timing JSON in the format of run_timing.py's worker
    (throughput or latency; the fields the speed table reads)."""
    per_script = per_script if per_script is not None else {
        "Latin": cps, "Cyrillic": cps * 0.9, "Devanagari": cps * 0.85,
        "Hangul": cps * 0.8, "CJK": cps * 0.75}
    doc = {
        "id": timing_id, "kind": kind, "model": model,
        "stride": 256, "batch": batch, "threads": threads, "reps": 3,
        "texts": "latency" if latency else "bench12clean",
        "onnx": "fp32", "machine": {"nproc": 8, "model_name": "test CPU"},
        "model_info": {"type": kind, "model": model, "onnx": "syn.onnx",
                       "onnx_size_mb": onnx_size_mb, "load_s": load_s},
        "chars": 238643, "warmup_perf_s": 1.0, "protocol": "test",
        "reps_perf_s": [1.0, 1.0, 1.0],
        "median_perf_s": 1.0, "min_perf_s": 1.0, "max_perf_s": 1.0,
        "chars_per_s_median": None if latency else cps,
        "chars_per_s_min": None if latency else cps * (1 - spread),
        "chars_per_s_max": None if latency else cps * (1 + spread),
        "per_slice_median_s": {}, "per_slice_chars": {},
        "per_script_chars_per_s": {} if latency else per_script,
        "latency_ms": latency, "suspends": [], "gates": [],
        "peak_rss_kb": peak_rss_kb,
    }
    return write_json(timing_dir / f"{timing_id}.json", doc)


def write_tools_gate(out_dir: Path, name: str, *, student: str, tag: str,
                     rows: list[dict], langs_requested: list[str]):
    """One tools-gate summary in the shape of scripts/final_eval/
    tools_gate.py: per tool the compared languages and the per-variant
    student-minus-tool comparison (macro_a/macro_b/point/ci_low/ci_high),
    plus the summary's keys."""
    out_rows = []
    for row in rows:
        variants = {v: {k: row[v][k]
                        for k in ("macro_a", "macro_b", "point", "ci_low",
                                  "ci_high")}
                   for v in ("clean", "corrupted")}
        out_rows.append({"tool": row["tool"], "langs": row["langs"],
                         "n_langs": len(row["langs"]), **variants})
    ok = out_rows
    best = max(ok, key=lambda r: r["clean"]["macro_b"]) if ok else None
    doc = {
        "student": student, "tag": tag, "langs_requested": langs_requested,
        "rows": out_rows,
        "best_tool_by_clean_macro": best["tool"] if best else None,
        "beats_best_tool_clean": (best["clean"]["ci_low"] > 0
                                  if best else None),
        "beats_every_tool_clean": bool(ok) and all(
            r["clean"]["ci_low"] > 0 for r in ok),
    }
    return write_json(out_dir / name, doc)


def write_secondary_cell(root: Path, system_id: str, task: str, lang: str,
                         dataset: str, variant: str, metrics: dict):
    """One secondary cell JSON in the format of secondary_eval.
    write_cell_json: task-prefixed, with the metrics the protocol
    defines merged into the document."""
    doc = {
        "system": system_id, "system_id": system_id, "task": task,
        "lang": lang, "dataset": dataset, "variant": variant,
        "split": "test", "threshold": 0.25,
        "evalset": f"synthetic/{task}/{lang}/{dataset}__{variant}",
        "evalset_sha256": f"sha256:{task}:{lang}", "model_files": {},
    }
    doc.update(metrics)
    return write_json(root / system_id / task / lang
                      / (f"{variant}.json" if task == "sepp"
                         else f"{dataset}__{variant}.json"), doc)


# ------------------------------------------------------------- test configs
SAT = "fastsat:sat-3l-sm:s256:fp32"
SAT_INT8 = "fastsat:sat-3l-sm:s256:int8pc"
SAT_1L = "fastsat:sat-1l-sm:s256:int8pc"
SAT_3L = "fastsat:sat-3l:s256:int8pc"


def minimal_config(*, split="test", langs=None, corrupted="corrupted",
                   sat_timing=("fastsat__sat-3l-sm__s256b4fp32__t1",
                               "fastsat__sat-3l-sm__s256b4fp32__t4"),
                   sat_int8_timing=("fastsat__sat-3l-sm__s256b1int8pc__t1",
                                    "fastsat__sat-3l-sm__s256b4int8pc__t4")):
    """A small control file in the committed tables_config_*.json format:
    one SaT reference, one int8 speed reference, one student seed, the
    tables and the figure, on 3 languages (zh is the no-space one)."""
    langs = list(langs or LANGS3)
    return {
        "split": split,
        "langs": langs,
        "datasets": list(DATASETS),
        "no_space_langs": ["zh", "ja", "th", "km", "my"],
        "corrupted_variant": corrupted,
        "threads": {"one": 1, "all_cores": 4},
        "script_order": ["Latin", "Cyrillic", "Devanagari", "Hangul",
                         "CJK"],
        "inputs": {
            "cells_root": "results/final/test",
            "compare_dir": "results/final/compare",
            "ablations_compare_dir": "results/phase1/g1",
            "tools_gate_dir": "results/final/compare/tools",
            "timing_dir": "results/speed2/timing_d31",
            "secondary_root": "results/final/secondary/test",
            "system_cells": {},
        },
        "sat_rows": [
            {"system": SAT, "label": "sat-3l-sm fp32",
             "role": "reference",
             "timing_t1": sat_timing[0], "timing_t4": sat_timing[1]},
            {"system": SAT_INT8, "label": "sat-3l-sm int8",
             "role": "speed_reference",
             "timing_t1": sat_int8_timing[0],
             "timing_t4": sat_int8_timing[1]},
        ],
        "students": {
            "label": "Byte student (hash)",
            "seeds": [{
                "label": "seed 0", "system": "bytestudent:test/export",
                "compare": "s0__vs__sat-3l-sm_fp32.json",
                "timing_t1": "bytestudent__s0__fp32__t1",
                "timing_t4": "bytestudent__s0__fp32__t4"}],
        },
        "tables": {"main": {}, "perlang": {}},
        "figures": {"speed_accuracy": {
            "threads_for_x": 1,
            "sat_group_label": "SaT frontier",
            "students_group_label": "Student seeds",
            "tools_group_label": "Tools",
            "tools": [],
            "library_default": {
                "label": "SaT library default",
                "timing_t1": "wtpsplit__sat-3l-sm__s64b32__t1"}}},
    }


def write_minimal_cells(tmp_path: Path, *, variants=("clean",
                                                       "corrupted")):
    """The cells of every system minimal_config() names: the SaT
    reference, the int8 speed reference and the one student seed."""
    cells = tmp_path / "results" / "final" / "test"
    for lang in LANGS3:
        for ds in DATASETS:
            for variant in variants:
                write_eval_cell(cells, "bytestudent:test/export", lang, ds,
                                variant, 0.8)
                write_eval_cell(cells, SAT, lang, ds, variant, 0.9)
                write_eval_cell(cells, SAT_INT8, lang, ds, variant, 0.9)
    return cells


def write_punkt_gate(tmp_path: Path):
    """The one tool of minimal_config's tools table (when a test adds it):
    its gate file, coverage JSON and contamination cell."""
    cells = tmp_path / "results" / "final" / "test"
    gate = [{"tool": "tool:punkt:pretrained:nltk-3.10.4",
             "langs": LANGS3,
             "clean": {"macro_a": 0.8, "macro_b": 0.7, "point": 0.1,
                       "ci_low": 0.05, "ci_high": 0.15},
             "corrupted": {"macro_a": 0.4, "macro_b": 0.1, "point": 0.3,
                           "ci_low": 0.25, "ci_high": 0.35}}]
    write_tools_gate(tmp_path / "results/final/compare/tools",
                     "s0__tools_gate.json",
                     student="bytestudent:test/export", tag="s0",
                     rows=gate, langs_requested=LANGS3)
    write_coverage(cells, "tool:punkt:pretrained:nltk-3.10.4", LANGS3,
                   LANGS3)
    for lang in LANGS3:
        write_eval_cell(cells, "tool:punkt:pretrained:nltk-3.10.4", lang,
                        "ud", "clean", 0.7)


def reroot(obj, old: str, new: str):
    """Recursively replace a path prefix in every string of a config (the
    committed final config names absolute student ids under the repo
    root; the fixture tree lives under tmp_path)."""
    if isinstance(obj, str):
        return obj.replace(old, new)
    if isinstance(obj, list):
        return [reroot(v, old, new) for v in obj]
    if isinstance(obj, dict):
        return {k: reroot(v, old, new) for k, v in obj.items()}
    return obj


# ------------------------------------------------- the FINAL-layout fixture
# Hand-chosen cell F1 values; every aggregate the test asserts is computed
# from them by hand (plain arithmetic in the test), never by calling the
# builder's helpers.
SAT_CLEAN = {"en": {"ud": 0.91, "opus100": 0.81, "ersatz": 0.71},
             "ru": {"ud": 0.61, "opus100": 0.51, "ersatz": 0.41},
             "zh": {"ud": 0.90, "opus100": 0.80, "ersatz": 0.70}}
SAT_CORR = {"en": {"ud": 0.61, "opus100": 0.51, "ersatz": 0.41},
           "ru": {"ud": 0.31, "opus100": 0.21, "ersatz": 0.11},
           "zh": {"ud": 0.50, "opus100": 0.40, "ersatz": 0.30}}
STU_CLEAN = {"en": {"ud": 0.86, "opus100": 0.76, "ersatz": 0.66},
             "ru": {"ud": 0.56, "opus100": 0.46, "ersatz": 0.36},
             "zh": {"ud": 0.50, "opus100": 0.40, "ersatz": 0.30}}
STU_CORR = {"en": {"ud": 0.41, "opus100": 0.31, "ersatz": 0.21},
           "ru": {"ud": 0.21, "opus100": 0.11, "ersatz": 0.01},
           "zh": {"ud": 0.40, "opus100": 0.30, "ersatz": 0.20}}
SEED_STEP = 0.02                     # seed k's cells are the base + k * step

SAT_CPS = {"sat_t1": 2000.0, "sat_t4": 4000.0,
           "int8_t1": 10000.0, "int8_t4": 20000.0,
           "1l_t1": 30000.0, "1l_t4": 60000.0,
           "3l_t1": 5000.0, "3l_t4": 8000.0,
           "stu_t1": 100000.0, "stu_t4": 200000.0, "wtp": 500.0}

ABL_REF = (0.85, 0.40)               # the hash student's macro_a


def ablation_values(name: str) -> tuple[float, float]:
    """Synthetic (clean, corrupted) macro_a of an ablation row, derived from
    its compare file name (stable, distinct per row)."""
    import zlib
    h = zlib.crc32(name.encode("utf-8"))
    return 0.78 + (h % 7) / 100, 0.15 + (h // 7 % 25) / 100

GATE_TOOLS = {   # tool -> (langs, clean macro_b, per-seed point/ci_low)
    "tool:blingfire:default:blingfire-0.1.8": (LANGS3, 0.60,
        [(0.05, 0.02), (0.06, 0.03), (0.04, -0.01)]),
    "tool:punkt:pretrained:nltk-3.10.4": (["en", "ru"], 0.70,
        [(0.10, 0.05), (0.11, 0.06), (0.12, 0.07)]),
    "tool:udpipe:tokenize:ufal.udpipe-1.4.0.1": (LANGS3, 0.50,
        [(-0.02, -0.05), (-0.03, -0.06), (-0.04, -0.07)]),
}
FIGURE_TOOLS = {  # the figure's full-coverage candidates -> 1-thread cps
    "tool:blingfire:default:blingfire-0.1.8": 1000000.0,
    "tool:segtok:default:segtok-1.5.11": 300000.0,
    "tool:syntok:default:syntok-1.4.4": 250000.0,
    "tool:spacy:xx_sent_ud:spacy-3.8.18": 200000.0,
}
SPEED_TOOL_CPS = {"anySeg": 500000.0, "Ersatz": 400000.0,
                  "NNSplit": 100000.0, "Punkt": 900000.0,
                  "PySBD": 700000.0, "Razdel": 600000.0,
                  "spaCy sentencizer": 300000.0, "spaCy senter": 250000.0,
                  "Stanza": 80000.0, "UDPipe": 60000.0}
SEPP_SAT = {"en": 0.60, "de": 0.55, "fr": 0.50, "it": 0.45}
TWEETS_SAT = {"sr": 0.70, "sl": 0.65}
PAIRS_SAT_U = 0.90


def _macro(table, langs, step=0.0, seed_k: int = 0):
    """The SaT aggregation by hand: per-language mean over the corpora,
    macro over the languages (seed k adds k * step to every cell)."""
    per_lang = [sum(table[l][d] for d in DATASETS) / len(DATASETS)
                + step * seed_k for l in langs]
    return sum(per_lang) / len(per_lang)


def build_final_fixture(tmp_path: Path):
    """The FINAL layout under tmp_path, from the committed
    paper/tables_config_final.json re-rooted there (the absolute student
    ids point into tmp_path) and trimmed to the fixture's 3 languages;
    returns the config.  Cells, compare files (compare.py's shape),
    tools-gate summaries, coverage JSONs, timing records (run_timing.py's
    shape), secondary cells and the two repro compare files."""
    doc = json.loads(FINAL_CONFIG.read_text(encoding="utf-8"))
    config = reroot(doc["config"], "/home/richard/sat-cascade/",
                   str(tmp_path) + "/")
    config["langs"] = list(LANGS3)
    root = tmp_path

    # -- the student system ids the re-rooted config names
    stu = [seed["system"] for seed in config["students"]["seeds"]]
    assert all(s.startswith(f"bytestudent:{tmp_path}/") for s in stu)

    # -- the cells of every system (sat rows share one table; the seeds
    #    are the student table + k * step)
    cells = root / "results/final/test"
    for system in (SAT, SAT_INT8, SAT_1L, SAT_3L):
        for lang in LANGS3:
            for ds in DATASETS:
                write_eval_cell(cells, system, lang, ds, "clean",
                                SAT_CLEAN[lang][ds])
                write_eval_cell(cells, system, lang, ds, "corrupted",
                                SAT_CORR[lang][ds])
    for k, system in enumerate(stu):
        for lang in LANGS3:
            for ds in DATASETS:
                write_eval_cell(cells, system, lang, ds, "clean",
                                STU_CLEAN[lang][ds] + SEED_STEP * k)
                write_eval_cell(cells, system, lang, ds, "corrupted",
                                STU_CORR[lang][ds] + SEED_STEP * k)

    # -- the seed compare files (compare.py's shape), macro_a/macro_b
    #    consistent with the cells above
    sat_clean = _macro(SAT_CLEAN, LANGS3)
    sat_corr = _macro(SAT_CORR, LANGS3)
    compare = root / "results/final/compare"
    for k, system in enumerate(stu):
        write_compare(
            compare, config["students"]["seeds"][k]["compare"],
            system, SAT, LANGS3, DATASETS,
            {"clean": _macro(STU_CLEAN, LANGS3, SEED_STEP, k),
             "corrupted": _macro(STU_CORR, LANGS3, SEED_STEP, k)},
            {"clean": sat_clean, "corrupted": sat_corr})

    # -- the Pareto figure's compare files of the timed seed against the
    #    other SaT rows (D43; the same cells: every SaT row shares one
    #    table, so the difference equals the seed's against SAT)
    pareto = (config.get("figures") or {}).get("pareto") or {}
    for row in pareto.get("sat", []):
        if not (compare / row["compare"]).exists():
            write_compare(
                compare, row["compare"], stu[0], row["system"], LANGS3,
                DATASETS,
                {"clean": _macro(STU_CLEAN, LANGS3, SEED_STEP, 0),
                 "corrupted": _macro(STU_CORR, LANGS3, SEED_STEP, 0)},
                {"clean": sat_clean, "corrupted": sat_corr})

    # -- the tools-gate files, one per seed (tools_gate.py's shape)
    gate_dir = root / "results/final/compare/tools"
    for k, system in enumerate(stu):
        rows = []
        for tool, (langs, macro_b, points) in GATE_TOOLS.items():
            rows.append({
                "tool": tool, "langs": langs,
                "clean": {"macro_a": 0.80, "macro_b": macro_b,
                          "point": points[k][0],
                          "ci_low": points[k][1],
                          "ci_high": points[k][0] + 0.03},
                "corrupted": {"macro_a": 0.30,
                              "macro_b": round(macro_b - 0.5, 2),
                              "point": 0.30 - (macro_b - 0.5),
                              "ci_low": 0.29 - (macro_b - 0.5),
                              "ci_high": 0.31 - (macro_b - 0.5)}})
        write_tools_gate(gate_dir,
                         config["tables"]["tools"]["gate_files"][k],
                         student=system, tag=f"p2-hash-t3l-s{k}",
                         rows=rows, langs_requested=LANGS3)

    # -- the tools' coverage JSONs and cells (contamination: udpipe was
    #    trained on the eval treebanks; the figure's candidates cover all
    #    three languages)
    for tool, (langs, _mb, _p) in GATE_TOOLS.items():
        write_coverage(cells, tool, langs, LANGS3)
        for lang in langs:
            write_eval_cell(
                cells, tool, lang, "ud", "clean", 0.70,
                contamination=("UD-trained model, test treebank overlap"
                               if tool.startswith("tool:udpipe")
                               else "rule-based, no trained model"))
    for tool in FIGURE_TOOLS:
        write_coverage(cells, tool, LANGS3, LANGS3)
        for lang in LANGS3:
            for ds in DATASETS:
                write_eval_cell(cells, tool, lang, ds, "clean",
                                SAT_CLEAN[lang][ds])
                write_eval_cell(cells, tool, lang, ds, "corrupted",
                                SAT_CORR[lang][ds])

    # -- the timing records (run_timing.py's shape); sat-1l-sm and
    #    sat-3l at 4 threads come from the frontier-t4 preset, so the
    #    config names them as globs -- the fixture writes one match each
    timing = root / "results/speed2/timing_d31"
    write_timing(timing, "fastsat__sat-3l-sm__s256b4fp32__t1",
                 SAT_CPS["sat_t1"])
    write_timing(timing, "fastsat__sat-3l-sm__s256b4fp32__t4",
                 SAT_CPS["sat_t4"], threads=4)
    write_timing(timing, "fastsat__sat-3l-sm__s256b1int8pc__t1",
                 SAT_CPS["int8_t1"])
    write_timing(timing, "fastsat__sat-3l-sm__s256b4int8pc__t4",
                 SAT_CPS["int8_t4"], threads=4)
    write_timing(timing, "fastsat__sat-3l-sm__s256b32int8pc__latency__t1",
                 0.0, latency={"prefix100": 5.5, "prefix1000": 46.3})
    # sat-1l-sm and sat-3l: the ids the config names (their batch follows
    # the frontier sweeps, so it is read from the config, not pinned)
    for srow in config["sat_rows"]:
        for model, key in (("sat-1l-sm", "1l"), ("sat-3l", "3l")):
            if srow["system"] != f"fastsat:{model}:s256:int8pc":
                continue
            write_timing(timing, srow["timing_t1"], SAT_CPS[f"{key}_t1"],
                         model=model)
            write_timing(timing, srow["timing_t4"], SAT_CPS[f"{key}_t4"],
                         model=model, threads=4)
    write_timing(timing, "bytestudent__p2-hash-t3l-s0__fp32__t1",
                 SAT_CPS["stu_t1"], kind="bytestudent", batch=None,
                 onnx_size_mb=67.9, load_s=1.0)
    write_timing(timing, "bytestudent__p2-hash-t3l-s0__fp32__t4",
                 SAT_CPS["stu_t4"], kind="bytestudent", batch=None,
                 threads=4)
    write_timing(timing, "bytestudent__p2-hash-t3l-s0__fp32__latency__t1",
                 0.0, kind="bytestudent", batch=None,
                 latency={"prefix100": 1.5, "prefix1000": 6.0})
    write_timing(timing, "wtpsplit__sat-3l-sm__s64b32__t1",
                 SAT_CPS["wtp"], kind="wtpsplit", model="sat-3l-sm")
    # any further student row of the speed table (the int8 student): a
    # record for every id the config names that the fixture has not
    # written yet
    for srow in config["tables"]["speed"]["systems"]:
        for key, th in (("timing_t1", 1), ("timing_t4", 4)):
            tid = srow.get(key)
            if tid and "*" not in tid and not (timing / f"{tid}.json").exists():
                write_timing(timing, tid, 33333.0 * th, kind="bytestudent",
                             batch=None, threads=th)
        tid = srow.get("latency")
        if tid and not (timing / f"{tid}.json").exists():
            write_timing(timing, tid, 0.0, kind="bytestudent", batch=None,
                         latency={"prefix100": 4.0, "prefix1000": 20.0})
    # every tool timing id the config names (the speed table's tools and
    # the figure's candidates share ids)
    tool_ids = {}
    for row in config["figures"]["speed_accuracy"]["tools"]:
        tool_ids[row["timing_t1"]] = FIGURE_TOOLS[row["system"]]
    for row in config["tables"]["speed"]["tools"]:
        tool_ids.setdefault(row["timing_t1"],
                            SPEED_TOOL_CPS.get(row["label"], 123456.0))
    for tid, cps in tool_ids.items():
        write_timing(timing, tid, cps, kind="tool", model="tool",
                     batch=None)

    # -- the ablations compare files (the D18/D40 runs live in their own
    #    directory, results/phase1/g1)
    #    the table's own split and corrupted build (dev, sacrene) when the
    #    config names them; every row's values derive from its file name
    abl_dir = root / "results/phase1/g1"
    abl_cfg = config["tables"]["ablations"]
    av = abl_cfg.get("corrupted_variant", config["corrupted_variant"])
    asplit = abl_cfg.get("split", config["split"])
    ref_name = abl_cfg["reference"]["compare"]
    write_compare(abl_dir, ref_name, "bytestudent:abl/hash", SAT, LANGS3,
                  DATASETS, {"clean": ABL_REF[0], av: ABL_REF[1]},
                  {"clean": sat_clean, av: sat_corr},
                  variants=("clean", av), split=asplit)
    for row in abl_cfg["rows"]:
        clean, corr = ablation_values(row["compare"])
        write_compare(abl_dir, row["compare"], f"bytestudent:abl/{row['compare']}",
                      SAT, LANGS3, DATASETS,
                      {"clean": clean, av: corr},
                      {"clean": sat_clean, av: sat_corr},
                      variants=("clean", av), split=asplit)
        if row.get("compare_reference"):
            write_compare(abl_dir, row["compare_reference"],
                          f"bytestudent:abl/{row['compare']}",
                          "bytestudent:abl/reference", LANGS3, DATASETS,
                          {"clean": clean, av: corr},
                          {"clean": ABL_REF[0], av: ABL_REF[1]},
                          variants=("clean", av), split=asplit)

    # -- the secondary cells (run_secondary.py's shape): the sat reference
    #    and one cell per seed (the seed adds k * step to the metric)
    secondary = root / "results/final/secondary/test"
    systems = [(SAT, None)] + [(s, k) for k, s in enumerate(stu)]
    for system, k in systems:
        step = 0.0 if k is None else SEED_STEP * k
        for lang, f1 in SEPP_SAT.items():
            write_secondary_cell(
                secondary, system, "sepp", lang, "sepp", "surprise_test",
                {"official_f1": f1 - 0.02 + step,
                 "official_precision": 0.5, "official_recall": 0.6})
        for lang, f1 in TWEETS_SAT.items():
            write_secondary_cell(
                secondary, system, "tweets", lang, "short-sequences",
                "corrupted", {"f1": f1 - 0.02 + step, "acc": 0.9})
        for lang in LANGS3:
            for ds in DATASETS:
                for variant in ("clean", "corrupted"):
                    write_secondary_cell(
                        secondary, system, "pairs", lang, ds, variant,
                        {"u": PAIRS_SAT_U - 0.10 + step, "u_acc": 0.9,
                         "n_pairs": 100})

    # -- the two repro compare files
    write_repro_compare(root / "results/sateval/compare",
                        "referee_sat3l_mosesne.json",
                        ours={("de", "ud"): 0.6438}, macro_ours=0.6438,
                        released={("de", "ud"): 0.6267},
                        macro_released=0.6267, macro_delta=0.0171)
    write_repro_compare(root / "results/sateval/compare",
                        "referee_sat3l_sacrene.json",
                        ours={("de", "ud"): 0.6438}, macro_ours=0.6438,
                        released={("de", "ud"): 0.6267},
                        macro_released=0.6267, macro_delta=0.0171)
    write_pair_fixture(root, config, stu, sat_clean, sat_corr)
    return config


# The two-model system ("the pair") of the rewritten paper: every cell is
# the single student's plus PAIR_CLEAN / PAIR_CORR, so each expected value
# below is plain arithmetic on the tables above.
PAIR_CLEAN, PAIR_CORR = 0.03, 0.01
PAIR_SECONDARY = 0.05                 # the pair's secondary cells: + 0.05
TWEETS_CLEAN = 0.10                   # the clean tweet files: + 0.10
PAIR_CPS = {"pair_t1": 99000.0, "pair_t4": 198000.0,
            "stu_t1": 101000.0, "stu_t4": 202000.0}
SPECIALIST_STEP0 = 1000               # row i: step 1000 * (i + 1)


def write_pair_fixture(root: Path, config: dict, stu: list,
                       sat_clean: float, sat_corr: float) -> None:
    """Everything the tables systems, seeds, frontier_single,
    frontier_pair and specialists, the extra columns of perlang and
    secondary and the figure pareto_pair read, in the real writers'
    formats: the routed systems' cells and compare files (against every
    SaT row and against the single student of the same seed), their
    tools-gate files, the records of the later timing session, the
    secondary cells and the threshold sweeps with their exports."""
    tables = config["tables"]
    pair = tables["perlang"]["extra"][0]["systems"]
    assert len(pair) == len(stu) and all(
        s.startswith(f"routed:{root}/") for s in pair)
    cells = root / "results/final/test"
    compare = root / "results/final/compare"
    for k, system in enumerate(pair):
        for lang in LANGS3:
            for ds in DATASETS:
                write_eval_cell(cells, system, lang, ds, "clean",
                                STU_CLEAN[lang][ds] + PAIR_CLEAN
                                + SEED_STEP * k)
                write_eval_cell(cells, system, lang, ds, "corrupted",
                                STU_CORR[lang][ds] + PAIR_CORR
                                + SEED_STEP * k)

    def macros(k: int, is_pair: bool) -> dict:
        return {"clean": _macro(STU_CLEAN, LANGS3, SEED_STEP, k)
                + (PAIR_CLEAN if is_pair else 0.0),
                "corrupted": _macro(STU_CORR, LANGS3, SEED_STEP, k)
                + (PAIR_CORR if is_pair else 0.0)}

    sat_macros = {"clean": sat_clean, "corrupted": sat_corr}
    # against the SaT reference (the systems and seeds tables) and against
    # the single student of the same seed (the seeds table's last columns)
    for group in tables["systems"]["groups"]:
        is_pair = "timing_dir" in group
        for k, name in enumerate(group["seeds"]):
            if not (compare / name).exists():
                write_compare(compare, name, (pair if is_pair else stu)[k],
                              SAT, LANGS3, DATASETS, macros(k, is_pair),
                              sat_macros)
    for group in tables["seeds"]["groups"]:
        for k, name in enumerate(group.get("versus") or []):
            write_compare(compare, name, pair[k], stu[k], LANGS3, DATASETS,
                          macros(k, True), macros(k, False))
    # against every SaT row, every seed (the frontier tables); every SaT
    # row shares one cell table, so the difference equals the reference's
    for tname, systems, is_pair in (("frontier_single", stu, False),
                                    ("frontier_pair", pair, True)):
        for row in tables[tname]["sat"]:
            for k, name in enumerate(row["compare"]):
                if not (compare / name).exists():
                    write_compare(compare, name, systems[k], row["system"],
                                  LANGS3, DATASETS, macros(k, is_pair),
                                  sat_macros)
        # the fixture's gates hold three of the tools the figure names
        tables[tname]["tools"] = list(GATE_TOOLS)
    # the pair's tools-gate files: the single student's rows, every point
    # and bound shifted by the pair's offset
    gate_dir = root / "results/final/compare/tools"
    for k, system in enumerate(pair):
        rows = []
        for tool, (langs, macro_b, points) in GATE_TOOLS.items():
            rows.append({
                "tool": tool, "langs": langs,
                "clean": {"macro_a": 0.80 + PAIR_CLEAN, "macro_b": macro_b,
                          "point": points[k][0] + PAIR_CLEAN,
                          "ci_low": points[k][1] + PAIR_CLEAN,
                          "ci_high": points[k][0] + 0.03 + PAIR_CLEAN},
                "corrupted": {"macro_a": 0.30 + PAIR_CORR,
                              "macro_b": round(macro_b - 0.5, 2),
                              "point": 0.30 + PAIR_CORR - (macro_b - 0.5),
                              "ci_low": 0.29 + PAIR_CORR - (macro_b - 0.5),
                              "ci_high": 0.31 + PAIR_CORR
                              - (macro_b - 0.5)}})
        write_tools_gate(gate_dir, tables["frontier_pair"]["gate_files"][k],
                         student=system, tag=f"final-cleanonly48k-s{k}",
                         rows=rows, langs_requested=LANGS3)
    # the later timing session: the pair (two model files) and the single
    # student, throughput and latency
    punct = root / tables["frontier_pair"]["timing_dir"]
    pair_group = tables["systems"]["groups"][1]
    for key, cps_key, th in (("timing_t1", "pair_t1", 1),
                             ("timing_t4", "pair_t4", 4)):
        path = write_timing(punct, pair_group[key], PAIR_CPS[cps_key],
                            kind="routed", batch=None, threads=th)
        doc = json.loads(path.read_text(encoding="utf-8"))
        doc["model_info"] = {"type": "routed", "models": {
            "clean": {"onnx_size_mb": 67.9},
            "unpunct": {"onnx_size_mb": 67.9}}, "load_s": 1.2}
        write_json(path, doc)
    write_timing(punct, "bytestudent__p2-hash-t3l-s0__fp32__t1",
                 PAIR_CPS["stu_t1"], kind="bytestudent", batch=None,
                 onnx_size_mb=67.9, load_s=1.0)
    write_timing(punct, "bytestudent__p2-hash-t3l-s0__fp32__t4",
                 PAIR_CPS["stu_t4"], kind="bytestudent", batch=None,
                 threads=4)
    for srow in tables["speed"]["systems"]:
        tid = srow.get("latency")
        if srow.get("timing_dir") and tid:
            write_timing(root / srow["timing_dir"], tid, 0.0,
                         kind="bytestudent", batch=None,
                         latency={"prefix100": 1.6, "prefix1000": 6.1})
    # the secondary cells of the pair, and the clean tweet files of every
    # system (the table names both tweet variants)
    secondary = root / "results/final/secondary/test"
    for k, system in enumerate(pair):
        step = PAIR_SECONDARY + SEED_STEP * k
        for lang, f1 in SEPP_SAT.items():
            write_secondary_cell(
                secondary, system, "sepp", lang, "sepp", "surprise_test",
                {"official_f1": f1 - 0.02 + step})
        for lang, f1 in TWEETS_SAT.items():
            write_secondary_cell(
                secondary, system, "tweets", lang, "short-sequences",
                "corrupted", {"f1": f1 - 0.02 + step})
        for lang in LANGS3:
            for ds in DATASETS:
                for variant in ("clean", "corrupted"):
                    write_secondary_cell(
                        secondary, system, "pairs", lang, ds, variant,
                        {"u": PAIRS_SAT_U - 0.10 + step})
    for system, step in [(SAT, 0.0)] + \
            [(s, SEED_STEP * k) for k, s in enumerate(stu)] + \
            [(s, PAIR_SECONDARY + SEED_STEP * k)
             for k, s in enumerate(pair)]:
        for lang, f1 in TWEETS_SAT.items():
            write_secondary_cell(
                secondary, system, "tweets", lang, "short-sequences",
                "clean", {"f1": f1 - 0.02 + TWEETS_CLEAN + step})
    # the development sweeps behind the clean-text student and the
    # exports that record each checkpoint's step
    for i, row in enumerate(tables["specialists"]["rows"]):
        write_json(root / row["sweep"], {
            "split": "dev", "langs": list(LANGS3), "exported_threshold": 0.5,
            "argmax": {"clean": {"threshold": 0.3,
                                 "macro": 0.80 + i / 100},
                       "sacrene": {"threshold": 0.05,
                                   "macro": 0.20 + i / 100}}})
        write_json(root / row["export"],
                   {"best": {"step": SPECIALIST_STEP0 * (i + 1)}})


# ---------------------------------------------------------------- the tests

def test_final_config_fixture_tree(tmp_path):
    """Every table and the figure build from the committed
    paper/tables_config_final.json re-rooted at a fixture tree in the
    FINAL layout (three seed exports' cells for 3 languages, compare and
    tools-gate files, timing records, SEPP/tweets/pairs cells, in the real
    writers' formats), and the seed-mean, sd, seeds-clear and speed-up
    values are the ones the test computes by hand."""
    config = build_final_fixture(tmp_path)
    out = tmp_path / "tables"
    entries = mt.generate_tables(config, tmp_path, out)
    # every configured table, in TABLE_NAMES order
    assert [e["table"] for e in entries] == [
        "main", "tools", "speed", "perlang", "secondary", "ablations",
        "repro", "systems", "seeds", "frontier_single", "frontier_pair",
        "specialists"]
    # --check-inputs on the complete fixture exits 0
    assert mt.check_inputs(config, tmp_path) == 0

    # ---- hand-computed values (plain arithmetic, no builder helpers) ----
    # per-language means over the three corpora, macro over the languages:
    #   sat clean:  en (0.91+0.81+0.71)/3 = 0.81, ru 0.51, zh 0.80
    #   sat corrupted: en 0.51, ru 0.21, zh 0.40
    sat_clean_macro = (0.81 + 0.51 + 0.80) / 3          # 0.706666... -> 70.67
    sat_corr_macro = (0.51 + 0.21 + 0.40) / 3           # 0.373333... -> 37.33
    seed_clean = [0.54 + 0.02 * k for k in range(3)]    # 0.54 0.56 0.58
    seed_corr = [0.24 + 0.02 * k for k in range(3)]     # 0.24 0.26 0.28
    seed_nospace = [0.40 + 0.02 * k for k in range(3)]  # 0.40 0.42 0.44
    clean_mean = sum(seed_clean) / 3                    # 0.56
    clean_sd = math.sqrt(sum((v - clean_mean) ** 2
                             for v in seed_clean) / 3)  # 0.016329... -> 1.63
    corr_mean = sum(seed_corr) / 3                       # 0.26
    corr_sd = math.sqrt(sum((v - corr_mean) ** 2
                            for v in seed_corr) / 3)    # 0.016329...
    nospace_mean = sum(seed_nospace) / 3                # 0.42
    nospace_sd = math.sqrt(sum((v - nospace_mean) ** 2
                               for v in seed_nospace) / 3)
    d_clean = [v - sat_clean_macro for v in seed_clean]  # -16.67 -14.67 -12.67
    d_corr = [v - sat_corr_macro for v in seed_corr]     # -13.33 -11.33 -9.33
    d_clean_mean = sum(d_clean) / 3                      # -14.67
    d_corr_mean = sum(d_corr) / 3                         # -11.33
    # speed-ups over the int8 speed reference (10,000 / 20,000 chars/s)
    stu_t1_speedup = 100000.0 / 10000.0                  # 10.0
    stu_t4_speedup = 200000.0 / 20000.0                  # 10.0

    # ---- the main table --------------------------------------------------
    tex = (out / "main.tex").read_text(encoding="utf-8")
    assert f"\\multicolumn{{2}}{{l}}{{sat-3l-sm fp32}} & " \
        f"{100*sat_clean_macro:.2f} & {100*sat_corr_macro:.2f} & 80.00 & " \
        "-- & -- & 2{,}000 & 0.2 & 4{,}000 & 0.2 \\\\" in tex
    assert "sat-3l-sm int8} & 70.67 & 37.33 & 80.00 & -- & -- & " \
        "10{,}000 & 1.0 & 20{,}000 & 1.0 \\\\" in tex
    # sat-1l-sm's 4-thread record comes from the frontier-t4 glob
    assert "sat-1l-sm int8} & 70.67 & 37.33 & 80.00 & -- & -- & " \
        "30{,}000 & 3.0 & 60{,}000 & 3.0 \\\\" in tex
    assert "sat-3l int8} & 70.67 & 37.33 & 80.00 & -- & -- & " \
        "5{,}000 & 0.5 & 8{,}000 & 0.4 \\\\" in tex
    # the seed rows: macro from the compare file, delta with its CI
    for k in range(3):
        row = (f" & seed {k} & {100*seed_clean[k]:.2f} & "
               f"{100*seed_corr[k]:.2f} & {100*seed_nospace[k]:.2f} & "
               f"${100*d_clean[k]:+.2f}$\\,{{\\scriptsize$[{100*(d_clean[k]-0.01):+.2f}, "
               f"{100*(d_clean[k]+0.01):+.2f}]$}} & "
               f"${100*d_corr[k]:+.2f}$\\,{{\\scriptsize$[{100*(d_corr[k]-0.01):+.2f}, "
               f"{100*(d_corr[k]+0.01):+.2f}]$}}")
        if k == 0:                       # only seed 0 was timed
            row += (f" & 100{{,}}000 & {stu_t1_speedup:.1f} & "
                    f"200{{,}}000 & {stu_t4_speedup:.1f} \\\\")
        else:
            row += " & -- & -- & -- & -- \\\\"
        assert row in tex, row
    # the mean (sd) row: accuracy columns mean (sd), difference columns
    # the mean of the seeds' point differences, throughput the timed seed
    sd_row = (f" & \\emph{{sd}} & {100*clean_sd:.2f} & {100*corr_sd:.2f} & "
              f"{100*nospace_sd:.2f} & & & & & & \\\\")
    assert sd_row in tex, sd_row
    mean_row = (f" & \\emph{{mean}} & "
                f"{100*clean_mean:.2f} & "
                f"{100*corr_mean:.2f} & "
                f"{100*nospace_mean:.2f} & "
                f"${100*d_clean_mean:+.2f}$ & ${100*d_corr_mean:+.2f}$ & "
                f"100{{,}}000 & {stu_t1_speedup:.1f} & "
                f"200{{,}}000 & {stu_t4_speedup:.1f} \\\\")
    assert mean_row in tex, mean_row
    # the builder's own sd must equal the hand-computed population sd
    assert mt._sd(seed_clean) == pytest.approx(clean_sd)
    assert mt.fmt_mean_sd(clean_mean, clean_sd) == "56.00\\,(1.63)"

    # ---- the tools table -------------------------------------------------
    tex = (out / "tools.tex").read_text(encoding="utf-8")
    # sorted by the tool's clean macro; the delta columns come from the
    # FIRST gate file (seed 0); Seeds counts the gate files whose clean
    # CI lower bound exceeds zero (hand-counted: 3/3, 2/3, 0/3)
    assert "Punkt & 2 & 70.00 & $+10.00\\, [+5.00, +13.00]$ & 20.00 & " \
        "$+10.00\\, [+9.00, +11.00]$ & 3/3 \\\\" in tex
    assert "Blingfire & 3 & 60.00 & $+5.00\\, [+2.00, +8.00]$ & 10.00 & " \
        "$+20.00\\, [+19.00, +21.00]$ & 2/3 \\\\" in tex
    assert "UDPipe$^\\dagger$ & 3 & 50.00 & $-2.00\\, [-5.00, +1.00]$ & " \
        "0.00 & $+30.00\\, [+29.00, +31.00]$ & 0/3 \\\\" in tex
    # sorted by clean macro descending: Punkt, Blingfire, UDPipe
    assert tex.index("Punkt &") < tex.index("Blingfire &") < \
        tex.index("UDPipe")
    assert "dagger" in tex            # the contamination footnote

    # ---- the speed table --------------------------------------------------
    tex = (out / "speed.tex").read_text(encoding="utf-8")
    # the second column is the int8 student (a speed-table-only row)
    # the first two columns are the pair and the single student in the
    # later timing session (their own timing directory)
    assert "chars/s (1 thread) & 99{,}000 & 101{,}000 & 100{,}000 & 33{,}333 & 2{,}000 & " \
        "10{,}000 & 30{,}000 & 5{,}000 & 500 \\\\" in tex
    assert "chars/s (4 threads) & 198{,}000 & 202{,}000 & 200{,}000 & 133{,}332 & 4{,}000 & " \
        "20{,}000 & 60{,}000 & 8{,}000 & -- \\\\" in tex
    assert "Latency 100 chars (ms) & 1.6 & 1.6 & 1.5 & 4.0 & -- & 5.5 & -- & -- & -- " \
        "\\\\" in tex
    assert "Latency 1{,}000 chars (ms) & 6.1 & 6.1 & 6.0 & 20.0 & -- & 46.3 & -- & -- & " \
        "-- \\\\" in tex
    # model size drops the trailing zero (fmt_float, as in the committed
    # preview table: 200, 215), the student's 67.9 keeps its decimal
    # the pair's size is the sum of its two model files
    assert "Model size (MB) & 135.8 & 67.9 & 67.9 & 100 & 100 & 100 & 100 & 100 & " \
        "100 \\\\" in tex
    assert "Batch & -- & -- & -- & -- & 32 & 32 & 32 & 32 & 32 \\\\" in tex
    # the tools block: the first half of the list down the left column,
    # the second half down the right, two label/value pairs per row
    assert "anySeg & 500{,}000 & Segtok & 300{,}000 \\\\" in tex
    assert "Blingfire & 1{,}000{,}000 & spaCy sentencizer & 300{,}000 \\\\" \
        in tex

    # ---- the per-language table -------------------------------------------
    tex = (out / "perlang.tex").read_text(encoding="utf-8")
    block = tex.index("Languages without spaces")
    # per kind of text: SaT, the single student, the pair (the student's
    # cell + 0.03 clean / + 0.01 unpunctuated)
    assert "en & 81.00 & 78.00 & 81.00 & 51.00 & 33.00 & 34.00 \\\\" in tex
    assert "ru & 51.00 & 48.00 & 51.00 & 21.00 & 13.00 & 14.00 \\\\" in tex
    assert "zh & 80.00 & 42.00 & 45.00 & 40.00 & 32.00 & 33.00 \\\\" \
        in tex[block:]
    assert "zh &" not in tex[:block]           # the no-space block only

    # ---- the secondary table ----------------------------------------------
    # the fixture writes the SaT cell at SEPP_SAT/TWEETS_SAT/PAIRS_SAT_U
    # minus the student offset (0.02/0.10) and each seed k at that value
    # + k * SEED_STEP, so the student column (the seed mean) shows the
    # offset value and the SaT column the offset value minus the offset
    tex = (out / "secondary.tex").read_text(encoding="utf-8")
    # the third system column is the pair: the student's value + 0.05;
    # the clean tweet files are the unpunctuated ones + 0.10
    assert "SEPP-NLG & en & 58.00 & 60.00 & 65.00 \\\\" in tex
    assert "SEPP-NLG & it & 43.00 & 45.00 & 50.00 \\\\" in tex
    assert "Tweets & sr, clean & 78.00 & 80.00 & 85.00 \\\\" in tex
    assert "Tweets & sr, no punct. & 68.00 & 70.00 & 75.00 \\\\" in tex
    assert "Tweets & sl, no punct. & 63.00 & 65.00 & 70.00 \\\\" in tex
    for ds in ("UD", "OPUS-100", "Ersatz"):
        for kind in ("clean", "no punct."):
            assert (f"Sentence pairs & {ds}, {kind}"
                    f" & 80.00 & 82.00 & 87.00 \\\\") in tex

    # ---- the ablations table -----------------------------------------------
    tex = (out / "ablations.tex").read_text(encoding="utf-8")
    ref_label = mt.tex_escape(config["tables"]["ablations"]["reference"]["label"])
    assert f"\\emph{{{ref_label}}} & 85.00 & 40.00 & -- & -- \\\\" in tex
    for row in config["tables"]["ablations"]["rows"]:
        clean, corr = ablation_values(row["compare"])
        dclean = clean - ABL_REF[0]
        dcorr = corr - ABL_REF[1]
        if row.get("compare_reference"):
            # the difference and its CI come from the pairwise file
            expected = (f"& {100*clean:.2f} & {100*corr:.2f} & "
                        f"${100*dclean:+.2f}\\,")
        else:
            expected = (f"& {100*clean:.2f} & {100*corr:.2f} & "
                        f"${100*dclean:+.2f}$ & ${100*dcorr:+.2f}$ \\\\")
        assert expected in tex, (row["label"], expected)

    # ---- the systems table (the paper's main table) -------------------------
    # one row per system of ours: seed mean and sd, the mean of the seeds'
    # paired differences with the lowest and the highest CI bound (each
    # seed's CI is its point -/+ 0.01), throughput and model size
    tex = (out / "systems.tex").read_text(encoding="utf-8")

    def sd_cell(mean, sd):
        return f"{100*mean:.2f}\\,{{\\scriptsize$\\pm${100*sd:.2f}}}"

    def d_cell(points):
        return (f"${100*sum(points)/3:+.2f}$\\,{{\\scriptsize$"
                f"[{100*(min(points)-0.01):+.2f}, "
                f"{100*(max(points)+0.01):+.2f}]$}}")

    assert ("sat-3l-sm & 70.67 & 37.33 & -- & -- & 2{,}000 & 4{,}000 & 100 "
            "\\\\") in tex
    assert ("General student & " + sd_cell(clean_mean, clean_sd) + " & "
            + sd_cell(corr_mean, corr_sd) + " & " + d_cell(d_clean) + " & "
            + d_cell(d_corr) + " & 100{,}000 & 200{,}000 & 67.9 \\\\") in tex
    pair_clean = [v + 0.03 for v in seed_clean]          # 0.57 0.59 0.61
    pair_corr = [v + 0.01 for v in seed_corr]            # 0.25 0.27 0.29
    pd_clean = [v - sat_clean_macro for v in pair_clean]
    pd_corr = [v - sat_corr_macro for v in pair_corr]
    assert ("Pair (two students, router) & "
            + sd_cell(clean_mean + 0.03, clean_sd) + " & "
            + sd_cell(corr_mean + 0.01, corr_sd) + " & " + d_cell(pd_clean)
            + " & " + d_cell(pd_corr) + " & 99{,}000$^{\\dagger}$ & "
            "198{,}000$^{\\dagger}$ & 135.8 \\\\") in tex
    assert "dagger" in tex and "later session" in tex

    # ---- the seeds table -------------------------------------------------------
    tex = (out / "seeds.tex").read_text(encoding="utf-8")

    def ci_cell(point):
        return (f"${100*point:+.2f}$\\,{{\\scriptsize$[{100*(point-0.01):+.2f}, "
                f"{100*(point+0.01):+.2f}]$}}")

    for k in range(3):
        assert (f" & {k} & {100*seed_clean[k]:.2f} & {100*seed_corr[k]:.2f} "
                f"& {ci_cell(d_clean[k])} & {ci_cell(d_corr[k])} & -- & -- "
                "\\\\") in tex
        # the pair against the single student of the same seed: +3 / +1
        assert (f" & {k} & {100*pair_clean[k]:.2f} & {100*pair_corr[k]:.2f} "
                f"& {ci_cell(pd_clean[k])} & {ci_cell(pd_corr[k])} & "
                f"{ci_cell(0.03)} & {ci_cell(0.01)} \\\\") in tex

    # ---- the frontier tables ----------------------------------------------------
    # sorted by speed with our system's own row where its speed falls; the
    # difference is the range over the seeds; CI is the bound nearest zero
    tex = (out / "frontier_pair.tex").read_text(encoding="utf-8")
    # Punkt: clean points 0.10 0.11 0.12 (+0.03), lower bounds 0.05 0.06
    # 0.07 (+0.03); unpunctuated 0.30 + 0.01 - 0.20, bound 0.29 + 0.01 - 0.20
    assert ("Punkt & 2 & 900{,}000 & 70.00 & $+13.00$ to $+15.00$ & $+8.00$ "
            "& 20.00 & $+11.00$ to $+11.00$ & $+10.00$ \\\\") in tex
    # UDPipe: clean points +0.01 0.00 -0.01: an interval contains zero
    assert ("UDPipe$^\\dagger$ & 3 & 60{,}000 & 50.00 & $-1.00$ to $+1.00$ "
            "& incl.\\ 0 & ") in tex
    # every SaT row is below zero in every seed: the highest upper bound
    assert ("sat-1l-sm, 8-bit & 3 & 30{,}000 & 70.67 & "
            f"${100*min(pd_clean):+.2f}$ to ${100*max(pd_clean):+.2f}$ & "
            f"${100*(max(pd_clean)+0.01):+.2f}$ & 37.33 & ") in tex
    assert tex.index("Blingfire &") < tex.index("Punkt &") < \
        tex.index("\\emph{the pair} & & 99{,}000") < tex.index("UDPipe") < \
        tex.index("sat-1l-sm, 8-bit &") < tex.index("sat-3l-sm, 8-bit &") < \
        tex.index("sat-3l, 8-bit &") < tex.index("sat-3l-sm & 3 & 2{,}000")
    tex = (out / "frontier_single.tex").read_text(encoding="utf-8")
    # Blingfire: lower bounds 0.02 0.03 -0.01 -> an interval contains zero
    assert ("Blingfire & 3 & 1{,}000{,}000 & 60.00 & $+4.00$ to $+6.00$ & "
            "incl.\\ 0 & ") in tex
    assert "\\emph{the general student} & & 100{,}000" in tex

    # ---- the specialists table ---------------------------------------------------
    tex = (out / "specialists.tex").read_text(encoding="utf-8")
    labels = [r["label"] for r in config["tables"]["specialists"]["rows"]]
    for i, label in enumerate(labels):
        assert (f"{mt.tex_escape(label)} & {mt.fmt_int(1000 * (i + 1))} & "
                f"{80 + i:.2f} & {20 + i:.2f} \\\\") in tex, label
    assert "over 3 languages" in tex

    # ---- the repro table ----------------------------------------------------
    tex = (out / "repro.tex").read_text(encoding="utf-8")
    assert "de & UD & 62.67 & 64.38 & 64.38 & $+1.71$ \\\\" in tex
    assert "\\multicolumn{2}{l}{Macro} & 62.67 & 64.38 & 64.38 & " \
        "$+1.71$ \\\\" in tex

    # ---- the figure ---------------------------------------------------------
    fig_entries = make_figures.generate_figure(config, tmp_path,
                                               tmp_path / "figures")
    sidecar = json.loads((tmp_path / "figures" / "speed_accuracy.json")
                         .read_text(encoding="utf-8"))
    assert fig_entries[0]["path"] == "paper/figures/speed_accuracy.pdf"
    by_label = {p["label"]: p for p in sidecar["points"]}
    # the frontier points, the one timed seed and the four tools
    assert {p["label"] for p in sidecar["points"]} == {
        "sat-3l-sm fp32", "sat-3l-sm int8", "sat-1l-sm int8",
        "sat-3l int8", "Student seed 0",
        "Blingfire", "Segtok", "Syntok", "spaCy xx_sent_ud"}
    assert by_label["Student seed 0"]["chars_per_s"] == 100000.0
    # one marker per seed: the point is seed 0's own macro over the cells
    # (0.54, the seed-mean 0.56 belongs to no single seed)
    assert by_label["Student seed 0"]["f1_clean"] == \
        pytest.approx(100 * 0.54, abs=1e-3)
    assert by_label["Blingfire"]["chars_per_s"] == 1000000.0
    # seeds 1 and 2 name no timing record: omitted and listed as missing
    missing = {m["label"]: m for m in sidecar["missing"]}
    assert set(missing) == {"Student seed 1",
                            "Student seed 2"}
    assert "not timed" in missing["Student seed 1"]["reason"]
    # the vertical line's throughput
    assert sidecar["library_default"]["chars_per_s"] == 500.0


# --------------------------------------- the real compare.py as the input
def test_compare_py_output_feeds_make_tables(tmp_path):
    """scripts/final_eval/compare.py itself runs on a tiny synthetic cell
    tree (inside tmp_path; nothing under results/ is touched) and its real
    output feeds make_tables.py -- no hand-written compare JSON anywhere
    in this test.  Pins that the main table copies compare.py's numbers
    verbatim (macros, difference, CI) and that the compare file's shape is
    the one the builder reads."""
    cells_root = tmp_path / "results" / "final" / "test"
    for lang in LANGS3:
        for ds in DATASETS:
            for variant in ("clean", "corrupted"):
                tp = 80 if variant == "clean" else 60
                write_eval_cell(cells_root, "bytestudent:test/export",
                                lang, ds, variant, 0.0, tp=tp, fp=4, fn=4)
                write_eval_cell(cells_root, SAT, lang, ds, variant, 0.0,
                                tp=tp + 2, fp=4, fn=4)
                write_eval_cell(cells_root, SAT_INT8, lang, ds, variant,
                                0.0, tp=tp + 2, fp=4, fn=4)
    # compare.py's --out goes where the config's inputs.compare_dir points
    # (the builder reads the file the config names, like the real tree)
    compare_dir = tmp_path / "results" / "final" / "compare"
    compare_json = compare_dir / "s0__vs__sat-3l-sm_fp32.json"
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    proc = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "final_eval" / "compare.py"),
         "--a", "bytestudent:test/export", "--b", SAT, "--split", "test",
         "--results-root", str(cells_root),
         "--langs", *LANGS3, "--datasets", *DATASETS,
         "--n", "200", "--out", str(compare_json)],
        capture_output=True, text=True, env=env, timeout=300)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    real = json.loads(compare_json.read_text(encoding="utf-8"))
    assert real["partial"] is False
    assert real["n_compared_langs"] == len(LANGS3)
    for variant in ("clean", "corrupted"):
        v = real["variants"][variant]
        assert v["cells"] == sorted([[l, d, variant]
                                      for l in LANGS3 for d in DATASETS])
        assert v["margin_points"] == (-0.5 if variant == "clean" else -1.0)
        assert v["verdict"] in ("NON-INFERIOR", "NOT NON-INFERIOR")
    assert real["provenance"]["bytestudent:test/export"]["threshold"] == 0.25
    assert real["claim"] in ("NON-INFERIOR", "NOT SHOWN")

    # the timing records go to the config's inputs.timing_dir
    timing_dir = tmp_path / "results" / "speed2" / "timing_d31"
    write_timing(timing_dir, "fastsat__sat-3l-sm__s256b4fp32__t1", 2200.0)
    write_timing(timing_dir, "fastsat__sat-3l-sm__s256b4fp32__t4", 4400.0,
                 threads=4)
    write_timing(timing_dir, "fastsat__sat-3l-sm__s256b1int8pc__t1", 5000.0)
    write_timing(timing_dir, "fastsat__sat-3l-sm__s256b4int8pc__t4", 10000.0,
                 threads=4)
    write_timing(timing_dir, "bytestudent__s0__fp32__t1", 24800.0,
                 kind="bytestudent", batch=None)
    write_timing(timing_dir, "bytestudent__s0__fp32__t4", 49600.0,
                 kind="bytestudent", batch=None, threads=4)
    write_timing(timing_dir, "wtpsplit__sat-3l-sm__s64b32__t1", 570.0,
                 kind="wtpsplit")
    config = minimal_config()
    config["tables"]["tools"] = {"gate_files": ["s0__tools_gate.json"]}
    write_punkt_gate(tmp_path)
    out = tmp_path / "tables"
    entries = mt.generate_tables(config, tmp_path, out)
    assert [e["table"] for e in entries] == ["main", "tools", "perlang"]
    tex = (out / "main.tex").read_text(encoding="utf-8")
    clean, corr = real["variants"]["clean"], real["variants"]["corrupted"]
    # every compare-derived cell is copied from the real output verbatim
    assert (f"{mt.fmt_f1(clean['macro_b'])} & {mt.fmt_f1(corr['macro_b'])}"
            in tex)
    assert (f"{mt.fmt_f1(clean['macro_a'])} & {mt.fmt_f1(corr['macro_a'])}"
            in tex)
    assert mt.fmt_diff_ci_main(clean["point"], clean["ci_low"],
                               clean["ci_high"]) in tex
    assert mt.fmt_diff_ci_main(corr["point"], corr["ci_low"],
                               corr["ci_high"]) in tex
    # the speed-up over the int8 speed reference at both thread counts
    assert "24{,}800 & 5.0 & 49{,}600 & 5.0 \\\\" in tex
    # a complete comparison carries no dagger note
    assert "dagger" not in tex


# ------------------------------------------------------------- error paths
def test_partial_compare_needs_allow_partial(tmp_path):
    """A compare JSON with partial: true fails the generation with an
    error naming the file, unless the config entry sets allow_partial: true
    (the main table and the ablations alike)."""
    config = minimal_config()
    write_minimal_cells(tmp_path)
    write_compare(tmp_path / "results/final/compare",
                  "s0__vs__sat-3l-sm_fp32.json", "bytestudent:test/export",
                  SAT, LANGS3, DATASETS, {"clean": 0.8, "corrupted": 0.4},
                  {"clean": 0.9, "corrupted": 0.6}, partial=True)
    with pytest.raises(ValueError,
                       match=r"s0__vs__sat-3l-sm_fp32.json.*partial"):
        mt.generate_tables(config, tmp_path, tmp_path / "out")
    config["students"]["seeds"][0]["allow_partial"] = True
    out = tmp_path / "out"
    mt.generate_tables(config, tmp_path, out)
    tex = (out / "main.tex").read_text(encoding="utf-8")
    real = json.loads((tmp_path / "results/final/compare"
                       / "s0__vs__sat-3l-sm_fp32.json")
                      .read_text(encoding="utf-8"))
    assert f"{real['n_compared_langs']}-language" in tex

    # the ablations table applies the same gate
    config["tables"]["ablations"] = {
        "reference": {"label": "hash student",
                      "compare": "ref__vs__sat.json"},
        "rows": [{"label": "ablation", "compare": "abl__vs__sat.json"}]}
    abl_dir = tmp_path / "results/phase1/g1"
    write_compare(abl_dir, "ref__vs__sat.json", "bytestudent:ref", SAT,
                  LANGS3, DATASETS, {"clean": 0.85, "corrupted": 0.40},
                  {"clean": 0.9, "corrupted": 0.6})
    write_compare(abl_dir, "abl__vs__sat.json", "bytestudent:abl", SAT,
                  LANGS3, DATASETS, {"clean": 0.80, "corrupted": 0.20},
                  {"clean": 0.9, "corrupted": 0.6}, partial=True)
    with pytest.raises(ValueError,
                       match=r"abl__vs__sat.json.*partial"):
        mt.generate_tables(config, tmp_path, tmp_path / "out2")
    config["tables"]["ablations"]["rows"][0]["allow_partial"] = True
    mt.generate_tables(config, tmp_path, tmp_path / "out3")
    abl = (tmp_path / "out3" / "ablations.tex").read_text(encoding="utf-8")
    assert "ablation$^{\\dagger}$" in abl
    assert "subset of the languages" in abl
    # a partial row's grid is a subset of the reference's: its difference
    # to the reference is not defined and prints as em dashes
    assert "ablation$^{\\dagger}$ & 80.00 & 20.00 & -- & -- \\\\" in abl


def test_ablations_row_pairwise_compare_file(tmp_path):
    """A row that names a pairwise compare file against a reference
    student (the D41 rows) prints the difference with its 95% CI copied
    from that file, and its clean/corrupted macro from its comparison
    against SaT; the two files must agree on the ablated student, its
    macros and the compared grid, and --check-inputs lists the pairwise
    file as a required input."""
    config = minimal_config()
    config.pop("figures")          # this test checks the ablations inputs
    write_minimal_cells(tmp_path)
    write_compare(tmp_path / "results/final/compare",
                  "s0__vs__sat-3l-sm_fp32.json", "bytestudent:test/export",
                  SAT, LANGS3, DATASETS, {"clean": 0.8, "corrupted": 0.4},
                  {"clean": 0.9, "corrupted": 0.6})
    config["tables"] = {"ablations": {
        "reference": {"label": "hash student",
                      "compare": "ref__vs__sat.json"},
        "rows": [
            {"label": "abl (ablation)", "compare": "abl__vs__sat.json",
             "compare_reference": "abl__vs__ref.json"},
            {"label": "plain (no pairwise file)",
             "compare": "abl2__vs__sat.json"}]}}
    abl_dir = tmp_path / "results/phase1/g1"
    write_compare(abl_dir, "ref__vs__sat.json", "bytestudent:ref", SAT,
                  LANGS3, DATASETS, {"clean": 0.85, "corrupted": 0.40},
                  {"clean": 0.9, "corrupted": 0.6})
    write_compare(abl_dir, "abl__vs__sat.json", "bytestudent:abl", SAT,
                  LANGS3, DATASETS, {"clean": 0.80, "corrupted": 0.20},
                  {"clean": 0.9, "corrupted": 0.6})
    # the pairwise file: the ablated student against the reference student,
    # macro_a identical to its comparison against SaT
    write_compare(abl_dir, "abl__vs__ref.json", "bytestudent:abl",
                  "bytestudent:ref", LANGS3, DATASETS,
                  {"clean": 0.80, "corrupted": 0.20},
                  {"clean": 0.85, "corrupted": 0.40})
    write_compare(abl_dir, "abl2__vs__sat.json", "bytestudent:abl2", SAT,
                  LANGS3, DATASETS, {"clean": 0.83, "corrupted": 0.30},
                  {"clean": 0.9, "corrupted": 0.6})
    out = tmp_path / "out"
    mt.generate_tables(config, tmp_path, out)
    tex = (out / "ablations.tex").read_text(encoding="utf-8")
    assert "\\emph{hash student} & 85.00 & 40.00 & -- & -- \\\\" in tex
    # the D41 row: macros from the SaT comparison, the difference with its
    # CI copied verbatim from the pairwise file (write_compare's ci=0.01
    # fraction is one F1 point)
    assert ("abl (ablation) & 80.00 & 20.00 & $-5.00\\, [-6.00, -4.00]$ & "
            "$-20.00\\, [-21.00, -19.00]$ \\\\") in tex
    # a row without a pairwise file keeps the macro difference (no CI)
    assert ("plain (no pairwise file) & 83.00 & 30.00 & $-2.00$ & "
            "$-10.00$ \\\\") in tex
    # the caption explains which rows carry a confidence interval
    assert "difference without an interval" in tex
    # --check-inputs lists the pairwise file as a required input
    assert mt.check_inputs(config, tmp_path) == 0
    (abl_dir / "abl__vs__ref.json").unlink()
    assert mt.check_inputs(config, tmp_path) == 1

    # the two files must agree on the ablated student
    write_compare(abl_dir, "abl__vs__ref.json", "bytestudent:OTHER", SAT,
                  LANGS3, DATASETS, {"clean": 0.80, "corrupted": 0.20},
                  {"clean": 0.9, "corrupted": 0.6})
    with pytest.raises(ValueError,
                       match=r"abl__vs__ref.json.*same student"):
        mt.generate_tables(config, tmp_path, tmp_path / "out2")
    # ... and on the ablated student's macros (the same cells)
    write_compare(abl_dir, "abl__vs__ref.json", "bytestudent:abl",
                  "bytestudent:ref", LANGS3, DATASETS,
                  {"clean": 0.81, "corrupted": 0.20},
                  {"clean": 0.85, "corrupted": 0.40})
    with pytest.raises(ValueError, match=r"abl__vs__ref.json.*same cells"):
        mt.generate_tables(config, tmp_path, tmp_path / "out3")
    # ... and on the compared grid
    write_compare(abl_dir, "abl__vs__ref.json", "bytestudent:abl",
                  "bytestudent:ref", LANGS3, DATASETS,
                  {"clean": 0.80, "corrupted": 0.20},
                  {"clean": 0.85, "corrupted": 0.40},
                  variants=("clean", "corrupted"), partial=True)
    config["tables"]["ablations"]["rows"][0]["allow_partial"] = True
    with pytest.raises(ValueError, match=r"abl__vs__ref.json.*grid"):
        mt.generate_tables(config, tmp_path, tmp_path / "out4")


def test_seed_compare_mismatch_is_an_error(tmp_path):
    """The compare file's systems and split must match the config; a
    mismatch names the file and the offending side."""
    config = minimal_config()
    write_minimal_cells(tmp_path)
    write_compare(tmp_path / "results/final/compare",
                  "s0__vs__sat-3l-sm_fp32.json", "bytestudent:OTHER/export",
                  SAT, LANGS3, DATASETS, {"clean": 0.8, "corrupted": 0.4},
                  {"clean": 0.9, "corrupted": 0.6})
    with pytest.raises(ValueError,
                       match=r"compares 'bytestudent:OTHER/export'"):
        mt.generate_tables(config, tmp_path, tmp_path / "out")
    write_compare(tmp_path / "results/final/compare",
                  "s0__vs__sat-3l-sm_fp32.json", "bytestudent:test/export",
                  SAT, LANGS3, DATASETS, {"clean": 0.8, "corrupted": 0.4},
                  {"clean": 0.9, "corrupted": 0.6}, split="dev")
    with pytest.raises(ValueError, match=r"split is 'dev'"):
        mt.generate_tables(config, tmp_path, tmp_path / "out")


def test_corrupted_variant_named_per_split(tmp_path):
    """On dev the corrupted build is sacrene: the builder reads the
    compare file's sacrene variant and refuses a compare file that lacks
    it."""
    config = minimal_config(split="dev", corrupted="sacrene")
    write_minimal_cells(tmp_path, variants=("clean", "sacrene"))
    write_compare(tmp_path / "results/final/compare",
                  "s0__vs__sat-3l-sm_fp32.json", "bytestudent:test/export",
                  SAT, LANGS3, DATASETS,
                  {"clean": 0.8, "sacrene": 0.4},
                  {"clean": 0.9, "sacrene": 0.6},
                  variants=("clean", "sacrene"), split="dev")
    out = tmp_path / "out"
    mt.generate_tables(config, tmp_path, out)
    tex = (out / "main.tex").read_text(encoding="utf-8")
    # the (short, 10 Dec) caption names the split's corrupted build
    assert "corrupted (sacrene)" in tex
    # a compare file without the split's corrupted build is an error
    write_compare(tmp_path / "results/final/compare",
                  "s0__vs__sat-3l-sm_fp32.json", "bytestudent:test/export",
                  SAT, LANGS3, DATASETS, {"clean": 0.8, "corrupted": 0.4},
                  {"clean": 0.9, "corrupted": 0.6}, split="dev")
    with pytest.raises(ValueError, match=r"no variant 'sacrene'"):
        mt.generate_tables(config, tmp_path, tmp_path / "out2")


def test_timing_glob_must_match_exactly_one(tmp_path):
    """A glob timing id resolves to exactly one file; several matches are
    an error naming them, none is a missing record (an em dash)."""
    timing = tmp_path / "results/speed2/timing_d31"
    write_timing(timing, "fastsat__sat-3l-sm__s256b4fp32__t1", 2200.0)
    write_timing(timing, "fastsat__sat-3l-sm__s256b4fp32__t4", 4400.0,
                 threads=4)
    write_timing(timing, "fastsat__sat-3l-sm__s256b1int8pc__t1", 5000.0)
    write_timing(timing, "fastsat__sat-3l-sm__s256b4int8pc__t4", 10000.0,
                 threads=4)
    write_timing(timing, "bytestudent__s0__fp32__t1", 24800.0,
                 kind="bytestudent", batch=None)
    write_timing(timing, "wtpsplit__sat-3l-sm__s64b32__t1", 570.0,
                 kind="wtpsplit")
    config = minimal_config()
    write_minimal_cells(tmp_path)
    write_compare(tmp_path / "results/final/compare",
                  "s0__vs__sat-3l-sm_fp32.json", "bytestudent:test/export",
                  SAT, LANGS3, DATASETS, {"clean": 0.8, "corrupted": 0.4},
                  {"clean": 0.9, "corrupted": 0.6})
    # the seed names no t4 record: the throughput cells are em dashes
    del config["students"]["seeds"][0]["timing_t4"]
    out = tmp_path / "out"
    mt.generate_tables(config, tmp_path, out)
    tex = (out / "main.tex").read_text(encoding="utf-8")
    assert "24{,}800 & 5.0 & -- & -- \\\\" in tex
    # two matches under one glob id: an error
    write_timing(timing, "fastsat__sat-3l-sm__s256b8int8pc__t4", 9000.0,
                 threads=4)
    config["sat_rows"][1]["timing_t4"] = \
        "fastsat__sat-3l-sm__s256b*int8pc__t4"
    with pytest.raises(ValueError, match=r"matches 2 files"):
        mt.generate_tables(config, tmp_path, tmp_path / "out2")


def test_validate_config_rejects_malformed():
    config = minimal_config()
    mt.validate_config(config)
    doc = minimal_config()
    doc["sat_rows"][0].pop("role")
    with pytest.raises(ValueError, match="exactly one row"):
        mt.validate_config(doc)
    doc = minimal_config()
    doc["corrupted_variant"] = "clean"
    with pytest.raises(ValueError, match="corrupted_variant"):
        mt.validate_config(doc)
    doc = minimal_config()
    doc["tables"]["nope"] = {}
    with pytest.raises(ValueError, match="unknown table name"):
        mt.validate_config(doc)
    doc = minimal_config()
    doc["students"]["seeds"][0].pop("compare")
    with pytest.raises(ValueError, match="misses required key 'compare'"):
        mt.validate_config(doc)
    doc = minimal_config()
    doc["inputs"].pop("ablations_compare_dir")
    with pytest.raises(ValueError,
                       match="inputs.ablations_compare_dir"):
        mt.validate_config(doc)
    doc = minimal_config()
    doc["figures"]["nope"] = {}
    with pytest.raises(ValueError, match="unknown figure name"):
        mt.validate_config(doc)


# ------------------------------------------------------------------ checker
def commit_generated(config: dict, root: Path) -> Path:
    """Generate every table and figure into root/paper (the committed
    location) and write the manifest -- what make_tables.py/make_figures.py
    main() do to a repo."""
    paper = root / "paper"
    doc = {"version": 2, "comment": ["test control file"], "outputs": {}}
    entries = mt.generate_tables(config, root, paper / "tables")
    doc.setdefault("outputs", {})["tables"] = entries
    if config.get("figures"):
        fig_entries = make_figures.generate_figure(config, root,
                                                   paper / "figures")
        doc["outputs"]["figures"] = fig_entries
    manifest = paper / "generated.json"
    manifest.write_text(json.dumps({
        "version": 2, "comment": ["test manifest"],
        "config_file": "paper/test_config.json", "outputs": doc["outputs"],
    }, indent=1) + "\n", encoding="utf-8")
    (root / "paper" / "test_config.json").write_text(
        json.dumps({"config": config}, indent=1) + "\n", encoding="utf-8")
    return paper


def checker_config(tmp_path, *, figure=False):
    """A small config whose every input exists under tmp_path (the
    checker regenerates from it)."""
    config = minimal_config()
    config["tables"]["tools"] = {"gate_files": ["s0__tools_gate.json"]}
    if not figure:
        config.pop("figures")
    write_minimal_cells(tmp_path)
    write_compare(tmp_path / "results/final/compare",
                  "s0__vs__sat-3l-sm_fp32.json", "bytestudent:test/export",
                  SAT, LANGS3, DATASETS, {"clean": 0.8, "corrupted": 0.4},
                  {"clean": 0.9, "corrupted": 0.6})
    write_punkt_gate(tmp_path)
    timing = tmp_path / "results/speed2/timing_d31"
    for tid, cps, th in (("fastsat__sat-3l-sm__s256b4fp32__t1", 2200.0, 1),
                         ("fastsat__sat-3l-sm__s256b4fp32__t4", 4400.0, 4),
                         ("fastsat__sat-3l-sm__s256b1int8pc__t1", 5000.0, 1),
                         ("fastsat__sat-3l-sm__s256b4int8pc__t4", 10000.0, 4),
                         ("bytestudent__s0__fp32__t1", 24800.0, 1),
                         ("bytestudent__s0__fp32__t4", 49600.0, 4)):
        write_timing(timing, tid, cps, threads=th,
                     kind="bytestudent" if tid.startswith("bytestudent")
                     else "fastsat",
                     batch=None if tid.startswith("bytestudent") else 32)
    write_timing(timing, "wtpsplit__sat-3l-sm__s64b32__t1", 570.0,
                 kind="wtpsplit")
    return config


def test_checker_passes_and_catches(tmp_path):
    paper = commit_generated(checker_config(tmp_path, figure=True),
                             tmp_path)
    failures, ok = check_numbers.check_generated(paper, tmp_path)
    assert failures == []
    assert any("match the manifest" in line for line in ok)

    # a changed result file -> the tables no longer regenerate
    cell = tmp_path / "results/final/test" / SAT / "en" / "ud__clean.json"
    doc = json.loads(cell.read_text(encoding="utf-8"))
    doc["f1"] = 0.999
    cell.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    failures, _ = check_numbers.check_generated(paper, tmp_path)
    assert any("does not match a fresh regeneration" in f
               for f in failures)

    # a missing timing record -> the regeneration fails
    cell.unlink()
    (tmp_path / "results/final/test" / SAT / "en" / "ud__clean.json") \
        .write_text(json.dumps({"f1": 0.9}), encoding="utf-8")
    (tmp_path / "results/speed2/timing_d31/wtpsplit__sat-3l-sm__s64b32__t1"
     ".json").unlink()
    failures, _ = check_numbers.check_generated(paper, tmp_path)
    assert any("regenerating the tables/figures" in f for f in failures)


def test_checker_fails_on_hand_edited_table(tmp_path):
    paper = commit_generated(checker_config(tmp_path), tmp_path)
    table = paper / "tables" / "main.tex"
    table.write_text(table.read_text(encoding="utf-8").replace(
        "seed 0", "seed 0 (edited)"), encoding="utf-8")
    failures, _ = check_numbers.check_generated(paper, tmp_path)
    assert any("main.tex" in f and "does not match" in f for f in failures)


def test_checker_fails_on_unnamed_generated_file(tmp_path):
    paper = commit_generated(checker_config(tmp_path), tmp_path)
    (paper / "tables" / "hand.tex").write_text(
        "\\begin{table}99.99\\end{table}\n", encoding="utf-8")
    failures, _ = check_numbers.check_generated(paper, tmp_path)
    assert any("hand.tex" in f and "not produced by the config" in f
               for f in failures)


def test_checker_fails_on_files_without_manifest(tmp_path):
    paper = commit_generated(checker_config(tmp_path), tmp_path)
    (paper / "generated.json").unlink()
    failures, _ = check_numbers.check_generated(paper, tmp_path)
    assert any("generated.json is missing" in f for f in failures)


def test_checker_fails_on_stale_manifest_sha(tmp_path):
    paper = commit_generated(checker_config(tmp_path), tmp_path)
    manifest = json.loads((paper / "generated.json")
                          .read_text(encoding="utf-8"))
    manifest["outputs"]["tables"][0]["sha256"] = "0" * 64
    (paper / "generated.json").write_text(
        json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    failures, _ = check_numbers.check_generated(paper, tmp_path)
    assert any("sha256 recorded in" in f for f in failures)


def test_checker_fails_on_stale_config_pointer(tmp_path):
    paper = commit_generated(checker_config(tmp_path), tmp_path)
    manifest = json.loads((paper / "generated.json")
                         .read_text(encoding="utf-8"))
    manifest["config_file"] = "paper/gone.json"
    (paper / "generated.json").write_text(
        json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    failures, _ = check_numbers.check_generated(paper, tmp_path)
    assert any("gone.json" in f for f in failures)


# ------------------------------------------- check 7: no synthetic in the PDF
def _synthetic_paper(tmp_path: Path) -> Path:
    """A minimal paper that \\inputs one table and \\includegraphics one
    figure, both under paper/tables and paper/figures."""
    paper = tmp_path / "paper"
    (paper / "sections").mkdir(parents=True)
    (paper / "tables").mkdir()
    (paper / "figures").mkdir()
    (paper / "main.tex").write_text("", encoding="utf-8")
    (paper / "sections" / "appendix.tex").write_text(
        "\\input{tables/main}\n\\includegraphics{figures/speed_accuracy}\n",
        encoding="utf-8")
    return paper


def test_checker_fails_on_synthetic_placeholder(tmp_path):
    """Check 7 (review P1, issue M7): a table the paper \\inputs that
    contains SYNTHETIC (case-insensitive, the placeholder tree's comment
    header) fails the check naming the file, and so does a figure whose
    JSON sidecar declares \"synthetic\": true; a referenced file that does
    not exists fails too."""
    paper = _synthetic_paper(tmp_path)
    (paper / "tables" / "main.tex").write_text(
        "% SYNTHETIC PLACEHOLDER -- NOT results\n\\begin{table}\\end{table}\n",
        encoding="utf-8")
    (paper / "figures" / "speed_accuracy.pdf").write_text(
        "%PDF-1.4 fake\n", encoding="utf-8")
    (paper / "figures" / "speed_accuracy.json").write_text(
        json.dumps({"synthetic": True, "points": []}) + "\n",
        encoding="utf-8")
    failures, _ok = check_numbers.check_no_synthetic(paper, tmp_path)
    assert any("tables/main.tex" in f and "SYNTHETIC" in f
               for f in failures), failures
    assert any("speed_accuracy.json" in f and "synthetic" in f
               for f in failures), failures
    # a marker in lower case fails too (the check is case-insensitive)
    (paper / "tables" / "main.tex").write_text(
        "% synthetic placeholder\n", encoding="utf-8")
    failures, _ok = check_numbers.check_no_synthetic(paper, tmp_path)
    assert any("tables/main.tex" in f for f in failures), failures
    # a referenced file that does not exist
    (paper / "sections" / "appendix.tex").write_text(
        "\\input{tables/gone}\n", encoding="utf-8")
    failures, _ok = check_numbers.check_no_synthetic(paper, tmp_path)
    assert any("tables/gone" in f and "does not exist" in f
               for f in failures), failures


def test_checker_synthetic_check_only_referenced_files(tmp_path):
    """The check 7 scope is what the paper \\inputs or \\includegraphics:
    a real referenced table passes, an UNREFERENCED synthetic file under
    paper/tables is not this check's business (check 6 flags it), and a
    sidecar without the synthetic flag passes."""
    paper = _synthetic_paper(tmp_path)
    (paper / "tables" / "main.tex").write_text(
        "% GENERATED FILE -- DO NOT EDIT BY HAND.\n", encoding="utf-8")
    (paper / "figures" / "speed_accuracy.pdf").write_text(
        "%PDF-1.4 real\n", encoding="utf-8")
    (paper / "figures" / "speed_accuracy.json").write_text(
        json.dumps({"figure": "speed_accuracy", "synthetic": False,
                   "points": []}) + "\n", encoding="utf-8")
    # never referenced by the paper: not check 7's business
    (paper / "tables" / "orphan.tex").write_text(
        "% SYNTHETIC PLACEHOLDER\n", encoding="utf-8")
    failures, ok = check_numbers.check_no_synthetic(paper, tmp_path)
    assert failures == []
    assert any("SYNTHETIC" in line for line in ok), ok
    # inputs outside paper/tables and paper/figures are ignored
    (paper / "numbers.tex").write_text("% synthetic mention\n",
                                       encoding="utf-8")
    (paper / "sections" / "appendix.tex").write_text(
        "\\input{numbers}\n\\input{tables/main}\n", encoding="utf-8")
    failures, _ = check_numbers.check_no_synthetic(paper, tmp_path)
    assert failures == []


def test_nothing_to_check_is_silent(tmp_path):
    paper = tmp_path / "paper"
    paper.mkdir()
    failures, ok = check_numbers.check_generated(paper, tmp_path)
    assert failures == [] and ok == []


# ------------------------------------------------------------------ repro
REPRO_RELEASED = {                    # (lang, corpus) -> released F1
    ("de", "ud"): 0.6267, ("de", "opus100"): 0.5334,
    ("de", "ersatz"): 0.6134, ("en", "ud"): 0.5666,
    ("en", "opus100"): 0.6893,
}


def write_repro_compare(compare_dir: Path, name: str, *,
                        ours: dict, macro_ours: float,
                        released: dict, macro_released: float,
                        macro_delta: float, model: str = "sat-3l") -> Path:
    """A compare file in the shape of compare_released.py's output (the
    two referee files under results/sateval/compare/): the subset the
    repro table reads -- per-cell ours/released/delta (a cell's delta is
    ours minus released, as compare_released.py records it) and the
    macros of the corrupted variant."""
    cells = []
    for (lang, corpus), ours_f1 in ours.items():
        released_f1 = released[(lang, corpus)]
        cells.append({
            "lang": lang, "dataset": f"{corpus}-corrupted-asr",
            "released_key": f"{corpus}-corrupted-asr",
            "ours": ours_f1, "released": released_f1,
            "delta": ours_f1 - released_f1,
        })
    doc = {
        "datasets": list(DATASETS), "our_metric": "f1",
        "released_metric": "u", "units": "F1 values are fractions on the "
        "0-1 scale", "within_points": 0.005,
        "models": {model: {
            "released_stem": model,
            "variants": {"corrupted": {
                "our_cells": len(cells), "n_cells": len(cells),
                "macro_ours": macro_ours, "macro_released": macro_released,
                "macro_delta": macro_delta, "cells": cells,
            }},
        }},
    }
    return write_json(compare_dir / name, doc)


def repro_config(mosesne: str, sacrene: str) -> dict:
    """A config whose only table is repro: it always reads the two
    committed compare files, independent of the config's split roots."""
    config = minimal_config()
    config["tables"] = {"repro": {"mosesne": mosesne, "sacrene": sacrene,
                                  "model": "sat-3l"}}
    return config


def test_repro_table_from_two_compare_files(tmp_path):
    """The repro table builds from two tiny compare files in the
    compare_released.py shape -- with one row per cell sorted by language
    then ud, opus100, ersatz, one known cell's formatted values, the macro
    row and no input-split dependence."""
    compare_dir = tmp_path / "results" / "sateval" / "compare"
    moses_ours = {("de", "ud"): 0.6438, ("de", "opus100"): 0.5318,
                  ("de", "ersatz"): 0.6139, ("en", "ud"): 0.5780,
                  ("en", "opus100"): 0.6922}
    sacre_ours = {("de", "ud"): 0.6438, ("de", "opus100"): 0.5312,
                  ("de", "ersatz"): 0.6139, ("en", "ud"): 0.5780,
                  ("en", "opus100"): 0.6917}
    write_repro_compare(compare_dir, "referee_mosesne.json",
                        ours=moses_ours, macro_ours=0.6220,
                        released=REPRO_RELEASED, macro_released=0.6040,
                        macro_delta=0.0180)
    write_repro_compare(compare_dir, "referee_sacrene.json",
                        ours=sacre_ours, macro_ours=0.6118,
                        released=REPRO_RELEASED, macro_released=0.6040,
                        macro_delta=0.0078)
    out = tmp_path / "tables"
    entries = mt.generate_tables(
        repro_config("results/sateval/compare/referee_mosesne.json",
                     "results/sateval/compare/referee_sacrene.json"),
        tmp_path, out)
    assert [e["table"] for e in entries] == ["repro"]
    tex = (out / "repro.tex").read_text(encoding="utf-8")
    assert "GENERATED FILE -- DO NOT EDIT BY HAND." in tex
    for name in ("referee_mosesne.json", "referee_sacrene.json"):
        assert f"results/sateval/compare/{name}" in tex
    rows = [ln for ln in tex.splitlines()
            if re.match(r"^[a-z]+ & (UD|OPUS-100|Ersatz) & ", ln)]
    assert len(rows) == 5
    assert [tuple(r.split(" & ")[:2]) for r in rows] == [
        ("de", "UD"), ("de", "OPUS-100"), ("de", "Ersatz"),
        ("en", "UD"), ("en", "OPUS-100")]
    key = ("en", "opus100")
    assert rows[-1] == (
        f"en & OPUS-100 & {mt.fmt_f1(REPRO_RELEASED[key])} & "
        f"{mt.fmt_f1(moses_ours[key])} & {mt.fmt_f1(sacre_ours[key])} & "
        f"{mt.fmt_diff(sacre_ours[key] - REPRO_RELEASED[key])} \\\\")
    macro = [ln for ln in tex.splitlines()
             if ln.startswith("\\multicolumn{2}{l}{Macro}")][0]
    assert macro == (f"\\multicolumn{{2}}{{l}}{{Macro}} & "
                     f"{mt.fmt_f1(0.6040)} & "
                     f"{mt.fmt_f1(0.6220)} & {mt.fmt_f1(0.6118)} & "
                     f"{mt.fmt_diff(0.0078)} \\\\")
    assert "sat-3l model at threshold 0.025" in tex


def test_repro_released_mismatch_raises(tmp_path):
    """The released F1 of every cell must be identical in the two compare
    files; a mismatch is an error naming the cell and both files."""
    compare_dir = tmp_path / "results" / "sateval" / "compare"
    cell = {("de", "ud"): 0.6438}
    write_repro_compare(compare_dir, "referee_mosesne.json", ours=cell,
                        macro_ours=0.6220,
                        released={("de", "ud"): 0.6267},
                        macro_released=0.6267, macro_delta=0.0180)
    write_repro_compare(compare_dir, "referee_sacrene.json", ours=cell,
                        macro_ours=0.6118,
                        released={("de", "ud"): 0.6268},   # differs
                        macro_released=0.6267, macro_delta=0.0078)
    with pytest.raises(
            ValueError,
            match=r"cell de/ud.*released F1 differs between "
                   r"results/sateval/compare/referee_mosesne.json"):
        mt.generate_tables(
            repro_config("results/sateval/compare/referee_mosesne.json",
                         "results/sateval/compare/referee_sacrene.json"),
            tmp_path, tmp_path / "out")


# ------------------------------------------------------------- check-inputs
def test_check_inputs_reports_missing(tmp_path, capsys):
    """--check-inputs lists every input file present/missing; a missing
    REQUIRED file (cells, compares, gates, coverage, secondary cells, the
    figure's library default) exits 1, a missing optional timing record
    does not."""
    config = checker_config(tmp_path)
    assert mt.check_inputs(config, tmp_path) == 0
    out = capsys.readouterr().out
    assert "0 required" in out
    # a missing required cell file
    (tmp_path / "results/final/test" / SAT / "en" / "ud__clean.json").unlink()
    assert mt.check_inputs(config, tmp_path) == 1
    out = capsys.readouterr().out
    assert "MISSING  cell" in out
    # a missing optional timing record (the student's t4) does not fail
    config2 = checker_config(tmp_path)
    (tmp_path / "results/speed2/timing_d31/bytestudent__s0__fp32__t4"
     ".json").unlink()
    assert mt.check_inputs(config2, tmp_path) == 0
    out = capsys.readouterr().out
    assert "optional" in out
    # the figure's library default is required
    config3 = checker_config(tmp_path, figure=True)
    (tmp_path / "results/speed2/timing_d31/wtpsplit__sat-3l-sm__s64b32__t1"
     ".json").unlink()
    assert mt.check_inputs(config3, tmp_path) == 1


# ------------------------------------------------------------- real repo
def test_real_repo_tables_and_figure_regenerate():
    """The committed tables, figure and sidecar must match a fresh
    regeneration from the control file paper/generated.json records (the
    committed state is the dev preview)."""
    failures, ok = check_numbers.check_generated(REPO / "paper", REPO)
    assert failures == []
    assert any("match the manifest" in line for line in ok)


def test_real_repo_manifest_names_every_generated_file():
    doc = mt.load_config(REPO / "paper" / "generated.json")
    # frozen on 10 Dec: the committed tables come from the final config
    assert doc["config_file"] == "paper/tables_config_final.json"
    named = set()
    for entry in mt.manifest_entries(doc):
        named.add(entry["path"])
        if entry.get("sidecar"):
            named.add(entry["sidecar"])
    committed = {p.relative_to(REPO).as_posix()
                 for d in ("tables", "figures")
                 for p in (REPO / "paper" / d).iterdir()
                 if p.is_file() and p.name != "README.md"}
    assert committed == named
    assert (REPO / doc["config_file"]).is_file()


def test_real_repo_repro_table_matches_generator(tmp_path):
    """The committed config entry points at the two committed referee
    compare files, and the committed paper/tables/repro.tex is exactly
    what the generator produces from them (from the final config, which
    the committed tables come from since the freeze)."""
    doc = mt.load_config(FINAL_CONFIG)
    cfg = doc["config"]["tables"]["repro"]
    assert cfg == {
        "mosesne": "results/sateval/compare/referee_sat3l_mosesne.json",
        "sacrene": "results/sateval/compare/referee_sat3l_sacrene.json",
        "model": "sat-3l"}
    for key in ("mosesne", "sacrene"):
        assert (REPO / cfg[key]).is_file()
    entries = mt.generate_tables(doc["config"], REPO, tmp_path / "tables")
    repro = [e for e in entries if e["table"] == "repro"][0]
    regen = (tmp_path / "tables" / "repro.tex").read_text(encoding="utf-8")
    committed = (REPO / "paper" / "tables" / "repro.tex").read_text(
        encoding="utf-8")
    assert regen == committed
    rows = [ln for ln in committed.splitlines()
            if re.match(r"^[a-z]+ & (UD|OPUS-100|Ersatz) & ", ln)]
    assert len(rows) == 28
    # the two configs' repro entries are identical (the table is the same
    # from either control file)
    preview = mt.load_config(PREVIEW_CONFIG)
    assert preview["config"]["tables"]["repro"] == cfg


def test_real_repo_final_numbers():
    """The committed (frozen) tables carry the test numbers the record
    states (STATUS.md, 10 Dec): SaT fp32 91.47/65.33, seed 0 82.30/44.75
    with -9.17 [-9.32, -9.01], the seed mean -9.44, the released seed's
    15.5x / 17.9x over the optimized SaT, Punkt -0.97 [-1.20, -0.73] over
    19 languages for seed 0."""
    main = (REPO / "paper" / "tables" / "main.tex").read_text("utf-8")
    assert "{sat-3l-sm fp32} & 91.47 & 65.33 &" in main
    assert "seed 0 & 82.30 & 44.75 &" in main
    assert "$-9.17$\\,{\\scriptsize$[-9.32, -9.01]$}" in main
    assert "\\emph{mean} & 82.03 & 44.72 & 67.28 & $-9.44$ & $-20.61$" in main
    assert "106{,}628 & 15.5 & 225{,}340 & 17.9" in main
    tools = (REPO / "paper" / "tables" / "tools.tex").read_text("utf-8")
    assert "Punkt & 19 & 91.36 & $-0.97\\, [-1.20, -0.73]$" in tools
    # the rewritten paper's tables (12 Dec): the two-model system, three
    # seeds, 85.15 / 45.08, -6.32 and -20.25 against sat-3l-sm; Punkt
    # +1.63 to +1.68 with the lowest CI bound +1.42 over 19 languages
    systems = (REPO / "paper" / "tables" / "systems.tex").read_text("utf-8")
    assert "sat-3l-sm & 91.47 & 65.33 & -- & -- & 2{,}675 &" in systems
    assert "General student & 82.03\\,{\\scriptsize$\\pm$0.28} & 44.72" \
        in systems
    assert ("85.15\\,{\\scriptsize$\\pm$0.05} & 45.08\\,{\\scriptsize$\\pm$0.24}"
            " & $-6.32$\\,{\\scriptsize$[-6.52, -6.12]$} & "
            "$-20.25$\\,{\\scriptsize$[-20.83, -19.83]$} & "
            "111{,}263$^{\\dagger}$ & 222{,}436$^{\\dagger}$ & 135.9") in systems
    frontier = (REPO / "paper" / "tables" / "frontier_pair.tex").read_text(
        "utf-8")
    assert ("Punkt & 19 & 2{,}600{,}192 & 91.36 & $+1.63$ to $+1.68$ & "
            "$+1.42$ & 0.30 &") in frontier
    assert ("NNSplit & 9 & 47{,}826 & 86.12 & $+6.40$ to $+6.50$ & $+6.02$ "
            "& 50.84 & $-7.11$ to $-6.78$ & $-6.17$") in frontier
    seeds = (REPO / "paper" / "tables" / "seeds.tex").read_text("utf-8")
    assert "$-0.19$\\,{\\scriptsize$[-0.20, -0.18]$}" in seeds


def test_real_repo_inputs_no_synthetic():
    """Check 7 on the committed paper: every table the paper \\inputs is a
    real generated file (no SYNTHETIC marker, no synthetic sidecar)."""
    failures, ok = check_numbers.check_no_synthetic(REPO / "paper", REPO)
    assert failures == []
    assert any("SYNTHETIC" in line for line in ok), ok


def test_preview_config_omits_secondary(tmp_path):
    """The secondary table is final-config only: the preview config has no
    tables.secondary entry (and no secondary_root input), so generating
    from it skips the table cleanly and no secondary.tex is committed."""
    doc = mt.load_config(PREVIEW_CONFIG)
    config = doc["config"]
    assert "secondary" not in config["tables"]
    assert config["inputs"].get("secondary_root") is None
    entries = mt.generate_tables(config, REPO, tmp_path / "tables")
    assert "secondary" not in [e["table"] for e in entries]
    assert not (tmp_path / "tables" / "secondary.tex").exists()
    # the committed (final-config) tables include it
    assert (REPO / "paper" / "tables" / "secondary.tex").exists()



def test_header_redacts_home_paths():
    """Input names with an absolute home path (bytestudent system ids)
    are written as <home> in the table header (release check B)."""
    class _Inputs:
        config = {"split": "test"}
        log = [("results/final/test/bytestudent:/home/someone/sat-cascade/x/en/ud__clean.json", "ab12")]
    head = mt._header("main", _Inputs())
    assert "/home/someone" not in head
    assert "bytestudent:<home>/sat-cascade/x/en/ud__clean.json  sha256=ab12" in head
