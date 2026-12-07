#!/usr/bin/env python
"""Shared helpers for the advisor-review follow-up scripts (import only).

Conventions match the pilot exactly (results/pilot/PILOT.md):
- SaT probability path: predict_proba(text, stride=64, block_size=512,
  batch_size=32) per wtpsplit SaT.split() defaults; default thresholds
  0.25 (*-sm) / 0.025 otherwise (SaT._split.get_default_threshold);
  probability p at char position i means "boundary after char i", mapped
  to sentence-end offset i+1 (or the start of the whitespace run when the
  fire position is whitespace - identical to wtpsplit's
  indices_to_sentences + segments_to_offsets path; asserted in the tuner).
- MicroSplit predictions: candidate char offsets with native >= threshold.
- Non-paragraph F1 via microsplit.metrics2 with meta.json bootstrap units,
  clipped to the recorded cuts.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "v219"
OUT = ROOT / "results" / "pilot"

if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from microsplit import metrics2  # noqa: E402

TREEBANKS_17 = [
    "English-EWT", "English-GUM", "English-PUD",
    "French-GSD", "German-GSD", "Hindi-HDTB", "Italian-ISDT",
    "Korean-Kaist", "Polish-PDB", "Russian-PUD", "Russian-SynTagRus",
    "Russian-Taiga", "Spanish-AnCora", "Spanish-GSD", "Spanish-PUD",
    "Turkish-BOUN", "Turkish-IMST",
]
DEV_TBS = [tb for tb in TREEBANKS_17
           if (DATA / tb / "dev").is_dir() and tb != "Russian-Taiga"]
CONDITIONS = ["clean", "nopunct_all_lower", "nopunct_all"]
SAT_KWARGS = {"stride": 64, "block_size": 512, "batch_size": 32}
SAT_DEFAULT = {"sat-3l-sm": 0.25, "sat-3l": 0.025}
AUG_DEFAULT = 0.5
GRID = [round(float(x), 2) for x in np.arange(0.01, 1.00, 0.01)]
N_BOOT = 10000
SEED = 0


# ---------------- text / gold / units loading with cuts ----------------

def load_split_set(cuts: dict, key: str):
    """(cut_record, text, gold, para, units) for one recorded cut record.

    cuts dicts: dev_cuts.json keys '<tb>__dev__<variant>';
    test_cuts.json keys '<tb>__<variant>'; cuts_nopunct_all.json keys
    '<tb>__test__<variant>'.
    """
    rec = cuts[key]
    tb, variant = rec["treebank"], rec["variant"]
    split = rec.get("split", "test")
    d = DATA / tb / split / variant
    text = (d / "text.txt").read_text(encoding="utf-8")
    gold = set(json.loads((d / "gold.json").read_text(encoding="utf-8")))
    para = set(json.loads((d / "para.json").read_text(encoding="utf-8")))
    units = json.loads((DATA / tb / split / "meta.json").read_text(
        encoding="utf-8"))["units"][variant]
    cut = rec["cut"]
    if cut is not None:
        text = text[:cut]
        gold = {g for g in gold if g < cut}
        para = {p for p in para if p < cut}
        units = [u for u in units if u[1] <= cut]
        units += [[u[0], cut] for u in units if u[0] < cut < u[1]]
        units.sort()
    return rec, text, gold, para, units


def counts_nonpara(pred, gold, para, units):
    """Per-unit (tp, fp, fn) in nonpara mode."""
    return metrics2.counts_per_unit(pred, gold, para, units,
                                    mode=metrics2.NONPARA)


def counts_record(pred, gold, para, units) -> dict:
    """standard + nonpara per-unit counts and point F1s (pilot format)."""
    out = {}
    for mode in ("standard", "nonpara"):
        m = (metrics2.STANDARD if mode == "standard"
             else metrics2.NONPARA)
        tp, fp, fn = metrics2.counts_per_unit(
            pred, gold, para, units, mode=m)
        out[mode] = {"f1": metrics2.f1_from_counts(tp, fp, fn),
                     "tp": [int(x) for x in tp],
                     "fp": [int(x) for x in fp],
                     "fn": [int(x) for x in fn]}
    return out


# ---------------- SaT probability -> boundary offsets ----------------

def ws_pattern(text: str):
    """(is_whitespace per char, run-start index per whitespace char)."""
    n = len(text)
    ws = np.fromiter((c.isspace() for c in text), dtype=bool, count=n)
    is_start = ws & ~np.r_[False, ws[:-1]]
    starts = np.where(is_start, np.arange(n, dtype=np.int64), 0)
    run_start = np.maximum.accumulate(starts)
    return ws, run_start


def sat_pred_offsets(arr, thr, ws, run_start) -> set:
    """Boundary offsets for probs > thr, the split()-path convention.

    Reproduces the pilot's SaT path (indices_to_sentences + the
    split_on_input_newlines=True step + segments_to_offsets):
    - a fire at non-whitespace char i gives offset i+1;
    - a fire inside a whitespace run gives the run start (the position
      after the last non-whitespace char before the run);
    - the FINAL sentence end of the text is always a predicted boundary:
      the newline-split in SaT.split cuts the last segment at the text's
      trailing newline, and segments_to_offsets maps it to the position
      after the last non-whitespace character. (Mid-text paragraph ends
      are likewise always predicted by split(); they are removed by the
      nonpara metric on both sides and need no special handling here.)
    """
    pos = np.flatnonzero(arr > thr)
    out: set = set()
    if pos.size:
        offs = np.where(ws[pos], run_start[pos], pos + 1)
        out.update(offs.tolist())
    if ws.size:  # final boundary after the last non-whitespace character
        out.add(int(run_start[-1]) if bool(ws[-1]) else int(ws.size))
    return out


def sat_sweep_f1s(arr, text, gold, para, units,
                  thresholds=None) -> dict:
    """Nonpara F1 per threshold for one SaT probability array."""
    if thresholds is None:
        thresholds = GRID
    ws, run_start = ws_pattern(text)
    out = {}
    for thr in thresholds:
        pred = sat_pred_offsets(arr, thr, ws, run_start)
        tp, fp, fn = counts_nonpara(pred, gold, para, units)
        out[round(float(thr), 4)] = metrics2.f1_from_counts(tp, fp, fn)
    return out


def aug_sweep_f1s(cand, probs, gold, para, units,
                  thresholds=None) -> dict:
    """Nonpara F1 per threshold for MicroSplit candidate probs."""
    if thresholds is None:
        thresholds = GRID
    cand = np.asarray(cand, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float64)
    out = {}
    for thr in thresholds:
        pred = {int(c) for c, q in zip(cand, probs) if q >= thr}
        tp, fp, fn = counts_nonpara(pred, gold, para, units)
        out[round(float(thr), 4)] = metrics2.f1_from_counts(tp, fp, fn)
    return out


# ---------------- atomic file helpers (suspend-safe resume) ----------------

def atomic_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_npy(path: Path, arr) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, arr)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def timed(fn, *a, **k):
    """(result, seconds) with time.perf_counter (monotonic)."""
    t0 = time.perf_counter()
    out = fn(*a, **k)
    return out, time.perf_counter() - t0
