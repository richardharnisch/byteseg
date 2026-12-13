#!/usr/bin/env python3
"""threshold_sweep.py - a byte student's dev F1 at every threshold of a
grid, from ONE pass of inference per cell.

For each (lang, dataset, variant) cell of the dev evalsets: the student's
per-character boundary probabilities are computed once (the evaluated
inference path: OnnxByteStudent = StudentS3.predict_proba over
ByteScorer's window plan, as final_eval's bytestudent system), then for
every threshold t the boundaries are cut exactly as
StudentS3.boundary_offsets does (offsets_from_probs at t), mapped to the
official label positions and scored by final_eval.evaluate_cell (the
official scorer with its write-time checks). At the student's exported
threshold the per-cell F1 therefore equals run_eval's cell F1; pass
--check-root to assert that against existing run_eval cells.

Macro per variant = mean over languages of the per-language mean over
datasets (compare.py's macro).  Output JSON: grid, per-cell F1 per
threshold, macro per variant per threshold, and the argmax per variant.

This is a SELECTION tool for dev data only (it refuses --split test).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from byteseg.research import final_eval as fe  # noqa: E402


def default_grid() -> list[float]:
    return [round(0.05 * k, 2) for k in range(1, 20)]


def build_student(export_dir: Path, threads: int):
    """(OnnxByteStudent, student.json doc) - the same construction as
    final_eval.system_boundary_segmenter's bytestudent branch."""
    from byteseg.research.byte_student import (ByteStudentConfig, OnnxByteStudent,
                                         build_model)
    from byteseg.research.model import ByteScorer

    sj = json.loads((export_dir / "student.json").read_text(encoding="utf-8"))
    cfg = ByteStudentConfig.from_dict({
        **sj["arch"], "name": str(sj.get("name", "bytestudent")),
        "variant": str(sj.get("variant", "res")),
        "threshold": float(sj["threshold"])})
    model = build_model(cfg, seed=0)
    if int(model.receptive_field()) != int(sj["receptive_field"]):
        raise SystemExit("student.json receptive field does not match arch")
    ms = ByteScorer(model, threshold=float(cfg.threshold))
    return OnnxByteStudent(ms, export_dir / "model.onnx", threads=threads), sj


def macro(cell_f1: dict, langs, datasets) -> float:
    per_lang = []
    for l in langs:
        vals = [cell_f1[(l, d)] for d in datasets if (l, d) in cell_f1]
        if vals:
            per_lang.append(float(np.mean(vals)))
    return float(np.mean(per_lang)) if per_lang else float("nan")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export", required=True, type=Path,
                    help="export_byte_student.py output directory")
    ap.add_argument("--langs", nargs="+", required=True)
    ap.add_argument("--datasets", nargs="+", default=["ud", "opus100", "ersatz"])
    ap.add_argument("--variants", nargs="+", default=["clean", "sacrene"])
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--evalsets-root", type=Path, required=True)
    ap.add_argument("--grid", nargs="*", type=float, default=None)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--check-root", type=Path, default=None,
                    help="run_eval out-root whose cells of this student must "
                    "match the sweep at the exported threshold")
    ap.add_argument("--check-system-id", default=None,
                    help="system id of the student's run_eval cells under "
                    "--check-root (default bytestudent:<--export>; the "
                    "cells may name the export at another location)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    if args.split != "dev":
        raise SystemExit("REFUSING: threshold selection reads dev data only")

    from byteseg.research.fastinfer import offsets_from_probs

    grid = sorted(set(args.grid or default_grid()))
    student, sj = build_student(args.export, args.threads)
    t_exp = float(sj["threshold"])
    if t_exp not in grid:
        grid = sorted(set(grid) | {t_exp})
    sid = args.check_system_id or f"bytestudent:{args.export}"

    per_t = {t: {v: {} for v in args.variants} for t in grid}
    cells_meta = []
    checked = 0
    t0 = time.perf_counter()
    for lang in args.langs:
        for ds in args.datasets:
            for var in args.variants:
                path = fe.evalset_path(args.evalsets_root, lang, ds, var)
                if not path.is_file():
                    continue
                sentences = fe.load_sentences(path)
                text = fe.sateval.separator_for(lang).join(sentences)
                cand, probs = student.predict_proba(text)
                cp = np.zeros(len(text), dtype=np.float32)
                if cand:
                    cp[np.asarray(cand, dtype=np.int64) - 1] = probs
                for t in grid:
                    pos = fe.offsets_to_label_positions(
                        text, offsets_from_probs(text, cp, t))
                    res = fe.evaluate_cell(lang, sentences, lambda _x: pos, t)
                    per_t[t][var][(lang, ds)] = res["f1"]
                cells_meta.append({"lang": lang, "dataset": ds, "variant": var,
                                   "evalset": str(path), "n_chars": len(text)})
                if args.check_root is not None:
                    key = fe.CellKey(lang, ds, var)
                    cpath = fe.cell_path(args.check_root, sid, key)
                    if cpath.is_file():
                        ref = fe.load_cell_json(cpath)["f1"]
                        got = per_t[t_exp][var][(lang, ds)]
                        if abs(ref - got) > 1e-12:
                            raise SystemExit(
                                f"MISMATCH {lang}/{ds}/{var}: run_eval F1 "
                                f"{ref!r} vs sweep F1 {got!r} at the "
                                f"exported threshold {t_exp}")
                        checked += 1
        print(f"[{time.perf_counter() - t0:7.1f}s] {lang} done", flush=True)

    out = {"export": str(args.export), "exported_threshold": t_exp,
           "split": "dev", "grid": grid, "langs": args.langs,
           "datasets": args.datasets, "variants": args.variants,
           "cells": cells_meta, "checked_against_run_eval": checked,
           "macro": {}, "argmax": {}, "per_cell": {}}
    for v in args.variants:
        m = {str(t): macro(per_t[t][v], args.langs, args.datasets) for t in grid}
        out["macro"][v] = m
        best = max(grid, key=lambda t: (m[str(t)], t))   # ties -> higher t
        out["argmax"][v] = {"threshold": best, "macro": m[str(best)]}
        out["per_cell"][v] = {str(t): {f"{l}/{d}": f for (l, d), f in
                                       sorted(per_t[t][v].items())}
                              for t in grid}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    for v in args.variants:
        print(v, " ".join(f"{t:g}:{100 * out['macro'][v][str(t)]:.2f}"
                          for t in grid))
        print(v, "argmax", out["argmax"][v], "checked", checked)
    return 0


if __name__ == "__main__":
    sys.exit(main())
