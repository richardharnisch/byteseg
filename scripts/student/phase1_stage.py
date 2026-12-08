#!/usr/bin/env python
"""Phase-1 stage step (Q24 deliverable C, step 5): copy everything the
lead pulls back into ONE directory.

Included: the driver/mem logs, the phase logs, the state markers, the
label plan, the data JSONs and manifests, the cut shards' SIDECARS and
target-store meta.json (provenance only), each run's train/dev logs,
best.json, corpus_manifest.json, dev_packs.json, config.json and best.pt,
the exported students (model.onnx + student.json), the dev cell JSONs and
the candidate-recall record.

Excluded by rule: corpus TEXT (the cut shards' .jsonl payload and the
probs.u8 target arrays - both stay on the desktop), every checkpoint
except best.pt (last.pt is the resume state, not a result), and the
run_eval pid/run logs (machine-local).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path


def copy_rel(src: Path, dst_root: Path, keep=None) -> bool:
    if not src.is_file():
        return False
    dst = dst_root / src.name if keep is None else dst_root / keep
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return True


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None,
                    help="default <work>/stage/phase1")
    ap.add_argument("--runs", nargs="+", default=None,
                    help="default: every <work>/runs/* with an export")
    args = ap.parse_args(argv)

    work = Path(args.work)
    out = Path(args.out) if args.out else work / "stage" / "phase1"
    if out.resolve() == work.resolve():
        sys.exit("error: --out must not be the work dir itself")
    out.mkdir(parents=True, exist_ok=True)
    n_files = 0
    n_bytes = 0
    manifest = {"copied": [], "written_at_utc":
                datetime.now(timezone.utc).strftime(
                    "%Y-%m-%dT%H:%M:%SZ"), "work": str(work)}

    def take(src: Path, rel: str) -> None:
        nonlocal n_files, n_bytes
        src = Path(src)
        if not src.is_file():
            return
        dst = out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        n_files += 1
        n_bytes += src.stat().st_size
        manifest["copied"].append(rel)

    # ---- driver logs, monitor, state, plan ----------------------------
    take(work / "driver.log", "driver.log")
    take(work / "mem.log", "mem.log")
    for p in sorted((work / "logs").glob("*.log")) if \
            (work / "logs").is_dir() else []:
        take(p, f"logs/{p.name}")
    for p in sorted((work / "state").rglob("*.done")) if \
            (work / "state").is_dir() else []:
        take(p, str(p.relative_to(work)))
    take(work / "label_plan.json", "label_plan.json")
    take(work / "phase1_candidate_recall.json",
         "dev/candidate_recall.json")
    take(work / "dev" / "candidate_recall.json",
         "dev/candidate_recall.json")

    # ---- data JSONs + manifests ---------------------------------------
    for p in sorted((work / "data").glob("*.json")) if \
            (work / "data").is_dir() else []:
        take(p, f"data/{p.name}")

    # ---- labels: provenance only (sidecars + targets meta.json) --------
    for cut in sorted((work / "cuts").rglob("*.json")) if \
            (work / "cuts").is_dir() else []:
        # the targets' ids.json lists document ids (URLs): provenance that
        # stays on the desktop with the text (R3 issue 7)
        if cut.name == "ids.json" and cut.parent.name.endswith(".targets"):
            continue
        take(cut, str(cut.relative_to(work)))
    for meta in sorted((work / "cuts").rglob("*.targets/meta.json")) if \
            (work / "cuts").is_dir() else []:
        take(meta, str(meta.relative_to(work)))

    # ---- runs: logs, best.json, best.pt, exports -----------------------
    runs_root = work / "runs"
    run_names = args.runs or (
        sorted(p.name for p in runs_root.iterdir()
               if (p / "export" / "student.json").is_file())
        if runs_root.is_dir() else [])
    for name in run_names:
        run = runs_root / name
        for f in ("config.json", "best.json", "corpus_manifest.json",
                  "dev_packs.json", "train_log.jsonl", "dev_log.jsonl",
                  "run.log"):
            take(run / f, f"runs/{name}/{f}")
        take(run / "best.pt", f"runs/{name}/best.pt")
        for f in ("model.onnx", "student.json"):
            take(run / "export" / f, f"runs/{name}/export/{f}")

    # ---- dev cells ------------------------------------------------------
    cells = work / "dev" / "cells"
    if cells.is_dir():
        for p in sorted(cells.rglob("*.json")):
            take(p, str(p.relative_to(cells.parent)))

    (out / "stage_manifest.json").write_text(
        json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"staged {n_files} files / {n_bytes / 1e6:.1f} MB -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
