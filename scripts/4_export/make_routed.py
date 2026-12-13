#!/usr/bin/env python3
"""make_routed.py - build a routed system directory.

    python scripts/4_export/make_routed.py \\
        --clean  <packaged byte-student dir> \\
        --unpunct <packaged byte-student dir> \\
        --cutoff 0.013 [--upper-min 0.001] [--selection router_select.json] \\
        --out DIR

The output directory holds exactly what byteseg.routed.
RoutedSegmenter.load reads: ``routed.json`` and two model
subdirectories ``clean``/``unpunct``, each a normal byte-student model
directory exactly as byteseg.segmenter.ByteSegmenter.load reads
it (package the exports first with scripts/4_export/package_model.py
--byte-student-dir).  Every file of each export is symlinked into the
output with a RELATIVE target, so the whole tree (routed dir + the
packaged dirs it points at) can be moved together.  When both exports
hold the SAME model.onnx (sha256) - only the threshold differs - the
unpunct side shares the clean side's file through a relative symlink
(``unpunct/model.onnx -> ../clean/model.onnx``) instead of a second
link to its source.

routed.json records the router (kind punct_density, the cutoff, the
uppercase minimum, the punctuation set and the rule), both exports'
source paths, their thresholds and their model.onnx sha256 and size, and
a ``selection`` object: the router_select.py output given with
--selection (its path, sha256, best grid row and thresholds), or empty
without it (nothing is selected here).

Refusals (before anything is written):
- an export is not a packaged byte-student directory (no config.json
  with student.architecture "bytefc", or no model.onnx);
- an export's student.json lacks the threshold-selection record (a
  routed system's thresholds must come from a recorded selection, not
  from an unrecorded export);
- an export's config.json and student.json disagree on the threshold
  (the CLI reads config.json, the evaluator reads student.json; the
  routed system must not misstate its threshold);
- --out exists and is not empty.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from byteseg.routed import (  # noqa: E402
    MODEL_NAMES, ROUTED_FORMAT, ROUTER_KIND, ROUTER_RULE_DOC,
    SENTENCE_FINAL_PUNCT)


def sha256_of_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def load_export(name: str, d: Path) -> dict:
    """Validate one packaged byte-student export and return its record:
    threshold, model sha256/size, source path.  Refuses a directory
    that is not ByteSegmenter.load-readable or whose student.json lacks
    the threshold-selection record."""
    if not d.is_dir():
        raise SystemExit(f"--{name}: {d} not found")
    cfg_path = d / "config.json"
    if not cfg_path.is_file():
        raise SystemExit(
            f"--{name}: {cfg_path} not found - not a packaged byte-student "
            "directory. Package the export first: package_model.py "
            "--byte-student-dir <export> --out <dir>")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    student = cfg.get("student") or {}
    if student.get("architecture") != "bytefc":
        raise SystemExit(
            f"--{name}: {cfg_path}: student.architecture "
            f"{student.get('architecture')!r} != 'bytefc' (not a "
            "byte-student model directory)")
    onnx = d / "model.onnx"
    if not onnx.is_file():
        raise SystemExit(f"--{name}: no model.onnx in {d}")
    sj_path = d / "student.json"
    if not sj_path.is_file():
        raise SystemExit(
            f"--{name}: no student.json in {d} (the evaluator's "
            "bytestudent: path needs it; a packaged byte dir ships it)")
    sj = json.loads(sj_path.read_text(encoding="utf-8"))
    if not sj.get("threshold_selection"):
        raise SystemExit(
            f"--{name}: {sj_path} lacks the threshold-selection record "
            "(threshold_selection): a routed system's thresholds must "
            "come from a recorded selection. Run apply_threshold.py (or "
            "rethreshold_copy.py) on the export before packaging it.")
    cfg_thr = float(cfg["threshold"])
    if float(sj["threshold"]) != cfg_thr:
        raise SystemExit(
            f"--{name}: {cfg_path} declares threshold {cfg_thr} but "
            f"{sj_path} says {float(sj['threshold'])}; the CLI reads "
            "config.json and the evaluator reads student.json, so the "
            "routed system must not be built over disagreeing files")
    return {
        "export": str(d),
        "dir": name,          # the routed subdirectory's name
        "threshold": cfg_thr,
        "threshold_source": str(cfg.get("threshold_source", "")),
        "model_onnx": {"sha256": sha256_of_file(onnx),
                       "bytes": onnx.stat().st_size},
        "config_sha256": sha256_of_file(cfg_path),
        "student_json_sha256": sha256_of_file(sj_path),
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Build a routed system directory (routed.json + two "
                    "symlinked byte-student model subdirectories)")
    ap.add_argument("--clean", required=True, type=Path,
                    help="packaged byte-student dir of the CLEAN text "
                         "model (package_model.py --byte-student-dir)")
    ap.add_argument("--unpunct", required=True, type=Path,
                    help="packaged byte-student dir of the UNPUNCTUATED "
                         "text model")
    ap.add_argument("--cutoff", required=True, type=float,
                    help="the punct_density cutoff: text at or above it "
                         "routes to the clean model, below it to the "
                         "unpunct model")
    ap.add_argument("--upper-min", type=float, default=None,
                    help="also route to the clean model when the "
                         "share of uppercase among cased letters is at "
                         "least this (default: casing not used)")
    ap.add_argument("--selection", type=Path, default=None,
                    help="the router_select.py output that chose "
                         "--cutoff/--upper-min (recorded with its sha256; "
                         "refused if it names other values)")
    ap.add_argument("--out", required=True, type=Path,
                    help="output routed directory (create; must not "
                         "exist non-empty)")
    args = ap.parse_args()

    recs = {n: load_export(n, d) for n, d in
            (("clean", args.clean), ("unpunct", args.unpunct))}
    shared = (recs["clean"]["model_onnx"]["sha256"]
              == recs["unpunct"]["model_onnx"]["sha256"])

    out = args.out
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"--out {out} exists and is not empty")

    # symlink every export file into out/<name>/ with a RELATIVE target;
    # a shared model.onnx becomes one relative link inside the routed
    # tree (unpunct -> ../clean) instead of a second link to its source
    for name, src in (("clean", args.clean), ("unpunct", args.unpunct)):
        sub = out / name
        sub.mkdir(parents=True, exist_ok=True)
        for f in sorted(src.iterdir()):
            if not f.is_file() or f.name.startswith("."):
                continue
            link = sub / f.name
            if link.exists():
                continue
            if name == "unpunct" and shared and f.name == "model.onnx":
                os.symlink(os.path.join("..", "clean", "model.onnx"),
                           str(link))
            else:
                os.symlink(os.path.relpath(f, str(sub)), str(link))

    selection: dict = {}
    if args.selection is not None:
        import hashlib
        raw = args.selection.read_bytes()
        sel = json.loads(raw)
        best = sel["best"]
        if float(best["cutoff"]) != float(args.cutoff) or (
                best["upper_min"] != (None if args.upper_min is None
                                      else float(args.upper_min))):
            raise SystemExit(
                f"--selection {args.selection} chose cutoff "
                f"{best['cutoff']} / upper_min {best['upper_min']}, not "
                f"{args.cutoff} / {args.upper_min}")
        selection = {"file": str(args.selection),
                     "sha256": hashlib.sha256(raw).hexdigest(),
                     "rule": "argmax over the router grid of the mean "
                             "of the routed clean and sacrene dev macros "
                             "(the dev cells of the two threshold sweeps)",
                     "best": best,
                     "thresholds": {"clean": sel["clean_threshold"],
                                    "unpunct": sel["unpunct_threshold"]}}
    doc = {
        "format": ROUTED_FORMAT,
        "router": {
            "kind": ROUTER_KIND,
            "cutoff": float(args.cutoff),
            "upper_min": (None if args.upper_min is None
                          else float(args.upper_min)),
            "punctuation": SENTENCE_FINAL_PUNCT,
            "rule": ROUTER_RULE_DOC,
        },
        "models": {n: {k: v for k, v in recs[n].items() if k != "dir"}
                   for n in MODEL_NAMES},
        "selection": selection,
        "made_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "made_by": "scripts/4_export/make_routed.py",
        "shared_model_onnx": bool(shared),
    }
    # models.<name>.dir names the subdirectory (the "export" key keeps
    # the source path the files were symlinked from)
    for n in MODEL_NAMES:
        doc["models"][n]["dir"] = n
    (out / "routed.json").write_text(
        json.dumps(doc, indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8")

    print(f"routed system -> {out}")
    print(f"  router punct_density cutoff {args.cutoff}, upper_min "
          f"{args.upper_min}")
    for n in MODEL_NAMES:
        r = recs[n]
        print(f"  {n}: threshold {r['threshold']} "
              f"({r['threshold_source']}), model.onnx "
              f"{r['model_onnx']['bytes'] / 1e6:.1f} MB sha256 "
              f"{r['model_onnx']['sha256'][:16]}... from {r['export']}")
    print(f"  model.onnx "
          f"{'shared via a relative symlink' if shared else 'two distinct files'}")
    print("  selection: " + (doc["selection"].get("file")
                             or "empty (no --selection given)"))


if __name__ == "__main__":
    main()
