#!/usr/bin/env python3
"""rethreshold_copy.py - a copy of a byte-student export whose decision
threshold is chosen by a rule over a dev threshold sweep, leaving the
source export untouched.

The copy directory holds a relative symlink to the source's model.onnx and
a new student.json: `threshold` = the rule's choice
(apply_threshold.select, the same rules and tie-break), `threshold_exported`
= the source's exported threshold, and `threshold_selection` = rule, sweep
path and sha256, selected macros, source directory and the model.onnx
sha256.  `bytestudent:<copy>` then evaluates exactly like the source at the
new threshold.  The routed pair uses it twice: --rule clean for the
clean-text student, --rule sacrene for the general student.

Unlike apply_threshold.py this accepts a sweep whose `export` path names
the same student at another location: it requires the sweep's exported
threshold to equal the source's (or the sweep to be of the source
directory at its current threshold), and refuses an existing copy built
from another sweep or another model.

    python scripts/4_export/rethreshold_copy.py \\
        --source build/exports/p5-cleanonly48k-s0-best \\
        --sweep build/sweeps/devsets2/p5-cleanonly48k-s0-best.json \\
        --rule clean --out build/final_models/final-cleanonly48k-s0/clean-thr
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import apply_threshold  # noqa: E402


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--source", required=True, type=Path)
    ap.add_argument("--sweep", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--rule", choices=sorted(apply_threshold.RULES),
                    default="d35",
                    help="d35 (default): the joint clean+sacrene rule; "
                         "clean / sacrene: one text kind's rule (the "
                         "routed pair's per-model thresholds)")
    args = ap.parse_args(argv)

    raw = args.sweep.read_bytes()
    sweep = json.loads(raw)
    if sweep.get("split") != "dev":
        raise SystemExit("REFUSING: the sweep is not on dev data")
    src_sj = json.loads((args.source / "student.json").read_text("utf-8"))
    src_thr = float(src_sj.get("threshold_exported", src_sj["threshold"]))
    # a sweep run on the source directory itself after its own threshold
    # was re-set (the general student's export, swept on devsets2 after
    # apply_threshold.py) records the source's CURRENT threshold as its
    # exported one
    same_dir_current = (
        Path(sweep["export"]).resolve() == args.source.resolve()
        and float(sweep["exported_threshold"]) == float(src_sj["threshold"]))
    if float(sweep["exported_threshold"]) != src_thr and not same_dir_current:
        raise SystemExit(
            f"REFUSING: the sweep's exported threshold "
            f"{sweep['exported_threshold']} is not the source's {src_thr}")
    onnx = args.source / "model.onnx"
    model_sha = _sha256(onnx)
    best, sel = apply_threshold.select(sweep, args.rule)
    selection = {
        "rule": apply_threshold.RULES[args.rule], "rule_id": args.rule,
        "sweep": str(args.sweep),
        "sweep_sha256": hashlib.sha256(raw).hexdigest(),
        "sweep_export": sweep["export"], "source": str(args.source),
        "model_onnx_sha256": model_sha, **sel,
        "selected": float(best),
    }
    out_sj = args.out / "student.json"
    if out_sj.exists():
        prev = json.loads(out_sj.read_text("utf-8")).get("threshold_selection", {})
        if (prev.get("sweep_sha256") != selection["sweep_sha256"]
                or prev.get("model_onnx_sha256") != model_sha):
            raise SystemExit(f"REFUSING: {args.out} was built from another "
                             f"sweep or model")
    args.out.mkdir(parents=True, exist_ok=True)
    link = args.out / "model.onnx"
    if not link.exists():
        # relative, so the copy and its source can move together
        os.symlink(os.path.relpath(onnx.resolve(), args.out.resolve()), link)
    sj = dict(src_sj)
    if src_sj.get("threshold_selection"):
        sj["threshold_selection_of_source"] = src_sj["threshold_selection"]
    sj["threshold_exported"] = src_thr
    sj["threshold"] = float(best)
    # the exporter's threshold_source names the checkpoint's threshold,
    # which this copy replaces
    sj["threshold_source"] = (f"selected on development data "
                              f"(threshold_selection, rule {args.rule})")
    sj["threshold_selection"] = selection
    tmp = out_sj.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(sj, indent=1, ensure_ascii=False) + "\n", "utf-8")
    os.replace(tmp, out_sj)
    print(f"{args.out}: threshold {src_thr} -> {best} ({sel})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
