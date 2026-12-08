#!/usr/bin/env python
"""Evaluate one arm on the v219 dev sets (default) or test sets (opt-in).

- model: A0 = sat-1l-sm from the hub; A1/A2 = a local SaT directory
  (ONNX export of the fine-tuned student);
- predictions: list(sat.split(text, stride=S, block_size=512,
  batch_size=32)) -> segments_to_offsets | para, threshold FIXED at 0.25
  (passed explicitly; sat-1l-sm is an *-sm model so this is also
  wtpsplit's default);
- split: dev (default; decision D1, docs/STATUS.md - G0c is judged on
  the UD 2.19 dev splits of the same ten treebanks and must not read
  the test splits) or test (diagnostic only; reachable from run_full.sh
  solely through D0_EVAL_TEST=1);
- cuts: bench = the (treebank, variant) records of
  results/speed/bench_text.json, cut by the project's cut rule
  (scripts/speed/common_speed.py:compute_slice: last paragraph
  boundary within the final 1000 chars of the limit, else the last
  whitespace) with the test record's cut as the limit; test uses the
  cuts recorded in bench_text.json, dev recomputes the same kind of
  position on the dev text and takes the whole dev text when it is
  shorter (recorded per record); full = the whole text of the split;
- per-set counts (standard + nonpara) over the meta.json units are
  stored so analyze.py can bootstrap;
- --oracle (diagnostic, bench cut only, allowed on dev): best nonpara
  F1 over a threshold grid, computed from predict_proba through the
  pilot's verified derived-sentences path;
- --list: print the (treebank, variant, file, chars, cut) records that
  would be evaluated and exit; no model is loaded and nothing written.

Output: results/distill0/eval/<arm>_<split>_<cut>_s<stride>.json
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "speed"))
import _common as c  # noqa: E402
from common_speed import compute_slice  # noqa: E402

c.set_thread_env(10)

from microsplit import distill0 as d0  # noqa: E402
from microsplit import metrics2, probes, ud_text  # noqa: E402


def display_path(path) -> str:
    """Repo-relative when inside the repo, else the path as given."""
    try:
        return str(Path(path).resolve().relative_to(c.ROOT))
    except ValueError:
        return str(path)


def resolve_case(data_root, split: str, cut_arg: str, bench_meta: dict):
    """(text, gold, para, units, info) for one bench_text record.

    test: the fixed cut recorded in bench_text.json (that rule was
    applied to the test text when the file was built); dev (D1): the
    same rule re-applied to the dev text with the test record's cut as
    the limit, or the whole dev text when it is shorter (cut_mode
    "full" and dev_shorter_than_test_cut true in info); full: the whole
    text of the split. info carries the file read, its character count,
    the cut and the cut mode.
    """
    tb, variant = bench_meta["treebank"], bench_meta["variant"]
    path = Path(data_root) / tb / split / variant / "text.txt"
    full = path.read_text(encoding="utf-8")
    info = {"file": display_path(path), "file_chars": len(full),
            "cut": None, "cut_mode": "full"}
    if cut_arg == "bench":
        if split == "test":
            info["cut"] = bench_meta["cut"]
            info["cut_mode"] = bench_meta.get("cut_mode", "full")
        else:
            limit = bench_meta["cut"]
            info["test_cut"] = limit
            info["dev_shorter_than_test_cut"] = len(full) <= limit
            if info["dev_shorter_than_test_cut"]:
                info["cut"], info["cut_mode"] = len(full), "full"
            else:
                info["cut"], info["cut_mode"] = compute_slice(
                    full, limit=limit)
    text, gold, para, units = probes.load_set(
        data_root, tb, split, variant, cut=info["cut"])
    return text, gold, para, units, info


def list_records(bench: dict, split: str, cut_arg: str, data_root) -> None:
    """Dry check: the records --split/--cut would evaluate (no model)."""
    print(f"split {split} cut {cut_arg} "
          f"records {len(bench['records'])} data_root {data_root}")
    total = 0
    for key in sorted(bench["records"]):
        meta = bench["records"][key]
        _, _, _, _, info = resolve_case(data_root, split, cut_arg, meta)
        total += (info["cut"] if info["cut"] is not None
                  else info["file_chars"])
        extra = ""
        if "test_cut" in info:
            extra = (f" test_cut={info['test_cut']}"
                     f" dev_shorter_than_test_cut={info['dev_shorter_than_test_cut']}")
        print(f"{key}: treebank={meta['treebank']} "
              f"variant={meta['variant']} file={info['file']} "
              f"chars={info['file_chars']} cut={info['cut']} "
              f"cut_mode={info['cut_mode']}{extra}")
    print(f"total evaluated chars: {total}")


def out_name(args) -> str:
    return f"{args.arm}_{args.split}_{args.cut}_s{args.stride}.json"


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm",
                    help="arm label, e.g. A0 (not needed with --list)")
    ap.add_argument("--model",
                    help="hub name (A0) or local model dir (A1/A2)")
    ap.add_argument("--split", choices=["dev", "test"], default="dev",
                    help="UD 2.19 split to evaluate (default: dev, "
                         "decision D1 in docs/STATUS.md)")
    ap.add_argument("--cut", choices=["bench", "full"], default="bench")
    ap.add_argument("--stride", type=int, default=d0.STRIDE)
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--oracle", action="store_true")
    ap.add_argument("--list", action="store_true",
                    help="print the records that would be evaluated "
                         "(treebank, variant, file, chars, cut) and exit")
    ap.add_argument("--out-dir", type=Path,
                    default=c.RESULTS / "eval")
    return ap


def main(argv=None) -> None:
    ap = build_parser()
    args = ap.parse_args(argv)
    c.set_thread_env(args.threads)

    bench = c.json.loads(c.BENCH_TEXT.read_text(encoding="utf-8"))
    if args.list:
        list_records(bench, args.split, args.cut, c.V219)
        return
    if not args.arm or not args.model:
        ap.error("--arm and --model are required unless --list is given")

    import onnxruntime as ort
    from wtpsplit import SaT
    so = ort.SessionOptions()
    so.intra_op_num_threads = args.threads
    so.inter_op_num_threads = 1
    sat = SaT(args.model, ort_providers=["CPUExecutionProvider"],
              ort_kwargs={"sess_options": so})
    eff = sat.model.ort_session.get_session_options().intra_op_num_threads
    assert eff == args.threads, "ONNX thread setting did not take effect"

    keys = sorted(bench["records"])
    sat_kwargs = dict(stride=args.stride, block_size=d0.BLOCK_SIZE,
                      batch_size=32, threshold=d0.THRESHOLD)
    records = {}
    t_all = time.perf_counter()
    for key in keys:
        rec_meta = bench["records"][key]
        text, gold, para, units, info = resolve_case(
            c.V219, args.split, args.cut, rec_meta)
        t0 = time.perf_counter()
        segs = list(sat.split(text, **sat_kwargs))
        dt = time.perf_counter() - t0
        pred = ud_text.segments_to_offsets(text, segs) | set(para)
        out_counts = {}
        for mode, m in (("standard", metrics2.STANDARD),
                        ("nonpara", metrics2.NONPARA)):
            tp, fp, fn = metrics2.counts_per_unit(pred, gold, para, units,
                                                  mode=m)
            out_counts[mode] = {
                "f1": metrics2.f1_from_counts(tp, fp, fn),
                "tp": [int(x) for x in tp],
                "fp": [int(x) for x in fp],
                "fn": [int(x) for x in fn],
            }
        rec = {
            "treebank": rec_meta["treebank"], "variant": rec_meta["variant"],
            "split": args.split, **info,
            "chars": len(text), "gold_n": len(gold), "para_n": len(para),
            "units_n": len(units), "n_segments": len(segs),
            "wall_s_single_pass": dt,
            "counts": out_counts,
        }
        if args.oracle and args.cut == "bench":
            probs = np.asarray(sat.predict_proba(
                text, stride=args.stride, block_size=d0.BLOCK_SIZE,
                batch_size=32))
            orc = d0.oracle_threshold_f1(text, probs, gold, para, units)
            rec["oracle"] = {"f1": orc["oracle_f1"],
                             "threshold": orc["oracle_threshold"]}
            rec["probs_max"] = float(probs.max())
        records[key] = rec
        print(f"{key}: nonpara F1 {out_counts['nonpara']['f1']:.4f} "
              f"(std {out_counts['standard']['f1']:.4f}) "
              f"wall {dt:.1f}s", flush=True)

    macro = {}
    for mode in ("standard", "nonpara"):
        macro[mode] = {}
        for var in ("clean", "nopunct_all_lower"):
            vals = [records[k]["counts"][mode]["f1"] for k in records
                    if records[k]["variant"] == var]
            macro[mode][var] = sum(vals) / len(vals)
    doc = {
        "arm": args.arm, "model": args.model, "split": args.split,
        "cut": args.cut,
        "stride": args.stride, "threshold": d0.THRESHOLD,
        "sat_split_kwargs": {k: v for k, v in sat_kwargs.items()},
        "threads": args.threads,
        "macro": macro, "records": records,
        "total_wall_s": time.perf_counter() - t_all,
    }
    name = out_name(args)
    c.dump_json_atomic(args.out_dir / name, doc)
    print(f"MACRO nonpara ({args.split}, {args.cut}): "
          f"clean {macro['nonpara']['clean']:.4f} "
          f"nopunct_all_lower {macro['nonpara']['nopunct_all_lower']:.4f}")
    print(f"wrote {args.out_dir / name}")


if __name__ == "__main__":
    main()
