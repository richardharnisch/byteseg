#!/usr/bin/env python
"""Measurement 1 (accuracy half): SaT speed/accuracy curve, accuracy side.

For one (model, backend, stride, batch) configuration:
- run list(SaT.split(text, stride=..., block_size=512, batch_size=...))
  ONCE per benchmark slice (10 test sets x {clean, nopunct_all_lower}),
  threshold = the model's wtpsplit default (0.25 for *-sm, 0.025 otherwise);
- pred offsets = microsplit.ud_text.segments_to_offsets(text, segments)
  UNION paragraph ends (hard boundaries, pilot protocol);
- non-paragraph F1 + standard F1 per set via microsplit.metrics2
  (units = the meta.json units restricted to the cut, probes.load_set);
- macro = mean over the 10 sets, per variant.

Threads do not change predictions in exact arithmetic; the process runs at
--threads (default 12, fastest on the idle machine).  One extra config was
re-run at 1 and 4 threads to verify macro-F1 stability (see report).

--verify-split replicates the pilot's check: sentences derived from
predict_proba + indices_to_sentences + the newline-split loop must equal
sat.split()'s own output, on Turkish-IMST__clean and Hindi-HDTB__clean.

Output: results/speed/acc/<model>__<backend>__s<stride>b<batch>.json
Wall time per slice is recorded (single pass, no warmup, 1 number only --
NOT a speed measurement; see sat_timing.py for the timed protocol).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_speed as cs  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--backend", choices=["onnx", "torch"], default="onnx")
    ap.add_argument("--stride", type=int, default=64)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--verify-split", action="store_true")
    args = ap.parse_args()

    cs.set_thread_env(args.threads)
    import numpy as np  # noqa: F401
    from microsplit import metrics2
    from microsplit.ud_text import segments_to_offsets

    thr = cs.default_threshold(args.model)

    backend_info: dict = {}
    if args.backend == "onnx":
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = args.threads
        so.inter_op_num_threads = 1
        from wtpsplit import SaT

        sat = SaT(args.model, ort_providers=["CPUExecutionProvider"],
                  ort_kwargs={"sess_options": so})
        sess = sat.model.ort_session
        eff = sess.get_session_options().intra_op_num_threads
        backend_info = {
            "onnx": {
                "providers": sess.get_providers(),
                "intra_op_num_threads_requested": args.threads,
                "intra_op_num_threads_effective": eff,
                "inter_op_num_threads": (
                    sess.get_session_options().inter_op_num_threads),
                "inputs": [(i.name, str(i.shape), i.type)
                           for i in sess.get_inputs()],
                "outputs": [(o.name, str(o.shape), o.type)
                            for o in sess.get_outputs()],
            }
        }
        assert eff == args.threads, "ONNX thread setting did not take effect"
    else:
        import torch

        torch.set_num_threads(args.threads)
        from wtpsplit import SaT

        sat = SaT(args.model)
        backend_info = {"torch": {
            "get_num_threads": torch.get_num_threads(),
            "requested": args.threads,
        }}
        assert torch.get_num_threads() == args.threads

    sat_kwargs = dict(stride=args.stride, block_size=512,
                      batch_size=args.batch)
    # split()'s own defaults that we keep: weighting="uniform",
    # pad_last_batch=False, split_on_input_newlines=True, threshold=Default.
    keys = sorted(cs.load_bench_text()["records"].keys())
    bench_meta = cs.load_bench_text()["records"]
    records = {}
    verify = {}
    t_all = time.perf_counter()
    for key in keys:
        rec = bench_meta[key]
        text, gold, para, units = cs.load_case(key)
        t0 = time.perf_counter()
        segs = list(sat.split(text, **sat_kwargs))
        dt = time.perf_counter() - t0
        pred = segments_to_offsets(text, segs) | para
        counts = {}
        for mode, m in (("standard", metrics2.STANDARD),
                        ("nonpara", metrics2.NONPARA)):
            tp, fp, fn = metrics2.counts_per_unit(
                pred, gold, para, units, mode=m)
            counts[mode] = {
                "f1": metrics2.f1_from_counts(tp, fp, fn),
                "tp": int(np.asarray(tp).sum()),
                "fp": int(np.asarray(fp).sum()),
                "fn": int(np.asarray(fn).sum()),
            }
        records[key] = {
            "treebank": rec["treebank"], "variant": rec["variant"],
            "chars": rec["chars"], "gold_n": len(gold),
            "para_n": len(para), "units_n": len(units),
            "n_segments": len(segs), "pred_n": len(pred),
            "wall_s_single_pass": dt,
            "counts": counts,
        }
        print(f"{key}: nonpara F1 {counts['nonpara']['f1']:.4f} "
              f"(std {counts['standard']['f1']:.4f}) "
              f"wall {dt:.1f}s", flush=True)

        if args.verify_split and key in ("Turkish-IMST__clean",
                                         "Hindi-HDTB__clean"):
            from wtpsplit.utils import indices_to_sentences

            probs = sat.predict_proba(text, **sat_kwargs)
            arr = probs if isinstance(probs, np.ndarray) else np.asarray(
                list(probs)[0])
            idx = np.where(arr > thr)[0]
            sents = indices_to_sentences(text, idx)
            new_sents = []
            for i, s in enumerate(sents):
                if i < len(sents) - 1 and s.endswith("\n"):
                    s = s[:-1]
                new_sents.extend(s.split("\n"))
            ok = (len(new_sents) == len(segs)
                  and all(a == b for a, b in zip(new_sents, segs)))
            verify[key] = {
                "split_sentences": len(segs),
                "derived_sentences": len(new_sents),
                "equal": bool(ok),
            }
            assert ok, f"{key}: derived path != split() output"

    macro = {}
    for mode in ("standard", "nonpara"):
        macro[mode] = {}
        for var in ("clean", "nopunct_all_lower"):
            vals = [records[k]["counts"][mode]["f1"]
                    for k in records if records[k]["variant"] == var]
            macro[mode][var] = sum(vals) / len(vals)

    doc = {
        "model": args.model, "backend": args.backend,
        "sat_split_kwargs": sat_kwargs,
        "threshold": thr,
        "threshold_rule": "wtpsplit 2.2.2 get_default_threshold (sm->0.25,"
                          " else 0.025), style=None path",
        "threads": args.threads,
        "backend_info": backend_info,
        "machine": cs.machine_info(),
        "verify_split": verify,
        "macro": macro,
        "records": records,
        "total_wall_s": time.perf_counter() - t_all,
    }
    name = (f"{args.model}__{args.backend}__s{args.stride}b{args.batch}"
            f"__t{args.threads}.json")
    cs.dump_json(cs.OUT / "acc" / name, doc)
    print(f"MACRO nonpara: clean {macro['nonpara']['clean']:.4f} "
          f"nopunct_all_lower {macro['nonpara']['nopunct_all_lower']:.4f}")
    print(f"wrote results/speed/acc/{name}")


if __name__ == "__main__":
    main()
