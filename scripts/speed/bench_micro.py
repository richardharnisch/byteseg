#!/usr/bin/env python
"""Measurement 5: our fast model (results/runs/pilot-aug/best.pt) speed.

End-to-end throughput (string -> boundary offsets INCLUDING candidate
extraction, windowed scoring, threshold and paragraph-end union -
MicroSplit.boundaries semantics) on the benchmark text:

  bench20 : all 20 benchmark slices (~399k chars) - same text as the
            SaT accuracy runs
  time2   : the fixed SaT timing text (en-EWT__clean + ko-Kaist__clean) -
            directly comparable with the SaT throughput table

Backends:
  torch : MicroSplit.load(results/runs/pilot-aug/best.pt, threshold 0.5)
  onnx  : results/speed/pilot_aug_fp32.onnx (exported by
          scripts/speed/export_onnx_pilot.py), same windowing, parity
          against torch reported

Breakdown (instrumented replica, verified equal to the library path):
  cand_extract  paragraph_end_offsets + candidate_positions + utf-8
                encode + char_start_bytes + boundary_byte_offsets
  assembly      batch window tensor construction
  forward       ByteFC forward (torch model / ONNX session)
  readout       keep-mask + sigmoid gather into the probs array
  decision      threshold + paragraph-end union

Protocol: load gate before every run; 1 warm-up + 3 reps; perf_counter;
median + min/max; wall-vs-perf suspend watch with rep redo.

Output: results/speed/micro_<backend>__t<threads>__<textset>.json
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
    ap.add_argument("--backend", choices=["torch", "onnx"], required=True)
    ap.add_argument("--threads", type=int, required=True)
    ap.add_argument("--text-set", choices=["bench20", "time2"],
                    default="bench20")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--checkpoint",
                    default="results/runs/pilot-aug/best.pt")
    args = ap.parse_args()
    cs.set_thread_env(args.threads)

    import numpy as np
    from microsplit.datax import boundary_byte_offsets, char_start_bytes
    from microsplit.model import MicroSplit, inf_overlap, min_inf_win, \
        safe_margin
    from microsplit.triggers import candidate_positions, \
        paragraph_end_offsets

    ckpt = (cs.ROOT / args.checkpoint).resolve()
    ms = MicroSplit.load(ckpt, threshold=0.5)
    rf = ms.receptive_field
    print(f"loaded {ckpt}: rf {rf}, safe {ms.safe}, overlap {ms.overlap}, "
          f"inf_win {ms.inf_win}, threshold {ms.threshold}")
    assert safe_margin(rf) == ms.safe and inf_overlap(ms.safe) == ms.overlap
    assert ms.inf_win >= min_inf_win(ms.safe)

    # ---- forward backends -------------------------------------------------
    if args.backend == "torch":
        import torch

        torch.set_num_threads(args.threads)
        assert torch.get_num_threads() == args.threads
        backend_info = {"torch": {"get_num_threads": args.threads}}

        def forward(xs):
            return ms.model(xs)
    else:
        import torch  # noqa: F401  (for tensor numpy conversion)

        import onnxruntime as ort

        onnx_path = cs.OUT / "pilot_aug_fp32.onnx"
        assert onnx_path.exists(), (
            "run scripts/speed/export_onnx_pilot.py first")
        so = ort.SessionOptions()
        so.intra_op_num_threads = args.threads
        so.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(onnx_path), so,
                                    providers=["CPUExecutionProvider"])
        eff = sess.get_session_options().intra_op_num_threads
        assert eff == args.threads
        backend_info = {"onnx": {
            "intra_op_num_threads_effective": eff,
            "providers": sess.get_providers(),
            "inputs": [(i.name, str(i.shape)) for i in sess.get_inputs()],
            "outputs": [(o.name, str(o.shape)) for o in sess.get_outputs()],
        }}

        def forward(xs):
            return torch.from_numpy(sess.run(None, {"bytes": xs.numpy()})[0])

    bench = cs.load_bench_text()
    keys = ({"bench20": sorted(bench["records"].keys()),
             "time2": bench["time_text"]})[args.text_set]
    slices = [(k, cs.read_slice(k)) for k in keys]
    n_chars = sum(len(t) for _, t in slices)

    # ---- end-to-end path (string -> offsets, library semantics) -----------
    def boundaries_ms(text: str) -> set[int]:
        cand, probs = ms.predict_proba(text, batch_windows=8)
        preds = {p for p, q in zip(cand, probs) if q >= ms.threshold}
        return preds | paragraph_end_offsets(text)

    # ---- instrumented replica of MicroSplit.predict_proba ----------------
    pass_log: list[dict] = []

    def instrumented(text: str):
        t = {s: 0.0 for s in ("cand_extract", "assembly", "forward",
                              "readout", "decision")}
        p0 = time.perf_counter()
        drop = paragraph_end_offsets(text)
        cand = [p for p in candidate_positions(text) if p not in drop]
        enc = np.frombuffer(text.encode("utf-8"), dtype=np.uint8)
        starts = char_start_bytes(text)
        bb = boundary_byte_offsets(starts, cand)
        n = len(enc)
        probs = np.zeros(len(bb), dtype=np.float32)
        t["cand_extract"] += time.perf_counter() - p0

        ms.model.eval()
        windows = ms._windows(n, ms.inf_win)
        batch_windows = 8
        with torch.no_grad():
            for wi in range(0, len(windows), batch_windows):
                batch = windows[wi: wi + batch_windows]
                p0 = time.perf_counter()
                maxlen = max(we - ws for ws, we in batch)
                if batch[-1][1] >= n:
                    maxlen = max(maxlen, (batch[-1][1] - batch[-1][0])
                                 + ms.safe)
                xs = torch.zeros((len(batch), maxlen), dtype=torch.int64)
                for k, (ws, we) in enumerate(batch):
                    xs[k, : we - ws] = torch.from_numpy(
                        enc[ws:we].astype(np.int64))
                t["assembly"] += time.perf_counter() - p0

                p0 = time.perf_counter()
                logits = forward(xs)
                t["forward"] += time.perf_counter() - p0

                p0 = time.perf_counter()
                for k, (ws, we) in enumerate(batch):
                    is_first = ws == 0
                    is_last = we >= n
                    lo = int(np.searchsorted(bb, ws, side="left"))
                    hi = int(np.searchsorted(bb, we, side="left"))
                    if hi <= lo:
                        continue
                    local = bb[lo:hi] - ws
                    left_ok = 0 if is_first else ms.safe
                    right_ok = (we - ws) if is_last else (we - ws) - ms.safe
                    keep = (local >= left_ok) & (local < right_ok)
                    if not keep.any():
                        continue
                    sel = np.flatnonzero(keep)
                    q = torch.sigmoid(logits[k, torch.from_numpy(
                        local[sel])]).numpy()
                    probs[lo + sel] = q
                t["readout"] += time.perf_counter() - p0

        p0 = time.perf_counter()
        pred = {p for p, q in zip(cand, probs) if q >= ms.threshold}
        preds = pred | drop
        t["decision"] += time.perf_counter() - p0
        pass_log.append({"times": t, "n": n})
        return preds

    # ---- verification: replica == library path on every slice ------------
    verify = []
    for k, text in slices:
        cs.gate(f"micro verify {k}", args.threads)
        ref_cand, ref_probs = ms.predict_proba(text, batch_windows=8)
        ref_pred = ({p for p, q in zip(ref_cand, ref_probs)
                     if q >= ms.threshold} | paragraph_end_offsets(text))
        tw0 = time.time()
        pass_log.clear()
        rep_pred = instrumented(text)
        cs.append_activity(tw0, time.time(), args.threads)
        same = rep_pred == ref_pred
        verify.append({"slice": k, "pred_equal": bool(same),
                       "n_pred": len(rep_pred),
                       "n_ref_pred": len(ref_pred)})
        assert same, f"{k}: instrumented path != library path"

    # ---- timed end-to-end runs -------------------------------------------
    def one_pass():
        total = 0.0
        n_pred = 0
        for k, text in slices:
            t0 = time.perf_counter()
            out = boundaries_ms(text)
            total += time.perf_counter() - t0
            n_pred = len(out)
        return total

    cs.gate(f"micro warmup {args.backend} t{args.threads}",
            args.threads)
    tw0 = time.time()
    one_pass()
    cs.append_activity(tw0, time.time(), args.threads)

    res = cs.timed_reps(one_pass, reps=args.reps,
                        label=f"micro {args.backend} t{args.threads} "
                              f"{args.text_set}",
                        nthreads=args.threads, gate_each_rep=True)
    med = res["median_perf_s"]

    # ---- breakdown: 3 instrumented reps (gated) ---------------------------
    stage_by_rep = {}
    cs.gate(f"micro breakdown {args.backend} t{args.threads}",
            args.threads)
    stage_times: dict[str, list[float]] = {}
    for r in range(args.reps):
        tw0 = time.time()
        for k, text in slices:
            instrumented(text)
        cs.append_activity(tw0, time.time(), args.threads)
        rec = pass_log[-len(slices):]
        for s in ("cand_extract", "assembly", "forward", "readout",
                  "decision"):
            stage_times.setdefault(s, []).append(
                sum(x["times"][s] for x in rec))
    med_stage = {}
    for s, vals in stage_times.items():
        v = sorted(vals)
        n = len(v)
        med_stage[s] = v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1]
                                                      + v[n // 2])
    stage_by_rep = stage_times

    doc = {
        "backend": args.backend, "threads": args.threads,
        "text_set": args.text_set, "slices": keys, "chars": n_chars,
        "checkpoint": str(ckpt), "threshold": ms.threshold,
        "receptive_field": rf, "safe": ms.safe, "overlap": ms.overlap,
        "inf_win": ms.inf_win, "batch_windows": 8,
        "backend_info": backend_info,
        "machine": cs.machine_info(),
        "reps_perf_s": [r["perf_s"] for r in res["reps"]],
        "reps_wall_s": [r["wall_s"] for r in res["reps"]],
        "rep_gaps_wall_minus_perf_s": [r["gap_s"] for r in res["reps"]],
        "suspends": res.get("suspends", []),
        "gates": res.get("gates", []),
        "median_perf_s": med,
        "min_perf_s": res["min_perf_s"],
        "max_perf_s": res["max_perf_s"],
        "chars_per_s_median": n_chars / med,
        "chars_per_s_min": n_chars / res["max_perf_s"],
        "chars_per_s_max": n_chars / res["min_perf_s"],
        "breakdown_stage_by_rep_total_s": stage_by_rep,
        "breakdown_stage_median_s": med_stage,
        "breakdown_share": {s: med_stage[s] / sum(med_stage.values())
                            for s in med_stage},
        "verify_replica_vs_library": verify,
    }
    name = f"micro_{args.backend}__t{args.threads}__{args.text_set}.json"
    cs.dump_json(cs.OUT / name, doc)
    print(f"{name}: {n_chars} chars, end-to-end median {med:.2f}s -> "
          f"{n_chars / med:,.0f} chars/s; forward share "
          f"{med_stage.get('forward', 0) / sum(med_stage.values()):.0%}")


if __name__ == "__main__":
    main()
