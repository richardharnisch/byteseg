"""Q17b parity: the GPU teacher engine vs the CPU reference (desktop).

Runs microsplit.fastinfer_gpu.FastSatGPU (CUDA execution provider,
fp32-converted model - the engine wired into teacher.py --device cuda
and label_shard.py --engine onnxgpu) on the staged parity texts and
compares its per-character probabilities with the CPU teacher
reference (wtpsplit SaT, ONNX CPU, fp16 export - the exact distill0
targets pipeline) prepared by prepare_parity_refs.py on codeserver.

Slices: Latin, Cyrillic, Devanagari, Hangul (200k chars of web dev text
each) and CJK (ja/zh UD dev splits, ~20k chars each - see
prepare_parity_refs.py's text policy).

Reported per script and overall: max and mean absolute probability
difference, boundary counts, and boundary agreement at threshold 0.25
(Jaccard |intersection| / |union|, plus both one-sided rates).  Pass
targets (finding 3 of the Q17 transcript: fp32-converted vs the fp16
reference measured max |diff| 1.15e-3, 431/431 boundaries identical):
max |diff| < 5e-3 and boundary agreement >= 99.9% per script.

Usage (desktop, after G0c; one batched call, well under a minute on
the GPU):
    PYTHONPATH=<tree>/src <ortgpu-venv>/bin/python \
        scripts/desktop/parity_teacher_gpu.py \
        --stage <inputs>/parity [--ort-batch 128] \
        [--model sat-3l-sm] [--out parity.json]
Exit code: 0 pass, 1 fail, 2 environment error (no CUDA session).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if SRC.is_dir() and str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np  # noqa: E402

THRESHOLD = 0.25
MAX_ABS_MAX = 5e-3
MIN_BOUNDARY_AGREEMENT = 0.999


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=Path, required=True,
                    help="the dir prepare_parity_refs.py wrote "
                         "(texts/ + refs/ + meta.json)")
    ap.add_argument("--model", default="sat-3l-sm")
    ap.add_argument("--ort-batch", type=int, default=128)
    ap.add_argument("--tok-workers", type=int, default=0)
    ap.add_argument("--providers", default="cuda", choices=["cuda", "cpu"],
                    help="cuda = the bench path (CUDA EP, fp32-converted "
                         "model, refuses without a CUDA session); cpu = "
                         "codeserver validation only (CPU EP; dtype auto "
                         "-> the stock fp16 file): numbers are CPU "
                         "numbers, not measurements")
    ap.add_argument("--dtype", default="auto",
                    choices=["auto", "fp16", "fp32"],
                    help="model dtype: auto = the wired behaviour (fp32 "
                         "on CUDA, stock fp16 on CPU); fp32 = force the "
                         "fp32-CONVERTED model (codeserver validation "
                         "of deliverable A against the staged refs; "
                         "CUDA EP always converts anyway)")
    ap.add_argument("--only", nargs="+", default=None, metavar="NAME",
                    help="run a subset of the staged slices (codeserver "
                         "validation; the desktop bench runs all)")
    ap.add_argument("--out", type=Path, default=None,
                    help="write the result JSON here (for the bench "
                         "merge)")
    args = ap.parse_args()

    from microsplit.fastinfer_gpu import CUDA_PROVIDERS, FastSatGPU

    stage = args.stage
    meta = json.loads((stage / "meta.json").read_text(encoding="utf-8"))
    names = sorted(p.stem for p in (stage / "refs").glob("*.npy"))
    if args.only is not None:
        unknown = [n for n in args.only if n not in names]
        if unknown:
            print(f"unknown slice(s) {unknown}; staged: {names}",
                  file=sys.stderr)
            return 2
        names = [n for n in names if n in set(args.only)]
    if not names:
        print(f"no refs under {stage}/refs", file=sys.stderr)
        return 2
    refs = {n: np.load(stage / "refs" / f"{n}.npy") for n in names}
    texts = {n: (stage / "texts" / f"{n}.txt").read_text(encoding="utf-8")
             for n in names}
    for n in names:
        assert len(texts[n]) == len(refs[n]), (n, len(texts[n]),
                                               len(refs[n]))

    providers = (CUDA_PROVIDERS if args.providers == "cuda"
                 else ["CPUExecutionProvider"])
    total_chars = sum(len(t) for t in texts.values())
    print(f"parity: {len(names)} scripts, {total_chars:,} chars total, "
          f"model {args.model}, ort_batch {args.ort_batch}, providers "
          f"{args.providers}")
    print(f"reference: {meta['engine']['library']} "
          f"{meta['engine']['onnxruntime_version']} "
          f"({meta['engine']['providers'][0]}, "
          f"{meta['engine']['intra_op_num_threads']} threads)")
    gpu = FastSatGPU(args.model, providers=providers,
                     onnx_batch=args.ort_batch,
                     stride=meta["stride"], block_size=meta["block_size"],
                     tok_workers=args.tok_workers, dtype=args.dtype)
    try:
        eff = gpu.sess.get_providers()
        print(f"engine: providers {eff}, dtype {gpu.dtype}, "
              f"onnx {gpu.onnx_path} (session load {gpu.load_s:.1f}s)")
        if args.providers == "cuda" \
                and "CUDAExecutionProvider" not in eff:
            print("ERROR: no CUDAExecutionProvider in the session",
                  file=sys.stderr)
            return 2

        # one batched call over all scripts (identical rows to per-text
        # calls: every slice is far longer than the reduced block 510)
        t0 = time.perf_counter()
        got = gpu.predict_proba([texts[n] for n in names],
                                stride=meta["stride"])
        wall = time.perf_counter() - t0
        prof = gpu.profile_summary()
        print(f"gpu engine: {total_chars:,} chars in {wall:.1f}s "
              f"({total_chars / wall:,.0f} chars/s incl. load effects); "
              f"stage profile: " + ", ".join(
                  f"{k}={v:.2f}s" if isinstance(v, float) else f"{k}={v}"
                  for k, v in prof.items()
                  if k.endswith("_s") or k in ("n_rows", "n_calls")))
    finally:
        gpu.close()

    rows = []
    for n, p_gpu, p_ref in zip(names, got, (refs[n] for n in names)):
        assert len(p_gpu) == len(p_ref), (n, len(p_gpu), len(p_ref))
        d = np.abs(p_gpu.astype(np.float64) - p_ref.astype(np.float64))
        b_g = set(np.flatnonzero(p_gpu > THRESHOLD).tolist())
        b_r = set(np.flatnonzero(p_ref > THRESHOLD).tolist())
        union = b_g | b_r
        inter = b_g & b_r
        row = {
            "script": n, "chars": len(p_gpu),
            "max_abs_diff": float(d.max()),
            "mean_abs_diff": float(d.mean()),
            "n_bound_gpu": len(b_g), "n_bound_ref": len(b_r),
            "n_bound_union": len(union), "n_bound_intersection": len(inter),
            "boundary_agreement_jaccard": (len(inter) / len(union)
                                          if union else 1.0),
            "boundary_agreement_gpu_side": (len(inter) / len(b_g)
                                            if b_g else 1.0),
            "boundary_agreement_ref_side": (len(inter) / len(b_r)
                                           if b_r else 1.0),
        }
        rows.append(row)
        print(f"  {n:>15}: max|diff| {row['max_abs_diff']:.6f} "
              f"mean|diff| {row['mean_abs_diff']:.2e}  boundaries "
              f"gpu {row['n_bound_gpu']} ref {row['n_bound_ref']} "
              f"inter {row['n_bound_intersection']}  agreement "
              f"{row['boundary_agreement_jaccard']:.6f}")

    overall = {
        "model": args.model, "ort_batch": args.ort_batch,
        "tok_workers": args.tok_workers,
        "threshold": THRESHOLD, "n_scripts": len(rows),
        "total_chars": total_chars,
        "max_abs_diff": max(r["max_abs_diff"] for r in rows),
        "mean_abs_diff": float(np.mean([r["mean_abs_diff"]
                                         for r in rows])),
        "boundary_agreement_jaccard_min":
            min(r["boundary_agreement_jaccard"] for r in rows),
        "boundary_agreement_gpu_side_min":
            min(r["boundary_agreement_gpu_side"] for r in rows),
        "gpu_chars_per_s_wall": total_chars / wall,
        "engine_stage_profile_s":
            {k: round(v, 3) for k, v in prof.items()
             if isinstance(v, float)},
        "per_script": rows,
        "reference_engine": meta["engine"],
        "gpu_providers": eff,
        "gpu_dtype": gpu.dtype,
        "gpu_onnx": str(gpu.onnx_path),
    }
    ok = (overall["max_abs_diff"] < MAX_ABS_MAX
          and overall["boundary_agreement_jaccard_min"]
          >= MIN_BOUNDARY_AGREEMENT)
    overall["pass"] = bool(ok)
    print(f"overall: max|diff| {overall['max_abs_diff']:.6f}  "
          f"min boundary agreement (Jaccard) "
          f"{overall['boundary_agreement_jaccard_min']:.6f}")
    print(f"targets: max|diff| < {MAX_ABS_MAX}, agreement >= "
          f"{MIN_BOUNDARY_AGREEMENT}: {'PASS' if ok else 'FAIL'}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(overall, indent=1),
                            encoding="utf-8")
        print(f"wrote {args.out}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
