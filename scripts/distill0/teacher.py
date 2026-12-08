#!/usr/bin/env python
"""Teacher pass: sat-3l-sm per-character boundary probabilities (ONNX).

--device cpu (default, the G0c path): wtpsplit SaT on the ONNX CPU
provider, unchanged.  --device cuda: microsplit.fastinfer_gpu.FastSatGPU
on the CUDA execution provider - the same tokenizer, chunk plan (stride
256, block 512) and window averaging, fp32 accumulation instead of
wtpsplit's fp16 (microsplit.fastinfer_gpu's docstring has the parity
numbers); needs onnxruntime-gpu with the pip CUDA libraries.

--view clean (arm A1 targets):
  - predict_proba (stride 256, block 512) on the CLEAN train and dev text
    of every language, stored uint8 (round(p*255));
  - corrupted view (nopunct_all_lower) of train and dev text + the
    clean->corrupted index map, stored for the block builder;
  - A1 corrupted-view targets = mapped clean-view probabilities
    (boundary after clean char i -> boundary after the last kept
    non-space char at or before i; merged positions take the max), float
    max-then-quantize;
  - canonical token-target arrays for the clean view (spaces inherit the
    last non-space value);
  - dev gold: teacher probabilities on the CLEAN dev text thresholded at
    0.25 -> clean offsets, mapped to corrupted offsets (used by BOTH arms'
    checkpoint selection).

--view corr (arm A2 targets): predict_proba on the corrupted TRAIN text
(the corrupted view of the same training characters), same storage rule.

Per language outputs are skipped when they already exist (resumable).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as c  # noqa: E402

c.set_thread_env(10)

from microsplit import distill0 as d0  # noqa: E402


def teacher_probs(sat, text: str) -> np.ndarray:
    """predict_proba (sat-3l-sm ONNX, stride 256, block 512) -> float64
    per-char probabilities. predict_proba returns char probs where
    sigmoid(-inf) = 0 at positions that end no token."""
    out = sat.predict_proba(
        text, stride=d0.STRIDE, block_size=d0.BLOCK_SIZE,
        batch_size=d0.TEACHER_BATCH)
    return np.asarray(out if isinstance(out, np.ndarray) else list(out)[0],
                      dtype=np.float64)


def teacher_probs_gpu(gpu, text: str) -> np.ndarray:
    """The GPU engine's predict_proba (same stride/block as the CPU
    teacher; fp32 window averaging instead of wtpsplit's fp16 - see
    microsplit.fastinfer_gpu). Returns the same float64 per-char
    probabilities up to that documented accumulation difference."""
    out = gpu.predict_proba(text, stride=d0.STRIDE)
    return np.asarray(out if isinstance(out, np.ndarray) else list(out)[0],
                      dtype=np.float64)


def save_u8(path: Path, arr: np.ndarray) -> None:
    """Atomic uint8 dump (tmp + rename): a reboot or a concurrent reader
    never sees a half-written file next to a done marker."""
    c.save_u8_atomic(path, arr)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", choices=["clean", "corr"], required=True)
    ap.add_argument("--data-root", type=Path, default=c.DATA_ROOT)
    ap.add_argument("--langs", nargs="+", default=d0.LANGS)
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--splits", nargs="+", default=["train", "dev"])
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu",
                    help="teacher engine: cpu (default, unchanged: "
                         "wtpsplit SaT on the ONNX CPU provider) or "
                         "cuda (microsplit.fastinfer_gpu.FastSatGPU on "
                         "the CUDA execution provider; same stride/"
                         "block, fp32 averaging - see its docstring)")
    ap.add_argument("--ort-batch", type=int, default=d0.TEACHER_BATCH,
                    help="cuda only: chunk rows per ORT run (free "
                         "performance knob, no result change)")
    ap.add_argument("--tok-workers", type=int, default=0,
                    help="cuda only: piece-tokenizer worker processes "
                         "(0 = tokenize in-process)")
    args = ap.parse_args()
    c.set_thread_env(args.threads)

    predict = teacher_probs
    if args.device == "cpu":
        import onnxruntime as ort
        from wtpsplit import SaT
        so = ort.SessionOptions()
        so.intra_op_num_threads = args.threads
        so.inter_op_num_threads = 1
        sat = SaT(d0.TEACHER_MODEL, ort_providers=["CPUExecutionProvider"],
                  ort_kwargs={"sess_options": so})
        eff = sat.model.ort_session.get_session_options().intra_op_num_threads
        assert eff == args.threads, "ONNX thread setting did not take effect"
    else:
        from microsplit.fastinfer_gpu import CUDA_PROVIDERS, FastSatGPU

        sat = FastSatGPU(d0.TEACHER_MODEL, providers=CUDA_PROVIDERS,
                         onnx_batch=args.ort_batch,
                         stride=d0.STRIDE, block_size=d0.BLOCK_SIZE,
                         tok_workers=args.tok_workers)
        eff_providers = sat.sess.get_providers()
        if "CUDAExecutionProvider" not in eff_providers:
            raise SystemExit(
                "--device cuda: no CUDAExecutionProvider in the ONNX "
                f"session (providers {eff_providers})")
        print(f"teacher device cuda: providers {eff_providers}",
              flush=True)
        predict = teacher_probs_gpu

    corpus = args.data_root / "corpus"
    tdir = args.data_root / "targets"
    tdir.mkdir(parents=True, exist_ok=True)
    log = []

    for lang in args.langs:
        out = tdir / lang
        out.mkdir(parents=True, exist_ok=True)
        turkish = lang in d0.TURKISH
        if (out / f"done_{args.view}.json").exists():
            print(f"{lang}: {args.view} targets exist, skipping",
                  flush=True)
            continue
        t_lang = c.Timer(f"{lang} teacher[{args.view}]")
        rec: dict = {"lang": lang, "view": args.view,
                     "device": args.device}

        if args.view == "clean":
            for split in args.splits:
                text = (corpus / lang / f"{split}.txt").read_text(
                    encoding="utf-8")
                probs = predict(sat, text)
                save_u8(out / f"clean_{split}_probs.u8", d0.quantize_u8(probs))
                # canonical clean-view token targets (space fallback)
                save_u8(out / f"clean_{split}_targets.u8",
                        d0.canonical_full_u8(probs, text))
                view = d0.corrupt_text(text, turkish=turkish)
                c.write_text_atomic(out / f"corr_{split}_text.txt",
                                    view.text)
                c.savez_atomic(out / f"corr_{split}_map.npz",
                               kept_clean_idx=view.kept_clean_idx,
                               corr_pos_of_kept=view.corr_pos_of_kept)
                mapped = d0.map_clean_probs(probs, view, len(text))
                save_u8(out / f"corr_{split}_targets.u8",
                        d0.quantize_u8(d0.spread_full(mapped, view.text)))
                if split == "dev":
                    gold_clean = d0.boundary_offsets(probs, d0.THRESHOLD)
                    gold_corr = d0.map_offsets_clean_to_corr(
                        gold_clean, view, len(text))
                    c.dump_json_atomic(out / "dev_gold.json", {
                        "gold_clean": gold_clean, "gold_corr": gold_corr,
                        "threshold": d0.THRESHOLD,
                        "n_dev_chars": len(text),
                        "corr_dev_chars": len(view.text),
                    })
                rec[f"{split}_chars"] = len(text)
                rec[f"{split}_corr_chars"] = len(view.text)
        else:  # corrupted view itself (A2): train text only
            text = (out / "corr_train_text.txt").read_text(encoding="utf-8")
            probs = predict(sat, text)
            save_u8(out / "a2_corr_train_targets.u8",
                    d0.canonical_full_u8(probs, text))
            rec["corr_train_chars"] = len(text)

        rec["wall_s"] = t_lang.stop()
        log.append(rec)
        c.dump_json_atomic(out / f"done_{args.view}.json", rec)

    c.dump_json_atomic(tdir / f"teacher_{args.view}_log.json",
                       {"records": log})


if __name__ == "__main__":
    main()
