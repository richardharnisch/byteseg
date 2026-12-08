#!/usr/bin/env python
"""Export a trained byte student (Q23 checkpoint) as an evaluated system.

Usage:
  export_byte_student.py <best.pt> <out_dir> [--threshold T] [--threads N]
                         [--int8]

Writes <out_dir>/ holding exactly what `bytestudent:<dir>` systems need
(microsplit.final_eval.parse_system; run_eval.py --system bytestudent:<dir>):

  model.onnx    the ByteFC (or gated variant) exported through
                students.export_bytefc_onnx - the SAME ONNX file the timing
                path (students.StudentS3) and the dev evaluation run.
  student.json  arch (dim/width/dilations), receptive_field, threshold
                (default: the best dev threshold the trainer recorded in
                best.pt; --threshold overrides and the source is recorded),
                variant, name, the SOURCE CHECKPOINT's sha256, the ONNX
                sha256, the parity numbers and the best-dev criterion/step
                when the checkpoint records them.
  model.int8.onnx  (only with --int8; Q30 deliverable B, D18 ablation 4)
                dynamic int8 of model.onnx through ONNX Runtime's
                quantizer.  Variants are tried in the order per-channel ->
                pertensor -> per-channel Conv-only -> pertensor Conv-only
                (ORt's dynamic registry supports Conv, MatMul, Gather,
                ...; this architecture is Conv + Gather), and the FIRST
                variant whose session loads AND runs on the parity rows is
                kept; which one ran is recorded in student.json under
                "int8" (variant + quantized op types + fp32-vs-int8
                parity).  The int8 file is NOT read by the bytestudent:
                system of final_eval (that always runs model.onnx); it
                exists for the speed harness (run_timing.py --bytestudent)
                and for the lead's dev accuracy runs.

Checks before writing:
  - the checkpoint's declared receptive field matches the rebuilt arch
    (byte_student.load_checkpoint refuses otherwise);
  - export parity: PyTorch vs ONNX probabilities on synthetic byte rows
    (max |sigmoid difference| < 1e-4; logits reported too);
  - with --int8: fp32-vs-int8 parity - max abs logit difference on the
    same synthetic rows, plus boundary agreement (sets of sentence-end
    offsets, through OnnxByteStudent) on invented NON-TEST text of
    --int8-parity-chars characters;
  - end to end: OnnxByteStudent (StudentS3's own predict_proba /
    boundary_offsets over the exported ONNX) segments an invented
    multi-script string, including no-space-script candidates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def sha256_of_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


PARITY_TEXT = (
    "The quick brown fox jumps over the lazy dog. Пел я мёд. "
    "今天天气很好。明天会更冷。これはテストです。それもね。 "
    "ทดสอบภาษาไทยไม่มีช่องว่าง។ កន្ត្តីសម្រាប់ពិភព។ "
    "မြန်မာဘာသာစကား။ Is this the end?")


def onnx_op_report(path: Path) -> dict:
    """Node op-type counts + initializer dtype counts (what got quantized)."""
    from collections import Counter

    import onnx

    m = onnx.load(str(path), load_external_data=False)
    ops = Counter(n.op_type for n in m.graph.node)
    quantized = {k: v for k, v in ops.items()
                 if k.startswith(("Q", "DynamicQuantize", "QGather",
                                   "ConvInteger", "MatMulInteger"))}
    dtypes = Counter()
    for init in m.graph.initializer:
        n = 1
        for d in init.dims:
            n *= d
        dtypes[str(onnx.TensorProto.DataType.Name(init.data_type))] += n
    return {"n_nodes": sum(ops.values()), "op_types": dict(ops),
            "quantized_op_nodes": quantized,
            "initializer_param_dtypes": dict(dtypes)}


def _export_int8(out: Path, model, threshold: float, rows, threads: int,
                 parity_chars: int, student, parity_text: str) -> dict:
    """Quantize model.onnx -> model.int8.onnx, record variant + parity.

    Variant order: per-channel (ORt dynamic default registry) -> pertensor
    -> per-channel Conv-only -> pertensor Conv-only; the FIRST whose
    session loads and runs on the parity rows is kept.  Parity against
    fp32: max abs logit difference on the same synthetic rows, and
    boundary-offset agreement through OnnxByteStudent (the exact
    inference path of final_eval's bytestudent: system and run_timing's
    --bytestudent) on invented NON-TEST text of parity_chars characters.
    """
    import numpy as np

    src = out / "model.onnx"
    dst = out / "model.int8.onnx"
    from onnxruntime.quantization import QuantType, quantize_dynamic

    attempts = [
        ("perchannel", dict(per_channel=True)),
        ("pertensor", dict()),
        ("perchannel_conv_only", dict(per_channel=True,
                                      op_types_to_quantize=["Conv"])),
        ("pertensor_conv_only", dict(op_types_to_quantize=["Conv"])),
    ]
    chosen = None
    last_err = None
    for name, kw in attempts:
        try:
            t0 = time.perf_counter()
            quantize_dynamic(str(src), str(dst), weight_type=QuantType.QInt8,
                             **kw)
            quant_s = time.perf_counter() - t0
        except Exception as e:  # noqa: BLE001
            last_err = f"quantize_dynamic failed: {e}"
            dst.unlink(missing_ok=True)
            print(f"int8 {name}: FAILED ({last_err})", flush=True)
            continue
        try:
            from microsplit.students import _Onnx

            ort8 = _Onnx(dst, threads)
            logits8 = np.asarray(ort8.run("bytes", rows))
            if not np.isfinite(logits8).all():
                raise ValueError("non-finite int8 logits")
        except Exception as e:  # noqa: BLE001
            last_err = f"session/run failed: {e}"
            dst.unlink(missing_ok=True)
            print(f"int8 {name}: quantized but FAILED to run ({last_err})",
                  flush=True)
            continue
        chosen = (name, logits8, quant_s)
        break
    if chosen is None:
        raise SystemExit(f"no int8 variant ran for {src}: {last_err}")
    name, logits8, quant_s = chosen
    print(f"int8: kept variant {name} ({dst.stat().st_size / 1e6:.2f} MB, "
          f"{quant_s:.1f}s)", flush=True)

    # ---- fp32-vs-int8 parity -------------------------------------------
    logits32 = np.asarray(student.ort.run("bytes", rows))
    logit_diff = float(np.abs(logits8 - logits32).max())
    p32 = 1.0 / (1.0 + np.exp(-logits32.astype(np.float64)))
    p8 = 1.0 / (1.0 + np.exp(-logits8.astype(np.float64)))
    prob_diff = float(np.abs(p8 - p32).max())

    # boundary agreement on invented non-test text through the full path
    reps = 1 + max(1, parity_chars) // max(1, len(parity_text))
    text = (parity_text * reps)[:parity_chars]
    offs32 = student.boundary_offsets(text)
    from microsplit.byte_student import OnnxByteStudent
    from microsplit.model import MicroSplit

    ms = MicroSplit(model, threshold=threshold)
    stu8 = OnnxByteStudent(ms, dst, threads=threads)
    offs8 = stu8.boundary_offsets(text)
    inter = offs32 & offs8
    boundary = {
        "chars": len(text),
        "fp32_offsets": len(offs32),
        "int8_offsets": len(offs8),
        "common_offsets": len(inter),
        "fp32_only": sorted(offs32 - offs8),
        "int8_only": sorted(offs8 - offs32),
        "agreement_of_fp32": (len(inter) / len(offs32)
                              if offs32 else None),
    }
    print(f"int8 parity: max |logit diff| = {logit_diff:.3e}, "
          f"max |P diff| = {prob_diff:.3e} on {rows.shape[0]}x"
          f"{rows.shape[1]} synthetic bytes; boundaries on {len(text)} "
          f"invented chars: {boundary['common_offsets']}/"
          f"{boundary['fp32_offsets']} common (int8 "
          f"{boundary['int8_offsets']})", flush=True)
    return {
        "file": "model.int8.onnx",
        "variant": name,
        "method": "onnxruntime.quantization.quantize_dynamic "
                  "(weight_type=QInt8)",
        "quantize_wall_s": quant_s,
        **onnx_op_report(dst),
        "parity": {
            "rows": int(rows.shape[0]),
            "length": int(rows.shape[1]),
            "max_abs_logit_diff": logit_diff,
            "max_abs_prob_diff": prob_diff,
            "boundary_agreement": boundary,
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("best_pt", type=Path,
                    help="the trainer's best.pt (byte_student checkpoint)")
    ap.add_argument("out_dir", type=Path,
                    help="output dir (model.onnx + student.json)")
    ap.add_argument("--threshold", type=float, default=None,
                    help="override the threshold (default: the best dev "
                         "threshold recorded in the checkpoint)")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--parity-rows", type=int, default=4)
    ap.add_argument("--parity-len", type=int, default=4096)
    ap.add_argument("--int8", action="store_true",
                    help="also write model.int8.onnx (dynamic int8, "
                         "per-channel first; the variant that runs is kept "
                         "and recorded) with fp32-vs-int8 parity in "
                         "student.json (D18 ablation 4)")
    ap.add_argument("--int8-parity-chars", type=int, default=4000,
                    help="chars of invented non-test text for the "
                         "fp32-vs-int8 boundary agreement")
    args = ap.parse_args()

    import numpy as np
    import torch

    from microsplit import byte_student as bs
    from microsplit.byte_student import OnnxByteStudent, load_checkpoint
    from microsplit.model import MicroSplit
    from microsplit.students import export_bytefc_onnx

    ckpt_path = Path(args.best_pt)
    if not ckpt_path.is_file():
        raise SystemExit(f"checkpoint not found: {ckpt_path}")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)

    model, cfg, meta = load_checkpoint(ckpt_path,
                                       threshold=args.threshold)
    model.eval()
    threshold = float(meta["threshold"])
    print(f"checkpoint {ckpt_path}: variant {cfg.variant} dim {cfg.dim} "
          f"width {cfg.width} dilations {cfg.dilations} "
          f"rf {cfg.receptive_field} threshold {threshold} "
          f"(best criterion {meta.get('criterion')} @ step "
          f"{meta.get('step')})")

    # ---- export ---------------------------------------------------------
    onnx_path = out / "model.onnx"
    t0 = time.perf_counter()
    export_bytefc_onnx(model, onnx_path)
    export_s = time.perf_counter() - t0
    print(f"export: {onnx_path} ({onnx_path.stat().st_size / 1e6:.2f} MB, "
          f"{export_s:.1f}s)", flush=True)

    # ---- parity: PyTorch vs ONNX on synthetic byte rows ------------------
    rng = np.random.default_rng(1234)
    rows = rng.integers(0, 256, size=(args.parity_rows, args.parity_len),
                        dtype=np.uint8).astype(np.int64)
    with torch.inference_mode():
        logits_torch = model(torch.from_numpy(rows)).numpy()
    student = OnnxByteStudent(MicroSplit(model, threshold=threshold),
                              onnx_path, threads=args.threads)
    logits_onnx = student.ort.run("bytes", rows)
    parity_logit = float(np.abs(logits_onnx - logits_torch).max())
    p_torch = 1.0 / (1.0 + np.exp(-logits_torch.astype(np.float64)))
    p_onnx = 1.0 / (1.0 + np.exp(-logits_onnx.astype(np.float64)))
    parity_prob = float(np.abs(p_onnx - p_torch).max())
    print(f"parity: max |logit diff| = {parity_logit:.2e}, "
          f"max |P diff| = {parity_prob:.2e} on "
          f"{rows.shape[0]}x{rows.shape[1]} synthetic bytes", flush=True)
    if parity_prob >= 1e-4:
        raise SystemExit(f"parity FAILED (max |P diff| {parity_prob:.2e} "
                         ">= 1e-4)")

    # ---- int8 export + fp32-vs-int8 parity (D18 ablation 4) -------------
    int8_doc = None
    if args.int8:
        int8_doc = _export_int8(out, model, threshold, rows, args.threads,
                                int(args.int8_parity_chars), student,
                                PARITY_TEXT)

    # ---- end to end: the timing path over the export ---------------------
    # (multi-script invented text; the byte students must propose and
    # score no-space-script candidates - Q24 deliverable A)
    from microsplit.triggers import candidate_positions
    text = PARITY_TEXT * 3
    offs = student.boundary_offsets(text)
    assert isinstance(offs, set) and all(0 < o <= len(text) for o in offs)
    cand, probs = student.predict_proba(text)
    assert cand, "no candidates on the multi-script parity text"
    assert any(ord(text[p]) >= 0x2E80 for p in cand), (
        "no no-space-script candidate proposed")
    print(f"end-to-end: OnnxByteStudent segmented {len(text)} chars "
          f"-> {len(offs)} boundary offsets, {len(cand)} candidates",
          flush=True)

    doc = {
        "kind": "bytestudent",
        "name": cfg.name,
        "arch": cfg.arch_dict(),
        "receptive_field": int(cfg.receptive_field),
        "variant": cfg.variant,
        "threshold": threshold,
        "threshold_source": ("--threshold" if args.threshold is not None
                             else "checkpoint (best dev threshold)"),
        "source_checkpoint": {
            "path": str(ckpt_path),
            "sha256": sha256_of_file(ckpt_path),
        },
        "best": {"criterion": meta.get("criterion"),
                 "step": meta.get("step")},
        "sha256": {"model.onnx": sha256_of_file(onnx_path)},
        "sizes": {"model.onnx": onnx_path.stat().st_size},
        "parity": {
            "rows": int(rows.shape[0]),
            "length": int(rows.shape[1]),
            "max_abs_logit_diff": parity_logit,
            "max_abs_prob_diff": parity_prob,
            "end_to_end_chars": len(text),
            "end_to_end_offsets": len(offs),
        },
        "export_wall_s": export_s,
    }
    if int8_doc is not None:
        int8_path = out / "model.int8.onnx"
        doc["int8"] = int8_doc
        doc["sha256"]["model.int8.onnx"] = sha256_of_file(int8_path)
        doc["sizes"]["model.int8.onnx"] = int8_path.stat().st_size
    tmp = out / "student.json.tmp"
    tmp.write_text(json.dumps(doc, indent=1, ensure_ascii=False),
                   encoding="utf-8")
    tmp.replace(out / "student.json")
    print(f"wrote {out}/student.json", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
