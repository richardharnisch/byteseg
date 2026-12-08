#!/usr/bin/env python
"""Export a trained byte student (Q23 checkpoint) as an evaluated system.

Usage:
  export_byte_student.py <best.pt> <out_dir> [--threshold T] [--threads N]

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

Checks before writing:
  - the checkpoint's declared receptive field matches the rebuilt arch
    (byte_student.load_checkpoint refuses otherwise);
  - export parity: PyTorch vs ONNX probabilities on synthetic byte rows
    (max |sigmoid difference| < 1e-4; logits reported too);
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
    tmp = out / "student.json.tmp"
    tmp.write_text(json.dumps(doc, indent=1, ensure_ascii=False),
                   encoding="utf-8")
    tmp.replace(out / "student.json")
    print(f"wrote {out}/student.json", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
