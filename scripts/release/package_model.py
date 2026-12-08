#!/usr/bin/env python
"""Package a student segmenter for release: a model directory for
``microsplit.Segmenter.load`` (Q12 installable inference package).

Input is either an existing ONNX export

    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 15 \\
        .venv/bin/python scripts/release/package_model.py \\
        --onnx results/speed2/students/s1_8L_d192_w128.onnx \\
        --config s1_8L_d192_w128 --out "$TMPDIR/models/s1-fp32"

or a trained checkpoint (run directory with best.pt/best.json/
run_config.json, exported like scripts/student/export_student.py):

    ... package_model.py --run results/student/p1a --out "$TMPDIR/models/s1"
        [--int8]   # dynamic per-channel quantization (QInt8), like
                   # export_student.py / quantize_sat.py

The output directory holds exactly what Segmenter.load reads:

- model.onnx: the fp32 or int8 student export (one precision per
  directory; --precision, default derived from the --onnx file name);
- config.json: format, student architecture name + parameters, threshold
  (+ its source), tokenizer name + revision, precision, microsplit
  package version, sha256 (+ size) of every file;
- tokenizer.json: facebookAI/xlm-roberta-base at the pinned revision
  (offline use; verified identical ids/offsets to transformers'
  AutoTokenizer - see src/microsplit/segmenter.py);
- README.md: model card template, TODO fields for training data,
  results and licence.

The tokenizer file comes from the Hugging Face cache at the pinned
revision (HF_HUB_OFFLINE=1 by default; override with --tokenizer-json
FILE or by unsetting the variable).  Model directories are large and
belong OUTSIDE the repository (e.g. under $TMPDIR).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

XLMR_NAME = "facebookAI/xlm-roberta-base"
XLMR_REVISION = "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089"
CONFIG_FORMAT = "microsplit-model/1"
DEFAULT_BATCH = 16        # students.StudentS1 default (the measured cfg)


def sha256_of_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def tokenizer_json_path(args) -> Path:
    if args.tokenizer_json:
        p = Path(args.tokenizer_json)
        if not p.is_file():
            raise SystemExit(f"--tokenizer-json: {p} not found")
        return p
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(args.tokenizer_name, "tokenizer.json",
                                revision=args.tokenizer_revision))


def check_onnx_inputs(onnx_path: Path, expected: tuple[str, ...]) -> None:
    import onnx

    model = onnx.load(str(onnx_path), load_external_data=False)
    got = tuple(i.name for i in model.graph.input)
    if got != expected:
        raise SystemExit(
            f"{onnx_path}: ONNX graph inputs {got} != expected {expected} "
            "(not an S1 student export?)")


def model_card(cfg_doc: dict) -> str:
    p = cfg_doc["student"]["params"]
    tok = cfg_doc["tokenizer"]
    return f"""# microsplit student segmenter `{cfg_doc['student']['name']}`

Sentence segmentation model of the `microsplit` inference package
({cfg_doc['microsplit_version']}): a distilled "student" of SaT (Segment
any Text), running entirely on ONNX Runtime.  See the repository README
("Install and use") for usage.

## Model facts

| field | value |
|---|---|
| architecture | S1 deep-narrow subword transformer (sliding-window attention) |
| config name | `{cfg_doc['student']['name']}` |
| layers / d_model / ffn / heads | {p['layers']} / {p['d_model']} / {p['ffn']} / {p['heads']} |
| attention window / chunk (tokens) | {p['window']} / {p['chunk']} |
| vocab | {p['vocab']} (XLM-R) |
| precision | {cfg_doc['precision']} (ONNX, CPUExecutionProvider) |
| threshold | {cfg_doc['threshold']} ({cfg_doc['threshold_source']}) |
| tokenizer | `{tok['name']}` @ `{tok['revision']}` (shipped as `tokenizer.json`) |

## Training data

TODO: dataset(s), size, languages, teacher (SaT variant), decontamination.

## Results

TODO: benchmark results, speed and accuracy vs the teacher.

## Licence

TODO: licence of this model and of the training data.

## Intended use / limitations

TODO: fill in after training (the release candidate exports are
untrained: random-init weights, for packaging and speed tests only).
"""


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Package a student ONNX or checkpoint into a "
                    "microsplit model directory (see module docstring)")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--onnx", type=Path,
                     help="existing student ONNX export (fp32 or int8)")
    src.add_argument("--run", type=Path,
                     help="training run directory holding best.pt "
                          "(exported here like export_student.py)")
    ap.add_argument("--config", default=None,
                    help="S1_CONFIGS key (default: --onnx file name stem, "
                         "or run_config.json for --run)")
    ap.add_argument("--out", type=Path, required=True,
                    help="output model directory (create; keep outside "
                         "the repository, e.g. under $TMPDIR)")
    ap.add_argument("--threshold", type=float, default=None,
                    help="boundary threshold (default: best.json for "
                         "--run, else the config default 0.5)")
    ap.add_argument("--precision", choices=("fp32", "int8"), default=None,
                    help="declared precision (default: int8 iff the "
                         "--onnx file name contains 'int8', fp32 for "
                         "--run unless --int8)")
    ap.add_argument("--int8", action="store_true",
                    help="with --run: quantize dynamically (per-channel "
                         "QInt8, like export_student.py) and package the "
                         "int8 model")
    ap.add_argument("--tokenizer-name", default=XLMR_NAME)
    ap.add_argument("--tokenizer-revision", default=XLMR_REVISION)
    ap.add_argument("--tokenizer-json", type=Path, default=None,
                    help="explicit tokenizer.json (default: HF cache at "
                         "the pinned revision, offline)")
    args = ap.parse_args()

    out = args.out
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"--out {out} exists and is not empty")
    out.mkdir(parents=True, exist_ok=True)

    # ---- student config -------------------------------------------------
    from microsplit.students import S1_CONFIGS

    if args.onnx is not None:
        onnx_src = args.onnx
        if not onnx_src.is_file():
            raise SystemExit(f"--onnx: {onnx_src} not found")
        config_name = args.config or onnx_src.name.replace(".int8.onnx", ""
                       ).replace(".onnx", "")
        precision = args.precision or (
            "int8" if "int8" in onnx_src.name else "fp32")
    else:
        run = args.run
        for f in ("best.pt", "best.json", "run_config.json"):
            if not (run / f).is_file():
                raise SystemExit(f"--run: {run / f} not found")
        run_cfg = json.loads(
            (run / "run_config.json").read_text(encoding="utf-8"))
        config_name = args.config or run_cfg["config_name"]
        precision = args.precision or (
            "int8" if args.int8 else "fp32")

    if config_name not in S1_CONFIGS:
        raise SystemExit(f"unknown student config {config_name!r} "
                         f"(S1_CONFIGS: {sorted(S1_CONFIGS)})")
    cfg = S1_CONFIGS[config_name]

    # ---- threshold --------------------------------------------------------
    threshold_source = "config default"
    threshold = cfg.threshold
    if args.threshold is not None:
        threshold, threshold_source = float(args.threshold), "argument"
    elif args.run is not None:
        best_meta = json.loads(
            (args.run / "best.json").read_text(encoding="utf-8"))
        if best_meta.get("threshold") is not None:
            threshold = float(best_meta["threshold"])
            threshold_source = "checkpoint best.json"

    # ---- model.onnx ---------------------------------------------------------
    t0 = time.perf_counter()
    onnx_path = out / "model.onnx"
    if args.onnx is not None:
        shutil.copy2(onnx_src, onnx_path)
    else:
        import torch

        from microsplit.students import (LocalSubwordTransformer,
                                          export_s1_onnx)

        torch.set_num_threads(2)
        ckpt = torch.load(args.run / "best.pt", map_location="cpu",
                          weights_only=False)
        model = LocalSubwordTransformer(cfg)
        model.load_state_dict(ckpt["model"])
        model.eval()
        export_s1_onnx(model, onnx_path)
        if args.int8:
            from onnxruntime.quantization import QuantType, quantize_dynamic

            tmp = out / "model_fp32.onnx"
            onnx_path.rename(tmp)
            quantize_dynamic(str(tmp), str(onnx_path),
                             weight_type=QuantType.QInt8, per_channel=True)
            tmp.unlink()
    check_onnx_inputs(onnx_path, ("ids", "mask"))
    copy_s = time.perf_counter() - t0

    # ---- tokenizer -------------------------------------------------------
    tok_path = out / "tokenizer.json"
    shutil.copy2(tokenizer_json_path(args), tok_path)

    # ---- config.json + model card ------------------------------------------
    import microsplit

    cfg_doc = {
        "format": CONFIG_FORMAT,
        "student": {
            "architecture": "s1",
            "name": config_name,
            "params": {"layers": cfg.layers, "d_model": cfg.d_model,
                       "ffn": cfg.ffn, "heads": cfg.heads,
                       "window": cfg.window, "chunk": cfg.chunk,
                       "vocab": cfg.vocab},
        },
        "threshold": float(threshold),
        "threshold_source": threshold_source,
        "tokenizer": {"name": args.tokenizer_name,
                       "revision": args.tokenizer_revision},
        "precision": precision,
        "microsplit_version": microsplit.__version__,
        "batch": DEFAULT_BATCH,
        "files": {
            "model.onnx": {"sha256": sha256_of_file(onnx_path),
                           "bytes": onnx_path.stat().st_size},
            "tokenizer.json": {"sha256": sha256_of_file(tok_path),
                               "bytes": tok_path.stat().st_size},
        },
    }
    (out / "config.json").write_text(
        json.dumps(cfg_doc, indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8")
    (out / "README.md").write_text(model_card(cfg_doc), encoding="utf-8")

    sha16 = cfg_doc["files"]["model.onnx"]["sha256"][:16]
    print(f"packaged {config_name} ({precision}) -> {out}")
    print(f"  model.onnx  {onnx_path.stat().st_size / 1e6:.1f} MB "
          f"({copy_s:.0f}s)  sha256 {sha16}...")
    print(f"  threshold {threshold} ({threshold_source}); "
          f"microsplit {microsplit.__version__}")


if __name__ == "__main__":
    main()
