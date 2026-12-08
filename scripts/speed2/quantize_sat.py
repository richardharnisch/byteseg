#!/usr/bin/env python
"""int8 dynamic quantization of the SaT ONNX models.

Phase 0 (SPEED2_READY.md) quantized sat-1l-sm and sat-3l-sm; Q30 adds the
rest of the paper's SaT frontier (sat-12l-sm, sat-3l) for the `final`
speed preset.  Re-running a model replaces only its entry in
results/speed2/quantize.json (the file is merged, never clobbered).

Variants per model (onnxruntime.quantization.quantize_dynamic),
quantized from the RAW export (model.onnx - standard ONNX ops), not from
model_optimized.onnx: the quantizer's onnx shape inference cannot handle
the com.microsoft fused ops (SkipLayerNormalization, BiasGelu) in the
pre-optimized file, and ORT's graph optimization re-applies the fusions
to the quantized graph at session load anyway.  The fp32 accuracy
reference stays model_optimized.onnx (what wtpsplit itself loads); the
fp32-raw (model.onnx) row is reported as a control so the int8 delta is
attributable to quantization alone.

- pertensor:   default dynamic quantization (QInt8 weights);
- perchannel:  per_channel=True for the MatMul weights;
- matmul_only: op_types_to_quantize=["MatMul"] - quantizes ONLY the
               compute layers, leaving the embedding Gather in fp32 (the
               "embedding table separately" comparison: it shows how
               much of the int8 size/memory effect comes from the
               250k-row table vs the encoder);

The default dynamic registry quantizes MatMul, Attention, LSTM, Conv,
Gather (the embedding table), Transpose and EmbedLayerNormalization.

The script also records what actually got quantized (op types + initializer
dtypes) and the file sizes.  Accuracy on the benchmark texts is measured
separately (scripts/speed2/int8_accuracy.py); speed only on the idle
machine (scripts/speed2/run_timing.py).

Output: results/speed2/int8/<model>.<variant>.onnx
        results/speed2/quantize.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common2 as c2  # noqa: E402

c2.ensure_src()


def onnx_op_report(path: Path) -> dict:
    import onnx

    m = onnx.load(str(path), load_external_data=False)
    ops = Counter(n.op_type for n in m.graph.node)
    quantized = {k: v for k, v in ops.items()
                 if k.startswith(("Q", "DynamicQuantize", "QGather"))}
    dtypes = Counter()
    for init in m.graph.initializer:
        n = 1
        for d in init.dims:
            n *= d
        dtypes[str(onnx.TensorProto.DataType.Name(init.data_type))] += n
    return {"n_nodes": sum(ops.values()),
            "op_types": dict(ops),
            "quantized_op_nodes": quantized,
            "initializer_param_dtypes": dict(dtypes)}


def convert_onnx_to_fp32(src: Path, dst: Path) -> int:
    """model.onnx (fp16 weights/annotations) -> a true fp32 model.

    The released exports compute in fp16 throughout (all initializers are
    fp16, attention_mask is an fp16 input, logits an fp16 output), which
    breaks the int8 quantizer twice over: the *_scale tensors come out
    fp16 (DequantizeLinear rejects them) and the stale fp16 value
    annotations conflict with the quantized uint8 tensors.  Converting
    every fp16 initializer to fp32 (lossless), clearing value_info (ORT
    re-infers) and retyping the mask/logits graph ports gives a clean fp32
    graph to quantize; the fp32-converted model is also evaluated as the
    accuracy control (what int8 was derived from, modulo quantization).
    """
    import onnx
    from onnx import helper, numpy_helper

    m = onnx.load(str(src))
    n = 0
    for i, init in enumerate(m.graph.initializer):
        if init.data_type == onnx.TensorProto.FLOAT16:
            arr = numpy_helper.to_array(init).astype(np.float32)
            m.graph.initializer[i].CopyFrom(
                numpy_helper.from_array(arr, init.name))
            n += 1
    # fp16 constants are also baked into Constant nodes (not initializers)
    for node in m.graph.node:
        if node.op_type == "Constant":
            for attr in node.attribute:
                if attr.name != "value" or not attr.t:
                    continue
                if attr.t.data_type == onnx.TensorProto.FLOAT16:
                    arr = numpy_helper.to_array(attr.t).astype(np.float32)
                    attr.t.CopyFrom(
                        numpy_helper.from_array(arr, attr.t.name))
                    n += 1
        elif node.op_type == "ConstantOfShape":
            for attr in node.attribute:
                if attr.name != "value" or not attr.t:
                    continue
                if attr.t.data_type == onnx.TensorProto.FLOAT16:
                    arr = numpy_helper.to_array(attr.t).astype(np.float32)
                    attr.t.CopyFrom(
                        numpy_helper.from_array(arr, attr.t.name))
                    n += 1
        elif node.op_type == "Cast":
            for attr in node.attribute:
                if attr.name == "to" and attr.i == onnx.TensorProto.FLOAT16:
                    attr.i = onnx.TensorProto.FLOAT
                    n += 1
    del m.graph.value_info[:]
    for inp in m.graph.input:
        if inp.type.tensor_type.elem_type == onnx.TensorProto.FLOAT16:
            inp.type.tensor_type.elem_type = onnx.TensorProto.FLOAT
    for out in m.graph.output:
        if out.type.tensor_type.elem_type == onnx.TensorProto.FLOAT16:
            out.type.tensor_type.elem_type = onnx.TensorProto.FLOAT
    dst.parent.mkdir(parents=True, exist_ok=True)
    onnx.checker.check_model(m)
    onnx.save(m, str(dst))
    return n


def fix_fp16_scales(path: Path) -> int:
    """Cast *_scale initializers fp16 -> fp32 in a quantized model.

    The SaT exports carry fp16 weights; the quantizer then writes the
    per-tensor/per-channel scales as fp16 too, which DequantizeLinear and
    MatMulInteger reject at session load ("Type Error: ... weight_scale").
    Casting the (scalar) scales to fp32 is exact.
    """
    import onnx
    from onnx import numpy_helper

    m = onnx.load(str(path))
    fixed = 0
    inits = {i.name: i for i in m.graph.initializer}
    for name, init in inits.items():
        if (name.endswith("_scale")
                and init.data_type == onnx.TensorProto.FLOAT16):
            arr = numpy_helper.to_array(init).astype(np.float32)
            init.CopyFrom(numpy_helper.from_array(arr, name))
            fixed += 1
    if fixed:
        onnx.save(m, str(path))
    return fixed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+",
                    default=["sat-1l-sm", "sat-3l-sm"])
    ap.add_argument("--variants", nargs="+",
                    default=["pertensor", "perchannel", "matmul_only"])
    args = ap.parse_args()

    c2.set_thread_env(2)
    from onnxruntime.quantization import QuantType, quantize_dynamic

    from microsplit.fastinfer import resolve_onnx, resolve_onnx_raw

    out_dir = c2.OUT / "int8"
    out_dir.mkdir(parents=True, exist_ok=True)
    # merge with the existing record instead of clobbering it: the file
    # documents every quantized model ever built (Q30 quantizes
    # sat-12l-sm and sat-3l after the Phase-0 models; re-running a model
    # replaces only that model's entry)
    qjson = c2.OUT / "quantize.json"
    try:
        doc = json.loads(qjson.read_text(encoding="utf-8"))
        if not isinstance(doc.get("models"), dict):
            raise ValueError
    except (OSError, ValueError, json.JSONDecodeError):
        doc = {"models": {}}
    doc.setdefault("note", "dynamic quantization of the RAW "
                 "model.onnx converted to true fp32 (the released exports "
                 "compute in fp16, which the quantizer cannot ingest: fp16 "
                 "scales and stale fp16 value annotations); the fp32-converted "
                 "graph is the quantization input AND the accuracy control; "
                 "model_optimized.onnx (as shipped, fp16 compute) stays the "
                 "reference; speed on the idle machine only")
    for model in args.models:
        raw = resolve_onnx_raw(model)
        fp32_opt = resolve_onnx(model)
        fp32_raw = out_dir / f"{model}.fp32raw.onnx"
        t0 = time.perf_counter()
        n_conv = convert_onnx_to_fp32(raw, fp32_raw)
        conv_s = time.perf_counter() - t0
        mdoc = {"fp32_raw": {"path": str(fp32_raw),
                             "size_mb": fp32_raw.stat().st_size / 1e6,
                             "n_initializers_converted": n_conv,
                             "convert_wall_s": conv_s,
                             **onnx_op_report(fp32_raw)},
                "fp32_optimized": {"path": str(fp32_opt),
                                   "size_mb":
                                       fp32_opt.stat().st_size / 1e6,
                                   **onnx_op_report(fp32_opt)},
                "variants": {}}
        src = fp32_raw
        for variant in args.variants:
            kw: dict = {"weight_type": QuantType.QInt8}
            if variant == "perchannel":
                kw["per_channel"] = True
            elif variant == "matmul_only":
                kw["op_types_to_quantize"] = ["MatMul"]
            elif variant != "pertensor":
                raise SystemExit(f"unknown variant {variant}")
            out = out_dir / f"{model}.{variant}.onnx"
            t0 = time.perf_counter()
            quantize_dynamic(str(src), str(out), **kw)
            n_fixed = fix_fp16_scales(out)
            dt = time.perf_counter() - t0
            mdoc["variants"][variant] = {
                "path": str(out),
                "size_mb": out.stat().st_size / 1e6,
                "quantize_wall_s": dt,
                "fp16_scales_cast_to_fp32": n_fixed,
                **onnx_op_report(out),
            }
            print(f"{model} {variant}: {out.stat().st_size / 1e6:.1f} MB "
                  f"(fp32_raw {mdoc['fp32_raw']['size_mb']:.1f} MB), "
                  f"{dt:.0f}s", flush=True)
        doc["models"][model] = mdoc
        c2.dump_json(qjson, doc)
    print(f"wrote {qjson}")


if __name__ == "__main__":
    main()
