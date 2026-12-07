"""SaT (wtpsplit) adapter. All models are language-agnostic (XLM-R based).

Variants: sat-1l, sat-3l, sat-12l, sat-1l-sm, sat-3l-sm, sat-12l-sm (PyTorch)
and <model>-onnx (ONNX Runtime, repo files model.onnx / model_optimized.onnx).

SaT.split returns a lazy generator - always wrap in list().
Segments map back to offsets with the strict whitespace-tolerant mapping.
"""
from __future__ import annotations

import common

NAME = "sat"
LANGS = {"en", "de", "fr", "it", "pl", "ru", "es", "tr"}
_HUB = "segment-any-text"
_TORCH_MODELS = ["sat-1l", "sat-3l", "sat-12l", "sat-1l-sm", "sat-3l-sm", "sat-12l-sm"]
_VARIANTS = _TORCH_MODELS + ["sat-3l-sm-onnx"]


def variants() -> list[str]:
    return list(_VARIANTS)


def supports(variant: str, lang: str, treebank: str) -> bool:
    return lang in LANGS


_cache = {}


def load(variant: str, lang: str, treebank: str):
    from wtpsplit import SaT

    if variant not in _cache:
        import torch
        torch.set_num_threads(4)
        model = variant[:-5] if variant.endswith("-onnx") else variant
        # wtpsplit 2.2.2: the constructor fetches segment-any-text/<model>
        # from the hub; ort_providers=["CPUExecutionProvider"] switches it to
        # the repo's model_optimized.onnx (onnxruntime), no PyTorch weights
        # are touched in that mode.
        kwargs = {}
        if variant.endswith("-onnx"):
            kwargs["ort_providers"] = ["CPUExecutionProvider"]
        _cache[variant] = SaT(model, **kwargs)

    seg = _cache[variant]

    def segment(text: str) -> set[int]:
        sents = list(seg.split(text))  # lazy generator -> list()
        return common.check_map(text, sents)

    return segment
