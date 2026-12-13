"""byteseg: fast multilingual sentence segmentation on CPUs.

    import byteseg
    seg = byteseg.load("byteseg-pair-v1.0.0")    # a model directory
    seg.split("text")           # list[str], wtpsplit SaT.split convention
    seg.split_offsets("text")   # list[(start, end)] character spans
    seg.predict_proba("text")   # float32 array, one probability per char

A model directory holds either one byte-level model (``config.json`` and
``model.onnx``, loaded as :class:`ByteSegmenter`) or a routed pair
(``routed.json`` and two such model directories, loaded as
:class:`RoutedSegmenter`).  Inference needs only numpy and ONNX Runtime;
the research code in ``byteseg.research`` needs the research requirements.
"""
from __future__ import annotations

from pathlib import Path

from .routed import ROUTED_FILE, RoutedSegmenter
from .segmenter import ByteSegmenter

__version__ = "1.0.0"

__all__ = ["load", "ByteSegmenter", "RoutedSegmenter", "__version__"]


def load(model_dir, threads: int = 1, threshold=None):
    """Load a model directory: a routed pair if it holds ``routed.json``,
    otherwise a single byte-level model.

    threads: ONNX Runtime intra-op threads.  threshold: overrides the
    boundary threshold the model directory records (for a routed pair,
    the threshold of both models).
    """
    if (Path(model_dir) / ROUTED_FILE).is_file():
        return RoutedSegmenter.load(model_dir, threads=threads,
                                    threshold=threshold)
    return ByteSegmenter.load(model_dir, threads=threads, threshold=threshold)
