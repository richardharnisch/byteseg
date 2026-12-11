"""microsplit: fast multilingual sentence segmentation (sat-cascade).

Public inference API (torch-free):

    from microsplit import Segmenter
    seg = Segmenter.load(model_dir, threads=1, threshold=None)
    seg.split("text")           # list[str], wtpsplit SaT.split convention
    seg.split_offsets("text")   # list[(start, end)] character spans
    seg.predict_proba("text")   # float32 array, one probability per char

The research modules (microsplit.students, microsplit.fastinfer.FastSat,
...) are part of the package source but are only importable with the
``[research]`` extra (torch, transformers, wtpsplit, ...); importing
``microsplit`` itself never imports torch.
"""
from .routed import RoutedSegmenter
from .segmenter import Segmenter

__version__ = "0.1.0"

__all__ = ["Segmenter", "RoutedSegmenter", "__version__"]
