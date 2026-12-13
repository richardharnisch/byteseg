"""Routed segmenter: two byte-level models behind one text-only rule.

The released system is a pair of byte-level models - one for clean,
punctuated text and one for text without punctuation or casing - and a
rule that picks one model for each input text from that text alone.
This module is that system, with the same public API as
:class:`byteseg.segmenter.ByteSegmenter`, so every consumer (the CLI,
the release packaging, final_eval, the timing harness) handles a routed
directory exactly like a single byte-level model.

A routed directory holds:

- ``routed.json``: format, the router rule and its parameters, both
  models' subdirectory names, thresholds and model sha256 values, and a
  free-form ``selection`` object (provenance: how the parameters were
  chosen; never read at inference);
- two subdirectories (``clean`` and ``unpunct`` by default; the names are
  recorded per model in ``routed.json``), each a normal byte-level model
  directory exactly as :meth:`byteseg.segmenter.ByteSegmenter.load`
  reads it (config.json + model.onnx, with its own threshold).  The two
  may share ONE ``model.onnx`` through a relative symlink when only the
  threshold differs.

The router (``kind: "punct_density"``) is a small O(n) rule over the
input text alone (ROUTER_RULE_DOC, route_text):

    punct_density(text) = characters of SENTENCE_FINAL_PUNCT /
                          non-whitespace characters
    upper_share(text)   = uppercase letters / cased letters

A text goes to the ``clean`` model when ``upper_min`` is set and
upper_share >= upper_min, or when punct_density >= cutoff; otherwise to
the ``unpunct`` model.  Text with no non-whitespace characters (including
the empty string) goes to ``clean``.  The punctuation set is fixed in
code and recorded in ``routed.json``: Latin ``. ! ?``, ``…``, CJK
``。！？``, Arabic ``؟ ۔``, Devanagari ``। ॥``, Armenian ``։``, Ethiopic
``።``, Burmese ``။``, Khmer ``។``, Tibetan ``།`` (the Greek question
mark ``;`` is NOT included).  On 1 MB of text the whole rule takes
about 20 ms on one core, well under 1% of a byte model's time on the
same text.

Loading verifies every recorded sha256 against the model files
(``load_routed_doc`` refuses a ``routed.json`` whose recorded sha256
does not match a model file), and each model loads on first use, so a
process that only sees clean text loads one model.  The default model
class is :class:`ByteSegmenter` (the CLI and the released package);
final_eval and the timing harness pass their own factory so that each
underlying model runs through exactly the same inference path as their
``bytestudent:`` systems.

No torch anywhere in this module's import graph (byteseg.segmenter is
imported inside the model getter).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from typing import Callable, Optional

__all__ = [
    "ROUTED_FILE",
    "ROUTED_FORMAT",
    "ROUTER_KIND",
    "MODEL_NAMES",
    "SENTENCE_FINAL_PUNCT",
    "punct_density",
    "upper_share",
    "route_text",
    "load_routed_doc",
    "RoutedSegmenter",
]

ROUTED_FILE = "routed.json"
ROUTED_FORMAT = "byteseg-routed/1"
ROUTER_KIND = "punct_density"
MODEL_NAMES = ("clean", "unpunct")

# The sentence-final punctuation of the punct_density rule.  The set is
# fixed: Latin full stop / exclamation / question mark, the
# ellipsis, the CJK, Arabic, Devanagari, Armenian, Ethiopic, Burmese,
# Khmer and Tibetan sentence enders.  The Greek question mark ";" (the
# ASCII semicolon) is deliberately NOT a member.
SENTENCE_FINAL_PUNCT = (
    ".!?"            # Latin
    "…"              # U+2026 ellipsis
    "。！？"          # CJK (U+3002, U+FF01, U+FF1F)
    "؟"              # Arabic question mark (U+061F)
    "۔"              # Arabic full stop (U+06D4)
    "।॥"             # Devanagari danda / double danda
    "։"              # Armenian full stop (U+0589)
    "።"              # Ethiopic full stop (U+1361)
    "။"              # Burmese section symbol
    "។"              # Khmer lek too (U+17D4)
    "།"              # Tibetan shad
)
_PUNCT_RE = re.compile("[" + re.escape(SENTENCE_FINAL_PUNCT) + "]")

ROUTER_RULE_DOC = (
    "punct_density = characters of sentence-final punctuation / "
    "non-whitespace characters; upper_share = uppercase letters / cased "
    "letters (letters whose lower and upper forms differ); clean if "
    "upper_min is set and upper_share >= upper_min, or if punct_density "
    ">= cutoff; otherwise unpunct; text with no non-whitespace characters "
    "(including the empty string) -> clean")


def _counts(text: str) -> tuple[int, int]:
    """(non-whitespace characters, sentence-final punctuation
    characters) of the text; (0, 0) for text with no non-whitespace
    characters."""
    if not text:
        return 0, 0
    nws = sum(len(w) for w in text.split())
    if nws == 0:
        return 0, 0
    return nws, len(_PUNCT_RE.findall(text))


def punct_density(text: str) -> float:
    """The router's feature: sentence-final punctuation characters per
    non-whitespace character of the text (0.0 for text with no
    non-whitespace characters).  O(n), C-level passes."""
    nws, n_punct = _counts(text)
    if nws == 0:
        return 0.0
    return n_punct / nws


def upper_share(text: str) -> float:
    """Uppercase letters per cased letter of the text (a letter is cased
    when its lower and upper forms differ); 0.0 for text without cased
    letters.  Vectorized over UTF-32 code points; falls back to a
    per-character pass when case mapping changes the text's length
    (e.g. U+0130)."""
    if not text:
        return 0.0
    lo, up = text.lower(), text.upper()
    if len(lo) == len(text) == len(up):
        import numpy as np
        a = np.frombuffer(text.encode("utf-32-le"), dtype=np.uint32)
        lo_a = np.frombuffer(lo.encode("utf-32-le"), dtype=np.uint32)
        up_a = np.frombuffer(up.encode("utf-32-le"), dtype=np.uint32)
        cased = lo_a != up_a
        n_cased = int(np.count_nonzero(cased))
        n_upper = int(np.count_nonzero(cased & (a != lo_a)))
    else:
        n_cased = n_upper = 0
        for ch in text:
            l, u = ch.lower(), ch.upper()
            if l != u:
                n_cased += 1
                if ch != l:
                    n_upper += 1
    return n_upper / n_cased if n_cased else 0.0


def route_text(text: str, cutoff: float, upper_min=None) -> str:
    """The router rule: which model name ('clean' or 'unpunct') a text
    routes to (see ROUTER_RULE_DOC): 'clean' when upper_min is not None
    and upper_share(text) >= upper_min, or when punct_density(text) >=
    cutoff; else 'unpunct'.  Text with no non-whitespace characters -
    including the empty string - routes to 'clean'."""
    nws, n_punct = _counts(text)
    if nws == 0:
        return "clean"
    if upper_min is not None and upper_share(text) >= float(upper_min):
        return "clean"
    return "clean" if n_punct / nws >= float(cutoff) else "unpunct"


def _sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def load_routed_doc(routed_dir) -> dict:
    """Read and validate a routed directory's routed.json.

    Checks: the file exists and parses; the format is ``byteseg-
    routed/1``; the router kind is ``punct_density`` with a float cutoff;
    both model names (clean, unpunct) are present with a subdirectory,
    a threshold and a model sha256; each subdirectory holds model.onnx
    whose sha256 matches the recorded one; each subdirectory's
    config.json (the file ByteSegmenter reads) declares the same
    threshold as routed.json records.  Returns the parsed document."""
    routed_dir = Path(routed_dir)
    path = routed_dir / ROUTED_FILE
    if not path.is_file():
        raise FileNotFoundError(
            f"no {ROUTED_FILE} in {routed_dir} (not a routed model "
            f"directory?)")
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ValueError(f"invalid JSON in {path}: {e}") from None
    if doc.get("format") != ROUTED_FORMAT:
        raise ValueError(
            f"unsupported routed config format {doc.get('format')!r} in "
            f"{path} (expected {ROUTED_FORMAT!r})")
    router = doc.get("router")
    if not isinstance(router, dict):
        raise ValueError(f"missing 'router' object in {path}")
    if router.get("kind") != ROUTER_KIND:
        raise ValueError(
            f"unknown router kind {router.get('kind')!r} in {path} "
            f"(this release supports {ROUTER_KIND!r} only)")
    try:
        float(router["cutoff"])
    except (KeyError, TypeError, ValueError):
        raise ValueError(
            f"router.cutoff must be a float in {path}, got "
            f"{router.get('cutoff')!r}") from None
    if router.get("upper_min") is not None:
        try:
            float(router["upper_min"])
        except (TypeError, ValueError):
            raise ValueError(
                f"router.upper_min must be a float or null in {path}, got "
                f"{router.get('upper_min')!r}") from None
    models = doc.get("models")
    if not isinstance(models, dict) or \
            not set(MODEL_NAMES) <= set(models):
        raise ValueError(
            f"{path}: 'models' must hold both of {MODEL_NAMES!r}, got "
            f"{sorted(models) if isinstance(models, dict) else models!r}")
    for name in MODEL_NAMES:
        m = models[name]
        if not isinstance(m, dict) or "dir" not in m or \
                "threshold" not in m:
            raise ValueError(
                f"{path}: models.{name} must hold 'dir' and 'threshold'")
        subdir = routed_dir / str(m["dir"])
        onnx = subdir / "model.onnx"
        if not onnx.is_file():
            raise FileNotFoundError(
                f"no model.onnx in {subdir} (the {name} model of the "
                f"routed system)")
        expect = ((m.get("model_onnx") or {}).get("sha256")
                  if isinstance(m.get("model_onnx"), dict)
                  else m.get("model_onnx_sha256"))
        if not expect:
            raise ValueError(
                f"{path}: models.{name} records no model.onnx sha256")
        got = _sha256_file(onnx)
        if got != expect:
            raise ValueError(
                f"sha256 mismatch for {onnx}: routed.json says "
                f"{expect}, got {got}")
        # the threshold the evaluator/CLI will actually run (each subdir's
        # own config.json) must be the one routed.json records
        cfg_path = subdir / "config.json"
        if not cfg_path.is_file():
            raise FileNotFoundError(
                f"no config.json in {subdir} (not a byte-student model "
                f"directory as ByteSegmenter.load reads it?)")
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        try:
            cfg_thr = float(cfg["threshold"])
        except (KeyError, TypeError, ValueError):
            raise ValueError(
                f"{cfg_path}: missing or invalid threshold") from None
        if cfg_thr != float(m["threshold"]):
            raise ValueError(
                f"{path}: models.{name} records threshold "
                f"{m['threshold']!r} but {cfg_path} declares "
                f"{cfg_thr!r}; the routed system must not misstate its "
                "thresholds")
    return doc


class RoutedSegmenter:
    """Two byte-level models behind the punct_density router: same public
    API as :class:`byteseg.segmenter.ByteSegmenter`.  ``byteseg.load``
    returns one for a directory that holds ``routed.json``.

    Construct through :meth:`load`:

        from byteseg.routed import RoutedSegmenter
        seg = RoutedSegmenter.load(routed_dir, threads=1)
        seg.split("text")              -> list[str] (routed per text)
        seg.split(["a", "b"])          -> list[list[str]] (each text
                                          routed on its own)
        seg.split_offsets("text")      -> list[(start, end)]
        seg.predict_proba("text")      -> float32 array per character
        seg.boundary_offsets("text")   -> set[int] sentence-end offsets
        seg.thresholds                 -> {"clean": t1, "unpunct": t2}
        seg.route("text")              -> "clean" | "unpunct"

    Each call routes its input text (or each text of a list) with the
    router rule and delegates the WHOLE call to the chosen model; the
    outputs are exactly the chosen model's.  ``threshold`` (the load
    argument) overrides BOTH models' thresholds (a routed system has no
    single threshold; ``thresholds`` holds both).

    Each model is loaded on first use, so a process that only sees clean
    text loads one model.  ``model_factory`` (used by final_eval and the
    timing harness) replaces the model class: it is
    called as ``model_factory(subdir, threads, threshold)`` and must
    return an object with ByteSegmenter's public methods.
    """

    def __init__(self, routed_dir, threads: int = 1, threshold=None,
                 model_factory: Optional[Callable] = None):
        self.model_dir = Path(routed_dir)
        self.doc = load_routed_doc(self.model_dir)
        self.router = dict(self.doc["router"])
        self.cutoff = float(self.router["cutoff"])
        um = self.router.get("upper_min")
        self.upper_min = None if um is None else float(um)
        self.threads = int(threads)
        models = self.doc["models"]
        self.model_dirs = {n: self.model_dir / str(models[n]["dir"])
                           for n in MODEL_NAMES}
        self.thresholds = {n: float(models[n]["threshold"])
                           for n in MODEL_NAMES}
        self._threshold_override = (None if threshold is None
                                    else float(threshold))
        self._factory = model_factory
        self._models: dict = {n: None for n in MODEL_NAMES}
        self._loaded: list = []       # model names in load order

    @classmethod
    def load(cls, routed_dir, threads: int = 1,
             threshold=None) -> "RoutedSegmenter":
        """Load a routed directory (see the module docstring for the
        layout).  `threads` = ONNX Runtime intra-op threads;
        `threshold` overrides BOTH models' thresholds when given."""
        return cls(routed_dir, threads=threads, threshold=threshold)

    # ------------------------------------------------------------------
    # routing + lazy model loading
    # ------------------------------------------------------------------
    def route(self, text: str) -> str:
        """The model name this text routes to (the whole rule)."""
        return route_text(text, self.cutoff, self.upper_min)

    def _model(self, name: str):
        seg = self._models[name]
        if seg is None:
            thr = (self.thresholds[name]
                   if self._threshold_override is None
                   else self._threshold_override)
            if self._factory is None:
                from .segmenter import ByteSegmenter

                seg = ByteSegmenter(self.model_dirs[name],
                                    threads=self.threads, threshold=thr)
            else:
                seg = self._factory(self.model_dirs[name], self.threads,
                                    thr)
            self._models[name] = seg
            self._loaded.append(name)
        return seg

    def _delegate(self, method: str, text_or_texts):
        single = isinstance(text_or_texts, str)
        texts = [text_or_texts] if single else list(text_or_texts)
        out = [getattr(self._model(self.route(t)), method)(t)
               for t in texts]
        return out[0] if single else out

    # ------------------------------------------------------------------
    # public API (the ByteSegmenter contract)
    # ------------------------------------------------------------------
    def predict_proba(self, text_or_texts):
        """Per-character sentence-boundary probabilities (float32),
        exactly the chosen model's output for each text."""
        return self._delegate("predict_proba", text_or_texts)

    def boundary_offsets(self, text_or_texts):
        """Raw sentence-end offsets (set per text): exactly the chosen
        model's output."""
        return self._delegate("boundary_offsets", text_or_texts)

    def split_offsets(self, text_or_texts):
        """Model segments as tiling (start, end) character spans: exactly
        the chosen model's output."""
        return self._delegate("split_offsets", text_or_texts)

    def split(self, text_or_texts):
        """Sentences in wtpsplit's SaT.split convention: exactly the
        chosen model's output."""
        return self._delegate("split", text_or_texts)
