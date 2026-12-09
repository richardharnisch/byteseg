"""Byte-level student segmenter (ByteFC / GatedByteFC, ONNX Runtime).

`ByteSegmenter.load(model_dir)` runs EXACTLY the code path the project's
evaluated byte student uses (``microsplit.byte_student.OnnxByteStudent``,
i.e. ``microsplit.students.StudentS3``'s ``predict_proba`` /
``boundary_offsets`` - the path final_eval's ``bytestudent:<dir>`` system
and scripts/speed2/run_timing.py --bytestudent time), re-implemented with
numpy + onnxruntime only:

- same candidates: ``microsplit.triggers.candidate_positions`` minus
  ``paragraph_end_offsets`` (the module is torch-free, so the installed
  package can import it; ``microsplit.model``/``microsplit.students`` are
  NOT importable there - they pull in torch);
- same byte semantics: UTF-8 bytes, a candidate's boundary byte is
  ``starts[p]`` (the FIRST byte of char p =
  ``microsplit.datax.char_start_bytes`` + ``boundary_byte_offsets``,
  read out byte logit scores "a boundary sits immediately before this
  byte"), the readout of ``StudentS3.predict_proba`` line by line;
- same window plan: ``MicroSplit._windows`` (VERBATIM copy below) with
  the ``MicroSplit`` margins derived from the model's receptive field
  (safe = (rf-1)//2, overlap = 2*safe, inf_win from config.json), first
  window at byte 0, last window's row padded with >= safe zero bytes -
  the training edge condition (model.py fixes 2-3);
- same batching: windows run in groups of ``batch`` (StudentS3 default
  8), rows zero-padded to the batch's max window length (with the last
  window's ``+ safe`` rule), one ONNX call per group, keep regions
  [ws + safe, we - safe) tile the byte axis - each boundary byte is
  scored exactly once;
- same session options as ``microsplit.students._Onnx``: intra_op_num_
  threads = threads, inter_op_num_threads = 1, ORT_ENABLE_ALL,
  CPUExecutionProvider;
- same post-processing: probabilities land on the character BEFORE each
  candidate (``cp[cand - 1] = sigmoid(logit)``), boundaries through
  ``microsplit.fastinfer.offsets_from_probs`` (imported, not copied) at
  the model's threshold, sentences/spans through
  ``microsplit.segmenter.offsets_to_sentences`` / ``offsets_to_spans``
  - the same wtpsplit SaT.split convention the S1 ``Segmenter`` uses.

The model directory is written by scripts/release/package_model.py
--byte-student-dir (an export_byte_student.py output directory): model.onnx
(input name "bytes"), config.json (student.architecture = "bytefc",
variant, arch dim/width/dilations, receptive_field, the window-plan
parameters, threshold, precision, files sha256) and the model card; no
tokenizer.json (byte models tokenize nothing).  model.onnx's sha256 is
verified against config.json at load, exactly like ``Segmenter``.

No torch anywhere in this module's import graph (numpy, onnxruntime,
and the torch-free microsplit modules only); onnxruntime is imported
lazily inside ByteSegmenter.load, so ``import microsplit`` stays
lightweight.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .datax import boundary_byte_offsets, char_start_bytes
from .fastinfer import offsets_from_probs
from .segmenter import (CONFIG_FILE, MODEL_FILE, offsets_to_sentences,
                        offsets_to_spans)
from .triggers import candidate_positions, paragraph_end_offsets

__all__ = ["ByteSegmenter"]

STUDENT_FILE = "student.json"
ARCHITECTURE = "bytefc"
VARIANTS = ("res", "gate", "hash")


def expected_receptive_field(variant: str, arch: dict) -> int:
    """The receptive field a ByteFC export must declare: 1 + sum((3-1)*d)
    over the dilations; the "hash" variant (D34) adds its n-gram reach
    (max order - 1 bytes to the left) on both sides, as
    byte_student.ByteStudentConfig.receptive_field does."""
    dil = [int(d) for d in arch["dilations"]]
    rf = 1 + 2 * sum(dil)
    if variant == "hash":
        orders = [int(n) for n in arch.get("hash_orders", ())]
        if not orders:
            raise ValueError("variant 'hash' without arch.hash_orders")
        rf += 2 * (max(orders) - 1)
    return rf
DEFAULT_BATCH = 8           # students.StudentS3 / OnnxByteStudent default
ONNX_INPUT = "bytes"        # students.export_bytefc_onnx input name

# ---------------------------------------------------------------------------
# window-plan margins - VERBATIM copies of microsplit.model's constants and
# margin functions (the byte axis).  Kept in sync by tests/test_byte_
# segmenter.py parity tests against microsplit.students.StudentS3 (which
# uses model.MicroSplit itself); do not edit one without the other.
# Importing microsplit.model here is not possible: it imports torch at
# module level and the installed package must stay torch-free.
# ---------------------------------------------------------------------------
MIN_WINDOW_STRIDE = 64      # model.MIN_WINDOW_STRIDE
INF_WIN = 65_536            # model.INF_WIN (MicroSplit's inf_win default)


def safe_margin(receptive_field: int) -> int:
    """model.safe_margin: half the receptive field - the distance a
    readout byte must keep from an artificial window edge."""
    rf = int(receptive_field)
    half = (rf - 1) // 2
    if half < 1:
        raise ValueError(f"degenerate receptive field {rf} (must be >= 3)")
    if 2 * half + 1 != rf:
        raise ValueError(f"receptive field {rf} must be odd")
    return half


def inf_overlap(safe: int) -> int:
    """model.inf_overlap: window overlap >= 2 * safe keeps the keep-regions
    tiling the byte axis without a gap or a double-scored byte."""
    return 2 * int(safe)


def min_inf_win(safe: int) -> int:
    """model.min_inf_win: the smallest legal inference window."""
    return inf_overlap(safe) + MIN_WINDOW_STRIDE


def _windows(n: int, inf_win: int, overlap: int) -> list[tuple[int, int]]:
    """VERBATIM copy of microsplit.model.MicroSplit._windows (byte axis):
    starts at 0, steps inf_win - overlap, last window ends at n."""
    windows: list[tuple[int, int]] = []
    s = 0
    while True:
        we = min(s + inf_win, n)
        windows.append((s, we))
        if we >= n:
            break
        s += inf_win - overlap
    return windows


def _sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


class ByteSegmenter:
    """The byte-level student segmenter: strings -> sentences, ONNX Runtime.

    Same public API as :class:`microsplit.segmenter.Segmenter` (see the
    module docstring for the exact StudentS3 code path it mirrors):

        from microsplit import Segmenter        # dispatches to ByteSegmenter
        seg = Segmenter.load(model_dir, threads=1, threshold=None)
        seg.split("text")              -> list[str]
        seg.split(["a", "b"])          -> list[list[str]]  (eager)
        seg.split_offsets("text")      -> list[(start, end)]
        seg.predict_proba("text")      -> float32 array, one probability
                                          per character (0 at characters
                                          that are not candidates; input
                                          newlines do not cut here)
        seg.boundary_offsets("text")   -> set[int] sentence-end offsets
        seg.threshold                  -> the model's fixed threshold
                                          unless overridden in load()
    """

    def __init__(self, model_dir, threads: int = 1, threshold=None):
        model_dir = Path(model_dir)
        cfg_path = model_dir / CONFIG_FILE
        if not cfg_path.is_file():
            raise FileNotFoundError(
                f"no {CONFIG_FILE} in {model_dir} (not a model directory?)")
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        if cfg.get("format") != "microsplit-model/1":
            raise ValueError(
                f"unsupported model config format {cfg.get('format')!r} in "
                f"{cfg_path} (expected 'microsplit-model/1')")
        student = cfg.get("student", {})
        if student.get("architecture") != ARCHITECTURE:
            raise NotImplementedError(
                "this microsplit release supports the S1 (\"s1\") and the "
                "byte-level ByteFC (\"bytefc\") students only, got "
                f"architecture {student.get('architecture')!r}")
        if student.get("variant") not in VARIANTS:
            raise ValueError(
                f"missing or invalid student.variant in {cfg_path} "
                f"(expected one of {VARIANTS!r}, got "
                f"{student.get('variant')!r})")
        arch = student.get("arch")
        if not isinstance(arch, dict) or \
                not {"dim", "width", "dilations"} <= set(arch):
            raise ValueError(
                f"missing student.arch (dim/width/dilations) in {cfg_path}")
        dilations = tuple(int(d) for d in arch["dilations"])
        if not dilations or any(d < 1 for d in dilations):
            raise ValueError(f"bad dilations {dilations!r} in {cfg_path}")
        if "receptive_field" not in student:
            raise ValueError(f"missing student.receptive_field in {cfg_path}")
        rf = int(student["receptive_field"])
        # ByteFC/GatedByteFC.receptive_field: 1 + sum((3-1) * d) - refuse a
        # config whose declared receptive field disagrees with its arch
        # (the same refusal byte_student.load_checkpoint makes on the
        # checkpoint side)
        want_rf = expected_receptive_field(student["variant"], arch)
        if rf != want_rf:
            raise ValueError(
                f"{cfg_path}: student.receptive_field {rf} does not match "
                f"arch {arch!r} (receptive field {want_rf}); refusing to "
                "run a model whose metadata does not match its architecture")

        self.safe = safe_margin(rf)
        self.overlap = inf_overlap(self.safe)
        params = student.get("params", {})
        if "inf_win" not in params:
            raise ValueError(
                f"missing student.params.inf_win (the window plan) in "
                f"{cfg_path}")
        self.inf_win = int(params["inf_win"])
        if self.inf_win < min_inf_win(self.safe):
            raise ValueError(
                f"student.params.inf_win {self.inf_win} < minimum "
                f"{min_inf_win(self.safe)} (receptive field {rf}, safe "
                f"{self.safe}) in {cfg_path}")

        onnx_path = model_dir / MODEL_FILE
        if not onnx_path.is_file():
            raise FileNotFoundError(f"no {MODEL_FILE} in {model_dir}")
        expect = (cfg.get("files", {}).get(MODEL_FILE, {}).get("sha256"))
        if expect is None:
            raise ValueError(f"no sha256 for {MODEL_FILE} in {cfg_path}")
        got = _sha256_file(onnx_path)
        if got != expect:
            raise ValueError(
                f"sha256 mismatch for {onnx_path}: expected {expect}, "
                f"got {got}")
        # student.json (the export's metadata, copied in by the packager)
        # is provenance, not needed for inference: verify it only when
        # both the entry and the file are present
        expect_stu = (cfg.get("files", {}).get(STUDENT_FILE, {})
                      .get("sha256"))
        stu_path = model_dir / STUDENT_FILE
        if expect_stu is not None and stu_path.is_file():
            got_stu = _sha256_file(stu_path)
            if got_stu != expect_stu:
                raise ValueError(
                    f"sha256 mismatch for {stu_path}: expected {expect_stu},"
                    f" got {got_stu}")

        # same session options as microsplit.students._Onnx
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = int(threads)
        so.inter_op_num_threads = 1
        so.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_ENABLE_ALL)
        self._sess = ort.InferenceSession(
            str(onnx_path), so, providers=["CPUExecutionProvider"])

        self.model_dir = model_dir
        self.config = cfg
        self.threads = int(threads)
        self.threshold = (float(cfg["threshold"]) if threshold is None
                          else float(threshold))
        self.batch = int(cfg.get("batch", DEFAULT_BATCH))

    @classmethod
    def load(cls, model_dir, threads: int = 1,
             threshold=None) -> "ByteSegmenter":
        """Load a packaged byte-level model directory (see module docstring
        for the layout).  `threads` = ONNX Runtime intra-op threads;
        `threshold` overrides the model's fixed threshold when given."""
        return cls(model_dir, threads=threads, threshold=threshold)

    # ------------------------------------------------------------------
    # the StudentS3.predict_proba code path (see module docstring)
    # ------------------------------------------------------------------
    def _candidates(self, text: str):
        """(cand, enc, bb) exactly as StudentS3.predict_proba computes them:
        candidate char offsets (paragraph ends dropped), the UTF-8 byte
        array and the candidates' boundary bytes."""
        drop = paragraph_end_offsets(text)
        cand = [p for p in candidate_positions(text) if p not in drop]
        enc = np.frombuffer(text.encode("utf-8"), dtype=np.uint8)
        if not cand:
            return cand, enc, np.zeros(0, dtype=np.int64)
        starts = char_start_bytes(text)
        bb = boundary_byte_offsets(starts, cand)
        return cand, enc, bb

    def _probs(self, text: str) -> tuple[list[int], np.ndarray]:
        """(cand, probs): StudentS3.predict_proba verbatim, over this
        package's ONNX session (batch grouping, row padding and keep rule
        included, so readout logits are identical to the reference
        path's)."""
        cand, enc, bb = self._candidates(text)
        n = len(enc)
        if not cand:
            return cand, np.zeros(0, dtype=np.float32)
        probs = np.zeros(len(bb), dtype=np.float32)
        windows = _windows(n, self.inf_win, self.overlap)
        safe = self.safe
        for wi in range(0, len(windows), self.batch):
            batch = windows[wi: wi + self.batch]
            maxlen = max(we - ws for ws, we in batch)
            # text END edge: the last window's row carries >= safe explicit
            # pad bytes (the training condition; model.py fix 3)
            if batch[-1][1] >= n:
                maxlen = max(maxlen, (batch[-1][1] - batch[-1][0]) + safe)
            xs = np.zeros((len(batch), maxlen), dtype=np.int64)
            for k, (ws, we) in enumerate(batch):
                xs[k, : we - ws] = enc[ws:we]
            logits = self._sess.run(None, {ONNX_INPUT: xs})[0]
            for k, (ws, we) in enumerate(batch):
                is_first = ws == 0          # real text start
                is_last = we >= n           # real text end
                lo = int(np.searchsorted(bb, ws, side="left"))
                hi = int(np.searchsorted(bb, we, side="left"))
                if hi <= lo:
                    continue
                local = bb[lo:hi] - ws
                left_ok = 0 if is_first else safe   # artificial cuts
                right_ok = (we - ws) if is_last else (we - ws) - safe
                keep = (local >= left_ok) & (local < right_ok)
                if not keep.any():
                    continue
                sel = np.flatnonzero(keep)
                q = 1.0 / (1.0 + np.exp(
                    -logits[k, local[sel]].astype(np.float32)))
                probs[lo + sel] = q
        return cand, probs

    def _char_probs(self, texts: list[str]) -> list[np.ndarray]:
        """One float32 array per text, the probability of a boundary after
        each character (StudentS3.boundary_offsets' expansion: candidates
        get their byte logit's sigmoid at position p - 1, everything else
        0)."""
        out = []
        for text in texts:
            cp = np.zeros(len(text), dtype=np.float32)
            cand, probs = self._probs(text)
            if cand:
                cp[np.asarray(cand, dtype=np.int64) - 1] = probs
            out.append(cp)
        return out

    # ------------------------------------------------------------------
    # public API (the Segmenter contract)
    # ------------------------------------------------------------------
    def predict_proba(self, text_or_texts):
        """Per-character sentence-boundary probabilities (float32).

        One array per character for a string, one array per text for a
        list.  Model outputs only: characters that are not candidates
        (and paragraph ends, which are hard boundaries) get 0, and input
        newlines do NOT cut here - split() and split_offsets()
        additionally cut on newlines (wtpsplit's split_on_input_newlines).
        """
        single = isinstance(text_or_texts, str)
        texts = [text_or_texts] if single else list(text_or_texts)
        probs = self._char_probs(texts)
        return probs[0] if single else probs

    def boundary_offsets(self, text_or_texts):
        """Raw sentence-end offsets (set per text): the exact
        microsplit.students.StudentS3.boundary_offsets output."""
        single = isinstance(text_or_texts, str)
        texts = [text_or_texts] if single else list(text_or_texts)
        out = [offsets_from_probs(t, p, self.threshold)
               for t, p in zip(texts, self._char_probs(texts))]
        return out[0] if single else out

    def split_offsets(self, text_or_texts):
        """Model segments as tiling (start, end) character spans (see
        microsplit.segmenter.offsets_to_spans).  Eager lists, never
        generators."""
        single = isinstance(text_or_texts, str)
        texts = [text_or_texts] if single else list(text_or_texts)
        out = [offsets_to_spans(
            t, offsets_from_probs(t, p, self.threshold))
            for t, p in zip(texts, self._char_probs(texts))]
        return out[0] if single else out

    def split(self, text_or_texts):
        """Sentences in wtpsplit's SaT.split whitespace convention (see
        microsplit.segmenter's module docstring).  Eager lists, never
        generators."""
        single = isinstance(text_or_texts, str)
        texts = [text_or_texts] if single else list(text_or_texts)
        out = [offsets_to_sentences(
            t, offsets_from_probs(t, p, self.threshold))
            for t, p in zip(texts, self._char_probs(texts))]
        return out[0] if single else out
