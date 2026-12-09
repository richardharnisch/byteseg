"""Public inference API: the sat-cascade student segmenter (S1, ONNX Runtime).

`Segmenter.load(model_dir)` runs EXACTLY the code path the project's speed
measurements use (`microsplit.students.StudentS1(...).boundary_offsets`,
scripts/speed2/run_timing.py, kind "student"):

- same tokenizer: facebookAI/xlm-roberta-base (fast), ONE batched call over
  all input texts, ``add_special_tokens=False``, offset mapping, padding to
  the longest text.  This module uses the ``tokenizers`` library directly
  with the model directory's ``tokenizer.json``; token ids and offset
  mappings are verified identical to ``transformers.AutoTokenizer`` (the
  library microsplit.students/fastinfer use) on the parity texts and edge
  cases (tests/test_segmenter.py, check history in the Q12 report), so the
  package needs no ``transformers``.
- same one-pass chunking over tokens: ``local_chunk_plan`` with the
  student's chunk C and window W (verbatim copy of
  microsplit.students.local_chunk_plan - importing students would pull in
  torch, which the installed package must not do), chunks run as padded
  (K, C) rows, batch 16 = StudentS1's default (the measured configuration);
- same ONNX Runtime session options: intra_op_num_threads = threads,
  inter_op_num_threads = 1, ORT_ENABLE_ALL, CPUExecutionProvider;
- same post-processing: microsplit.fastinfer.offsets_from_probs (imported,
  not copied), i.e. the vectorized replica of wtpsplit 2.2.2's
  indices_to_sentences + split_on_input_newlines + segments_to_offsets.

Whitespace convention (verified against wtpsplit 2.2.2 SaT.split on real
model outputs and on synthetic probability patterns; see
tests/test_segmenter.py):

- a sentence INCLUDES the whitespace run that follows its boundary
  character (the run attaches to the LEFT segment, wtpsplit's
  indices_to_sentences), so the first sentence also includes any leading
  whitespace of the text and the last sentence includes trailing
  whitespace up to the end of the text;
- every input newline additionally splits (wtpsplit's
  split_on_input_newlines default): one trailing "\n" is stripped from
  every non-final sentence, then each sentence is split on "\n".  An empty
  line therefore yields an EMPTY sentence string in the output
  (``"A.\\n\\nB."`` -> ``["A.", "", "B."]``), exactly like SaT.split;
- ``split_offsets`` does not follow the newline rule: it returns one
  (start, end) span per MODEL segment, consecutive spans tiling
  ``[0, last_offset)`` of the text, where end is the segment's boundary
  offset (the position after its last non-whitespace character, the same
  offset set microsplit.students.StudentS1.boundary_offsets returns) and
  start is the previous segment's end (0 for the first).  Text between the
  last offset and the end (trailing whitespace) is in no span.

No torch, transformers, wtpsplit or huggingface imports happen anywhere in
this module's import graph; onnxruntime and tokenizers are imported lazily
inside Segmenter.load, so ``import microsplit`` stays lightweight.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .fastinfer import offsets_from_probs

__all__ = ["Segmenter", "offsets_to_sentences", "offsets_to_spans"]

CONFIG_FILE = "config.json"
MODEL_FILE = "model.onnx"
TOKENIZER_FILE = "tokenizer.json"
CONFIG_FORMAT = "microsplit-model/1"
DEFAULT_BATCH = 16          # students.StudentS1 default (the measured cfg)
XLMR_PAD_ID = 1             # facebookAI/xlm-roberta-base <pad>


# ---------------------------------------------------------------------------
# one-pass chunk plan - VERBATIM copy of microsplit.students.local_chunk_plan
# (S1 token axis).  Kept in sync by tests/test_segmenter.py parity tests;
# do not edit one without the other.  Importing microsplit.students here is
# not possible: it imports torch at module level and the installed package
# must stay torch-free.
# ---------------------------------------------------------------------------
def local_chunk_plan(n: int, chunk: int, window: int):
    """One-pass chunking with full local context (S1 scheme, over tokens).

    Returns [(start, end, keep_lo, keep_hi), ...] for the axis [0, n):
    - chunks: start = 0, C-W+1, 2(C-W+1), ...; the first chunk whose
      start + C >= n is glued to the end: start = max(0, n - C);
    - keep regions tile [0, n) exactly once: [start + W//2, end - R) with
      R = W - 1 - W//2 (first chunk starts at 0, glued tail ends at n),
      clipped against the previous chunk's keep end;
    - every kept position i has [i - W//2, i - W//2 + W) inside its chunk.
    Overlap positions are context only: each position is scored once.
    """
    if n <= 0:
        return []
    L, R = window // 2, window - 1 - window // 2
    step = chunk - window + 1
    plans = []
    prev_hi = 0
    s = 0
    while True:
        e = min(s + chunk, n)
        last = s + chunk >= n
        if last:
            s = max(0, n - chunk)
            e = n
        keep_lo = s + L if s > 0 else 0
        keep_hi = e - R if e < n else n
        keep_lo = max(keep_lo, prev_hi)
        keep_hi = max(keep_hi, prev_hi)
        if keep_hi > keep_lo:
            plans.append((s, e, keep_lo, keep_hi))
            prev_hi = keep_hi
        if last or e >= n:
            break
        s += step
    if prev_hi < n:
        # degenerate tail (can only happen when C <= W): glue one final
        # chunk covering the rest
        fs = max(0, n - chunk)
        plans.append((fs, n, max(fs + L if fs > 0 else 0, prev_hi), n))
    return plans


# ---------------------------------------------------------------------------
# offsets <-> sentences / spans (wtpsplit SaT.split convention)
# ---------------------------------------------------------------------------
def offsets_to_sentences(text: str, offsets) -> list[str]:
    """Sentence strings in wtpsplit's SaT.split convention from the model's
    sentence-end offsets (microsplit.fastinfer.offsets_from_probs output).

    Segments are rebuilt by scanning forward over whitespace from each
    offset (wtpsplit's indices_to_sentences attaches that whitespace run to
    the LEFT segment), then wtpsplit's split_on_input_newlines rule is
    applied: strip one trailing "\n" from every non-final segment, split
    every segment on "\n" (paragraph breaks yield empty sentences).
    """
    n = len(text)
    offs = sorted({int(o) for o in offsets})
    segments: list[str] = []
    if not offs:
        segments = [text] if text else []
    else:
        cuts: list[int] = []
        prev = -1
        for o in offs:
            j = o
            while j < n and text[j].isspace():
                j += 1
            if j > prev:                 # duplicate cuts -> empty segments
                cuts.append(j)
                prev = j
        start = 0
        for c in cuts:
            segments.append(text[start:c])
            start = c
        if start < n:
            segments.append(text[start:])
    sentences: list[str] = []
    last = len(segments) - 1
    for k, seg in enumerate(segments):
        if k < last and seg.endswith("\n"):
            seg = seg[:-1]
        sentences.extend(seg.split("\n"))
    return sentences


def offsets_to_spans(text: str, offsets) -> list[tuple[int, int]]:
    """Model boundary offsets -> tiling (start, end) character spans.

    One span per MODEL segment (newline splitting is NOT applied): spans
    are consecutive, tile [0, last_offset), end = the segment's boundary
    offset (position after its last non-whitespace character - exactly the
    offsets StudentS1.boundary_offsets returns), start = the previous
    segment's end, 0 for the first.  `text[start:end]` therefore starts
    with the whitespace that follows the previous sentence (the string
    convention attaches it to the LEFT segment); use `split` for the
    sentence strings.  Trailing whitespace after the last offset is in no
    span.
    """
    ends = sorted({int(o) for o in offsets})
    spans: list[tuple[int, int]] = []
    prev = 0
    for e in ends:
        spans.append((prev, e))
        prev = e
    return spans


# ---------------------------------------------------------------------------
# tokenizer (tokenizers library; ids/offsets identical to transformers)
# ---------------------------------------------------------------------------
def _encode(texts: list[str], tokenizer):
    """Padded (ids, offsets) arrays over one batched tokenizer call.

    Mirrors the transformers call in StudentS1.char_probs
    (padding="longest"): pad rows carry XLM-R's <pad> id and the empty
    offset span (0, 0), which the caller masks out as invalid tokens.
    """
    encodings = tokenizer.encode_batch(texts, add_special_tokens=False)
    m = max((len(e.ids) for e in encodings), default=0)
    ids = np.full((len(texts), m), XLMR_PAD_ID, dtype=np.int64)
    offs = np.zeros((len(texts), m, 2), dtype=np.int64)
    for i, enc in enumerate(encodings):
        k = len(enc.ids)
        if k:
            ids[i, :k] = enc.ids
            offs[i, :k] = enc.offsets
    return ids, offs


def _sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


class Segmenter:
    """The student segmenter: strings -> sentences, via ONNX Runtime.

    Construct through :meth:`load`:

        from microsplit import Segmenter
        seg = Segmenter.load(model_dir, threads=1, threshold=None)
        seg.split("text")              -> list[str]
        seg.split(["a", "b"])          -> list[list[str]]  (eager)
        seg.split_offsets("text")      -> list[(start, end)]
        seg.predict_proba("text")      -> float32 array, one probability
                                          per character (model outputs only;
                                          input newlines do not cut here)
        seg.threshold                  -> the model's fixed threshold unless
                                          overridden in load()
    """

    def __init__(self, model_dir, threads: int = 1, threshold=None):
        model_dir = Path(model_dir)
        cfg_path = model_dir / CONFIG_FILE
        if not cfg_path.is_file():
            raise FileNotFoundError(
                f"no {CONFIG_FILE} in {model_dir} (not a model directory?)")
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        if cfg.get("format") != CONFIG_FORMAT:
            raise ValueError(
                f"unsupported model config format {cfg.get('format')!r} in "
                f"{cfg_path} (expected {CONFIG_FORMAT!r})")
        student = cfg.get("student", {})
        if student.get("architecture") == "bytefc":
            raise ValueError(
                f"{model_dir} holds a byte-level (\"bytefc\") model: load it "
                "with Segmenter.load(...), which returns a ByteSegmenter")
        if student.get("architecture") != "s1":
            raise NotImplementedError(
                "this microsplit release supports the S1 (\"s1\") and the "
                "byte-level ByteFC (\"bytefc\") students only, got "
                f"architecture {student.get('architecture')!r}")
        for key in ("chunk", "window"):
            if key not in student.get("params", {}):
                raise ValueError(f"missing student.params.{key} in {cfg_path}")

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

        tok_path = model_dir / TOKENIZER_FILE
        if not tok_path.is_file():
            raise FileNotFoundError(f"no {TOKENIZER_FILE} in {model_dir}")
        expect_tok = cfg.get("files", {}).get(TOKENIZER_FILE, {}).get("sha256")
        if expect_tok is not None:
            got_tok = _sha256_file(tok_path)
            if got_tok != expect_tok:
                raise ValueError(
                    f"sha256 mismatch for {tok_path}: expected {expect_tok},"
                    f" got {got_tok}")

        # torch-free tokenizer (tokenizers library); ids/offsets verified
        # identical to the transformers tokenizer StudentS1 uses
        import tokenizers

        self._tokenizer = tokenizers.Tokenizer.from_file(str(tok_path))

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
        self._chunk = int(student["params"]["chunk"])
        self._window = int(student["params"]["window"])
        self.batch = int(cfg.get("batch", DEFAULT_BATCH))

    @classmethod
    def load(cls, model_dir, threads: int = 1, threshold=None) -> "Segmenter":
        """Load a packaged model directory (see module docstring for the
        directory layout).  `threads` = ONNX Runtime intra-op threads;
        `threshold` overrides the model's fixed threshold when given.
        Byte-level ("bytefc") packages delegate to ByteSegmenter - the
        same API over the byte student's window plan."""
        try:
            cfg = json.loads((Path(model_dir) / CONFIG_FILE).read_text(
                encoding="utf-8"))
        except (OSError, ValueError):
            cfg = None
        student = cfg.get("student") if isinstance(cfg, dict) else None
        if isinstance(student, dict) and \
                student.get("architecture") == "bytefc":
            from .byte_segmenter import ByteSegmenter  # lazy; torch-free

            return ByteSegmenter(model_dir, threads=threads,
                                 threshold=threshold)
        return cls(model_dir, threads=threads, threshold=threshold)

    # ------------------------------------------------------------------
    # the StudentS1.char_probs code path (see module docstring)
    # ------------------------------------------------------------------
    def _char_probs(self, texts: list[str]) -> list[np.ndarray]:
        cfg_chunk, cfg_window = self._chunk, self._window
        ids, offs = _encode(texts, self._tokenizer)
        valid = offs[:, :, 1] > offs[:, :, 0]
        n_tok = valid.sum(axis=1)
        bases = np.concatenate(([0], np.cumsum(n_tok)[:-1]))
        flat_pos = np.flatnonzero(valid.ravel())
        flat_ids = ids.ravel()[flat_pos]
        flat_ends = offs[:, :, 1].ravel()[flat_pos]

        out = [np.zeros(len(t), dtype=np.float32) for t in texts]
        plans = []                       # (text_idx, tok_s, tok_e, keep_lo..)
        for i, n in enumerate(n_tok):
            for (s, e, kl, kh) in local_chunk_plan(int(n), cfg_chunk,
                                                  cfg_window):
                plans.append((i, s, e, kl, kh))
        K = len(plans)
        if not K:
            return out
        rows_ids = np.zeros((K, cfg_chunk), dtype=np.int64)
        rows_mask = np.zeros((K, cfg_chunk), dtype=np.float32)
        for k, (i, s, e, kl, kh) in enumerate(plans):
            rows_ids[k, :e - s] = flat_ids[bases[i] + s:bases[i] + e]
            rows_mask[k, :e - s] = 1
        for b0 in range(0, K, self.batch):
            b1 = min(b0 + self.batch, K)
            logits = self._sess.run(
                None, {"ids": rows_ids[b0:b1],
                       "mask": rows_mask[b0:b1]})[0]
            for j in range(b0, b1):
                i, s, e, kl, kh = plans[j]
                probs = 1.0 / (1.0 + np.exp(
                    -logits[j - b0, kl - s:kh - s].astype(np.float32)))
                ends = flat_ends[bases[i] + kl:bases[i] + kh]
                out[i][ends - 1] = probs
        return out

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------
    def predict_proba(self, text_or_texts):
        """Per-character sentence-boundary probabilities (float32).

        One array per character for a string, one array per text for a
        list.  Model outputs only: characters that are not a subword end
        (whitespace) get 0, and input newlines do NOT cut here - split()
        and split_offsets() additionally cut on newlines (wtpsplit's
        split_on_input_newlines).
        """
        single = isinstance(text_or_texts, str)
        texts = [text_or_texts] if single else list(text_or_texts)
        probs = self._char_probs(texts)
        return probs[0] if single else probs

    def split_offsets(self, text_or_texts):
        """Model segments as tiling (start, end) character spans (see
        offsets_to_spans; equal to StudentS1.boundary_offsets converted to
        spans).  Eager lists, never generators."""
        single = isinstance(text_or_texts, str)
        texts = [text_or_texts] if single else list(text_or_texts)
        out = [offsets_to_spans(
            t, offsets_from_probs(t, p, self.threshold))
            for t, p in zip(texts, self._char_probs(texts))]
        return out[0] if single else out

    def split(self, text_or_texts):
        """Sentences in wtpsplit's SaT.split whitespace convention (see
        module docstring).  Eager lists, never generators."""
        single = isinstance(text_or_texts, str)
        texts = [text_or_texts] if single else list(text_or_texts)
        out = [offsets_to_sentences(
            t, offsets_from_probs(t, p, self.threshold))
            for t, p in zip(texts, self._char_probs(texts))]
        return out[0] if single else out

    def boundary_offsets(self, text_or_texts):
        """Raw sentence-end offsets (set per text): the exact
        microsplit.students.StudentS1.boundary_offsets output."""
        single = isinstance(text_or_texts, str)
        texts = [text_or_texts] if single else list(text_or_texts)
        out = [offsets_from_probs(t, p, self.threshold)
               for t, p in zip(texts, self._char_probs(texts))]
        return out[0] if single else out
