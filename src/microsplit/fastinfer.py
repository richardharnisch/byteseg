"""Optimized SaT inference: one tokenizer pass, batched ONNX, vectorized
pre/post-processing (Phase 0 speed work, results/speed2/).

Replicates wtpsplit 2.2.2's numeric pipeline exactly:

- tokenizer: facebookAI/xlm-roberta-base (fast), ONE batched call over all
  input texts with ``add_special_tokens=False`` and offset mapping
  (wtpsplit/extract.py:231-240);
- chunking: over TOKENS with ``block = min(512, max(n_tokens))`` reduced to
  510 (CLS/SEP), ``for j in range(0, n, stride)``; the last chunk is glued
  to the text end (``start = max(end - block, 0)``) - the exact
  wtpsplit/extract.py:248-311 plan (verified against
  microsplit.probes.chunk_plan in tests/test_fastinfer.py);
- every chunk row is ``[CLS] tokens [SEP]`` zero-padded to block+2 with an
  fp16 attention mask (wtpsplit's ORT wrapper feeds fp16 masks);
- overlap averaging: uniform weights (weighting="uniform"), accumulated in
  float32 (wtpsplit accumulates in fp16; float32 is strictly more accurate,
  measured max probability difference 2.4e-4 on the benchmark texts);
- token -> char mapping: each subword's logit lands on the LAST character of
  its span (wtpsplit/utils token_to_char_probs:
  ``char_probs[valid_offsets[:, 1] - 1] = token_logits[...])``; characters
  that are not a subword end (whitespace) get probability 0 - wtpsplit's
  -inf sigmoided to 0, same boundary decisions;
- valid-token mask = non-empty offset span (start < end). Padding rows from
  the batched tokenizer call carry offset (0, 0) and are dropped; real
  content tokens never have an empty span.

End-to-end post-processing (``offsets_from_probs``) computes the same
sentence-end offset set as wtpsplit's

    indices_to_sentences(text, np.where(probs > thr)[0])   # sentence cut
    + split_on_input_newlines                              # newline cut
    -> segments_to_offsets(text, sentences)

vectorized, with no Python loop per character or per token:

- model boundaries: ``{b + 1 : char_probs[b] > thr}`` (boundary chars are
  always non-whitespace subword ends);
- newline cuts: every "\\n" at char j cuts its segment; the offset is the
  position after the last non-whitespace character at or before j-1
  (scanning left over whitespace). This is exact: indices_to_sentences
  attaches the whitespace run after each boundary to the LEFT segment and
  split_on_input_newlines then cuts at every newline, so the first
  non-whitespace character left of j is always the segment's last
  character, both for mid-sentence newlines and for paragraph breaks
  ("\\n\\n" - the two newlines yield the same offset). A newline with no
  non-whitespace character before it yields no offset (empty segment,
  skipped by segments_to_offsets);
- the final segment always contributes one offset: the position after the
  last non-whitespace character of the text (if any).

Verified equal to ``segments_to_offsets(text, sat.split(text))`` on the
benchmark slices (Latin/Cyrillic/Devanagari/Hangul, clean and corrupted)
and on synthetic edge cases; see results/speed2/equivalence.json.

Differences to wtpsplit, by design (documented, not silent):

- whitespace characters get probability 0 instead of sigmoid(-inf) = 0.0 -
  numerically identical after sigmoid;
- interior token gaps (only possible when stride > block, e.g. stride 512
  with block 510) get probability 0 instead of wtpsplit's 0/0 = NaN. No
  boundary is produced either way; probability comparisons must skip NaN
  reference positions (handled in scripts/speed2/equivalence.py);
- fp32 instead of fp16 accumulation (see above).

Timing note: no timing is done in this module; timing lives in
scripts/speed2/run_timing.py and only runs on an idle machine.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

TOKENIZER_NAME = "facebookAI/xlm-roberta-base"
MAX_BLOCK = 512            # wtpsplit split(block_size=512)
CONTENT_BLOCK = 510         # 512 minus CLS/SEP


def sat_default_threshold(model_name: str) -> float:
    """Default boundary threshold used by wtpsplit for a SaT model name."""
    name = str(model_name)
    if "sm" in name:
        return 0.25
    if "no-limited-lookahead" in name:
        return 0.01
    return 0.025


# ---------------------------------------------------------------------------
# tokenizer
# ---------------------------------------------------------------------------
def get_tokenizer(name: str = TOKENIZER_NAME):
    """The same fast XLM-R tokenizer wtpsplit's SaT uses."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(name)


# ---------------------------------------------------------------------------
# model file resolution
# ---------------------------------------------------------------------------
def resolve_onnx(model: str | Path) -> Path:
    """Path of model_optimized.onnx: a local directory, a .onnx file, or a
    HF hub model name (sat-3l-sm -> segment-any-text/sat-3l-sm)."""
    p = Path(model)
    if p.is_file():
        return p
    if p.is_dir():
        onnx = p / "model_optimized.onnx"
        if onnx.is_file():
            return onnx
        raise FileNotFoundError(f"no model_optimized.onnx in {p}")
    if str(model).endswith(".onnx"):
        raise FileNotFoundError(f"{p} not found")
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(f"segment-any-text/{model}",
                                "model_optimized.onnx"))


def resolve_onnx_raw(model: str | Path) -> Path:
    """Path of the UN-optimized model.onnx (standard ONNX ops, no
    com.microsoft fusions).  This is the correct quantization input:
    ORT's dynamic quantizer runs onnx shape inference, which cannot handle
    the fused com.microsoft ops in model_optimized.onnx; ORT's graph
    optimization re-applies the fusions at session load anyway."""
    p = Path(model)
    if p.is_dir():
        raw = p / "model.onnx"
        if raw.is_file():
            return raw
        raise FileNotFoundError(f"no model.onnx in {p}")
    if str(model).endswith(".onnx"):
        return p
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(f"segment-any-text/{model}",
                                "model.onnx"))


# ---------------------------------------------------------------------------
# wtpsplit chunk plan (exact replica, extract.py:248-311)
# ---------------------------------------------------------------------------
def chunk_plan(n_tokens: int, block_size: int = MAX_BLOCK,
               stride: int = 64) -> tuple[list[tuple[int, int]], int]:
    """(token_start, token_end) chunks and the effective block size.

    block = min(block_size, n_tokens), reduced to 510 for CLS/SEP when
    larger; chunks start on the stride grid; the first chunk whose end
    reaches the text end is glued to the end and ends the plan.
    """
    if n_tokens <= 0:
        return [], 0
    block = min(block_size, n_tokens)
    if block > CONTENT_BLOCK:
        block = CONTENT_BLOCK
    plan: list[tuple[int, int]] = []
    for j in range(0, n_tokens, stride):
        start, end = j, j + block
        if end >= n_tokens:
            end = n_tokens
            start = max(end - block, 0)
            plan.append((start, end))
            break
        plan.append((start, end))
    return plan, block


# ---------------------------------------------------------------------------
# vectorized char-space helpers (shared with students.py)
# ---------------------------------------------------------------------------
def char_codes(text: str) -> np.ndarray:
    """Per-character Unicode code points (utf-32-le view, no Python loop)."""
    return np.frombuffer(text.encode("utf-32-le"), dtype=np.int32)


def whitespace_mask(text: str) -> np.ndarray:
    """bool mask, True where str.isspace() - vectorized over unique chars."""
    codes = char_codes(text)
    if codes.size == 0:
        return np.zeros(0, dtype=bool)
    uniq, inv = np.unique(codes, return_inverse=True)
    is_ws = np.array([chr(int(c)).isspace() for c in uniq])
    return is_ws[inv]


def offsets_from_probs(text: str, char_probs: np.ndarray,
                       threshold: float) -> set[int]:
    """Sentence-end offsets == segments_to_offsets(text, sat.split(text)).

    `char_probs[i]` = probability that a sentence ends AFTER character i
    (0 at characters that are not a subword/unit end). See module docstring
    for the exact derivation of the newline and final-segment rules.
    """
    n = len(text)
    if n == 0:
        return set()
    probs = np.asarray(char_probs)
    assert probs.shape == (n,), (probs.shape, n)
    ws = whitespace_mask(text)
    nonws = np.flatnonzero(~ws)
    if nonws.size == 0:
        return set()
    # model boundaries: indices_to_sentences cuts after the boundary char
    # and attaches the following whitespace run to the LEFT segment, so the
    # segment's end is the last non-whitespace character at or before b
    # (for real SaT outputs b is always non-whitespace; the scan makes the
    # rule exact for any probability pattern, proven in tests).
    b = np.flatnonzero(probs > threshold)
    offs = set()
    if b.size:
        ii = np.searchsorted(nonws, b, side="right")
        ok = ii > 0
        if ok.any():
            offs.update((nonws[ii[ok] - 1] + 1).tolist())
    # newline cuts: offset after the last non-whitespace char before each \n
    nl = np.flatnonzero(char_codes(text) == 10)
    if nl.size:
        ii = np.searchsorted(nonws, nl, side="left")
        ok = ii > 0
        if ok.any():
            offs.update((nonws[ii[ok] - 1] + 1).tolist())
    # the final segment always contributes its end offset
    offs.add(int(nonws[-1]) + 1)
    return offs


def newline_only_offsets(text: str) -> set[int]:
    """Offsets of the newline + final rules with all-zero model probs."""
    return offsets_from_probs(text, np.zeros(len(text)), 2.0)


# ---------------------------------------------------------------------------
# FastSat
# ---------------------------------------------------------------------------
class FastSat:
    """Batched ONNX SaT with one tokenizer pass and vectorized post.

    Parameters
    ----------
    model: HF model name (sat-3l-sm), local snapshot dir, or .onnx file
      (int8 exports pass an .onnx path).
    onnx_path: explicit ONNX file (overrides `model` resolution).
    threads: ONNX Runtime intra-op threads (inter-op is pinned to 1).
    onnx_batch: chunk rows per ORT run (tunable; does not change results).
    stride/block_size/threshold: wtpsplit split() semantics.
    """

    def __init__(self, model: str | Path = "sat-3l-sm", *,
                 onnx_path: str | Path | None = None,
                 threads: int = 2, onnx_batch: int = 32,
                 stride: int = 64, block_size: int = MAX_BLOCK,
                 threshold: float | None = None,
                 tokenizer=None, arena: bool = True):
        import onnxruntime as ort

        self.model_name = str(model)
        self.onnx_path = Path(onnx_path) if onnx_path is not None \
            else resolve_onnx(model)
        self.stride = int(stride)
        self.block_size = int(block_size)
        self.onnx_batch = int(onnx_batch)
        self.threshold = (sat_default_threshold(self.model_name)
                          if threshold is None else float(threshold))
        so = ort.SessionOptions()
        so.intra_op_num_threads = int(threads)
        so.inter_op_num_threads = 1
        # arena=False keeps onnxruntime's BFC arena from growing by
        # power-of-two chunks (measured: ~2 GB of address space retained
        # per session after one batch-32 x 512-token forward, its 400 MB
        # attention buffer is 32*12*512*512 fp32).  Under this repo's
        # machine rules (processes capped at 4-8 GiB address space,
        # docs/STATUS.md Q17b/Q22) several concurrent sessions exceed the
        # cap with the arena on.  Allocation strategy only - numerics are
        # identical either way.
        so.enable_cpu_mem_arena = bool(arena)
        so.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_ENABLE_ALL)
        t0 = time.perf_counter()
        self.sess = ort.InferenceSession(str(self.onnx_path), so,
                                         providers=["CPUExecutionProvider"])
        self.load_s = time.perf_counter() - t0
        self._in_names = {i.name for i in self.sess.get_inputs()}
        assert {"input_ids", "attention_mask"} <= self._in_names, \
            self._in_names
        # wtpsplit's exports declare an fp16 attention_mask input; the
        # fp32-converted quantization inputs declare fp32. Feed whichever
        # the session expects.
        mask_type = {i.name: i.type for i in
                     self.sess.get_inputs()}["attention_mask"]
        self._mask_dtype = (np.float16 if "float16" in mask_type
                            else np.float32)
        self.tokenizer = tokenizer if tokenizer is not None \
            else get_tokenizer()
        self._cls = self.tokenizer.cls_token_id
        self._sep = self.tokenizer.sep_token_id

    # ------------------------------------------------------------------
    def n_params(self) -> int:
        """Parameters from the ONNX initializers (embedding-dominated)."""
        import onnx

        m = onnx.load(str(self.onnx_path), load_external_data=False)
        total = 0
        for init in m.graph.initializer:
            n = 1
            for d in init.dims:
                n *= d
            total += n
        return int(total)

    # ------------------------------------------------------------------
    def predict_proba(self, text_or_texts, stride: int | None = None):
        """Per-character sentence-boundary probabilities (float32).

        String input returns one (n_chars,) array; a list input returns one
        array per text (all texts share one tokenizer call and one chunk
        grid, exactly like wtpsplit's outer batch). `stride` overrides the
        constructor value per call (wtpsplit split(stride=...) semantics).
        """
        single = isinstance(text_or_texts, str)
        texts = [text_or_texts] if single else list(text_or_texts)
        saved = self.stride
        if stride is not None:
            self.stride = int(stride)
        try:
            out = self._predict_proba_batch(texts)
        finally:
            self.stride = saved
        return out[0] if single else out

    def _predict_proba_batch(self, texts: list[str]) -> list[np.ndarray]:
        if not texts:
            return []
        enc = self.tokenizer(
            texts, return_offsets_mapping=True, add_special_tokens=False,
            padding=True, verbose=False)
        ids = np.asarray(enc["input_ids"], dtype=np.int64)
        offs = np.asarray(enc["offset_mapping"], dtype=np.int64)
        # empty-text edge: the tokenizer returns 2-D arrays of shape (N, 0)
        ids = ids.reshape(len(texts), -1)
        offs = offs.reshape(len(texts), -1, 2)
        valid = offs[:, :, 1] > offs[:, :, 0]      # (N, M) real-token mask
        n_tok = valid.sum(axis=1)
        bases = np.concatenate(([0], np.cumsum(n_tok)[:-1]))
        flat_pos = np.flatnonzero(valid.ravel())
        flat_ends = offs[:, :, 1].ravel()[flat_pos]  # char end per token
        flat_ids = ids.ravel()[flat_pos]
        total_tok = int(n_tok.sum())

        # ---- chunk plan over the batch (wtpsplit: block from max length) --
        max_tok = int(n_tok.max())
        block = min(self.block_size, max_tok)
        if block > CONTENT_BLOCK:
            block = CONTENT_BLOCK
        plans: list[tuple[int, int, int]] = []      # (text_idx, tok_s, tok_e)
        for i, n in enumerate(n_tok):
            for j in range(0, n, self.stride):
                s, e = j, j + block
                if e >= n:
                    e = n
                    s = max(e - block, 0)
                    plans.append((i, s, e))
                    break
                plans.append((i, s, e))
        K = len(plans)

        acc = np.zeros(total_tok, dtype=np.float32)
        cnt = np.zeros(total_tok, dtype=np.float32)
        if K:
            input_ids = np.zeros((K, block + 2), dtype=np.int64)
            attn = np.zeros((K, block + 2), dtype=self._mask_dtype)
            for k, (i, s, e) in enumerate(plans):
                fp = bases[i] + s
                input_ids[k, 0] = self._cls
                input_ids[k, 1:1 + (e - s)] = flat_ids[fp:fp + (e - s)]
                input_ids[k, 1 + (e - s)] = self._sep
                attn[k, :e - s + 2] = 1

            plan_i = np.array([p[0] for p in plans], dtype=np.int64)
            plan_s = np.array([p[1] for p in plans], dtype=np.int64)
            plan_e = np.array([p[2] for p in plans], dtype=np.int64)
            for b0 in range(0, K, self.onnx_batch):
                b1 = min(b0 + self.onnx_batch, K)
                logits = self.sess.run(
                    None, {"input_ids": input_ids[b0:b1],
                           "attention_mask": attn[b0:b1]})[0]
                # strip CLS/SEP, take the newline logit (label 0)
                content = np.asarray(logits[:, 1:-1, 0], dtype=np.float32)
                lens = plan_e[b0:b1] - plan_s[b0:b1]
                pos = _ragged_arange(lens)           # position within chunk
                tgt = np.repeat(bases[plan_i[b0:b1]] + plan_s[b0:b1],
                                lens) + pos          # global token index
                rows = np.repeat(np.arange(b1 - b0, dtype=np.int64), lens)
                # bincount accumulates in float64 (order-free, faster than
                # np.add.at); fp32 storage rounds once per ONNX batch
                acc += np.bincount(tgt, weights=content[rows, pos],
                                   minlength=total_tok)
                cnt += np.bincount(tgt, minlength=total_tok)

        tok_prob = np.zeros(total_tok, dtype=np.float32)
        covered = cnt > 0
        tok_prob[covered] = 1.0 / (1.0 + np.exp(
            -acc[covered] / cnt[covered]))

        out = []
        ptr = 0
        for i, text in enumerate(texts):
            cp = np.zeros(len(text), dtype=np.float32)
            if n_tok[i]:
                ends = flat_ends[ptr:ptr + n_tok[i]]
                cp[ends - 1] = tok_prob[ptr:ptr + n_tok[i]]
            out.append(cp)
            ptr += n_tok[i]
        return out

    # ------------------------------------------------------------------
    def boundary_offsets(self, text_or_texts, stride: int | None = None):
        """End-to-end: string(s) -> sentence-end char offsets."""
        single = isinstance(text_or_texts, str)
        texts = [text_or_texts] if single else list(text_or_texts)
        out = [offsets_from_probs(t, p, self.threshold)
               for t, p in zip(texts,
                               self.predict_proba(texts, stride=stride))]
        return out[0] if single else out


def _ragged_arange(lens: np.ndarray) -> np.ndarray:
    """concatenation of arange(l) for l in lens, vectorized."""
    total = int(lens.sum())
    if total == 0:
        return np.zeros(0, dtype=np.int64)
    starts = np.cumsum(lens) - lens
    return np.arange(total) - np.repeat(starts, lens)
