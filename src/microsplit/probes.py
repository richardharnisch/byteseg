"""Probe ladder: frozen subword encoders with a linear head (PLAN.md C3).

Purpose: test whether sentence-boundary detection on (un)punctuated text
depends on pretrained knowledge by training the SAME supervision (a logical
head on candidate features) on top of DIFFERENT frozen encoders:

    (a) xlmr-3l   facebookAI/xlm-roberta-base, first 3 transformer layers
                  (generic MLM pretraining; same depth as SaT-3l)
    (b) sat-3l    segment-any-text/sat-3l backbone (newline-prediction
                  pretraining with corruption), final hidden states before
                  its output head
    (c) sat-3l-sm segment-any-text/sat-3l-sm backbone, same treatment
                  (CAVEAT: fine-tuned on segmented corpora that likely
                  include UD - reference encoder, not a clean "pretraining
                  only" case)
    (d) xlmr-12l  xlm-roberta-base all 12 layers (optional)

wtpsplit 2.2.2 internals this replicates (verified against the installed
source in .venv/lib/python3.12/site-packages/wtpsplit/):

- SaT wraps a SubwordXLMForTokenClassification (wtpsplit/models.py:1040).
  SaT.__init__ loads it via AutoModelForTokenClassification.from_pretrained
  (wtpsplit/__init__.py:798) after registering the class
  (wtpsplit/models.py:1503: AutoModelForTokenClassification.register(
  SubwordXLMConfig, SubwordXLMForTokenClassification)).  Its forward
  accepts output_hidden_states=True and returns TokenClassifierOutput with
  hidden_states=outputs.hidden_states (wtpsplit/models.py:1109-1114);
  hidden_states[-1] is the final backbone state, exactly the tensor that
  feeds dropout -> classifier (drops at eval = identity), i.e. the "final
  hidden states before the output head".  For sat-3l the config carries
  lookahead=48 (each layer attends at most 16 tokens to the right;
  SubwordXLMRobertaModel.effective_lookahead = 48 // num_hidden_layers),
  which is part of the encoder and is preserved by simply calling forward.

- wtpsplit/extract.py:extract() tokenizes the text with
  add_special_tokens=False + return_offsets_mapping=True, slices the TOKEN
  sequence (text_lengths are token counts) into chunks of block_size
  (= min(max_block_size, n_tokens), reduced to <= 510 to leave room for
  CLS/SEP) walking forward by `stride` tokens, runs [CLS] + chunk + [SEP]
  through the model, strips the CLS/SEP positions (logits[:, 1:-1, :]) and
  averages over every chunk covering the token with `weighting` weights
  ("uniform" = all ones):
      all_logits[start:end] += weights[:n] * chunk_logits
      all_counts[start:end] += weights[:n];  final = sum / counts.
  This module averages HIDDEN STATES (fp32) instead of logits; for a linear
  head the two commute (mean of W.h_i + b == W.mean(h_i) + b).

- wtpsplit/utils/__init__.py:445 token_to_char_probs writes each subword's
  boundary logit at the LAST character of its span:
  char_probs[offset[:, 1] - 1] = token_logits[i].  A candidate boundary at
  char offset p (the boundary sits before text[p]) therefore corresponds to
  char index p-1 in the per-char probability array.

Probe readout: the feature for candidate p is the hidden state of the
subword token whose character span covers text[p-1] (the last character
before the candidate).  For whitespace-separated and punctuation-terminated
text that token's span ends exactly at p ("exact"); wtpsplit's own char
mapping would write exactly this token's logit at char p-1 for these
candidates.  Candidates whose covering token spans past p
("non-exact", e.g. a sentencepiece token merged across the boundary) read
that covering token anyway.  Candidates whose char p-1 lies inside no
token span ("gap") read the last token starting at or before p-1 (or token
0); expected to be impossible on this corpus.  Both exceptional categories
are counted and reported per set.

Candidates are microsplit.triggers.candidate_positions minus paragraph ends
(paragraph ends are hard boundaries, never modeled, added to every system's
predictions and removed again by the "nonpara" metric).

All extraction is deterministic and resumable: features are cached to disk
per (encoder, treebank, split, variant) with an atomic tmp+rename write.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np

# wtpsplit split()/predict_proba defaults used by the pilot (eval_pilot.py
# SAT_KWARGS): block_size 512, batch_size 32, weighting uniform, stride 64.
# PROTOCOL v2 (orchestrator decision 2026-11-25): probes use stride 256
# (2x chunk redundancy instead of wtpsplit's 8x) for ALL probe encoders, so
# the ladder compares encoders under one identical pipeline; the full-model
# SaT numbers from the pilot (stride 64) remain an EXTERNAL reference.  The
# stride effect on the full model is MEASURED, not assumed:
# scripts/probes/eval_fullref.py scores sat-3l-sm's own classifier head on
# the cached stride-256 averaged hidden states.
# verify_adapter.py asserts the chunk replica equals the library at BOTH
# stride 64 (the pilot's setting) and stride 256 (the probe setting).
BLOCK_SIZE = 512  # max_block_size; extract() reduces to <= 510 for subwords
STRIDE = 256
BATCH_SIZE = 32
HIDDEN = 768
XLMR_NAME = "facebookAI/xlm-roberta-base"
ENCODERS = ("xlmr-3l", "xlmr-12l", "sat-3l", "sat-3l-sm")
# candidate cap per treebank x condition for training (task spec)
TRAIN_CAP_CAND = 20_000
TRAIN_CAP_POS = 5_000
TRAIN_WINDOW = 12_000  # chars per sampled train window
SEED = 0

# Default token ids of the xlm-roberta tokenizer (cls 0, sep 2); taken from
# the tokenizer object at runtime, these are only a fallback for tests.
_CLS_ID = 0
_SEP_ID = 2

_TOKENIZER = None


# ---------------------------------------------------------------------------
# stable seeds
# ---------------------------------------------------------------------------
def stable_seed(*parts) -> int:
    """Deterministic 64-bit seed from string parts (order preserved)."""
    h = hashlib.sha256("::".join(str(p) for p in parts).encode("utf-8"))
    return int.from_bytes(h.digest()[:8], "little")


# ---------------------------------------------------------------------------
# tokenizer
# ---------------------------------------------------------------------------
def get_tokenizer():
    """The xlm-roberta-base tokenizer (shared by SaT and all probe encoders;
    SaT's default tokenizer_name_or_path is facebookAI/xlm-roberta-base)."""
    global _TOKENIZER
    if _TOKENIZER is None:
        from transformers import AutoTokenizer

        _TOKENIZER = AutoTokenizer.from_pretrained(XLMR_NAME, verbose=False)
    return _TOKENIZER


def tokenize_text(text: str):
    """Token offsets replicate wtpsplit/extract.py:235-240 exactly:
    add_special_tokens=False, return_offsets_mapping=True.  Returns
    (input_ids list[int], starts np.int64[N], ends np.int64[N]) with
    zero-length spans (none for this tokenizer) dropped."""
    enc = get_tokenizer()(
        text, return_offsets_mapping=True, add_special_tokens=False,
        verbose=False)
    ids = np.asarray(enc["input_ids"], dtype=np.int64)
    offs = np.asarray(enc["offset_mapping"], dtype=np.int64)
    if len(offs) and ((offs[:, 1] - offs[:, 0]) <= 0).any():
        keep = (offs[:, 1] - offs[:, 0]) > 0
        ids, offs = ids[keep], offs[keep]
    return ids.tolist(), offs[:, 0].copy(), offs[:, 1].copy()


# ---------------------------------------------------------------------------
# encoders
# ---------------------------------------------------------------------------
def load_forward(name: str):
    """Load a frozen encoder; return (forward_fn, info dict).

    forward_fn(input_ids int64[B, L], attention_mask float32[B, L]) ->
    float32[B, L, 768] hidden states that feed the (linear) output position:
    - xlmr-3l/12l:  last_hidden_state of XLMRobertaModel (xlm-roberta-base
      first-3-layer truncated / full-12-layer);
    - sat-3l/sat-3l-sm: hidden_states[-1] of SubwordXLMForTokenClassification
      with output_hidden_states=True (== the tensor that feeds its
      dropout->classifier; eval-mode dropout is identity).
    Models run in torch.inference_mode() on CPU, model.eval().
    """
    if name not in ENCODERS:
        raise ValueError(f"unknown encoder {name!r}; expected {ENCODERS}")
    import torch

    torch.set_num_threads(3)
    if name.startswith("xlmr-"):
        import transformers  # noqa: F401

        from transformers import AutoModel

        model = AutoModel.from_pretrained(XLMR_NAME)
        n_keep = 3 if name == "xlmr-3l" else 12
        kept = model.encoder.layer[:n_keep]
        del model.encoder.layer
        model.encoder.layer = kept
        info = {
            "encoder": name, "origin": XLMR_NAME, "layers": n_keep,
            "attention": "full (no lookahead)",
            "states": "last_hidden_state of truncated XLMRobertaModel",
        }

        def forward(input_ids, attention_mask):
            with torch.inference_mode():
                out = model(
                    input_ids=torch.from_numpy(input_ids),
                    attention_mask=torch.from_numpy(attention_mask))
            return out.last_hidden_state.numpy().astype(np.float32)
    else:
        import wtpsplit.models  # noqa: F401  (registers SubwordXLM classes)

        from transformers import AutoModelForTokenClassification

        model = AutoModelForTokenClassification.from_pretrained(
            f"segment-any-text/{name}")
        info = {
            "encoder": name, "origin": f"segment-any-text/{name}",
            "layers": model.config.num_hidden_layers,
            "attention": (
                "lookahead-48 (16 per layer)"
                if getattr(model.config, "lookahead", None) is not None
                else "full (no lookahead)"),
            "states": ("hidden_states[-1] of "
                       "SubwordXLMForTokenClassification forward"),
        }
        model.eval()

        def forward(input_ids, attention_mask):
            with torch.inference_mode():
                out = model(
                    input_ids=torch.from_numpy(input_ids),
                    attention_mask=torch.from_numpy(attention_mask),
                    output_hidden_states=True)
            return out.hidden_states[-1].numpy().astype(np.float32)

    model.eval()
    return forward, info


# ---------------------------------------------------------------------------
# wtpsplit chunk protocol (extract.py replica, hidden states)
# ---------------------------------------------------------------------------
def chunk_plan(n_tokens: int, block_size: int = BLOCK_SIZE,
               stride: int = STRIDE):
    """Chunk (token_start, token_end) list; replica of
    wtpsplit/extract.py:250-309 for a single text:
      block = min(max_block_size, n_tokens); if block > 510: block = 510
      (downsampling_rate of these configs is absent -> 1, ceil no-op)
      chunks: for j in range(0, n, stride): start,end = j, j+block;
              if end >= n: end = n; start = max(n - block, 0); append+break.
    """
    if n_tokens <= 0:
        return [], 0
    block = min(block_size, n_tokens)
    if block > 510:
        block = 510
    plan = []
    for j in range(0, n_tokens, stride):
        start, end = j, j + block
        if end >= n_tokens:
            end = n_tokens
            start = max(end - block, 0)
            plan.append((start, end))
            break
        plan.append((start, end))
    return plan, block


def chunked_hidden(forward_fn, input_ids, block_size: int = BLOCK_SIZE,
                   stride: int = STRIDE, batch_size: int = BATCH_SIZE):
    """Per-token hidden states averaged over overlapping chunks, the way
    wtpsplit extract() averages logits (weighting="uniform": all weights 1).

    Returns (hidden float32[n_tokens, 768], n_chunks).
    """
    n = len(input_ids)
    if n == 0:
        return np.zeros((0, HIDDEN), dtype=np.float32), 0
    plan, block = chunk_plan(n, block_size, stride)
    tok = get_tokenizer()
    cls_id = tok.cls_token_id if tok.cls_token_id is not None else _CLS_ID
    sep_id = tok.sep_token_id if tok.sep_token_id is not None else _SEP_ID
    pad_ids = np.zeros((len(plan), block + 2), dtype=np.int64)
    att = np.zeros((len(plan), block + 2), dtype=np.float32)
    for k, (s, e) in enumerate(plan):
        ln = e - s
        pad_ids[k, 0] = cls_id
        pad_ids[k, 1:1 + ln] = input_ids[s:e]
        pad_ids[k, 1 + ln] = sep_id
        att[k, :2 + ln] = 1.0
    total = None
    counts = np.zeros(n, dtype=np.float32)
    for b0 in range(0, len(plan), batch_size):
        chunk_ids = pad_ids[b0:b0 + batch_size]
        chunk_att = att[b0:b0 + batch_size]
        hidden = forward_fn(chunk_ids, chunk_att)  # [B, block+2, H]
        if total is None:  # hidden size from the encoder (768 for these)
            total = np.zeros((n, hidden.shape[2]), dtype=np.float32)
        for r in range(chunk_ids.shape[0]):
            s, e = plan[b0 + r]
            total[s:e] += hidden[r, 1:1 + (e - s)]
            counts[s:e] += 1.0
    assert total is not None and (counts > 0).all(), \
        "chunk plan must cover every token"
    return total / counts[:, None], len(plan)


def char_probs_from_tokens(text: str, token_logits: np.ndarray,
                           starts: np.ndarray = None,
                           ends: np.ndarray = None):
    """wtpsplit token_to_char_probs replica (utils/__init__.py:445-456):
    char_probs of shape (len(text), num_labels), initialized -inf, with the
    logit of each token written at the LAST character of its span. Returns an
    (n_chars, num_labels) array; verification compares
    sigmoid(char_probs[:, 0]) against SaT.predict_proba output."""
    if starts is None or ends is None:
        _, starts, ends = tokenize_text(text)
    out = np.full((len(text), token_logits.shape[1]), -np.inf,
                  dtype=np.float32)
    keep = ends > starts
    out[ends[keep] - 1] = token_logits[keep]
    return out


# ---------------------------------------------------------------------------
# candidate readout
# ---------------------------------------------------------------------------
CAT_EXACT = 0          # covering token ends exactly at p (span end == p)
CAT_NONEXACT = 1       # covering token spans past p
CAT_GAP_PREV = 2       # no span covers p-1; last token with start <= p-1
CAT_GAP_FIRST = 3      # no span covers p-1 and none starts before it -> tok 0


def readout_indices(cand, starts, ends):
    """Token index per candidate offset p (feature token spans text[p-1]).

    (tok_idx int64[C], category int8[C]) with the categories above.
    Spans are disjoint and sorted (fast tokenizer), so the covering token of
    char c=p-1 is the FIRST token whose end > c; if that token's start is
    beyond c the char lies in a gap (whitespace never triggers this:
    candidate chars are punctuation or the last char of a word, but
    control/unknown characters might).
    """
    p = np.asarray(cand, dtype=np.int64)
    if p.size == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int8)
    c = p - 1
    n = len(starts)
    # covering token (disjoint ordered spans) = FIRST token whose end > c
    idx = np.searchsorted(ends, c, side="right")
    in_range = idx < n
    idx_safe = np.clip(idx, 0, n - 1)
    covers = in_range & (starts[idx_safe] <= c)
    exact = covers & (ends[idx_safe] == c + 1)
    # fallback: last token starting at or before c
    prev = np.searchsorted(starts, c, side="right") - 1
    has_prev = prev >= 0
    tok = np.where(exact | covers, idx_safe,
                   np.where(has_prev, np.clip(prev, 0, n - 1), 0))
    cat = np.where(
        exact, CAT_EXACT,
        np.where(covers, CAT_NONEXACT,
                 np.where(has_prev, CAT_GAP_PREV, CAT_GAP_FIRST)))
    return tok.astype(np.int64), cat.astype(np.int8)


def category_counts(cat: np.ndarray) -> dict:
    return {
        "candidates": int(cat.size),
        "exact": int((cat == CAT_EXACT).sum()),
        "nonexact_covered": int((cat == CAT_NONEXACT).sum()),
        "gap_prev": int((cat == CAT_GAP_PREV).sum()),
        "gap_first": int((cat == CAT_GAP_FIRST).sum()),
    }


# ---------------------------------------------------------------------------
# set loading (mirrors scripts/pilot/eval_pilot.py load_case)
# ---------------------------------------------------------------------------
def load_set(data_root, treebank: str, split: str, variant: str,
             cut: int | None = None):
    """text, gold, para, units (units restricted exactly like the pilot)."""
    d = Path(data_root) / treebank / split / variant
    text = (d / "text.txt").read_text(encoding="utf-8")
    gold = set(json.loads((d / "gold.json").read_text(encoding="utf-8")))
    para = set(json.loads((d / "para.json").read_text(encoding="utf-8")))
    units = json.loads(
        (Path(data_root) / treebank / split / "meta.json").read_text(
            encoding="utf-8"))["units"][variant]
    if cut is not None:
        text = text[:cut]
        gold = {g for g in gold if g < cut}
        para = {p for p in para if p < cut}
        units = [u for u in units if u[1] <= cut]
        units += [[u[0], cut] for u in units if u[0] < cut < u[1]]
        units.sort()
    return text, gold, para, units


def compute_cut(text: str, gold: set, para: set, limit: int):
    """Pilot truncation rule (scripts/pilot/build_pilot_meta.py:126-174):
    whole if <= limit; else largest paragraph end in [limit/2, limit]; else
    largest sentence end <= limit."""
    n = len(text)
    if n <= limit:
        return None, "none_kept_full", n
    para_near = [p for p in para if limit // 2 <= p <= limit]
    if para_near:
        cut, mode = max(para_near), "paragraph_end"
    else:
        sent_near = [g for g in gold if 0 < g <= limit]
        assert sent_near, "no sentence end below the cut limit"
        cut, mode = max(sent_near), "sentence_end"
    assert 0 < cut < n
    return cut, mode, cut


def candidate_positions_subset(text: str, para: set):
    """microsplit.triggers.candidate_positions minus paragraph ends."""
    from microsplit.triggers import candidate_positions

    return [p for p in candidate_positions(text) if p not in para]


# ---------------------------------------------------------------------------
# feature extraction for one text
# ---------------------------------------------------------------------------
def feature_pass(forward_fn, text: str, cand, block_size=BLOCK_SIZE,
                 stride=STRIDE, batch_size=BATCH_SIZE):
    """Run the encoder over the full text in wtpsplit's chunk protocol and
    read out candidate features.  Returns (X float32[C, 768], stats)."""
    ids, starts, ends = tokenize_text(text)
    hidden, n_chunks = chunked_hidden(
        forward_fn, ids, block_size, stride, batch_size)
    tok, cat = readout_indices(cand, starts, ends)
    if hidden.size == 0:
        X = np.zeros((len(cand), 768), dtype=np.float32)
    else:
        X = hidden[tok]
    stats = {
        "n_tokens": len(ids),
        "n_chunks": n_chunks,
        "block": min(block_size, len(ids)) if len(ids) else 0,
        "stride": stride,
        "chars": len(text),
        **category_counts(cat),
    }
    return X, stats, tok, cat, (starts, ends)


# ---------------------------------------------------------------------------
# train sampling: shuffled fixed windows, caps, seeded downselection
# ---------------------------------------------------------------------------
def train_window_plan(text: str, gold: set, para: set,
                      window_chars: int = TRAIN_WINDOW,
                      want_cand: int = TRAIN_CAP_CAND,
                      want_pos: int = TRAIN_CAP_POS,
                      seed: int = SEED):
    """Select training windows: text partitioned into consecutive windows of
    `window_chars` chars, visited in seeded shuffled order until the running
    candidate count >= want_cand AND positives >= want_pos (or all windows
    visited).  Window edges are not snapped (may split a sentence; the gold
    end of a straddled sentence is dropped, like the pilot's cut rule).

    Returns (selected list[(start, end)], stats dict).  Pure function of the
    inputs + seed.
    """
    n = len(text)
    if n == 0:
        return [], {"windows_total": 0, "windows_selected": 0,
                    "window_chars": window_chars, "seed": seed,
                    "candidates_in_sample": 0, "positives_in_sample": 0}
    bounds = [(i * window_chars, min((i + 1) * window_chars, n))
              for i in range(math.ceil(n / window_chars))]
    order = np.random.default_rng(seed).permutation(len(bounds))
    from microsplit.triggers import candidate_positions

    # "positives" = candidate positions that are gold sentence ends;
    # paragraph positions are hard boundaries, never modeled candidates,
    # so they must not count toward the cap (a full-text gold set has
    # ~10-20% of ends at paragraph boundaries).  Sorted array for fast
    # range counting on large train splits (SynTagRus: 7M chars, 70k gold).
    gold_arr = np.fromiter(
        (g for g in gold if g not in para and 0 < g < n),
        dtype=np.int64, count=-1)
    gold_arr.sort()
    para_set = para if isinstance(para, (set, frozenset)) else set(para)

    def count_gold(lo, hi):
        return int(np.searchsorted(gold_arr, hi - 1, side="right")
                   - np.searchsorted(gold_arr, lo, side="left"))

    pos_count = 0
    cand_count = 0
    selected = []
    for i in order:
        s, e = bounds[i]
        selected.append((int(s), int(e)))
        pos_count += count_gold(s + 1, e)
        cand_count += sum(
            1 for p in candidate_positions(text[s:e])
            if (p + s) not in para_set and s < p + s < e)
        if cand_count >= want_cand and pos_count >= want_pos:
            break
    stats = {
        "windows_total": len(bounds), "windows_selected": len(selected),
        "window_chars": window_chars, "seed": seed,
        "candidates_in_sample": cand_count, "positives_in_sample": pos_count,
    }
    return selected, stats


def downselect(labels: np.ndarray, seed: int,
               want_cand: int = TRAIN_CAP_CAND,
               want_pos: int = TRAIN_CAP_POS):
    """Seeded sample of feature indices: all positives up to want_pos, then
    negatives to reach want_cand total.  Returns (indices int64[N], info)."""
    y = np.asarray(labels)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    rng = np.random.default_rng(seed)
    n_pos = min(len(pos), want_pos)
    if n_pos < len(pos):
        pos_sel = rng.choice(pos, size=n_pos, replace=False)
    else:
        pos_sel = pos
    want_neg = max(0, want_cand - len(pos_sel))
    if want_neg < len(neg):
        neg_sel = rng.choice(neg, size=want_neg, replace=False)
    else:
        neg_sel = neg
    out = np.concatenate([pos_sel, neg_sel]).astype(np.int64)
    info = {
        "positives_available": int(len(pos)), "negatives_available": int(len(neg)),
        "positives_selected": int(len(pos_sel)), "negatives_selected": int(len(neg_sel)),
        "selected_total": int(len(out)), "seed": seed,
    }
    return out, info


# ---------------------------------------------------------------------------
# feature cache (resumable; atomic writes)
# ---------------------------------------------------------------------------
def save_features(path: Path, cand, X, y, meta: dict):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp.npz")
    np.savez_compressed(
        tmp,
        cand=np.asarray(cand, dtype=np.int64),
        X=np.asarray(X, dtype=np.float16),
        y=np.asarray(y, dtype=np.int8),
        meta=np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8))
    tmp.replace(path)


def load_features(path: Path):
    """Inverse of save_features.  Returns (cand, X float16, y, meta dict)."""
    with np.load(Path(path)) as z:
        cand = z["cand"]
        X = z["X"]
        y = z["y"]
        meta = json.loads(z["meta"].tobytes().decode("utf-8"))
    return cand, X, y, meta


# ---------------------------------------------------------------------------
# linear probe head
# ---------------------------------------------------------------------------
def fit_logistic(X, y, C: float, seed: int = SEED, max_iter: int = 2000):
    """StandardScaler + sklearn LogisticRegression (l2, lbfgs).

    The scaler is part of the head (a fixed affine transform of the frozen
    features); with an unpenalized intercept the standardization is absorbed
    by training.  Only affects the L2 geometry (features are ~unit-scale
    LayerNorm outputs; standardization makes C comparable across encoders).
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("logreg", LogisticRegression(
            C=C, penalty="l2", solver="lbfgs", max_iter=max_iter, tol=1e-4,
            random_state=seed)),
    ])
    pipe.fit(np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.int8))
    return pipe


def probe_scores(head, X) -> np.ndarray:
    """P(candidates are sentence ends), float64."""
    return head.predict_proba(np.asarray(X, dtype=np.float32))[:, 1]


def save_head(path: Path, head, meta: dict):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lr = head.named_steps["logreg"]
    sc = head.named_steps["scaler"]
    tmp = path.with_suffix(path.suffix + ".tmp.npz")
    np.savez(
        tmp,
        coef=lr.coef_.astype(np.float32),
        intercept=lr.intercept_.astype(np.float32),
        mean=sc.mean_.astype(np.float32),
        scale=sc.scale_.astype(np.float32),
        classes=lr.classes_.astype(np.int64),
        meta=np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8))
    tmp.replace(path)


def load_head(path: Path):
    with np.load(Path(path)) as z:
        coef = z["coef"].astype(np.float32)
        intercept = z["intercept"].astype(np.float32)
        mean = z["mean"].astype(np.float32)
        scale = z["scale"].astype(np.float32)
        meta = json.loads(z["meta"].tobytes().decode("utf-8"))

    class _Head:
        """predict_proba([, 1]) replica of the sklearn pipeline."""

        def predict_proba(self, X):
            Xs = (np.asarray(X, dtype=np.float32) - mean) / scale
            z = Xs @ coef.T + intercept  # [N] or [N, 1]
            z = z.astype(np.float64).reshape(len(Xs) if Xs.ndim == 1
                                             else Xs.shape[0], -1)[:, 0]
            pr = 1.0 / (1.0 + np.exp(-z))
            pr = np.clip(pr, 1e-12, 1 - 1e-12)
            return np.stack([1 - pr, pr], axis=1)

    return _Head(), meta


# ---------------------------------------------------------------------------
# prediction + scoring helpers (mirror eval_pilot.py conventions)
# ---------------------------------------------------------------------------
def threshold_predictions(cand, probs, threshold: float, para: set):
    """Predicted boundary offsets = candidates >= threshold, union para.
    Every system gets paragraph ends for free (pilot protocol)."""
    pred = {int(p) for p, q in zip(cand, probs) if q >= threshold}
    return pred | set(para)


def per_set_counts(pred: set, gold: set, para: set, units, metrics2):
    out = {}
    for mode, m in (("standard", metrics2.STANDARD),
                    ("nonpara", metrics2.NONPARA)):
        tp, fp, fn = metrics2.counts_per_unit(pred, gold, para, units, mode=m)
        out[mode] = {
            "f1": metrics2.f1_from_counts(tp, fp, fn),
            "tp": [int(x) for x in tp],
            "fp": [int(x) for x in fp],
            "fn": [int(x) for x in fn],
        }
    return out


def average_precision(labels, probs):
    from sklearn.metrics import average_precision_score

    if len(set(labels.tolist())) < 2:
        return float("nan")  # undefined; caller reports per-set only
    return float(average_precision_score(labels, probs))
