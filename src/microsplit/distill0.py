"""Phase-0 decisive experiment (gate G0c): clean-view targets under corruption.

Question (PLAN.md Phase 0.1 / report section 5): does training sat-1l-sm on
corrupted text with SOFT targets taken from the CLEAN view of the same text
add noisy-text accuracy that SaT's own training lacks?

Pipeline implemented here (scripts in ``scripts/distill0/`` drive it):

1. Corpus: ~5M train + 0.5M dev characters per language of FineWeb-2
   (FineWeb ``sample-10BT`` for English), whitespace-normalized to single
   spaces (newlines -> space, matching how evaluation text is fed: SaT's
   ``split_on_input_newlines=True`` splits on newlines before inference, so
   the model never sees one; within a paragraph the v219 eval texts are
   sentences joined by single spaces).
2. Teacher: sat-3l-sm (ONNX, ``predict_proba``), stride 256, block 512 ->
   per-character boundary probabilities on the CLEAN text, stored uint8
   (``round(p*255)``).
3. Corruption ``nopunct_all_lower`` (the exact semantics of
   ``microsplit.variants`` for flat text): drop every Unicode P* character,
   per-character lowercase (Turkish İ->i, I->ı for tr; a character whose
   lowercase is not exactly one code point stays unchanged), whitespace runs
   collapse to one space between two surviving characters, never at the
   start, glued characters stay glued.
4. Mapping clean->corrupted: a boundary after clean character i becomes a
   boundary after the last kept NON-SPACE character at or before i; several
   clean positions merging into one corrupted position take the MAXIMUM of
   their probabilities (``map_clean_probs``), computed in float and quantized
   to uint8 afterwards.
5. Token targets: a token's target is the mapped probability at the LAST
   character of its span (where wtpsplit reads/writes boundary logits,
   ``token_to_char_probs``). Positions that hold no value (spaces) inherit
   the value of the last non-space position at or before them
   (``spread_full``): a boundary after a single space is the same physical
   boundary as after the preceding character (``segments_to_offsets`` maps
   both to the offset after the last non-whitespace character).
6. Student: sat-1l-sm PyTorch weights via wtpsplit's registered model
   classes; BCE on soft targets at every token; input embedding matrix
   FROZEN; blocks [CLS]+256 tokens+[SEP], batch 32, AdamW lr 3e-5, linear
   warm-up 100 steps then linear decay, one pass, seed 0.
   Views: the first 1/3 of each language's characters is presented CLEAN
   with clean-view targets, the last 2/3 as nopunct_all_lower with mapped
   clean-view targets (each character seen exactly once, ~1:2 by chars).
7. Arms: A0 = sat-1l-sm unchanged; A1 = clean-view targets; A2 = same blocks
   and schedule, targets = teacher probabilities computed on the corrupted
   view itself.
8. Evaluation: v219 test sets, non-paragraph macro F1 (metrics2) at fixed
   threshold 0.25, strides 256 and 64; cut (i) = the bench_text.json cuts,
   cut (ii) = full texts; bootstrap CIs over meta.json units and paired
   macro differences (A1-A0, A2-A0, A1-A2).

Only this module + scripts/distill0/ + data/distill_pilot/ +
results/distill0/ + tests/test_distill0.py are written; everything else is
imported read-only.
"""
from __future__ import annotations

import json
import unicodedata
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# languages / configs
# ---------------------------------------------------------------------------
LANGS = ["en", "de", "fr", "es", "ru", "pl", "it", "tr", "hi", "ko"]
LANG_NAMES = {
    "en": "English", "de": "German", "fr": "French", "es": "Spanish",
    "ru": "Russian", "pl": "Polish", "it": "Italian", "tr": "Turkish",
    "hi": "Hindi", "ko": "Korean",
}
# FineWeb-2 configs (verified against the HF repo file tree, 2026-11-26);
# English comes from HuggingFaceFW/fineweb, config sample-10BT.
FW2_CONFIGS = {
    "de": "deu_Latn", "fr": "fra_Latn", "es": "spa_Latn", "ru": "rus_Cyrl",
    "pl": "pol_Latn", "it": "ita_Latn", "tr": "tur_Latn", "hi": "hin_Deva",
    "ko": "kor_Hang",
}
EN_REPO = "HuggingFaceFW/fineweb"
EN_CONFIG = "sample-10BT"
TURKISH = {"tr"}

TEACHER_MODEL = "sat-3l-sm"
STUDENT_MODEL = "sat-1l-sm"
STRIDE = 256
BLOCK_SIZE = 512
TEACHER_BATCH = 64          # free performance knob; does not change outputs
THRESHOLD = 0.25            # wtpsplit default for *-sm models
TRAIN_BLOCK_TOKENS = 256
TRAIN_BATCH = 32
LR = 3e-5
WARMUP_STEPS = 100
SEED = 0
TRAIN_CHARS = 5_000_000
DEV_CHARS = 500_000
DEV_EVAL_CHARS = 120_000    # per language+view, for checkpoint selection
UNIT_CHARS = 10_000         # metrics2 units for dev-text F1
BOOTSTRAP_N = 10_000

_TR_MAP = {"İ": "i", "I": "ı"}   # same as microsplit.variants


# ---------------------------------------------------------------------------
# corruption (nopunct_all_lower on flat text) + clean->corrupted mapping
# ---------------------------------------------------------------------------
class CorruptView:
    """Result of corrupting one flat (no newlines) text.

    ``kept_clean_idx`` / ``corr_pos_of_kept`` are aligned arrays: the k-th
    kept non-space character of the clean text sits at clean index
    ``kept_clean_idx[k]`` and at corrupted position ``corr_pos_of_kept[k]``.
    Space positions in the corrupted text are single and always both
    preceded and followed by a kept character (leading/trailing whitespace
    is dropped, runs collapse to one space).
    """

    def __init__(self, text: str, kept_clean_idx, corr_pos_of_kept,
                 n_dropped_punct: int):
        self.text = text
        self.kept_clean_idx = np.asarray(kept_clean_idx, dtype=np.int64)
        self.corr_pos_of_kept = np.asarray(corr_pos_of_kept, dtype=np.int64)
        self.n_dropped_punct = int(n_dropped_punct)


def corrupt_text(text: str, turkish: bool = False) -> CorruptView:
    """nopunct_all_lower for flat text (microsplit.variants semantics).

    - drop every character whose unicodedata category starts with ``P``;
    - lowercase character by character (Turkish İ->i, I->ı when ``turkish``;
      any other character whose lowercase is not exactly one code point
      stays unchanged);
    - whitespace: if the clean text had whitespace anywhere between two
      surviving characters, exactly one space is emitted between them;
      otherwise the characters stay glued; whitespace never appears at the
      start, trailing whitespace is dropped, and a whitespace run collapses
      to one space (pending gaps survive dropped punctuation).
    """
    out: list[str] = []
    kept_clean_idx: list[int] = []
    corr_pos: list[int] = []
    pending = False
    n_dropped_punct = 0
    cat = unicodedata.category
    for i, ch in enumerate(text):
        if ch.isspace():
            pending = True
        elif cat(ch)[0] == "P":
            n_dropped_punct += 1
        else:
            if turkish and ch in _TR_MAP:
                low = _TR_MAP[ch]
            else:
                low = ch.lower()
                if len(low) != 1:
                    low = ch
            if pending:
                if out:
                    out.append(" ")
                pending = False
            kept_clean_idx.append(i)
            corr_pos.append(len(out))
            out.append(low)
    return CorruptView("".join(out), kept_clean_idx, corr_pos,
                       n_dropped_punct)


def lower_char(ch: str, turkish: bool = False) -> str:
    """Single-character lowercase with the variants.py rules."""
    if turkish and ch in _TR_MAP:
        return _TR_MAP[ch]
    low = ch.lower()
    return low if len(low) == 1 else ch


def map_clean_probs(clean_probs: np.ndarray, view: CorruptView,
                    n_clean: int) -> np.ndarray:
    """Map clean-view per-character probabilities onto the corrupted text.

    Boundary after clean char i -> boundary after the last kept non-space
    char at or before i; merged positions take the maximum. Returns a float
    array of length ``len(view.text)`` with values only at kept positions
    (spaces left at 0; use :func:`spread_full` to fill them).
    """
    probs = np.asarray(clean_probs, dtype=np.float64)
    if len(probs) != n_clean:
        raise ValueError(f"probs len {len(probs)} != n_clean {n_clean}")
    k = len(view.kept_clean_idx)
    out = np.zeros(len(view.text), dtype=np.float64)
    if k == 0:
        return out
    # segment k covers clean [kept[k], kept[k+1]) ; last runs to n_clean:
    # exactly the "positions whose last kept non-space char at or before
    # them is kept[k]" set. np.maximum.reduceat implements the max rule.
    mapped = np.maximum.reduceat(probs, view.kept_clean_idx)
    out[view.corr_pos_of_kept] = mapped
    return out


def spread_full(values: np.ndarray, text: str) -> np.ndarray:
    """Canonicalise a per-position array over `text`: every position j takes
    the value of the last NON-SPACE position at or before j (0 before the
    first non-space character). Non-space positions keep their own value.
    Rationale: a boundary after a space is the same physical boundary as
    after the preceding non-space character (segments_to_offsets snaps
    segment ends to the last non-whitespace character)."""
    values = np.asarray(values)
    n = len(text)
    if len(values) != n:
        raise ValueError(f"values len {len(values)} != text len {n}")
    if n == 0:
        return values.astype(np.float64)
    non_space = np.fromiter((not c.isspace() for c in text), dtype=bool,
                            count=n)
    pos = np.where(non_space, np.arange(n), -1)
    canon = np.maximum.accumulate(pos)
    out = np.zeros(n, dtype=np.float64)
    valid = canon >= 0
    out[valid] = values[canon[valid]]
    return out


def quantize_u8(probs: np.ndarray) -> np.ndarray:
    """uint8 storage: round(p*255), p clipped to [0, 1]."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    return np.rint(p * 255.0).astype(np.uint8)


def dequantize_u8(arr: np.ndarray) -> np.ndarray:
    return np.asarray(arr, dtype=np.float32) / 255.0


def canonical_full_u8(raw_probs: np.ndarray, text: str) -> np.ndarray:
    """Full-length uint8 target array from raw per-char probabilities:
    spread_full (space fallback) then quantize."""
    return quantize_u8(spread_full(raw_probs, text))


def boundary_offsets(probs: np.ndarray, threshold: float = THRESHOLD):
    """Sentence-end offsets from per-char probabilities, wtpsplit
    convention: probs[i] = P(boundary after char i) -> offset i+1.
    Uses strict ``>`` like SaT._split (np.where(probs > threshold))."""
    probs = np.asarray(probs)
    return (np.where(probs > threshold)[0] + 1).tolist()


def map_offsets_clean_to_corr(offsets, view: CorruptView, n_clean: int):
    """Clean-text boundary offsets -> corrupted-text offsets.

    offset i+1 (boundary after clean char i) maps to the corrupted offset
    after the last kept non-space char at or before i. Offsets before the
    first kept character are dropped (cannot happen for normalized text).
    """
    if len(view.kept_clean_idx) == 0:
        return []
    clean_idx = np.asarray(offsets, dtype=np.int64) - 1  # boundary char
    # last kept position at or before each boundary char
    k = np.searchsorted(view.kept_clean_idx, clean_idx, side="right") - 1
    out = []
    for pos, kk in zip(offsets, k):
        if kk >= 0:
            out.append(int(view.corr_pos_of_kept[kk]) + 1)
    return out


# ---------------------------------------------------------------------------
# tokenization + training blocks
# ---------------------------------------------------------------------------
def tokenize(text: str):
    """(ids list[int], starts, ends) with wtpsplit/predict_proba tokenization
    (microsplit.probes.tokenize_text: add_special_tokens=False,
    return_offsets_mapping=True, zero-length spans dropped)."""
    from . import probes

    return probes.tokenize_text(text)


def select_tokens(text: str, min_start: int | None = None,
                  max_start: int | None = None):
    """Tokenize and select tokens by span start. Returns
    (ids np.int32 [N], ends np.int64 [N], info dict)."""
    ids, starts, ends = tokenize(text)
    starts = np.asarray(starts, dtype=np.int64)
    ends = np.asarray(ends, dtype=np.int64)
    keep = np.ones(len(ids), dtype=bool)
    if min_start is not None:
        keep &= starts >= min_start
    if max_start is not None:
        keep &= starts < max_start
    idx = np.where(keep)[0]
    info = {
        "n_tokens_total": int(len(ids)),
        "n_tokens_kept": int(len(idx)),
        "min_start": None if min_start is None else int(min_start),
        "max_start": None if max_start is None else int(max_start),
    }
    return np.asarray(ids, dtype=np.int32)[idx], ends[idx], info


def blocks_from_tokens(ids: np.ndarray, ends: np.ndarray,
                       targets_u8: np.ndarray,
                       block_tokens: int = TRAIN_BLOCK_TOKENS):
    """Group selected tokens into blocks; target = targets_u8 at the last
    character of each token's span. Returns (ids [N, block], targets
    uint8 [N, block], info)."""
    if len(ids) != len(ends):
        raise ValueError("ids/ends mismatch")
    if (ends - 1 >= len(targets_u8)).any() or ((ends - 1) < 0).any():
        raise AssertionError("token span ends outside the text")
    n_blocks = len(ids) // block_tokens
    sel = np.arange(n_blocks * block_tokens).reshape(n_blocks, block_tokens)
    tgt = np.asarray(targets_u8, dtype=np.uint8)[ends[sel] - 1]
    info = {
        "n_blocks": int(n_blocks),
        "dropped_tail_tokens": int(len(ids) - n_blocks * block_tokens),
        "block_tokens": int(block_tokens),
    }
    return ids[: n_blocks * block_tokens].reshape(n_blocks, block_tokens), \
        tgt, info


def build_blocks(text: str, targets_u8: np.ndarray,
                  block_tokens: int = TRAIN_BLOCK_TOKENS,
                  min_start: int | None = None,
                  max_start: int | None = None):
    """Cut the token stream of `text` into blocks of `block_tokens` tokens.

    Only tokens whose span starts satisfy (>= min_start) and
    (< max_start) are kept, then blocks are consecutive kept tokens; a
    trailing partial block is dropped. Token target = targets_u8 at the
    last character of its span.

    Returns (ids int32 [N, block], targets uint8 [N, block], info dict).
    """
    if len(targets_u8) != len(text):
        raise ValueError("targets length must equal text length")
    ids, ends, info = select_tokens(text, min_start, max_start)
    ids_m, tgt, info_b = blocks_from_tokens(ids, ends, targets_u8,
                                           block_tokens)
    info.update(info_b)
    return ids_m, tgt, info


def view_split_position(n_clean: int) -> int:
    """Character boundary between the clean third and the corrupted
    two-thirds of one language's training text."""
    return n_clean // 3


def corr_split_position(view: CorruptView, n_clean: int) -> int | None:
    """First corrupted position belonging to a kept character at or after
    the clean/corrupted character split (None if none exists)."""
    b = view_split_position(n_clean)
    k = int(np.searchsorted(view.kept_clean_idx, b, side="left"))
    if k >= len(view.kept_clean_idx):
        return None
    return int(view.corr_pos_of_kept[k])


# ---------------------------------------------------------------------------
# student model + PyTorch inference replica of SaT.predict_proba
# ---------------------------------------------------------------------------
def load_student_torch(model_name: str = STUDENT_MODEL):
    """PyTorch sat-1l-sm via wtpsplit's registered model classes."""
    import torch  # noqa: F401
    import wtpsplit.models  # noqa: F401  (registers SubwordXLM classes)

    from transformers import AutoModelForTokenClassification

    model = AutoModelForTokenClassification.from_pretrained(
        f"segment-any-text/{model_name}")
    return model


def freeze_input_embeddings(model) -> int:
    """Freeze the input embedding matrix; returns the number of frozen
    parameters. Everything else stays trainable."""
    emb = model.roberta.embeddings.word_embeddings
    n = 0
    for p in emb.parameters():
        p.requires_grad_(False)
        n += p.numel()
    return n


def predict_proba_torch(model, text: str, stride: int = STRIDE,
                        block_size: int = BLOCK_SIZE,
                        batch_size: int = 32) -> np.ndarray:
    """Per-character boundary probabilities with the exact predict_proba
    pipeline (wtpsplit.extract + token_to_char_probs + sigmoid), running
    the model in PyTorch instead of ONNX. Used for dev-time inference
    where ONNX export is impractical (per-checkpoint evaluation)."""
    import torch
    from scipy.special import expit
    from wtpsplit.extract import PyTorchWrapper, extract
    from wtpsplit.utils import token_to_char_probs

    was_training = model.training
    model.eval()
    tokenizer = None
    if getattr(predict_proba_torch, "_tokenizer", None) is None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            "facebookAI/xlm-roberta-base", verbose=False)
        predict_proba_torch._tokenizer = tokenizer
    tokenizer = predict_proba_torch._tokenizer
    special = [tokenizer.cls_token, tokenizer.sep_token,
               tokenizer.pad_token]
    wrapper = PyTorchWrapper(model)
    with torch.inference_mode():
        all_logits, offset_mapping, _, enc = extract(
            [text], wrapper, stride=stride, max_block_size=block_size,
            batch_size=batch_size, tokenizer=tokenizer)
    char_probs = token_to_char_probs(text, enc["input_ids"][0],
                                     all_logits[0], special,
                                     offset_mapping[0])
    probs = expit(char_probs[:, 0].astype(np.float64))
    if was_training:
        model.train()
    return probs


# ---------------------------------------------------------------------------
# dev-set scoring (web text, teacher pseudo-gold; checkpoint selection)
# ---------------------------------------------------------------------------
def unit_ranges(n: int, unit_chars: int = UNIT_CHARS):
    """[start, end) ranges partitioning [0, n) for metrics2."""
    return [[s, min(s + unit_chars, n)] for s in range(0, n, unit_chars)]


def counts_for_offsets(pred_offsets, gold_offsets, n_chars: int,
                       unit_chars: int = UNIT_CHARS):
    """nonpara counts (tp, fp, fn) for two offset sets on a text of
    n_chars chars, units = fixed char ranges (no paragraph boundaries in
    flat web text, so NONPARA == STANDARD here; para = empty)."""
    from . import metrics2

    units = unit_ranges(n_chars, unit_chars)
    if not units:  # empty text: no counts
        return (np.zeros(0, dtype=np.int64),) * 3
    pred = {p for p in pred_offsets if 0 < p <= n_chars}
    gold = {g for g in gold_offsets if 0 < g <= n_chars}
    return metrics2.counts_per_unit(pred, gold, set(), units,
                                    mode=metrics2.NONPARA)


def dev_f1(model, dev, chars: int = DEV_EVAL_CHARS,
           threshold: float = THRESHOLD) -> dict:
    """Mean of clean-view and noisy-view dev F1 for one language.

    ``dev`` = dict with keys: clean_text, corr_text, gold_clean (offsets in
    clean coords), gold_corr (offsets in corrupted coords). Gold = teacher
    (sat-3l-sm) probabilities on the CLEAN dev text thresholded at 0.25,
    mapped to the corrupted view; the same gold is used for both arms, so
    A1 and A2 are selected by the same criterion.
    """
    from .metrics2 import f1_from_counts

    res = {}
    for view in ("clean", "noisy"):
        text = dev["clean_text" if view == "clean" else "corr_text"]
        gold = dev["gold_clean" if view == "clean" else "gold_corr"]
        sub = text[:chars]
        n = len(sub)
        probs = predict_proba_torch(model, sub)
        pred = boundary_offsets(probs, threshold)
        tp, fp, fn = counts_for_offsets(pred, gold, n)
        res[view] = f1_from_counts(tp, fp, fn)
        res[view + "_chars"] = n
    res["mean"] = 0.5 * (res["clean"] + res["noisy"])
    return res


# ---------------------------------------------------------------------------
# final evaluation helpers (v219 test sets)
# ---------------------------------------------------------------------------
def load_case(data_root, treebank: str, variant: str, cut: int | None):
    """(text, gold, para, units) for a v219 test set, exactly like the
    speed study (probes.load_set with the bench_text cut)."""
    from . import probes

    return probes.load_set(data_root, treebank, "test", variant, cut=cut)


def eval_counts_from_segments(text: str, segments, gold: set, para: set,
                              units) -> dict:
    """Nonpara + standard per-unit counts for segmenter output, the
    sat_accuracy.py protocol: pred = segments_to_offsets | para."""
    from . import metrics2, ud_text

    pred = ud_text.segments_to_offsets(text, segments) | set(para)
    out = {}
    for mode, m in (("standard", metrics2.STANDARD),
                    ("nonpara", metrics2.NONPARA)):
        tp, fp, fn = metrics2.counts_per_unit(pred, gold, para, units,
                                              mode=m)
        out[mode] = (tp, fp, fn)
    return out


def oracle_threshold_f1(text: str, probs: np.ndarray, gold: set, para: set,
                        units, grid=None) -> dict:
    """Diagnostic: best nonpara F1 over a threshold grid, using the pilot's
    verified predict_proba -> indices_to_sentences -> newline-split path
    (== sat.split output at a given threshold)."""
    from . import metrics2, ud_text
    from wtpsplit.utils import indices_to_sentences

    if grid is None:
        grid = [round(0.01 * k, 2) for k in range(1, 100)]
    best = {"f1": -1.0, "threshold": None}
    trace = []
    for thr in grid:
        idx = np.where(np.asarray(probs) > thr)[0]
        sents = indices_to_sentences(text, idx)
        new_sents = []
        for i, s in enumerate(sents):
            if i < len(sents) - 1 and s.endswith("\n"):
                s = s[:-1]
            new_sents.extend(s.split("\n"))
        pred = ud_text.segments_to_offsets(text, new_sents) | set(para)
        tp, fp, fn = metrics2.counts_per_unit(pred, gold, para, units,
                                              mode=metrics2.NONPARA)
        f1 = metrics2.f1_from_counts(tp, fp, fn)
        trace.append({"threshold": thr, "f1": f1})
        if f1 > best["f1"]:
            best = {"f1": f1, "threshold": thr}
    return {"oracle_f1": best["f1"], "oracle_threshold": best["threshold"],
            "grid": trace}


# ---------------------------------------------------------------------------
# statistics: macro bootstrap + macro paired difference
# ---------------------------------------------------------------------------
def macro_paired_bootstrap(sets_counts_a, sets_counts_b, n: int = BOOTSTRAP_N,
                           seed: int = 0) -> dict:
    """Paired macro difference a-b over sets: units are resampled
    independently per set, but the SAME resample indexes are used for a and
    b within a set (so per-set differences remove unit difficulty, like
    metrics2.paired_bootstrap). The macro delta is the mean of per-set
    deltas; its CI comes from the resample-wise mean of per-set deltas."""
    from . import metrics2

    if len(sets_counts_a) != len(sets_counts_b):
        raise ValueError("set mismatch")
    per_set_point = []
    n_sets = len(sets_counts_a)
    for (ta, fa, na), (tb, fb, nb) in zip(sets_counts_a, sets_counts_b):
        if not (len(ta) == len(tb)):
            raise ValueError("unit mismatch")
        per_set_point.append(metrics2.f1_from_counts(ta, fa, na)
                             - metrics2.f1_from_counts(tb, fb, nb))
    point = float(np.mean(per_set_point)) if per_set_point else 0.0
    rng = np.random.default_rng(seed)
    prepared = []
    for (ta, fa, na), (tb, fb, nb) in zip(sets_counts_a, sets_counts_b):
        prepared.append((
            np.asarray(ta, dtype=np.int64), np.asarray(fa, dtype=np.int64),
            np.asarray(na, dtype=np.int64),
            np.asarray(tb, dtype=np.int64), np.asarray(fb, dtype=np.int64),
            np.asarray(nb, dtype=np.int64)))
    delta = np.empty(n, dtype=np.float64)
    done = 0
    while done < n:
        k = min(512, n - done)
        vals = np.empty((k, n_sets), dtype=np.float64)
        for s, (ta, fa, na, tb, fb, nb) in enumerate(prepared):
            n_units = ta.size
            if n_units == 1:
                fa_ = metrics2.f1_from_counts(ta, fa, na)
                fb_ = metrics2.f1_from_counts(tb, fb, nb)
                vals[:, s] = fa_ - fb_
                continue
            idx = rng.integers(0, n_units, size=(k, n_units))
            va = metrics2._f1_sample(ta[idx].sum(axis=1),
                                     fa[idx].sum(axis=1),
                                     na[idx].sum(axis=1))
            vb = metrics2._f1_sample(tb[idx].sum(axis=1),
                                     fb[idx].sum(axis=1),
                                     nb[idx].sum(axis=1))
            vals[:, s] = va - vb
        delta[done:done + k] = vals.mean(axis=1)
        done += k
    lo, hi = np.percentile(delta, [2.5, 97.5])
    return {"delta": point, "ci_low": float(lo), "ci_high": float(hi),
            "frac_resamples_le_0": float(np.mean(delta <= 0.0)),
            "per_set_delta": per_set_point,
            "n_resamples": n, "seed": seed}


# ---------------------------------------------------------------------------
# decontamination inputs (v219 dev/test sentences per language)
# ---------------------------------------------------------------------------
def v219_sentences(data_root, lang: str, min_chars: int = 30):
    """All dev+test sentences of every v219 treebank of `lang` with length
    >= min_chars. Returns (list of sentences, list of (treebank, split))."""
    root = Path(data_root)
    name = LANG_NAMES[lang]
    sents = []
    sources = []
    for tb in sorted(p.name for p in root.iterdir()
                    if p.name.startswith(name + "-")):
        for split in ("dev", "test"):
            f = root / tb / split / "clean" / "sentences.json"
            if not f.exists():
                continue
            part = json.loads(f.read_text(encoding="utf-8"))
            sents.extend(s for s in part if len(s) >= min_chars)
            sources.append((tb, split, len(part)))
    return sents, sources


def build_decontam_prefixes(sentences):
    """{prefix -> [sentence, ...]} with prefix = first 30 characters.
    Any UD sentence appearing as an exact substring of a document must
    start with one of these prefixes at that position (all sentences
    considered have >= 30 chars)."""
    m: dict[str, list[str]] = {}
    for s in sentences:
        m.setdefault(s[:30], []).append(s)
    return m


def document_contaminated(doc: str, prefixes: dict) -> bool:
    """True if any UD sentence (>= 30 chars) occurs as an exact substring
    of `doc`. Conservative reading of the task rule: 'a document containing
    a sentence that exactly matches' = exact substring containment, so
    embedded occurrences are also caught."""
    n = len(doc)
    if n < 30:
        return False
    get = prefixes.get
    for i in range(n - 29):
        lst = get(doc[i:i + 30])
        if lst is not None and any(s in doc for s in lst):
            return True
    return False


# ---------------------------------------------------------------------------
# corpus assembly (after the fetch script wrote raw JSONL)
# ---------------------------------------------------------------------------
def assemble_language(raw_jsonl: Path, train_chars: int, dev_chars: int):
    """Join normalized documents into train/dev text streams.

    Documents are joined with a single space (the same convention as the
    v219 flat layout and as sentences within an eval paragraph). The first
    documents fill train until >= train_chars (the crossing document is
    included), the next ones fill dev until >= dev_chars.

    Returns (train_text, dev_text, meta dict).
    """
    metas = []
    with open(raw_jsonl, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            metas.append(rec)
    train_docs, dev_docs = [], []
    n_tr = n_dev = 0
    for rec in metas:
        doc = rec["text"]
        if n_tr < train_chars:
            train_docs.append(rec)
            n_tr += len(doc) + 1
        elif n_dev < dev_chars:
            dev_docs.append(rec)
            n_dev += len(doc) + 1
        else:
            break
    if n_dev < dev_chars:
        raise RuntimeError(
            f"not enough clean characters: train {n_tr}, dev {n_dev} "
            f"(wanted {train_chars}/{dev_chars})")
    train = " ".join(r["text"] for r in train_docs)
    dev = " ".join(r["text"] for r in dev_docs)
    meta = {
        "train_chars": len(train), "dev_chars": len(dev),
        "train_docs": len(train_docs), "dev_docs": len(dev_docs),
        "train_doc_ids": [m["id"] for m in train_docs],
        "dev_doc_ids": [m["id"] for m in dev_docs],
    }
    return train, dev, meta
