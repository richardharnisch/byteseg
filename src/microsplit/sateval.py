"""Model-agnostic scorer for the SaT (Segment any Text) evaluation protocol.

Ports the authors' exact metric path from wtpsplit 2.2.2 (GitHub
segment-any-text/wtpsplit, commit 3ef928c8, MIT license), so that ANY
segmenter -- given as a function ``text -> list[str]`` (sentences) or
``text -> list[int]`` (end character offsets) -- can be scored exactly like
the SaT paper (arXiv 2406.16678) and checked against the authors' released
per-language results (``wtpsplit/evaluation/evaluation_results/``).

Ported, verbatim in semantics (file:line references to the installed copy of
wtpsplit 2.2.2, which is byte-equivalent to GitHub commit 3ef928c):

- ``preprocess_sentence``        (evaluation/__init__.py:16-20)
- ``get_labels``                 (evaluation/__init__.py:23-40)
- ``evaluate_sentences``          (evaluation/__init__.py:43-87), incl. the
                                  ``exclude_every_k`` LLM-comparability mask
- ``SEPARATORS``                  (utils/__init__.py:62-66; languages with
                                  ``no_whitespace`` in language_info.csv: ja,
                                  km, my, zh -> "", everything else -> " ")
- ``indices_to_sentences``        (utils/__init__.py:369-397)
- ``reconstruct_sentences``       (utils/__init__.py:403-...) repair for tools
                                  that alter whitespace
- ``generate_k_mers``             (evaluation/intrinsic_pairwise.py:111-150),
                                  the short-sequence (sentence pair) protocol

Protocol conventions established from the released result JSONs and the paper
(see research_notes/.../sat_eval_suite_and_recipe.md):

- Main clean/corrupted tables: per (dataset, language) cell, join ALL test
  sentences with the language separator into ONE text, segment it, score with
  ``evaluate_sentences(..., exclude_every_k=10)`` (every 10th true boundary and
  always the final label are excluded -- LLM comparability; lyrics/short
  datasets use ``exclude_every_k=0``).
- Per-language score = mean over the datasets available for the language
  (ud, opus100, ersatz); macro = mean over the 81 languages with train+test
  data (85 languages minus the NLLB-fallback set ceb, jv, mn, yo; verified
  against wtpsplit/evaluation/stat_tests/main-table-p-values/main_table_mean/,
  which has exactly 81 ``*_f.tex`` files).
- The macro of the released JSONs reproduces the paper: sat-3l-sm 91.6, sat-3l
  84.9 (Table 2, 3-layer models, "u" scores).
- Fixed per-model thresholds (wtpsplit/__init__.py:1218-1231): 0.25 for "-sm",
  0.025 with limited lookahead, 0.01 for "no-limited-lookahead", 0.5 LoRA.
- Short-sequence tables: non-overlapping sentence pairs (k=2) with
  ``sample_pct=0.5``, seed 42; reported metric is the proportion of perfectly
  segmented pairs (``correct_pairwise`` averaged).

The binary F1 here is a hand implementation of
``sklearn.metrics.f1_score(labels, predictions, zero_division=0)`` (binary,
pos_label=1); tests/test_sateval.py checks exact equality against sklearn on
random cases so the scorer has no sklearn dependency but identical output.
"""

from __future__ import annotations

import random
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Callable, List, Sequence, Union

import numpy as np

__all__ = [
    "MAIN_TABLE_DATASETS",
    "MACRO81_EXCLUDED",
    "SEPARATORS",
    "preprocess_sentence",
    "get_labels",
    "evaluate_sentences",
    "score_dataset",
    "score_documents",
    "generate_k_mers",
    "score_pairs",
    "macro_average",
    "per_language_score",
    "compare_with_released",
    "SegmenterAdapter",
]

# ---------------------------------------------------------------------------
# Languages and separators (language_info.csv, wtpsplit 2.2.2)
# ---------------------------------------------------------------------------

# 85 SaT languages (README "Supported Languages" == language_info.csv index):
LANGS_85 = [
    "af", "am", "ar", "az", "be", "bg", "bn", "ca", "ceb", "cs", "cy", "da", "de", "el",
    "en", "eo", "es", "et", "eu", "fa", "fi", "fr", "fy", "ga", "gd", "gl", "gu", "ha",
    "he", "hi", "hu", "hy", "id", "ig", "is", "it", "ja", "jv", "ka", "kk", "km", "kn",
    "ko", "ku", "ky", "la", "lt", "lv", "mg", "mk", "ml", "mn", "mr", "ms", "mt", "my",
    "ne", "nl", "no", "pa", "pl", "ps", "pt", "ro", "ru", "si", "sk", "sl", "sq", "sr",
    "sv", "ta", "te", "tg", "th", "tr", "uk", "ur", "uz", "vi", "xh", "yi", "yo", "zh",
    "zu",
]

# The 81 languages of the paper's macro averages: 85 minus the languages whose
# supervised data comes from the NLLB fallback only (paper footnote 6: "languages
# with datasets with both train and test sets"; verified: these 4 are exactly the
# ones missing from stat_tests/main-table-p-values/main_table_mean/*_f.tex).
MACRO81_EXCLUDED = ["ceb", "jv", "mn", "yo"]

# Datasets of the main clean/corrupted table (paper Table 2, Tables 27-32).
MAIN_TABLE_DATASETS = ["ud", "opus100", "ersatz"]

# Constants.SEPARATORS (utils/__init__.py:62-66): no-whitespace languages get "".
_NO_WHITESPACE = {"ja", "km", "my", "zh"}


def separator_for(lang_code: str) -> str:
    return "" if lang_code in _NO_WHITESPACE else " "


SEPARATORS = separator_for  # alias matching the authors' naming


# ---------------------------------------------------------------------------
# Metric path (evaluation/__init__.py)
# ---------------------------------------------------------------------------


def preprocess_sentence(sentence: str) -> str:
    """Verbatim port of wtpsplit.evaluation.preprocess_sentence.

    (wtpsplit authors, MIT.) Right-to-left-mark removal, NFKC normalisation,
    lstrip("-"), strip, whitespace collapsing.
    """
    sentence = sentence.replace(chr(8207), "")
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", sentence.lstrip("-").strip()))


def get_labels(lang_code: str, sentences: Sequence[str], after_space: bool = True) -> np.ndarray:
    """Verbatim port of wtpsplit.evaluation.get_labels.

    The positive label sits at the first character of each next sentence
    (separator charged to the preceding sentence); the final label is at the
    virtual position ``len(text)`` (labels array has one extra slot).
    """
    separator = separator_for(lang_code)
    text = separator.join(sentences)

    true_end_indices = np.cumsum(np.array([len(s) for s in sentences])) + np.arange(
        1, len(sentences) + 1
    ) * len(separator)

    if not after_space:
        true_end_indices -= len(separator) + 1
    else:
        # no space after last
        true_end_indices[-1] -= len(separator)

    labels = np.zeros(len(text) + 1)
    labels[true_end_indices] = 1

    return labels


def _binary_prf(labels: np.ndarray, predictions: np.ndarray) -> dict:
    """sklearn.metrics f1/precision/recall_score(..., zero_division=0), binary, pos_label=1."""
    tp = int(np.sum((labels == 1) & (predictions == 1)))
    fp = int(np.sum((labels == 0) & (predictions == 1)))
    fn = int(np.sum((labels == 1) & (predictions == 0)))
    out = {}
    for name, num, den in (
        ("f1", 2 * tp, 2 * tp + fp + fn),
        ("precision", tp, tp + fp),
        ("recall", tp, tp + fn),
    ):
        out[name] = num / den if den > 0 else 0.0  # zero_division=0
    return out


def evaluate_sentences(
    lang_code: str,
    sentences: Sequence[str],
    predicted_sentences: Sequence[str],
    return_indices: bool = False,
    exclude_every_k: int = 0,
):
    """Verbatim port of wtpsplit.evaluation.evaluate_sentences.

    ``predicted_sentences`` must be an exact character-preserving
    re-segmentation of ``separator.join(sentences)`` (assertion as in the
    original). With ``exclude_every_k=k>0``, every k-th true-boundary label
    and always the final label are masked out before scoring (LLM
    comparability; the released main tables use k=10, lyrics/short datasets 0).
    """
    separator = separator_for(lang_code)

    text = separator.join(sentences)

    assert len(text) == len("".join(predicted_sentences)), (
        "predictions must be an exact character-preserving re-segmentation of the joined text; "
        "repair the segmenter output with reconstruct_sentences first (see SegmenterAdapter)"
    )

    labels = get_labels(lang_code, sentences)

    predicted_end_indices = np.cumsum(np.array([len(s) for s in predicted_sentences]))
    predictions = np.zeros_like(labels)
    predictions[predicted_end_indices] = 1

    assert len(labels) == len(predictions)

    # we exclude labels for metrics calculation to enable a fair comparison with LLMs.
    if exclude_every_k > 0:
        true_end_indices = np.where(labels == 1)[0]
        # every k-th from those where labels are 1
        indices_to_remove = true_end_indices[exclude_every_k - 1 :: exclude_every_k]

        # mask for indices to keep
        mask = np.ones_like(labels, dtype=bool)
        mask[indices_to_remove] = False
        mask[-1] = False  # last is always excluded

        # remove indices
        labels = labels[mask]
        predictions = predictions[mask]

        assert len(labels) == len(predictions)

    scores = _binary_prf(labels, predictions)
    info = {
        "recall": scores["recall"],
        "precision": scores["precision"],
        # pairwise: ignore end-of-text label
        # only correct if we correctly predict the single newline in between the sentence pair
        # --> no false positives, no false negatives allowed!
        "correct_pairwise": bool(np.all(labels[:-1] == predictions[:-1])),
        "true_indices": np.where(labels)[0].tolist() if return_indices else None,
        "predicted_indices": np.where(predictions)[0].tolist() if return_indices else None,
        "length": len(labels),
    }
    return scores["f1"], info


# ---------------------------------------------------------------------------
# Prediction repair (utils/__init__.py)
# ---------------------------------------------------------------------------


def indices_to_sentences(text: str, indices, strip_whitespace: bool = False) -> List[str]:
    """Verbatim port of wtpsplit.utils.indices_to_sentences (utils/__init__.py:369-397)."""
    sentences = []

    offset = 0
    idx = 0
    for idx in indices:
        idx = idx + 1
        while idx < len(text) and text[idx].isspace():
            idx += 1

        sentence = text[offset:idx]
        if strip_whitespace:
            sentence = sentence.strip()

        if len(sentence) > 0:
            sentences.append(sentence)

        offset = idx

    if idx != len(text):
        last_sentence = text[idx:]
        if strip_whitespace:
            last_sentence = last_sentence.strip()

        if len(last_sentence) > 0:
            sentences.append(last_sentence)

    return sentences


def reconstruct_sentences(text: str, partial_sentences: Sequence[str]) -> List[str]:
    """Verbatim port of wtpsplit.utils.reconstruct_sentences (utils/__init__.py:403-...).

    Repairs segmenter outputs that dropped or altered whitespace so that
    ''.join(output) == text.
    """
    partial_sentences = [x.strip() for x in partial_sentences]

    fixed_sentences = []
    i = 0
    for x in partial_sentences:
        try:
            idx = i + text[i:].index(x[:-1])
        except ValueError:
            reduced = x[:-2]

            while len(reduced) > 0 and not reduced.isspace():
                idx = i + text[i:].find(reduced)

                if idx == -1:
                    reduced = reduced[:-1]
                else:
                    break

            if idx == -1:
                raise ValueError("irrecoverable error in reconstruction")

        if idx > i:
            fixed_sentences.append(text[i:idx])
            i = idx

    if i != len(text):
        fixed_sentences.append(text[i:])

    return fixed_sentences


# ---------------------------------------------------------------------------
# Adapter: score any segmenter
# ---------------------------------------------------------------------------

Segmenter = Callable[[str], Union[List[str], List[int], np.ndarray]]


@dataclass
class SegmenterAdapter:
    """Wraps any ``text -> sentences`` or ``text -> end offsets`` callable.

    The authors' metric requires an exact character-preserving re-segmentation.
    If the wrapped segmenter drops whitespace (e.g. a tokenizer-based tool),
    its output is repaired with ``reconstruct_sentences``, exactly as the
    authors do for their built-in baselines
    (wtpsplit/evaluation/__init__.py:337, 344 and intrinsic_baselines.py:75-101).
    """

    segmenter: Segmenter
    name: str = "segmenter"
    repair: bool = True
    failures: list = field(default_factory=list)

    def sentences(self, lang_code: str, text: str) -> List[str]:
        out = self.segmenter(text)
        if len(out) == 0:
            return [text]
        if isinstance(out[0], (int, np.integer)):
            out = indices_to_sentences(text, list(out))
        if not isinstance(out[0], str):
            raise TypeError(f"segmenter must return strings or int offsets, got {type(out[0])}")
        if "".join(out) == text:
            return out
        if not self.repair:
            self.failures.append((lang_code, len(text)))
            return [text]
        return reconstruct_sentences(text, out)


def score_dataset(
    lang_code: str,
    sentences: Sequence[str],
    segmenter: Union[Segmenter, SegmenterAdapter],
    exclude_every_k: int = 10,
    return_indices: bool = False,
) -> dict:
    """Score one (dataset, language) cell of the main tables.

    Joins all test sentences with the language separator into a single text
    (as the authors' drivers do), segments it with ``segmenter`` and scores
    with ``evaluate_sentences``.
    """
    adapter = segmenter if isinstance(segmenter, SegmenterAdapter) else SegmenterAdapter(segmenter)
    text = separator_for(lang_code).join(sentences)
    predicted = adapter.sentences(lang_code, text)
    f1, info = evaluate_sentences(
        lang_code, sentences, predicted, return_indices=return_indices, exclude_every_k=exclude_every_k
    )
    info["f1"] = f1
    info["n_sentences"] = len(sentences)
    info["n_chars"] = len(text)
    return info


def score_documents(
    lang_code: str,
    documents: Sequence[Sequence[str]],
    segmenter: Union[Segmenter, SegmenterAdapter],
    exclude_every_k: int = 0,
) -> dict:
    """Score document-shaped data (each element a list of sentences, e.g. tweets).

    Mirrors the list-of-lists branch of intrinsic_baselines.py:89-133: each
    document is scored separately and the per-document metrics are averaged.
    """
    adapter = segmenter if isinstance(segmenter, SegmenterAdapter) else SegmenterAdapter(segmenter)
    metrics = []
    for sentences in documents:
        text = separator_for(lang_code).join(sentences)
        predicted = adapter.sentences(lang_code, text)
        f1, info = evaluate_sentences(
            lang_code, sentences, predicted, exclude_every_k=exclude_every_k
        )
        info["f1"] = f1
        metrics.append(info)
    if not metrics:
        return {"f1": None, "acc": None, "n_documents": 0}
    avg = {}
    numeric_keys = ("f1", "recall", "precision", "length")
    for key in numeric_keys:
        vals = [m[key] for m in metrics if m.get(key) is not None]
        if vals:
            avg[key] = float(np.mean(vals))
    # proportion of perfectly segmented documents (correct_pairwise)
    accs = [int(m["correct_pairwise"]) for m in metrics if m.get("correct_pairwise") is not None]
    if accs:
        avg["acc"] = float(np.mean(accs))
    avg["n_documents"] = len(metrics)
    return avg


# ---------------------------------------------------------------------------
# Short sequences (sentence pairs), evaluation/intrinsic_pairwise.py protocol
# ---------------------------------------------------------------------------


def generate_k_mers(
    sentences: Sequence[str],
    k: int,
    sample_pct: float = 1,
    max_n_samples: int = np.inf,
    min_k_mer_length: int = 0,
) -> List[tuple]:
    """Verbatim port of intrinsic_pairwise.generate_k_mers (lines 111-150).

    Non-overlapping k-mers (consecutive sentence groups); sampling with
    ``random.seed(42)`` as in the original. The authors' short-sequence runs use
    k=2 and sample_pct=0.5.
    """
    random.seed(42)
    n_k_mers = len(sentences) // k
    sample_size = min(round(n_k_mers * sample_pct), max_n_samples)

    # sample if needed
    if sample_size < n_k_mers:
        sampled_indices = set(random.sample(range(n_k_mers), sample_size))
        all_k_mers = [
            tuple(sentences[i * k + j] for j in range(k))
            for i in sampled_indices
            if sum(len(sentences[i * k + j]) for j in range(k)) > min_k_mer_length
        ]
    else:
        # all
        all_k_mers = [
            tuple(sentences[i + j] for j in range(k))
            for i in range(0, len(sentences) - k + 1, k)
            if sum(len(sentences[i + j]) for j in range(k)) > min_k_mer_length
        ]

    return all_k_mers


def score_pairs(
    lang_code: str,
    sentences: Sequence[str],
    segmenter: Union[Segmenter, SegmenterAdapter],
    k: int = 2,
    sample_pct: float = 0.5,
    exclude_every_k: int = 0,
) -> dict:
    """Score the short-sequence (sentence pair) protocol for one dataset.

    Per the released short/*.json structure: ``u`` = mean pair F1 at the fixed
    threshold, ``u_acc`` = proportion of perfectly segmented pairs
    (``correct_pairwise``); the paper's Table 4 reports ``u_acc`` for tweets,
    Speeches (TED-2020 pairs, corrupted) and Ersatz pairs.
    """
    adapter = segmenter if isinstance(segmenter, SegmenterAdapter) else SegmenterAdapter(segmenter)
    pairs = generate_k_mers(sentences, k=k, sample_pct=sample_pct)
    f1s, accs = [], []
    for pair in pairs:
        text = separator_for(lang_code).join(pair)
        predicted = adapter.sentences(lang_code, text)
        f1, info = evaluate_sentences(
            lang_code, list(pair), predicted, exclude_every_k=exclude_every_k
        )
        f1s.append(f1)
        accs.append(int(info["correct_pairwise"]))
    if not f1s:
        return {"u": None, "u_acc": None, "n_pairs": 0}
    return {"u": float(np.mean(f1s)), "u_acc": float(np.mean(accs)), "n_pairs": len(f1s)}


# ---------------------------------------------------------------------------
# Aggregation (paper Table 2 / Tables 27-32)
# ---------------------------------------------------------------------------


def per_language_score(
    lang: str,
    results_by_dataset: dict,
    datasets: Sequence[str] = MAIN_TABLE_DATASETS,
    key: str = "f1",
) -> float:
    """Mean F1 over the datasets available for one language (main tables).

    ``key`` selects the score field: "f1" for our scorer's cells,
    "u" for the authors' released evaluation_results JSONs.
    """
    vals = []
    for ds in datasets:
        cell = results_by_dataset.get(ds)
        if cell is None:
            continue
        value = cell.get(key, cell.get("f1") if key == "u" else None)
        if value is not None:
            vals.append(value)
    if not vals:
        raise ValueError(f"no main-table dataset results for {lang}")
    return float(np.mean(vals))


def macro_average(per_lang: dict, langs: Sequence[str] = None) -> float:
    """Macro F1 over languages (default: the 81 train+test languages)."""
    if langs is None:
        langs = [l for l in LANGS_85 if l not in MACRO81_EXCLUDED]
    vals = [per_lang[l] for l in langs if l in per_lang]
    return float(np.mean(vals))


def compare_with_released(
    results: dict,
    released: dict,
    datasets: Sequence[str] = None,
    metric: str = "u",
) -> dict:
    """Delta of our per-(lang, dataset) scores against the authors' released JSON.

    ``results``: {lang: {dataset: {"f1": ...}}} (ours);
    ``released``: {lang: {dataset: {"u": ...}}} (authors' evaluation_results JSON).
    Returns {lang: {dataset: {"ours": x, "released": y, "delta": x - y}}} and a
    summary with the macro deltas over the main-table datasets.
    """
    diffs = {}
    abs_main, abs_all = [], []
    for lang, dsets in results.items():
        diffs[lang] = {}
        for ds, cell in dsets.items():
            if cell is None:
                continue
            ours = cell.get("f1", cell.get("u"))
            theirs = released.get(lang, {}).get(ds, {}).get(metric)
            if theirs is None or ours is None:
                continue
            diffs[lang][ds] = {"ours": ours, "released": theirs, "delta": ours - theirs}
            abs_all.append(abs(ours - theirs))
            if datasets is None or ds in datasets:
                abs_main.append(abs(ours - theirs))
    summary = {
        "n_cells": len(abs_all),
        "max_abs_delta": max(abs_all) if abs_all else None,
        "mean_abs_delta": float(np.mean(abs_all)) if abs_all else None,
        "n_main_cells": len(abs_main),
        "max_abs_delta_main": max(abs_main) if abs_main else None,
        "mean_abs_delta_main": float(np.mean(abs_main)) if abs_main else None,
    }
    return {"cells": diffs, "summary": summary}
