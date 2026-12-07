"""Hand-computed tests for microsplit.sateval (SaT-protocol scorer).

The tests pin the ported wtpsplit 2.2.2 semantics:
- get_labels label positions (with " " and "" separators),
- evaluate_sentences F1 / exclude_every_k masking / correct_pairwise,
- hand F1 == sklearn f1_score(zero_division=0),
- equivalence with the installed wtpsplit's own functions (skipped if the
  package or its imports are unavailable),
- generate_k_mers (short-sequence protocol) determinism and reference
  behaviour,
- adapter repair via reconstruct_sentences.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from microsplit import sateval  # noqa: E402


# ------------------------------------------------------------------ get_labels
def test_get_labels_space_separator_hand_case():
    # sentences "A." (2 chars) and "B." (2 chars) joined by " ": "A. B." (5 chars)
    # cumsum = [2, 4] + arange(1,3)*1 = [3, 6]; last -= 1 -> [3, 5]
    # labels array has len(text)+1 = 6 slots; positives at 3 (first char of "B.")
    # and 5 (the virtual end-of-text slot).
    labels = sateval.get_labels("en", ["A.", "B."])
    assert labels.tolist() == [0, 0, 0, 1, 0, 1]

def test_get_labels_no_separator_hand_case():
    # separator "" (ja): text "A.B." (4 chars), cumsum [2,4] + 0 = [2,4];
    # after_space: last -= 0; labels len 5; positives at 2 and 4.
    labels = sateval.get_labels("ja", ["A.", "B."])
    assert labels.tolist() == [0, 0, 1, 0, 1]

def test_get_labels_single_sentence():
    # one sentence "Hello." -> text len 6, cumsum [6] + [1] -> [7]; -= 1 -> 6.
    labels = sateval.get_labels("en", ["Hello."])
    assert labels.tolist() == [0, 0, 0, 0, 0, 0, 1]

def test_get_labels_after_space_false():
    # after_space=False: [3, 6] -= len(sep)+1 = 2 -> [1, 4] for the 2-sentence case.
    labels = sateval.get_labels("en", ["A.", "B."], after_space=False)
    assert labels.tolist() == [0, 1, 0, 0, 1, 0]


# --------------------------------------------------------- evaluate_sentences
def test_evaluate_sentences_perfect_prediction():
    # predicted sentences must be an exact partition of "A. B." (separator
    # charged to the first sentence, as the authors' convention does).
    f1, info = sateval.evaluate_sentences("en", ["A.", "B."], ["A. ", "B."])
    assert f1 == 1.0
    assert info["correct_pairwise"] is True
    assert info["length"] == 6

def test_evaluate_sentences_hand_computed_f1():
    # 3 gold sentences, predicted merges the first two and splits the last:
    # gold labels at [3, 4, 8] (text "A. B. C." -> cumsum [2,4,6]+[1,2,3] = [3,5,8],
    # last -= 1 -> [3, 5, 7]... recompute below instead of trusting the head).
    gold = ["A.", "B.", "C."]
    text = " ".join(gold)  # "A. B. C." = 8 chars
    # len(s) = [2,2,2]; cumsum = [2,4,6]; arange(1,4) = [1,2,3] -> [3,6,9]?? no:
    # arange * len(sep) = [1,2,3] since len(" ")=1 -> [3,6,9]?? cumsum+[1,2,3] = [3,6,9]
    # wait: cumsum([2,4,6]) + [1,2,3] = [3,6,9]; last -= 1 -> [3,6,8]
    labels = sateval.get_labels("en", gold)
    assert text == "A. B. C." and len(text) == 8
    assert np.where(labels == 1)[0].tolist() == [3, 6, 8]
    # predicted: merge the first two sentences, split the last in two:
    # text "A. B. C." partitioned as ["A. B.", " ", "C."] -> boundaries at 5, 6, 8
    pred = ["A. B.", " ", "C."]
    f1, info = sateval.evaluate_sentences("en", gold, pred)
    # predictions at cumsum([5, 6, 8]) = [5, 6, 8]; true at [3, 6, 8]
    # tp = 2 (6, 8), fp = 1 (5), fn = 1 (3) -> f1 = 2*2/(2*2+1+1) = 4/6
    assert f1 == pytest.approx(4 / 6)
    assert info["recall"] == pytest.approx(2 / 3)
    assert info["precision"] == pytest.approx(2 / 3)

def _perfect_partition(sentences, sep=" "):
    """Exact re-segmentation of sep.join(sentences) with the separator charged
    to the preceding sentence (the authors' convention)."""
    out = [s + sep for s in sentences[:-1]]
    out.append(sentences[-1])
    return out


def test_exclude_every_k_masking_hand_case():
    # 10 sentences "S0." ... "S9." each 3 chars, joined with " ":
    # text len = 3*10 + 9 = 39, labels len 40, positives at cumsum+[1..10]
    # = 3i + i = 4i for i=1..10 -> [4,8,...,40]; last -= 1 -> 39.
    gold = [f"S{i}." for i in range(10)]
    labels = sateval.get_labels("en", gold)
    assert np.where(labels == 1)[0].tolist() == [4, 8, 12, 16, 20, 24, 28, 32, 36, 39]
    # exclude_every_k=10 removes the 10th true boundary (index 39) and always
    # the final position (39); both refer to the same slot here.
    f1, info = sateval.evaluate_sentences(
        "en", gold, _perfect_partition(gold), exclude_every_k=10
    )
    # Remaining labels: 9 positives; predictions identical -> f1 1.
    assert info["length"] == 40 - 1
    assert f1 == 1.0

def test_exclude_every_k_removes_every_kth():
    # 20 boundaries, k=10 -> removes the 10th and 20th boundary slots; the 20th
    # boundary (index 79) IS the array's final slot, so mask[-1] hits the same
    # slot: net removed = 2 distinct slots.
    gold = [f"S{i}." for i in range(20)]
    labels = sateval.get_labels("en", gold)
    pos = np.where(labels == 1)[0]
    f1, info = sateval.evaluate_sentences("en", gold, _perfect_partition(gold), exclude_every_k=10)
    assert info["length"] == len(labels) - 2
    assert f1 == 1.0

def test_evaluate_sentences_asserts_on_corrupted_text():
    with pytest.raises(AssertionError):
        sateval.evaluate_sentences("en", ["A.", "B."], ["A.", "B "])


# ------------------------------------------------------------------- F1 vs sklearn
def test_hand_f1_matches_sklearn_random():
    sklearn = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(0)
    for _ in range(200):
        n = rng.integers(1, 50)
        labels = (rng.random(n) < 0.3).astype(int)
        preds = (rng.random(n) < 0.3).astype(int)
        ours = sateval._binary_prf(labels, preds)
        assert ours["f1"] == pytest.approx(
            sklearn.f1_score(labels, preds, zero_division=0), nan_ok=True
        )
        assert ours["precision"] == pytest.approx(
            sklearn.precision_score(labels, preds, zero_division=0), nan_ok=True
        )
        assert ours["recall"] == pytest.approx(
            sklearn.recall_score(labels, preds, zero_division=0), nan_ok=True
        )

def test_hand_f1_zero_division():
    # no positives at all -> zero_division=0 -> f1 0
    labels = np.zeros(10, dtype=int)
    preds = np.zeros(10, dtype=int)
    assert sateval._binary_prf(labels, preds)["f1"] == 0.0


# --------------------------------------------- equivalence with installed wtpsplit
wtpsplit_evaluation = pytest.importorskip(
    "wtpsplit.evaluation", reason="installed wtpsplit required for equivalence tests"
)


def test_separator_matches_wtpsplit():
    from wtpsplit.utils import Constants

    for lang in sateval.LANGS_85:
        assert sateval.separator_for(lang) == Constants.SEPARATORS[lang]
    assert sateval.separator_for("xx-unknown") == " "  # defaultdict(lambda: " ")

def test_preprocess_sentence_matches_wtpsplit():
    cases = [
        "  Hello  world.\t", "-Hello", "‎rtl mark", "a b", "ＵＮＩＣＯＤＥ　test",
        "x" * 10 + "\n" + "y", "  -  ", "naïve\tcafé", "　全角　",
    ]
    for c in cases:
        assert sateval.preprocess_sentence(c) == wtpsplit_evaluation.preprocess_sentence(c)

def test_evaluate_sentences_matches_wtpsplit_random():
    rng = np.random.default_rng(42)
    for lang in ["en", "ja", "de"]:
        for k in [0, 5, 10]:
            for _ in range(30):
                n = int(rng.integers(1, 12))
                sents = []
                for _ in range(n):
                    L = int(rng.integers(1, 8))
                    sents.append("".join(rng.choice(list("ab .,!"), size=L)))
                # random exact re-segmentation: cut points uniformly
                text = sateval.separator_for(lang).join(sents)
                if len(text) < 2:
                    continue
                ncuts = int(rng.integers(0, n + 1))
                cuts = sorted(rng.choice(range(1, len(text)), size=ncuts, replace=False).tolist())
                pred, prev = [], 0
                for c in cuts:
                    pred.append(text[prev:c])
                    prev = c
                pred.append(text[prev:])
                ours = sateval.evaluate_sentences(lang, sents, pred, exclude_every_k=k)
                theirs = wtpsplit_evaluation.evaluate_sentences(lang, sents, pred, exclude_every_k=k)
                assert ours[0] == pytest.approx(theirs[0])
                assert ours[1]["recall"] == pytest.approx(theirs[1]["recall"])
                assert ours[1]["precision"] == pytest.approx(theirs[1]["precision"])
                assert ours[1]["correct_pairwise"] == theirs[1]["correct_pairwise"]
                assert ours[1]["length"] == theirs[1]["length"]

def test_generate_k_mers_matches_reference():
    # reference: intrinsic_pairwise.generate_k_mers logic (import of the module
    # pulls heavy deps; the algorithm is 20 lines, spec-copied here).
    import random as _random

    def reference(sentences, k, sample_pct=1, max_n_samples=2**63, min_k_mer_length=0):
        _random.seed(42)
        n_k_mers = len(sentences) // k
        sample_size = min(round(n_k_mers * sample_pct), max_n_samples)
        if sample_size < n_k_mers:
            sampled_indices = set(_random.sample(range(n_k_mers), sample_size))
            all_k_mers = [
                tuple(sentences[i * k + j] for j in range(k))
                for i in sampled_indices
                if sum(len(sentences[i * k + j]) for j in range(k)) > min_k_mer_length
            ]
        else:
            all_k_mers = [
                tuple(sentences[i + j] for j in range(k))
                for i in range(0, len(sentences) - k + 1, k)
                if sum(len(sentences[i + j]) for j in range(k)) > min_k_mer_length
            ]
        return all_k_mers

    rng = np.random.default_rng(7)
    for _ in range(20):
        n = int(rng.integers(0, 40))
        sents = [f"s{i}x" * int(rng.integers(1, 4)) for i in range(n)]
        pct = float(rng.choice([0.0, 0.25, 0.5, 1.0]))
        k = int(rng.choice([1, 2, 3]))
        assert sateval.generate_k_mers(sents, k, sample_pct=pct) == reference(sents, k, sample_pct=pct)

def test_generate_k_mers_deterministic():
    sents = [f"s{i}" for i in range(101)]
    a = sateval.generate_k_mers(sents, k=2, sample_pct=0.5)
    b = sateval.generate_k_mers(sents, k=2, sample_pct=0.5)
    assert a == b
    assert len(a) == 25  # 101 // 2 = 50 pairs * 0.5

def test_score_dataset_hand_case():
    # segmenter that returns the gold segmentation exactly (separator charged
    # to the preceding sentence)
    gold = ["One.", "Two!", "Three?"]

    def perfect(text):
        return ["One. ", "Two! ", "Three?"]

    info = sateval.score_dataset("en", gold, perfect, exclude_every_k=10)
    assert info["f1"] == 1.0

def test_score_dataset_offsets_segmenter():
    gold = ["A.", "B."]
    text = " ".join(gold)
    def offsets(text):
        return [2]  # end offsets -> single boundary "A." | "B."
    info = sateval.score_dataset("en", gold, offsets, exclude_every_k=0)
    assert info["f1"] == 1.0

def test_adapter_repairs_whitespace_droppers():
    # a segmenter that strips internal spaces: "A. B." -> ["A.", "B."] drops the space
    text = "A. B."
    repaired = sateval.reconstruct_sentences(text, ["A.", "B."])
    assert "".join(repaired) == text
    adapter = sateval.SegmenterAdapter(lambda t: [s + " " for s in t.split(" ") if s] or [t])
    out = adapter.sentences("en", "A. B.")
    assert "".join(out) == "A. B."

def test_score_pairs_hand_case():
    # 4 sentences -> 2 pairs; perfect segmenter -> u = 1, u_acc = 1
    gold = ["A.", "B.", "C.", "D."]

    def perfect_pair(text):
        # "A. B." -> ["A. ", "B."]
        i = text.index(" ")
        return [text[: i + 1], text[i + 1 :]]

    res = sateval.score_pairs("en", gold, perfect_pair, sample_pct=1.0)
    assert res["u"] == 1.0 and res["u_acc"] == 1.0 and res["n_pairs"] == 2

def test_score_documents_hand_case():
    docs = [["A.", "B."], ["C."]]

    def perfect(text):
        if " " not in text:
            return [text]
        i = text.index(" ")
        return [text[: i + 1], text[i + 1 :]]

    res = sateval.score_documents("en", docs, perfect)
    assert res["f1"] == 1.0
    assert res["acc"] == 1.0
    assert res["n_documents"] == 2

def test_aggregation_hand_case():
    per_lang = {"en": {"ud": {"f1": 0.9}, "opus100": {"f1": 0.8}, "ersatz": {"f1": 0.7}},
                "de": {"ud": {"f1": 1.0}, "opus100": {"f1": 0.6}}}
    assert sateval.per_language_score("en", per_lang["en"]) == pytest.approx((0.9 + 0.8 + 0.7) / 3)
    assert sateval.per_language_score("de", per_lang["de"]) == pytest.approx(0.8)
    langs = ["en", "de"]
    assert sateval.macro_average({l: sateval.per_language_score(l, per_lang[l]) for l in langs}, langs) == pytest.approx((0.8 + 0.8) / 2)

def test_macro81_language_set():
    assert len(sateval.LANGS_85) == 85
    assert len([l for l in sateval.LANGS_85 if l not in sateval.MACRO81_EXCLUDED]) == 81
