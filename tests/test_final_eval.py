"""Fast tests for the final-evaluation driver and the paired-bootstrap
non-inferiority analysis (microsplit.final_eval + scripts/final_eval).

All tests run on synthetic label/prediction arrays and tiny fake cell JSONs;
no model inference, no eval data, seconds in total.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from microsplit import final_eval as fe  # noqa: E402
from microsplit import sateval  # noqa: E402


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def random_sentences(rng, n, min_len=2, max_len=15):
    return ["".join(rng.choice(list("abcdefg hij."), size=int(rng.integers(min_len, max_len))))
            .replace(" ", "") + "."
            for _ in range(n)]


# ---------------------------------------------------------------------------
# 1. block counts sum to the official totals (with the exclude mask)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_block_counts_sum_to_totals(seed):
    rng = np.random.default_rng(seed)
    for lang in ("en", "ja"):
        n = int(rng.integers(1, 120))
        sentences = random_sentences(rng, n)
        text = sateval.separator_for(lang).join(sentences)
        n_cuts = int(rng.integers(1, max(2, n)))
        cuts = sorted(rng.choice(np.arange(1, len(text)), size=n_cuts,
                                 replace=False).tolist()) if len(text) > 1 else []
        positions = sorted(set(cuts) | {len(text)})
        for k in (0, 10):
            bc = fe.block_counts(lang, sentences, positions, exclude_every_k=k)
            labels, predictions = fe._char_arrays(lang, sentences, positions)
            mask = fe._exclude_mask(labels, k)
            tp, fp, fn = fe.counts_from_arrays(labels, predictions, mask)
            btp = sum(b["tp"] for b in bc["blocks"])
            bfp = sum(b["fp"] for b in bc["blocks"])
            bfn = sum(b["fn"] for b in bc["blocks"])
            assert (btp, bfp, bfn) == (tp, fp, fn)
            # every gold sentence covered by exactly one block
            assert sum(b["n_sentences"] for b in bc["blocks"]) == n
            # blocks are consecutive ranges
            assert [b["first_sentence"] for b in bc["blocks"]] == \
                list(range(0, n, fe.BLOCK_SIZE))


def test_block_counts_last_block_shorter():
    sentences = ["x." * 3] * 25
    positions = [len(sateval.separator_for("en").join(sentences))]
    bc = fe.block_counts("en", sentences, positions)
    assert [b["n_sentences"] for b in bc["blocks"]] == [10, 10, 5]


# ---------------------------------------------------------------------------
# 2. official F1 via block totals == evaluate_sentences
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_block_f1_equals_official_f1(seed):
    rng = np.random.default_rng(seed)
    for lang in ("en", "tr"):
        n = int(rng.integers(1, 90))
        sentences = random_sentences(rng, n)
        text = sateval.separator_for(lang).join(sentences)
        # random cut positions in the official label convention: cut at p
        # means a segment ends at text[:p]
        n_cuts = int(rng.integers(1, max(2, n)))
        cuts = sorted(rng.choice(np.arange(1, len(text)), size=n_cuts,
                                 replace=False).tolist())
        positions = sorted(set(cuts) | {len(text)})
        predicted = fe._segments_from_positions(text, positions)
        f1_official, _ = sateval.evaluate_sentences(
            lang, sentences, predicted, exclude_every_k=fe.EXCLUDE_K)
        bc = fe.block_counts(lang, sentences, positions,
                             exclude_every_k=fe.EXCLUDE_K)
        tp = sum(b["tp"] for b in bc["blocks"])
        fp = sum(b["fp"] for b in bc["blocks"])
        fn = sum(b["fn"] for b in bc["blocks"])
        assert fe.f1_from_counts(tp, fp, fn) == pytest.approx(f1_official)


# ---------------------------------------------------------------------------
# 3. bootstrap of a system against itself: CI exactly [0, 0]
# ---------------------------------------------------------------------------

def test_self_bootstrap_zero_ci(tmp_path):
    sys_id = "wtpsplit:sat-1l-sm"
    write_fake_cells(tmp_path, sys_id, {"en": 12, "tr": 8, "de": 15})
    sys.path.insert(0, str(ROOT / "scripts" / "final_eval"))
    import compare  # noqa: E402
    cells = compare.load_system_cells(tmp_path, sys_id,
                                      ["en", "tr", "de"],
                                      ["ud"], ["clean"])
    res = compare.paired_bootstrap_variant(cells, cells,
                                           ["en", "tr", "de"], ["ud"],
                                           n=2000, seed=0)
    assert res["point"] == 0.0
    assert res["ci_low"] == 0.0
    assert res["ci_high"] == 0.0
    assert res["macro_a"] == res["macro_b"]


# ---------------------------------------------------------------------------
# 4. synthetic constant per-block advantage: CI contains the true difference
# ---------------------------------------------------------------------------

def test_known_difference_ci_covers_truth():
    """System B = A with a known constant per-block disadvantage (each block
    of B drops exactly one TP / gains one FN relative to A).  The true cell
    F1 difference is computable in closed form; the bootstrap point estimate
    equals it exactly and the CI must contain it."""
    rng = np.random.default_rng(0)
    lang, n_blocks, block = "en", 6, 10
    tp = rng.integers(5, 15, size=n_blocks)
    fp = rng.integers(0, 5, size=n_blocks)
    fn = rng.integers(0, 5, size=n_blocks)
    # B: one TP per block becomes an FN (constant per-block advantage of A)
    tp_b = tp - 1
    fn_b = fn + 1
    f1_a = fe.f1_from_counts(int(tp.sum()), int(fp.sum()), int(fn.sum()))
    f1_b = fe.f1_from_counts(int(tp_b.sum()), int(fp.sum()), int(fn_b.sum()))
    truth = f1_a - f1_b
    cells_a = {("en", "ud", "clean"): {"tp": tp, "fp": fp, "fn": fn,
                                       "f1": f1_a, "n_blocks": n_blocks}}
    cells_b = {("en", "ud", "clean"): {"tp": tp_b, "fp": fp, "fn": fn_b,
                                       "f1": f1_b, "n_blocks": n_blocks}}
    sys.path.insert(0, str(ROOT / "scripts" / "final_eval"))
    import compare  # noqa: E402
    res = compare.paired_bootstrap_variant(cells_a, cells_b, ["en"], ["ud"],
                                           n=2000, seed=1)
    assert res["point"] == pytest.approx(truth)
    assert res["ci_low"] <= truth <= res["ci_high"]


# ---------------------------------------------------------------------------
# 5. test-log refusal
# ---------------------------------------------------------------------------

def test_log_refusal(tmp_path):
    log = tmp_path / "TEST_LOG.jsonl"
    key = fe.CellKey("en", "ud", "clean")
    fe.log_test_access(log, system_id="wtpsplit:sat-1l-sm",
                       spec="wtpsplit:sat-1l-sm", key=key,
                       git_commit="x" * 40, command_line="run")
    # same cell again: refuse
    with pytest.raises(SystemExit, match="REFUSING"):
        fe.check_test_log(log, "wtpsplit:sat-1l-sm", key, None)
    # different cell: fine
    fe.check_test_log(log, "wtpsplit:sat-1l-sm",
                      fe.CellKey("en", "ud", "corrupted"), None)
    fe.check_test_log(log, "wtpsplit:sat-1l-sm",
                      fe.CellKey("tr", "ud", "clean"), None)
    # same cell, rerun reason given: fine
    fe.check_test_log(log, "wtpsplit:sat-1l-sm", key, "pipeline fixed")
    # different system: fine
    fe.check_test_log(log, "fastsat:sat-1l-sm:s64:fp32", key, None)
    # rerun reason is logged
    fe.log_test_access(log, system_id="wtpsplit:sat-1l-sm",
                       spec="wtpsplit:sat-1l-sm", key=key,
                       git_commit="x" * 40, command_line="run",
                       rerun_reason="pipeline fixed")
    lines = [json.loads(l) for l in log.read_text().splitlines()]
    assert lines[-1]["rerun_reason"] == "pipeline fixed"
    assert len(lines) == 2


# ---------------------------------------------------------------------------
# cell JSON helpers for the bootstrap tests
# ---------------------------------------------------------------------------

def write_fake_cells(root: Path, system_id: str, lang_blocks: dict,
                     dataset="ud", variant="clean", seed=0):
    """Write plausible cell JSONs with random per-block counts."""
    rng = np.random.default_rng(seed)
    root = Path(root)
    for lang, n_blocks in lang_blocks.items():
        blocks = []
        for b in range(n_blocks):
            tp = int(rng.integers(4, 15))
            fp = int(rng.integers(0, 5))
            fn = int(rng.integers(0, 5))
            blocks.append({"block": b,
                           "first_sentence": b * fe.BLOCK_SIZE,
                           "n_sentences": fe.BLOCK_SIZE,
                           "tp": tp, "fp": fp, "fn": fn})
        tp = sum(b["tp"] for b in blocks)
        fp = sum(b["fp"] for b in blocks)
        fn = sum(b["fn"] for b in blocks)
        doc = {
            "system": system_id, "system_id": system_id,
            "lang": lang, "dataset": dataset, "variant": variant,
            "threshold": 0.25, "n_sentences": n_blocks * fe.BLOCK_SIZE,
            "n_chars": 1000 * n_blocks,
            "f1": fe.f1_from_counts(tp, fp, fn),
            "precision": 0.5, "recall": 0.5, "seconds": 1.0,
            "exclude_every_k": fe.EXCLUDE_K, "block_size": fe.BLOCK_SIZE,
            "model_files": {}, "predicted_offsets": [], "blocks": blocks,
        }
        p = fe.cell_path(root, system_id, fe.CellKey(lang, dataset, variant))
        fe.atomic_write_json(p, doc)


# ---------------------------------------------------------------------------
# system spec parsing
# ---------------------------------------------------------------------------

def test_parse_system():
    s = fe.parse_system("fastsat:sat-1l-sm:s64:fp32")
    assert s.kind == "fastsat" and s.model == "sat-1l-sm"
    assert s.stride == 64 and s.precision == "fp32"
    assert s.system_id == "fastsat:sat-1l-sm:s64:fp32"
    assert s.threshold == 0.25
    s2 = fe.parse_system("wtpsplit:sat-1l-sm")
    assert s2.threshold == 0.25
    with pytest.raises(ValueError):
        fe.parse_system("fastsat:sat-1l-sm:64:fp32")
    with pytest.raises(ValueError):
        fe.parse_system("wtpsplit:sat-1l-sm:extra")
    with pytest.raises(ValueError):
        fe.parse_system("unknown:thing")


def test_parse_system_student(tmp_path):
    d = tmp_path / "studentA"
    d.mkdir()
    (d / "model.onnx").write_bytes(b"\x00" * 16)
    (d / "student.json").write_text(json.dumps(
        {"config": "s1_8L_d192_w128", "threshold": 0.5}))
    s = fe.parse_system(f"student:{d}")
    assert s.kind == "student" and s.threshold == 0.5
    assert s.extra["config"] == "s1_8L_d192_w128"
    # missing keys
    (d / "student.json").write_text(json.dumps({"config": "x"}))
    with pytest.raises(ValueError, match="threshold"):
        fe.parse_system(f"student:{d}")
    # missing dir
    with pytest.raises(FileNotFoundError):
        fe.parse_system(f"student:{tmp_path / 'nope'}")


def test_int8_missing_file_clear_error():
    s = fe.SystemSpec("fastsat", "sat-1l-sm", stride=64, precision="int8")
    os.environ["SAT_CASCADE_ROOT"] = str(tmp_root())
    with pytest.raises(FileNotFoundError, match="quantize_sat"):
        s._fastsat_onnx()
    os.environ.pop("SAT_CASCADE_ROOT", None)


def tmp_root():
    import tempfile
    return Path(tempfile.mkdtemp())


def test_offsets_roundtrip():
    text = "A. B. C."
    positions = [3, 6, 8]
    segs = fe._segments_from_positions(text, positions)
    assert segs == ["A. ", "B. ", "C."]
    assert "".join(segs) == text
    with pytest.raises(ValueError):
        fe._segments_from_positions(text, [0, 3])
