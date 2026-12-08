"""Fast tests for the final-evaluation driver and the paired-bootstrap
non-inferiority analysis (microsplit.final_eval + scripts/final_eval).

All tests run on synthetic label/prediction arrays and tiny fake cell JSONs;
no model inference, no eval data, seconds in total.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "final_eval"))

from microsplit import final_eval as fe  # noqa: E402
from microsplit import sateval  # noqa: E402
import compare  # noqa: E402  (scripts/final_eval/compare.py)
import run_eval  # noqa: E402  (scripts/final_eval/run_eval.py)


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
    """Write plausible cell JSONs with random per-block counts.  The
    provenance fields follow the real driver: evalset_sha256 and
    git_commit are derived from the cell (so A and B agree per cell) and
    the protocol constants are the harness's."""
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
        evalset_sha = hashlib.sha256(
            f"{lang}/{dataset}/{variant}".encode()).hexdigest()
        doc = {
            "system": system_id, "system_id": system_id,
            "lang": lang, "dataset": dataset, "variant": variant,
            "threshold": 0.25, "n_sentences": n_blocks * fe.BLOCK_SIZE,
            "n_chars": 1000 * n_blocks,
            "f1": fe.f1_from_counts(tp, fp, fn),
            "precision": 0.5, "recall": 0.5, "seconds": 1.0,
            "exclude_every_k": fe.EXCLUDE_K, "block_size": fe.BLOCK_SIZE,
            "evalset_sha256": evalset_sha, "git_commit": "f" * 40,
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


def _write_int8_onnx(root: Path, model: str, variant: str) -> Path:
    """Fake int8 export at the SPEED2_READY.md layout
    <root>/results/speed2/int8/<model>.<variant>.onnx."""
    p = Path(root) / "results" / "speed2" / "int8" / f"{model}.{variant}.onnx"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"fake-onnx")
    return p


def test_parse_system_int8_variants(tmp_path, monkeypatch):
    """Item 1: int8pc (per-channel) and int8pt (per-tensor) are accepted
    explicitly and resolve to their quantize_sat.py files; the old token
    `int8` is an alias of int8pt and the system id names the variant."""
    monkeypatch.setenv("SAT_CASCADE_ROOT", str(tmp_path))
    pc = _write_int8_onnx(tmp_path, "sat-3l-sm", "perchannel")
    pt = _write_int8_onnx(tmp_path, "sat-3l-sm", "pertensor")
    # per-channel
    s = fe.parse_system("fastsat:sat-3l-sm:s256:int8pc")
    assert s.precision == "int8pc"
    assert s.int8_variant == "perchannel"
    assert s.system_id == "fastsat:sat-3l-sm:s256:int8pc"
    assert Path(s._fastsat_onnx()) == pc
    assert pc in s.model_files()
    # per-tensor
    s = fe.parse_system("fastsat:sat-3l-sm:s256:int8pt")
    assert s.precision == "int8pt"
    assert s.int8_variant == "pertensor"
    assert s.system_id == "fastsat:sat-3l-sm:s256:int8pt"
    assert Path(s._fastsat_onnx()) == pt
    # old alias: int8 -> int8pt, system id names the resolved variant
    s = fe.parse_system("fastsat:sat-3l-sm:s256:int8")
    assert s.precision == "int8pt"
    assert s.int8_variant == "pertensor"
    assert s.system_id == "fastsat:sat-3l-sm:s256:int8pt"
    assert Path(s._fastsat_onnx()) == pt
    # fp32 has no int8 variant
    s = fe.parse_system("fastsat:sat-3l-sm:s256:fp32")
    assert s.int8_variant is None
    # unknown precision token
    with pytest.raises(ValueError, match="fp32\\|int8pc\\|int8pt"):
        fe.parse_system("fastsat:sat-3l-sm:s256:int8x")


def test_int8_missing_file_clear_error(tmp_path, monkeypatch):
    monkeypatch.setenv("SAT_CASCADE_ROOT", str(tmp_path))
    s = fe.parse_system("fastsat:sat-1l-sm:s64:int8pt")
    with pytest.raises(FileNotFoundError, match="quantize_sat"):
        s._fastsat_onnx()
    # the error names the variant's file
    s = fe.parse_system("fastsat:sat-1l-sm:s64:int8pc")
    with pytest.raises(FileNotFoundError, match="sat-1l-sm\\.perchannel\\.onnx"):
        s._fastsat_onnx()
    with pytest.raises(FileNotFoundError, match="perchannel"):
        s._fastsat_onnx()


def test_write_cell_json_records_int8_variant(tmp_path, monkeypatch):
    """Item 1: every cell JSON records the resolved variant and file, also
    when the spec used the old `int8` alias."""
    monkeypatch.setenv("SAT_CASCADE_ROOT", str(tmp_path))
    pt = _write_int8_onnx(tmp_path, "sat-1l-sm", "pertensor")
    pc = _write_int8_onnx(tmp_path, "sat-1l-sm", "perchannel")
    evalset = tmp_path / "en_ud.jsonl"
    evalset.write_text('{"text": "x."}\n', encoding="utf-8")
    result = {"threshold": 0.25, "n_sentences": 10, "n_chars": 120,
              "f1": 0.8, "precision": 0.75, "recall": 0.9, "seconds": 0.5,
              "predicted_offsets": [120],
              "blocks": [{"block": 0, "first_sentence": 0,
                          "n_sentences": 10, "tp": 8, "fp": 2, "fn": 1}]}
    key = fe.CellKey("en", "ud", "clean")

    # old alias spec: resolved variant + file recorded, spec kept as-is
    spec = fe.parse_system("fastsat:sat-1l-sm:s64:int8")
    cpath = fe.cell_path(tmp_path, spec.system_id, key)
    fe.write_cell_json(cpath, spec_str="fastsat:sat-1l-sm:s64:int8",
                       system=spec, key=key, result=result, evalset=evalset)
    doc = fe.load_cell_json(cpath)
    assert doc["system"] == "fastsat:sat-1l-sm:s64:int8"
    assert doc["system_id"] == "fastsat:sat-1l-sm:s64:int8pt"
    assert doc["model_precision"] == "int8pt"
    assert doc["int8_variant"] == "pertensor"
    assert Path(doc["onnx_file"]) == pt
    assert str(pt) in doc["model_files"]
    # the precision METRIC stays a float, untouched by the variant fields
    assert doc["precision"] == 0.75

    # explicit per-channel spec
    spec = fe.parse_system("fastsat:sat-1l-sm:s64:int8pc")
    cpath = fe.cell_path(tmp_path, spec.system_id, key)
    fe.write_cell_json(cpath, spec_str="fastsat:sat-1l-sm:s64:int8pc",
                       system=spec, key=key, result=result, evalset=evalset)
    doc = fe.load_cell_json(cpath)
    assert doc["model_precision"] == "int8pc"
    assert doc["int8_variant"] == "perchannel"
    assert Path(doc["onnx_file"]) == pc


def test_student_thresholds_do_not_mutate_s1_configs(tmp_path, monkeypatch):
    """Item 2: building two students with different thresholds must leave
    the module-global S1_CONFIGS unchanged and give each student its own
    config copy."""
    from microsplit import students
    cfg_name = next(iter(students.S1_CONFIGS))
    before = {name: cfg.threshold for name, cfg in students.S1_CONFIGS.items()}

    built = []

    class RecordingStudent:
        def __init__(self, cfg, onnx_path, threads=2, batch=16):
            self.cfg = cfg
            built.append(cfg)

    monkeypatch.setattr(students, "StudentS1", RecordingStudent)
    for thr in (0.1, 0.9):
        d = tmp_path / f"student_thr{thr}"
        d.mkdir()
        (d / "model.onnx").write_bytes(b"fake-onnx")
        (d / "student.json").write_text(
            json.dumps({"config": cfg_name, "threshold": thr}))
        spec = fe.parse_system(f"student:{d}")
        fe.system_boundary_segmenter(spec, threads=1)

    after = {name: cfg.threshold for name, cfg in students.S1_CONFIGS.items()}
    assert after == before, "S1_CONFIGS must not be mutated"
    # each student got its own threshold on its own copy
    assert [c.threshold for c in built] == [0.1, 0.9]
    assert built[0] is not built[1]
    assert all(c is not students.S1_CONFIGS[cfg_name] for c in built)
    # the first student is unaffected by the second build
    assert built[0].threshold == 0.1


def test_offsets_roundtrip():
    text = "A. B. C."
    positions = [3, 6, 8]
    segs = fe._segments_from_positions(text, positions)
    assert segs == ["A. ", "B. ", "C."]
    assert "".join(segs) == text
    with pytest.raises(ValueError):
        fe._segments_from_positions(text, [0, 3])


# ---------------------------------------------------------------------------
# 6. evaluate_cell write-time check: block-sum F1/P/R == official scorer
#    (review item 4)
# ---------------------------------------------------------------------------

def gold_label_positions(lang: str, sentences) -> list:
    """Boundary positions of a perfect segmenter in the official label
    convention: the boundary of sentence i sits at the first character of
    sentence i+1, plus the final position len(text)."""
    sep = sateval.separator_for(lang)
    starts = [0]
    for s in sentences[:-1]:
        starts.append(starts[-1] + len(s) + len(sep))
    text_len = starts[-1] + len(sentences[-1])
    return sorted(starts[1:]) + [text_len]


def test_evaluate_cell_metrics_match_official():
    rng = np.random.default_rng(6)
    lang = "en"
    sentences = random_sentences(rng, 37)
    positions = gold_label_positions(lang, sentences)
    res = fe.evaluate_cell(lang, sentences, lambda t: list(positions),
                           threshold=0.25)
    tp = sum(b["tp"] for b in res["blocks"])
    fp = sum(b["fp"] for b in res["blocks"])
    fn = sum(b["fn"] for b in res["blocks"])
    f1_b, prec_b, rec_b = fe.metrics_from_counts(tp, fp, fn)
    # the write-time check passed inside evaluate_cell; recompute openly
    assert (f1_b, prec_b, rec_b) == (res["f1"], res["precision"],
                                     res["recall"])
    # perfect segmenter: only masked positions are excluded
    assert res["f1"] == 1.0 and res["precision"] == 1.0 and res["recall"] == 1.0


def test_evaluate_cell_write_time_check_fires(monkeypatch):
    """If the official scorer disagrees with the block sums (beyond 1e-12),
    evaluate_cell must refuse to return a result."""
    rng = np.random.default_rng(7)
    lang = "tr"
    sentences = random_sentences(rng, 23)
    positions = gold_label_positions(lang, sentences)
    real_evaluate = sateval.evaluate_sentences

    def lying_evaluate(lang_code, sents, predicted, **kw):
        f1, info = real_evaluate(lang_code, sents, predicted, **kw)
        return f1 + 1e-9, info

    monkeypatch.setattr(sateval, "evaluate_sentences", lying_evaluate)
    with pytest.raises(AssertionError, match="official F1"):
        fe.evaluate_cell(lang, sentences, lambda t: list(positions),
                         threshold=0.25)


# ---------------------------------------------------------------------------
# 7. compare.py: missing cells, --allow-partial, <out>.md outputs
#    (review items 3 and 5)
# ---------------------------------------------------------------------------

A_ID = "student:tiny"
B_ID = "wtpsplit:sat-1l-sm"


def _compare_argv(tmp_path, a, b, extra=(), langs=("en", "tr", "de", "fr")):
    return ["compare.py", "--a", a, "--b", b,
            "--results-root", str(tmp_path), "--split", "test",
            "--langs", *langs, "--datasets", "ud",
            "--variants", "clean", "--n", "50", "--seed", "0",
            "--out", str(tmp_path / "cmp.json"), *extra]


def test_compare_refuses_missing_cells(tmp_path, monkeypatch):
    """Item 3: cells present for one system only are listed and make the
    run exit non-zero unless --allow-partial is given."""
    write_fake_cells(tmp_path, A_ID, {"en": 5, "tr": 4, "de": 3})
    write_fake_cells(tmp_path, B_ID, {"en": 5, "tr": 4, "fr": 3}, seed=1)
    monkeypatch.setattr(sys, "argv", _compare_argv(tmp_path, A_ID, B_ID))
    with pytest.raises(SystemExit) as ei:
        compare.main()
    assert ei.value.code not in (0, None)
    msg = str(ei.value)
    # every missing cell of BOTH sides is listed
    assert "de/ud" in msg and "present only for " + A_ID in msg
    assert "fr/ud" in msg and "present only for " + B_ID in msg
    assert "--allow-partial" in msg
    # nothing was written
    assert not (tmp_path / "cmp.json").exists()
    assert not (tmp_path / "cmp.md").exists()


def test_compare_allow_partial_records_grid_and_missing(tmp_path, monkeypatch):
    """Item 3: with --allow-partial the common grid is compared and both
    the compared grid and the missing cells are recorded in the JSON."""
    write_fake_cells(tmp_path, A_ID, {"en": 5, "tr": 4, "de": 3})
    write_fake_cells(tmp_path, B_ID, {"en": 5, "tr": 4, "fr": 3}, seed=1)
    monkeypatch.setattr(sys, "argv",
                        _compare_argv(tmp_path, A_ID, B_ID,
                                      extra=("--allow-partial",)))
    compare.main()
    doc = json.loads((tmp_path / "cmp.json").read_text())
    assert doc["allow_partial"] is True
    assert doc["langs"] == ["en", "tr", "de", "fr"]
    # the compared languages come from the grid, not from --langs (M4)
    assert doc["partial"] is True
    assert doc["compared_langs"] == ["en", "tr"]
    assert doc["n_compared_langs"] == 2
    res = doc["variants"]["clean"]
    assert res["compared_grid"] == [["en", "ud"], ["tr", "ud"]]
    assert res["missing_cells"] == {"present_only_for_a": [["de", "ud"]],
                                    "present_only_for_b": [["fr", "ud"]]}
    # the markdown report warns about the partial grid and prints the
    # COMPARED language count, never len(doc["langs"])
    md = (tmp_path / "cmp.md").read_text()
    assert "partial grid" in md and "de/ud" in md and "fr/ud" in md
    assert "2 languages compared" in md
    assert "4 languages" not in md


def test_compare_complete_grid_writes_md_only(tmp_path, monkeypatch):
    """Item 5: the markdown table goes to <out>.md only -- no JSON inside
    the .md file, no .table.md side file."""
    write_fake_cells(tmp_path, A_ID, {"en": 5, "tr": 4})
    write_fake_cells(tmp_path, B_ID, {"en": 5, "tr": 4}, seed=1)
    monkeypatch.setattr(sys, "argv",
                        _compare_argv(tmp_path, A_ID, B_ID,
                                      langs=("en", "tr")))
    compare.main()   # same grid for both systems: no refusal
    out = tmp_path / "cmp.json"
    md_path = tmp_path / "cmp.md"
    assert out.is_file() and md_path.is_file()
    md = md_path.read_text()
    assert md.startswith("# Non-inferiority")
    assert not md.lstrip().startswith("{")      # markdown, not JSON
    assert "NON-INFERIOR" in md                  # the verdict table
    assert not (tmp_path / "cmp.table.md").exists()
    assert sorted(p.name for p in tmp_path.iterdir()
                  if p.suffix in (".json", ".md")) == ["cmp.json", "cmp.md"]
    doc = json.loads(out.read_text())
    assert doc["allow_partial"] is False
    # full grid: not partial, the markdown prints the compared count and
    # no overall claim is emitted from one variant only
    assert doc["partial"] is False
    assert doc["compared_langs"] == ["en", "tr"]
    assert doc["n_compared_langs"] == 2
    assert doc["claim"] is None
    assert doc["provenance"][A_ID]["git_commits"] == ["f" * 40]
    assert doc["provenance"][A_ID]["threshold"] == 0.25
    assert doc["provenance"][B_ID]["threshold"] == 0.25
    assert "2 languages compared" in md
    assert "percentile 95% CI" in md
    assert "one-sided test at 2.5%" in md
    res = doc["variants"]["clean"]
    assert res["missing_cells"] == {"present_only_for_a": [],
                                    "present_only_for_b": []}
    assert res["compared_grid"] == [["en", "ud"], ["tr", "ud"]]


# ---------------------------------------------------------------------------
# 8. --langs all = the main-table macro language set (review item 6)
# ---------------------------------------------------------------------------

def test_langs_all_resolves_main_table_macro():
    """The paper macro set, as defined by the harness: the 81 train+test
    languages (sateval.LANGS_85 minus sateval.MACRO81_EXCLUDED)."""
    assert len(fe.MAIN_TABLE_LANGS) == 81
    assert fe.MAIN_TABLE_LANGS == [l for l in sateval.LANGS_85
                                   if l not in sateval.MACRO81_EXCLUDED]
    assert "en" in fe.MAIN_TABLE_LANGS
    assert not (set(sateval.MACRO81_EXCLUDED) & set(fe.MAIN_TABLE_LANGS))
    # compare.py and run_eval.py resolve --langs all to the same list and
    # record/document it
    langs, source = compare.resolve_langs(["all"])
    assert langs == fe.MAIN_TABLE_LANGS
    assert "81" in source
    assert run_eval.resolve_langs(["all"]) == fe.MAIN_TABLE_LANGS
    # explicit lists pass through
    assert compare.resolve_langs(["en", "tr"]) == (
        ["en", "tr"], compare.LANGS_EXPLICIT_SOURCE)
    assert run_eval.resolve_langs(["en", "tr"]) == ["en", "tr"]
    # 'all' cannot be mixed with explicit codes
    with pytest.raises(SystemExit):
        compare.resolve_langs(["all", "en"])
    with pytest.raises(SystemExit):
        run_eval.resolve_langs(["xx"])   # not a SaT language


def test_compare_records_langs_set(tmp_path, monkeypatch):
    """Item 6: the resolved language set (and its source) is recorded in
    the output JSON; a grid that covers fewer languages than requested is
    an error unless --allow-partial (M4: the macro may not silently shrink
    while the report still claims the requested language count)."""
    write_fake_cells(tmp_path, A_ID, {"en": 5, "tr": 4})
    write_fake_cells(tmp_path, B_ID, {"en": 5, "tr": 4}, seed=1)
    base = ["compare.py", "--a", A_ID, "--b", B_ID,
            "--results-root", str(tmp_path), "--split", "test",
            "--langs", "all", "--datasets", "ud",
            "--variants", "clean", "--n", "50", "--seed", "0",
            "--out", str(tmp_path / "cmp.json")]
    # 'all' resolves to the 81 main-table languages but only en/tr have
    # cells for both systems: hard error without --allow-partial
    monkeypatch.setattr(sys, "argv", base)
    with pytest.raises(SystemExit, match="only 2 of the 81"):
        compare.main()
    assert not (tmp_path / "cmp.json").exists()
    # --allow-partial compares the common grid and records it honestly
    monkeypatch.setattr(sys, "argv", base + ["--allow-partial"])
    compare.main()
    doc = json.loads((tmp_path / "cmp.json").read_text())
    assert doc["langs"] == fe.MAIN_TABLE_LANGS
    assert "81" in doc["langs_source"]
    assert doc["partial"] is True
    assert doc["compared_langs"] == ["en", "tr"]
    assert doc["n_compared_langs"] == 2
    res = doc["variants"]["clean"]
    assert res["missing_cells"] == {"present_only_for_a": [],
                                    "present_only_for_b": []}
    assert res["compared_grid"] == [["en", "ud"], ["tr", "ud"]]
    md = (tmp_path / "cmp.md").read_text()
    assert "2 languages compared" in md and "partial" in md
