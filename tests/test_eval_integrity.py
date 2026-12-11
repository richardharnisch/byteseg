"""Evaluation-integrity tests for the final-eval harness (Q18, review R1):
the one-real-log rule, start/done logging with provenance, the
provenance-verified skip, compare-time provenance checks, the honest
compared-language count, the overall-claim rule, per-variant bootstrap
seeds and the PID-file race.

Everything runs on synthetic evalset trees in tmp_path.  The "real" test
tree and the "real" test log are fakes: every test that needs them
monkeypatches run_eval.EVALSETS_ROOT and run_eval.REAL_TEST_LOG, so no
test ever touches data/sateval/evalsets or results/final.
"""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "final_eval"))

from microsplit import final_eval as fe  # noqa: E402
import compare  # noqa: E402  (scripts/final_eval/compare.py)
import run_eval  # noqa: E402  (scripts/final_eval/run_eval.py)

SYSTEM = "wtpsplit:sat-1l-sm"          # no model load at parse time
SYSTEM_ID = "wtpsplit:sat-1l-sm"

SYNTH_SENTENCES = {
    "en": ["Dr. Smith went to Washington.", "He arrived on Jan. 5th, 2020.",
           "It was cold."],
    "tr": ["Ali topu oynadı.", "Kedi uyudu.", "Merhaba dünya."],
}


# ---------------------------------------------------------------------------
# helpers: synthetic trees, fake systems, argv
# ---------------------------------------------------------------------------

def synth_evalsets(root, langs=("en", "tr"), dataset="ud", variant="clean"):
    """Benchmark-layout evalsets tree with a few synthetic sentences."""
    root = Path(root)
    for lang in langs:
        d = root / lang
        d.mkdir(parents=True, exist_ok=True)
        with open(d / fe.dataset_filename(dataset, variant), "w",
                  encoding="utf-8") as f:
            for s in SYNTH_SENTENCES[lang]:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
    return root


def _fast_system(monkeypatch):
    """Make the system cheap and hermetic: no model load (the segmenter is
    a deterministic fake that predicts no boundaries) and no HF snapshot
    hashing in the cell JSONs."""
    monkeypatch.setattr(fe, "system_boundary_segmenter",
                        lambda spec, threads, lang=None: (lambda text: []))
    monkeypatch.setattr(fe, "_hf_snapshot_dir", lambda model: None)


@pytest.fixture
def real_tree(tmp_path, monkeypatch):
    """A fake 'real' test tree and a fake 'real' log, so the tests exercise
    the real-tree rules without touching data/sateval/evalsets or
    results/final."""
    evalsets = synth_evalsets(tmp_path / "real_evalsets")
    log = tmp_path / "real_log" / "TEST_LOG.jsonl"
    monkeypatch.setattr(run_eval, "EVALSETS_ROOT", tmp_path / "real_evalsets")
    monkeypatch.setattr(run_eval, "REAL_TEST_LOG", log)
    _fast_system(monkeypatch)
    return SimpleNamespace(evalsets=evalsets, log=log)


def _run_argv(evalsets, out, langs=("en",), split="test", extra=()):
    return ["run_eval.py", "--system", SYSTEM, "--langs", *langs,
            "--datasets", "ud", "--variants", "clean", "--split", split,
            "--evalsets-root", str(evalsets), "--out-root", str(out),
            "--threads", "1", *extra]


def _write_valid_cell(tree, out, lang="en"):
    """Write a genuine cell JSON (as the driver would) for one cell of the
    synthetic tree, without going through run_eval.main()."""
    evalset = tree.evalsets / lang / "ud.jsonl"
    result = fe.evaluate_cell(lang, fe.load_sentences(evalset),
                               lambda text: [], threshold=fe.SAT_SM_THRESHOLD)
    spec = fe.parse_system(SYSTEM)
    key = fe.CellKey(lang, "ud", "clean")
    fe.write_cell_json(fe.cell_path(out, SYSTEM_ID, key),
                       spec_str=SYSTEM, system=spec, key=key,
                       result=result, evalset=evalset,
                       extra={"split": "test", "git_commit": "c0",
                              "command_line": "x"})
    return fe.cell_path(out, SYSTEM_ID, key)


def _log_records(log):
    return [json.loads(l) for l in Path(log).read_text().splitlines()]


# ---------------------------------------------------------------------------
# M1/M2: one real log, no bypass
# ---------------------------------------------------------------------------

def test_real_tree_logs_to_the_real_log(tmp_path, monkeypatch, real_tree,
                                        capsys):
    """M1 regression: a run over the real test tree always logs to
    REAL_TEST_LOG, whatever --out-root says.  (The old code wrote
    <out-root>/../TEST_LOG.jsonl, so --out-root results/final/validation/
    silently wrote the real log and a later real run refused.)"""
    out = tmp_path / "out" / "validation"
    monkeypatch.setattr(sys, "argv", _run_argv(real_tree.evalsets, out))
    run_eval.main()
    assert "1 evaluated" in capsys.readouterr().out
    # the log is the real one, never <out-root>/../TEST_LOG.jsonl
    assert real_tree.log.is_file()
    assert not (out.parent / "TEST_LOG.jsonl").exists()
    # start line before the evaluation, done line after the JSON is written
    recs = _log_records(real_tree.log)
    assert [r["event"] for r in recs] == ["start", "done"]
    sha = fe.sha256_file(real_tree.evalsets / "en" / "ud.jsonl")
    for r in recs:
        assert r["system_id"] == SYSTEM_ID
        assert r["cell"] == "en/ud__clean"
        assert r["evalset_sha256"] == sha          # every line: the hash
        assert r["git_commit"] and r["git_commit"] != "unknown"
    done = recs[1]
    assert 0.0 <= done["f1"] <= 1.0
    assert str(done["output_path"]).startswith(str(out))
    doc = fe.load_cell_json(Path(done["output_path"]))
    assert doc["evalset_sha256"] == sha


def test_dev_split_refuses_the_real_tree(tmp_path, monkeypatch, real_tree):
    """M2: --split dev with an --evalsets-root inside the real test tree is
    refused (the old code evaluated the test tree with no log at all)."""
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv",
                        _run_argv(real_tree.evalsets, out, split="dev"))
    with pytest.raises(SystemExit,
                       match="refuses --evalsets-root inside the real test"):
        run_eval.main()
    assert not real_tree.log.exists()
    assert not out.exists()          # nothing was created or evaluated


def test_test_log_refused_on_the_real_tree(tmp_path, monkeypatch, real_tree):
    """M2: --test-log cannot move the log of the real test tree -- not for
    the default evalsets root, not for a tree inside it."""
    other = tmp_path / "elsewhere" / "TEST_LOG.jsonl"
    # default evalsets root (= the fake real tree), log pointed elsewhere
    monkeypatch.setattr(sys, "argv",
                        ["run_eval.py", "--system", SYSTEM, "--langs", "en",
                         "--datasets", "ud", "--variants", "clean",
                         "--split", "test", "--out-root",
                         str(tmp_path / "out"), "--threads", "1",
                         "--test-log", str(other)])
    with pytest.raises(SystemExit, match="--test-log is refused"):
        run_eval.main()
    # a language subdirectory of the real tree is still the real tree
    monkeypatch.setattr(sys, "argv",
                        _run_argv(real_tree.evalsets / "en", tmp_path / "out2",
                                  extra=("--test-log", str(other))))
    with pytest.raises(SystemExit, match="--test-log is refused"):
        run_eval.main()
    assert not other.exists() and not real_tree.log.exists()


def test_synthetic_tree_has_its_own_log(tmp_path, monkeypatch):
    """--test-log and the <out-root>/../TEST_LOG.jsonl default are allowed
    only for synthetic trees; the real log is never touched."""
    _fast_system(monkeypatch)
    evalsets = synth_evalsets(tmp_path / "synth")
    own = tmp_path / "own" / "TEST_LOG.jsonl"
    monkeypatch.setattr(sys, "argv",
                        _run_argv(evalsets, tmp_path / "out1",
                                  extra=("--test-log", str(own))))
    run_eval.main()
    assert [r["event"] for r in _log_records(own)] == ["start", "done"]
    # default: <out-root>/../TEST_LOG.jsonl
    out2 = tmp_path / "sub" / "out2"
    monkeypatch.setattr(sys, "argv", _run_argv(evalsets, out2))
    run_eval.main()
    assert (out2.parent / "TEST_LOG.jsonl").is_file()


def test_synthetic_run_cannot_default_to_the_real_log(tmp_path, monkeypatch,
                                                      real_tree):
    """M1's mirror image: a synthetic-tree run whose --out-root would make
    its default log the real TEST_LOG.jsonl is refused (no pollution of
    the real log)."""
    evalsets = synth_evalsets(tmp_path / "synth")
    out = real_tree.log.parent / "validation"
    monkeypatch.setattr(sys, "argv", _run_argv(evalsets, out))
    with pytest.raises(SystemExit, match="must not write into it"):
        run_eval.main()
    assert not real_tree.log.exists()


# ---------------------------------------------------------------------------
# M3: start/done intent logging, provenance-verified skipping
# ---------------------------------------------------------------------------

def test_check_test_log_start_done_legacy_and_sha(tmp_path):
    """check_test_log refuses a second start whether or not the first one
    finished, reports a different evalset_sha256, treats legacy lines as
    done and leaves other systems/cells alone."""
    key = fe.CellKey("en", "ud", "clean")
    log = tmp_path / "log.jsonl"
    fe.log_test_access(log, system_id="s", spec="s", key=key,
                       git_commit="c0", command_line="x", event="start",
                       evalset_sha256="a" * 64)
    assert fe.log_has_event(log, "s", key, "start") is True
    assert fe.log_has_event(log, "s", key, "done") is False
    with pytest.raises(SystemExit, match="started but not finished"):
        fe.check_test_log(log, "s", key, None)
    # a different evalset build under the same cell name is reported
    with pytest.raises(SystemExit, match="evalset_sha256 a{64} differs"):
        fe.check_test_log(log, "s", key, None, evalset_sha256="b" * 64)
    # --rerun-reason overrides
    fe.check_test_log(log, "s", key, "redo")
    # legacy lines without an event field count as done
    legacy = tmp_path / "legacy.jsonl"
    legacy.write_text(json.dumps(
        {"system_id": "s", "cell": "en/ud__clean",
         "timestamp": "t", "git_commit": "c"}) + "\n", encoding="utf-8")
    assert fe.log_has_event(legacy, "s", key, "done") is True
    with pytest.raises(SystemExit, match="already logged"):
        fe.check_test_log(legacy, "s", key, None)
    # other systems and cells are unaffected
    fe.check_test_log(log, "other", key, None)
    fe.check_test_log(log, "s", fe.CellKey("tr", "ud", "clean"), None)


def test_unfinished_start_blocks_rerun_until_reason(tmp_path, monkeypatch,
                                                    real_tree, capsys):
    """A dangling start line (interrupted run) makes the next run refuse;
    --rerun-reason is the logged escape hatch, after which the completed
    cell is skipped (not re-evaluated)."""
    key = fe.CellKey("en", "ud", "clean")
    sha = fe.sha256_file(real_tree.evalsets / "en" / "ud.jsonl")
    fe.log_test_access(real_tree.log, system_id=SYSTEM_ID, spec=SYSTEM,
                       key=key, git_commit="c0", command_line="x",
                       event="start", evalset_sha256=sha)
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", _run_argv(real_tree.evalsets, out))
    with pytest.raises(SystemExit, match="started but not finished"):
        run_eval.main()
    # --rerun-reason re-evaluates and logs the reason on both lines
    monkeypatch.setattr(sys, "argv",
                        _run_argv(real_tree.evalsets, out,
                                  extra=("--rerun-reason", "crash redo")))
    run_eval.main()
    assert "1 evaluated" in capsys.readouterr().out
    recs = _log_records(real_tree.log)
    assert [r["event"] for r in recs] == ["start", "start", "done"]
    assert recs[1]["rerun_reason"] == "crash redo"
    assert recs[2]["rerun_reason"] == "crash redo"
    # now that the cell is done and logged, a plain run skips it
    monkeypatch.setattr(sys, "argv", _run_argv(real_tree.evalsets, out))
    run_eval.main()
    captured = capsys.readouterr().out
    assert "0 evaluated" in captured and "1 skipped" in captured
    assert len(_log_records(real_tree.log)) == 3    # log untouched


@pytest.mark.parametrize("field,value", [
    ("system_id", "wtpsplit:sat-3l-sm"),
    ("lang", "tr"),
    ("dataset", "opus100"),
    ("variant", "corrupted"),
    ("evalset_sha256", "0" * 64),
    ("exclude_every_k", 5),
    ("block_size", 20),
])
def test_existing_cell_mismatch_refused(tmp_path, monkeypatch, real_tree,
                                        field, value):
    """An existing cell JSON is skipped only if system_id, cell,
    evalset_sha256, exclude_every_k and block_size all match; any mismatch
    is an error naming the field."""
    out = tmp_path / "out"
    cpath = _write_valid_cell(real_tree, out)
    doc = fe.load_cell_json(cpath)
    doc[field] = value
    fe.atomic_write_json(cpath, doc)
    monkeypatch.setattr(sys, "argv", _run_argv(real_tree.evalsets, out))
    with pytest.raises(SystemExit) as ei:
        run_eval.main()
    assert f"'{field}'" in str(ei.value)
    assert "REFUSING to reuse the existing cell JSON" in str(ei.value)
    assert "--rerun-reason" in str(ei.value)
    # nothing was evaluated and the log was not touched
    assert not real_tree.log.exists()


def test_real_tree_skip_needs_done_line(tmp_path, monkeypatch, real_tree,
                                        capsys):
    """On the real test tree a matching cell JSON is reused only if the
    real log holds a completed (done) entry for it (closes the crash window
    between writing the JSON and logging it)."""
    out = tmp_path / "out"
    key = fe.CellKey("en", "ud", "clean")
    cpath = _write_valid_cell(real_tree, out)
    monkeypatch.setattr(sys, "argv", _run_argv(real_tree.evalsets, out))
    with pytest.raises(SystemExit, match="no completed"):
        run_eval.main()
    # once the completion is logged the cell is skipped, not re-evaluated
    fe.log_test_access(real_tree.log, system_id=SYSTEM_ID, spec=SYSTEM,
                       key=key, git_commit="c0", command_line="x",
                       event="done", f1=0.0, output_path=str(cpath))
    monkeypatch.setattr(sys, "argv", _run_argv(real_tree.evalsets, out))
    run_eval.main()
    captured = capsys.readouterr().out
    assert "0 evaluated" in captured and "1 skipped" in captured
    # --rerun-reason re-evaluates even a valid, logged cell JSON, and the
    # earlier result is kept (never deleted) under a non-.json name
    old_bytes = cpath.read_bytes()
    monkeypatch.setattr(sys, "argv",
                        _run_argv(real_tree.evalsets, out,
                                  extra=("--rerun-reason", "refresh")))
    run_eval.main()
    captured = capsys.readouterr().out
    assert "1 evaluated" in captured and "0 skipped" in captured
    recs = _log_records(real_tree.log)
    assert [r["event"] for r in recs] == ["done", "start", "done"]
    assert recs[1]["rerun_reason"] == "refresh"
    kept = sorted(cpath.parent.glob(cpath.name + ".superseded-*"))
    assert len(kept) == 1 and kept[0].read_bytes() == old_bytes
    assert cpath.is_file() and cpath.read_bytes() != old_bytes
    # readers that glob '*.json' see only the current result
    assert sorted(cpath.parent.glob("*.json")) == [cpath]
    # a second rerun keeps both earlier results
    monkeypatch.setattr(sys, "argv",
                        _run_argv(real_tree.evalsets, out,
                                  extra=("--rerun-reason", "again")))
    run_eval.main()
    assert len(list(cpath.parent.glob(cpath.name + ".superseded-*"))) == 2


# ---------------------------------------------------------------------------
# M3: compare-time provenance
# ---------------------------------------------------------------------------

A2 = "wtpsplit:sat-1l-sm"
B2 = "fastsat:sat-1l-sm:s64:fp32"


def _cell_doc(system_id, lang, dataset="ud", variant="clean", n_blocks=3,
              seed=0, threshold=0.25, git_commit="c" * 40, blocks=None,
              n_sentences=None, evalset_sha=None):
    """A plausible cell JSON; f1 is always consistent with the blocks."""
    rng = np.random.default_rng(seed)
    if blocks is None:
        blocks = []
        for b in range(n_blocks):
            blocks.append({"block": b, "first_sentence": b * fe.BLOCK_SIZE,
                           "n_sentences": fe.BLOCK_SIZE,
                           "tp": int(rng.integers(4, 15)),
                           "fp": int(rng.integers(0, 5)),
                           "fn": int(rng.integers(0, 5))})
    tp = sum(b["tp"] for b in blocks)
    fp = sum(b["fp"] for b in blocks)
    fn = sum(b["fn"] for b in blocks)
    if n_sentences is None:
        n_sentences = sum(b["n_sentences"] for b in blocks)
    if evalset_sha is None:
        evalset_sha = hashlib.sha256(
            f"{lang}/{dataset}/{variant}".encode()).hexdigest()
    return {
        "system": system_id, "system_id": system_id,
        "lang": lang, "dataset": dataset, "variant": variant,
        "threshold": threshold, "n_sentences": n_sentences,
        "n_chars": 100 * len(blocks),
        "f1": fe.f1_from_counts(tp, fp, fn),
        "precision": 0.5, "recall": 0.5, "seconds": 1.0,
        "exclude_every_k": fe.EXCLUDE_K, "block_size": fe.BLOCK_SIZE,
        "evalset_sha256": evalset_sha, "git_commit": git_commit,
        "model_files": {}, "predicted_offsets": [], "blocks": blocks,
    }


def _write_cmp_cell(root, system_id, doc, at=None):
    """Write a cell JSON; `at` (lang, dataset, variant) overrides the path
    (for path-mismatch tests the doc may claim a different cell)."""
    lang, dataset, variant = at or (doc["lang"], doc["dataset"],
                                    doc["variant"])
    fe.atomic_write_json(
        fe.cell_path(root, system_id, fe.CellKey(lang, dataset, variant)),
        doc)


def _write_pair(root, a=A2, b=B2, langs=("en", "tr"), variant="clean",
                seed=0):
    """Identical cells for A and B (same seed): a deterministic
    self-comparison with point 0.0 and CI [0.0, 0.0]."""
    for lang in langs:
        _write_cmp_cell(root, a, _cell_doc(a, lang, variant=variant,
                                           seed=seed))
        _write_cmp_cell(root, b, _cell_doc(b, lang, variant=variant,
                                           seed=seed))


def _compare_argv(root, a=A2, b=B2, langs=("en", "tr"), variants=("clean",),
                  extra=()):
    return ["compare.py", "--a", a, "--b", b,
            "--results-root", str(root), "--split", "test",
            "--langs", *langs, "--datasets", "ud",
            "--variants", *variants, "--n", "50", "--seed", "0",
            "--out", str(root / "cmp.json"), *extra]


def test_compare_refuses_system_id_mismatch(tmp_path, monkeypatch):
    _write_pair(tmp_path)
    # a cell JSON of another system placed under A's directory
    _write_cmp_cell(tmp_path, A2, _cell_doc(B2, "en"))
    monkeypatch.setattr(sys, "argv", _compare_argv(tmp_path))
    with pytest.raises(SystemExit, match="'system_id'"):
        compare.main()


@pytest.mark.parametrize("field,doc_value", [
    ("lang", "tr"), ("dataset", "opus100"), ("variant", "corrupted"),
])
def test_compare_refuses_path_mismatch(tmp_path, monkeypatch, field,
                                       doc_value):
    """lang/dataset/variant of the doc must equal the path it is read
    from."""
    _write_pair(tmp_path)
    doc = _cell_doc(A2, doc_value if field == "lang" else "en")
    if field != "lang":
        doc[field] = doc_value
    _write_cmp_cell(tmp_path, A2, doc, at=("en", "ud", "clean"))
    monkeypatch.setattr(sys, "argv", _compare_argv(tmp_path))
    with pytest.raises(SystemExit, match=f"'{field}'"):
        compare.main()


@pytest.mark.parametrize("field,value", [
    ("exclude_every_k", 5), ("block_size", 20),
])
def test_compare_refuses_protocol_mismatch(tmp_path, monkeypatch, field,
                                           value):
    """The bootstrap protocol (the official mask, blocks of 10 gold
    sentences) is part of the provenance."""
    _write_pair(tmp_path)
    cpath = fe.cell_path(tmp_path, A2, fe.CellKey("en", "ud", "clean"))
    doc = fe.load_cell_json(cpath)
    doc[field] = value
    fe.atomic_write_json(cpath, doc)
    monkeypatch.setattr(sys, "argv", _compare_argv(tmp_path))
    with pytest.raises(SystemExit, match=field):
        compare.main()


def test_compare_refuses_evalset_sha_mismatch(tmp_path, monkeypatch):
    """A and B must have been evaluated on the same evalset build."""
    _write_pair(tmp_path)
    cpath = fe.cell_path(tmp_path, B2, fe.CellKey("en", "ud", "clean"))
    doc = fe.load_cell_json(cpath)
    doc["evalset_sha256"] = "d" * 64
    fe.atomic_write_json(cpath, doc)
    monkeypatch.setattr(sys, "argv", _compare_argv(tmp_path))
    with pytest.raises(SystemExit, match="evalset_sha256.*differs"):
        compare.main()


def test_compare_refuses_n_blocks_mismatch(tmp_path, monkeypatch):
    _write_pair(tmp_path)
    # B's en cell: one 30-sentence block instead of three 10-sentence
    # blocks (same counts, same f1 -- only the block split differs)
    _write_cmp_cell(tmp_path, B2, _cell_doc(
        B2, "en", blocks=[{"block": 0, "first_sentence": 0,
                           "n_sentences": 30, "tp": 12, "fp": 3, "fn": 3}]))
    monkeypatch.setattr(sys, "argv", _compare_argv(tmp_path))
    with pytest.raises(SystemExit, match="n_blocks.*differs"):
        compare.main()


def test_compare_refuses_n_sentences_mismatch(tmp_path, monkeypatch):
    _write_pair(tmp_path)
    doc = _cell_doc(B2, "en")            # same blocks, different gold count
    doc["n_sentences"] = 25
    _write_cmp_cell(tmp_path, B2, doc)
    monkeypatch.setattr(sys, "argv", _compare_argv(tmp_path))
    with pytest.raises(SystemExit, match="n_sentences.*differs"):
        compare.main()


def test_compare_refuses_mixed_thresholds(tmp_path, monkeypatch):
    """One threshold per system across all its cells: a partial rerun after
    editing student.json must not leave mixed-threshold cells."""
    _write_pair(tmp_path)
    cpath = fe.cell_path(tmp_path, A2, fe.CellKey("tr", "ud", "clean"))
    doc = fe.load_cell_json(cpath)
    doc["threshold"] = 0.5
    fe.atomic_write_json(cpath, doc)
    monkeypatch.setattr(sys, "argv", _compare_argv(tmp_path))
    with pytest.raises(SystemExit, match="different thresholds"):
        compare.main()
    assert not (tmp_path / "cmp.json").exists()


def test_compare_routed_system_thresholds(tmp_path, monkeypatch):
    """D45/D46: a routed system's cells carry the chosen model's
    threshold; one threshold map per system, each cell's threshold must
    match its model's, and a second map is refused."""
    _write_pair(tmp_path)
    tmap = {"clean": 0.35, "unpunct": 0.15}
    for lang, ch in (("en", "clean"), ("tr", "unpunct")):
        cpath = fe.cell_path(tmp_path, A2, fe.CellKey(lang, "ud", "clean"))
        doc = fe.load_cell_json(cpath)
        doc["threshold"] = tmap[ch]
        doc["routed"] = {"chosen_model": ch, "thresholds": dict(tmap)}
        fe.atomic_write_json(cpath, doc)
    monkeypatch.setattr(sys, "argv", _compare_argv(tmp_path))
    compare.main()
    out = json.loads((tmp_path / "cmp.json").read_text())
    assert out["provenance"][A2]["threshold"] == tmap
    # a cell whose threshold is not its model's
    cpath = fe.cell_path(tmp_path, A2, fe.CellKey("tr", "ud", "clean"))
    doc = fe.load_cell_json(cpath)
    doc["threshold"] = 0.35
    fe.atomic_write_json(cpath, doc)
    with pytest.raises(SystemExit, match="routed model"):
        compare.main()
    # two threshold maps
    doc["threshold"] = 0.2
    doc["routed"]["thresholds"] = {"clean": 0.35, "unpunct": 0.2}
    fe.atomic_write_json(cpath, doc)
    with pytest.raises(SystemExit, match="threshold maps"):
        compare.main()


# ---------------------------------------------------------------------------
# M4 + minors: compared languages, claim, seeds
# ---------------------------------------------------------------------------

def test_partial_language_grid_error_and_allow_partial(tmp_path, monkeypatch):
    """M4: the compared language list comes from the grid; if it differs
    from --langs the run is refused unless --allow-partial, and the output
    then carries the compared count and list and a partial flag."""
    _write_pair(tmp_path, langs=("en", "tr"))
    monkeypatch.setattr(sys, "argv",
                        _compare_argv(tmp_path, langs=("en", "tr", "de",
                                                       "fr")))
    with pytest.raises(SystemExit, match="only 2 of the 4 requested"):
        compare.main()
    assert not (tmp_path / "cmp.json").exists()
    # --allow-partial: honest output, never the requested count
    monkeypatch.setattr(sys, "argv",
                        _compare_argv(tmp_path, langs=("en", "tr", "de",
                                                       "fr"),
                                      extra=("--allow-partial",)))
    compare.main()
    doc = json.loads((tmp_path / "cmp.json").read_text())
    assert doc["partial"] is True
    assert doc["compared_langs"] == ["en", "tr"]
    assert doc["n_compared_langs"] == 2
    assert doc["langs"] == ["en", "tr", "de", "fr"]
    md = (tmp_path / "cmp.md").read_text()
    assert "2 languages compared" in md
    assert "were compared: en, tr" in md     # the compared list is printed
    assert "4 languages compared" not in md


def test_claim_null_with_one_variant(tmp_path, monkeypatch):
    """No overall claim unless BOTH clean and corrupted are compared."""
    _write_pair(tmp_path)
    monkeypatch.setattr(sys, "argv",
                        _compare_argv(tmp_path, variants=("clean",)))
    compare.main()
    doc = json.loads((tmp_path / "cmp.json").read_text())
    assert doc["claim"] is None
    assert doc["variants"]["clean"]["verdict"] == "NON-INFERIOR"
    md = (tmp_path / "cmp.md").read_text()
    assert "Overall claim: none" in md
    assert "NON-INFERIOR" in md              # the per-variant verdict stays


def test_claim_non_inferior_and_not_shown(tmp_path, monkeypatch):
    """With both variants the claim is the conjunction: NON-INFERIOR when
    both pass, NOT SHOWN otherwise."""
    _write_pair(tmp_path, variant="clean")
    _write_pair(tmp_path, variant="corrupted")
    monkeypatch.setattr(sys, "argv",
                        _compare_argv(tmp_path,
                                      variants=("clean", "corrupted")))
    compare.main()
    doc = json.loads((tmp_path / "cmp.json").read_text())
    assert doc["claim"] == "NON-INFERIOR"
    assert "**Overall claim: NON-INFERIOR**" in (tmp_path / "cmp.md").read_text()
    # failing the clean margin turns the claim into NOT SHOWN
    monkeypatch.setattr(sys, "argv",
                        _compare_argv(tmp_path,
                                      variants=("clean", "corrupted"),
                                      extra=("--margin-clean", "5")))
    compare.main()
    doc = json.loads((tmp_path / "cmp.json").read_text())
    assert doc["variants"]["clean"]["verdict"] == "NOT NON-INFERIOR"
    assert doc["claim"] == "NOT SHOWN"
    assert "**Overall claim: NOT SHOWN**" in (tmp_path / "cmp.md").read_text()


def test_per_variant_bootstrap_seeds_and_provenance(tmp_path, monkeypatch):
    """The bootstrap seed per variant is --seed + the variant's index in
    (clean, corrupted) and is recorded; the output JSON records the sorted
    git commits and the threshold per system."""
    _write_pair(tmp_path, variant="clean")
    _write_pair(tmp_path, variant="corrupted")
    monkeypatch.setattr(sys, "argv",
                        ["compare.py", "--a", A2, "--b", B2,
                         "--results-root", str(tmp_path), "--split", "test",
                         "--langs", "en", "tr", "--datasets", "ud",
                         "--variants", "clean", "corrupted",
                         "--n", "50", "--seed", "7",
                         "--out", str(tmp_path / "cmp.json")])
    compare.main()
    doc = json.loads((tmp_path / "cmp.json").read_text())
    assert doc["seed"] == 7
    assert doc["variants"]["clean"]["seed"] == 7      # 7 + 0
    assert doc["variants"]["corrupted"]["seed"] == 8  # 7 + 1
    assert doc["provenance"][A2]["git_commits"] == ["c" * 40]
    assert doc["provenance"][A2]["threshold"] == 0.25
    assert doc["provenance"][B2]["threshold"] == 0.25
    md = (tmp_path / "cmp.md").read_text()
    assert "seed 7" in md
    assert "percentile 95% CI" in md
    assert "one-sided test at 2.5%" in md


# ---------------------------------------------------------------------------
# minor: PID file race
# ---------------------------------------------------------------------------

def test_pid_file_with_live_process_refuses_start(tmp_path, monkeypatch,
                                                  real_tree):
    out = tmp_path / "out"
    out.mkdir()
    # this very process is alive: the run must refuse to start
    (out / "wtpsplit_sat-1l-sm.pid").write_text(str(os.getpid()))
    monkeypatch.setattr(sys, "argv", _run_argv(real_tree.evalsets, out))
    with pytest.raises(SystemExit, match="another run appears active"):
        run_eval.main()


def test_stale_pid_file_is_replaced_with_log_line(tmp_path, monkeypatch,
                                                  real_tree, capsys):
    out = tmp_path / "out"
    out.mkdir()
    dead = subprocess.Popen(["/bin/true"])
    dead.wait()
    (out / "wtpsplit_sat-1l-sm.pid").write_text(str(dead.pid))
    monkeypatch.setattr(sys, "argv", _run_argv(real_tree.evalsets, out))
    run_eval.main()
    assert "1 evaluated" in capsys.readouterr().out
    runlog = (out / "wtpsplit_sat-1l-sm.run.log").read_text()
    assert "replacing stale PID file" in runlog
    # the run cleaned up its own PID file on exit
    assert not (out / "wtpsplit_sat-1l-sm.pid").exists()
