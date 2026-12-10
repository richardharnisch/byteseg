"""Tests for the one-command reproduction (Q38): the release packaging's
student.json (the threshold-selection record), the packaged-dir-evaluates-
like-the-export guarantee, reproduce.sh's guards (an out-root inside
results/final; the run's own test-access log under <out>), the
committed-cell comparison and the speed-table rows.

Layers (CPU, tiny random-initialised byte students, everything under
pytest tmp_path):

1. the release student.json: the export's record carried verbatim
   (byte-identical), carrying arch/threshold/receptive_field and - when
   the export has one - the D35 threshold-selection record;
   package_model.py also records it in config.json with a source_export
   provenance block;
2. the packaged directory and the export give IDENTICAL boundary offsets
   through the evaluator's own path (final_eval.system_boundary_segmenter,
   the bytestudent:<dir> system of run_eval.py);
3. reproduce.sh's guards: an --out inside results/final is refused
   before anything runs (a reproduction must not write into the
   committed results tree), and a --split dev run refuses an evalsets
   root inside the real test tree;
4. a --split test integration run on a SYNTHETIC evalsets tree: the
   run's own test-access log is written under <out> (start + done lines)
   and the repository's one real log results/final/TEST_LOG.jsonl is
   never appended to; REPRODUCTION.md is written even though the
   main-table comparison honestly fails (the synthetic cells' evalset
   sha256 cannot pair with the committed SaT cells);
5. the committed-cell comparison (per-cell F1 difference, cells
   identical to 4 decimals, macro difference) on a synthetic committed
   tree, and the honest compared-with-NOTHING note when no export's
   sha256 matches;
6. the speed-table rows with a STUBBED timer (run_timing.py is never
   executed by these tests): the student timing JSONs are planted under
   <out>/timing and the committed optimized SaT records of a fake
   timing_d31 directory, including the machine warning;
7. one end-to-end --split dev run on the real devsets (in git; the only
   real data these tests read - dev, never test), skipped when the
   devsets tree is absent.
"""
from __future__ import annotations

import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import pytest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "release"))

TORCH_THREADS = 1           # conftest pins torch to this for this file

from microsplit import byte_student as bs  # noqa: E402
from microsplit import final_eval as fe  # noqa: E402
import reproduce_report as rr  # noqa: E402

EXPORT_SCRIPT = ROOT / "scripts" / "student" / "export_byte_student.py"
PACKAGER = ROOT / "scripts" / "release" / "package_model.py"
REPRODUCE = ROOT / "scripts" / "release" / "reproduce.sh"
REAL_TEST_LOG = ROOT / "results" / "final" / "TEST_LOG.jsonl"
DEVSETS = ROOT / "data" / "sateval" / "devsets"

DILATIONS = (1, 2, 4, 8, 16)
RF = 63

SAMPLE_TEXTS = [
    "Hello world. This is a test! 你好世界。",
    "東京は晴れです。明日は寒くなります。これはテストです。",
    "मौसम अच्छा है। यह एक परीक्षण है। क्या आप ठीक हैं?",
    "One.\nTwo.\n\nThree. \n Four.\r\nFive.\n",
    "no boundary candidate at all",
    "Alpha beta. 你好世界。स्वागत है। สวัสดีครับ مرحبا. Doc one. " * 8,
]

THRESHOLD_SELECTION = {
    "rule": "D35: argmax over the grid of mean(clean macro, sacrene "
            "macro) on the dev cells of all benchmark languages; "
            "ties -> higher threshold",
    "sweep": "results/fake/threshold_sweep.json",
    "mean": 0.5,
    "clean": 0.7,
    "sacrene": 0.3,
}


# ---------------------------------------------------------------------------
# fixtures: tiny byte student -> export -> release package
# ---------------------------------------------------------------------------

def _run(cmd, env=None) -> subprocess.CompletedProcess:
    r = subprocess.run([str(c) for c in cmd], capture_output=True,
                       text=True, env=env)
    assert r.returncode == 0, \
        f"{' '.join(str(c) for c in cmd)}\n{r.stdout}\n{r.stderr}"
    return r


@pytest.fixture(scope="session")
def tiny(tmp_path_factory):
    """A tiny byte student: checkpoint -> export_byte_student.py export
    -> package_model.py --byte-student-dir release directory (fp32)."""
    base = tmp_path_factory.mktemp("q38") / "tiny"
    base.mkdir()
    cfg = bs.ByteStudentConfig(name="byte_q38_tiny", dim=16, width=24,
                              dilations=DILATIONS, variant="res")
    model = bs.build_model(cfg, seed=0).eval()
    ckpt = base / "best.pt"
    bs.save_checkpoint(model, cfg, ckpt, threshold=0.5)
    export = base / "export"
    _run([sys.executable, EXPORT_SCRIPT, ckpt, export, "--threads", "1"])
    pkg = base / "pkg"
    _run([sys.executable, PACKAGER, "--byte-student-dir", export,
          "--out", pkg])
    return {"ckpt": ckpt, "export": export, "pkg": pkg, "base": base}


def _sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# 1 + 2. the release student.json and the packaged-dir-equals-export check
# ---------------------------------------------------------------------------

def test_packaged_dir_evaluates_exactly_like_the_export(tiny):
    """The packaged release directory and the export it came from give
    IDENTICAL boundary offsets through the evaluator's own path
    (final_eval.system_boundary_segmenter, what run_eval.py's
    bytestudent:<dir> system runs), on a few sample texts (CPU, small)."""
    seg_pkg = fe.system_boundary_segmenter(
        fe.parse_system(f"bytestudent:{tiny['pkg']}"), threads=1)
    seg_exp = fe.system_boundary_segmenter(
        fe.parse_system(f"bytestudent:{tiny['export']}"), threads=1)
    spec = fe.parse_system(f"bytestudent:{tiny['pkg']}")
    assert spec.threshold == 0.5
    for text in SAMPLE_TEXTS:
        assert seg_pkg(text) == seg_exp(text), text[:40]


def test_release_student_json_is_the_export_record_verbatim(tiny):
    """The release student.json is the export's own record, byte-identical:
    arch, threshold, receptive_field, threshold_source - everything the
    evaluator reads - travel unchanged from the export."""
    assert (tiny["pkg"] / "student.json").read_bytes() == \
        (tiny["export"] / "student.json").read_bytes()
    doc = json.loads((tiny["pkg"] / "student.json").read_text(encoding="utf-8"))
    for key in ("kind", "name", "arch", "receptive_field", "threshold",
                "variant", "sha256"):
        assert key in doc, key


def test_release_carries_the_threshold_selection_record(tiny, tmp_path):
    """A D35 export (student.json with threshold_selection /
    threshold_exported, as apply_threshold.py writes) packages into a
    release whose student.json carries the record verbatim and whose
    config.json records it too, with the source_export provenance."""
    export = tmp_path / "export-d35"
    shutil.copytree(tiny["export"], export)
    doc = json.loads((export / "student.json").read_text(encoding="utf-8"))
    doc["threshold"] = 0.55
    doc["threshold_exported"] = 0.55
    doc["threshold_selection"] = dict(THRESHOLD_SELECTION)
    (export / "student.json").write_text(
        json.dumps(doc, indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8")
    pkg = tmp_path / "pkg-d35"
    _run([sys.executable, PACKAGER, "--byte-student-dir", export,
          "--out", pkg])

    # the release student.json: the export's record, byte-identical, so
    # bytestudent:<release> evaluates at the exported threshold
    assert (pkg / "student.json").read_bytes() == \
        (export / "student.json").read_bytes()
    rel = json.loads((pkg / "student.json").read_text(encoding="utf-8"))
    assert rel["threshold"] == 0.55
    assert rel["threshold_selection"] == THRESHOLD_SELECTION
    spec = fe.parse_system(f"bytestudent:{pkg}")
    assert spec.threshold == 0.55

    cfg = json.loads((pkg / "config.json").read_text(encoding="utf-8"))
    assert cfg["threshold"] == 0.55
    assert cfg["threshold_selection"] == THRESHOLD_SELECTION
    assert cfg["threshold_exported"] == 0.55
    assert cfg["source_export"]["dir"] == str(export)
    assert cfg["source_export"]["name"] == export.name
    assert cfg["source_export"]["model_file"] == "model.onnx"
    assert cfg["source_export"]["student_json"]["sha256"] == \
        _sha(export / "student.json")
    assert cfg["packaged_at"]
    assert cfg["files"]["student.json"]["sha256"] == \
        _sha(export / "student.json")
    # the model card names the record and the source export
    card = (pkg / "README.md").read_text(encoding="utf-8")
    assert "threshold selection record" in card
    assert str(export) in card


def test_threshold_override_agrees_between_evaluator_and_config(tiny,
                                                                 tmp_path):
    """--threshold rewrites threshold/threshold_source in the written
    student.json: the evaluator (student.json) and the CLI package
    (config.json) cannot disagree."""
    pkg = tmp_path / "pkg-thr"
    _run([sys.executable, PACKAGER, "--byte-student-dir", tiny["export"],
          "--out", pkg, "--threshold", "0.7"])
    rel = json.loads((pkg / "student.json").read_text(encoding="utf-8"))
    cfg = json.loads((pkg / "config.json").read_text(encoding="utf-8"))
    assert rel["threshold"] == cfg["threshold"] == 0.7
    assert "argument" in rel["threshold_source"]
    assert fe.parse_system(f"bytestudent:{pkg}").threshold == 0.7


# ---------------------------------------------------------------------------
# 3. reproduce.sh guards
# ---------------------------------------------------------------------------

def _reproduce_env():
    return dict(os.environ, PYTHON=sys.executable,
                 OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")


def _bash_reproduce(model, *extra, expect_ok=None):
    r = subprocess.run(["bash", str(REPRODUCE), str(model), *extra],
                       capture_output=True, text=True,
                       env=_reproduce_env(), cwd=str(ROOT))
    if expect_ok is not None:
        assert (r.returncode == 0) == expect_ok, \
            f"rc={r.returncode}\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}"
    return r


def test_reproduce_refuses_an_out_root_inside_results_final(tiny):
    """--out inside results/final is refused before anything runs: a
    reproduction must never write into the committed results tree (and
    run_eval's default test log of an out-root there would be the ONE
    real log).  Nothing is created."""
    bad = ROOT / "results" / "final" / "q38-reproduce-refused"
    deep = ROOT / "results" / "final" / "dev" / "q38-reproduce-refused"
    for out in (bad, deep):
        r = _bash_reproduce(tiny["pkg"], "--out", str(out),
                            "--skip-speed", "--langs", "en")
        assert r.returncode != 0
        assert "results/final" in (r.stdout + r.stderr)
        assert "REFUSING" in (r.stdout + r.stderr)
    assert not bad.exists() and not deep.exists()
    # the dev split refuses it too (the guard is split-independent)
    r = _bash_reproduce(tiny["pkg"], "--out", str(bad), "--skip-speed",
                        "--split", "dev", "--langs", "en")
    assert r.returncode != 0
    assert not bad.exists()


def test_preflight_refuses_broken_releases(tiny, tmp_path):
    """preflight (reproduce_report.py) refuses a missing release, a
    tampered model.onnx (sha256 mismatch) and --split dev on the real
    test tree, without touching anything."""
    # missing directory
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "release" /
                                            "reproduce_report.py"),
                        "preflight", "--model-dir",
                        str(tmp_path / "no-such-release")],
                       capture_output=True, text=True,
                       env=_reproduce_env())
    assert r.returncode != 0 and "REFUSING" in r.stderr

    # tampered model.onnx: student.json's sha256 map no longer matches
    bad = tmp_path / "tampered"
    shutil.copytree(tiny["pkg"], bad)
    with open(bad / "model.onnx", "ab") as f:
        f.write(b"tamper")
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "release" /
                                            "reproduce_report.py"),
                        "preflight", "--model-dir", str(bad)],
                       capture_output=True, text=True,
                       env=_reproduce_env())
    assert r.returncode != 0
    assert "sha256" in r.stderr and "REFUSING" in r.stderr

    # --split dev must not read the real test tree
    if (ROOT / "data" / "sateval" / "evalsets").is_dir():
        r = subprocess.run([sys.executable,
                            str(ROOT / "scripts" / "release" /
                                "reproduce_report.py"),
                            "preflight", "--model-dir", str(tiny["pkg"]),
                            "--split", "dev", "--evalsets-root",
                            str(ROOT / "data" / "sateval" / "evalsets")],
                           capture_output=True, text=True,
                           env=_reproduce_env())
        assert r.returncode != 0
        assert "real test tree" in r.stderr


def _kv_of_preflight(stdout: str) -> dict:
    """preflight prints shlex-quoted KEY=VALUE lines (reproduce.sh evals
    them); undo the quoting for the assertions."""
    out = {}
    for line in stdout.strip().splitlines():
        key, value = line.split("=", 1)
        out[key] = " ".join(shlex.split(value))
    return out


def test_preflight_prints_canonical_parameters(tiny):
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "release" /
                                            "reproduce_report.py"),
                        "preflight", "--model-dir", str(tiny["pkg"]),
                        "--split", "dev", "--langs", "en de",
                        "--threads-list", "1 4"],
                       capture_output=True, text=True,
                       env=_reproduce_env())
    assert r.returncode == 0, r.stderr
    kv = _kv_of_preflight(r.stdout)
    assert kv["VARIANTS"] == "clean sacrene"
    assert kv["DATASETS"] == "ud opus100 ersatz"
    assert kv["LANGS"] == "en de"
    assert kv["LANGS_ARG"] == "en de"
    assert kv["ALIAS"] == "" and kv["TEST_LOG"] == ""
    assert kv["MODEL_NAME"] == tiny["pkg"].name
    assert kv["MODEL_SHA"] == _sha(tiny["pkg"] / "model.onnx")
    assert kv["SAT_CELLS_DIR"].endswith("results/final/dev/"
                                        "fastsat:sat-3l-sm:s256:fp32")
    # the test split: variants of the main table, alias + own log under out
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "release" /
                                            "reproduce_report.py"),
                        "preflight", "--model-dir", str(tiny["pkg"]),
                        "--out", "/tmp-q38-does-not-exist/repro"],
                       capture_output=True, text=True,
                       env=_reproduce_env())
    assert r.returncode == 0, r.stderr
    kv = _kv_of_preflight(r.stdout)
    assert kv["VARIANTS"] == "clean corrupted"
    assert kv["ALIAS"].endswith("/evalsets")
    assert kv["TEST_LOG"].endswith("/TEST_LOG.jsonl")


# ---------------------------------------------------------------------------
# 4. --split test integration on a SYNTHETIC evalsets tree
# ---------------------------------------------------------------------------

SYNTH_SENTENCES = ["Dr. Smith went to Washington.",
                  "He arrived on Jan. 5th, 2020.",
                  "It was cold."]


def _synth_evalsets(root: Path) -> Path:
    for name in ("ud.jsonl", "ud-corrupted-asr-sacrene.jsonl"):
        d = root / "en"
        d.mkdir(parents=True, exist_ok=True)
        with open(d / name, "w", encoding="utf-8") as f:
            for s in SYNTH_SENTENCES:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
    return root


def test_test_split_writes_its_own_test_access_log(tiny, tmp_path):
    """A --split test run (synthetic evalsets tree in tmp_path, never the
    real one): the run's test-access log is written under <out> with one
    start and one done line per cell, the repository's one real log
    results/final/TEST_LOG.jsonl is NOT appended to, the evalsets are
    read through the <out>/evalsets symlink alias, and REPRODUCTION.md
    is written even though the main-table comparison honestly fails
    (the synthetic evalsets cannot pair with the committed SaT cells)."""
    before = REAL_TEST_LOG.read_bytes() if REAL_TEST_LOG.is_file() else b""
    evalsets = _synth_evalsets(tmp_path / "synth-evalsets")
    out = tmp_path / "out"

    r = _bash_reproduce(tiny["pkg"], "--out", str(out), "--split", "test",
                        "--langs", "en", "--evalsets-root", str(evalsets),
                        "--skip-speed")
    assert r.returncode != 0, "the compare step must fail honestly"

    # the run's own test-access log, under <out>: start + done per cell
    log = out / "TEST_LOG.jsonl"
    assert log.is_file(), "the test-access log must be under <out>"
    lines = [json.loads(x) for x in
             log.read_text(encoding="utf-8").splitlines()]
    events = sorted((x["event"], x["cell"]) for x in lines)
    assert ("done", "en/ud__clean") in events
    assert ("start", "en/ud__clean") in events
    assert ("done", "en/ud__corrupted") in events
    assert ("start", "en/ud__corrupted") in events
    assert all(x["system_id"] == f"bytestudent:{tiny['pkg']}" for x in lines)
    assert all(x.get("git_commit") for x in lines)
    assert all(x.get("evalset_sha256") for x in lines)

    # the repository's ONE real log was never appended to
    after = REAL_TEST_LOG.read_bytes()
    assert after.startswith(before)
    assert f"bytestudent:{tiny['pkg']}".encode() not in \
        after[len(before):]

    # the evalsets were read through the alias, same file, same sha256
    alias = out / "evalsets" / "en" / "ud.jsonl"
    assert alias.is_symlink() and \
        os.path.realpath(alias) == str(evalsets / "en" / "ud.jsonl")
    cell = json.loads((out / "cells" / f"bytestudent:{tiny['pkg']}" /
                       "en" / "ud__clean.json").read_text(encoding="utf-8"))
    assert cell["evalset"].startswith(str(out / "evalsets"))
    assert cell["evalset_sha256"] == _sha(evalsets / "en" / "ud.jsonl")
    assert cell["threshold"] == 0.5

    # the report is written and records the honest failures
    report = (out / "REPRODUCTION.md").read_text(encoding="utf-8")
    assert "test-access log of THIS run" in report
    assert "compared with NOTHING" in report       # the tiny sha matches
    assert "FAILED" in report                      # the compare step
    assert "skipped (--skip-speed)" in report


# ---------------------------------------------------------------------------
# 5. the committed-cell comparison (step 2)
# ---------------------------------------------------------------------------

def _cell_doc(sid, lang, ds, var, f1, sha, model_sha):
    return {"system_id": sid, "system": sid, "lang": lang, "dataset": ds,
            "variant": var, "f1": f1, "evalset_sha256": sha,
            "threshold": 0.5, "exclude_every_k": 10, "block_size": 10,
            "model_files": {"/other/machine/export/model.onnx":
                            {"sha256": model_sha}}}


def _fake_repo(tmp_path, model_sha, committed_f1s, repro_f1s):
    """A synthetic repository layout: a phase-1 run export whose
    student.json records model_sha, committed dev cells under
    results/phase1/dev/cells (evaluated from ANOTHER machine's path, so
    the system id cannot be constructed locally), and reproduced cells
    under <out>/cells."""
    repo = tmp_path / "repo"
    export = repo / "results" / "phase1" / "runs" / "byte-tiny" / "export"
    export.mkdir(parents=True)
    (export / "student.json").write_text(json.dumps({
        "kind": "bytestudent", "name": "byte-tiny",
        "arch": {"dim": 16, "width": 24, "dilations": list(DILATIONS)},
        "receptive_field": RF, "threshold": 0.5, "variant": "res",
        "sha256": {"model.onnx": model_sha}}), encoding="utf-8")
    sid = "bytestudent:/other/machine/results/phase1/runs/byte-tiny/export"
    croot = repo / "results" / "phase1" / "dev" / "cells"
    for (lang, ds, var), f1 in committed_f1s.items():
        p = croot / sid / lang / f"{ds}__{var}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(_cell_doc(sid, lang, ds, var, f1, "s" * 64,
                                          model_sha)), encoding="utf-8")
    out = tmp_path / "out"
    rsid = "bytestudent:" + str(tmp_path / "pkg")
    for (lang, ds, var), f1 in repro_f1s.items():
        p = out / "cells" / rsid / lang / f"{ds}__{var}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(_cell_doc(rsid, lang, ds, var, f1, "s" * 64,
                                          model_sha)), encoding="utf-8")
    return repo, sid, out, rsid


def test_committed_cell_comparison_and_export_lookup(tmp_path):
    """Step 2: the sha256 lookup finds the export AND the committed cells
    evaluated from another machine's path; per-cell differences, the
    count identical to 4 decimals and the macro difference come out
    right (one cell perturbed by 0.0002 F1 = 0.02 points is NOT
    identical)."""
    model_sha = "a" * 64
    committed = {("en", "ud", "clean"): 0.900000,
                 ("en", "opus100", "clean"): 0.800000,
                 ("en", "ud", "sacrene"): 0.700000}
    repro = {("en", "ud", "clean"): 0.900000,
             ("en", "opus100", "clean"): 0.800060,   # differs at 4 dp
             ("en", "ud", "sacrene"): 0.700000,
             ("en", "opus100", "sacrene"): 0.600000}  # no committed cell
    repo, sid, out, rsid = _fake_repo(tmp_path, model_sha, committed,
                                      repro)

    exports = rr.find_matching_exports(repo, "dev", model_sha)
    assert [e["name"] for e in exports] == ["byte-tiny"]
    systems = rr.find_committed_systems(repo, "dev", model_sha,
                                        [e["name"] for e in exports])
    assert list(systems) == [sid]
    assert systems[sid]["n_cells"] == 3

    committed_cells = rr.read_grid_cells(systems[sid]["root"], sid,
                                         ["en"], ["ud", "opus100"],
                                         ["clean", "sacrene"])
    repro_cells = rr.read_grid_cells(out / "cells", rsid, ["en"],
                                    ["ud", "opus100"],
                                    ["clean", "sacrene"])
    doc = rr.compare_committed(repro_cells, committed_cells, ["en"],
                               ["ud", "opus100"], ["clean", "sacrene"])
    assert doc["n_compared"] == 3
    assert doc["n_identical_4dp"] == 2
    assert doc["max_abs_diff_points"] == pytest.approx(0.006, abs=1e-9)
    assert doc["committed_only"] == []
    # macro over the common cells, per variant: the clean pairs are
    # (en, ud) [equal] and (en, opus100) [+0.00006 F1], so the per-language
    # mean differs by 0.00003 F1 = 0.003 points
    assert doc["macro_by_variant"]["clean"]["diff_points"] == \
        pytest.approx(0.003, rel=1e-6)
    assert doc["macro_by_variant"]["sacrene"]["diff_points"] == \
        pytest.approx(0.0, abs=1e-12)
    # a row-level check: the perturbed cell is flagged
    row = [r for r in doc["rows"]
           if r["dataset"] == "opus100" and r["variant"] == "clean"][0]
    assert not row["identical_4dp"] and row["diff_points"] > 0


def test_committed_tree_is_chosen_by_threshold():
    """The same model.onnx can live in several committed exports (a D35
    re-thresholded copy): the tree evaluated at the RELEASE's threshold
    is the one compared, even when another tree has more cells."""
    release = {"threshold": 0.6}
    systems = {
        "bytestudent:/m/run/export": {"n_cells": 84, "threshold": 0.6},
        "bytestudent:/m/diag/export-d35": {"n_cells": 200,
                                          "threshold": 0.55},
    }
    sid, matched = rr.choose_committed_system(release, systems)
    assert sid == "bytestudent:/m/run/export" and matched
    # no same-threshold tree: the largest is used and flagged
    sid, matched = rr.choose_committed_system({"threshold": 0.7}, systems)
    assert sid == "bytestudent:/m/diag/export-d35" and not matched


def test_no_matching_export_compares_with_nothing(tmp_path):
    """No committed export records the sha: the comparison says so and
    compares with nothing (that is an honest note, not a failure)."""
    model_sha = "b" * 64
    repo, _sid, out, rsid = _fake_repo(
        tmp_path, model_sha,
        {("en", "ud", "clean"): 0.9}, {("en", "ud", "clean"): 0.9})
    assert rr.find_matching_exports(repo, "dev", "c" * 64) == []
    systems = rr.find_committed_systems(repo, "dev", "c" * 64, [])
    assert systems == {}


# ---------------------------------------------------------------------------
# 6. the speed-table rows (stubbed timer: run_timing.py is never run)
# ---------------------------------------------------------------------------

def _timing_json(cps, machine, kind="bytestudent"):
    return {"chars_per_s_median": cps, "machine": machine,
            "kind": kind, "threads": 1}


def test_speed_rows_with_stubbed_timer(tmp_path):
    """The speed-table rows from planted timing JSONs (the stubbed
    timer): student chars/s at 1 and 4 threads, the speed-up over the
    committed optimized SaT records of timing_d31 at the same thread
    counts, sweep and latency records excluded, and the machine warning
    with both records' machine fields side by side."""
    d31 = tmp_path / "timing_d31"
    d31.mkdir()
    sat_machine = {"nproc": 8, "model_name": "11th Gen Intel(R) Core(TM) "
                   "i7-1195G7 @ 2.90GHz"}
    stu_machine = {"nproc": 16, "model_name": "Fake Repro CPU"}
    (d31 / "fastsat__sat-3l-sm__s256b1int8pc__t1.json").write_text(
        json.dumps(_timing_json(6000.0, sat_machine)), encoding="utf-8")
    # a sweep record with a HIGHER chars/s must be ignored (not the
    # paper's chosen record), and so must a latency record
    (d31 / "sweep__sat-3l-sm__s256b2int8pc__t1.json").write_text(
        json.dumps(_timing_json(9000.0, sat_machine)), encoding="utf-8")
    (d31 / "fastsat__sat-3l-sm__s256b32int8pc__latency__t1.json") \
        .write_text(json.dumps(_timing_json(99.0, sat_machine)),
                    encoding="utf-8")
    (d31 / "fastsat__sat-3l-sm__s256b4int8pc__t4.json").write_text(
        json.dumps(_timing_json(12000.0, sat_machine)), encoding="utf-8")

    out = tmp_path / "out"
    (out / "timing").mkdir(parents=True)
    (out / "timing" / "bytestudent__pkg__fp32__t1.json").write_text(
        json.dumps(_timing_json(60000.0, stu_machine)), encoding="utf-8")
    (out / "timing" / "bytestudent__pkg__fp32__t4.json").write_text(
        json.dumps(_timing_json(120000.0, stu_machine)), encoding="utf-8")

    lines, complete = rr.speed_section(out, [1, 4], "pkg", d31)
    assert complete
    text = "\n".join(lines)
    assert "10.0x" in text                 # 60000/6000 and 120000/12000
    assert "fastsat__sat-3l-sm__s256b1int8pc__t1" in text
    assert "fastsat__sat-3l-sm__s256b4int8pc__t4" in text
    assert "sweep__" not in text          # sweeps are not the record
    assert "Fake Repro CPU" in text and "i7-1195G7" in text
    assert "WARNING" in text and "paper's machine" in text

    # same machine fields: no warning, and the report says they match
    for t, cps in ((1, 60000.0), (4, 120000.0)):
        (out / "timing" / f"bytestudent__pkg__fp32__t{t}.json").write_text(
            json.dumps(_timing_json(cps, sat_machine)), encoding="utf-8")
    lines, complete = rr.speed_section(out, [1, 4], "pkg", d31)
    text = "\n".join(lines)
    assert complete and "WARNING" not in text
    assert "same CPU model and core count" in text

    # a missing student record makes the section incomplete
    (out / "timing" / "bytestudent__pkg__fp32__t4.json").unlink()
    lines, complete = rr.speed_section(out, [1, 4], "pkg", d31)
    assert not complete
    assert any("MISSING" in x for x in lines)


# ---------------------------------------------------------------------------
# 7. end-to-end --split dev run on the real devsets (dev data only)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not DEVSETS.is_dir(), reason=(
    "data/sateval/devsets is not built (SETUP.md); the dev split of the "
    "reproduction reads it"))
def test_dev_reproduction_end_to_end(tiny, tmp_path):
    """The green path on the dev split (real devsets, in git; the only
    real data these tests read): every step runs, REPRODUCTION.md is
    written, the main-table rows (clean + sacrene) come from compare.py
    against the committed SaT dev cells, and step 2 honestly compares
    with nothing (the tiny student matches no committed export)."""
    out = tmp_path / "out"
    r = _bash_reproduce(tiny["pkg"], "--out", str(out), "--split", "dev",
                        "--langs", "en", "--evalsets-root", str(DEVSETS),
                        "--skip-speed", expect_ok=True)

    report = (out / "REPRODUCTION.md").read_text(encoding="utf-8")
    assert "**RESULT: PASS**" in report
    assert "compared with NOTHING" in report
    assert "skipped (--skip-speed)" in report
    # the dev split evaluates the sacrene files, like the committed cells
    assert "| clean |" in report and "| sacrene |" in report
    assert "NON-INFERIOR" in report or "NOT NON-INFERIOR" in report
    # the reproduced cells: en ud + opus100, clean + sacrene
    for name in ("ud__clean.json", "ud__sacrene.json",
                 "opus100__clean.json", "opus100__sacrene.json"):
        cell = json.loads((out / "cells" / f"bytestudent:{tiny['pkg']}" /
                           "en" / name).read_text(encoding="utf-8"))
        assert cell["split"] == "dev"
        assert cell["variant"] == name[:-5].split("__")[1]
        assert cell["evalset_sha256"] == \
            _sha(DEVSETS / "en" / fe.dataset_filename(
                cell["dataset"], cell["variant"]))
    assert "test-access log: none" in report   # dev reads no test data
    assert (out / "compare" / "student_vs_sat.json").is_file()
    # run_eval wrote no test log for the dev split
    assert not (out / "TEST_LOG.jsonl").exists()
    assert r.returncode == 0
