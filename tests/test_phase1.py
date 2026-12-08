"""Tests for Q24: the bytestudent system (deliverable B), the export
script, and the Phase-1 driver's --smoke chain end to end on CPU
(deliverables C/E).

The driver tests build a SYNTHETIC Phase-1 world in tmp_path: corpus
shards + a p1_view.json prefix view, a synthetic UD treebank (en ->
UD_English-GUM with tiny train/dev conllu files), and a synthetic
devsets tree; the labels use label_shard.py's mock engine (the real
teacher needs a GPU + model download - Q24's task allows mock labels for
the smoke chain).  The trainer's D14 dev filter still runs against the
REAL benchmark tree through microsplit.devsets (the sanctioned reader),
exactly as on the desktop.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

PY = sys.executable
ENV = {**os.environ,
       "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
       "TOKENIZERS_PARALLELISM": "false",
       "PHASE1_PY": PY,
       "SAT_CASCADE_ROOT": str(ROOT)}

CELL_SCHEMA_KEYS = {
    "system", "system_id", "lang", "dataset", "variant", "threshold",
    "evalset", "evalset_sha256", "n_sentences", "n_chars", "f1",
    "precision", "recall", "seconds", "exclude_every_k", "block_size",
    "model_files", "predicted_offsets", "blocks", "split", "git_commit",
    "command_line",
}


# ---------------------------------------------------------------- helpers
def make_checkpoint(tmp_path: Path, name="byte-test", threshold=0.4,
                     variant="res") -> Path:
    from microsplit.byte_student import (ByteStudentConfig, build_model,
                                         save_checkpoint)

    cfg = ByteStudentConfig(name=name, dim=16, width=32,
                            dilations=(1, 2, 4, 8, 16, 32, 64),
                            variant=variant, threshold=threshold)
    model = build_model(cfg, seed=0)
    ckpt = tmp_path / "best.pt"
    save_checkpoint(model, cfg, ckpt, threshold=threshold,
                    criterion=0.912345, step=99)
    return ckpt


def export_student(tmp_path: Path, ckpt: Path, out: Path,
                   extra_args=()) -> Path:
    r = subprocess.run(
        [PY, str(ROOT / "scripts/student/export_byte_student.py"),
         str(ckpt), str(out), "--threads", "2", *extra_args],
        cwd=str(ROOT), env=ENV, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    return out


def synthetic_devsets(root: Path, langs=("en", "th")) -> Path:
    """A tiny devsets tree (the dev phase reads it via --evalsets-root)."""
    sents = {
        "en": ["The quick brown fox jumps.", "Pack my box now!",
               "How vexingly quick daft zebras jump?", "Back to work."],
        "th": ["ปลาใหญ่กินปลาเล็ก", "น้ำขึ้นใหม่ได้เสมอ",
               "ทดสอบภาษาไทยไม่มีช่องว่าง"],
    }
    for lang in langs:
        d = root / lang
        d.mkdir(parents=True)
        for ds in ("ud", "opus100"):
            for suffix in ("", "-corrupted-asr-mosesne",
                           "-corrupted-asr-moses",
                           "-corrupted-asr-sacrene"):
                name = f"{ds}{suffix}.jsonl"
                with open(d / name, "w", encoding="utf-8") as f:
                    for s in sents[lang]:
                        f.write(json.dumps(s, ensure_ascii=False) + "\n")
    return root


def synthetic_corpus_view(tmp_path: Path, n_shards=2, docs_per=20,
                          requested_chars=4000) -> Path:
    """Tiny corpus shards (plain jsonl + sidecars) + a p1_view.json."""
    import random

    corpus = tmp_path / "corpus"
    corpus.mkdir(parents=True)
    rng = random.Random(0)
    words = ("the quick brown fox jumps over lazy dog while singing "
             "songs and eating apples under trees near rivers").split()

    def doc():
        out = []
        for _ in range(rng.randint(2, 6)):
            s = " ".join(rng.choice(words)
                        for _ in range(rng.randint(4, 12)))
            out.append(s[0].upper() + s[1:] + ".")
        return " ".join(out)

    shards = []
    for si in range(n_shards):
        recs, chars = [], 0
        for j in range(docs_per):
            t = doc()
            recs.append({"id": f"en-{si:03d}-{j:04d}", "text": t,
                         "n": len(t), "pb": []})
            chars += len(t)
        p = corpus / f"en.fw2-{si:05d}.jsonl"
        with open(p, "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        (corpus / (p.name + ".json")).write_text(json.dumps({
            "shard": p.name, "n_docs": len(recs), "n_chars": chars,
            "closed_at": time.time()}), encoding="utf-8")
        shards.append((p, len(recs), chars))
    view = {
        "written_at_utc": "2026-12-08T00:00:00Z",
        "corpus_dir": str(corpus),
        "requested_chars": requested_chars,
        "p1_languages": ["en"],
        "totals": {"languages_present": 1, "languages_complete": 1,
                   "chars_view": sum(s[2] for s in shards),
                   "docs_view": sum(s[1] for s in shards)},
        "languages": {"en": {
            "lang": "en", "source": "fw2",
            "requested_chars": requested_chars,
            "chars_view": sum(s[2] for s in shards),
            "docs_view": sum(s[1] for s in shards), "complete": True,
            "shards": [{"file": p.name, "docs_total": n, "chars_total": c,
                        "docs_view": n, "chars_view": c}
                       for p, n, c in shards]}},
    }
    path = tmp_path / "p1_view.json"
    path.write_text(json.dumps(view, indent=1), encoding="utf-8")
    return path


def synthetic_ud_treebank(tmp_path: Path, lang="en",
                          treebank="UD_English-GUM",
                          code="en_gum", n=30) -> Path:
    """Tiny train/dev conllu files under a synthetic --ud-root."""
    ud = tmp_path / "ud"
    tb = ud / treebank
    tb.mkdir(parents=True)
    words = ("the quick brown fox jumps over the lazy dog and sings "
             "songs near rivers under trees while eating apples").split()

    def conllu(split: str, count: int) -> Path:
        p = tb / f"{code}-ud-{split}.conllu"
        with open(p, "w", encoding="utf-8") as f:
            for i in range(count):
                n = 6 + (i % 5)
                s = " ".join(words[(i + k) % len(words)]
                            for k in range(n))
                f.write(f"# sent_id = {split}{i}\n")
                f.write(f"# text = {s[0].upper()}{s[1:]}.\n\n")
        return p

    conllu("train", n)
    conllu("dev", max(8, n // 2))
    return ud


def phase1_argv(work: Path, *extra) -> list[str]:
    return ["bash", str(ROOT / "scripts/desktop/phase1.sh"), str(work),
            *extra]


# ------------------------------------------------- B: the system spec
def test_parse_system_bytestudent(tmp_path):
    ckpt = make_checkpoint(tmp_path)
    out = export_student(tmp_path, ckpt, tmp_path / "export")
    from microsplit import final_eval as fe
    s = fe.parse_system(f"bytestudent:{out}")
    assert s.kind == "bytestudent"
    assert s.system_id == f"bytestudent:{out}"
    assert s.threshold == pytest.approx(0.4)
    files = s.model_files()
    assert {Path(f).name for f in files} == {"model.onnx", "student.json"}
    # a wrong spec fails clearly
    with pytest.raises(ValueError):
        fe.parse_system("bytestudent:a:b")
    with pytest.raises(FileNotFoundError):
        fe.parse_system(f"bytestudent:{tmp_path / 'missing'}")
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "model.onnx").write_bytes(b"x")
    (bad / "student.json").write_text(json.dumps(
        {"arch": {"dim": 16, "width": 32, "dilations": [1, 2, 4]},
         "receptive_field": 999, "threshold": 0.5}))
    s2 = fe.parse_system(f"bytestudent:{bad}")
    with pytest.raises(ValueError, match="receptive field"):
        fe.system_boundary_segmenter(s2, threads=2)
    (bad / "student.json").write_text(json.dumps(
        {"arch": {"dim": 16}, "receptive_field": 7, "threshold": 0.5}))
    with pytest.raises(ValueError, match="arch"):
        fe.parse_system(f"bytestudent:{bad}")


def test_bytestudent_segmenter_is_the_studentS3_path(tmp_path):
    """The evaluated system runs through the SAME ONNX inference path as
    the timing harness: StudentS3's predict_proba/boundary_offsets
    (inherited by OnnxByteStudent), then the label-position mapping."""
    import numpy as np

    from microsplit import byte_student as bs
    from microsplit import final_eval as fe
    from microsplit.byte_student import OnnxByteStudent
    from microsplit.model import MicroSplit

    ckpt = make_checkpoint(tmp_path)
    out = export_student(tmp_path, ckpt, tmp_path / "export")
    spec = fe.parse_system(f"bytestudent:{out}")
    seg = fe.system_boundary_segmenter(spec, threads=2)

    doc = json.loads((out / "student.json").read_text())
    model = bs.build_model(bs.ByteStudentConfig(
        name=doc["name"], **doc["arch"], variant=doc["variant"],
        threshold=doc["threshold"]), seed=0)
    student = OnnxByteStudent(MicroSplit(model, threshold=doc["threshold"]),
                              out / "model.onnx", threads=2)
    text = ("今天天气很好。明天会更冷。 The quick brown fox. "
            "ทดสอบภาษาไทยไม่มีช่องว่าง ปลาใหญ่กินปลาเล็ก")
    want = fe.offsets_to_label_positions(text,
                                         student.boundary_offsets(text))
    assert seg(text) == want
    assert len(seg(text)) >= 1


# ------------------------------------------- B: export parity + schema
def test_export_parity_and_student_json(tmp_path):
    ckpt = make_checkpoint(tmp_path, threshold=0.37)
    out = export_student(tmp_path, ckpt, tmp_path / "export")
    doc = json.loads((out / "student.json").read_text(encoding="utf-8"))
    assert doc["arch"] == {"dim": 16, "width": 32,
                           "dilations": [1, 2, 4, 8, 16, 32, 64]}
    assert doc["receptive_field"] == 255
    assert doc["threshold"] == pytest.approx(0.37)
    assert doc["threshold_source"].startswith("checkpoint")
    assert doc["source_checkpoint"]["sha256"] == _sha256(ckpt)
    assert doc["best"] == {"criterion": 0.912345, "step": 99}
    assert doc["parity"]["max_abs_prob_diff"] < 1e-4
    # --threshold overrides and is recorded
    out2 = export_student(tmp_path, ckpt, tmp_path / "export_t",
                          extra_args=["--threshold", "0.9"])
    doc2 = json.loads((out2 / "student.json").read_text())
    assert doc2["threshold"] == pytest.approx(0.9)
    assert doc2["threshold_source"] == "--threshold"
    # the gated variant exports and runs too
    ckpt_g = make_checkpoint(tmp_path, name="byte-gate", variant="gate")
    outg = export_student(tmp_path, ckpt_g, tmp_path / "export_g")
    docg = json.loads((outg / "student.json").read_text())
    assert docg["variant"] == "gate"
    assert docg["parity"]["max_abs_prob_diff"] < 1e-4


def _sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    h.update(Path(path).read_bytes())
    return h.hexdigest()


def test_run_eval_dev_cell_schema_and_compare(tmp_path):
    """run_eval.py --system bytestudent:<dir> --split dev on a synthetic
    dev tree in tmp_path: the cell JSON schema equals the other systems'
    (write_cell_json is common) and compare.py reads the cells."""
    ckpt = make_checkpoint(tmp_path, threshold=0.4)
    a = export_student(tmp_path, ckpt, tmp_path / "a")
    b = export_student(tmp_path, ckpt, tmp_path / "b",
                       extra_args=["--threshold", "0.6"])
    devsets = synthetic_devsets(tmp_path / "devsets")
    out_root = tmp_path / "out"
    for export in (a, b):
        r = subprocess.run(
            [PY, str(ROOT / "scripts/final_eval/run_eval.py"),
             "--system", f"bytestudent:{export}",
             "--langs", "en", "th", "--datasets", "ud", "opus100",
             "--variants", "clean", "mosesne", "moses",
             "--split", "dev", "--evalsets-root", str(devsets),
             "--out-root", str(out_root), "--threads", "2"],
            cwd=str(ROOT), env=ENV, capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
    # the cell tree nests the system id (compare.py resolves cells at
    # <results-root>/<system id>/...), so collect by file name
    cells = sorted(c for c in out_root.rglob("*.json")
                   if c.parent.name == "en"
                   and ("__clean" in c.name or "__moses" in c.name))
    assert len([c for c in cells if "/a/" in str(c)]) == 6
    doc = json.loads(next(
        c for c in cells if "/a/" in str(c) and "ud__clean" in c.name
    ).read_text())
    assert set(doc) >= CELL_SCHEMA_KEYS
    assert doc["system_id"] == f"bytestudent:{a}"
    assert doc["split"] == "dev"
    assert doc["exclude_every_k"] == 10 and doc["block_size"] == 10
    assert {Path(k).name for k in doc["model_files"]} >= \
        {"model.onnx", "student.json"}
    # the variant tokens select the right files
    assert doc["variant"] == "clean"
    assert doc["evalset"].endswith("ud.jsonl")
    moses = json.loads(next(
        c for c in cells if "/a/" in str(c) and "moses" in c.name
    ).read_text())
    assert moses["evalset"].endswith("-corrupted-asr-moses.jsonl")
    mosesne = json.loads(next(
        c for c in cells if "/a/" in str(c) and "mosesne" in c.name
    ).read_text())
    assert mosesne["evalset"].endswith("-corrupted-asr-mosesne.jsonl")

    # compare.py reads the bytestudent cells (paired bootstrap on dev)
    r = subprocess.run(
        [PY, str(ROOT / "scripts/final_eval/compare.py"),
         "--a", f"bytestudent:{a}", "--b", f"bytestudent:{b}",
         "--split", "dev", "--results-root", str(out_root),
         "--langs", "en", "th", "--variants", "clean", "mosesne",
         "--n", "50", "--allow-partial", "--out",
         str(tmp_path / "compare.json")],
        cwd=str(ROOT), env=ENV, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    cdoc = json.loads((tmp_path / "compare.json").read_text())
    assert set(cdoc["variants"]) == {"clean", "mosesne"}
    assert cdoc["variants"]["clean"]["verdict"] in (
        "NON-INFERIOR", "NOT NON-INFERIOR")


# ------------------------------------------------ C: the driver smoke
def _run_driver(work: Path, *extra, timeout=280):
    return subprocess.run(phase1_argv(work, *extra), cwd=str(ROOT),
                          env=ENV, capture_output=True, text=True,
                          timeout=timeout)


def test_phase1_smoke_chain_end_to_end(tmp_path):
    """The whole chain on CPU in minutes: label (mock) -> data -> train
    -> dev -> stage, with markers, an EXIT line, a memory log, and a
    staged directory that holds the results but no corpus text."""
    view = synthetic_corpus_view(tmp_path)
    ud = synthetic_ud_treebank(tmp_path)
    devsets = synthetic_devsets(tmp_path / "devsets", langs=("en",))
    work = tmp_path / "work"
    r = _run_driver(work, "--smoke", "--langs", "en",
                    "--p1-view", str(view), "--ud-root", str(ud),
                    "--devsets-root", str(devsets))
    assert r.returncode == 0, r.stdout + r.stderr
    driver_log = (work / "driver.log").read_text()
    assert "EXIT rc=0" in driver_log
    assert "[label] done" in driver_log and "[train] done" in driver_log
    assert "[dev] done" in driver_log and "[stage] done" in driver_log
    for phase in ("label", "data", "train", "dev", "stage"):
        assert (work / "state" / f"phase_{phase}.done").is_file()
    # the memory monitor logged
    mem = (work / "mem.log").read_text().strip().splitlines()
    assert len(mem) >= 2
    assert len(mem[0].split("\t")) == 5
    # labels: cut shards next to their targets, verified stores
    marker = json.loads(
        (work / "state/label/sat-3l-sm/en/000.done").read_text())
    cut = Path(marker["cut"])
    assert cut.is_file() and (Path(marker["targets"]) /
                              "meta.json").is_file()
    assert cut.with_name(cut.name + ".json").is_file()
    # data JSON + manifest with sha256 of every input
    data = json.loads((work / "data/sat-3l-sm.data.json").read_text())
    assert data["web"][0]["lang"] == "en"
    assert data["gold"][0]["files"], "gold train conllu referenced"
    manifest = json.loads(
        (work / "data/sat-3l-sm.manifest.json").read_text())
    assert all(i.get("sha256") for i in manifest["inputs"])
    # the trained run exported a bytestudent dir with a parity record
    export = work / "runs/smoke/export"
    doc = json.loads((export / "student.json").read_text())
    assert doc["parity"]["max_abs_prob_diff"] < 1e-4
    # dev cells for the run + the candidate-recall record
    cells = list((work / "dev/cells").rglob("*.json"))
    assert any(c.name == "ud__clean.json" for c in cells)
    # D19: the driver's default corrupted variant is sacrene
    assert any(c.name == "opus100__sacrene.json" for c in cells)
    recall = json.loads((work / "dev/candidate_recall.json").read_text())
    assert recall["records"]
    # the staged dir: results but no corpus text and no last.pt
    stage = work / "stage/phase1"
    assert (stage / "runs/smoke/best.pt").is_file()
    assert (stage / "runs/smoke/export/model.onnx").is_file()
    assert (stage / "data/sat-3l-sm.manifest.json").is_file()
    assert (stage / "dev/candidate_recall.json").is_file()
    assert not list(stage.rglob("last.pt"))
    # no corpus text and no target arrays: the cut shards and their
    # probs.u8 stay on the desktop (the .jsonl files under runs/ are the
    # trainer's own logs)
    assert not list(stage.rglob("cuts/**/*")) or \
        not [p for p in stage.rglob("cuts/**/*")
             if p.suffix == ".jsonl"]
    assert not list(stage.rglob("*.targets/probs.u8"))
    # re-running skips every phase (resumable, markers present)
    r2 = _run_driver(work, "--smoke", "--langs", "en",
                     "--p1-view", str(view), "--ud-root", str(ud),
                     "--devsets-root", str(devsets))
    assert r2.returncode == 0, r2.stdout + r2.stderr
    assert "EXIT rc=0" in (work / "driver.log").read_text()
    assert "[label] skip (done)" in r2.stderr


def test_phase1_resume_after_killed_label_phase(tmp_path):
    """Kill the driver mid-label (SIGKILL to its process group, started by
    this test); the re-run must skip the finished units, label the rest,
    and complete the chain."""
    view = synthetic_corpus_view(tmp_path, n_shards=2, docs_per=20,
                                 requested_chars=10 ** 9)
    ud = synthetic_ud_treebank(tmp_path)
    devsets = synthetic_devsets(tmp_path / "devsets", langs=("en",))
    work = tmp_path / "work"
    label_state = work / "state/label/sat-3l-sm/en"
    env = {**ENV, "PHASE1_SMOKE_STEPS": "6",
           "PHASE1_SMOKE_EVAL_EVERY": "6",
           "PHASE1_SMOKE_SAVE_EVERY": "6"}
    proc = subprocess.Popen(
        phase1_argv(work, "--smoke", "--langs", "en",
                    "--label-chars", str(10 ** 9),
                    "--p1-view", str(view), "--ud-root", str(ud),
                    "--devsets-root", str(devsets)),
        cwd=str(ROOT), env=env, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        # wait until the FIRST label unit finished (mid-phase: the second
        # unit is not done yet)
        deadline = time.time() + 120
        while time.time() < deadline:
            if (label_state / "000.done").is_file():
                break
            if proc.poll() is not None:
                pytest.fail("driver finished before the kill: "
                            + (proc.stderr.read() if proc.stderr else ""))
            time.sleep(0.2)
        assert (label_state / "000.done").is_file()
        assert not (work / "state/phase_label.done").is_file(), \
            "the kill must land mid-phase"
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=30)
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=30)
    # mid-phase kill: some units done, no phase marker, a stale pid file
    assert not (work / "state/phase_label.done").is_file()
    assert (work / "driver.pid").exists()
    # resume: the finished unit is skipped, the rest is labelled
    r = _run_driver(work, "--smoke", "--langs", "en",
                    "--label-chars", str(10 ** 9),
                    "--p1-view", str(view), "--ud-root", str(ud),
                    "--devsets-root", str(devsets))
    assert r.returncode == 0, r.stdout + r.stderr
    log = (work / "driver.log").read_text()
    assert "stale driver pid file" in log
    assert "[skip] sat-3l-sm en unit 0" in (work / "logs/label.log").read_text()
    assert "EXIT rc=0" in log
    for u in ("000", "001"):
        assert (label_state / f"{u}.done").is_file()
    for phase in ("label", "data", "train", "dev", "stage"):
        assert (work / "state" / f"phase_{phase}.done").is_file()


def test_phase1_dry_run_prints_commands(tmp_path):
    view = synthetic_corpus_view(tmp_path)
    work = tmp_path / "work"
    runs = tmp_path / "runs.txt"
    runs.write_text("p1x 2x sat-3l-sm 4000 8 4096 1e-3 1 res\n")
    # --force: the dry-run of the REAL command must also run on a busy
    # machine (the strict preflight refusals are the desktop run's guard)
    r = _run_driver(work, "--dry-run", "--force", "--langs", "en",
                    "--p1-view", str(view), "--runs-file", str(runs))
    assert r.returncode == 0, r.stdout + r.stderr
    out = r.stdout + r.stderr
    assert "label_shard.py" in out
    assert "--engine onnxgpu" in out
    assert "--ort-batch 64" in out
    assert "--stride 256" in out          # D21: labels at the reference stride
    assert "--moses-backend sacre" in out  # D19: sacrene default -> sacremoses views
    assert "train_byte_student.py" in out
    assert "--size 2x" in out and "--device cuda" in out
    assert "export_byte_student.py" in out
    assert "run_eval.py" in out and "--split dev" in out
    assert "phase1_stage.py" in out
    # nothing ran: no markers, no cuts, no pid file
    assert not list((work / "state").rglob("*.done"))
    assert not list(work.glob("cuts/**/*.jsonl"))
    assert not (work / "driver.pid").exists()


def test_phase1_required_data_check(tmp_path):
    """Deliverable D: the listing names every input with a size, and
    --check exits non-zero when a required input is missing."""
    r = subprocess.run(
        [PY, str(ROOT / "scripts/student/phase1_required_data.py"),
         "--langs", "en", "th", "--teachers", "sat-3l-sm", "--check"],
        cwd=str(ROOT), env=ENV, capture_output=True, text=True)
    out = r.stdout
    assert "ud/v2.13" in out and "devsets" in out and "evalsets" in out
    # codeserver has no p1_view.json -> the check fails with it listed
    if not (ROOT / "data/corpus/p1_view/p1_view.json").is_file():
        assert r.returncode == 1
        assert "p1_view.json" in out
    # against a synthetic world with the view present: the ud/dev/devsets
    # inputs are checked relative to the clone
    view = synthetic_corpus_view(tmp_path)
    r2 = subprocess.run(
        [PY, str(ROOT / "scripts/student/phase1_required_data.py"),
         "--langs", "en", "--teachers", "sat-3l-sm", "--check",
         "--p1-view", str(view), "--json", str(tmp_path / "req.json")],
        cwd=str(ROOT), env=ENV, capture_output=True, text=True)
    items = json.loads((tmp_path / "req.json").read_text())
    kinds = {i["kind"] for i in items}
    assert "file" in kinds and "dir" in kinds
    present = [i for i in items if i["present"]]
    assert any("en_gum-ud-train.conllu" in i["path"] for i in present)
