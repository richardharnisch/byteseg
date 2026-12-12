"""Tests for the routed segmenter (D45): microsplit.routed.RoutedSegmenter,
the routed system kind of final_eval, the CLI dispatch, make_routed.py
and the routed packaging mode of package_model.py.

Everything runs on tiny random-initialised byte students under pytest
tmp_path (built -> checkpoint -> export_byte_student.py -> package_
model.py --byte-student-dir -> make_routed.py, exactly the release
flow); no test or dev data is read.  The two packaged models differ
only in their thresholds (0.1 clean / 0.9 unpunct), so they share one
model.onnx and the routed output genuinely depends on the route.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np  # noqa: E402
import pytest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "final_eval"))

TORCH_THREADS = 1

from microsplit import byte_student as bs  # noqa: E402
from microsplit import final_eval as fe  # noqa: E402
from microsplit.byte_segmenter import ByteSegmenter  # noqa: E402
from microsplit.routed import (MODEL_NAMES, ROUTER_KIND,  # noqa: E402
                               RoutedSegmenter, load_routed_doc,
                               punct_density, route_text)

EXPORT_SCRIPT = ROOT / "scripts" / "student" / "export_byte_student.py"
PACKAGER = ROOT / "scripts" / "release" / "package_model.py"
MAKE_ROUTED = ROOT / "scripts" / "release" / "make_routed.py"
CALIBRATION = ROOT / "scripts" / "final_eval" / "router_calibration.py"

DILATIONS = (1, 2, 4, 8, 16)
RF = 63
INF_WIN = 256
CUTOFF = 0.02
THR_CLEAN, THR_UNPUNCT = 0.1, 0.9

# invented texts (no test or dev data); densities measured against CUTOFF
CLEAN_TEXTS = [
    "The quick brown fox jumps over the lazy dog. It was sunny. "
    "Birds sang!",
    "Москва — столица России. Это крупнейший город страны. Хорошо!",
    "東京は晴れです。明日は寒くなります。これはテストです。",
    "मौसम अच्छा है। यह एक परीक्षण है। क्या आप ठीक हैं?",
]
UNPUNCT_TEXTS = [
    "this text has no punctuation at all it just goes on and on and "
    "we still want sentences here",
    "ยังคงเป็นข้อความที่ไม่มีเครื่องหมายสิ้นสุดประโยคเลย",
    " todavía sin puntuación ninguna solo palabras y más palabras",
]
MIXED_LOW = ("One. " + "word " * 120).strip()      # 1 punct in ~605 chars
EMPTY = ""
WHITESPACE_ONLY = " \n\t "


def _run(cmd: list[str]) -> subprocess.CompletedProcess:
    r = subprocess.run([str(c) for c in cmd], capture_output=True,
                       text=True)
    assert r.returncode == 0, \
        f"{' '.join(str(c) for c in cmd)}\n{r.stdout}\n{r.stderr}"
    return r


# ---------------------------------------------------------------------------
# fixtures: tiny students through the real release flow
# ---------------------------------------------------------------------------
@pytest.fixture(scope="session")
def routed(tmp_path_factory) -> dict:
    """A routed directory of two packaged byte students that differ only
    in the threshold (one model.onnx, shared via make_routed's relative
    symlink), plus the two packaged dirs and the raw export."""
    base = tmp_path_factory.mktemp("routed")
    cfg = bs.ByteStudentConfig(name="routed_test", dim=16, width=24,
                               dilations=DILATIONS, variant="res")
    model = bs.build_model(cfg, seed=0).eval()
    ckpt = base / "best.pt"
    bs.save_checkpoint(model, cfg, ckpt, threshold=0.5)
    export = base / "export"
    _run([sys.executable, EXPORT_SCRIPT, ckpt, export,
          "--threads", "1"])
    # the D35 threshold-selection record a routed export must carry
    sj_path = export / "student.json"
    sj = json.loads(sj_path.read_text(encoding="utf-8"))
    sj["threshold_selection"] = {
        "rule": "test fixture: invented selection record (D35 shape)",
        "selected": float(sj["threshold"]),
    }
    sj_path.write_text(json.dumps(sj, indent=1, ensure_ascii=False)
                       + "\n", encoding="utf-8")
    pkgs = {}
    for name, thr in (("clean", THR_CLEAN), ("unpunct", THR_UNPUNCT)):
        pkg = base / f"pkg-{name}"
        _run([sys.executable, PACKAGER, "--byte-student-dir", export,
              "--out", pkg, "--inf-win", INF_WIN, "--threshold", thr])
        pkgs[name] = pkg
    routed_dir = base / "routed"
    _run([sys.executable, MAKE_ROUTED, "--clean", pkgs["clean"],
          "--unpunct", pkgs["unpunct"], "--cutoff", CUTOFF, "--out",
          routed_dir])
    return {"base": base, "export": export, "pkgs": pkgs,
            "dir": routed_dir}


# ---------------------------------------------------------------------------
# 1. the router rule
# ---------------------------------------------------------------------------
def test_punct_density_counts_the_fixed_set():
    # every sentence-final character of the fixed set counts
    assert punct_density(".") == 1.0
    for ch in ".!?…。！？؟۔।॥։።။។།":
        assert punct_density("a" * 9 + ch) == pytest.approx(0.1), ch
    # the Greek question mark ";" is NOT in the set
    assert punct_density("Hi; there; friend;") == 0.0
    # non-whitespace denominator: whitespace does not dilute
    assert punct_density("a . b ! ") == pytest.approx(2 / 4)
    # no non-whitespace characters -> 0.0 (no ZeroDivisionError)
    assert punct_density("") == 0.0
    assert punct_density(" \n\t ") == 0.0


def test_route_text_rule():
    assert route_text("Hello there. Hi!", CUTOFF) == "clean"
    assert route_text("no punctuation here at all", CUTOFF) == "unpunct"
    # empty and whitespace-only text route to clean (the rule)
    assert route_text("", CUTOFF) == "clean"
    assert route_text(" \n\t ", CUTOFF) == "clean"
    # at or above the cutoff -> clean, below -> unpunct
    assert route_text("a" * 49 + " .", 0.02) == "clean"      # exactly 0.02
    assert route_text("a" * 50 + " .", 0.02) == "unpunct"     # 0.0196...
    # the invented test texts route as the fixture assumes
    for t in CLEAN_TEXTS:
        assert route_text(t, CUTOFF) == "clean", t[:30]
    for t in UNPUNCT_TEXTS + [MIXED_LOW]:
        assert route_text(t, CUTOFF) == "unpunct", t[:30]


# ---------------------------------------------------------------------------
# 2. routing + delegation: the routed output IS the chosen model's
# ---------------------------------------------------------------------------
def _all_texts() -> list[str]:
    return (CLEAN_TEXTS + UNPUNCT_TEXTS + [MIXED_LOW, EMPTY,
                                           WHITESPACE_ONLY])


def test_routed_offsets_equal_the_chosen_models(routed):
    seg = RoutedSegmenter.load(routed["dir"], threads=1)
    direct = {n: ByteSegmenter.load(routed["pkgs"][n], threads=1)
              for n in MODEL_NAMES}
    # the two thresholds genuinely differ on this model/texts (the test
    # is not vacuous)
    differ = any(direct["clean"].split(t) != direct["unpunct"].split(t)
                 for t in _all_texts())
    assert differ, "the two packaged thresholds do not differ; " \
                   "the routing test would be vacuous"
    for text in _all_texts():
        name = seg.route(text)
        assert name == route_text(text, CUTOFF)
        want = direct[name]
        assert seg.split(text) == want.split(text)
        assert seg.split_offsets(text) == want.split_offsets(text)
        assert seg.boundary_offsets(text) == want.boundary_offsets(text)
        assert np.array_equal(seg.predict_proba(text),
                              want.predict_proba(text))
    # a list routes each text on its own and returns a list
    texts = [CLEAN_TEXTS[0], UNPUNCT_TEXTS[0], EMPTY]
    assert seg.split(texts) == [direct["clean"].split(texts[0]),
                                direct["unpunct"].split(texts[1]),
                                direct["clean"].split(texts[2])]


def test_routed_thresholds_and_override(routed):
    seg = RoutedSegmenter.load(routed["dir"], threads=1)
    assert seg.thresholds == {"clean": THR_CLEAN,
                              "unpunct": THR_UNPUNCT}
    assert seg.cutoff == CUTOFF
    assert seg.router["kind"] == ROUTER_KIND
    # a threshold override applies to BOTH models
    seg = RoutedSegmenter.load(routed["dir"], threads=1, threshold=0.5)
    for text in _all_texts():
        want = ByteSegmenter.load(routed["pkgs"][seg.route(text)],
                                  threads=1, threshold=0.5)
        assert seg.split(text) == want.split(text)


def test_lazy_loading(routed):
    """A process that only sees clean text loads one model."""
    seg = RoutedSegmenter.load(routed["dir"], threads=1)
    assert seg._models == {"clean": None, "unpunct": None}
    seg.split(CLEAN_TEXTS[0])               # clean text only
    assert seg._models["clean"] is not None
    assert seg._models["unpunct"] is None
    assert seg._loaded == ["clean"]
    seg.split(UNPUNCT_TEXTS[0])
    assert seg._models["unpunct"] is not None
    assert seg._loaded == ["clean", "unpunct"]


# ---------------------------------------------------------------------------
# 3. loading refuses bad routed directories
# ---------------------------------------------------------------------------
def _deref_copy(src: Path, dst: Path) -> Path:
    shutil.copytree(src, dst, symlinks=False)   # real files
    return dst


def test_sha256_refusal(routed, tmp_path):
    # a tampered model file (routed.json's record no longer matches)
    bad = _deref_copy(routed["dir"], tmp_path / "bad-model")
    with open(bad / "clean" / "model.onnx", "ab") as f:
        f.write(b"tamper")
    with pytest.raises(ValueError, match="sha256 mismatch"):
        RoutedSegmenter.load(bad)
    with pytest.raises(ValueError, match="sha256 mismatch"):
        fe.parse_system(f"routed:{bad}")
    # a tampered routed.json (the recorded sha256 itself is wrong)
    bad2 = _deref_copy(routed["dir"], tmp_path / "bad-record")
    doc = json.loads((bad2 / "routed.json").read_text(encoding="utf-8"))
    doc["models"]["clean"]["model_onnx"]["sha256"] = "0" * 64
    (bad2 / "routed.json").write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError, match="sha256 mismatch"):
        RoutedSegmenter.load(bad2)
    # a routed.json whose threshold disagrees with the subdir's config.json
    bad3 = _deref_copy(routed["dir"], tmp_path / "bad-threshold")
    doc = json.loads((bad3 / "routed.json").read_text(encoding="utf-8"))
    doc["models"]["clean"]["threshold"] = 0.42
    (bad3 / "routed.json").write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError, match="threshold"):
        RoutedSegmenter.load(bad3)


def test_load_refuses_non_routed_dirs(routed, tmp_path):
    with pytest.raises(FileNotFoundError, match="routed.json"):
        RoutedSegmenter.load(tmp_path / "no-such-dir")
    with pytest.raises(FileNotFoundError, match="routed.json"):
        RoutedSegmenter.load(routed["pkgs"]["clean"])
    # bad format / router kind
    for field, value, pattern in (
            ("format", "other", "format"),
            ("kind", "something_else", "router kind")):
        bad = _deref_copy(routed["dir"], tmp_path / f"bad-{field}")
        doc = json.loads((bad / "routed.json").read_text(encoding="utf-8"))
        if field == "format":
            doc["format"] = value
        else:
            doc["router"]["kind"] = value
        (bad / "routed.json").write_text(json.dumps(doc),
                                         encoding="utf-8")
        with pytest.raises(ValueError, match=pattern):
            RoutedSegmenter.load(bad)
    # a model subdirectory without model.onnx
    bad = _deref_copy(routed["dir"], tmp_path / "no-onnx")
    os.unlink(bad / "unpunct" / "model.onnx")
    with pytest.raises(FileNotFoundError, match="model.onnx"):
        RoutedSegmenter.load(bad)


def test_load_routed_doc_verifies_and_returns(routed):
    doc = load_routed_doc(routed["dir"])
    assert doc["format"] == "microsplit-routed/1"
    assert doc["router"]["kind"] == ROUTER_KIND
    assert doc["router"]["cutoff"] == CUTOFF
    assert set(doc["models"]) == set(MODEL_NAMES)
    assert doc["selection"] == {}


# ---------------------------------------------------------------------------
# 4. final_eval: the routed:<dir> system kind
# ---------------------------------------------------------------------------
def test_parse_system_routed(routed):
    spec = fe.parse_system(f"routed:{routed['dir']}")
    assert spec.kind == "routed"
    assert spec.system_id == f"routed:{routed['dir']}"
    # a routed system has two thresholds; the cell records the chosen
    assert spec.threshold is None
    assert spec.extra["thresholds"] == {"clean": THR_CLEAN,
                                        "unpunct": THR_UNPUNCT}
    assert spec.extra["router"]["kind"] == ROUTER_KIND
    # both models' files are hashed into the cell JSON
    files = [str(f) for f in spec.model_files()]
    for n in MODEL_NAMES:
        assert str(routed["dir"] / n / "model.onnx") in files
    # a routed.json-less directory is refused
    with pytest.raises(FileNotFoundError):
        fe.parse_system(f"routed:{routed['pkgs']['clean']}")


def test_routed_segmenter_is_the_bytestudent_path(routed):
    """final_eval's routed kind runs each model through EXACTLY the
    bytestudent path: the routed label positions equal bytestudent:
    <chosen subdirectory> on every text (requires torch)."""
    spec = fe.parse_system(f"routed:{routed['dir']}")
    seg = fe.system_boundary_segmenter(spec, threads=1)
    byt = {n: fe.system_boundary_segmenter(
        fe.parse_system(f"bytestudent:{routed['dir'] / n}"), threads=1)
        for n in MODEL_NAMES}
    for text in _all_texts():
        name = route_text(text, CUTOFF)
        assert seg(text) == byt[name](text), (name, text[:40])
        assert spec.extra["routed_last_choice"] == name


def test_cell_metadata_records_the_choice(routed, tmp_path):
    """The cell JSON carries the router, the chosen model and both
    thresholds, and its threshold field names the chosen model's."""
    spec = fe.parse_system(f"routed:{routed['dir']}")
    seg = fe.system_boundary_segmenter(spec, threads=1)
    evalset = tmp_path / "evalset.jsonl"
    for variant, sents, want_model in (
            ("clean", ["One two three.", "Four five six.",
                       "Seven eight nine."], "clean"),
            ("sacrene", ["one two three", "four five six",
                         "seven eight nine"], "unpunct")):
        evalset.write_text(
            "".join(json.dumps(s) + "\n" for s in sents), encoding="utf-8")
        result = fe.evaluate_cell("en", sents, seg, threshold=spec.threshold)
        key = fe.CellKey("en", "ud", variant)
        cpath = fe.cell_path(tmp_path, spec.system_id, key)
        fe.write_cell_json(cpath, spec_str=f"routed:{routed['dir']}",
                           system=spec, key=key, result=result,
                           evalset=evalset, extra={"split": "dev"})
        doc = fe.load_cell_json(cpath)
        assert doc["system_id"] == f"routed:{routed['dir']}"
        assert doc["routed"]["chosen_model"] == want_model
        assert doc["routed"]["thresholds"] == {
            "clean": THR_CLEAN, "unpunct": THR_UNPUNCT}
        assert doc["routed"]["router"]["cutoff"] == CUTOFF
        assert doc["threshold"] == float(
            doc["routed"]["thresholds"][want_model])
        for n in MODEL_NAMES:
            assert str(routed["dir"] / n / "model.onnx") \
                in doc["model_files"]


# ---------------------------------------------------------------------------
# 5. the CLI on a routed directory
# ---------------------------------------------------------------------------
def test_cli_on_a_routed_directory(routed):
    from microsplit.cli import _stdin_blocks

    seg = RoutedSegmenter.load(routed["dir"], threads=1)
    sample = (CLEAN_TEXTS[0] + "\n\n" + UNPUNCT_TEXTS[0] + "\n\n"
              + "no punctuation at all it just continues here\n")
    docs = _stdin_blocks(sample)
    assert len(docs) == 3
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    for extra, get in (([], lambda d: seg.split(d)),
                       (["--offsets"], lambda d: seg.split_offsets(d))):
        r = subprocess.run(
            [sys.executable, "-m", "microsplit.cli", "split",
             "--model", str(routed["dir"]), *extra],
            input=sample, capture_output=True, text=True, env=env)
        assert r.returncode == 0, r.stderr
        want = []
        for i, doc in enumerate(docs):
            if i:
                want.append("")        # blank line between documents
            want.extend(json.dumps(list(x)) if "--offsets" in extra
                        else x for x in get(doc))
        assert r.stdout.splitlines() == want
    # the CLI with --threshold overrides both models
    r = subprocess.run(
        [sys.executable, "-m", "microsplit.cli", "split",
         "--model", str(routed["dir"]), "--threshold", "0.5"],
        input=CLEAN_TEXTS[0] + "\n", capture_output=True, text=True,
        env=env)
    assert r.returncode == 0, r.stderr
    want = RoutedSegmenter.load(routed["dir"], threads=1,
                                threshold=0.5).split(CLEAN_TEXTS[0])
    assert r.stdout.splitlines() == want


def test_routed_load_is_torch_free(routed):
    code = (
        "import sys\n"
        "from microsplit import RoutedSegmenter\n"
        f"seg = RoutedSegmenter.load({str(routed['dir'])!r}, threads=1)\n"
        "out = seg.split('Hello world. This is a test.')\n"
        "assert out and isinstance(out, list)\n"
        "seg2 = seg.split('no punctuation at all here')\n"
        "assert 'torch' not in sys.modules, 'torch was imported'\n"
        "print('torch-free ok')\n")
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    r = subprocess.run([sys.executable, "-c", code], env=env,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "torch-free ok"


# ---------------------------------------------------------------------------
# 6. make_routed.py
# ---------------------------------------------------------------------------
def test_make_routed_layout(routed):
    d = routed["dir"]
    doc = json.loads((d / "routed.json").read_text(encoding="utf-8"))
    assert doc["format"] == "microsplit-routed/1"
    assert doc["router"]["cutoff"] == CUTOFF
    assert doc["selection"] == {}
    for n in MODEL_NAMES:
        m = doc["models"][n]
        assert m["dir"] == n
        assert m["threshold"] == (THR_CLEAN if n == "clean"
                                  else THR_UNPUNCT)
        assert m["export"] == str(routed["pkgs"][n])
        import hashlib
        want_sha = hashlib.sha256(
            (routed["pkgs"][n] / "model.onnx").read_bytes()).hexdigest()
        assert m["model_onnx"]["sha256"] == want_sha
        # relative symlinks to the packaged dirs
        for f in ("config.json", "model.onnx", "student.json"):
            link = d / n / f
            assert link.is_symlink(), link
            assert not os.path.isabs(os.readlink(link)), link
    # one model.onnx (same sha256): unpunct shares clean's via a
    # relative symlink INSIDE the routed tree
    assert doc["shared_model_onnx"] is True
    assert os.readlink(d / "unpunct" / "model.onnx") == \
        os.path.join("..", "clean", "model.onnx")


def test_make_routed_refusals(routed, tmp_path):
    # an export without the threshold-selection record
    norec = _deref_copy(routed["pkgs"]["clean"], tmp_path / "pkg-norec")
    sj_path = norec / "student.json"
    sj = json.loads(sj_path.read_text(encoding="utf-8"))
    sj.pop("threshold_selection")
    sj_path.write_text(json.dumps(sj), encoding="utf-8")
    out = tmp_path / "routed-norec"
    r = subprocess.run(
        [sys.executable, str(MAKE_ROUTED), "--clean", str(norec),
         "--unpunct", str(routed["pkgs"]["unpunct"]),
         "--cutoff", str(CUTOFF), "--out", str(out)],
        capture_output=True, text=True)
    assert r.returncode != 0
    assert "threshold-selection" in (r.stdout + r.stderr)
    assert not out.exists()
    # a raw export (no config.json) is refused with the packaging hint
    r = subprocess.run(
        [sys.executable, str(MAKE_ROUTED), "--clean", str(routed["export"]),
         "--unpunct", str(routed["pkgs"]["unpunct"]),
         "--cutoff", str(CUTOFF), "--out", str(tmp_path / "r2")],
        capture_output=True, text=True)
    assert r.returncode != 0
    assert "package_model.py" in (r.stdout + r.stderr)
    # config.json and student.json disagreeing on the threshold
    disagree = _deref_copy(routed["pkgs"]["clean"],
                           tmp_path / "pkg-disagree")
    sj_path = disagree / "student.json"
    sj = json.loads(sj_path.read_text(encoding="utf-8"))
    sj["threshold"] = 0.123
    sj_path.write_text(json.dumps(sj), encoding="utf-8")
    r = subprocess.run(
        [sys.executable, str(MAKE_ROUTED), "--clean", str(disagree),
         "--unpunct", str(routed["pkgs"]["unpunct"]),
         "--cutoff", str(CUTOFF), "--out", str(tmp_path / "r3")],
        capture_output=True, text=True)
    assert r.returncode != 0
    assert "threshold" in (r.stdout + r.stderr)


# ---------------------------------------------------------------------------
# 7. packaging a routed directory
# ---------------------------------------------------------------------------
def test_packaging_a_routed_directory(routed, tmp_path):
    out = tmp_path / "pkg-routed"
    _run([sys.executable, PACKAGER, "--routed-dir", routed["dir"],
          "--out", out])
    # both models' real files, routed.json and the card
    for n in MODEL_NAMES:
        for f in ("config.json", "model.onnx", "student.json"):
            assert (out / n / f).is_file()
            assert not (out / n / f).is_symlink()
    doc = json.loads((out / "routed.json").read_text(encoding="utf-8"))
    assert doc["router"]["cutoff"] == CUTOFF
    assert doc["models"]["clean"]["threshold"] == THR_CLEAN
    assert doc["packaged_from"] == str(routed["dir"])
    card = (out / "README.md").read_text(encoding="utf-8")
    for needle in ("routed", "punct_density", str(CUTOFF), "clean",
                   "unpunct", ROUTER_KIND):
        assert needle in card, needle
    # the packaged routed system loads and behaves identically
    seg = RoutedSegmenter.load(out, threads=1)
    orig = RoutedSegmenter.load(routed["dir"], threads=1)
    for text in _all_texts():
        assert seg.split(text) == orig.split(text)
        assert seg.route(text) == orig.route(text)
    # the mode refuses arguments that do not apply
    r = subprocess.run(
        [sys.executable, str(PACKAGER), "--routed-dir", str(routed["dir"]),
         "--out", str(tmp_path / "nope"), "--threshold", "0.3"],
        capture_output=True, text=True)
    assert r.returncode != 0
    assert "--routed-dir" in (r.stdout + r.stderr)


def test_routed_card_sections(routed, tmp_path):
    """--card-sections replaces the routed card's TODO section and is
    refused (before anything is written) while it still contains TODO."""
    sections = tmp_path / "sections.md"
    sections.write_text("## Training data\n\nThe release's own text.\n",
                        encoding="utf-8")
    out = tmp_path / "pkg-card"
    _run([sys.executable, PACKAGER, "--routed-dir", routed["dir"],
          "--out", out, "--card-sections", sections])
    card = (out / "README.md").read_text(encoding="utf-8")
    assert "TODO" not in card
    assert card.rstrip().endswith("The release's own text.")
    assert "## The router" in card and "## Models" in card
    todo = tmp_path / "todo.md"
    todo.write_text("## Training data\n\nTODO(lead): fill in\n",
                    encoding="utf-8")
    bad = tmp_path / "pkg-todo"
    r = subprocess.run(
        [sys.executable, str(PACKAGER), "--routed-dir", str(routed["dir"]),
         "--out", str(bad), "--card-sections", str(todo)],
        capture_output=True, text=True)
    assert r.returncode != 0 and "TODO" in (r.stdout + r.stderr)
    assert not (bad / "README.md").exists()


# ---------------------------------------------------------------------------
# 8. router_calibration.py (dev only)
# ---------------------------------------------------------------------------
def _write_evalset(root: Path, lang: str, name: str, sentences):
    d = root / lang
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}.jsonl").write_text(
        "".join(json.dumps(s) + "\n" for s in sentences), encoding="utf-8")


def test_router_calibration(tmp_path):
    """The calibration tool on an invented dev tree: structure, the best
    cutoff at 300 characters and the refusals."""
    root = tmp_path / "devsets"
    clean_en = ["The dog barked. The cat ran.",
                "It was a good day. We were happy. The end comes now."]
    sacrene_en = ["the dog barked the cat ran",
                  "it was a good day we were happy the end comes now"]
    clean_ja = ["東京は晴れです。明日は寒くなります。",
                "これはテストです。それもね。最後です。"]
    sacrene_ja = ["東京は晴れです 明日は寒くなります",
                  "これはテストです それもね 最後です"]
    _write_evalset(root, "en", "ud", clean_en)
    _write_evalset(root, "en", "ud-corrupted-asr-sacrene", sacrene_en)
    _write_evalset(root, "ja", "ud", clean_ja)
    _write_evalset(root, "ja", "ud-corrupted-asr-sacrene", sacrene_ja)
    out = tmp_path / "cal.json"
    _run([sys.executable, CALIBRATION, "--evalsets-root", root,
          "--langs", "en", "ja", "--datasets", "ud",
          "--out", out])
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["split"] == "dev"
    assert doc["focus_window"] == 300
    assert doc["n_cells"] == 4
    # clean windows carry punctuation, sacrene windows none: a cutoff
    # between the two separates them perfectly at 300 characters
    best = doc["best"]
    assert 0.0 < best["cutoff"] < 0.05
    assert best["min_macro"] == 1.0
    assert best["macro_per_variant"] == {"clean": 1.0, "sacrene": 1.0}
    # the reported grid: accuracy per variant and language, whole cells
    assert set(doc["accuracy"]) == {"whole", "100", "300", "1000"}
    for size in ("whole", "100", "300", "1000"):
        for var in ("clean", "sacrene"):
            for lang in ("en", "ja"):
                assert len(doc["accuracy"][size][var][lang]) \
                    == len(doc["grid"])
    # whole-cell densities recorded
    cells = {(c["lang"], c["variant"]): c for c in doc["cells"]}
    assert cells[("en", "clean")]["whole_punct_density"] > 0.0
    assert cells[("en", "sacrene")]["whole_punct_density"] == 0.0

    # refusals: --split test, and the real test tree
    r = subprocess.run(
        [sys.executable, str(CALIBRATION), "--evalsets-root", str(root),
         "--langs", "en", "--split", "test", "--out",
         str(tmp_path / "no.json")], capture_output=True, text=True)
    assert r.returncode != 0
    assert "dev" in (r.stdout + r.stderr)
    r = subprocess.run(
        [sys.executable, str(CALIBRATION),
         "--evalsets-root", str(ROOT / "data" / "sateval" / "evalsets"),
         "--langs", "en", "--out", str(tmp_path / "no2.json")],
        capture_output=True, text=True)
    assert r.returncode != 0
    assert "REFUSING" in (r.stdout + r.stderr)


def test_upper_share_and_casing_router():
    """D46: upper_share counts uppercase among cased letters (uncased
    scripts count nothing); with upper_min set, cased text with capitals
    routes to the clean model even without punctuation, and lowercased
    text falls back to the punctuation rule."""
    from microsplit.routed import route_text, upper_share
    assert upper_share("") == 0.0
    assert upper_share("abc def") == 0.0
    assert abs(upper_share("Abc Def") - 2 / 6) < 1e-12
    assert upper_share("日本語のテキスト") == 0.0          # no cased letters
    assert abs(upper_share("İstanbul") - 1 / 8) < 1e-9     # length-changing lower()
    no_punct_cased = "Zor kal vem dun Sat pil mon"
    no_punct_lower = "zor kal vem dun sat pil mon"
    assert route_text(no_punct_cased, cutoff=0.01) == "unpunct"
    assert route_text(no_punct_cased, cutoff=0.01, upper_min=0.05) == "clean"
    assert route_text(no_punct_lower, cutoff=0.01, upper_min=0.05) == "unpunct"
    punct_lower = "zor kal. vem dun! sat pil?"
    assert route_text(punct_lower, cutoff=0.01, upper_min=0.05) == "clean"
    assert route_text("", cutoff=0.5, upper_min=0.5) == "clean"
