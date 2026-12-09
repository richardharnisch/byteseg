"""Tests for the byte-level student in the release package (Q34):
microsplit.byte_segmenter.ByteSegmenter and the --byte-student-dir mode
of scripts/release/package_model.py, against the evaluated inference
path (microsplit.byte_student.OnnxByteStudent = students.StudentS3's
predict_proba/boundary_offsets over microsplit.model.MicroSplit's
window plan - what final_eval's bytestudent:<dir> system and
run_timing.py --bytestudent run).

Layers (CPU, tiny random-initialised byte students, everything under
pytest tmp_path; no test or dev data is read):

1. build both variants (res / gate) with byte_student.build_model, save
   checkpoints (byte_student.save_checkpoint), export them exactly like
   scripts/student/export_byte_student.py (the script itself, in a
   subprocess: ONNX + parity + student.json), and package them with
   scripts/release/package_model.py --byte-student-dir;
2. PARITY (the acceptance core): ByteSegmenter.predict_proba(text) ==
   the per-character expansion of OnnxByteStudent(...).predict_proba
   (max abs difference <= 1e-6, measured bitwise here) and boundary
   offsets identical, on edge texts (empty, single character,
   whitespace only, shorter than the receptive field, exactly one
   window and one byte longer, several windows), multi-byte texts
   (Japanese, Hindi, Thai, Arabic, emoji with ZWJ, combining marks) and
   mixed newlines - at threshold 0.5 and at the median probability (a
   threshold that yields boundaries on random weights), threads 1 and
   once threads 2;
3. int8 packaging: --precision int8 of an export_byte_student.py --int8
   output loads and runs (skipped when ORT's quantizer is unavailable);
4. model-directory validation: sha256 mismatch, missing config.json
   fields, wrong format/architecture; the packager refuses a mismatching
   export and a missing int8 file;
5. torch-free: import microsplit.byte_segmenter, load the packaged
   model, split - torch never enters sys.modules;
6. the Segmenter API contract on lists/spans, reusing
   microsplit.segmenter's helpers;
7. the dispatch in microsplit.segmenter (Q34 delivered it as a patch,
   applied by the lead on 9 Dec): Segmenter.load + the CLI work on a
   packaged byte model in a fresh interpreter importing only the
   repository's src/, and the S1 constructor refuses a byte package.
"""
from __future__ import annotations

import json
import os
import re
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

TORCH_THREADS = 1           # conftest pins torch to this for this file

from microsplit import byte_student as bs  # noqa: E402
from microsplit.byte_segmenter import ByteSegmenter  # noqa: E402
from microsplit.segmenter import offsets_to_spans  # noqa: E402

EXPORT_SCRIPT = ROOT / "scripts" / "student" / "export_byte_student.py"
PACKAGER = ROOT / "scripts" / "release" / "package_model.py"

# tiny students: receptive field 63 (safe 31, min_inf_win 126); the test
# packages run inf_win 256, so a ~1600-byte text is several windows
DILATIONS = (1, 2, 4, 8, 16)
RF = 63
INF_WIN = 256
TOL = 1e-6


# ---------------------------------------------------------------------------
# texts (invented; no test or dev data)
# ---------------------------------------------------------------------------
BASE_TEXT = ("Alpha beta. 你好世界。स्वागत है। สวัสดีครับ مرحبا. "
             "The quick brown fox. Doc one. ")

MULTIBYTE_TEXTS = {
    "japanese": "東京は晴れです。明日は寒くなります。これはテストです。",
    "hindi": "मौसम अच्छा है। यह एक परीक्षण है। क्या आप ठीक हैं?",
    "thai": "สวัสดีครับวันนี้อากาศดีไหมครับ",
    "arabic": "الجو جميل اليوم. هل أنت بخير؟",
    "emoji_zwj": "family: 👨‍👩‍👧‍👦 walks. flag: 🇺🇳 waves. done.",
    "combining": "café noël. naı̈ve resumé. ज़रा देखें. Ångström.",
    "mixed_newlines": "One.\nTwo.\n\nThree. \n Four.\r\nFive.\n",
}


def _text_with_n_bytes(n: int) -> str:
    """A prefix of (BASE_TEXT repeated) whose UTF-8 encoding is exactly n
    bytes (shortened by whole characters; padded with '.' if needed)."""
    enc = (BASE_TEXT * 12).encode("utf-8")
    assert len(enc) >= n
    text = enc[:n].decode("utf-8", errors="ignore")
    while len(text.encode("utf-8")) < n:
        text += "."
    assert len(text.encode("utf-8")) == n, (len(text.encode()), n)
    return text


def _edge_texts() -> dict[str, str]:
    return {
        "empty": "",
        "single_char": "a",
        "single_char_terminal": "a.",
        "whitespace_only": " \n\t ",
        "shorter_than_rf": "Hi there. Small one!",   # 20 bytes < 63
        "one_window": _text_with_n_bytes(INF_WIN),
        "one_byte_longer": _text_with_n_bytes(INF_WIN + 1),
        "several_windows": _text_with_n_bytes(5 * INF_WIN + 64),
    }


def _all_texts() -> list[str]:
    return list(_edge_texts().values()) + list(MULTIBYTE_TEXTS.values())


# ---------------------------------------------------------------------------
# fixtures: build -> checkpoint -> export -> package (per variant)
# ---------------------------------------------------------------------------
def _run(cmd: list[str]) -> subprocess.CompletedProcess:
    r = subprocess.run([str(c) for c in cmd], capture_output=True,
                       text=True)
    assert r.returncode == 0, \
        f"{' '.join(str(c) for c in cmd)}\n{r.stdout}\n{r.stderr}"
    return r


@pytest.fixture(scope="session")
def byte_dirs(tmp_path_factory) -> dict:
    """{variant: {"ckpt", "export", "pkg"}} for both variants: tiny random
    students exported exactly like export_byte_student.py does and
    packaged (fp32, inf_win 256) like the release flow."""
    base = tmp_path_factory.mktemp("byte")
    out: dict = {}
    for variant in ("res", "gate", "hash"):
        vdir = base / variant
        vdir.mkdir()
        # D34: the hashed byte n-gram variant (tiny table; the n-gram reach
        # widens the declared receptive field on both sides)
        hash_kw = (dict(hash_orders=(3, 4), hash_buckets=4099, hash_dim=8)
                   if variant == "hash" else {})
        cfg = bs.ByteStudentConfig(name=f"byte_q34_{variant}", dim=16,
                                   width=24, dilations=DILATIONS,
                                   variant=variant, **hash_kw)
        model = bs.build_model(cfg, seed=0).eval()
        ckpt = vdir / "best.pt"
        bs.save_checkpoint(model, cfg, ckpt, threshold=0.5)
        exp = vdir / "export"
        _run([sys.executable, EXPORT_SCRIPT, ckpt, exp,
              "--threads", "1"])
        pkg = vdir / "pkg-fp32"
        _run([sys.executable, PACKAGER, "--byte-student-dir", exp,
              "--out", pkg, "--inf-win", INF_WIN])
        out[variant] = {"ckpt": ckpt, "export": exp, "pkg": pkg,
                        "threshold": 0.5}
    return out


def _reference(entry: dict, threshold: float, threads: int = 1):
    """The evaluated inference path: OnnxByteStudent (StudentS3's own
    predict_proba/boundary_offsets) over MicroSplit's window plan, on
    the packaged ONNX file."""
    from microsplit.byte_student import OnnxByteStudent, load_checkpoint
    from microsplit.model import MicroSplit

    model, _cfg, _meta = load_checkpoint(entry["ckpt"])
    ms = MicroSplit(model, threshold=float(threshold), inf_win=INF_WIN)
    return OnnxByteStudent(ms, Path(entry["pkg"]) / "model.onnx",
                          threads=threads)


def _assert_parity(seg, stu, text: str) -> float:
    """ByteSegmenter == OnnxByteStudent on one text: the per-character
    probability arrays (StudentS3.boundary_offsets' expansion of
    predict_proba) within TOL and the boundary offsets identical."""
    cp = np.asarray(seg.predict_proba(text), dtype=np.float32)
    cand, probs = stu.predict_proba(text)
    ref = np.zeros(len(text), dtype=np.float32)
    if cand:
        ref[np.asarray(cand, dtype=np.int64) - 1] = probs
    assert cp.shape == (len(text),) and cp.dtype == np.float32
    diff = float(np.abs(cp - ref).max()) if len(text) else 0.0
    assert diff <= TOL, (diff, text[:60])
    assert seg.boundary_offsets(text) == stu.boundary_offsets(text), \
        text[:60]
    return diff


# ---------------------------------------------------------------------------
# 2. parity (the acceptance core)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("variant", ["res", "gate", "hash"])
def test_parity_edge_and_multibyte_texts(byte_dirs, variant):
    """ByteSegmenter == OnnxByteStudent at threshold 0.5, threads 1, on
    edge/multi-byte texts (max abs difference per variant reported by
    the assertion message)."""
    seg = ByteSegmenter.load(byte_dirs[variant]["pkg"], threads=1)
    stu = _reference(byte_dirs[variant], 0.5)
    maxd = 0.0
    for name, text in {**_edge_texts(), **MULTIBYTE_TEXTS}.items():
        maxd = max(maxd, _assert_parity(seg, stu, text))
    # several windows really means several: >= 5 windows on the long text
    n_bytes = len(_edge_texts()["several_windows"].encode("utf-8"))
    from microsplit.byte_segmenter import _windows, inf_overlap, safe_margin

    assert len(_windows(n_bytes, INF_WIN,
                        inf_overlap(safe_margin(RF)))) >= 5
    assert maxd <= TOL


@pytest.mark.parametrize("variant", ["res", "gate", "hash"])
def test_parity_median_threshold_yields_boundaries(byte_dirs, variant):
    """Same parity at a threshold that yields boundaries on random
    weights: the median candidate probability over the parity texts."""
    entry = byte_dirs[variant]
    seg0 = ByteSegmenter.load(entry["pkg"], threads=1)
    nonzero = np.concatenate(
        [p[p > 0] for p in seg0.predict_proba(_all_texts())
         if len(p) and (p > 0).any()])
    assert nonzero.size >= 10
    thr = float(np.median(nonzero))
    assert 0.0 < thr < 1.0

    seg = ByteSegmenter.load(entry["pkg"], threads=1, threshold=thr)
    assert seg.threshold == thr
    stu = _reference(entry, thr)
    maxd = 0.0
    for text in _all_texts():
        maxd = max(maxd, _assert_parity(seg, stu, text))
    # the median threshold actually splits the multi-window text
    long_text = _edge_texts()["several_windows"]
    assert len(seg.split_offsets(long_text)) > 1
    assert maxd <= TOL


@pytest.mark.parametrize("variant", ["res", "gate", "hash"])
def test_parity_threads2(byte_dirs, variant):
    """Parity once at threads 2 (both sides)."""
    entry = byte_dirs[variant]
    seg = ByteSegmenter.load(entry["pkg"], threads=2)
    stu = _reference(entry, 0.5, threads=2)
    for text in (_edge_texts()["several_windows"],
                 MULTIBYTE_TEXTS["japanese"],
                 MULTIBYTE_TEXTS["mixed_newlines"]):
        _assert_parity(seg, stu, text)


# ---------------------------------------------------------------------------
# 3. int8 packaging
# ---------------------------------------------------------------------------
def _quantizer_available() -> bool:
    try:
        from onnxruntime.quantization import quantize_dynamic  # noqa: F401
        return True
    except Exception:                                  # noqa: BLE001
        return False


@pytest.fixture(scope="session")
def int8_dirs(tmp_path_factory, byte_dirs):
    """export_byte_student.py --int8 output packaged with --precision
    int8 (res variant)."""
    if not _quantizer_available():
        pytest.skip("onnxruntime.quantization unavailable: int8 export "
                    "cannot be produced")
    base = tmp_path_factory.mktemp("byte-int8")
    exp = base / "export-int8"
    _run([sys.executable, EXPORT_SCRIPT, byte_dirs["res"]["ckpt"], exp,
          "--threads", "1", "--int8", "--int8-parity-chars", "400"])
    assert (exp / "model.int8.onnx").is_file()
    pkg = base / "pkg-int8"
    _run([sys.executable, PACKAGER, "--byte-student-dir", exp,
          "--out", pkg, "--precision", "int8", "--inf-win", INF_WIN])
    return {"ckpt": byte_dirs["res"]["ckpt"], "export": exp, "pkg": pkg,
            "threshold": 0.5}


def test_int8_packaging_loads_and_runs(int8_dirs):
    seg = ByteSegmenter.load(int8_dirs["pkg"], threads=1)
    text = "Hello world. This is a test! 你好世界。"
    probs = seg.predict_proba(text)
    assert probs.shape == (len(text),) and probs.dtype == np.float32
    # runs and returns one probability per character; the boundary offsets
    # still agree with the SAME int8 ONNX through the evaluated path
    stu = _reference(int8_dirs, 0.5)
    _assert_parity(seg, stu, text)
    sents = seg.split(text)
    assert sents and all(isinstance(s, str) for s in sents)
    cfg = json.loads((Path(int8_dirs["pkg"]) / "config.json")
                     .read_text(encoding="utf-8"))
    assert cfg["precision"] == "int8"
    assert (Path(int8_dirs["pkg"]) / "model.onnx").stat().st_size == \
        (int8_dirs["export"] / "model.int8.onnx").stat().st_size


def test_int8_precision_needs_the_int8_export(byte_dirs, tmp_path):
    """--precision int8 on an fp32-only export refuses with a clear
    message."""
    out = tmp_path / "pkg-should-fail"
    r = subprocess.run(
        [sys.executable, str(PACKAGER), "--byte-student-dir",
         str(byte_dirs["gate"]["export"]), "--out", str(out),
         "--precision", "int8"],
        capture_output=True, text=True)
    assert r.returncode != 0
    assert "model.int8.onnx" in (r.stdout + r.stderr)
    assert not out.exists() or not any(out.iterdir())


# ---------------------------------------------------------------------------
# 4. packaging/validation
# ---------------------------------------------------------------------------
@pytest.fixture(scope="session")
def default_inf_win_pkg(tmp_path_factory, byte_dirs):
    """A package of the res export with the packager's DEFAULT window
    (no --inf-win): MicroSplit's own inf_win."""
    out = tmp_path_factory.mktemp("byte-default") / "pkg-default"
    _run([sys.executable, PACKAGER, "--byte-student-dir",
          byte_dirs["res"]["export"], "--out", out])
    return out


def test_packager_config_and_card(default_inf_win_pkg, byte_dirs):
    pkg = default_inf_win_pkg
    cfg = json.loads((pkg / "config.json").read_text(encoding="utf-8"))
    s = cfg["student"]
    assert cfg["format"] == "microsplit-model/1"
    assert s["architecture"] == "bytefc" and s["variant"] in ("res",
                                                              "gate")
    assert s["arch"]["dilations"] == list(DILATIONS)
    assert s["receptive_field"] == RF
    # the default window is the evaluated path's: max(65536, 2*safe+64)
    assert s["params"]["inf_win"] == 65_536
    assert s["params"]["batch"] == cfg["batch"] == 8
    assert cfg["threshold"] == 0.5
    assert cfg["microsplit_version"]
    # the source student.json's sha256 + the ONNX sha256 under "files"
    import hashlib

    def sha(p):
        return hashlib.sha256(Path(p).read_bytes()).hexdigest()

    assert cfg["files"]["model.onnx"]["sha256"] == sha(pkg / "model.onnx")
    assert cfg["files"]["student.json"]["sha256"] == \
        sha(byte_dirs["res"]["export"] / "student.json")
    # byte packages: no tokenizer.json, student.json shipped
    assert not (pkg / "tokenizer.json").exists()
    assert (pkg / "student.json").is_file()
    # the model card: byte-level, no tokenizer, TODO(lead) placeholders
    card = (pkg / "README.md").read_text(encoding="utf-8")
    for needle in ("byte", "no tokenizer", "no tokenizer.json",
                   f"| {RF} |", "TODO(lead)"):
        assert needle.lower() in card.lower(), needle


def test_packager_refuses_mismatched_export(byte_dirs, tmp_path):
    """A tampered export (model.onnx no longer matching student.json's
    sha256) is refused."""
    d = tmp_path / "tampered-export"
    shutil.copytree(byte_dirs["res"]["export"], d)
    with open(d / "model.onnx", "ab") as f:
        f.write(b"tamper")
    out = tmp_path / "pkg-tampered"
    r = subprocess.run(
        [sys.executable, str(PACKAGER), "--byte-student-dir", str(d),
         "--out", str(out)],
        capture_output=True, text=True)
    assert r.returncode != 0
    assert "sha256 mismatch" in (r.stdout + r.stderr)


def _mutated_pkg(tmp_path, pkg: Path, name: str,
                 mutate) -> Path:
    d = tmp_path / name
    shutil.copytree(pkg, d)
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    mutate(cfg)
    (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    return d


def test_load_validation(byte_dirs, tmp_path):
    pkg = byte_dirs["res"]["pkg"]

    # sha256 mismatch refuses to load
    bad = tmp_path / "bad-sha"
    shutil.copytree(pkg, bad)
    with open(bad / "model.onnx", "ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError, match="sha256 mismatch"):
        ByteSegmenter.load(bad)

    # missing config.json fields refuse with clear messages
    cases = [
        ("no-inf-win", lambda c: c["student"]["params"].pop("inf_win"),
         r"missing student\.params\.inf_win"),
        ("no-rf", lambda c: c["student"].pop("receptive_field"),
         r"missing student\.receptive_field"),
        ("no-variant", lambda c: c["student"].pop("variant"),
         r"student\.variant"),
        ("no-sha", lambda c: c["files"]["model.onnx"].pop("sha256"),
         r"no sha256 for model\.onnx"),
        ("bad-format", lambda c: c.update(format="other"), r"format"),
        ("rf-mismatch",
         lambda c: c["student"].update(receptive_field=RF + 2),
         r"receptive_field"),
        ("inf-win-too-small",
         lambda c: c["student"]["params"].update(inf_win=32),
         r"inf_win 32 < minimum"),
    ]
    for name, mutate, pattern in cases:
        d = _mutated_pkg(tmp_path, pkg, name, mutate)
        with pytest.raises((ValueError, NotImplementedError),
                           match=pattern):
            ByteSegmenter.load(d)

    # a non-bytefc architecture lists both supported students
    d = _mutated_pkg(tmp_path, pkg, "bad-arch",
                     lambda c: c["student"].update(architecture="s2"))
    with pytest.raises(NotImplementedError, match="bytefc"):
        ByteSegmenter.load(d)

    # missing model.onnx / config.json
    d = tmp_path / "no-onnx"
    shutil.copytree(pkg, d)
    (d / "model.onnx").unlink()
    with pytest.raises(FileNotFoundError, match="model.onnx"):
        ByteSegmenter.load(d)
    with pytest.raises(FileNotFoundError, match="config.json"):
        ByteSegmenter.load(tmp_path / "no-such-dir")


# ---------------------------------------------------------------------------
# 5. torch-free import + inference
# ---------------------------------------------------------------------------
def test_torch_free_import_and_inference(byte_dirs):
    pkg = byte_dirs["res"]["pkg"]
    code = (
        "import sys\n"
        "import microsplit\n"
        "from microsplit.byte_segmenter import ByteSegmenter\n"
        f"seg = ByteSegmenter.load({str(pkg)!r}, threads=1)\n"
        "out = seg.split('Hello world. This is a test.')\n"
        "assert out and isinstance(out, list)\n"
        "assert seg.predict_proba('Hi!').shape == (3,)\n"
        "assert 'torch' not in sys.modules, 'torch was imported'\n"
        "assert 'transformers' not in sys.modules, "
        "'transformers was imported'\n"
        "print('torch-free ok')\n")
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    r = subprocess.run([sys.executable, "-c", code], env=env,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "torch-free ok"


# ---------------------------------------------------------------------------
# 6. the Segmenter API contract
# ---------------------------------------------------------------------------
def test_api_lists_and_spans(byte_dirs):
    seg = ByteSegmenter.load(byte_dirs["gate"]["pkg"], threads=1)
    assert seg.threshold == 0.5

    texts = ["One two. Three four!", "第二条です。ここで終わり。",
             "no boundary at all", "", " \n\t "]
    out = seg.split(texts)
    assert isinstance(out, list) and len(out) == len(texts)
    assert all(isinstance(x, list) for x in out)      # eager, not lazy
    for single, batched in zip(texts, out):
        assert seg.split(single) == batched
        assert seg.split_offsets(single) == seg.split_offsets([single])[0]
        assert seg.boundary_offsets(single) == \
            seg.boundary_offsets([single])[0]
        probs = seg.predict_proba(single)
        assert probs.shape == (len(single),) and probs.dtype == np.float32

    # spans are the boundary offsets converted the Segmenter way and
    # tile the text from 0; the sentences re-join to the text when no
    # newline cuts
    for text in texts:
        spans = seg.split_offsets(text)
        assert spans == offsets_to_spans(text, seg.boundary_offsets(text))
        if "\n" not in text and text.strip():
            assert "".join(seg.split(text)) == text
        starts = [s for s, _e in spans]
        ends = [e for _s, e in spans]
        assert starts == ([0] + ends[:-1] if ends else [])
        assert all(0 <= s < e <= len(text) for s, e in spans)

    # a threshold override changes the boundary set
    seg0 = ByteSegmenter.load(byte_dirs["gate"]["pkg"], threads=1,
                             threshold=0.0)
    assert seg0.threshold == 0.0
    t = texts[0]
    assert len(seg0.split_offsets(t)) >= len(seg.split_offsets(t))


# ---------------------------------------------------------------------------
# 7. the dispatch in microsplit.segmenter (Q34 delivered it as a patch; the
#    lead applied it to the repository on 9 Dec, so the tests run on the
#    repository's own package)
# ---------------------------------------------------------------------------
def test_dispatch_works_in_repo_package(byte_dirs):
    """Segmenter.load + the microsplit CLI work on a packaged byte model,
    in a fresh interpreter that imports the repository's src/ only, and
    neither imports torch."""
    pkg = byte_dirs["res"]["pkg"]
    text = "Hello world. This is a test."
    code = (
        "import sys\n"
        "from microsplit import Segmenter\n"
        "from microsplit.byte_segmenter import ByteSegmenter\n"
        f"seg = Segmenter.load({str(pkg)!r}, threads=1)\n"
        "assert isinstance(seg, ByteSegmenter), type(seg)\n"
        f"direct = ByteSegmenter.load({str(pkg)!r}, threads=1)\n"
        f"assert seg.split({text!r}) == direct.split({text!r})\n"
        "spans = seg.split_offsets('One two. Three four.')\n"
        "assert spans and all(len(s) == 2 for s in spans)\n"
        "assert 'torch' not in sys.modules\n"
        "print('dispatch ok')\n")
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    r = subprocess.run([sys.executable, "-c", code], env=env,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "dispatch ok"

    # the CLI on a packaged byte model
    r = subprocess.run(
        [sys.executable, "-m", "microsplit.cli", "split",
         "--model", str(pkg), "--threshold", "0.0"],
        input="Hello world. This is a test\n",
        capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    assert r.stdout.endswith("\n")
    assert all(line for line in r.stdout.splitlines())
    cli_out = [line for line in r.stdout.splitlines()]
    seg = ByteSegmenter.load(pkg, threads=1, threshold=0.0)
    assert cli_out == seg.split("Hello world. This is a test")


def test_segmenter_load_byte_package(byte_dirs):
    """Segmenter.load returns the byte segmenter for a bytefc package; the
    S1 constructor called directly on one refuses and names the loader."""
    from microsplit import Segmenter

    pkg = byte_dirs["res"]["pkg"]
    seg = Segmenter.load(pkg, threads=1)
    assert isinstance(seg, ByteSegmenter)
    text = "Hello there. This is a test."
    assert seg.split(text) == ByteSegmenter.load(pkg, threads=1).split(text)
    with pytest.raises(ValueError, match="Segmenter.load"):
        Segmenter(pkg, threads=1)
