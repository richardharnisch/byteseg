"""Tests for the PyTorch weights in the released byte-student package
(Q40): package_model.py --byte-checkpoint (byte mode).

The project brief ships the student "as ONNX and PyTorch weights with
a model card"; --byte-checkpoint adds the weights to a byte release:

1. the trainer's best.pt is verified against the export BEFORE
   anything is written into --out: the checkpoint sha256 the export's
   student.json records (export_byte_student.py writes it under
   source_checkpoint), or - for an export without that record - parity:
   the checkpoint rebuilt with byte_student.load_checkpoint vs the
   model.onnx being packaged (onnxruntime), on a fixed multilingual
   text, at the export's own tolerance (max |sigmoid difference| <
   1e-4, the gate export_byte_student.py applies to PyTorch-vs-ONNX);
2. pytorch_model.pt holds ONLY the state dict, the ByteStudentConfig
   fields as a plain dict and the threshold matching the release's
   student.json, so it loads with torch.load(..., weights_only=True),
   and byte_student.load_release_weights rebuilds a model whose
   logits match the packaged ONNX's within that same tolerance;
3. config.json records its sha256 + size under "files" next to the
   other files, but the torch-free inference path never needs the
   file: Segmenter.load works with the weights present, absent and
   corrupt (ByteSegmenter verifies model.onnx, and student.json only
   when both the entry and the file exist; other "files" entries are
   ignored);
4. without --byte-checkpoint the package is today's: no
   pytorch_model.pt, the "files" map and the model card unchanged.

Layers (CPU, tiny random-initialised byte students - nothing is
trained; the trainer's own save_checkpoint builds the checkpoints and
the export is export_byte_student.py itself, run as a subprocess like
tests/test_byte_segmenter.py does; everything under pytest tmp_path,
no test or dev data is read, every test well under 60 s).
"""
from __future__ import annotations

import hashlib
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

EXPORT_SCRIPT = ROOT / "scripts" / "student" / "export_byte_student.py"
PACKAGER = ROOT / "scripts" / "release" / "package_model.py"

DILATIONS = (1, 2, 4, 8, 16)
RF = 63
TOL = 1e-4         # export_byte_student.py's own parity gate
# the parity text of these tests (invented, multilingual, >= 2000 bytes)
PARITY_TEXT = (
    "Hello there. General Kenobi. 你好世界。स्वागत है। สวัสดีครับ مرحبا. "
    "Doc one. Doc two. Пел я мёд, и мне было весело в тот день. "
    "東京は晴れです。今日はいい天気ですね。それではまた。 "
    "សូមស្វាគណ៍។ ដំណឹងសម្រាប់ពិភពលោក។ မြန်မာဘာသာစការា။ "
    "Ήλιος λάμπει πάνω από την πόλη. Is this the end? ") * 6


def _run(cmd) -> subprocess.CompletedProcess:
    r = subprocess.run([str(c) for c in cmd], capture_output=True,
                       text=True)
    assert r.returncode == 0, \
        f"{' '.join(str(c) for c in cmd)}\n{r.stdout}\n{r.stderr}"
    return r


def _sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _rows(text: str) -> np.ndarray:
    """(2, L) int64 byte rows (the text and itself rotated by 5 bytes)."""
    enc = np.frombuffer(text.encode("utf-8"), dtype=np.uint8)
    return np.stack([enc, np.roll(enc, 5)]).astype(np.int64)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x.astype(np.float64)))


def _onnx_logits(onnx_path, rows) -> np.ndarray:
    from microsplit.students import _Onnx

    return np.asarray(_Onnx(onnx_path, 1).run("bytes", rows))


# ---------------------------------------------------------------------------
# fixtures: build -> checkpoint -> export -> package (nothing trained)
# ---------------------------------------------------------------------------
def _tiny_pair(base: Path, cfg: bs.ByteStudentConfig):
    """Two checkpoints of one config (random init, seeds 0 and 1): the
    export is made from the seed-0 one, the seed-1 one is a checkpoint
    the export was NOT made from."""
    ckpt = base / "best.pt"
    other = base / "other-seed.pt"
    bs.save_checkpoint(bs.build_model(cfg, seed=0).eval(), cfg, ckpt,
                      threshold=0.5)
    bs.save_checkpoint(bs.build_model(cfg, seed=1).eval(), cfg, other,
                      threshold=0.5)
    return ckpt, other


@pytest.fixture(scope="session")
def tiny(tmp_path_factory):
    """A tiny "res" byte student: the trainer's own checkpoint ->
    export_byte_student.py export -> release package WITH
    --byte-checkpoint; plus the other-seed checkpoint for refusals."""
    base = tmp_path_factory.mktemp("q40") / "tiny"
    base.mkdir()
    cfg = bs.ByteStudentConfig(name="byte_q40_tiny", dim=16, width=24,
                               dilations=DILATIONS, variant="res")
    ckpt, other = _tiny_pair(base, cfg)
    export = base / "export"
    _run([sys.executable, EXPORT_SCRIPT, ckpt, export, "--threads", "1"])
    pkg = base / "pkg"
    _run([sys.executable, PACKAGER, "--byte-student-dir", export,
          "--out", pkg, "--byte-checkpoint", ckpt])
    return {"cfg": cfg, "ckpt": ckpt, "other": other, "export": export,
            "pkg": pkg}


@pytest.fixture(scope="session")
def no_sha(tmp_path_factory):
    """A "hash"-variant export whose student.json records NO checkpoint
    sha256 (the parity fallback): built like the tiny one, then the
    source_checkpoint record is removed from the export's student.json."""
    base = tmp_path_factory.mktemp("q40") / "hash"
    base.mkdir()
    cfg = bs.ByteStudentConfig(name="byte_q40_hash", dim=16, width=24,
                               dilations=DILATIONS, variant="hash",
                               hash_orders=(3, 4), hash_buckets=4099,
                               hash_dim=8)
    ckpt, other = _tiny_pair(base, cfg)
    export = base / "export"
    _run([sys.executable, EXPORT_SCRIPT, ckpt, export, "--threads", "1"])
    doc = json.loads((export / "student.json").read_text(encoding="utf-8"))
    doc.pop("source_checkpoint", None)
    (export / "student.json").write_text(
        json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")
    return {"cfg": cfg, "ckpt": ckpt, "other": other, "export": export}


# ---------------------------------------------------------------------------
# 1 + 2. the weights match the packaged ONNX
# ---------------------------------------------------------------------------
def test_release_weights_match_the_onnx_model(tiny):
    """pytorch_model.pt loads with torch.load(..., weights_only=True),
    holds only state dict + config + threshold (no optimizer or RNG
    state), and load_release_weights rebuilds a model whose logits
    match the packaged ONNX on the multilingual parity text within the
    export's tolerance."""
    import torch

    pkg = Path(tiny["pkg"])
    pt = pkg / "pytorch_model.pt"
    assert pt.is_file()
    doc = torch.load(pt, map_location="cpu", weights_only=True)
    assert set(doc) == {"format", "config", "threshold", "state_dict"}
    assert doc["format"] == bs.RELEASE_WEIGHTS_FORMAT
    # the ByteStudentConfig fields, with the threshold that matches the
    # release's student.json
    assert doc["config"] == dict(tiny["cfg"].to_dict(), threshold=0.5)
    assert doc["threshold"] == 0.5
    model, threshold = bs.load_release_weights(pt)
    assert threshold == 0.5
    assert not model.training
    # the state dict is the checkpoint's
    ref, _cfg, _meta = bs.load_checkpoint(tiny["ckpt"])
    assert {k: v.shape for k, v in model.state_dict().items()} == \
        {k: v.shape for k, v in ref.state_dict().items()}
    assert torch.equal(model.state_dict()["head.weight"],
                       ref.state_dict()["head.weight"])

    # config.json records sha256 + size next to the other files
    cfg = json.loads((pkg / "config.json").read_text(encoding="utf-8"))
    assert cfg["files"]["pytorch_model.pt"]["sha256"] == _sha(pt)
    assert cfg["files"]["pytorch_model.pt"]["bytes"] == pt.stat().st_size

    # the rebuilt model matches the packaged ONNX within the export's
    # tolerance (max |sigmoid difference| < 1e-4)
    rows = _rows(PARITY_TEXT)
    assert rows.shape[1] >= 2000
    with torch.inference_mode():
        lt = model(torch.from_numpy(rows)).numpy()
    lo = _onnx_logits(pkg / "model.onnx", rows)
    diff = float(np.abs(_sigmoid(lt) - _sigmoid(lo)).max())
    assert diff < TOL, diff


def test_threshold_override_reaches_the_weights(tiny, tmp_path):
    """--threshold rewrites the threshold everywhere it is read: the
    release student.json, config.json AND pytorch_model.pt agree."""
    pkg = tmp_path / "pkg-thr"
    _run([sys.executable, PACKAGER, "--byte-student-dir", tiny["export"],
          "--out", pkg, "--threshold", "0.7",
          "--byte-checkpoint", tiny["ckpt"]])
    rel = json.loads((pkg / "student.json").read_text(encoding="utf-8"))
    cfg = json.loads((pkg / "config.json").read_text(encoding="utf-8"))
    _model, threshold = bs.load_release_weights(pkg / "pytorch_model.pt")
    assert rel["threshold"] == cfg["threshold"] == threshold == 0.7


# ---------------------------------------------------------------------------
# 1. refusals: a checkpoint the export was NOT made from
# ---------------------------------------------------------------------------
def test_checkpoint_from_a_different_seed_is_refused(tiny, tmp_path):
    """A different-seed checkpoint (same config) is refused by the
    sha256 the export's student.json records, before anything is
    written into --out."""
    out = tmp_path / "pkg-refused"
    r = subprocess.run(
        [sys.executable, str(PACKAGER), "--byte-student-dir",
         str(tiny["export"]), "--out", str(out),
         "--byte-checkpoint", str(tiny["other"])],
        capture_output=True, text=True)
    assert r.returncode != 0
    assert "sha256" in (r.stdout + r.stderr)
    assert "refusing" in (r.stdout + r.stderr)
    assert not out.exists() or not any(out.iterdir())


def test_parity_fallback_accepts_and_refuses(no_sha, tmp_path):
    """Without the sha256 record (a "hash" variant, exercising a non-res
    model through the whole path) the checkpoint is verified by PARITY:
    the right one packages and load_release_weights matches the ONNX,
    the other-seed one is refused by the parity gate."""
    pkg = tmp_path / "pkg-parity"
    _run([sys.executable, PACKAGER, "--byte-student-dir", no_sha["export"],
          "--out", pkg, "--byte-checkpoint", no_sha["ckpt"]])
    model, threshold = bs.load_release_weights(pkg / "pytorch_model.pt")
    assert threshold == 0.5
    import torch

    rows = _rows(PARITY_TEXT)
    with torch.inference_mode():
        lt = model(torch.from_numpy(rows)).numpy()
    lo = _onnx_logits(pkg / "model.onnx", rows)
    diff = float(np.abs(_sigmoid(lt) - _sigmoid(lo)).max())
    assert diff < TOL, diff

    out = tmp_path / "pkg-parity-refused"
    r = subprocess.run(
        [sys.executable, str(PACKAGER), "--byte-student-dir",
         str(no_sha["export"]), "--out", str(out),
         "--byte-checkpoint", str(no_sha["other"])],
        capture_output=True, text=True)
    assert r.returncode != 0
    assert "parity FAILED" in (r.stdout + r.stderr)
    assert "refusing" in (r.stdout + r.stderr)
    assert not out.exists() or not any(out.iterdir())


# ---------------------------------------------------------------------------
# 3. the torch-free inference package never needs the file
# ---------------------------------------------------------------------------
def test_segmenter_load_ignores_the_weights(tiny, tmp_path):
    """Segmenter.load works on the packaged directory with the weights,
    without the file and with a corrupt one: the torch-free inference
    package verifies model.onnx (+ student.json when present) and
    ignores the pytorch_model.pt entry."""
    from microsplit import Segmenter
    from microsplit.byte_segmenter import ByteSegmenter

    text = "Hello world. This is a test! 你好世界。"
    with_w = Segmenter.load(tiny["pkg"], threads=1)
    assert isinstance(with_w, ByteSegmenter)
    assert with_w.split(text)

    no_w = tmp_path / "pkg-no-weights"
    shutil.copytree(tiny["pkg"], no_w)
    (no_w / "pytorch_model.pt").unlink()
    assert Segmenter.load(no_w, threads=1).split(text) == \
        with_w.split(text)

    corrupt = tmp_path / "pkg-corrupt-weights"
    shutil.copytree(tiny["pkg"], corrupt)
    with open(corrupt / "pytorch_model.pt", "ab") as f:
        f.write(b"not a torch file")
    assert Segmenter.load(corrupt, threads=1).split(text) == \
        with_w.split(text)


# ---------------------------------------------------------------------------
# 4. without the flag the package is today's
# ---------------------------------------------------------------------------
def test_without_the_flag_no_pytorch_weights(tiny, tmp_path):
    """Without --byte-checkpoint the package has no pytorch_model.pt,
    its config.json "files" map is today's two entries, and the model
    card carries no PyTorch section (the with-weights package's card
    does); model.onnx and student.json are the same bytes either way."""
    pkg = tmp_path / "pkg-plain"
    _run([sys.executable, PACKAGER, "--byte-student-dir", tiny["export"],
          "--out", pkg])
    assert not (pkg / "pytorch_model.pt").exists()
    cfg = json.loads((pkg / "config.json").read_text(encoding="utf-8"))
    assert set(cfg["files"]) == {"model.onnx", "student.json"}
    card = (pkg / "README.md").read_text(encoding="utf-8")
    assert "PyTorch weights" not in card
    assert (pkg / "model.onnx").read_bytes() == \
        (Path(tiny["pkg"]) / "model.onnx").read_bytes()
    assert (pkg / "student.json").read_bytes() == \
        (Path(tiny["pkg"]) / "student.json").read_bytes()

    card_w = (Path(tiny["pkg"]) / "README.md").read_text(encoding="utf-8")
    assert "## PyTorch weights" in card_w
    assert "load_release_weights" in card_w
    assert "[research]" in card_w
    # the with-weights card is the plain card plus exactly the PyTorch
    # section (the packaged-at row's timestamp is the one other
    # difference: normalise it away)
    def _no_ts(c: str) -> str:
        return re.sub(r"packaged at \| [0-9T:Z-]+",
                      "packaged at | TS", c)

    stripped = (card_w[:card_w.index("## PyTorch weights")]
               + card_w[card_w.index("## Training data"):])
    assert _no_ts(stripped) == _no_ts(card)


def test_card_sections_replace_the_template_and_refuse_todo(tiny, tmp_path):
    """--card-sections replaces the template from "## Training data" on
    (the generated model facts stay) and is refused while the file still
    holds a TODO, before anything is written."""
    sections = tmp_path / "sections.md"
    sections.write_text("## Training data\n\nSome web text.\n\n"
                        "## Licence\n\nMIT.\n", encoding="utf-8")
    pkg = tmp_path / "pkg-card"
    _run([sys.executable, PACKAGER, "--byte-student-dir", tiny["export"],
          "--out", pkg, "--card-sections", sections])
    card = (pkg / "README.md").read_text(encoding="utf-8")
    assert "## Model facts" in card
    assert card[card.index("## Training data"):] == \
        sections.read_text(encoding="utf-8")
    assert "TODO" not in card

    todo = tmp_path / "todo.md"
    todo.write_text("## Training data\n\nTODO(lead): fill in.\n",
                    encoding="utf-8")
    bad = tmp_path / "pkg-todo"
    r = subprocess.run([sys.executable, str(PACKAGER), "--byte-student-dir",
                        str(tiny["export"]), "--out", str(bad),
                        "--card-sections", str(todo)],
                       capture_output=True, text=True)
    assert r.returncode != 0
    assert "still contains TODO" in (r.stdout + r.stderr)
    assert not bad.exists() or not any(bad.iterdir())
