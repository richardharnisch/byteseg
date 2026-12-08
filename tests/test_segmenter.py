"""Tests for the installable inference package (microsplit.Segmenter, CLI).

Layers:

1. import hygiene: ``import microsplit`` in a fresh interpreter must not
   import torch (the package's inference dependencies are numpy,
   onnxruntime, tokenizers only);
2. tokenizer identity: the shipped tokenizer.json loaded with the
   ``tokenizers`` library produces the SAME token ids and offset mappings
   as transformers' AutoTokenizer (what microsplit.students uses) on the
   parity texts and edge cases - the dependency decision of Q12;
3. sentence-string convention: offsets_to_sentences == a literal
   transcription of wtpsplit 2.2.2's split assembly
   (indices_to_sentences + split_on_input_newlines) over synthetic
   probability patterns on tricky texts (the model-level equivalence of
   offsets_from_probs itself is covered by tests/test_fastinfer.py);
4. parity with the measured code path: Segmenter vs
   microsplit.students.StudentS1 (same ONNX exports, threads=1) on short
   slices of data/sateval/evalsets/<lang>/ud.jsonl for en, ru, hi, ko, zh,
   ar (20 texts per language) plus one >1024-token text per language:
   bitwise-equal predict_proba, equal boundary offsets converted to spans
   the same way (microsplit.segmenter.offsets_to_spans), equal split()
   strings, for fp32 and int8 (skipped when the untrained exports in
   results/speed2/students/ are absent - they are regenerable via
   scripts/speed2/students_prep.py);
5. API behavior: eager lists, shapes, threshold override, model-dir
   validation (sha256, format, architecture, missing files);
6. CLI: stdin blank-line blocks, FILE inputs, --offsets JSON lines,
   --threads/--threshold, $MICROSPLIT_MODEL, error exit codes.

Run (light job rules):
    OMP_NUM_THREADS=1 nice -n 15 .venv/bin/python -m pytest \
        tests/test_segmenter.py -q
"""
from __future__ import annotations

import io
import json
import os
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

from microsplit import Segmenter  # noqa: E402
from microsplit.fastinfer import offsets_from_probs  # noqa: E402
from microsplit.segmenter import (  # noqa: E402
    offsets_to_sentences, offsets_to_spans)
from microsplit.ud_text import segments_to_offsets  # noqa: E402

STUDENT = "s1_8L_d192_w128"
EXPORTS = ROOT / "results" / "speed2" / "students"
LANGS = ("en", "ru", "hi", "ko", "zh", "ar")
SHORT_PER_LANG = 20          # parity texts per language (criterion: 20)

EDGE_TEXTS = [
    "", " ", "\n", "\n\n", "  Hello world. This is a test  ",
    "Hello world. This is a test",
    "One.\n\nTwo. ", "A.\n\nB.", "a\r\nb\nc.", "  leading only.",
    "trailing only.   ", "no boundary at all", "Tabs\there. And\tthere.",
    "Multiple   spaces   between.   Sentences.",
    "\nLeading newlines. Text.\n\nSecond paragraph here. End.\n",
    "emoji \U0001F600 mid. text.",
]


# ---------------------------------------------------------------------------
# texts
# ---------------------------------------------------------------------------
def _eval_lines(lang: str, n: int) -> list[str]:
    p = ROOT / "data" / "sateval" / "evalsets" / lang / "ud.jsonl"
    if not p.is_file():
        pytest.skip(f"{p} not found")
    return [json.loads(l) for l in
            p.read_text(encoding="utf-8").splitlines()[:n]]


def short_texts() -> list[str]:
    """20 texts per script (criterion's parity texts)."""
    out: list[str] = []
    for lang in LANGS:
        out.extend(_eval_lines(lang, SHORT_PER_LANG))
    return out


def long_texts() -> list[str]:
    """One >1024-token text per script (exercises the multi-chunk plan)."""
    out: list[str] = []
    for lang in LANGS:
        out.append(" ".join(_eval_lines(lang, 60)))
    return out


# ---------------------------------------------------------------------------
# fixture: packaged model directories (as the release flow creates them)
# ---------------------------------------------------------------------------
def _export_onnx(prec: str) -> Path:
    name = (f"{STUDENT}.onnx" if prec == "fp32"
            else f"{STUDENT}.int8.onnx")
    p = EXPORTS / name
    if not p.is_file():
        pytest.skip(f"{p} not found (regenerate with "
                    "scripts/speed2/students_prep.py)")
    return p


@pytest.fixture(scope="session")
def model_dirs(tmp_path_factory) -> dict:
    base = tmp_path_factory.mktemp("models")
    dirs = {}
    for prec in ("fp32", "int8"):
        out = base / f"{STUDENT}-{prec}"
        r = subprocess.run(
            [sys.executable,
             str(ROOT / "scripts" / "release" / "package_model.py"),
             "--onnx", str(_export_onnx(prec)),
             "--out", str(out)],
            capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        dirs[prec] = out
    return dirs


# ---------------------------------------------------------------------------
# 1. import hygiene
# ---------------------------------------------------------------------------
def test_import_microsplit_without_torch():
    code = ("import sys; import microsplit; "
            "assert 'torch' not in sys.modules, 'torch was imported'; "
            "assert 'transformers' not in sys.modules, "
            "'transformers was imported'; print(microsplit.__version__)")
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    r = subprocess.run([sys.executable, "-c", code], env=env,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "0.1.0"


# ---------------------------------------------------------------------------
# 2. tokenizer identity (tokenizers vs transformers)
# ---------------------------------------------------------------------------
def test_tokenizer_identity(model_dirs):
    from transformers import AutoTokenizer
    from tokenizers import Tokenizer

    hf = AutoTokenizer.from_pretrained("facebookAI/xlm-roberta-base")
    tk = Tokenizer.from_file(
        str(model_dirs["fp32"] / "tokenizer.json"))
    texts = short_texts() + EDGE_TEXTS
    enc = hf(texts, add_special_tokens=False, padding=True,
             return_offsets_mapping=True, verbose=False)
    encodings = tk.encode_batch(texts, add_special_tokens=False)
    m = max(len(e.ids) for e in encodings)
    for i in range(len(texts)):
        ids = list(enc["input_ids"][i])
        offs = [list(o) for o in enc["offset_mapping"][i]]
        k = len(encodings[i].ids)
        assert ids[:k] == encodings[i].ids
        assert offs[:k] == [list(o) for o in encodings[i].offsets]
        # transformers pads to the longest text with <pad> and (0, 0)
        assert ids[k:] == [hf.pad_token_id] * (m - k)
        assert offs[k:] == [[0, 0]] * (m - k)


# ---------------------------------------------------------------------------
# 3. sentence-string convention == wtpsplit's split assembly
# ---------------------------------------------------------------------------
def _wtpsplit_assembly(text, probs, threshold):
    """Literal transcription of wtpsplit 2.2.2 SaT.split (no paragraphs,
    no length constraints): indices_to_sentences + split_on_input_newlines
    (wtpsplit/__init__.py:1326-1337)."""
    from wtpsplit.utils import indices_to_sentences

    idx = np.where(np.asarray(probs) > threshold)[0]
    sentences = indices_to_sentences(text, idx, strip_whitespace=False)
    new = []
    last = len(sentences) - 1
    for i, s in enumerate(sentences):
        if i < last and s.endswith("\n"):
            s = s[:-1]
        new.extend(s.split("\n"))
    return new


def test_offsets_to_sentences_is_wtpsplit_convention():
    rng = np.random.default_rng(0)
    texts = EDGE_TEXTS + short_texts()[:6]
    for text in texts:
        n = len(text)
        nz = [i for i, c in enumerate(text) if not c.isspace()]
        patterns = [np.zeros(n)] if not nz else []
        for _ in range(30 if nz else 0):
            probs = np.zeros(n)
            for i in rng.choice(nz, size=min(len(nz), rng.integers(0, 6)),
                                replace=False):
                probs[i] = float(rng.uniform(0.3, 0.9))
            patterns.append(probs)
        for probs in patterns:
            offs = offsets_from_probs(text, probs, 0.5)
            mine = offsets_to_sentences(text, offs)
            theirs = _wtpsplit_assembly(text, probs, 0.5)
            assert mine == theirs, (text, probs.tolist())
            # and the repo's own equivalence still holds on top
            assert offs == segments_to_offsets(text, theirs), text


def test_offsets_to_spans_tiles_and_matches_offsets():
    text = "  Hello world. This is a test  "
    offs = {12, 27}
    spans = offsets_to_spans(text, offs)
    assert spans == [(0, 12), (12, 27)]
    # ends are exactly the boundary offsets; starts tile from 0
    assert [e for _s, e in spans] == sorted(offs)
    assert [s for s, _e in spans] == [0] + [e for _s, e in spans[:-1]]


# ---------------------------------------------------------------------------
# 4. parity with StudentS1 (the measured code path)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("prec", ["fp32", "int8"])
def test_parity_student_s1(model_dirs, prec):
    from microsplit.students import S1_CONFIGS, StudentS1

    seg = Segmenter.load(model_dirs[prec], threads=1)
    stu = StudentS1(S1_CONFIGS[STUDENT], _export_onnx(prec), threads=1)

    for name, texts in (("short", short_texts()),
                        ("long", long_texts())):
        # the criterion: split_offsets == boundary_offsets converted the
        # same way (microsplit.segmenter.offsets_to_spans)
        ref_offsets = stu.boundary_offsets(texts)
        got_spans = seg.split_offsets(texts)
        assert [offsets_to_spans(t, o)
                for t, o in zip(texts, ref_offsets)] == got_spans

        # split() strings agree with the reference offsets (cross-engine:
        # the reference side runs StudentS1, not the Segmenter)
        assert [offsets_to_sentences(t, o)
                for t, o in zip(texts, ref_offsets)] == seg.split(texts)

        # raw model probabilities are bitwise equal on a subset
        sub = texts[:10]
        for r, g in zip(stu.char_probs(sub), seg.predict_proba(sub)):
            assert np.array_equal(r, g)
            assert g.dtype == np.float32

    # single-string input takes the same path as list input
    t = short_texts()[0]
    assert seg.split(t) == seg.split([t])[0]
    assert seg.split_offsets(t) == seg.split_offsets([t])[0]
    assert seg.boundary_offsets(t) == stu.boundary_offsets(t)


# ---------------------------------------------------------------------------
# 5. API behavior
# ---------------------------------------------------------------------------
def test_api_eager_shapes_threshold(model_dirs):
    seg = Segmenter.load(model_dirs["int8"], threads=1)
    assert seg.threshold == 0.5          # the model's fixed threshold

    texts = short_texts()[:4]
    out = seg.split(texts)
    assert isinstance(out, list) and len(out) == len(texts)
    assert all(isinstance(x, list) for x in out)   # eager, not generators
    single = seg.split(texts[0])
    assert single == out[0]

    probs = seg.predict_proba("Hello world. This is a test")
    assert probs.shape == (27,) and probs.dtype == np.float32
    assert seg.predict_proba("").shape == (0,)
    assert seg.predict_proba(" ").shape == (1,) and seg.predict_proba(" ")[0] == 0.0

    # no newlines: the sentences join back to the original text
    t = "Hello world. This is a test"
    assert "".join(seg.split(t)) == t

    # threshold override: more boundaries at a lower threshold
    n_default = sum(len(s) for s in seg.split_offsets(texts))
    seg0 = Segmenter.load(model_dirs["int8"], threads=1, threshold=0.0)
    assert seg0.threshold == 0.0
    n_zero = sum(len(s) for s in seg0.split_offsets(texts))
    assert n_zero > n_default


def test_api_validation(model_dirs, tmp_path):
    good_cfg = json.loads(
        (model_dirs["fp32"] / "config.json").read_text(encoding="utf-8"))

    def make_dir(cfg, name, onnx_bytes=b"xx", with_onnx=True,
                 with_tokenizer=True):
        d = tmp_path / name
        d.mkdir()
        (d / "config.json").write_text(
            json.dumps(cfg), encoding="utf-8")
        if with_onnx:
            (d / "model.onnx").write_bytes(onnx_bytes)
        if with_tokenizer:
            (d / "tokenizer.json").write_bytes(b"{}")
        return d

    # sha256 mismatch is rejected
    with pytest.raises(ValueError, match="sha256 mismatch"):
        Segmenter.load(make_dir(dict(good_cfg), "bad-sha"))

    # wrong format / architecture / missing files
    with pytest.raises(ValueError, match="format"):
        Segmenter.load(make_dir(dict(good_cfg, format="other"), "bad-fmt"))
    cfg = json.loads(json.dumps(good_cfg))
    cfg["student"]["architecture"] = "s2"
    with pytest.raises(NotImplementedError, match="S1"):
        Segmenter.load(make_dir(cfg, "bad-arch"))
    with pytest.raises(FileNotFoundError, match="model.onnx"):
        Segmenter.load(make_dir(json.loads(json.dumps(good_cfg)),
                                "no-onnx", with_onnx=False))
    with pytest.raises(FileNotFoundError, match="config.json"):
        Segmenter.load(tmp_path / "no-such-dir")


# ---------------------------------------------------------------------------
# 6. CLI
# ---------------------------------------------------------------------------
def _run_cli(monkeypatch, argv, stdin=None):
    from microsplit import cli

    if stdin is not None:
        monkeypatch.setattr(sys, "stdin", io.StringIO(stdin))
    buf = io.StringIO()
    monkeypatch.setattr(sys, "stdout", buf)
    rc = cli.main(argv)
    return rc, buf.getvalue()


def test_cli_stdin_blocks(monkeypatch, model_dirs):
    stdin = "Doc one has two sentences. Here is the second.\n\n\n" \
            "Doc two here. Short.\n"
    rc, out = _run_cli(
        monkeypatch, ["split", "--model", str(model_dirs["int8"])],
        stdin=stdin)
    assert rc == 0
    blocks = out.rstrip("\n").split("\n\n")
    assert len(blocks) == 2                    # one block per document
    assert all("\n\n" not in b for b in blocks)
    seg = Segmenter.load(model_dirs["int8"], threads=1)
    assert blocks[0].splitlines() == seg.split(
        "Doc one has two sentences. Here is the second.")
    assert blocks[1].splitlines() == seg.split("Doc two here. Short.")


def test_cli_files_and_offsets(monkeypatch, model_dirs, tmp_path):
    seg = Segmenter.load(model_dirs["int8"], threads=1)
    docs = ["First file. Two sentences.", "Second file, one sentence."]
    files = []
    for i, doc in enumerate(docs):
        p = tmp_path / f"doc{i}.txt"
        p.write_text(doc, encoding="utf-8")
        files.append(p)
    rc, out = _run_cli(
        monkeypatch, ["split", "--model", str(model_dirs["int8"]),
                      "--offsets", *[str(p) for p in files]])
    assert rc == 0
    blocks = out.rstrip("\n").split("\n\n")
    assert len(blocks) == 2
    for block, doc in zip(blocks, docs):
        spans = [tuple(json.loads(line))
                 for line in block.splitlines()]
        assert spans == seg.split_offsets(doc)

    # empty stdin -> no documents, no output
    rc, out = _run_cli(
        monkeypatch, ["split", "--model", str(model_dirs["int8"])],
        stdin="")
    assert rc == 0 and out == ""


def test_cli_model_env_and_errors(monkeypatch, model_dirs, tmp_path):
    monkeypatch.setenv("MICROSPLIT_MODEL", str(model_dirs["int8"]))
    rc, out = _run_cli(monkeypatch, ["split"], stdin="One sentence.\n")
    assert rc == 0 and out == "One sentence.\n"

    monkeypatch.delenv("MICROSPLIT_MODEL", raising=False)
    rc, out = _run_cli(monkeypatch, ["split"], stdin="x")
    assert rc == 2 and out == ""
    rc, out = _run_cli(
        monkeypatch, ["split", "--model", str(tmp_path / "no-model")],
        stdin="x")
    assert rc == 1                            # Segmenter.load raises


def test_cli_module_entry(model_dirs):
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    r = subprocess.run(
        [sys.executable, "-m", "microsplit.cli", "split",
         "--model", str(model_dirs["int8"]),
         "--threshold", "0.0"],
        input="Hello world. This is a test\n",
        capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    assert r.stdout.endswith("\n")
    assert all(line for line in r.stdout.splitlines())
