"""Tests for `tool:<adapter>:<variant>` systems in the final-eval driver:
the common segmentation tools (Punkt, PySBD, spaCy, Stanza, UDPipe 1,
nnsplit, Ersatz, blingfire, anySeg, Trankit, segtok, syntok, razdel;
results/baselines/AUDIT.md) connected to microsplit.final_eval.

Everything runs on SYNTHETIC evalsets roots in tmp_path or tiny texts -
never on data/sateval/evalsets (the benchmark test files).  Each tool is
served by one worker subprocess per (tool, language) batch
(scripts/final_eval/tool_worker.py) in the tool's own environment; the
tests exercise the real subprocess path end to end for the fast tools
(pysbd, punkt, razdel, blingfire, nnsplit) and the stanza offline path.
Heavy-model tools (spacy pipelines, trankit, ersatz) are verified on real
dev texts outside this file (see the Q14 report), keeping this suite fast.
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "final_eval"))
sys.path.insert(0, str(ROOT / "scripts" / "baselines"))

from microsplit import final_eval as fe  # noqa: E402
from microsplit import sateval  # noqa: E402
import run_eval  # noqa: E402  (scripts/final_eval/run_eval.py)

# a few short synthetic texts (en, de, ru, zh) - NOT benchmark data
EN_TEXT = "Dr. Smith went to Washington. He arrived on Jan. 5th, 2020. "
DE_TEXT = "Herr Dr. Mueller fuhr nach Bonn. Dort traf er Frau Meier. Es war kalt."
RU_TEXT = "Мама мыла раму. Кот спит. Привет мир."
ZH_TEXT = "这是第一句。这是第二句。这是第三句。"

SYNTH_SENTENCES = {
    "en": ["Dr. Smith went to Washington.", "He arrived on Jan. 5th, 2020.",
           "It was cold."],
    "de": ["Herr Dr. Müller fuhr nach Bonn.", "Dort traf er Frau Meier.",
           "Es war kalt."],
    "ru": ["Мама мыла раму.", "Кот спит.", "Привет мир."],
    "zh": ["这是第一句。", "这是第二句。", "这是第三句。"],
}


def write_synth_evalsets(root: Path, langs=("en", "de", "ru", "zh"),
                         dataset="ud", variant="clean"):
    """Benchmark-layout evalsets tree with a few synthetic sentences."""
    root = Path(root)
    for lang in langs:
        d = root / lang
        d.mkdir(parents=True, exist_ok=True)
        name = fe.dataset_filename(dataset, variant)
        with open(d / name, "w", encoding="utf-8") as f:
            for s in SYNTH_SENTENCES[lang]:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
    return root


# ---------------------------------------------------------------------------
# spec parsing
# ---------------------------------------------------------------------------

def test_parse_system_tool():
    s = fe.parse_system("tool:pysbd:default")
    assert s.kind == "tool" and s.model == "pysbd"
    assert s.variant == "default"
    assert s.system_id == "tool:pysbd:default:pysbd-0.3.4"
    assert s.threshold is None            # baselines have no threshold
    assert s.model_files() == []          # model files come from the worker
    assert s.extra["venv"] == "main"
    assert s.extra["versions"] == {"pysbd": "0.3.4"}
    assert s.extra["interpreter"].endswith(".venv/bin/python")


def test_parse_system_tool_own_env():
    s = fe.parse_system("tool:ersatz:default")
    assert s.system_id == "tool:ersatz:default:ersatz-1.0.0"
    assert s.extra["venv"] == "ersatz"
    assert s.extra["interpreter"].endswith("envs/ersatz/bin/python")
    assert s.extra["versions"]["torch"].startswith("1.7.1")
    assert fe.tool_interpreter("ersatz").endswith("envs/ersatz/bin/python")


def test_parse_system_tool_errors():
    with pytest.raises(ValueError, match="unknown tool adapter"):
        fe.parse_system("tool:nosuchtool:default")
    with pytest.raises(ValueError, match="bad tool spec"):
        fe.parse_system("tool:pysbd")           # missing variant
    with pytest.raises(ValueError, match="unknown variant"):
        fe.parse_system("tool:pysbd:nosuchvariant")


def test_tool_adapter_module():
    assert fe.tool_adapter_module("pysbd") == "adapter_pysbd"
    assert fe.tool_adapter_module("punkt") == "adapter_nltk_punkt"


# ---------------------------------------------------------------------------
# supported languages (probed in the tool's environment)
# ---------------------------------------------------------------------------

def test_tool_supported_langs():
    assert fe.tool_supported_langs("razdel", "default") == ["ru"]
    assert fe.tool_supported_langs("anyseg", "default") == ["es", "ru"]
    # nnsplit runs in its own py3.10 env; its cache also covers no/sv/uk/zh
    nn = fe.tool_supported_langs("nnsplit", "default")
    assert "zh" in nn and "de" in nn and "tr" in nn
    # punkt: both variants, benchmark languages only
    assert fe.tool_supported_langs("punkt", "fit") == \
        ["de", "en", "es", "fr", "it", "pl", "ru", "tr"]
    pre = fe.tool_supported_langs("punkt", "pretrained")
    assert "cs" in pre and "sv" in pre and "tr" in pre
    assert set(pre) <= set(sateval.LANGS_85)


def test_tool_supported_langs_generic_tools():
    # language-agnostic tools (AUDIT.md): every benchmark language
    for tool in ("blingfire", "syntok", "segtok"):
        assert fe.tool_supported_langs(tool, "default") == list(sateval.LANGS_85)
    # stanza: the 8 languages with pinned snapshot models
    assert fe.tool_supported_langs("stanza", "tokenize") == \
        ["de", "en", "es", "fr", "it", "pl", "ru", "tr"]
    assert fe.tool_supported_langs("udpipe", "tokenize") == \
        ["de", "en", "es", "fr", "it", "pl", "ru", "tr"]


# ---------------------------------------------------------------------------
# ToolSegmenter: one worker subprocess per (tool, language) batch
# ---------------------------------------------------------------------------

def test_tool_segmenter_offsets_semantics():
    seg = fe.ToolSegmenter("pysbd", "default", "en", threads=1)
    try:
        assert seg.versions == {"pysbd": "0.3.4"}
        assert seg.pid > 0
        # raw offsets: smoke semantics (after the last non-whitespace char)
        assert seg.raw_offsets(EN_TEXT) == [29, 59]
        # label positions: official convention (first char of the next
        # segment + final len(text)) - exactly offsets_to_label_positions
        assert seg(EN_TEXT) == fe.offsets_to_label_positions(EN_TEXT, [29, 59])
        assert seg(EN_TEXT) == [30, 60]
        # several requests over the same worker
        assert seg.raw_offsets("A. B. C.") == [8]
    finally:
        seg.close()
        seg.close()      # closing twice is safe


def test_tool_worker_reports_adapter_seconds():
    """run_timing's tool kind times the adapter call inside the worker:
    every response carries adapter_s, and the evaluation path ignores it."""
    seg = fe.ToolSegmenter("pysbd", "default", "en", threads=1)
    try:
        seg.proc.stdin.write(json.dumps({"text": EN_TEXT}) + "\n")
        seg.proc.stdin.flush()
        resp = json.loads(seg._readline())
        assert resp["offsets"] == [29, 59]
        assert isinstance(resp["adapter_s"], float) and resp["adapter_s"] >= 0
        assert seg.raw_offsets(EN_TEXT) == [29, 59]
    finally:
        seg.close()


def test_tool_segmenter_one_worker_per_language():
    segs = {l: fe.ToolSegmenter("pysbd", "default", l, threads=1)
            for l in ("en", "de")}
    try:
        assert segs["en"].pid != segs["de"].pid
        assert segs["en"].raw_offsets(EN_TEXT) == [29, 59]
        assert segs["de"].raw_offsets(DE_TEXT)[0] == 32
    finally:
        for s in segs.values():
            s.close()


def test_tool_segmenter_missing_model_error():
    """punkt fit on a language with no fitted model: the worker's error must
    surface as an exception, never as a zero score."""
    with pytest.raises(RuntimeError, match="benchmark treebank|model"):
        fe.ToolSegmenter("punkt", "fit", "ja", threads=1)


# ---------------------------------------------------------------------------
# evaluate_cell through a tool worker (official scorer + per-block counts)
# ---------------------------------------------------------------------------

def test_evaluate_cell_with_tool():
    seg = fe.ToolSegmenter("pysbd", "default", "en", threads=1)
    try:
        sentences = SYNTH_SENTENCES["en"]
        res = fe.evaluate_cell("en", sentences, seg, threshold=None)
        assert res["threshold"] is None
        assert res["n_sentences"] == 3
        assert res["n_chars"] == len(sateval.separator_for("en").join(sentences))
        assert 0.0 <= res["f1"] <= 1.0
        # per-block counts present and cover every gold sentence
        assert sum(b["n_sentences"] for b in res["blocks"]) == 3
        assert [b["first_sentence"] for b in res["blocks"]] == [0]
    finally:
        seg.close()


# ---------------------------------------------------------------------------
# run_eval.py end to end on a synthetic evalsets root (never the real one)
# ---------------------------------------------------------------------------

def _run_eval_argv(root, out, system, langs, extra=()):
    return ["run_eval.py", "--system", system, "--langs", *langs,
            "--datasets", "ud", "--variants", "clean", "--split", "test",
            "--evalsets-root", str(root), "--out-root", str(out),
            "--threads", "1", *extra]


def test_run_eval_tool_skips_unsupported_languages(tmp_path, monkeypatch,
                                                   capsys):
    """razdel supports only ru: the en/de/zh cells are listed as
    "[not supported]" and never scored; ru is evaluated and its cell JSON
    records tool version and the AUDIT.md contamination flag."""
    root = write_synth_evalsets(tmp_path / "evalsets")
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv",
                        _run_eval_argv(root, out, "tool:razdel:default",
                                       ["en", "de", "ru", "zh"]))
    run_eval.main()
    captured = capsys.readouterr()
    assert captured.out.count("[not supported]") == 3
    assert "does not support this language" in captured.out
    assert "1 evaluated" in captured.out and "3 unsupported" in captured.out

    sid = "tool:razdel:default:razdel-0.5.0"
    doc = fe.load_cell_json(fe.cell_path(out, sid, fe.CellKey("ru", "ud", "clean")))
    assert doc["f1"] > 0.9          # razdel is near-perfect on simple ru text
    assert doc["threshold"] is None
    assert doc["tool"] == "razdel" and doc["tool_variant"] == "default"
    assert doc["tool_version"] == "razdel-0.5.0"
    assert "no trained model" in doc["contamination"]
    assert doc["tool_model_files"] == {}
    # no cell JSON was written for the unsupported languages
    for lang in ("en", "de", "zh"):
        assert not fe.cell_path(out, sid, fe.CellKey(lang, "ud", "clean")).exists()
    # the per-tool coverage record
    cov = json.loads((out / f"{sid.replace(':', '_')}.coverage.json").read_text())
    assert cov["supported"] == ["ru"]
    assert cov["not_supported"] == [l for l in sateval.LANGS_85 if l != "ru"]
    assert cov["tool_version"] == "razdel-0.5.0"
    # the test-access log followed --out-root's parent (never the real
    # one); the run logged the intent (start) and the completion (done)
    # of the one evaluated cell, with provenance in every line
    log = (out.parent / "TEST_LOG.jsonl")
    recs = [json.loads(l) for l in log.read_text().splitlines()]
    assert [r["event"] for r in recs] == ["start", "done"]
    assert {r["cell"] for r in recs} == {"ru/ud__clean"}
    assert all(r["system_id"] == sid for r in recs)
    assert all(len(r["evalset_sha256"]) == 64 for r in recs)
    assert all(r["git_commit"] for r in recs)
    assert recs[0]["evalset_sha256"] == fe.sha256_file(root / "ru" / "ud.jsonl")
    assert recs[1]["f1"] == pytest.approx(doc["f1"])
    assert Path(recs[1]["output_path"]) == fe.cell_path(
        out, sid, fe.CellKey("ru", "ud", "clean"))


def test_run_eval_tool_generic_all_languages(tmp_path, monkeypatch, capsys):
    """blingfire (one generic model, AUDIT.md) runs every requested language,
    including zh with its empty separator; one worker per language."""
    root = write_synth_evalsets(tmp_path / "evalsets")
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv",
                        _run_eval_argv(root, out, "tool:blingfire:default",
                                       ["en", "de", "ru", "zh"]))
    run_eval.main()
    captured = capsys.readouterr()
    assert "[not supported]" not in captured.out
    assert "4 evaluated" in captured.out
    sid = "tool:blingfire:default:blingfire-0.1.8"
    for lang in ("en", "de", "ru", "zh"):
        doc = fe.load_cell_json(
            fe.cell_path(out, sid, fe.CellKey(lang, "ud", "clean")))
        assert doc["lang"] == lang
        assert doc["contamination"].startswith("pattern-based sbd.bin")
    # zh: no separator; the block counts still cover all gold sentences
    doc = fe.load_cell_json(fe.cell_path(out, sid, fe.CellKey("zh", "ud", "clean")))
    assert sum(b["n_sentences"] for b in doc["blocks"]) == 3


def test_run_eval_resumes_and_skips_existing(tmp_path, monkeypatch, capsys):
    """Resumability: an existing cell JSON is skipped, not re-evaluated."""
    root = write_synth_evalsets(tmp_path / "evalsets")
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv",
                        _run_eval_argv(root, out, "tool:pysbd:default", ["en"]))
    run_eval.main()
    first = capsys.readouterr()
    assert "1 evaluated" in first.out
    # second run: the cell exists and no re-evaluation happens
    monkeypatch.setattr(sys, "argv",
                        _run_eval_argv(root, out, "tool:pysbd:default", ["en"]))
    run_eval.main()
    second = capsys.readouterr()
    assert "0 evaluated" in second.out and "1 skipped" in second.out


# ---------------------------------------------------------------------------
# parity with the smoke adapters (the new path must reuse their code)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("adapter,variant,lang,text,treebank", [
    ("adapter_pysbd", "default", "en", EN_TEXT, None),
    ("adapter_pysbd", "default", "de", DE_TEXT, None),
    ("adapter_nltk_punkt", "pretrained", "en", EN_TEXT, None),
    ("adapter_nltk_punkt", "pretrained", "de", DE_TEXT, None),
    ("adapter_nltk_punkt", "fit", "de", DE_TEXT, "German-GSD"),
])
def test_parity_new_path_and_smoke_adapter(adapter, variant, lang, text,
                                           treebank):
    """The new path and the smoke adapter give IDENTICAL offsets on the same
    text (the worker calls the adapter's own segmentation function), and
    the official label positions are exactly the smoke offsets converted
    with offsets_to_label_positions."""
    import importlib
    import os

    if adapter == "adapter_nltk_punkt":
        # SETUP.md: the punkt_tab pickles live under ~/.cache/nltk_data on
        # restricted machines; register the path for the IN-PROCESS smoke
        # call (the worker sets NLTK_DATA itself)
        import nltk
        nltk_dir = os.path.expanduser("~/.cache/nltk_data")
        if not os.path.isdir(nltk_dir):
            pytest.skip("no ~/.cache/nltk_data (punkt pickles not fetched)")
        if nltk_dir not in nltk.data.path:
            nltk.data.path.insert(0, nltk_dir)

    mod = importlib.import_module(adapter)
    tool = {"adapter_pysbd": "pysbd", "adapter_nltk_punkt": "punkt"}[adapter]
    smoke = mod.load(variant, lang, treebank)(text)
    seg = fe.ToolSegmenter(tool, variant, lang, threads=1)
    try:
        raw = seg.raw_offsets(text)
        assert raw == sorted(smoke)
        assert seg(text) == fe.offsets_to_label_positions(text, sorted(smoke))
    finally:
        seg.close()


# ---------------------------------------------------------------------------
# AUDIT.md contamination flags
# ---------------------------------------------------------------------------

def test_tool_contamination_flags():
    # UD-trained models on the benchmark's evalset treebanks
    assert "test treebank overlap" in fe.tool_contamination("stanza", "tokenize", "en")
    assert "GUM" in fe.tool_contamination("stanza", "tokenize", "en")
    # ru: SynTagRus model vs Taiga evalset - no direct overlap
    assert "different treebank" in fe.tool_contamination("stanza", "tokenize", "ru")
    assert "test treebank overlap" in fe.tool_contamination("spacy", "senter", "es")
    assert "no UD" in fe.tool_contamination("spacy", "senter", "en")
    assert "test treebank overlap" in fe.tool_contamination("udpipe", "tokenize", "de")
    assert "test treebank overlap" in fe.tool_contamination("punkt", "fit", "ru")
    assert "overlap" in fe.tool_contamination("spacy", "xx_sent_ud", "ru")
    assert "undocumented" in fe.tool_contamination("punkt", "pretrained", "de")
    assert "rule" in fe.tool_contamination("pysbd", "default", "zh")
    assert "unverified" in fe.tool_contamination("blingfire", "default", "ja")
    assert "no UD treebank overlap" in fe.tool_contamination("ersatz", "default", "de")
    # spacy pipeline shares the senter notes
    assert fe.tool_contamination("spacy", "pipeline", "it") == \
        fe.tool_contamination("spacy", "senter", "it")


# ---------------------------------------------------------------------------
# stanza offline path (pinned HF snapshot + minimal resources.json)
# ---------------------------------------------------------------------------

def test_stanza_offline_bench():
    """Stanza has no stanza cache on this rebuild and fetching resources.json
    is forbidden; the bench path loads the AUDIT.md-recorded default model
    straight from the fetch_assets-pinned HF snapshot (verified offsets on
    this machine)."""
    seg = fe.ToolSegmenter("stanza", "tokenize", "de", threads=1)
    try:
        text = "Herr Dr. Müller fuhr nach Bonn. Dort traf er Frau Meier am 3. Januar."
        assert seg.raw_offsets(text) == [31, 69]
        assert seg.versions == {"stanza": "1.15.1"}
        assert len(seg.model_files) == 1
        assert seg.model_files[0].endswith(
            "models--stanfordnlp--stanza-de/snapshots/"
            "e7acb8e5f0ff683032c9c60fe95c2a003c672a16/"
            "models/tokenize/combined_nocharlm.pt")
    finally:
        seg.close()
