"""Tests for the secondary evaluations (microsplit.secondary_eval +
scripts/final_eval/run_secondary.py): the paper's three side protocols --
sentence pairs (SaT's short-sequence protocol), tweets (document-mode
short-sequences files) and SEPP-NLG 2021 subtask 1 with the OFFICIAL
scorer -- through exactly the segmenter run_eval.py uses.

Everything runs on synthetic trees under tmp_path (never on
data/sateval/evalsets, data/sepp/*/test or data/sepp/*/surprise_test);
the system is a deterministic synthetic boundary segmenter (the
final_eval.system_boundary_segmenter call is monkeypatched, so no SaT or
student model is ever loaded), except the SEPP scorer, which is the real
official script run as a subprocess on a synthetic 2-document zip.
A session fixture asserts the real test log
(results/final/TEST_LOG.jsonl) is never written by any test.
"""
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "final_eval"))

from microsplit import final_eval as fe  # noqa: E402
from microsplit import sateval  # noqa: E402
from microsplit import secondary_eval as se  # noqa: E402
import run_eval  # noqa: E402  (scripts/final_eval/run_eval.py)
import run_secondary  # noqa: E402  (scripts/final_eval/run_secondary.py)


# ---------------------------------------------------------------------------
# the real test log is never written by any test (whole session)
# ---------------------------------------------------------------------------

def foreign_appends(before: bytes, after: bytes, tmp_markers) -> list:
    """Lines appended to the real log during a test session that a test
    could have written: the log must be append-only (its earlier bytes
    unchanged), and every appended line must come from a real evaluation
    run - a command line that is neither pytest's argv (an in-process
    run_eval/run_secondary call) nor one naming a pytest temporary
    directory (a subprocess run on synthetic roots).  Real test
    evaluations may run beside the suite (they append legitimately); a
    final line still being written (no newline yet) is ignored."""
    if not after.startswith(before):
        return ["the log's earlier contents changed (not append-only)"]
    bad = []
    for line in after[len(before):].decode("utf-8", "replace").split("\n")[:-1]:
        if not line.strip():
            continue
        try:
            cmd = str(json.loads(line).get("command_line", ""))
        except json.JSONDecodeError:
            bad.append(f"unparsable line: {line[:200]}")
            continue
        if "pytest" in cmd or any(m and m in cmd for m in tmp_markers):
            bad.append(line[:300])
    return bad


@pytest.fixture(scope="session", autouse=True)
def real_test_log_untouched(tmp_path_factory):
    """No test may write to the one real log (nor create it).  It may grow
    during the session only through real evaluation runs going on beside
    the suite; foreign_appends() tells the two apart."""
    p = Path(run_eval.REAL_TEST_LOG)
    existed = p.exists()
    before = p.read_bytes() if existed else b""
    markers = (str(tmp_path_factory.getbasetemp().parent), "pytest-of-")
    yield
    if not existed:
        assert not p.exists(), f"the real test log {p} was created by the tests"
        return
    bad = foreign_appends(before, p.read_bytes(), markers)
    assert not bad, (f"the real test log {p} was written by the test "
                     "session:\n" + "\n".join(bad))


def test_foreign_appends_tells_tests_from_real_runs():
    real = json.dumps({"event": "start", "command_line":
                       "scripts/final_eval/run_eval.py --system tool:x "
                       "--split test --worker-tag w1"}) + "\n"
    inproc = json.dumps({"event": "start", "command_line":
                         "/v/lib/python3.12/site-packages/pytest/__main__.py "
                         "--system fake --split test"}) + "\n"
    subproc = json.dumps({"event": "start", "command_line":
                          "scripts/final_eval/run_eval.py --evalsets-root "
                          "/s/pytest-of-r/pytest-3/t0/ev --split test"}) + "\n"
    before = b'{"event": "done"}\n'
    m = ("/s", "pytest-of-")
    assert foreign_appends(before, before, m) == []
    assert foreign_appends(before, before + real.encode(), m) == []
    # a line still being written by a concurrent real run is ignored
    assert foreign_appends(before, before + real.encode() + b'{"ev', m) == []
    assert len(foreign_appends(before, before + inproc.encode(), m)) == 1
    assert len(foreign_appends(before, before + subproc.encode(), m)) == 1
    assert foreign_appends(before, b"x" + before, m) != []


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def synth_boundary(text):
    """A deterministic synthetic boundary segmenter in run_eval.py's
    convention (official label positions): a boundary after every '.' plus
    the final position len(text)."""
    pos = {i + 1 for i, ch in enumerate(text) if ch == "."}
    pos.add(len(text))
    return sorted(p for p in pos if 0 < p <= len(text))


def stub_system(monkeypatch):
    """Stub the segmenter construction exactly where run_secondary.py
    calls it, so any run_eval.py system spec runs without loading a
    model."""
    monkeypatch.setattr(fe, "system_boundary_segmenter",
                        lambda spec, threads=1, lang=None: synth_boundary)


SYNTH_SENTENCES = {
    "en": ["Dr. Smith went to Washington.", "He arrived on Jan. 5th.",
           "It was cold.", "A third sentence here."],
    "ja": ["これは第一文。", "これは第二文。", "これは第三文。", "これは第四文。"],
    "sr": ["Doktor Smith je putovao u Washington.", "Stigao je 5. januara.",
           "Bilo je hladno.", "Treca recenica ovde."],
}


def write_synth_evalsets(root, langs=("en", "ja"), dataset="ud",
                         variants=("clean", "corrupted")):
    """Benchmark-layout evalsets tree: one JSON string per line (sentence
    mode) for pairs, document mode for the tweets dataset."""
    root = Path(root)
    for lang in langs:
        d = root / lang
        d.mkdir(parents=True, exist_ok=True)
        for variant in variants:
            name = fe.dataset_filename(dataset, variant)
            if variant == "clean":
                sents = SYNTH_SENTENCES[lang]
            else:
                sents = [s.lower().replace(".", "") for s in SYNTH_SENTENCES[lang]]
            (d / name).write_text(
                "".join(json.dumps(s, ensure_ascii=False) + "\n" for s in sents),
                encoding="utf-8")
    return root


def write_synth_tweets(root, lang="sr", variants=("clean", "corrupted")):
    """Document-mode short-sequences files (one JSON array of sentences
    per line) in the corrupted variant's real file name."""
    d = Path(root) / lang
    d.mkdir(parents=True, exist_ok=True)
    for variant in variants:
        name = fe.dataset_filename(se.TWEETS_DATASET, variant)
        docs = [[s[:-1] for s in SYNTH_SENTENCES[lang][:2]],
                [s[:-1] for s in SYNTH_SENTENCES[lang][2:]]]
        if variant != "clean":
            docs = [[x.lower() for x in docs[0]]]
        (d / name).write_text(
            "".join(json.dumps(doc, ensure_ascii=False) + "\n" for doc in docs),
            encoding="utf-8")
    return Path(root)


SEPP_SYNTH_DOCS = {
    "1.tsv": [("aa", 0), ("bb.", 1), ("cc", 0), ("dd.", 1)],
    "2.tsv": [("gg.", 0), ("hh", 0), ("ii", 1)],
}


def build_synth_sepp(tmp_path, lang="en", split="surprise_test"):
    """A 2-document synthetic SEPP split in the real converted format
    (text.txt / docs.json / gold.json / para.json / tokens.json, from
    scripts/sepp/sepp_io.py's layout documentation) plus a synthetic
    official zip holding the gold TSVs in the official layout
    sepp_nlg_2021_data/<lang>/<split>/<doc>.tsv.  Returns (split_dir,
    zip_path).  Hand-computed gold: doc1 ends after tokens 2 and 4, doc2
    after its last token; the synthetic '.'-cutting segmenter predicts
    exactly the gold ends plus one false positive (after 'gg.'), so
    tp=3, fp=1, fn=0 and the exact F1 is 6/7."""
    split_dir = Path(tmp_path) / "sepp" / lang / split
    split_dir.mkdir(parents=True)
    texts, docs_json, gold, para, tokens = [], [], [], [], []
    base = 0
    for name, rows in SEPP_SYNTH_DOCS.items():
        toks = [t for t, _ in rows]
        content = " ".join(toks)
        texts.append(content)
        docs_json.append([name, len(toks)])
        pos = 0
        for t, lab in rows:
            tokens.append([base + pos, base + pos + len(t)])
            if lab == 1:
                gold.append(base + pos + len(t))
            pos += len(t) + 1
        para.append(base + pos - 1)
        base += len(content) + 2       # own newline + blank separator line
    (split_dir / "text.txt").write_text("\n\n".join(texts) + "\n",
                                        encoding="utf-8")
    (split_dir / "docs.json").write_text(json.dumps(docs_json),
                                         encoding="utf-8")
    (split_dir / "gold.json").write_text(json.dumps(sorted(gold)),
                                         encoding="utf-8")
    (split_dir / "para.json").write_text(json.dumps(sorted(para)),
                                         encoding="utf-8")
    (split_dir / "tokens.json").write_text(json.dumps(tokens),
                                           encoding="utf-8")
    import zipfile
    zip_path = Path(tmp_path) / "sepp" / f"synzip_{lang}_{split}.zip"
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w") as zf:
        for name, rows in SEPP_SYNTH_DOCS.items():
            zf.writestr(
                f"sepp_nlg_2021_data/{lang}/{split}/{name}",
                "".join(f"{t}\t{l}\t0\n" for t, l in rows))
    return split_dir, zip_path


def _argv(task, system, langs, split="test", extra=()):
    return ["run_secondary.py", "--system", system, "--task", task,
            "--split", split, "--langs", *langs, *extra]


def run_cli(monkeypatch, argv, expect_exit=None):
    monkeypatch.setattr(sys, "argv", argv)
    if expect_exit is None:
        run_secondary.main()
        return None
    with pytest.raises(SystemExit) as ei:
        run_secondary.main()
    assert ei.value.code not in (0, None)
    return str(ei.value)


def read_log(log_path):
    return [json.loads(l) for l in Path(log_path).read_text().splitlines()
            if l.strip()]


# ---------------------------------------------------------------------------
# segmenter adaptation: label positions -> exact segments -> adapter
# ---------------------------------------------------------------------------

def test_segments_from_label_positions():
    text = "A. B. C."
    # official label convention: cut at p ends a segment at text[:p]
    segs = se.segments_from_label_positions(text, [3, 6, 9])
    assert segs == ["A. ", "B. ", "C."]
    assert "".join(segs) == text
    # unsorted/duplicate/out-of-range input is normalized exactly like
    # fe.evaluate_cell does; the final cut is forced
    assert se.segments_from_label_positions(text, [9, 3, 0, -4, 3, 99]) == \
        ["A. ", "B. C."]
    # a boundary at a position whose next segment starts with whitespace
    # keeps the whitespace in the RIGHT segment (the exact cut, not the
    # adapter's attach-to-the-left int convention)
    segs = se.segments_from_label_positions("A.  B.", [3, 6])
    assert segs == ["A. ", " B."]
    # empty text: no segments (SegmenterAdapter's own empty-output rule
    # then returns [text])
    assert se.segments_from_label_positions("", [0]) == []


def test_adapter_passes_exact_segments_through():
    """The wrapped adapter returns exactly the cut segments: the repair
    path of SegmenterAdapter never fires (the output is already an exact
    character-preserving re-segmentation).  The synthetic segmenter cuts
    right after each '.', so the separator leads the next segment."""
    adapter, conv = se.make_adapter(synth_boundary, name="synth")
    text = "A. B. C."
    out = adapter.sentences("en", text)
    assert out == ["A.", " B.", " C."]
    assert "".join(out) == text
    assert adapter.failures == []
    assert conv.calls == 1 and conv.chars == len(text) and conv.seconds >= 0
    # the same text through the adapter twice is stable
    assert adapter.sentences("en", text) == out


# ---------------------------------------------------------------------------
# cell addressing
# ---------------------------------------------------------------------------

def test_secondary_cell_key_names_and_paths(tmp_path):
    key = se.SecondaryCellKey("en", "ud", "clean", "pairs")
    assert key.name == "pairs/ud__clean"
    assert f"{key.lang}/{key.name}" == "en/pairs/ud__clean"
    key = se.SecondaryCellKey("sr", se.TWEETS_DATASET, "corrupted", "tweets")
    assert key.name == "tweets/short-sequences__corrupted"
    key = se.SecondaryCellKey("en", "sepp", "surprise_test", "sepp")
    assert key.name == "sepp/surprise_test"
    # SecondaryCellKey is a CellKey, so the final_eval log helpers accept it
    assert isinstance(key, fe.CellKey)
    # paths: <out>/<sid>/<task>/<lang>/<dataset>__<variant>.json (sepp: split)
    p = se.cell_path(tmp_path, "wtpsplit:sat-1l-sm",
                     se.SecondaryCellKey("en", "ud", "clean", "pairs"))
    assert p == tmp_path / "wtpsplit:sat-1l-sm" / "pairs" / "en" / "ud__clean.json"
    p = se.cell_path(tmp_path, "wtpsplit:sat-1l-sm",
                     se.SecondaryCellKey("en", "sepp", "dev", "sepp"))
    assert p == tmp_path / "wtpsplit:sat-1l-sm" / "sepp" / "en" / "dev.json"
    # a secondary cell name can never equal a main-protocol cell name
    for key in (se.SecondaryCellKey("en", "ud", "clean", "pairs"),
                se.SecondaryCellKey("en", "ud", "clean", "tweets"),
                se.SecondaryCellKey("en", "ud", "clean", "sepp")):
        assert f"{key.lang}/{key.name}" != "en/ud__clean"


# ---------------------------------------------------------------------------
# pairs: the CLI gives the numbers sateval.score_pairs computes directly
# ---------------------------------------------------------------------------

def test_pairs_matches_score_pairs_direct(tmp_path, monkeypatch):
    stub_system(monkeypatch)
    root = write_synth_evalsets(tmp_path / "evalsets", langs=("en", "ja"))
    out = tmp_path / "out"
    run_cli(monkeypatch, _argv("pairs", "wtpsplit:sat-1l-sm", ["en", "ja"],
                               extra=["--datasets", "ud",
                                      "--evalsets-root", str(root),
                                      "--out-root", str(out)]))
    sid = "wtpsplit:sat-1l-sm"
    for lang in ("en", "ja"):
        path = fe.evalset_path(root, lang, "ud", "clean")
        doc = json.loads(
            (se.cell_path(out, sid,
                          se.SecondaryCellKey(lang, "ud", "clean", "pairs")))
            .read_text(encoding="utf-8"))
        assert doc["task"] == "pairs" and doc["split"] == "test"
        assert doc["system_id"] == sid and doc["system"] == "wtpsplit:sat-1l-sm"
        assert doc["lang"] == lang and doc["dataset"] == "ud"
        assert doc["variant"] == "clean"
        assert doc["threshold"] == fe.parse_system(sid).threshold  # 0.25
        assert doc["evalset"] == str(path)
        assert doc["evalset_sha256"] == fe.sha256_file(path)
        assert doc["git_commit"] and doc["command_line"].startswith(
            "run_secondary.py")
        # the direct protocol call with the same adapter: identical numbers
        sentences = fe.load_sentences(path)
        adapter, _ = se.make_adapter(synth_boundary, name=sid)
        direct = sateval.score_pairs(lang, sentences, adapter, k=2,
                                     sample_pct=0.5, exclude_every_k=0)
        assert doc["u"] == pytest.approx(direct["u"])
        assert doc["u_acc"] == pytest.approx(direct["u_acc"])
        assert doc["n_pairs"] == direct["n_pairs"]
        assert doc["n_sentences"] == len(sentences)
        assert doc["seconds"] >= 0 and doc["segmenter_calls"] == direct["n_pairs"]


def test_pairs_all_variants_and_datasets(tmp_path, monkeypatch, capsys):
    """--datasets/--variants map through final_eval's variant-to-file
    mapping (no hard-coded suffixes) and every named cell is written."""
    stub_system(monkeypatch)
    root = write_synth_evalsets(tmp_path / "evalsets", langs=("en",),
                                variants=("clean", "mosesne", "sacrene"))
    out = tmp_path / "out"
    run_cli(monkeypatch,
            _argv("pairs", "wtpsplit:sat-1l-sm", ["en"],
                  extra=["--datasets", "ud", "--variants", "clean",
                         "mosesne", "sacrene",
                         "--evalsets-root", str(root),
                         "--out-root", str(out)]))
    captured = capsys.readouterr()
    assert captured.out.count("[done]") == 3
    for variant in ("clean", "mosesne", "sacrene"):
        cpath = se.cell_path(out, "wtpsplit:sat-1l-sm",
                             se.SecondaryCellKey("en", "ud", variant, "pairs"))
        assert cpath.is_file()
        doc = json.loads(cpath.read_text(encoding="utf-8"))
        assert doc["evalset"] == str(
            fe.evalset_path(root, "en", "ud", variant))


# ---------------------------------------------------------------------------
# tweets: document mode, sateval.score_documents parity
# ---------------------------------------------------------------------------

def test_tweets_matches_score_documents_direct(tmp_path, monkeypatch):
    stub_system(monkeypatch)
    root = write_synth_tweets(tmp_path / "evalsets")
    out = tmp_path / "out"
    run_cli(monkeypatch, _argv("tweets", "wtpsplit:sat-1l-sm", ["sr"],
                               extra=["--evalsets-root", str(root),
                                      "--out-root", str(out)]))
    sid = "wtpsplit:sat-1l-sm"
    for variant in ("clean", "corrupted"):
        path = Path(root) / "sr" / fe.dataset_filename(se.TWEETS_DATASET,
                                                      variant)
        doc = json.loads(
            (se.cell_path(out, sid, se.SecondaryCellKey(
                "sr", se.TWEETS_DATASET, variant, "tweets")))
            .read_text(encoding="utf-8"))
        assert doc["task"] == "tweets" and doc["dataset"] == se.TWEETS_DATASET
        documents = se.load_documents(path)
        adapter, _ = se.make_adapter(synth_boundary, name=sid)
        direct = sateval.score_documents("sr", documents, adapter,
                                         exclude_every_k=0)
        assert doc["f1"] == pytest.approx(direct["f1"])
        assert doc["acc"] == pytest.approx(direct["acc"])
        assert doc["n_documents"] == direct["n_documents"] == len(documents)
        assert doc["n_sentences"] == sum(len(d) for d in documents)


def test_tweets_langs_restricted_and_no_dev(tmp_path, monkeypatch):
    stub_system(monkeypatch)
    root = write_synth_tweets(tmp_path / "evalsets")
    out = tmp_path / "out"
    msg = run_cli(monkeypatch,
                  _argv("tweets", "wtpsplit:sat-1l-sm", ["en"],
                        extra=["--evalsets-root", str(root),
                               "--out-root", str(out)]),
                  expect_exit=True)
    assert "tweets cells exist only for ['sr', 'sl']" in msg
    msg = run_cli(monkeypatch,
                  _argv("tweets", "wtpsplit:sat-1l-sm", ["sr"],
                        split="dev",
                        extra=["--evalsets-root", str(root),
                               "--out-root", str(out)]),
                  expect_exit=True)
    assert "tweets has no dev split" in msg


def test_load_documents_rejects_sentence_mode(tmp_path):
    """The document-mode loader accepts only JSON arrays of sentences per
    line (build_evalsets.py's docs format); a sentence-mode file (one JSON
    string per line, the format of every other evalset) is an error."""
    p = tmp_path / "short-sequences.jsonl"
    p.write_text(json.dumps(["A.", "B."]) + "\n" + json.dumps(["C."]) + "\n",
                 encoding="utf-8")
    assert se.load_documents(p) == [["A.", "B."], ["C."]]
    p.write_text(json.dumps("A sentence.") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="document-mode"):
        se.load_documents(p)


# ---------------------------------------------------------------------------
# sepp: the official scorer runs for real on a synthetic 2-document set
# ---------------------------------------------------------------------------

def test_sepp_synthetic_official_scorer(tmp_path, monkeypatch):
    stub_system(monkeypatch)
    split_dir, zip_path = build_synth_sepp(tmp_path)
    out = tmp_path / "out"
    log = tmp_path / "TEST_LOG.jsonl"
    run_cli(monkeypatch, _argv("sepp", "wtpsplit:sat-1l-sm", ["en"],
                               extra=["--sepp-root", str(tmp_path / "sepp"),
                                      "--sepp-zip", str(zip_path),
                                      "--out-root", str(out),
                                      "--test-log", str(log)]))
    sid = "wtpsplit:sat-1l-sm"
    key = se.SecondaryCellKey("en", "sepp", "surprise_test", "sepp")
    doc = json.loads(se.cell_path(out, sid, key).read_text(encoding="utf-8"))
    assert doc["task"] == "sepp" and doc["dataset"] == "sepp"
    assert doc["variant"] == "surprise_test" and doc["split"] == "test"
    assert doc["n_docs"] == 2
    # the synthetic '.'-cutting segmenter predicts the gold ends of doc1
    # plus one false positive in doc2: tp=3, fp=1, fn=0 -> exact F1 6/7
    assert (doc["exact_tp"], doc["exact_fp"], doc["exact_fn"]) == (3, 1, 0)
    assert doc["exact_f1"] == pytest.approx(6 / 7)
    assert doc["exact_precision"] == pytest.approx(0.75)
    assert doc["exact_recall"] == pytest.approx(1.0)
    # the OFFICIAL scorer ran for real: its (2-decimal) label-1 row agrees
    # with the exact F1 and reports the gold sentence-end support
    assert doc["official_f1"] == pytest.approx(round(6 / 7, 2), abs=1e-9)
    assert doc["official_support"] == 3
    assert doc["official_precision"] == pytest.approx(0.75)
    assert doc["official_recall"] == pytest.approx(1.0)
    assert "precision" in doc["official_report"] and "f1-score" in doc["official_report"]
    # every predicted offset coincided with a token end
    assert doc["tsv_diag"]["n_unmatched_offsets"] == 0
    assert doc["tsv_diag"]["n_tokens"] == 7
    # provenance
    assert doc["evalset"] == str(split_dir / "text.txt")
    assert doc["evalset_sha256"] == fe.sha256_file(split_dir / "text.txt")
    assert doc["sepp_split_dir"] == str(split_dir)
    assert doc["official_zip"] == str(zip_path)
    assert doc["official_zip_sha256"] == fe.sha256_file(zip_path)
    assert doc["threshold"] == 0.25 and doc["seconds"] >= 0
    assert doc["segmenter_calls"] == 2
    assert doc["segmenter_chars"] == sum(
        len(" ".join(t for t, _ in rows)) for rows in SEPP_SYNTH_DOCS.values())
    # the synthetic log line is task-prefixed and holds the official F1
    recs = read_log(log)
    assert [r["event"] for r in recs] == ["start", "done"]
    assert recs[0]["cell"] == "en/sepp/surprise_test"
    assert recs[1]["f1"] == pytest.approx(doc["official_f1"])
    assert recs[1]["output_path"] == str(se.cell_path(out, sid, key))


def test_sepp_exact_f1_matches_hand_computation(tmp_path):
    """Library-level: the exact F1 is computed from the same label lists
    the official scorer aggregated (zip gold vs written prediction TSVs)."""
    split_dir, zip_path = build_synth_sepp(tmp_path)
    sepp_io = se.load_sepp_io()
    assert sepp_io.__name__ == "sepp_io"
    assert se.official_scorer_path().name == \
        "evaluate_sepp_nlg_2021_subtask1.py"
    # a perfect prediction: the gold offsets themselves
    gold = sepp_io.load_offsets(split_dir / "gold.json")
    with __import__("tempfile").TemporaryDirectory() as tmp:
        preds = Path(tmp)
        sepp_io.offsets_to_tsv(split_dir, gold, preds / "en" / "surprise_test")
        exact = se.sepp_exact_f1(zip_path, "en", "surprise_test", preds)
    assert exact == {"tp": 3, "fp": 0, "fn": 0, "precision": 1.0,
                     "recall": 1.0, "f1": 1.0}


# ---------------------------------------------------------------------------
# test-log discipline (synthetic tree, own log)
# ---------------------------------------------------------------------------

def test_test_log_discipline(tmp_path, monkeypatch, capsys):
    stub_system(monkeypatch)
    root = write_synth_evalsets(tmp_path / "evalsets", langs=("en",))
    out = tmp_path / "out"
    log = tmp_path / "TEST_LOG.jsonl"
    base = ["--datasets", "ud", "--variants", "clean",
            "--evalsets-root", str(root), "--out-root", str(out),
            "--test-log", str(log)]
    sid = "wtpsplit:sat-1l-sm"
    key = se.SecondaryCellKey("en", "ud", "clean", "pairs")
    cpath = se.cell_path(out, sid, key)

    # run 1: start + done lines with the TASK-PREFIXED cell name
    run_cli(monkeypatch, _argv("pairs", sid, ["en"], extra=base))
    recs = read_log(log)
    assert [r["event"] for r in recs] == ["start", "done"]
    assert {r["cell"] for r in recs} == {"en/pairs/ud__clean"}
    assert all(r["system_id"] == sid for r in recs)
    assert all(len(r["evalset_sha256"]) == 64 for r in recs)
    assert all(r["git_commit"] for r in recs)
    assert recs[0]["evalset_sha256"] == fe.sha256_file(
        fe.evalset_path(root, "en", "ud", "clean"))
    doc = json.loads(cpath.read_text(encoding="utf-8"))
    assert recs[1]["f1"] == pytest.approx(doc["u"])     # the headline u
    assert recs[1]["output_path"] == str(cpath)

    # run 2: the existing cell JSON matches -> skipped, no new log line
    run_cli(monkeypatch, _argv("pairs", sid, ["en"], extra=base))
    assert "1 skipped" in capsys.readouterr().out
    assert len(read_log(log)) == 2

    # run 3: the cell file is gone but the log holds the cell -> refused
    # (final_eval.check_test_log refuses at the FIRST matching record,
    # which for a completed run is its start line)
    cpath.unlink()
    msg = run_cli(monkeypatch, _argv("pairs", sid, ["en"], extra=base),
                  expect_exit=True)
    assert "REFUSING to re-evaluate test cell en/pairs/ud__clean" in msg
    assert ("started but not finished" in msg) or ("already logged" in msg)
    assert not cpath.exists()
    assert len(read_log(log)) == 2

    # run 4: --rerun-reason is the only escape hatch (logged on the line)
    run_cli(monkeypatch, _argv("pairs", sid, ["en"],
                               extra=base + ["--rerun-reason",
                                             "cell file lost"]))
    recs = read_log(log)
    assert [r["event"] for r in recs] == ["start", "done", "start", "done"]
    assert all(r.get("rerun_reason") == "cell file lost" for r in recs[2:])
    assert cpath.is_file()

    # run 5: a rerun over an EXISTING cell file keeps the earlier result as
    # <cell>.json.superseded-<UTC time>
    run_cli(monkeypatch, _argv("pairs", sid, ["en"],
                               extra=base + ["--rerun-reason",
                                             "protocol re-run"]))
    kept = sorted(p for p in cpath.parent.iterdir()
                  if p.name.startswith(cpath.name + ".superseded-"))
    assert len(kept) == 1
    assert re.match(r".*\.superseded-\d{8}T\d{6}Z$", kept[0].name)
    # the kept file is run 4's result (its rerun reason), not the new one
    kept_doc = json.loads(kept[0].read_text(encoding="utf-8"))
    new_doc = json.loads(cpath.read_text(encoding="utf-8"))
    assert "cell file lost" in kept_doc["command_line"]
    assert "protocol re-run" in new_doc["command_line"]
    assert kept_doc["u"] == pytest.approx(new_doc["u"])   # same deterministic system
    # no '*.json' reader picks the superseded file up
    assert [p.name for p in cpath.parent.glob("*.json")] == [cpath.name]


def test_resume_refuses_foreign_cell(tmp_path, monkeypatch):
    """An existing cell JSON whose provenance does not match stops with an
    error naming the field (run_eval.py's rule)."""
    stub_system(monkeypatch)
    root = write_synth_evalsets(tmp_path / "evalsets", langs=("en",))
    out = tmp_path / "out"
    base = ["--datasets", "ud", "--variants", "clean",
            "--evalsets-root", str(root), "--out-root", str(out)]
    key = se.SecondaryCellKey("en", "ud", "clean", "pairs")
    cpath = se.cell_path(out, "wtpsplit:sat-1l-sm", key)
    # a cell JSON from another system
    se.write_cell_json(cpath, spec_str="wtpsplit:sat-1l-sm",
                       spec=fe.parse_system("wtpsplit:sat-1l-sm"), key=key,
                       split="test", metrics={"u": 0.5, "u_acc": 0.5,
                                              "n_pairs": 1},
                       evalset=fe.evalset_path(root, "en", "ud", "clean"),
                       evalset_sha256="0" * 64)
    msg = run_cli(monkeypatch, _argv("pairs", "wtpsplit:sat-1l-sm", ["en"],
                                     extra=base), expect_exit=True)
    assert "REFUSING to reuse the existing cell JSON" in msg
    assert "'evalset_sha256' is" in msg


def test_dev_run_writes_no_log(tmp_path, monkeypatch, capsys):
    stub_system(monkeypatch)
    root = write_synth_evalsets(tmp_path / "evalsets", langs=("en",))
    out = tmp_path / "out"
    run_cli(monkeypatch, _argv("pairs", "wtpsplit:sat-1l-sm", ["en"],
                               split="dev",
                               extra=["--datasets", "ud", "--variants",
                                      "clean", "--evalsets-root", str(root),
                                      "--out-root", str(out)]))
    captured = capsys.readouterr()
    assert "[done]" in captured.out and "test-set access log" not in captured.out
    doc = json.loads(se.cell_path(
        out, "wtpsplit:sat-1l-sm",
        se.SecondaryCellKey("en", "ud", "clean", "pairs"))
        .read_text(encoding="utf-8"))
    assert doc["split"] == "dev"
    # no log anywhere under the synthetic out-root or its parent
    assert not list(tmp_path.rglob("TEST_LOG.jsonl"))


def test_sepp_dev_never_logs(tmp_path, monkeypatch):
    stub_system(monkeypatch)
    split_dir, zip_path = build_synth_sepp(tmp_path, split="dev")
    out = tmp_path / "out"
    run_cli(monkeypatch, _argv("sepp", "wtpsplit:sat-1l-sm", ["en"],
                               split="dev",
                               extra=["--sepp-root", str(tmp_path / "sepp"),
                                      "--sepp-zip", str(zip_path),
                                      "--out-root", str(out)]))
    key = se.SecondaryCellKey("en", "sepp", "dev", "sepp")
    doc = json.loads(se.cell_path(out, "wtpsplit:sat-1l-sm", key)
                     .read_text(encoding="utf-8"))
    assert doc["variant"] == "dev" and doc["split"] == "dev"
    assert not list(tmp_path.rglob("TEST_LOG.jsonl"))


# ---------------------------------------------------------------------------
# refusal rules mirrored from run_eval.py (no test data is read)
# ---------------------------------------------------------------------------

def test_real_tree_refusals(tmp_path, monkeypatch):
    stub_system(monkeypatch)
    out = tmp_path / "out"
    # --test-log is refused for the real test tree (pairs/tweets)
    msg = run_cli(monkeypatch,
                  _argv("pairs", "wtpsplit:sat-1l-sm", ["en"],
                        extra=["--out-root", str(out),
                               "--test-log", str(tmp_path / "log")]),
                  expect_exit=True)
    assert "--test-log is refused for the real test tree" in msg
    # --split dev refuses a root inside the real test tree
    msg = run_cli(monkeypatch,
                  _argv("pairs", "wtpsplit:sat-1l-sm", ["en"], split="dev",
                        extra=["--evalsets-root",
                               str(run_eval.EVALSETS_ROOT),
                               "--out-root", str(out)]),
                  expect_exit=True)
    assert "refuses --evalsets-root inside the real test tree" in msg
    # sepp: --split test on the real data/sepp root is the real test tree
    msg = run_cli(monkeypatch,
                  _argv("sepp", "wtpsplit:sat-1l-sm", ["en"],
                        extra=["--sepp-root", str(run_secondary.SEPP_ROOT),
                               "--out-root", str(out),
                               "--test-log", str(tmp_path / "log")]),
                  expect_exit=True)
    assert "--test-log is refused for the real test tree" in msg
    # a synthetic run whose DEFAULT log would be the real one is refused
    msg = run_cli(monkeypatch,
                  _argv("pairs", "wtpsplit:sat-1l-sm", ["en"],
                        extra=["--evalsets-root", str(tmp_path / "synth"),
                               "--out-root",
                               str(ROOT / "results" / "final" / "secondary")]),
                  expect_exit=True)
    assert "must not write into it" in msg


# ---------------------------------------------------------------------------
# --dry-run: lists cells and inputs, reads and writes nothing
# ---------------------------------------------------------------------------

def test_dry_run_lists_cells_and_reads_nothing(tmp_path, monkeypatch,
                                               capsys):
    stub_system(monkeypatch)
    out = tmp_path / "out"
    root = tmp_path / "nonexistent-evalsets"     # never stat'ed in dry run
    run_cli(monkeypatch, _argv("pairs", "wtpsplit:sat-1l-sm", ["en"],
                               extra=["--datasets", "ud", "--dry-run",
                                      "--evalsets-root", str(root),
                                      "--out-root", str(out)]))
    captured = capsys.readouterr()
    assert "[cell] en/pairs/ud__clean" in captured.out
    assert f"read: {root / 'en' / 'ud.jsonl'}" in captured.out
    assert f"output: {se.cell_path(out, 'wtpsplit:sat-1l-sm', se.SecondaryCellKey('en', 'ud', 'clean', 'pairs'))}" in captured.out
    assert "nothing is read, segmented, scored or logged" in captured.out
    # nothing was created: no out-root, no log, no PID
    assert not out.exists()
    assert not list(tmp_path.rglob("*.pid"))
    assert not list(tmp_path.rglob("TEST_LOG.jsonl"))


def test_dry_run_real_trees_shows_real_log_path(tmp_path, monkeypatch,
                                                capsys):
    """The acceptance dry run: the real test trees, the task-prefixed cell
    names and the REAL log path (nothing is read or written)."""
    stub_system(monkeypatch)
    spec = "fastsat:sat-3l-sm:s256:fp32"
    run_cli(monkeypatch, _argv("pairs", spec, ["en", "de"],
                               extra=["--dry-run", "--out-root",
                                      str(tmp_path / "out")]))
    captured = capsys.readouterr()
    n_cells = 2 * 3 * 2      # langs x datasets x variants
    assert captured.out.count("[cell]") == n_cells
    assert "[cell] en/pairs/ud__clean" in captured.out
    assert "[cell] de/pairs/ersatz__corrupted" in captured.out
    assert (f"read: {run_eval.EVALSETS_ROOT / 'en' / 'ud.jsonl'}"
            in captured.out)
    assert (f"test-set access log: {run_eval.REAL_TEST_LOG}"
            in captured.out)
    # sepp dry run on the real root: the split dir files and the zip
    run_cli(monkeypatch, _argv("sepp", spec, ["en"],
                               extra=["--dry-run", "--out-root",
                                      str(tmp_path / "out")]))
    captured = capsys.readouterr()
    assert "[cell] en/sepp/surprise_test" in captured.out
    assert (f"read: {run_secondary.SEPP_ROOT / 'en' / 'surprise_test' / 'text.txt'}"
            in captured.out)
    assert f"read: {run_secondary.SEPP_ZIP}" in captured.out
    assert f"test-set access log: {run_eval.REAL_TEST_LOG}" in captured.out
    assert not (tmp_path / "out").exists()


def test_dry_run_dev_shows_no_log(tmp_path, monkeypatch, capsys):
    stub_system(monkeypatch)
    run_cli(monkeypatch, _argv("sepp", "wtpsplit:sat-1l-sm", ["en"],
                               split="dev",
                               extra=["--dry-run", "--out-root",
                                      str(tmp_path / "out")]))
    captured = capsys.readouterr()
    assert "[cell] en/sepp/dev" in captured.out
    assert "dev runs are never logged" in captured.out
