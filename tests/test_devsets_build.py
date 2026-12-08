"""Tests for the dev mirror of SaT's benchmark (Q25:
scripts/sateval/build_evalsets.py --split dev).

The dev mirror (data/sateval/devsets) has the same languages, datasets,
file names, formats and corrupted variants as the benchmark test tree,
built by the same code from the development splits, with the D14
benchmark-overlap filter applied before writing. These tests prove on
synthetic conllu / jsonl in tmp_path (no network, no benchmark text from
the repository):

1. split selection: --split dev reads the *-ud-dev.conllu and the Ersatz
   dev file; the default (no --split) still reads the *-ud-test.conllu
   and the authors' Ersatz test file, applies NO D14 filter and writes
   no filter fields;
2. the aligned D14 removal: a sentence removed because of its clean form
   or a corrupted form is gone from the clean file AND every corrupted
   variant, so the variants stay aligned sentence by sentence;
3. the manifest: per (language, dataset) the source file and split, the
   sentence counts before and after the filter (eligible and short
   removed, and the extra corrupted-form removals), sha256 of every
   written file, versions;
4. missing dev data: a treebank without a dev conllu, an Ersatz language
   without a dev file and an opus100 pair without a validation split
   contribute nothing and are listed in the manifest's dev_missing.

Run: .venv/bin/python -m pytest tests/test_devsets_build.py -q
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "sateval"))

import build_evalsets as be  # noqa: E402
from microsplit import corpus, devsets  # noqa: E402

# invented sentences (no benchmark text)
BENCH_CLEAN = "The harbour bridge opened after midnight in the rain."
BENCH_SHORT = "Thanks a lot."
# the corrupted view (char variant) of CORRUPT_ONLY's clean form: the
# corruption deletes the punctuation while normalize_eval_text replaces
# it with spaces, so the clean form and the corrupted form normalize to
# DIFFERENT strings and only the corrupted one matches the benchmark
BENCH_CORRUPTED = "dont stop believing in the harbour tonight friends"
CORRUPT_ONLY = "Don't stop believing in the harbour tonight friends!"
INNOCENT = "An invented dev sentence about ordinary weekend matters."
ERSATZ_INNOCENT = "One more invented sentence for the ersatz dev file."


def _write_jsonl(path: Path, sentences: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(s) + "\n" for s in sentences),
                    encoding="utf-8")


def _read_jsonl(path: Path) -> list[str]:
    return [json.loads(line) for line in
            path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _conllu(texts: list[str]) -> str:
    out = []
    for i, t in enumerate(texts, 1):
        out.append(f"# sent_id = {i}\n# text = {t}\n"
                   "1\tIt\tit\tPRON\t_\t_\t0\troot\t_\t_\n")
    return "\n".join(out) + "\n"


def _run(monkeypatch, tmp_path: Path, *argv: str) -> None:
    monkeypatch.setattr(sys, "argv", ["build_evalsets.py", *argv])
    be.main()


@pytest.fixture()
def synth(tmp_path: Path, monkeypatch) -> Path:
    """A miniature synthetic repository root. Module constants
    DATA_ROOT / EXTERNAL are pointed at it, so no real data is read."""
    # language_info.csv (the same reader as the real one)
    csv_dir = tmp_path / "wtpsplit_repo" / "wtpsplit" / "data"
    csv_dir.mkdir(parents=True)
    (csv_dir / "language_info.csv").write_text(
        ",ud,opus100,ersatz,mc4,no_whitespace,no_punctuation\n"
        "en,UD_English-GUM,en-eo,wsj.03-06.en,en,False,False\n"
        "th,UD_Thai-PUD,,,th,False,False\n"
        "de,,,wmt20.de-en.de,de,False,False\n",
        encoding="utf-8")
    # UD treebank: en has BOTH test and dev conllu; th only a test conllu
    tb = tmp_path / "external" / "ud" / "v2.13" / "UD_English-GUM"
    tb.mkdir(parents=True)
    (tb / "en_gum-ud-test.conllu").write_text(
        _conllu([BENCH_CLEAN, INNOCENT]), encoding="utf-8")
    (tb / "en_gum-ud-dev.conllu").write_text(
        _conllu([BENCH_CLEAN, "Thanks a lot!", CORRUPT_ONLY, INNOCENT]),
        encoding="utf-8")
    th = tmp_path / "external" / "ud" / "v2.13" / "UD_Thai-PUD"
    th.mkdir(parents=True)
    (th / "th_pud-ud-test.conllu").write_text(
        _conllu(["Thai test sentence without any dev split present."]),
        encoding="utf-8")
    # Ersatz: en has a test file AND a dev file; de only a test file
    seg = tmp_path / "external" / "ersatz-test-suite" / "segmented"
    (seg / "en").mkdir(parents=True)
    (seg / "en" / "wsj.03-06.en").write_text(
        "Ersatz test sentence one for the default split.\n"
        "Ersatz test sentence two for the default split.\n", encoding="utf-8")
    (seg / "en" / "newscrawl.2019.dev.en").write_text(
        BENCH_CLEAN + "\n" + ERSATZ_INNOCENT + "\n", encoding="utf-8")
    (seg / "de").mkdir(parents=True)
    (seg / "de" / "wmt20.de-en.de").write_text(
        "Ein erfundener deutscher Satz fuer die Testdatei.\n", encoding="utf-8")
    # the benchmark tree the D14 filter runs against
    _write_jsonl(tmp_path / "evalsets" / "en" / "ud.jsonl", [BENCH_CLEAN])
    _write_jsonl(tmp_path / "evalsets" / "en" / "ud-corrupted-asr-char.jsonl",
                 [BENCH_CORRUPTED])
    _write_jsonl(tmp_path / "evalsets" / "en" / "opus100.jsonl", [BENCH_SHORT])

    monkeypatch.setattr(be, "DATA_ROOT", str(tmp_path))
    monkeypatch.setattr(be, "EXTERNAL", str(tmp_path / "external"))
    return tmp_path


# ---------------------------------------------------------------------------
# 1. split selection: dev reads the dev files, the default stays test
# ---------------------------------------------------------------------------

def test_dev_split_builds_dev_cells_with_d14(synth: Path, monkeypatch, capsys):
    out = synth / "devsets"
    _run(monkeypatch, synth, "--split", "dev", "--langs", "en",
         "--datasets", "ud", "ersatz", "--corruptions", "char",
         "--out", str(out))
    # UD: the dev conllu (4 sentences), D14-removed down to INNOCENT
    assert _read_jsonl(out / "en" / "ud.jsonl") == [INNOCENT]
    # the char variant is the corruption of the KEPT sentence (aligned)
    assert _read_jsonl(out / "en" / "ud-corrupted-asr-char.jsonl") == \
        [be.corrupt_asr_char([INNOCENT], "en")[0]]
    # Ersatz: the DEV file (not the test file), its overlap removed
    assert _read_jsonl(out / "en" / "ersatz.jsonl") == [ERSATZ_INNOCENT]
    assert _read_jsonl(out / "en" / "ersatz-corrupted-asr-char.jsonl") == \
        [be.corrupt_asr_char([ERSATZ_INNOCENT], "en")[0]]
    # every written clean file passes the loader-side D14 assertion
    for f in (out / "en").glob("*.jsonl"):
        devsets.assert_no_benchmark_overlap(_read_jsonl(f), "en",
                                            synth / "evalsets")
    # the manifest: counts, sources, splits, sha256, versions
    m = json.loads((out / "MANIFEST.json").read_text(encoding="utf-8"))
    assert m["split"] == "dev"
    assert m["d14"]["eval_norm_version"] == corpus.EVAL_NORM_VERSION
    b = m["builds"][0]
    assert b["lang"] == "en" and b["split"] == "dev"
    ud = b["datasets"]["ud"]
    assert ud["split"] == "dev"
    assert ud["source_file"].endswith("en_gum-ud-dev.conllu")
    assert ud["treebank"] == "UD_English-GUM"
    assert ud["version"] == "v2.13"
    assert ud["corruption"] == "clean"
    assert ud["n_input"] == 4          # before the filter
    assert ud["n_kept"] == 1           # after the filter
    assert ud["n_removed"] == 3
    # eligible: the clean overlap + the corrupted-form overlap (classified
    # by its clean form); short: "Thanks a lot!"
    assert ud["removed_eligible"] == 2
    assert ud["removed_short"] == 1
    assert ud["removed_by_corrupted_form"] == 1
    assert ud["n_benchmark_norms"] == 3
    got = hashlib.sha256((out / "en" / "ud.jsonl").read_bytes()).hexdigest()
    assert ud["sha256"] == got
    assert ud["n_sentences"] == ud["n_kept"] == 1
    # the corrupted entry carries the SAME filter block and its own sha
    char = b["datasets"]["ud-corrupted-asr-char"]
    assert char["corruption"] == "char"
    for k in ("n_input", "n_kept", "n_removed", "removed_eligible",
              "removed_short", "removed_by_corrupted_form"):
        assert char[k] == ud[k]
    assert char["sha256"] == hashlib.sha256(
        (out / "en" / "ud-corrupted-asr-char.jsonl").read_bytes()).hexdigest()
    # ersatz entry names the DEV file of the suite
    er = b["datasets"]["ersatz"]
    assert er["dev_file"] == "newscrawl.2019.dev.en"
    assert er["n_input"] == 2 and er["n_kept"] == 1 and er["n_removed"] == 1
    assert er["removed_eligible"] == 1 and er["removed_short"] == 0
    printed = capsys.readouterr().out
    assert "[ud en] dev 4 sentences, D14 kept 1" in printed
    assert "removed 3: 2 eligible, 1 short, 1 by corrupted form" in printed


def test_default_split_is_test_and_unfiltered(synth: Path, monkeypatch):
    """Without --split the build is the TEST build: test conllu, the
    authors' Ersatz test file, NO D14 filter (the benchmark-overlapping
    test sentence is kept), no filter fields in the manifest."""
    # the default datasets (ud opus100 ersatz ted2020) with the network
    # builders stubbed: opus100 returns an invented cell, ted2020 none
    monkeypatch.setattr(
        be, "build_opus100",
        lambda lang, pair, cache_dir: (
            ["An invented opus100 test sentence kept unfiltered here.",
             "Another invented opus100 sentence for the test split."],
            {"pair": pair, "split_used": "test",
             "parquet_file": "test-00000-of-00001.parquet",
             "parquet_sha256": "0" * 64, "hub_revision": "0" * 40}))
    monkeypatch.setattr(be, "build_ted2020", lambda lang, cache_dir: None)
    out = synth / "evalsets_test_rebuild"
    _run(monkeypatch, synth, "--langs", "en", "--corruptions", "char",
         "--out", str(out))
    # UD: the TEST conllu, unfiltered (BENCH_CLEAN is in the benchmark
    # tree; the test path must not remove it)
    assert _read_jsonl(out / "en" / "ud.jsonl") == [BENCH_CLEAN, INNOCENT]
    assert _read_jsonl(out / "en" / "ud-corrupted-asr-char.jsonl") == \
        be.corrupt_asr_char([BENCH_CLEAN, INNOCENT], "en")
    # Ersatz: the authors' TEST file
    assert _read_jsonl(out / "en" / "ersatz.jsonl") == [
        "Ersatz test sentence one for the default split.",
        "Ersatz test sentence two for the default split."]
    # opus100 (stubbed loader) and all three dataset families written
    assert _read_jsonl(out / "en" / "opus100.jsonl") == [
        "An invented opus100 test sentence kept unfiltered here.",
        "Another invented opus100 sentence for the test split."]
    m = json.loads((out / "MANIFEST.json").read_text(encoding="utf-8"))
    assert "split" not in m and "d14" not in m and "dev_missing" not in m
    ud = m["builds"][0]["datasets"]["ud"]
    assert ud["n_sentences"] == 2          # test-side field set only
    for k in ("n_input", "n_kept", "n_removed", "removed_eligible",
              "removed_short", "removed_by_corrupted_form", "split",
              "source_file", "corruption"):
        assert k not in ud
    assert ud["treebank"] == "UD_English-GUM" and ud["version"] == "v2.13"
    er = m["builds"][0]["datasets"]["ersatz"]
    assert er["test_file"] == "wsj.03-06.en"
    op = m["builds"][0]["datasets"]["opus100"]
    assert op["split_used"] == "test" and op["pair"] == "en-eo"


def test_dev_refuses_non_main_table_datasets(synth: Path, monkeypatch):
    with pytest.raises(SystemExit):
        _run(monkeypatch, synth, "--split", "dev", "--langs", "en",
             "--datasets", "ted2020", "--out", str(synth / "d"))
    with pytest.raises(SystemExit):
        _run(monkeypatch, synth, "--split", "dev", "--langs", "en",
             "--corruptions", "none", "--out", str(synth / "d"))


# ---------------------------------------------------------------------------
# 2. aligned D14 removal across ALL corrupted variants
# ---------------------------------------------------------------------------

def test_aligned_removal_across_all_variants(synth: Path, monkeypatch):
    """char, moses and mosesne (moses stubbed: no perl in tests) all lose
    exactly the removed sentences, so every file has the same length and
    holds the corrupted views of the SAME kept sentences."""
    monkeypatch.setattr(
        be, "corrupt_asr_moses",
        lambda sentences, lang, no_escape=False: [s.lower() for s in sentences])
    out = synth / "devsets"
    _run(monkeypatch, synth, "--split", "dev", "--langs", "en",
         "--datasets", "ud", "--corruptions", "char", "moses", "mosesne",
         "--out", str(out))
    files = ["ud.jsonl", "ud-corrupted-asr-char.jsonl",
             "ud-corrupted-asr-moses.jsonl", "ud-corrupted-asr-mosesne.jsonl"]
    lines = {f: _read_jsonl(out / "en" / f) for f in files}
    assert all(len(v) == 1 for v in lines.values())   # aligned lengths
    assert lines["ud.jsonl"] == [INNOCENT]
    assert lines["ud-corrupted-asr-char.jsonl"] == \
        [be.corrupt_asr_char([INNOCENT], "en")[0]]
    assert lines["ud-corrupted-asr-moses.jsonl"] == [INNOCENT.lower()]
    assert lines["ud-corrupted-asr-mosesne.jsonl"] == [INNOCENT.lower()]
    # none of the three removed sentences survives in ANY variant
    for v in lines.values():
        joined = " ".join(v).lower()
        for gone in (BENCH_CLEAN.lower(),
                     corpus.normalize_eval_text(BENCH_SHORT),
                     corpus.normalize_eval_text(CORRUPT_ONLY)):
            assert gone not in joined
    m = json.loads((out / "MANIFEST.json").read_text(encoding="utf-8"))
    ds = m["builds"][0]["datasets"]
    assert set(ds) == {"ud", "ud-corrupted-asr-char",
                       "ud-corrupted-asr-moses", "ud-corrupted-asr-mosesne"}
    assert {ds[k]["corruption"] for k in ds} == {"clean", "char", "moses", "mosesne"}
    for k in ds:
        assert ds[k]["n_kept"] == 1 and ds[k]["n_input"] == 4


# ---------------------------------------------------------------------------
# 3. missing dev data: listed in the manifest, nothing written
# ---------------------------------------------------------------------------

def test_missing_dev_data_listed(synth: Path, monkeypatch):
    """th: treebank with no dev conllu -> no ud dev cell; de: Ersatz
    language with only a test file -> no ersatz dev cell. Both are listed
    in dev_missing and the manifest is written even though neither
    language built a single dataset."""
    out = synth / "devsets"
    _run(monkeypatch, synth, "--split", "dev", "--langs", "th", "de",
         "--datasets", "ud", "ersatz", "--corruptions", "char",
         "--out", str(out))
    assert not (out / "th" / "ud.jsonl").exists()
    assert not (out / "de" / "ersatz.jsonl").exists()
    m = json.loads((out / "MANIFEST.json").read_text(encoding="utf-8"))
    assert m["builds"] == []       # nothing built, but the manifest exists
    ud_missing = m["dev_missing"]["ud"]
    assert ud_missing == [{"lang": "th", "treebank": "UD_Thai-PUD",
                           "reason": "no *-ud-dev.conllu in the treebank "
                                     "(v2.13); contributes nothing"}]
    er_missing = m["dev_missing"]["ersatz"]
    assert er_missing == [{"lang": "de", "test_file": "wmt20.de-en.de",
                           "reason": "the Ersatz test suite provides no dev "
                                     "file for this language (only test files)"}]


def test_opus100_dev_cell_and_missing_validation(synth: Path, monkeypatch):
    out = synth / "devsets"
    fake_sents = ["An invented validation sentence about the harbour.",
                  "Another invented validation sentence kept in the cell."]
    monkeypatch.setattr(
        be, "build_opus100_dev",
        lambda lang, pair, cache_dir, revision=None, repo_files=None: (
            list(fake_sents),
            {"pair": pair, "split_used": "validation",
             "parquet_file": "validation-00000-of-00001.parquet",
             "parquet_sha256": "1" * 64, "hub_revision": "2" * 40}))
    _run(monkeypatch, synth, "--split", "dev", "--langs", "en",
         "--datasets", "opus100", "--corruptions", "char", "--out", str(out))
    assert _read_jsonl(out / "en" / "opus100.jsonl") == fake_sents
    m = json.loads((out / "MANIFEST.json").read_text(encoding="utf-8"))
    op = m["builds"][0]["datasets"]["opus100"]
    assert op["split_used"] == "validation"
    assert op["pair"] == "en-eo"
    assert op["parquet_file"] == "validation-00000-of-00001.parquet"
    assert op["parquet_sha256"] == "1" * 64
    assert op["hub_revision"] == "2" * 40
    assert op["corruption"] == "clean"
    assert op["n_input"] == 2 and op["n_kept"] == 2 and op["n_removed"] == 0
    assert m["dev_missing"]["opus100"] == []

    # no validation split: no cell, the language is listed
    out2 = synth / "devsets2"
    def boom(lang, pair, cache_dir, revision=None, repo_files=None):
        raise be.Opus100NoValidationSplit(
            f"opus100 pair {pair} has no validation split")
    monkeypatch.setattr(be, "build_opus100_dev", boom)
    _run(monkeypatch, synth, "--split", "dev", "--langs", "en",
         "--datasets", "opus100", "--corruptions", "char", "--out", str(out2))
    assert not (out2 / "en" / "opus100.jsonl").exists()
    m2 = json.loads((out2 / "MANIFEST.json").read_text(encoding="utf-8"))
    assert m2["builds"] == []
    assert m2["dev_missing"]["opus100"] == [
        {"lang": "en", "pair": "en-eo",
         "reason": "opus100 pair en-eo has no validation split"}]


# ---------------------------------------------------------------------------
# 4. the Ersatz dev-file finder
# ---------------------------------------------------------------------------

def test_find_ersatz_dev_file(synth: Path):
    root = synth / "external" / "ersatz-test-suite"
    assert be.find_ersatz_dev_file("en", str(root)) == "newscrawl.2019.dev.en"
    assert be.find_ersatz_dev_file("de", str(root)) is None  # only test files
    assert be.find_ersatz_dev_file("th", str(root)) is None  # no dir at all
    # two dev files would be ambiguous
    (root / "segmented" / "en" / "other.dev.en").write_text("x\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        be.find_ersatz_dev_file("en", str(root))
