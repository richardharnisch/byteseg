"""Tests for the paper number pipeline (scripts/paper/).

make_numbers.py, check_numbers.py and record_hardware.py are exercised on
synthetic temporary result files and a synthetic mini-paper; no real result
file is read except in the final smoke test, which pins the actual repo
state (the checker must exit 0 on the committed paper).
"""
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "paper"))

import check_numbers  # noqa: E402
import make_numbers  # noqa: E402
import record_hardware  # noqa: E402


# --------------------------------------------------------------------- helpers
CORPUS_MD = """\
# Corpus report

Some prose with 1,234 documents that the parser must NOT pick up.

**Recall self-audit** (each sampled eval sentence measured as a standalone
document): **4,958/5,000 = 99.16%** of eligible eval sentences are flagged.

**Recall self-audit on the extended index** (30 files per source, up to
100 sentences per file, seeded): **6,054/6,067 = 99.79%** of eligible eval
sentences are flagged.
"""

HW_JSON = {
    "cpu_model": "11th Gen Intel(R) Core(TM) i7-1195G7 @ 2.90GHz",
    "cores": 2,
    "hardware_threads": 4,
    "ram_gb": 16.5,
    "avx512_vnni": True,
    "os": "Test OS 1.2",
    "kernel": "1.2.3-test",
    "python": "3.11.0",
    "packages": {"onnxruntime": "9.9.9", "pytorch": "1.0", "transformers": "2.0"},
}

ALLOWLIST = """\
literal\tfile\treason\tsource
512\tpaper/sections/intro.tex\tSaT window (protocol constant)\tsrc/microsplit/fastinfer.py MAX_BLOCK
64\tpaper/sections/intro.tex\tstride (protocol constant)\tscripts/speed2/run_timing.py
1\tpaper/sections/method.tex\tconstant in the formula $W-1$\tsrc/microsplit/students.py
100\tpaper/sections/method.txt\tplaceholder\tplaceholder
"""

INTRO_TEX = """\
\\section{Intro}
SaT covers \\SatNumLanguages{} languages \\citep{frohmann-etal-2024-segment}.
The window is 512 tokens at stride 64; see \\S\\ref{sec:fake}.
% TODO(results): 99.83 hidden in a comment must be ignored
The audit flagged \\DecontamRecallPct{}\\% of \\DecontamRecallEligible{} sentences
on a machine with \\HwCores{} cores and ONNX Runtime \\HwOnnxRuntimeVersion{}.
"""

METHOD_TEX = """\
\\section{Method}
Chunks overlap by $W-1$ tokens; sat-3l-sm and i7-1195G7 are identifiers,
and 1.5em plus \\hspace{2ex} are lengths, never literals.
The protocol input is about \\SpeedProtoCharsApprox{} characters; latency
uses 100-char strings.
"""


def build_repo(tmp_path: Path, *, commit_numbers: bool = True) -> make_numbers.Sources:
    """Synthetic repo: result files, a rendered numbers.tex, an allowlist,
    and two section files whose literals are allowlisted."""
    (tmp_path / "results/corpus").mkdir(parents=True)
    (tmp_path / "results/speed").mkdir(parents=True)
    (tmp_path / "results/hardware").mkdir(parents=True)
    corpus_md = tmp_path / "results/corpus/CORPUS.md"
    corpus_md.write_text(CORPUS_MD, encoding="utf-8")
    config_sizes = tmp_path / "results/corpus/config_sizes.json"
    config_sizes.write_text(
        json.dumps({"languages": {"en": {}, "de": {}, "fr": {}}, "missing": []}),
        encoding="utf-8",
    )
    bench = tmp_path / "results/speed/bench_text.json"
    records = {
        f"Lang{i}-TB__clean": {"chars": 2000 if i else 1948} for i in range(10)
    }
    records["Lang0-TB__nopunct_all_lower"] = {"chars": 99999}  # must be ignored
    bench.write_text(json.dumps({"records": records}), encoding="utf-8")
    hardware = tmp_path / "results/hardware/codeserver.json"
    hardware.write_text(json.dumps(HW_JSON), encoding="utf-8")
    # D20 result files (synthetic values)
    d20 = tmp_path / "results/corpus/d20_probe"
    d20.mkdir(parents=True)
    (d20 / "selfcheck_b8_b9.json").write_text(json.dumps({"B8": {
        "th/ud.jsonl": {"long": 7, "long_flag_embedded": 7},
        "km/opus100.jsonl": {"long": 3, "long_flag_embedded": 3}}}),
        encoding="utf-8")
    (d20 / "probe_drop_rates.json").write_text(json.dumps({"langs": {
        "th": {"docs": 40, "reasons": {"kept": 2, "ngram13": 38}}}}),
        encoding="utf-8")
    (d20 / "probe_run_thresholds_with_space_candidates.json").write_text(
        json.dumps({"langs": {"th": {"drop_by_run_threshold": {
            "26": {"docs_dropped": 0.05}}}}}), encoding="utf-8")

    # D23 recall audit (synthetic counts)
    (tmp_path / "results/corpus").mkdir(parents=True, exist_ok=True)
    (tmp_path / "results/corpus/recall_audit_v2.json").write_text(json.dumps(
        {"by_source": {"sateval": {"n_sampled": 1000, "n_eligible": 800,
                                   "n_flagged_eligible": 796}}}),
        encoding="utf-8")
    # D31 timing records (synthetic values): SaT's library defaults, the
    # optimized SaT, D25's subword student and its tokenizer
    td = tmp_path / "results/speed2/timing_d31"
    td.mkdir(parents=True)
    for cid, cps in (("wtpsplit__sat-3l-sm__s64b32__t1", 797.4),
                     ("fastsat__sat-3l-sm__s256b1int8pc__t1", 6000.0),
                     ("fastsat__sat-3l-sm__s256b4int8pc__t4", 12000.0),
                     (f"{make_numbers.STUDENT_TIMING}__t1", 90000.0),
                     (f"{make_numbers.STUDENT_TIMING}__t4", 180000.0),
                     ("student__s1_4L_d256_w128__int8__t1", 15000.0),
                     ("tokenizer__xlmr-offsets__t1", 1500000.0)):
        (td / f"{cid}.json").write_text(json.dumps(
            {"id": cid, "chars_per_s_median": cps, "texts": "bench12clean",
             "chars": 238643,
             "per_slice_chars": {f"L{i}__clean": 1 for i in range(12)}}),
            encoding="utf-8")
    # recipe run (synthetic config and student.json)
    rr = tmp_path / "results/phase1/runs/byte-4x-hash-t3l"
    (rr / "export").mkdir(parents=True)
    (rr / "config.json").write_text(json.dumps(
        {"steps": 12000, "batch": 16, "window": 4096, "warmup": 100,
         "lr": 0.001, "weight_decay": 0.0001, "clip": 1.0, "eval_every": 500,
         "gold_weight": 0.1,
         "views": "clean:0.34,moses_lower:0.33,nopunct_lower:0.17,"
                  "lower:0.08,moses_nopunct:0.08"}), encoding="utf-8")
    (rr / "export/student.json").write_text(json.dumps(
        {"receptive_field": 269, "sizes": {"model.onnx": 67945749},
         "arch": {"dim": 16, "width": 96,
                  "dilations": [1, 2, 4, 8, 16, 32, 64],
                  "hash_orders": [3, 4, 6, 8], "hash_buckets": 1048576,
                  "hash_dim": 16}}), encoding="utf-8")
    wr = tmp_path / "results/phase1/runs/byte-w120-t3l"
    wr.mkdir(parents=True)
    (wr / "config.json").write_text(json.dumps({"width": 120}),
                                    encoding="utf-8")
    # final students' label plan (synthetic: 3 languages, cap 2M)
    (tmp_path / "results/phase2").mkdir(parents=True)
    (tmp_path / "results/phase2/label_plan.json").write_text(json.dumps(
        {"units": [{"lang": l, "unit": 0, "chars": 2_000_100,
                    "label_chars_cap": 2_000_000}
                   for l in ("en", "de", "fr")]}), encoding="utf-8")
    # Phase-1 dev compares (synthetic values; same reference in each)
    g1 = tmp_path / "results/phase1/g1"
    g1.mkdir(parents=True)
    for s, ca in (("byte-4x-t3l", 0.80), ("byte-4x-t12l", 0.79),
                  ("byte-4x-hash-t3l", 0.85), ("byte-w120-t3l", 0.81),
                  ("byte-4x-hash2-t3l", 0.84)):
        var = lambda a, b: {"macro_a": a, "macro_b": b, "point": a - b,
                            "ci_low": a - b - 0.003, "ci_high": a - b + 0.003,
                            "cells": [["en", "ud", "clean"],
                                      ["de", "ud", "clean"]]}
        for suffix, shift in (("", 0.0), ("-d35", 0.01)):
            (g1 / f"{s}{suffix}__vs__sat-3l-sm_fp32.json").write_text(
                json.dumps({"variants": {
                    "clean": var(ca - shift, 0.90),
                    "sacrene": var(ca - 0.5 + 4 * shift, 0.65)}}),
                encoding="utf-8")
        ex = tmp_path / f"results/phase1/diag/exports/{s}-d35"
        ex.mkdir(parents=True)
        (ex / "student.json").write_text(json.dumps({"threshold": 0.25}),
                                         encoding="utf-8")
    for a, b, pc, pn in (("byte-4x-hash-t3l", "byte-4x-t3l", 0.05, 0.16),
                         ("byte-4x-t12l", "byte-4x-t3l", 0.003, -0.001),
                         ("byte-w120-t3l", "byte-4x-t3l", 0.002, 0.024),
                         ("byte-4x-hash2-t3l", "byte-4x-hash-t3l", -0.001, 0.0)):
        pv = lambda x: {"macro_a": 0.5, "macro_b": 0.5 - x, "point": x,
                        "ci_low": x - 0.004, "ci_high": x + 0.004}
        (g1 / f"{a}-d35__vs__{b}-d35.json").write_text(json.dumps(
            {"variants": {"clean": pv(pc), "sacrene": pv(pn)}}),
            encoding="utf-8")
    # G0a compare_released outputs (synthetic values)
    repro = tmp_path / "results/sateval/repro"
    repro.mkdir(parents=True)
    for m, d in (("sat-1l-sm", -0.0001), ("sat-3l-sm", 0.0004),
                 ("sat-12l-sm", 0.0005)):
        (repro / f"compare_{m}.json").write_text(json.dumps({"models": {
            m: {"variants": {"clean": {"macro_delta": d, "n_langs": 10,
                                       "n_langs_within": 10}}}}}),
            encoding="utf-8")
    (repro / "compare_sat-3l_sacrene.json").write_text(json.dumps({
        "models": {"sat-3l": {"variants": {"corrupted": {
            "macro_ours": 0.6118, "macro_released": 0.6040,
            "n_langs_within": 4}}}}}), encoding="utf-8")

    sources = make_numbers.Sources(
        root=tmp_path,
        corpus_md=corpus_md,
        config_sizes=config_sizes,
        bench_text=bench,
        hardware=hardware,
    )
    sections = tmp_path / "paper/sections"
    sections.mkdir(parents=True)
    (sections / "intro.tex").write_text(INTRO_TEX, encoding="utf-8")
    (sections / "method.tex").write_text(METHOD_TEX, encoding="utf-8")
    allowlist = tmp_path / "paper/number_allowlist.tsv"
    allowlist.write_text(
        ALLOWLIST.replace(
            "100\tpaper/sections/method.txt\tplaceholder\tplaceholder",
            "100\tpaper/sections/method.tex\tlatency prefix length\t"
            "scripts/speed2/run_timing.py",
        ),
        encoding="utf-8",
    )
    if commit_numbers:
        text = make_numbers.render_numbers_tex(make_numbers.collect_macros(sources))
        (tmp_path / "paper/numbers.tex").write_text(text, encoding="utf-8")
    return sources


# ------------------------------------------------------------- make_numbers
def test_collect_macros_synthetic(tmp_path):
    macros = {m.name: m.value for m in make_numbers.collect_macros(build_repo(tmp_path))}
    assert macros["SatNumLanguages"] == "3"
    assert macros["DecontamRecallEligible"] == "5{,}000"
    assert macros["DecontamRecallFlagged"] == "4{,}958"
    assert macros["DecontamRecallPct"] == "99.16"
    assert macros["SpeedProtoChars"] == "19{,}948"
    assert macros["SpeedProtoCharsApprox"] == "20{,}000"
    assert macros["HwCpuModel"] == "i7-1195G7"
    assert macros["HwCores"] == "2"
    assert macros["HwThreads"] == "4"
    assert macros["HwRamGb"] == "16.5"
    assert macros["HwAvxVnni"] == "true"
    assert macros["HwOs"] == "Test OS 1.2"
    assert macros["HwOnnxRuntimeVersion"] == "9.9.9"
    assert macros["HwPyTorchVersion"] == "1.0"
    assert macros["HwTransformersVersion"] == "2.0"
    assert macros["SatDefaultOneThreadCps"] == "797"
    assert macros["SubwordSpeedupOverSat"] == "2.5"
    assert macros["SubwordTokenizerSharePct"] == "1"
    assert macros["SpeedBenchChars"] == "238{,}643"
    assert macros["SpeedBenchLangs"] == "12"
    assert macros["DevNumLangs"] == "2"
    assert macros["DevHashClean"] == "84.0"
    assert macros["DevHashCleanDiff"] == "$-$6.00"
    assert macros["DevHashNoisy"] == "39.0"
    assert macros["DevHashNoisyExported"] == "35.0"
    assert macros["DevHashThr"] == "0.25"
    assert macros["DevHashGainClean"] == "$+$5.00"
    assert macros["DevHashGainNoisyLo"] == "$+$15.60"
    assert macros["DevWideGainNoisy"] == "$+$2.40"
    assert macros["DevHashLargeGainClean"] == "$-$0.10"
    assert macros["FinalNumLangs"] == "3"
    assert macros["RecipeMacs"] == "196{,}704"
    assert macros["HashMacPct"] == "0.8"
    assert macros["DevTeacherTwelveGainClean"] == "$+$0.30"
    assert macros["HashOrders"] == "3, 4, 6 and 8"
    assert macros["HashBucketsLog"] == "20"
    assert macros["HashTableMB"] == "67.1"
    assert macros["TrainLrExp"] == "-3"
    assert macros["ViewCleanPct"] == "34"
    assert macros["DevWideClean"] == "80.0"
    assert macros["DevHashLargeClean"] == "83.0"
    assert macros["WideWidth"] == "120"
    assert macros["StudentOneThreadCps"] == "90{,}000"
    assert macros["StudentSpeedupOneThread"] == "15"
    assert macros["StudentSpeedupFourThread"] == "15"
    assert macros["SatOptSpeedupOverDefault"] == "7.5"
    assert macros["FinalLabelCharsPerLangM"] == "2"
    assert macros["FinalLabelCharsTotalB"] == "0.01"


def test_recall_audit_anchored_to_first_self_audit(tmp_path):
    # 4,958/5,000 must win over the extended-index decoy 6,054/6,067
    sources = build_repo(tmp_path)
    flagged, eligible, _ = make_numbers.decontam_recall(sources.corpus_md)
    assert (flagged, eligible) == (4958, 5000)


def test_render_keeps_header_and_records_sources(tmp_path):
    sources = build_repo(tmp_path)
    text = make_numbers.render_numbers_tex(make_numbers.collect_macros(sources))
    assert text.startswith(make_numbers.HEADER.rstrip("\n"))
    assert "GENERATED FILE -- DO NOT EDIT BY HAND." in text
    line = [ln for ln in text.splitlines() if "DecontamRecallPct" in ln][0]
    assert line == (
        "\\newcommand{\\DecontamRecallPct}{99.16}"
        " % results/corpus/CORPUS.md: Recall self-audit: flagged/eligible"
        " x 100, 2 decimals"
    )


def test_make_numbers_main_writes_idempotently(tmp_path):
    sources = build_repo(tmp_path)
    out = tmp_path / "paper/numbers.tex"
    assert make_numbers.main(["--root", str(tmp_path), "--out", str(out)]) == 0
    first = out.read_text(encoding="utf-8")
    assert make_numbers.main(["--root", str(tmp_path), "--out", str(out)]) == 0
    assert out.read_text(encoding="utf-8") == first
    assert "\\newcommand{\\SatNumLanguages}{3}" in first
    # --check mode: matches after writing, fails after a hand edit
    assert make_numbers.main(
        ["--root", str(tmp_path), "--out", str(out), "--check"]
    ) == 0
    out.write_text(first.replace("99.16", "99.99"), encoding="utf-8")
    assert make_numbers.main(
        ["--root", str(tmp_path), "--out", str(out), "--check"]
    ) == 1


def test_recall_pct_inconsistent_raises(tmp_path):
    sources = build_repo(tmp_path)
    sources.corpus_md.write_text(
        CORPUS_MD.replace("99.16%", "99.99%"), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="disagrees"):
        make_numbers.collect_macros(sources)


def test_recall_anchor_missing_raises(tmp_path):
    sources = build_repo(tmp_path)
    sources.corpus_md.write_text("no audit here\n", encoding="utf-8")
    with pytest.raises(ValueError, match="recall self-audit line not found"):
        make_numbers.collect_macros(sources)


def test_bench_slice_count_raises(tmp_path):
    sources = build_repo(tmp_path)
    data = json.loads(sources.bench_text.read_text(encoding="utf-8"))
    data["records"].pop("Lang9-TB__clean")
    sources.bench_text.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="found 9"):
        make_numbers.collect_macros(sources)


def test_missing_result_file_raises(tmp_path):
    sources = build_repo(tmp_path)
    sources.hardware.unlink()
    with pytest.raises(ValueError, match="committed result file not found"):
        make_numbers.collect_macros(sources)


def test_formatters():
    assert make_numbers.fmt_int(18314) == "18{,}314"
    assert make_numbers.fmt_int(85) == "85"
    assert make_numbers.fmt_pct(99.82543) == "99.83"
    assert make_numbers.fmt_float(16.5, 1) == "16.5"
    assert make_numbers.fmt_float(16.0, 1) == "16"
    assert make_numbers.approx_chars(199448) == 200000
    assert make_numbers.approx_chars(19948) == 20000


# --------------------------------------------------------- literal detection
def test_find_literals_ignores_and_flags():
    tex = "\n".join(
        [
            r"% TODO(results): 99.83 hidden in a comment",
            r"sat-3l-sm and i7-1195G7 are identifiers, not literals",
            r"the audit flagged 18,314 of them, i.e. 99.83\% (v2.13, UD~2.5)",
            r"the 2.5th percentile with margins $-0.5$ and $-1.0$",
            r"OPUS-100 has 10,000 docs; see \ref{sec:x} and \citep{key2020}",
            r"a length of 1em and \hspace{2ex} are not literals",
            r"ONNX Runtime 1.32.0 at stride 512",
        ]
    )
    found = check_numbers.find_literals(tex)
    assert found == [
        (3, "18,314"),
        (3, "99.83"),
        (3, "2.13"),
        (3, "2.5"),
        (4, "2.5"),
        (4, "0.5"),
        (4, "1.0"),
        (5, "100"),
        (5, "10,000"),
        (7, "1.32.0"),
        (7, "512"),
    ]


def test_used_and_glued_macros():
    text = (
        r"a \SatNumLanguages{} languages \citep{x} "
        r"b \MadeUp c \HwCores" + "\nfoo"
    )
    assert check_numbers.used_macros(text) == {
        "SatNumLanguages",
        "MadeUp",
        "HwCores",
    }
    glued = check_numbers.GLUED_MACRO_RE.findall(
        check_numbers.COMMENT_RE.sub(" ", text)
    )
    # \MadeUp c and \HwCores\nfoo glue (TeX eats the space after the macro
    # name); \SatNumLanguages{} is protected by its braces
    assert set(glued) == {"MadeUp", "HwCores"}
    # a macro mentioned only in a comment (e.g. a % TODO plan) is not used
    commented = "% TODO(results): \\PlannedMacro later\nreal \\SatNumLanguages{}\n"
    stripped = check_numbers.COMMENT_RE.sub(" ", commented)
    assert check_numbers.used_macros(stripped) == {"SatNumLanguages"}


# ---------------------------------------------------------------- the checker
def test_check_passes_on_synthetic_repo(tmp_path):
    sources = build_repo(tmp_path)
    failures, ok = check_numbers.run_check(
        sources, tmp_path / "paper", tmp_path / "paper/number_allowlist.tsv",
        tmp_path,
    )
    assert failures == []
    assert len(ok) == 4


def test_check_fails_on_unallowlisted_literal(tmp_path):
    sources = build_repo(tmp_path)
    intro = tmp_path / "paper/sections/intro.tex"
    intro.write_text(
        intro.read_text(encoding="utf-8") + "The count is 42.\n", encoding="utf-8"
    )
    failures, _ = check_numbers.run_check(
        sources, tmp_path / "paper", tmp_path / "paper/number_allowlist.tsv",
        tmp_path,
    )
    assert any("42" in f and "intro.tex" in f for f in failures)
    assert any("not in" in f and "allowlist" in f for f in failures)


def test_check_fails_on_stale_allowlist_entry(tmp_path):
    sources = build_repo(tmp_path)
    allowlist = tmp_path / "paper/number_allowlist.tsv"
    allowlist.write_text(
        allowlist.read_text(encoding="utf-8")
        + "999\tpaper/sections/intro.tex\tgone\tremoved script\n",
        encoding="utf-8",
    )
    failures, _ = check_numbers.run_check(
        sources, tmp_path / "paper", allowlist, tmp_path
    )
    assert any("stale" in f and "999" in f for f in failures)


def test_check_fails_on_changed_result_value(tmp_path):
    sources = build_repo(tmp_path)
    sources.corpus_md.write_text(
        CORPUS_MD.replace("4,958/5,000 = 99.16%", "4,900/5,000 = 98.00%"),
        encoding="utf-8",
    )
    failures, _ = check_numbers.run_check(
        sources, tmp_path / "paper", tmp_path / "paper/number_allowlist.tsv",
        tmp_path,
    )
    assert any("does not match a fresh regeneration" in f for f in failures)
    assert any(
        "\\DecontamRecallPct" in f and "99.16" in f and "98.00" in f
        for f in failures
    )
    assert any("\\DecontamRecallFlagged" in f for f in failures)


def test_check_fails_on_undefined_macro(tmp_path):
    sources = build_repo(tmp_path)
    intro = tmp_path / "paper/sections/intro.tex"
    intro.write_text(
        intro.read_text(encoding="utf-8") + "Speed: \\MadeUpSpeed{} x.\n",
        encoding="utf-8",
    )
    failures, _ = check_numbers.run_check(
        sources, tmp_path / "paper", tmp_path / "paper/number_allowlist.tsv",
        tmp_path,
    )
    assert any("\\MadeUpSpeed" in f and "not defined" in f for f in failures)


def test_check_fails_on_missing_macro_source_file(tmp_path):
    sources = build_repo(tmp_path)
    numbers = tmp_path / "paper/numbers.tex"
    numbers.write_text(
        numbers.read_text(encoding="utf-8").replace(
            "results/speed/bench_text.json", "results/speed/missing.json"
        ),
        encoding="utf-8",
    )
    failures, _ = check_numbers.run_check(
        sources, tmp_path / "paper", tmp_path / "paper/number_allowlist.tsv",
        tmp_path,
    )
    assert any(
        "missing.json" in f and "SpeedProtoChars" in f for f in failures
    )


def test_check_fails_on_hand_edited_numbers_tex(tmp_path):
    sources = build_repo(tmp_path)
    numbers = tmp_path / "paper/numbers.tex"
    numbers.write_text(
        numbers.read_text(encoding="utf-8")
        + "\\newcommand{\\Bogus}{1} % results/nowhere.json: x\n",
        encoding="utf-8",
    )
    failures, _ = check_numbers.run_check(
        sources, tmp_path / "paper", tmp_path / "paper/number_allowlist.tsv",
        tmp_path,
    )
    assert any("does not match a fresh regeneration" in f for f in failures)
    assert any("\\Bogus" in f for f in failures)


def test_allowlist_validation(tmp_path):
    allowlist = tmp_path / "allowlist.tsv"
    allowlist.write_text("a\tb\n1\tx\treason\tsource\n", encoding="utf-8")
    with pytest.raises(ValueError, match="header"):
        check_numbers.load_allowlist(allowlist)
    allowlist.write_text(
        "literal\tfile\treason\tsource\n1\tx\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="4 tab-separated"):
        check_numbers.load_allowlist(allowlist)
    allowlist.write_text(
        "literal\tfile\treason\tsource\n# comment row is skipped\n"
        "1\tfile.tex\tr\ts\n",
        encoding="utf-8",
    )
    rows = check_numbers.load_allowlist(allowlist)
    assert len(rows) == 1 and rows[0]["literal"] == "1"


def test_check_exit_code_via_main(tmp_path):
    build_repo(tmp_path)
    rc = check_numbers.main(
        ["--paper-dir", str(tmp_path / "paper"),
         "--allowlist", str(tmp_path / "paper/number_allowlist.tsv"),
         "--root", str(tmp_path)]
    )
    assert rc == 0


# --------------------------------------------------------- record_hardware
LSCPU_SAMPLE = """\
Architecture:        x86_64
CPU(s):              4
Model name:          11th Gen Intel(R) Core(TM) i7-1195G7 @ 2.90GHz
Thread(s) per core:  2
Core(s) per socket:  2
Socket(s):           1
NUMA node(s):        1
Flags:               fpu mmx sse sse2 avx avx2 avx512f avx512_vnni avx512bw
"""

MEMINFO_SAMPLE = "MemTotal:       16105512 kB\nMemFree:         4521932 kB\n"
OS_RELEASE_SAMPLE = 'NAME="Test"\nPRETTY_NAME="Ubuntu 24.04.5 LTS"\n'


def test_parse_lscpu_and_flag_detection():
    cpu = record_hardware.parse_lscpu(LSCPU_SAMPLE)
    assert cpu["cpu_model"] == "11th Gen Intel(R) Core(TM) i7-1195G7 @ 2.90GHz"
    assert cpu["cores"] == 2
    assert cpu["hardware_threads"] == 4
    assert cpu["avx512_vnni"] is True
    without_vnni = record_hardware.parse_lscpu(
        LSCPU_SAMPLE.replace(" avx512_vnni", "")
    )
    assert without_vnni["avx512_vnni"] is False
    with pytest.raises(ValueError, match="Model name"):
        record_hardware.parse_lscpu("CPU(s): 4\n")


def test_parse_meminfo_and_os_release():
    kib = record_hardware.parse_meminfo(MEMINFO_SAMPLE)
    assert kib == 16105512
    assert record_hardware.mem_to_gb(kib) == 16.5
    assert record_hardware.mem_to_gib(kib) == 15.36
    with pytest.raises(ValueError, match="MemTotal"):
        record_hardware.parse_meminfo("MemFree: 1 kB\n")
    assert (
        record_hardware.parse_os_release(OS_RELEASE_SAMPLE) == "Ubuntu 24.04.5 LTS"
    )


def test_build_record_packages_and_write(tmp_path):
    record = record_hardware.build_record(
        cpu=record_hardware.parse_lscpu(LSCPU_SAMPLE),
        mem_total_kib=record_hardware.parse_meminfo(MEMINFO_SAMPLE),
        os_pretty=record_hardware.parse_os_release(OS_RELEASE_SAMPLE),
        kernel="1.2.3-test",
        python_version="3.12.9",
        package_versions={
            "onnxruntime": "1.32.0",
            "torch": "2.7.1+cpu",
            "transformers": "4.51.3",
        },
        recorded_at="2026-12-08T00:00:00+00:00",
    )
    assert record["packages"] == {
        "onnxruntime": "1.32.0",
        "pytorch": "2.7.1+cpu",
        "transformers": "4.51.3",
    }
    assert record["ram_gb"] == 16.5 and record["ram_gib"] == 15.36
    assert record["cores"] == 2 and record["hardware_threads"] == 4
    out = tmp_path / "hw.json"
    out.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded["cpu_model"].startswith("11th Gen")
    with pytest.raises(ValueError, match="missing package versions"):
        record_hardware.build_record(
            cpu=record_hardware.parse_lscpu(LSCPU_SAMPLE),
            mem_total_kib=1,
            os_pretty="x",
            kernel="k",
            python_version="p",
            package_versions={"onnxruntime": "1"},
            recorded_at="t",
        )


# ------------------------------------------------------------- real repo
def test_real_repo_check_passes():
    """The committed paper must satisfy its own number gate."""
    failures, ok = check_numbers.run_check(
        make_numbers.default_sources(),
        REPO / "paper",
        REPO / "paper/number_allowlist.tsv",
        REPO,
    )
    assert failures == []
    assert any("matches a fresh regeneration" in line for line in ok)


def test_real_repo_numbers_tex_is_fresh():
    text = make_numbers.render_numbers_tex(
        make_numbers.collect_macros(make_numbers.default_sources())
    )
    committed = (REPO / "paper/numbers.tex").read_text(encoding="utf-8")
    assert committed == text


def test_recipe_macs_match_byte_student():
    """make_numbers' inline MAC formula equals byte_student.per_byte_macs
    for the committed recipe run."""
    import sys
    sys.path.insert(0, str(make_numbers.REPO_ROOT / "src"))
    from microsplit.byte_student import ByteStudentConfig, per_byte_macs
    sj = json.loads((make_numbers.REPO_ROOT / make_numbers.RECIPE_RUN /
                     "export/student.json").read_text(encoding="utf-8"))
    cfg = ByteStudentConfig.from_dict({**sj["arch"], "name": "x",
                                       "variant": "hash", "threshold": 0.5})
    macros = {m.name: m.value
              for m in make_numbers.recipe_macros(make_numbers.REPO_ROOT)}
    assert macros["RecipeMacs"] == make_numbers.fmt_int(per_byte_macs(cfg))


def test_check_final_tables_refuses_preview_tables(tmp_path):
    """Check 8: a test-split table (main/tools/perlang/secondary) the
    paper inputs must come from the final control file; dev-only tables
    (ablations, repro, speed) may come from the preview config."""
    paper = tmp_path / "paper"
    (paper / "tables").mkdir(parents=True)
    (paper / "sections").mkdir()
    for name in ("main", "repro"):
        (paper / "tables" / f"{name}.tex").write_text("x\n", encoding="utf-8")
    (paper / "main.tex").write_text(
        "% \\input{tables/main} commented out\n\\input{tables/repro}\n",
        encoding="utf-8")
    manifest = paper / "generated.json"
    manifest.write_text(json.dumps(
        {"config_file": "paper/tables_config_preview.json"}), encoding="utf-8")
    failures, _ = check_numbers.check_final_tables(paper, tmp_path)
    assert failures == []                 # repro only; main is commented
    (paper / "main.tex").write_text("\\input{tables/main}\n",
                                    encoding="utf-8")
    failures, _ = check_numbers.check_final_tables(paper, tmp_path)
    assert len(failures) == 1 and "main" in failures[0]
    manifest.write_text(json.dumps(
        {"config_file": "paper/tables_config_final.json"}), encoding="utf-8")
    failures, ok = check_numbers.check_final_tables(paper, tmp_path)
    assert failures == [] and ok


def test_matched_slice_cps():
    """The student's throughput on another record's slices: chars over
    seconds summed over exactly those slices (worked by hand: 300 chars in
    2 s on slices a and b), and a slice the student did not time is an
    error rather than a silent drop."""
    import make_numbers as mn
    student = {"per_slice_median_s": {"a": 1.0, "b": 1.0, "c": 10.0},
               "per_slice_chars": {"a": 100, "b": 200, "c": 50}}
    other = {"per_slice_chars": {"a": 100, "b": 200}}
    assert mn.matched_slice_cps(student, other) == 150.0
    with pytest.raises(ValueError):
        mn.matched_slice_cps(student, {"per_slice_chars": {"d": 1}})
