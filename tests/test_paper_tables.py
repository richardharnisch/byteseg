"""Tests for the paper's generated tables and figures (scripts/paper/).

make_tables.py and make_figures.py are exercised on synthetic result files
in tmp_path, in the exact formats of the real result files (per-cell JSONs,
coverage JSONs, compare JSONs, per-config timing JSONs): the committed
placeholder mode (inputs.kind == "synthetic", the seeded tree written by
make_tables itself) and the real-results mode (inputs.kind == "results", a
hand-built minimal tree).  scripts/final_eval/compare.py is itself run on a
tiny synthetic cell tree and its real output is fed to make_tables.py (no
hand-written compare JSON there), pinning the compare shape the synthetic
writer must emit exactly.  The figure tests assert the ACL column width
(219.08 pt), the height budget and that no text bounding box (titles, tick
labels, axis labels, legend, watermark) overlaps another.  The last tests
pin the real repository state: every committed placeholder must regenerate
byte for byte.
"""
import itertools
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "paper"))

import check_numbers  # noqa: E402
import make_figures  # noqa: E402
import make_numbers  # noqa: E402
import make_tables as mt  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402


# ------------------------------------------------------------- test configs
LANGS = ["en", "de", "ru", "zh", "ja"]           # zh/ja = no-space languages
DATASETS = ["ud", "opus100", "ersatz"]
SAT = "fastsat:sat-3l-sm:s256:fp32"
SAT_TIMING = "fastsat__sat-3l-sm__s256b32fp32"
STU = "student:syn/student_a"
STU_TIMING = "student__student_a__fp32"


def build_doc(*, seed=20261208, langs=None, kind="synthetic") -> dict:
    """A small control file in the committed paper/generated.json format."""
    langs = list(langs or LANGS)
    return {
        "version": 1,
        "comment": ["test control file"],
        "config": {
            "threads": {"one": 1, "all_cores": 4},
            "datasets": list(DATASETS),
            "no_space_langs": ["zh", "ja", "th", "km", "my"],
            "script_order": ["Latin", "Cyrillic", "Devanagari", "Hangul",
                             "CJK"],
            "inputs": {
                "kind": kind,
                "synthetic": {"seed": seed, "langs": langs,
                              "variants": ["clean", "corrupted"]},
                "results": {"cells_root": "results/final/test",
                            "compare_dir": "results/final/compare",
                            "timing_dir": "results/speed2/timing"},
            },
            "tables": {
                "main": {
                    "points": {
                        "A": {
                            "sat": {"system": SAT, "timing": SAT_TIMING,
                                    "label": "SaT-3L"},
                            "student": {"system": STU, "timing": STU_TIMING,
                                        "label": "Student A"},
                            "compare": "student_a_vs_sat_a.json",
                        }
                    }
                },
                "speed": {
                    "systems": [
                        {"label": "wtpsplit default",
                         "timing": "wtpsplit__sat-3l-sm__s64b32"},
                        {"label": "SaT-3L", "timing": SAT_TIMING,
                         "latency": f"{SAT_TIMING}__latency"},
                        {"label": "Student A", "timing": STU_TIMING,
                         "latency": f"{STU_TIMING}__latency"},
                    ]
                },
                "baselines": {
                    "tools": [
                        {"label": "PySBD",
                         "system": "tool:pysbd:default:pysbd-0.3.4"},
                        {"label": "UDPipe 1",
                         "system": "tool:udpipe:tokenize:udpipe-1.2.0"},
                    ],
                    "reference": [
                        {"label": "SaT-3L", "system": SAT},
                        {"label": "Student A", "system": STU},
                    ],
                },
                "perlang": {
                    "sat": {"system": SAT, "label": "SaT"},
                    "student": {"system": STU, "label": "Student"},
                    "langs": langs,
                },
                "ablations": {
                    "main_student": {"label": "Student A (main)"},
                    "rows": [
                        {"label": "clean-view targets only",
                         "compare": "student_a_clean_vs_student_a.json",
                         "a": "student:syn/student_a_clean",
                         "b": STU},
                    ],
                },
            },
            "figures": {
                "speed_accuracy": {
                    "threads_for_x": 1,
                    "pareto_group": "sat_frontier",
                    "groups": {
                        "sat_frontier": {
                            "label": "SaT frontier",
                            "systems": [
                                {"label": "sat-3l s64", "system": "fastsat:sat-3l-sm:s64:fp32",
                                 "timing": "fastsat__sat-3l-sm__s64b32fp32"},
                                {"label": "sat-3l s256", "system": SAT,
                                 "timing": SAT_TIMING},
                                {"label": "sat-3l s512", "system": "fastsat:sat-3l-sm:s512:fp32",
                                 "timing": "fastsat__sat-3l-sm__s512b32fp32"},
                            ],
                        },
                        "tools": {
                            "label": "Tools",
                            "systems": [
                                {"label": "PySBD",
                                 "system": "tool:pysbd:default:pysbd-0.3.4",
                                 "timing": "tool__pysbd__default"},
                                {"label": "UDPipe 1",
                                 "system": "tool:udpipe:tokenize:udpipe-1.2.0",
                                 "timing": "tool__udpipe__tokenize"},
                            ],
                        },
                        "students": {
                            "label": "Students",
                            "systems": [
                                {"label": "Student A", "system": STU,
                                 "timing": STU_TIMING},
                            ],
                        },
                    },
                }
            },
        },
        "outputs": {},
    }


def write_doc(doc: dict, path: Path) -> Path:
    path.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    return path


def materialize(doc: dict, dest: Path) -> Path:
    """Write the synthetic input tree of the doc's config (so the tests can
    read the very files the tables were built from)."""
    return mt.write_synthetic_inputs(dest, doc["config"])


def generate_tables(doc: dict, root: Path, out: Path) -> list[dict]:
    return mt.generate_tables(doc["config"], root, out)


# ------------------------------------------------------------ table content
def test_tables_generate_deterministically(tmp_path):
    doc = build_doc()
    out1, out2 = tmp_path / "t1", tmp_path / "t2"
    entries1 = generate_tables(doc, tmp_path, out1)
    entries2 = generate_tables(doc, tmp_path, out2)
    assert [e["path"] for e in entries1] == [
        f"paper/tables/{n}.tex"
        for n in ("main", "speed", "baselines", "perlang", "ablations")]
    for e in entries1:
        assert e["synthetic"] is True
        a = (out1 / Path(e["path"]).name).read_bytes()
        b = (out2 / Path(e["path"]).name).read_bytes()
        assert a == b, f"{e['path']} is not deterministic"
    # every table starts with the SYNTHETIC marker and its inputs + sha256
    main_tex = (out1 / "main.tex").read_text(encoding="utf-8")
    assert "% SYNTHETIC PLACEHOLDER" in main_tex
    assert "GENERATED FILE -- DO NOT EDIT BY HAND." in main_tex
    assert "% Inputs (name, sha256):" in main_tex
    assert "compare/student_a_vs_sat_a.json  sha256=" in main_tex
    assert "timing/student__student_a__fp32__t1.json  sha256=" in main_tex


def test_config_accepts_yaml(tmp_path):
    doc = build_doc()
    yaml_path = tmp_path / "generated.yaml"
    import yaml
    yaml_path.write_text(yaml.safe_dump(doc), encoding="utf-8")
    loaded = mt.load_config(yaml_path)
    out = tmp_path / "yaml_tables"
    entries = mt.generate_tables(loaded["config"], tmp_path, out)
    assert len(entries) == 5
    json_out = tmp_path / "json_tables"
    generate_tables(doc, tmp_path, json_out)
    assert (out / "main.tex").read_text(encoding="utf-8") == \
        (json_out / "main.tex").read_text(encoding="utf-8")


def test_main_table_copies_compare_json_exactly(tmp_path):
    doc = build_doc()
    tree = materialize(doc, tmp_path / "syn")
    cmp_doc = json.loads(
        (tree / "compare" / "student_a_vs_sat_a.json").read_text("utf-8"))
    clean, noisy = cmp_doc["variants"]["clean"], cmp_doc["variants"]["corrupted"]
    # the synthetic compare file is format-faithful
    assert cmp_doc["a"] == STU and cmp_doc["b"] == SAT
    assert clean["verdict"] in ("NON-INFERIOR", "NOT NON-INFERIOR")
    assert cmp_doc["partial"] is False
    assert cmp_doc["n_compared_langs"] == len(LANGS)
    assert cmp_doc["compared_langs"] == sorted(LANGS)
    assert cmp_doc["claim"] in ("NON-INFERIOR", "NOT SHOWN")
    assert cmp_doc["variants"]["clean"]["seed"] == 0
    assert cmp_doc["variants"]["corrupted"]["seed"] == 1
    sat1 = json.loads((tree / "timing" / f"{SAT_TIMING}__t1.json")
                      .read_text("utf-8"))
    stu1 = json.loads((tree / "timing" / f"{STU_TIMING}__t1.json")
                      .read_text("utf-8"))
    sat4 = json.loads((tree / "timing" / f"{SAT_TIMING}__t4.json")
                      .read_text("utf-8"))
    stu4 = json.loads((tree / "timing" / f"{STU_TIMING}__t4.json")
                      .read_text("utf-8"))

    out = tmp_path / "tables"
    generate_tables(doc, tmp_path, out)
    tex = (out / "main.tex").read_text(encoding="utf-8")
    # macros, difference, CI and verdict copied from the compare JSON exactly
    assert f"{mt.fmt_f1(clean['macro_b'])} & {mt.fmt_f1(noisy['macro_b'])}" in tex
    assert f"{mt.fmt_f1(clean['macro_a'])} & {mt.fmt_f1(noisy['macro_a'])}" in tex
    assert mt.fmt_diff_ci(clean["point"], clean["ci_low"],
                          clean["ci_high"]) in tex
    assert mt.fmt_diff_ci(noisy["point"], noisy["ci_low"],
                          noisy["ci_high"]) in tex
    assert mt.fmt_verdict(clean["verdict"]) in tex
    assert mt.fmt_verdict(noisy["verdict"]) in tex
    # the overall claim column is copied verbatim from the compare JSON's
    # claim field, never recomputed from the per-variant verdicts
    assert "Overall" in tex
    assert f"& {mt.fmt_claim(cmp_doc['claim'])} &" in tex
    # the caption's language count is the COMPARED count (never the
    # requested list 'langs')
    assert f"{cmp_doc['n_compared_langs']}-language" in tex
    # margins in the caption come from the compare JSON, never recomputed
    assert mt.fmt_margin(clean["margin_points"]) in tex
    assert mt.fmt_margin(noisy["margin_points"]) in tex
    # speed-ups from the timing JSONs, at 1 thread and at all cores
    assert (f"{mt.fmt_speedup(stu1['chars_per_s_median'] / sat1['chars_per_s_median'])} & "
            f"{mt.fmt_speedup(stu4['chars_per_s_median'] / sat4['chars_per_s_median'])}") in tex
    # the point-A row names the configured systems
    assert "SaT-3L" in tex and "Student A" in tex
    # a complete comparison carries no dagger note
    assert "dagger" not in tex


# --------------------------------------- the real compare.py as the input
def write_eval_cell(cells_root: Path, system_id: str, lang: str,
                    dataset: str, variant: str, *, tp: int = 80,
                    fp: int = 4, fn: int = 4, n_blocks: int = 3,
                    threshold: float = 0.25, git_commit: str = "testcommit"):
    """One per-cell JSON in the format of final_eval.write_cell_json that
    compare.py accepts: the identity fields must match the path, the
    bootstrap protocol constants must be 10/10, and the block sums must
    reproduce the official f1."""
    blocks = [{"block": b, "first_sentence": b * 10, "n_sentences": 10,
               "tp": tp, "fp": fp, "fn": fn} for b in range(n_blocks)]
    stp, sfp, sfn = (sum(bl[k] for bl in blocks) for k in ("tp", "fp", "fn"))
    doc = {
        "system": system_id, "system_id": system_id, "lang": lang,
        "dataset": dataset, "variant": variant, "threshold": threshold,
        "evalset": f"synthetic/evalsets/{lang}/{dataset}__{variant}.jsonl",
        "evalset_sha256": f"sha256:{lang}:{dataset}:{variant}",
        "n_sentences": 10 * n_blocks, "n_chars": 1000,
        "f1": 2 * stp / (2 * stp + sfp + sfn),
        "precision": stp / (stp + sfp), "recall": stp / (stp + sfn),
        "seconds": 0.1, "exclude_every_k": 10, "block_size": 10,
        "model_files": {}, "predicted_offsets": [], "blocks": blocks,
        "split": "test", "git_commit": git_commit,
        "command_line": "test cell tree for compare.py",
    }
    p = cells_root / system_id / lang / f"{dataset}__{variant}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")


def test_compare_py_output_feeds_make_tables(tmp_path):
    """scripts/final_eval/compare.py itself runs on a tiny synthetic cell
    tree (inside tmp_path; nothing under results/ is touched) and its real
    output feeds make_tables.py -- no hand-written compare JSON anywhere
    in this test.  Pins both that the main table copies compare.py's
    numbers verbatim (count, verdicts, overall claim) and that the
    synthetic placeholder compare file carries exactly the same shape as
    the real output."""
    cells_root = tmp_path / "results" / "final" / "test"
    for lang in LANGS:
        for ds in DATASETS:
            for variant in ("clean", "corrupted"):
                # the student is slightly worse than SaT, more so on
                # noisy text (the verdict is compare.py's, not the test's)
                tp = 80 if variant == "clean" else 60
                fp = 4 if variant == "clean" else 6
                fn = 4 if variant == "clean" else 5
                write_eval_cell(cells_root, STU, lang, ds, variant,
                                tp=tp, fp=fp, fn=fn)
                write_eval_cell(cells_root, SAT, lang, ds, variant,
                                tp=tp + 2, fp=fp, fn=fn)
    compare_dir = tmp_path / "compare"
    compare_json = compare_dir / "student_vs_sat.json"
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    proc = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "final_eval" / "compare.py"),
         "--a", STU, "--b", SAT, "--split", "test",
         "--results-root", str(cells_root),
         "--langs", *LANGS, "--datasets", *DATASETS,
         "--n", "200", "--out", str(compare_json)],
        capture_output=True, text=True, env=env, timeout=300)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    real = json.loads(compare_json.read_text("utf-8"))
    # compare.py's own output: the compared languages, never the request
    assert real["partial"] is False
    assert real["n_compared_langs"] == len(LANGS)
    assert real["compared_langs"] == sorted(LANGS)
    assert real["claim"] in ("NON-INFERIOR", "NOT SHOWN")
    for i, variant in enumerate(("clean", "corrupted")):
        v = real["variants"][variant]
        assert v["seed"] == i          # --seed 0 + the variant's index
        assert v["cells"] == sorted([[l, d, variant]
                                      for l in LANGS for d in DATASETS])
        assert v["verdict"] in ("NON-INFERIOR", "NOT NON-INFERIOR")
        assert v["margin_points"] == (-0.5 if variant == "clean" else -1.0)
    assert real["provenance"][STU]["threshold"] == 0.25
    assert real["provenance"][SAT]["git_commits"] == ["testcommit"]

    # a results-mode config built around that real output only
    timing_dir = tmp_path / "timing"
    for t in (1, 4):
        write_timing(timing_dir, SAT_TIMING, t, 2200 * t / 2)
        write_timing(timing_dir, STU_TIMING, t, 24800 * t / 2)
    doc = build_doc(kind="results")
    doc["config"]["inputs"]["results"] = {
        "cells_root": str(cells_root), "compare_dir": str(compare_dir),
        "timing_dir": str(timing_dir)}
    doc["config"]["tables"] = {"main": {"points": {"A": {
        "sat": {"system": SAT, "timing": SAT_TIMING},
        "student": {"system": STU, "timing": STU_TIMING},
        "compare": "student_vs_sat.json"}}}}
    out = tmp_path / "tables"
    mt.generate_tables(doc["config"], tmp_path, out)
    tex = (out / "main.tex").read_text(encoding="utf-8")
    clean, noisy = real["variants"]["clean"], real["variants"]["corrupted"]
    # every compare-derived cell is copied from the real output verbatim
    assert (f"{mt.fmt_f1(clean['macro_b'])} & "
            f"{mt.fmt_f1(noisy['macro_b'])}") in tex
    assert (f"{mt.fmt_f1(clean['macro_a'])} & "
            f"{mt.fmt_f1(noisy['macro_a'])}") in tex
    assert mt.fmt_diff_ci(clean["point"], clean["ci_low"],
                          clean["ci_high"]) in tex
    assert mt.fmt_diff_ci(noisy["point"], noisy["ci_low"],
                           noisy["ci_high"]) in tex
    assert mt.fmt_verdict(clean["verdict"]) in tex
    assert mt.fmt_verdict(noisy["verdict"]) in tex
    assert f"& {mt.fmt_claim(real['claim'])} &" in tex
    assert f"{real['n_compared_langs']}-language" in tex

    # the synthetic placeholder compare file has EXACTLY the shape of the
    # real compare.py output: the same keys in the same order, the same
    # types, the same nested structure
    syn_doc = build_doc()
    tree = materialize(syn_doc, tmp_path / "syn")
    synth = json.loads((tree / "compare" / "student_a_vs_sat_a.json")
                       .read_text("utf-8"))
    assert list(synth) == list(real), "top-level keys differ"
    for key in real:
        assert type(synth[key]) is type(real[key]), key
    assert list(synth["provenance"][STU]) == list(real["provenance"][STU])
    for variant in ("clean", "corrupted"):
        assert list(synth["variants"][variant]) == \
            list(real["variants"][variant])
        pl_synth = synth["variants"][variant]["per_language"]
        pl_real = real["variants"][variant]["per_language"]
        assert pl_synth and pl_real
        assert list(next(iter(pl_synth.values()))) == \
            list(next(iter(pl_real.values())))
    # and the same semantics for the fields the tables read
    assert synth["partial"] is False
    assert synth["claim"] in ("NON-INFERIOR", "NOT SHOWN")
    assert synth["n_compared_langs"] == len(syn_doc["config"]["inputs"]
                                            ["synthetic"]["langs"])


def test_partial_compare_needs_allow_partial(tmp_path, results_repo):
    """A compare JSON with partial: true fails the generation with an error
    naming the file, unless the config entry sets allow_partial: true, in
    which case the table shows the compared count with a dagger and the
    caption says so (main table and ablations alike)."""
    doc, root = results_repo
    compare_dir = root / "results" / "final" / "compare"
    write_compare(compare_dir, "student_a_vs_sat_a.json", STU, SAT, LANGS,
                  partial=True)
    with pytest.raises(ValueError,
                       match=r"student_a_vs_sat_a.json.*partial comparison"):
        mt.generate_tables(doc["config"], root, tmp_path / "out")

    doc["config"]["tables"]["main"]["points"]["A"]["allow_partial"] = True
    out = tmp_path / "out"
    mt.generate_tables(doc["config"], root, out)
    tex = (out / "main.tex").read_text(encoding="utf-8")
    real = json.loads((compare_dir / "student_a_vs_sat_a.json")
                      .read_text("utf-8"))
    # the compared count with a dagger, the caption saying so
    assert f"{real['n_compared_langs']}$^{{\\dagger}}$-language" in tex
    assert "dagger marks a partial comparison" in tex
    assert f"{len(LANGS)}-language" not in tex

    # the ablations table applies the same gate
    write_compare(compare_dir, "student_a_clean_vs_student_a.json",
                  "student:syn/student_a_clean", STU, LANGS, partial=True)
    with pytest.raises(
            ValueError,
            match=r"student_a_clean_vs_student_a.json.*partial comparison"):
        mt.generate_tables(doc["config"], root, tmp_path / "out2")
    doc["config"]["tables"]["ablations"]["rows"][0]["allow_partial"] = True
    mt.generate_tables(doc["config"], root, tmp_path / "out3")
    abl = (tmp_path / "out3" / "ablations.tex").read_text(encoding="utf-8")
    assert "clean-view targets only$^{\\dagger}$" in abl
    assert "dagger marks a partial comparison" in abl


def test_claim_null_is_an_error_for_the_main_table(tmp_path, results_repo):
    """compare.py writes claim: null when fewer than both variants were
    compared; the main table must not show an overall verdict then."""
    doc, root = results_repo
    write_compare(root / "results" / "final" / "compare",
                  "student_a_vs_sat_a.json", STU, SAT, LANGS,
                  variants_compared=("clean",))
    with pytest.raises(ValueError, match=r"student_a_vs_sat_a.json.*"
                       r"overall claim is None"):
        mt.generate_tables(doc["config"], root, tmp_path / "out")


def test_speed_table_from_timing_jsons(tmp_path):
    doc = build_doc()
    tree = materialize(doc, tmp_path / "syn")
    out = tmp_path / "tables"
    generate_tables(doc, tmp_path, out)
    tex = (out / "speed.tex").read_text(encoding="utf-8")
    for label, timing in (("wtpsplit default", "wtpsplit__sat-3l-sm__s64b32"),
                          ("SaT-3L", SAT_TIMING),
                          ("Student A", STU_TIMING)):
        t1 = json.loads((tree / "timing" / f"{timing}__t1.json")
                        .read_text("utf-8"))
        t4 = json.loads((tree / "timing" / f"{timing}__t4.json")
                        .read_text("utf-8"))
        assert label in tex
        assert mt.fmt_chars(t1["chars_per_s_median"]) in tex
        assert mt.fmt_chars(t4["chars_per_s_median"]) in tex
        for script, rate in t1["per_script_chars_per_s"].items():
            assert mt.fmt_chars(rate) in tex, f"{script} rate missing"
        assert mt.fmt_rss_mb(t1["peak_rss_kb"]) in tex
        assert mt.fmt_mb(t1["model_info"]["onnx_size_mb"]) in tex
        assert mt.fmt_seconds(t1["model_info"]["load_s"]) in tex
    # latency: the two systems with a latency config, at 1 thread
    for timing in (SAT_TIMING, STU_TIMING):
        lat = json.loads((tree / "timing" / f"{timing}__latency__t1.json")
                         .read_text("utf-8"))
        assert mt.fmt_ms(lat["latency_ms"]["prefix100"]) in tex
        assert mt.fmt_ms(lat["latency_ms"]["prefix1000"]) in tex


def test_baselines_unsupported_langs_and_contamination(tmp_path):
    doc = build_doc()
    tree = materialize(doc, tmp_path / "syn")
    out = tmp_path / "tables"
    generate_tables(doc, tmp_path, out)
    tex = (out / "baselines.tex").read_text(encoding="utf-8")

    # PySBD supports only de/en/hi/ko/ru -> 3 of the test's 5 languages;
    # its macro covers exactly those languages' cells, never a zero for an
    # unsupported language
    cov = json.loads(
        (tree / "cells" / "tool_pysbd_default_pysbd-0.3.4.coverage.json")
        .read_text("utf-8"))
    supported = [l for l in cov["supported"] if l in LANGS]
    assert supported == ["en", "de", "ru"]   # in the config's language order
    cells_root = tree / "cells" / "tool:pysbd:default:pysbd-0.3.4"
    macros = {}
    for variant in ("clean", "corrupted"):
        per_lang = []
        for lang in supported:
            vals = [json.loads(
                (cells_root / lang / f"{ds}__{variant}.json")
                .read_text("utf-8"))["f1"] for ds in DATASETS]
            per_lang.append(sum(vals) / len(vals))
        macros[variant] = sum(per_lang) / len(per_lang)
    row = [ln for ln in tex.splitlines() if ln.startswith("PySBD &")][0]
    assert row == (f"PySBD & {make_numbers.fmt_int(len(supported))} & "
                   f"{mt.fmt_f1(macros['clean'])} & "
                   f"{mt.fmt_f1(macros['corrupted'])} &  \\\\")

    # UDPipe's models were trained on the eval treebanks (contamination
    # field) -> dagger; PySBD is rule-based -> no dagger
    udp_row = [ln for ln in tex.splitlines() if ln.startswith("UDPipe 1 &")][0]
    assert udp_row.rstrip("\\ ").endswith("$\\dagger$")
    assert "$\\dagger$" not in row

    # reference systems in italics, with their macro over all their languages
    stu_macros = {}
    for variant in ("clean", "corrupted"):
        per_lang = []
        for lang in LANGS:
            vals = [json.loads(
                (tree / "cells" / STU / lang / f"{ds}__{variant}.json")
                .read_text("utf-8"))["f1"] for ds in DATASETS]
            per_lang.append(sum(vals) / len(vals))
        stu_macros[variant] = sum(per_lang) / len(per_lang)
    ref_row = [ln for ln in tex.splitlines()
               if ln.startswith("\\emph{Student A}")][0]
    assert ref_row == (f"\\emph{{Student A}} & "
                       f"{make_numbers.fmt_int(len(LANGS))} & "
                       f"{mt.fmt_f1(stu_macros['clean'])} & "
                       f"{mt.fmt_f1(stu_macros['corrupted'])} &  \\\\")


def test_perlang_no_space_block(tmp_path):
    doc = build_doc()
    out = tmp_path / "tables"
    generate_tables(doc, tmp_path, out)
    tex = (out / "perlang.tex").read_text(encoding="utf-8")
    assert tex.startswith("%") and "longtable" in tex
    block = tex.index("Languages without spaces")
    spaced = [ln for ln in tex[:block].splitlines()
              if ln.startswith("en &") or ln.startswith("de &")]
    nospace = [ln for ln in tex[block:].splitlines()
               if ln.startswith("zh &") or ln.startswith("ja &")]
    # every language/dataset row is present exactly once, the no-space
    # languages only in the separate block
    assert len(spaced) == 2 * len(DATASETS)
    assert len(nospace) == 2 * len(DATASETS)
    assert "zh &" not in tex[:block]
    assert "ja &" not in tex[:block]
    assert "en &" not in tex[block:]
    # both variants per row: 4 F1 columns
    assert "en & ud &" in tex and "ru & ersatz &" in tex


def test_ablations_from_compare_files(tmp_path):
    doc = build_doc()
    tree = materialize(doc, tmp_path / "syn")
    out = tmp_path / "tables"
    generate_tables(doc, tmp_path, out)
    tex = (out / "ablations.tex").read_text(encoding="utf-8")
    cmp_doc = json.loads(
        (tree / "compare" / "student_a_clean_vs_student_a.json")
        .read_text("utf-8"))
    clean, noisy = cmp_doc["variants"]["clean"], cmp_doc["variants"]["corrupted"]
    ref = [ln for ln in tex.splitlines()
           if ln.startswith("\\emph{Student A (main)}")][0]
    assert mt.fmt_f1(clean["macro_b"]) in ref and \
        mt.fmt_f1(noisy["macro_b"]) in ref
    row = [ln for ln in tex.splitlines()
           if ln.startswith("clean-view targets only")][0]
    assert (f"{mt.fmt_f1(clean['macro_a'])} & {mt.fmt_f1(noisy['macro_a'])} & "
            f"{mt.fmt_diff(clean['point'])} & {mt.fmt_diff(noisy['point'])} \\\\"
            ) in row


# ------------------------------------------------------------- repro table
REPRO_RELEASED = {                    # (lang, corpus) -> released F1
    ("de", "ud"): 0.6267, ("de", "opus100"): 0.5334,
    ("de", "ersatz"): 0.6134, ("en", "ud"): 0.5666,
    ("en", "opus100"): 0.6893,
}


def write_repro_compare(compare_dir: Path, name: str, *,
                        ours: dict, macro_ours: float,
                        released: dict, macro_released: float,
                        macro_delta: float, model: str = "sat-3l") -> Path:
    """A compare file in the shape of compare_released.py's output (the
    two referee files under results/sateval/compare/): the subset the
    repro table reads -- per-cell ours/released/delta (a cell's delta is
    ours minus released, as compare_released.py records it) and the
    macros of the corrupted variant."""
    cells = []
    for (lang, corpus), ours_f1 in ours.items():
        released_f1 = released[(lang, corpus)]
        cells.append({
            "lang": lang, "dataset": f"{corpus}-corrupted-asr",
            "released_key": f"{corpus}-corrupted-asr",
            "ours": ours_f1, "released": released_f1,
            "delta": ours_f1 - released_f1,
        })
    doc = {
        "datasets": list(DATASETS), "our_metric": "f1",
        "released_metric": "u", "units": "F1 values are fractions on the "
        "0-1 scale", "within_points": 0.005,
        "models": {model: {
            "released_stem": model,
            "variants": {"corrupted": {
                "our_cells": len(cells), "n_cells": len(cells),
                "macro_ours": macro_ours, "macro_released": macro_released,
                "macro_delta": macro_delta, "cells": cells,
            }},
        }},
    }
    p = compare_dir / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    return p


def repro_config(mosesne: str, sacrene: str) -> dict:
    """A config whose only table is repro, with inputs.kind 'results' and
    results roots that do not exist: the repro table never reads the
    shared input tree, whatever inputs.kind is."""
    return {
        "threads": {"one": 1, "all_cores": 4},
        "datasets": list(DATASETS),
        "inputs": {"kind": "results",
                   "results": {"cells_root": "results/final/test",
                               "compare_dir": "results/final/compare",
                               "timing_dir": "results/speed2/timing"}},
        "tables": {"repro": {"mosesne": mosesne, "sacrene": sacrene,
                              "model": "sat-3l"}},
    }


def test_repro_table_from_two_compare_files(tmp_path):
    """The repro table builds from two tiny compare files in the
    compare_released.py shape -- although inputs.kind is 'results' and
    those roots do not exist, because it always reads committed files --
    with one row per cell sorted by language then ud, opus100, ersatz,
    one known cell's formatted values, the macro row and no SYNTHETIC
    marker."""
    compare_dir = tmp_path / "results" / "sateval" / "compare"
    moses_ours = {("de", "ud"): 0.6438, ("de", "opus100"): 0.5318,
                  ("de", "ersatz"): 0.6139, ("en", "ud"): 0.5780,
                  ("en", "opus100"): 0.6922}
    sacre_ours = {("de", "ud"): 0.6438, ("de", "opus100"): 0.5312,
                  ("de", "ersatz"): 0.6139, ("en", "ud"): 0.5780,
                  ("en", "opus100"): 0.6917}
    write_repro_compare(compare_dir, "referee_mosesne.json",
                        ours=moses_ours, macro_ours=0.6220,
                        released=REPRO_RELEASED, macro_released=0.6040,
                        macro_delta=0.0180)
    write_repro_compare(compare_dir, "referee_sacrene.json",
                        ours=sacre_ours, macro_ours=0.6118,
                        released=REPRO_RELEASED, macro_released=0.6040,
                        macro_delta=0.0078)
    out = tmp_path / "tables"
    entries = mt.generate_tables(
        repro_config("results/sateval/compare/referee_mosesne.json",
                     "results/sateval/compare/referee_sacrene.json"),
        tmp_path, out)
    assert [e["table"] for e in entries] == ["repro"]
    assert entries[0]["path"] == "paper/tables/repro.tex"
    assert entries[0]["synthetic"] is False
    tex = (out / "repro.tex").read_text(encoding="utf-8")
    # never synthetic; the header says it always reads committed files
    assert "SYNTHETIC" not in tex
    assert "GENERATED FILE -- DO NOT EDIT BY HAND." in tex
    assert "does not depend on inputs.kind" in tex
    assert "always reads the two committed compare files" in tex
    for name in ("referee_mosesne.json", "referee_sacrene.json"):
        assert f"results/sateval/compare/{name}  sha256=" in tex
    # a single-column float, not a table*
    assert "\\begin{table}[t]" in tex
    assert "\\begin{table*}" not in tex
    assert "\\label{tab:repro}" in tex
    # one row per cell (5 cells), sorted by language then ud, opus100,
    # ersatz -- NOT the alphabetical ersatz, opus100, ud
    rows = [ln for ln in tex.splitlines()
            if re.match(r"^[a-z]+ & (UD|OPUS-100|Ersatz) & ", ln)]
    assert len(rows) == 5
    assert [tuple(r.split(" & ")[:2]) for r in rows] == [
        ("de", "UD"), ("de", "OPUS-100"), ("de", "Ersatz"),
        ("en", "UD"), ("en", "OPUS-100")]
    # one known cell, formatted by fmt_f1 / fmt_diff, never inline
    key = ("en", "opus100")
    assert rows[-1] == (
        f"en & OPUS-100 & {mt.fmt_f1(REPRO_RELEASED[key])} & "
        f"{mt.fmt_f1(moses_ours[key])} & {mt.fmt_f1(sacre_ours[key])} & "
        f"{mt.fmt_diff(sacre_ours[key] - REPRO_RELEASED[key])} \\\\")
    # the macro row: released, Perl Moses, sacremoses and the sacremoses
    # minus released difference, copied from the two files (the label
    # spans the Lang and Corpus columns to keep the table one column wide)
    macro = [ln for ln in tex.splitlines()
             if ln.startswith("\\multicolumn{2}{l}{Macro}")][0]
    assert macro == (f"\\multicolumn{{2}}{{l}}{{Macro}} & "
                     f"{mt.fmt_f1(0.6040)} & "
                     f"{mt.fmt_f1(0.6220)} & {mt.fmt_f1(0.6118)} & "
                     f"{mt.fmt_diff(0.0078)} \\\\")
    # the caption: sat-3l at threshold 0.025, corrupted variants, the
    # paper uses the sacremoses build
    assert "sat-3l model at threshold 0.025" in tex
    assert "corrupted variants" in tex
    assert "with sacremoses, which the paper uses" in tex


def test_repro_released_mismatch_raises(tmp_path):
    """The released F1 of every cell must be identical in the two compare
    files; a mismatch is an error naming the cell and both files."""
    compare_dir = tmp_path / "results" / "sateval" / "compare"
    cell = {("de", "ud"): 0.6438}
    write_repro_compare(compare_dir, "referee_mosesne.json", ours=cell,
                        macro_ours=0.6220,
                        released={("de", "ud"): 0.6267},
                        macro_released=0.6267, macro_delta=0.0180)
    write_repro_compare(compare_dir, "referee_sacrene.json", ours=cell,
                        macro_ours=0.6118,
                        released={("de", "ud"): 0.6268},   # differs
                        macro_released=0.6267, macro_delta=0.0078)
    with pytest.raises(
            ValueError,
            match=r"cell de/ud.*released F1 differs between "
                   r"results/sateval/compare/referee_mosesne.json"):
        mt.generate_tables(
            repro_config("results/sateval/compare/referee_mosesne.json",
                         "results/sateval/compare/referee_sacrene.json"),
            tmp_path, tmp_path / "out")


# ------------------------------------------------------------------- figures
def test_pareto_front_and_vertices():
    # both coordinates are maximised: faster AND more accurate is better
    points = [(100, 90), (300, 85), (150, 80), (300, 70), (50, 95),
              (200, 85), (400, 60)]
    front = make_figures.pareto_front(points)
    # (150, 80) is beaten by (300, 85); (300, 70) by (300, 85); (200, 85)
    # by (300, 85) (faster, equal F1)
    assert front == [(50, 95), (100, 90), (300, 85), (400, 60)]
    assert make_figures.front_vertices(front) == [
        [50, 95], [50, 90], [100, 90], [100, 85], [300, 85], [300, 60],
        [400, 60]]
    # a point that is faster and more accurate than all others is the
    # whole front
    assert make_figures.pareto_front([(10, 99), (1, 50), (5, 98)]) == [(10, 99)]
    # a slower, more accurate point and a faster, less accurate one both
    # stay (neither beats the other)
    assert make_figures.pareto_front([(1, 99), (10, 50)]) == [(1, 99), (10, 50)]
    # a front built from the figure's own SaT frontier never contains a
    # point that another point beats on both axes
    import itertools
    pts = [(286, 94.97), (733, 90.62), (2210, 94.97), (2380, 94.95),
           (2870, 90.29), (800, 96.5)]
    fr = make_figures.pareto_front(pts)
    for p, q in itertools.product(fr, pts):
        assert not (q[0] >= p[0] and q[1] >= p[1] and q != p)


def test_figure_sidecar_and_deterministic_pdf(tmp_path):
    doc = build_doc()
    tree = materialize(doc, tmp_path / "syn")
    out1, out2 = tmp_path / "f1", tmp_path / "f2"
    entries1 = make_figures.generate_figure(doc["config"], tmp_path, out1)
    make_figures.generate_figure(doc["config"], tmp_path, out2)
    pdf1 = (out1 / "speed_accuracy.pdf").read_bytes()
    pdf2 = (out2 / "speed_accuracy.pdf").read_bytes()
    assert pdf1 == pdf2, "the PDF is not byte-deterministic"
    side1 = json.loads((out1 / "speed_accuracy.json").read_text("utf-8"))
    side2 = json.loads((out2 / "speed_accuracy.json").read_text("utf-8"))
    assert side1 == side2
    assert side1["synthetic"] is True
    assert side1["x_axis"]["threads"] == 1
    assert entries1[0]["path"] == "paper/figures/speed_accuracy.pdf"
    assert entries1[0]["sidecar"] == "paper/figures/speed_accuracy.json"

    # every point's x is the timing JSON's chars_per_s at the chosen threads
    by_label = {p["label"]: p for p in side1["points"]}
    stu = by_label["Student A"]
    stu_t = json.loads((tree / "timing" / f"{STU_TIMING}__t1.json")
                       .read_text("utf-8"))
    assert stu["chars_per_s"] == stu_t["chars_per_s_median"]
    # the students' macro covers all languages, a tool's only its supported
    assert stu["n_langs"] == len(LANGS)
    assert by_label["PySBD"]["n_langs"] == 3
    assert by_label["UDPipe 1"]["n_langs"] == 5
    # the Pareto front of the SaT frontier, recomputed from the sidecar's
    # own points, equals the recorded front (a staircase)
    frontier = [p for p in side1["points"]
                if p["group"] == "sat_frontier"]
    for key in ("clean", "noisy"):
        fkey = f"f1_{key}"
        front = make_figures.pareto_front(
            [(p["chars_per_s"], p[fkey]) for p in frontier])
        assert make_figures.front_vertices(front) == side1["pareto_front"][key]
    # students are not on the SaT frontier but are plotted
    assert stu["f1_clean"] > 50 and stu["f1_noisy"] > 50


def test_figure_pdf_is_acl_columnwidth(tmp_path):
    """The PDF page is exactly the ACL \\columnwidth wide (219.08 pt) and
    at most 3.6 in tall."""
    doc = build_doc()
    out = tmp_path / "fig"
    make_figures.generate_figure(doc["config"], tmp_path, out)
    pdf = (out / "speed_accuracy.pdf").read_bytes()
    m = re.search(rb"/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)\s*\]", pdf)
    assert m, "the PDF carries no MediaBox"
    assert float(m.group(1)) == pytest.approx(219.08)
    assert float(m.group(2)) <= 3.6 * 72.0
    side = json.loads((out / "speed_accuracy.json").read_text("utf-8"))
    assert side["figure_size_pt"][0] == pytest.approx(219.08)
    assert side["figure_size_pt"][1] == pytest.approx(float(m.group(2)))


@pytest.mark.parametrize("mode", ["small-config", "real-config"])
def test_figure_layout_no_overlapping_text(tmp_path, mode):
    """No text bounding box overlaps another: panel titles, tick labels,
    axis labels, the legend and the SYNTHETIC watermark are all pairwise
    disjoint (get_window_extent), the lower panel's title is clear of the
    upper panel's x-axis, the legend sits outside the data, and the
    watermark is fully inside the axes area of EACH panel without covering
    a point.  Checked on the small test config and on the committed
    paper/generated.json (the figure the paper actually ships)."""
    if mode == "real-config":
        doc = mt.load_config(REPO / "paper" / "generated.json")
        root = REPO
    else:
        doc = build_doc()
        root = tmp_path
    fig, sidecar, synthetic = make_figures.build_figure(doc["config"], root)
    assert synthetic is True
    try:
        assert fig.get_size_inches()[0] == pytest.approx(219.08 / 72.0)
        assert fig.get_size_inches()[1] <= 3.6
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        panels = fig.axes
        assert len(panels) == 2
        texts = []                     # (name, bbox) of every text element
        for i, (ax, key) in enumerate(zip(panels, ("f1_clean", "f1_noisy"))):
            texts.append((f"panel {i} title",
                          ax.title.get_window_extent(renderer)))
            if ax.get_xlabel():
                texts.append((f"panel {i} xlabel",
                              ax.xaxis.label.get_window_extent(renderer)))
            if ax.get_ylabel():
                texts.append((f"panel {i} ylabel",
                              ax.yaxis.label.get_window_extent(renderer)))
            # only the tick labels actually drawn (inside the view limits)
            for axis, lo, hi in ((ax.xaxis, *ax.get_xlim()),
                                 (ax.yaxis, *ax.get_ylim())):
                for loc, lab in zip(axis.get_ticklocs(),
                                    axis.get_ticklabels()):
                    if lab.get_text() and lo <= loc <= hi:
                        texts.append((f"panel {i} tick {lab.get_text()}",
                                      lab.get_window_extent(renderer)))
            # the SYNTHETIC watermark: one per panel, fully inside that
            # panel's axes area, covering no plotted point
            wms = [t for t in ax.texts
                   if t.get_text() == make_figures.WATERMARK_TEXT]
            assert len(wms) == 1
            wb = wms[0].get_window_extent(renderer)
            texts.append((f"panel {i} watermark", wb))
            ab = ax.get_window_extent(renderer)
            assert ab.x0 <= wb.x0 and ab.y0 <= wb.y0, \
                f"panel {i}: the watermark sticks out of the axes"
            assert wb.x1 <= ab.x1 and wb.y1 <= ab.y1, \
                f"panel {i}: the watermark sticks out of the axes"
            for p in sidecar["points"]:
                if p[key] is None:
                    continue
                px, py = ax.transData.transform((p["chars_per_s"], p[key]))
                assert not (wb.x0 <= px <= wb.x1 and wb.y0 <= py <= wb.y1), \
                    f"panel {i}: the watermark covers {p['label']}"
        # one legend, outside both panels' data areas
        assert len(fig.legends) == 1
        lb = fig.legends[0].get_window_extent(renderer)
        texts.append(("legend", lb))
        for i, ax in enumerate(panels):
            ab = ax.get_window_extent(renderer)
            assert lb.y1 <= ab.y0, f"the legend overlaps panel {i}"
            for p in sidecar["points"]:
                for key in ("f1_clean", "f1_noisy"):
                    if p[key] is None:
                        continue
                    px, py = ax.transData.transform(
                        (p["chars_per_s"], p[key]))
                    assert not (lb.x0 <= px <= lb.x1 and lb.y0 <= py <= lb.y1), \
                        f"the legend covers {p['label']}"
        # the lower panel's title is clear of the upper panel's x-axis
        upper = panels[0].get_window_extent(renderer)
        lower_title = panels[1].title.get_window_extent(renderer)
        assert lower_title.y1 <= upper.y0
        # and no two text bounding boxes overlap each other
        for (na, ba), (nb, bb) in itertools.combinations(texts, 2):
            assert not (ba.x0 < bb.x1 and bb.x0 < ba.x1
                        and ba.y0 < bb.y1 and bb.y0 < ba.y1), \
                f"{na} overlaps {nb}"
    finally:
        plt.close(fig)


# ------------------------------------------------------------------ checker
def commit_generated(doc: dict, root: Path) -> Path:
    """Generate every table and figure into root/paper (the committed
    location) and write the manifest -- what make_tables.py/make_figures.py
    main() do to the real repo."""
    paper = root / "paper"
    entries = mt.generate_tables(doc["config"], root, paper / "tables")
    doc.setdefault("outputs", {})["tables"] = entries
    if doc["config"].get("figures"):
        fig_entries = make_figures.generate_figure(doc["config"], root,
                                                   paper / "figures")
        doc["outputs"]["figures"] = fig_entries
    write_doc(doc, paper / "generated.json")
    return paper


def test_checker_passes_on_synthetic_repo(tmp_path):
    doc = build_doc()
    paper = commit_generated(doc, tmp_path)
    failures, ok = check_numbers.check_generated(paper, tmp_path)
    assert failures == []
    assert any("match the manifest" in line for line in ok)


def test_checker_fails_when_nothing_to_check_is_silent(tmp_path):
    paper = tmp_path / "paper"
    paper.mkdir()
    failures, ok = check_numbers.check_generated(paper, tmp_path)
    assert failures == [] and ok == []


def test_checker_fails_on_changed_seed(tmp_path):
    doc = build_doc()
    paper = commit_generated(doc, tmp_path)
    # a different seed changes the synthetic inputs -> the committed tables
    # no longer regenerate
    doc["config"]["inputs"]["synthetic"]["seed"] += 1
    write_doc(doc, paper / "generated.json")
    failures, _ = check_numbers.check_generated(paper, tmp_path)
    assert any("does not match a fresh regeneration" in f for f in failures)


def test_checker_fails_on_hand_edited_table(tmp_path):
    doc = build_doc()
    paper = commit_generated(doc, tmp_path)
    table = paper / "tables" / "main.tex"
    table.write_text(table.read_text(encoding="utf-8").replace(
        "Student A", "Student A (edited)"), encoding="utf-8")
    failures, _ = check_numbers.check_generated(paper, tmp_path)
    assert any("main.tex" in f and "does not match a fresh regeneration" in f
               for f in failures)


def test_checker_fails_on_unnamed_generated_file(tmp_path):
    doc = build_doc()
    paper = commit_generated(doc, tmp_path)
    (paper / "tables" / "hand.tex").write_text(
        "\\begin{table}99.99\\end{table}\n", encoding="utf-8")
    failures, _ = check_numbers.check_generated(paper, tmp_path)
    assert any("hand.tex" in f and "not produced by the config" in f
               for f in failures)


def test_checker_fails_on_files_without_manifest(tmp_path):
    doc = build_doc()
    paper = commit_generated(doc, tmp_path)
    (paper / "generated.json").unlink()
    failures, _ = check_numbers.check_generated(paper, tmp_path)
    assert any("generated.json is missing" in f for f in failures)


def test_checker_fails_on_stale_manifest_sha(tmp_path):
    doc = build_doc()
    paper = commit_generated(doc, tmp_path)
    doc["outputs"]["tables"][0]["sha256"] = "0" * 64
    write_doc(doc, paper / "generated.json")
    failures, _ = check_numbers.check_generated(paper, tmp_path)
    assert any("sha256 recorded in paper/generated.json" in f
               for f in failures)


# ------------------------------------------------ real-results-mode checker
def write_cell(cells: Path, system_id: str, lang: str, dataset: str,
              variant: str, f1: float, *, contamination: str | None = None):
    p = cells / system_id / lang / f"{dataset}__{variant}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    doc = {"system": system_id, "system_id": system_id, "lang": lang,
           "dataset": dataset, "variant": variant, "f1": f1,
           "precision": f1, "recall": f1, "n_sentences": 10, "n_chars": 1000,
           "blocks": [{"block": 0, "first_sentence": 0, "n_sentences": 10,
                       "tp": 8, "fp": 1, "fn": 1}]}
    if contamination is not None:
        doc["contamination"] = contamination
    p.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")


def write_coverage(cells: Path, system_id: str, supported: list[str],
                   benchmark: list[str]):
    p = cells / f"{system_id.replace(':', '_')}.coverage.json"
    p.write_text(json.dumps({
        "system_id": system_id, "spec": system_id, "benchmark_langs": benchmark,
        "supported": supported,
        "not_supported": [l for l in benchmark if l not in supported],
    }, indent=1) + "\n", encoding="utf-8")


def write_compare(compare_dir: Path, name: str, a: str, b: str,
                  langs: list[str], verdicts=("NON-INFERIOR",
                                               "NOT NON-INFERIOR"),
                  *, partial: bool = False,
                  variants_compared=("clean", "corrupted")):
    """A compare JSON in the shape scripts/final_eval/compare.py writes
    (test_compare_py_output_feeds_make_tables runs compare.py itself and
    pins that shape against the synthetic writer).  partial drops the last
    requested language from the compared grid, as compare.py does with
    --allow-partial; variants_compared limits the variants, in which case
    no overall claim is written (claim: null)."""
    compared = langs[:-1] if partial else list(langs)
    variants = {}
    for variant, verdict in zip(variants_compared, verdicts):
        margin = -0.5 if variant == "clean" else -1.0
        point = -0.001 if verdict == "NON-INFERIOR" else -0.05
        variants[variant] = {
            "macro_a": 0.940, "macro_b": 0.941, "point": point,
            "ci_low": point - 0.002, "ci_high": point + 0.002,
            "n_resamples": 10000,
            "seed": ("clean", "corrupted").index(variant),
            "cells": [[l, d, variant] for l in compared for d in DATASETS],
            "compared_grid": [[l, d] for l in compared for d in DATASETS],
            "missing_cells": {"present_only_for_a": [],
                              "present_only_for_b": []},
            "margin_points": margin, "verdict": verdict,
            "per_language": {},
        }
    claim = None
    if {"clean", "corrupted"} <= set(variants):
        claim = ("NON-INFERIOR" if all(v["verdict"] == "NON-INFERIOR"
                                       for v in variants.values())
                 else "NOT SHOWN")
    doc = {"a": a, "b": b, "split": "test", "n_resamples": 10000, "seed": 0,
           "margins": {"clean": -0.5, "corrupted": -1.0},
           "results_root": "results/final/test", "langs": langs,
           "langs_source": "explicit --langs list", "datasets": DATASETS,
           "allow_partial": partial,
           "compared_langs": sorted(compared),
           "n_compared_langs": len(compared),
           "partial": partial,
           "provenance": {a: {"git_commits": ["test"], "threshold": 0.25},
                          b: {"git_commits": ["test"], "threshold": 0.25}},
           "variants": variants, "seconds": 1.0, "claim": claim}
    p = compare_dir / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    return doc


def write_timing(timing_dir: Path, timing_id: str, threads: int,
                 chars_per_s: float, *, latency: bool = False):
    doc = {"id": f"{timing_id}__t{threads}", "threads": threads,
           "chars_per_s_median": chars_per_s,
           "per_script_chars_per_s": {"Latin": chars_per_s,
                                      "Cyrillic": chars_per_s * 0.9,
                                      "Devanagari": chars_per_s * 0.85,
                                      "Hangul": chars_per_s * 0.8,
                                      "CJK": chars_per_s * 0.75},
           "latency_ms": ({"prefix100": 5.0, "prefix1000": 20.0}
                          if latency else None),
           "peak_rss_kb": 1024 * 1024,
           "model_info": {"onnx_size_mb": 100.0, "load_s": 1.5}}
    p = timing_dir / f"{timing_id}__t{threads}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")


@pytest.fixture
def results_repo(tmp_path):
    """A minimal repo in real-results mode: hand-built cell, coverage,
    compare and timing JSONs under the real result layout."""
    for lang in LANGS:
        for ds in DATASETS:
            for variant in ("clean", "corrupted"):
                f1 = 0.94 if variant == "clean" else 0.71
                write_cell(tmp_path / "results/final/test", SAT, lang, ds,
                           variant, f1 + 0.001 * len(lang))
                write_cell(tmp_path / "results/final/test", STU, lang, ds,
                           variant, f1 - 0.002)
                # the figure's extra SaT frontier configurations also have
                # cells (every frontier configuration is evaluated)
                for stride, f1_off in ((64, -0.02), (512, 0.0005)):
                    write_cell(tmp_path / "results/final/test",
                               f"fastsat:sat-3l-sm:s{stride}:fp32",
                               lang, ds, variant, f1 + f1_off)
                if lang in ("en", "de", "ru"):
                    for tool, contam in (
                            ("tool:udpipe:tokenize:udpipe-1.2.0",
                             "UD 2.5 model trained solely on the evalset "
                             "treebank's train split: UD-trained model, "
                             "test treebank overlap"),
                            ("tool:pysbd:default:pysbd-0.3.4", "none")):
                        write_cell(tmp_path / "results/final/test", tool,
                                   lang, ds, variant, f1 - 0.05,
                                   contamination=contam)
    # one missing student cell: shown as -- and skipped by the macro
    (tmp_path / "results/final/test" / STU / "ru" / "ud__clean.json").unlink()
    write_coverage(tmp_path / "results/final/test",
                   "tool:udpipe:tokenize:udpipe-1.2.0", ["en", "de", "ru"],
                   LANGS)
    write_coverage(tmp_path / "results/final/test",
                   "tool:pysbd:default:pysbd-0.3.4", ["en", "de", "ru"],
                   LANGS)
    write_compare(tmp_path / "results/final/compare", "student_a_vs_sat_a.json",
                  STU, SAT, LANGS)
    write_compare(tmp_path / "results/final/compare",
                  "student_a_clean_vs_student_a.json",
                  "student:syn/student_a_clean", STU, LANGS,
                  verdicts=("NON-INFERIOR", "NOT NON-INFERIOR"))
    for t in (1, 4):
        write_timing(tmp_path / "results/speed2/timing", SAT_TIMING, t,
                     2200 * t / 2)
        write_timing(tmp_path / "results/speed2/timing", STU_TIMING, t,
                     24800 * t / 2)
        write_timing(tmp_path / "results/speed2/timing",
                     "fastsat__sat-3l-sm__s64b32fp32", t, 570 * t / 2)
        write_timing(tmp_path / "results/speed2/timing",
                     "wtpsplit__sat-3l-sm__s64b32", t, 570 * t / 4)
        write_timing(tmp_path / "results/speed2/timing",
                     "tool__pysbd__default", t, 9000 * t / 2)
        write_timing(tmp_path / "results/speed2/timing",
                     "tool__udpipe__tokenize", t, 3200 * t / 2)
    # the figure reads throughput at 1 thread only for the extra frontier row
    write_timing(tmp_path / "results/speed2/timing",
                 "fastsat__sat-3l-sm__s512b32fp32", 1, 2700)
    write_timing(tmp_path / "results/speed2/timing",
                 f"{SAT_TIMING}__latency", 1, 0.0, latency=True)
    write_timing(tmp_path / "results/speed2/timing",
                 f"{STU_TIMING}__latency", 1, 0.0, latency=True)
    doc = build_doc(kind="results")
    return doc, tmp_path


def test_results_mode_tables_and_names(tmp_path, results_repo):
    doc, root = results_repo
    out = root / "tables"
    entries = mt.generate_tables(doc["config"], root, out)
    assert [e["synthetic"] for e in entries] == [False] * 5
    main_tex = (out / "main.tex").read_text(encoding="utf-8")
    # no SYNTHETIC marker; the inputs are named by their real repo paths
    assert "SYNTHETIC" not in main_tex
    assert "results/final/compare/student_a_vs_sat_a.json  sha256=" in main_tex
    assert "results/speed2/timing/fastsat__sat-3l-sm__s256b32fp32__t1.json" \
        "  sha256=" in main_tex
    # the speed-up is the timing ratio: 24800/2200
    assert mt.fmt_speedup(24800 / 2200) in main_tex
    # perlang: the missing student cell renders as --
    perlang = (out / "perlang.tex").read_text(encoding="utf-8")
    assert "ru & ud & " in perlang
    ru_row = [ln for ln in perlang.splitlines() if ln.startswith("ru & ud")][0]
    assert " & -- & " in ru_row
    # baselines: the tool's macro covers exactly its 3 supported languages
    base = (out / "baselines.tex").read_text(encoding="utf-8")
    udp = [ln for ln in base.splitlines() if ln.startswith("UDPipe 1 &")][0]
    assert udp.rstrip("\\ ").endswith("$\\dagger$")


def test_checker_fails_on_changed_result_file(tmp_path, results_repo):
    doc, root = results_repo
    paper = commit_generated(doc, root)
    failures, _ = check_numbers.check_generated(paper, root)
    assert failures == []
    # mutate one committed result file -> the tables no longer regenerate
    cell = root / "results/final/test" / SAT / "en" / "ud__clean.json"
    doc_cell = json.loads(cell.read_text("utf-8"))
    doc_cell["f1"] = 0.999
    cell.write_text(json.dumps(doc_cell, indent=1) + "\n", encoding="utf-8")
    failures, _ = check_numbers.check_generated(paper, root)
    assert any("does not match a fresh regeneration" in f for f in failures)
    # the tables that read that cell are the ones that fail to regenerate
    assert any("perlang.tex" in f for f in failures)
    assert any("baselines.tex" in f for f in failures)


def test_checker_fails_on_missing_result_file(tmp_path, results_repo):
    doc, root = results_repo
    paper = commit_generated(doc, root)
    (root / "results/speed2/timing" / f"{STU_TIMING}__t4.json").unlink()
    failures, _ = check_numbers.check_generated(paper, root)
    assert any("regenerating the tables/figures" in f or
               "does not match" in f for f in failures)


# ------------------------------------------------------------- error paths
def test_validate_config_and_builders_reject_malformed(tmp_path):
    doc = build_doc()
    config = doc["config"]
    config["inputs"]["kind"] = "bogus"
    with pytest.raises(ValueError, match="inputs.kind"):
        mt.validate_config(config)
    doc = build_doc()
    doc["config"]["tables"]["main"]["points"]["A"].pop("compare")
    with pytest.raises(ValueError, match="misses required key 'compare'"):
        mt.generate_tables(doc["config"], tmp_path, tmp_path / "out")
    doc = build_doc()
    doc["config"]["tables"]["nope"] = {}
    with pytest.raises(ValueError, match="unknown table name"):
        mt.validate_config(doc["config"])


def test_verdict_must_be_known():
    with pytest.raises(ValueError, match="unknown non-inferiority verdict"):
        mt.fmt_verdict("MAYBE")
    assert mt.fmt_verdict("NON-INFERIOR") == "yes"
    assert mt.fmt_verdict("NOT NON-INFERIOR") == "no"


def test_claim_must_be_known():
    # the Overall cell is a 1:1 mapping of the compare JSON's claim field
    with pytest.raises(ValueError, match="unknown overall claim"):
        mt.fmt_claim("MAYBE")
    with pytest.raises(ValueError, match="unknown overall claim"):
        mt.fmt_claim(None)
    assert mt.fmt_claim("NON-INFERIOR") == "yes"
    assert mt.fmt_claim("NOT SHOWN") == "no"


# ------------------------------------------------------------- real repo
def test_real_repo_placeholders_regenerate():
    """The committed placeholder tables, figure and sidecar must match a
    fresh regeneration from the committed paper/generated.json."""
    failures, ok = check_numbers.check_generated(REPO / "paper", REPO)
    assert failures == []
    assert any("match the manifest" in line for line in ok)


def test_real_repo_manifest_names_every_generated_file():
    doc = mt.load_config(REPO / "paper" / "generated.json")
    named = set()
    for entry in mt.manifest_entries(doc):
        named.add(entry["path"])
        if entry.get("sidecar"):
            named.add(entry["sidecar"])
    committed = {p.relative_to(REPO).as_posix()
                 for d in ("tables", "figures")
                 for p in (REPO / "paper" / d).iterdir()
                 if p.is_file() and p.name != "README.md"}
    assert committed == named
    # every generated output is a synthetic placeholder except the repro
    # table, which always reads the two committed compare files
    for entry in mt.manifest_entries(doc):
        assert entry["synthetic"] == (entry.get("table") != "repro")


def test_real_repo_repro_table_matches_generator(tmp_path):
    """The committed config entry points at the two committed referee
    compare files, and the committed paper/tables/repro.tex is exactly
    what the generator produces from them: 28 cell rows and the macro row
    of the two builds against the released results."""
    doc = mt.load_config(REPO / "paper" / "generated.json")
    cfg = doc["config"]["tables"]["repro"]
    assert cfg == {
        "mosesne": "results/sateval/compare/referee_sat3l_mosesne.json",
        "sacrene": "results/sateval/compare/referee_sat3l_sacrene.json",
        "model": "sat-3l"}
    for key in ("mosesne", "sacrene"):
        assert (REPO / cfg[key]).is_file()
    entries = mt.generate_tables(doc["config"], REPO, tmp_path / "tables")
    repro = [e for e in entries if e["table"] == "repro"][0]
    assert repro["synthetic"] is False
    regen = (tmp_path / "tables" / "repro.tex").read_text(encoding="utf-8")
    committed = (REPO / "paper" / "tables" / "repro.tex").read_text(
        encoding="utf-8")
    assert regen == committed
    # 28 cell rows, sorted by language then ud, opus100, ersatz
    rows = [ln for ln in committed.splitlines()
            if re.match(r"^[a-z]+ & (UD|OPUS-100|Ersatz) & ", ln)]
    assert len(rows) == 28
    assert [tuple(r.split(" & ")[:2]) for r in rows][:6] == [
        ("de", "UD"), ("de", "OPUS-100"), ("de", "Ersatz"),
        ("en", "UD"), ("en", "OPUS-100"), ("en", "Ersatz")]
    # the macro row pins the two builds against the released results
    mos = json.loads((REPO / cfg["mosesne"]).read_text("utf-8"))
    sac = json.loads((REPO / cfg["sacrene"]).read_text("utf-8"))
    mcor = mos["models"]["sat-3l"]["variants"]["corrupted"]
    scor = sac["models"]["sat-3l"]["variants"]["corrupted"]
    assert len(scor["cells"]) == 28
    macro = [ln for ln in committed.splitlines()
             if ln.startswith("\\multicolumn{2}{l}{Macro}")][0]
    assert macro == (
        f"\\multicolumn{{2}}{{l}}{{Macro}} & "
        f"{mt.fmt_f1(scor['macro_released'])} & "
        f"{mt.fmt_f1(mcor['macro_ours'])} & "
        f"{mt.fmt_f1(scor['macro_ours'])} & "
        f"{mt.fmt_diff(scor['macro_delta'])} \\\\")
