"""Tests for scripts/sateval/compare_released.py (gate G0a comparison).

Synthetic released + results files under tmp_path; the script's main() is
called directly with --released-dir pointing at the synthetic released
directory. Covers the model -> released-stem mapping (including the two
candidate files for sat-1l-sm), the corrupted-key matching, the per-variant
summary numbers, the no-released-cells note, and the --out JSON (including
the atomic-write failure path).
"""

import importlib.util
import json
import os
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO / "scripts" / "sateval" / "compare_released.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("compare_released", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cr = _load_script()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    return path


def cell(f1, done=True):
    return {"f1": f1, "done": done}


def run(tmp_path, capsys, results, released, *extra, out=None):
    """Write synthetic inputs, run main(), return (stdout, report-or-None)."""
    released_dir = tmp_path / "released"
    for stem, obj in released.items():
        write_json(released_dir / f"{stem}.json", obj)
    results_path = write_json(tmp_path / "results.json", results)
    argv = ["--results", str(results_path), "--released-dir", str(released_dir)]
    if out is not None:
        argv += ["--out", str(out)]
    cr.main(argv + list(extra))
    out_text = capsys.readouterr().out
    report = json.loads(Path(out).read_text(encoding="utf-8")) if out else None
    return out_text, report


# ------------------------------------------------------------ stem mapping

def test_candidate_stems_documented_mapping():
    assert cr.candidate_stems("sat-1l-sm") == ["sat-sm-1l", "sat-1l-sm"]
    assert cr.candidate_stems("sat-3l-sm") == ["sat-sm-3l", "sat-3l-sm"]
    assert cr.candidate_stems("sat-12l-sm") == ["sat-sm-12l", "sat-12l-sm"]
    assert cr.candidate_stems("sat-1l") == ["sat-1l"]
    assert cr.candidate_stems("sat-12l") == ["sat-12l"]


def test_sm_model_maps_to_swapped_stem(tmp_path, capsys):
    out, _ = run(tmp_path, capsys,
                 {"sat-3l-sm|en|ud": cell(0.5005)},
                 {"sat-sm-3l": {"en": {"ud": {"u": 0.5}}}},
                 "--model", "sat-3l-sm")
    assert "sat-sm-3l.json" in out
    assert "+0.0005" in out  # compared against sat-sm-3l.json's u = 0.5
    assert "sat-3l-sm.json" not in out  # only candidate file is reported


def test_both_candidate_stems_reported_and_documented_one_used(tmp_path, capsys):
    # sat-1l-sm has two released files; the documented one (sat-sm-1l) is used
    out, report = run(
        tmp_path, capsys,
        {"sat-1l-sm|en|ud": cell(0.9001)},
        {"sat-sm-1l": {"en": {"ud": {"u": 0.90}}},
         "sat-1l-sm": {"en": {"ud": {"u": 0.10}}}},
        "--model", "sat-1l-sm", out=tmp_path / "out.json")
    assert "released file" in out and "sat-sm-1l.json" in out
    assert "also present: sat-1l-sm.json" in out
    assert "DIFFERS" in out  # the candidates differ; flagged with the max diff
    assert "+0.0001" in out  # the value comes from sat-sm-1l.json, not 0.10
    entry = report["models"]["sat-1l-sm"]
    assert entry["released_stem"] == "sat-sm-1l"
    assert entry["candidate_stems"] == ["sat-sm-1l", "sat-1l-sm"]
    assert entry["candidates_identical"] is False
    assert entry["candidate_max_abs_delta_u"] == pytest.approx(0.80)


def test_identical_candidates_reported(tmp_path, capsys):
    content = {"en": {"ud": {"u": 0.90}}}
    out, report = run(
        tmp_path, capsys,
        {"sat-1l-sm|en|ud": cell(0.9001)},
        {"sat-sm-1l": content, "sat-1l-sm": content},
        "--model", "sat-1l-sm", out=tmp_path / "out.json")
    assert "also present: sat-1l-sm.json (identical content)" in out
    entry = report["models"]["sat-1l-sm"]
    assert entry["candidates_identical"] is True
    assert "candidate_max_abs_delta_u" not in entry


def test_released_stem_override(tmp_path, capsys):
    out, report = run(
        tmp_path, capsys,
        {"sat-1l-sm|en|ud": cell(0.1002)},
        {"sat-1l-sm": {"en": {"ud": {"u": 0.10}}}},
        "--model", "sat-1l-sm", "--released-stem", "sat-1l-sm",
        out=tmp_path / "out.json")
    assert "sat-1l-sm.json" in out
    assert "+0.0002" in out
    assert report["models"]["sat-1l-sm"]["released_stem"] == "sat-1l-sm"
    assert report["released_stem_override"] == "sat-1l-sm"


def test_released_stem_needs_exactly_one_model(tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        run(tmp_path, capsys,
            {"sat-1l-sm|en|ud": cell(0.9), "sat-3l-sm|en|ud": cell(0.9)},
            {"sat-sm-1l": {"en": {"ud": {"u": 0.9}}}},
            "--model", "sat-1l-sm", "sat-3l-sm", "--released-stem", "sat-sm-1l")
    assert exc.value.code == 2


def test_missing_released_file_errors(tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        run(tmp_path, capsys,
            {"sat-9l-sm|en|ud": cell(0.5)},
            {"sat-sm-3l": {"en": {"ud": {"u": 0.5}}}},
            "--model", "sat-9l-sm")
    assert exc.value.code == 1
    assert "no released JSON for model 'sat-9l-sm'" in capsys.readouterr().out


def test_multiple_models_in_one_run(tmp_path, capsys):
    out, report = run(
        tmp_path, capsys,
        {"sat-1l-sm|en|ud": cell(0.9001), "sat-3l-sm|en|ud": cell(0.6002)},
        {"sat-sm-1l": {"en": {"ud": {"u": 0.90}}},
         "sat-sm-3l": {"en": {"ud": {"u": 0.60}}}},
        "--model", "sat-1l-sm", "sat-3l-sm", out=tmp_path / "out.json")
    assert "== sat-1l-sm ==" in out and "== sat-3l-sm ==" in out
    assert "+0.0001" in out and "+0.0002" in out
    assert sorted(report["models"]) == ["sat-1l-sm", "sat-3l-sm"]


# ---------------------------------------------------- corrupted-key matching

def test_released_corrupted_key_mapping():
    assert cr.released_corrupted_key("ud-corrupted-asr") == "ud-corrupted-asr"
    assert cr.released_corrupted_key("opus100-corrupted-asr") == "opus100-corrupted-asr"
    assert cr.released_corrupted_key("ersatz-corrupted-asr") == "ersatz-corrupted-asr"
    assert cr.released_corrupted_key("ud") is None
    # a corruption-variant suffix on our side maps to the same released key
    assert cr.released_corrupted_key("ud-corrupted-asr-mosesne") == "ud-corrupted-asr"


def test_variant_datasets_split():
    clean, corrupted = cr.variant_datasets(["ud", "opus100", "ersatz"])
    assert clean == ["ud", "opus100", "ersatz"]
    assert corrupted == ["ud-corrupted-asr", "opus100-corrupted-asr",
                         "ersatz-corrupted-asr"]
    clean, corrupted = cr.variant_datasets(["ud", "ted2020-corrupted-asr"])
    assert clean == ["ud"]
    assert corrupted == ["ud-corrupted-asr", "ted2020-corrupted-asr"]


def test_corrupted_cells_compared_against_released_keys(tmp_path, capsys):
    out, report = run(
        tmp_path, capsys,
        {"sat-1l|en|ud": cell(0.9002),
         "sat-1l|en|ud-corrupted-asr": cell(0.2998),
         "sat-1l|de|ud": cell(0.9501),
         "sat-1l|de|ud-corrupted-asr": cell(0.4004)},
        {"sat-1l": {"en": {"ud": {"u": 0.90}, "ud-corrupted-asr": {"u": 0.30}},
                    "de": {"ud": {"u": 0.95}, "ud-corrupted-asr": {"u": 0.40}}}},
        "--model", "sat-1l", out=tmp_path / "out.json")
    assert "key match: our 'ud-corrupted-asr' -> released 'ud-corrupted-asr'" in out
    assert "-0.0002" in out and "+0.0004" in out
    corrupted = report["models"]["sat-1l"]["variants"]["corrupted"]
    assert corrupted["n_cells"] == 2
    assert corrupted["max_abs_delta"] == pytest.approx(0.0004)
    # the key map covers the whole default corrupted variant
    assert corrupted["our_ds_to_released_key"] == {
        "ud-corrupted-asr": "ud-corrupted-asr",
        "opus100-corrupted-asr": "opus100-corrupted-asr",
        "ersatz-corrupted-asr": "ersatz-corrupted-asr",
    }
    # the corrupted cells were matched to the released corrupted values
    assert sorted(c["released"] for c in corrupted["cells"]) == [0.30, 0.40]
    assert all(c["released_key"] == "ud-corrupted-asr" for c in corrupted["cells"])


def test_explicit_corrupted_dataset_compared(tmp_path, capsys):
    out, report = run(
        tmp_path, capsys,
        {"sat-1l-sm|en|ud": cell(0.9001),
         "sat-1l-sm|en|ted2020-corrupted-asr": cell(0.4020)},
        {"sat-sm-1l": {"en": {"ud": {"u": 0.90},
                              "ted2020-corrupted-asr": {"u": 0.40}}}},
        "--model", "sat-1l-sm", "--datasets", "ud", "ted2020-corrupted-asr",
        out=tmp_path / "out.json")
    corrupted = report["models"]["sat-1l-sm"]["variants"]["corrupted"]
    assert corrupted["n_cells"] == 1
    assert corrupted["our_ds_to_released_key"] == {
        "ud-corrupted-asr": "ud-corrupted-asr",
        "ted2020-corrupted-asr": "ted2020-corrupted-asr",
    }
    assert corrupted["cells"][0]["released"] == pytest.approx(0.40)
    assert corrupted["cells"][0]["delta"] == pytest.approx(0.0020)


# --------------------------------------------------------- summary numbers

def test_summary_numbers(tmp_path, capsys):
    out, report = run(
        tmp_path, capsys,
        {"sat-1l|en|ud": cell(0.90),          # delta  0.0000 (within)
         "sat-1l|en|opus100": cell(0.804),    # delta +0.0040 (within)
         "sat-1l|de|ud": cell(0.95),          # delta  0.0000 (within)
         "sat-1l|de|opus100": cell(0.8404)},  # delta -0.0096 (outside)
        {"sat-1l": {"en": {"ud": {"u": 0.90}, "opus100": {"u": 0.80}},
                    "de": {"ud": {"u": 0.95}, "opus100": {"u": 0.85}}}},
        "--model", "sat-1l", out=tmp_path / "out.json")
    assert ("cells compared: 4; max |delta| = 0.0096; "
            "within 0.5 pts: 3/4 (0.750)") in out
    assert "languages compared: 2; within 0.5 pts: 2/2 (1.000)" in out
    assert "macro over 2 languages: ours 87.36 vs released 87.50 (delta -0.14)" in out
    clean = report["models"]["sat-1l"]["variants"]["clean"]
    assert clean["n_cells"] == 4
    assert clean["max_abs_delta"] == pytest.approx(0.0096)
    assert clean["n_cells_within"] == 3
    assert clean["share_cells_within"] == pytest.approx(0.75)
    # per-language means over the same compared cells, both sides
    assert clean["per_language"]["en"]["ours"] == pytest.approx(0.852)
    assert clean["per_language"]["en"]["released"] == pytest.approx(0.85)
    assert clean["per_language"]["de"]["ours"] == pytest.approx(0.8952)
    assert clean["per_language"]["de"]["released"] == pytest.approx(0.90)
    assert clean["n_langs"] == 2
    assert clean["n_langs_within"] == 2
    assert clean["share_langs_within"] == pytest.approx(1.0)
    assert clean["macro_ours"] == pytest.approx(0.8736)
    assert clean["macro_released"] == pytest.approx(0.875)
    assert clean["macro_delta"] == pytest.approx(-0.0014)


def test_undone_and_null_released_cells_skipped(tmp_path, capsys):
    out, report = run(
        tmp_path, capsys,
        {"sat-1l-sm|en|ud": cell(0.9001),
         "sat-1l-sm|en|opus100": cell(0.80),              # released u is None
         "sat-1l-sm|en|ersatz": cell(0.70, done=False)},   # not done
        {"sat-sm-1l": {"en": {"ud": {"u": 0.90},
                              "opus100": {"u": None}}}},
        "--model", "sat-1l-sm", out=tmp_path / "out.json")
    clean = report["models"]["sat-1l-sm"]["variants"]["clean"]
    assert clean["our_cells"] == 2   # ud + opus100 are done with an f1
    assert clean["n_cells"] == 1     # only ud has a released counterpart
    assert "note" not in clean


# ------------------------------------------------------ no-released-cells note

def test_sm_model_corrupted_note(tmp_path, capsys):
    out, report = run(
        tmp_path, capsys,
        {"sat-1l-sm|en|ud": cell(0.9001),
         "sat-1l-sm|en|opus100": cell(0.8002),
         "sat-1l-sm|en|ersatz": cell(0.7003),
         "sat-1l-sm|en|ud-corrupted-asr": cell(0.30),
         "sat-1l-sm|en|opus100-corrupted-asr": cell(0.20),
         "sat-1l-sm|en|ersatz-corrupted-asr": cell(0.10)},
        {"sat-sm-1l": {"en": {"ud": {"u": 0.90}, "opus100": {"u": 0.80},
                              "ersatz": {"u": 0.70}}}},
        "--model", "sat-1l-sm", out=tmp_path / "out.json")
    assert "NOTE: no released cells for the corrupted variant" in out
    assert "our cells in results: 3; cells compared: 0" in out
    assert "-sm released files carry no corrupted cells" in out
    corrupted = report["models"]["sat-1l-sm"]["variants"]["corrupted"]
    assert corrupted["n_cells"] == 0
    assert corrupted["our_cells"] == 3
    assert "no released cells" in corrupted["note"]
    # the clean variant still compares
    assert report["models"]["sat-1l-sm"]["variants"]["clean"]["n_cells"] == 3


def test_no_our_cells_note(tmp_path, capsys):
    out, report = run(
        tmp_path, capsys,
        {"sat-1l-sm|en|ud": cell(0.9001)},
        {"sat-sm-1l": {"en": {"ud": {"u": 0.90}}}},
        "--model", "sat-1l-sm", "--datasets", "legal-constitution",
        out=tmp_path / "out.json")
    assert "NOTE: no our cells for the clean variant" in out
    clean = report["models"]["sat-1l-sm"]["variants"]["clean"]
    assert clean["n_cells"] == 0 and clean["our_cells"] == 0
    assert "no our cells" in clean["note"]


# ----------------------------------------------------------------- --out JSON

def test_out_json_atomic_write_leaves_old_file_on_failure(tmp_path, capsys,
                                                           monkeypatch):
    released_dir = tmp_path / "released"
    write_json(released_dir / "sat-sm-1l.json", {"en": {"ud": {"u": 0.90}}})
    results_path = write_json(tmp_path / "results.json",
                              {"sat-1l-sm|en|ud": cell(0.9001)})
    out_path = tmp_path / "out.json"
    out_path.write_text('{"old": true}', encoding="utf-8")

    def boom(src, dst):
        raise OSError("simulated replace failure")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        cr.main(["--results", str(results_path),
                 "--released-dir", str(released_dir),
                 "--model", "sat-1l-sm", "--out", str(out_path)])
    # the destination is untouched and no temp file is left behind
    assert json.loads(out_path.read_text(encoding="utf-8")) == {"old": True}
    assert not list(tmp_path.glob("*.tmp"))
