"""rethreshold_copy.py (D41): D35-rule threshold on a copy of an export."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "final_eval"))
import rethreshold_copy as rc  # noqa: E402


def _sweep(path: Path, exported: float, clean: dict, sac: dict) -> Path:
    grid = sorted(float(t) for t in clean)
    path.write_text(json.dumps({
        "export": "/elsewhere/runs/x/export", "exported_threshold": exported,
        "split": "dev", "grid": grid,
        "macro": {"clean": {str(t): v for t, v in clean.items()},
                  "sacrene": {str(t): v for t, v in sac.items()}}}))
    return path


@pytest.fixture
def source(tmp_path):
    d = tmp_path / "src"
    d.mkdir()
    (d / "model.onnx").write_bytes(b"not really onnx")
    (d / "student.json").write_text(json.dumps(
        {"threshold": 0.55, "arch": {"dim": 16}, "receptive_field": 255}))
    return d


def test_picks_d35_threshold_and_links_model(tmp_path, source):
    # means: 0.15 -> (0.80+0.36)/2 = 0.58 (best); 0.55 -> (0.83+0.18)/2
    sw = _sweep(tmp_path / "sw.json", 0.55,
                {0.15: 0.80, 0.25: 0.81, 0.55: 0.83},
                {0.15: 0.36, 0.25: 0.34, 0.55: 0.18})
    out = tmp_path / "copy"
    assert rc.main(["--source", str(source), "--sweep", str(sw),
                    "--out", str(out)]) == 0
    sj = json.loads((out / "student.json").read_text())
    assert sj["threshold"] == 0.15 and sj["threshold_exported"] == 0.55
    assert sj["arch"] == {"dim": 16} and sj["receptive_field"] == 255
    sel = sj["threshold_selection"]
    assert sel["clean"] == 0.80 and sel["sacrene"] == 0.36
    assert sel["sweep_export"] == "/elsewhere/runs/x/export"
    assert (out / "model.onnx").is_symlink()
    assert (out / "model.onnx").read_bytes() == b"not really onnx"
    # the source is untouched
    assert json.loads((source / "student.json").read_text())["threshold"] == 0.55
    # rerun with the same sweep is idempotent
    assert rc.main(["--source", str(source), "--sweep", str(sw),
                    "--out", str(out)]) == 0


def test_tie_goes_to_higher_threshold(tmp_path, source):
    sw = _sweep(tmp_path / "sw.json", 0.55,
                {0.2: 0.75, 0.3: 0.5, 0.55: 0.5}, {0.2: 0.25, 0.3: 0.5, 0.55: 0.125})
    out = tmp_path / "copy"
    rc.main(["--source", str(source), "--sweep", str(sw), "--out", str(out)])
    assert json.loads((out / "student.json").read_text())["threshold"] == 0.3


def test_refuses_other_exported_threshold(tmp_path, source):
    sw = _sweep(tmp_path / "sw.json", 0.6, {0.6: 0.8}, {0.6: 0.4})
    with pytest.raises(SystemExit, match="REFUSING"):
        rc.main(["--source", str(source), "--sweep", str(sw),
                 "--out", str(tmp_path / "copy")])


def test_refuses_copy_from_another_sweep(tmp_path, source):
    out = tmp_path / "copy"
    sw1 = _sweep(tmp_path / "a.json", 0.55, {0.55: 0.8}, {0.55: 0.4})
    sw2 = _sweep(tmp_path / "b.json", 0.55, {0.55: 0.7}, {0.55: 0.4})
    rc.main(["--source", str(source), "--sweep", str(sw1), "--out", str(out)])
    with pytest.raises(SystemExit, match="another sweep"):
        rc.main(["--source", str(source), "--sweep", str(sw2), "--out", str(out)])


def test_refuses_test_split(tmp_path, source):
    sw = _sweep(tmp_path / "sw.json", 0.55, {0.55: 0.8}, {0.55: 0.4})
    d = json.loads(sw.read_text())
    d["split"] = "test"
    sw.write_text(json.dumps(d))
    with pytest.raises(SystemExit, match="not on dev"):
        rc.main(["--source", str(source), "--sweep", str(sw),
                 "--out", str(tmp_path / "copy")])


def test_d45_rules_pick_per_kind_threshold(tmp_path, source):
    """D45 item 5: --rule clean / sacrene take the argmax of that kind's
    macro (the joint d35 pick is 0.25 here)."""
    clean = {0.15: 0.80, 0.25: 0.84, 0.35: 0.85}
    sac = {0.15: 0.40, 0.25: 0.38, 0.35: 0.30}
    sw = _sweep(tmp_path / "sw.json", 0.55, clean, sac)
    picks = {}
    for rule in ("d35", "clean", "sacrene"):
        out = tmp_path / f"copy-{rule}"
        assert rc.main(["--source", str(source), "--sweep", str(sw),
                        "--out", str(out), "--rule", rule]) == 0
        sj = json.loads((out / "student.json").read_text())
        picks[rule] = sj["threshold"]
        assert sj["threshold_selection"]["rule_id"] == rule
        # the copy names its own threshold's source (package_model and
        # make_routed print it), not the exporter's checkpoint threshold
        assert sj["threshold_selection"]["selected"] == sj["threshold"]
        assert sj["threshold_source"].startswith("selected on development")
        assert rule in sj["threshold_source"]
    assert picks == {"d35": 0.25, "clean": 0.35, "sacrene": 0.15}


def test_sweep_of_the_rethresholded_source_itself(tmp_path, source):
    """A sweep made on the source dir after its threshold was re-set
    records the current threshold; it is accepted for that dir only, and
    the source's own selection is kept in the copy."""
    sj = json.loads((source / "student.json").read_text())
    sj.update(threshold=0.2, threshold_exported=0.55,
              threshold_selection={"rule": "D35", "sweep": "old.json"})
    (source / "student.json").write_text(json.dumps(sj))
    sw = _sweep(tmp_path / "sw.json", 0.2, {0.15: 0.8, 0.25: 0.9},
                {0.15: 0.4, 0.25: 0.3})
    d = json.loads(sw.read_text())
    d["export"] = str(source)
    sw.write_text(json.dumps(d))
    out = tmp_path / "copy"
    assert rc.main(["--source", str(source), "--sweep", str(sw),
                    "--out", str(out), "--rule", "clean"]) == 0
    got = json.loads((out / "student.json").read_text())
    assert got["threshold"] == 0.25 and got["threshold_exported"] == 0.55
    assert got["threshold_selection_of_source"]["sweep"] == "old.json"
    d["export"] = "/elsewhere/other"
    sw.write_text(json.dumps(d))
    with pytest.raises(SystemExit):
        rc.main(["--source", str(source), "--sweep", str(sw),
                 "--out", str(tmp_path / "copy2"), "--rule", "clean"])
