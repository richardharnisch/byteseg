"""D34: threshold_sweep.py scores every threshold from one inference pass
and agrees EXACTLY with run_eval's path (final_eval's bytestudent
segmenter + evaluate_cell) at each threshold; it refuses test data."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from microsplit import byte_student as bs  # noqa: E402
from microsplit import final_eval as fe  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "threshold_sweep", ROOT / "scripts/final_eval/threshold_sweep.py")
ts = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ts)

SENTS = ["Hello there.", "This is a small test", "Another one follows here!",
         "no punctuation at all here", "Und noch ein Satz.", "Fin."] * 5


@pytest.fixture(scope="module")
def export_dir(tmp_path_factory):
    pytest.importorskip("onnxruntime")
    base = tmp_path_factory.mktemp("sweep")
    cfg = bs.ByteStudentConfig(name="sweep_t", dim=8, width=16,
                               dilations=(1, 2, 4), threshold=0.5)
    model = bs.build_model(cfg, seed=2)
    ck = base / "best.pt"
    bs.save_checkpoint(model, cfg, ck, threshold=0.5)
    out = base / "export"
    r = subprocess.run([sys.executable,
                        str(ROOT / "scripts/student/export_byte_student.py"),
                        str(ck), str(out), "--threads", "1"],
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
    return out


def _evalsets(root: Path) -> Path:
    for lang in ("en", "de"):
        d = root / lang
        d.mkdir(parents=True)
        for name in ("ud.jsonl", "ud-corrupted-asr-sacrene.jsonl"):
            (d / name).write_text("\n".join(json.dumps(s) for s in SENTS)
                                  + "\n", encoding="utf-8")
    return root


def test_sweep_matches_run_eval_path_at_every_threshold(export_dir, tmp_path):
    ev = _evalsets(tmp_path / "ev")
    grid = [0.2, 0.45, 0.5, 0.7]
    out = tmp_path / "sweep.json"
    assert ts.main(["--export", str(export_dir), "--langs", "en", "de",
                    "--datasets", "ud", "--evalsets-root", str(ev),
                    "--grid", *map(str, grid), "--out", str(out)]) == 0
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["exported_threshold"] == 0.5 and doc["split"] == "dev"
    sj = json.loads((export_dir / "student.json").read_text(encoding="utf-8"))
    for t in grid:
        # the run_eval path at threshold t: final_eval's own segmenter
        system = fe.parse_system(f"bytestudent:{export_dir}")
        system.extra["threshold"] = t
        seg = fe.system_boundary_segmenter(system, threads=1)
        for lang in ("en", "de"):
            for var, fn in (("clean", "ud.jsonl"),
                            ("sacrene", "ud-corrupted-asr-sacrene.jsonl")):
                sents = fe.load_sentences(ev / lang / fn)
                ref = fe.evaluate_cell(lang, sents, seg, t)["f1"]
                got = doc["per_cell"][var][str(t)][f"{lang}/ud"]
                assert got == ref, (t, lang, var, got, ref)
    assert sj["threshold"] == 0.5
    # argmax ties go to the higher threshold
    m = doc["macro"]["clean"]
    best = doc["argmax"]["clean"]["threshold"]
    assert m[str(best)] == max(m.values())
    assert all(m[str(t)] < m[str(best)] for t in grid if t > best)


def test_refuses_test_split(export_dir, tmp_path):
    with pytest.raises(SystemExit):
        ts.main(["--export", str(export_dir), "--langs", "en",
                 "--evalsets-root", str(tmp_path), "--split", "test",
                 "--out", str(tmp_path / "x.json")])


def test_apply_threshold_rule_and_refusals(export_dir, tmp_path):
    import shutil
    spec2 = importlib.util.spec_from_file_location(
        "apply_threshold", ROOT / "scripts/final_eval/apply_threshold.py")
    at = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(at)
    exp = tmp_path / "export"
    shutil.copytree(export_dir, exp)
    grid = [0.2, 0.3, 0.5]
    sweep = {"export": str(exp), "split": "dev", "exported_threshold": 0.5,
             "grid": grid, "langs": ["en"], "datasets": ["ud"],
             "macro": {"clean": {"0.2": 0.80, "0.3": 0.86, "0.5": 0.90},
                       "sacrene": {"0.2": 0.60, "0.3": 0.54, "0.5": 0.30}}}
    # means: 0.2 -> 0.70, 0.3 -> 0.70 (tie -> higher), 0.5 -> 0.60
    sp = tmp_path / "sweep.json"
    sp.write_text(json.dumps(sweep), encoding="utf-8")
    assert at.main(["--export", str(exp), "--sweep", str(sp)]) == 0
    sj = json.loads((exp / "student.json").read_text(encoding="utf-8"))
    assert sj["threshold"] == 0.3 and sj["threshold_exported"] == 0.5
    assert sj["threshold_selection"]["selected"] == 0.3
    # idempotent with the same sweep
    assert at.main(["--export", str(exp), "--sweep", str(sp)]) == 0
    # another sweep is refused once re-thresholded
    sweep2 = dict(sweep, grid=[0.2, 0.3, 0.5, 0.6])
    sweep2["macro"] = {v: dict(m, **{"0.6": 0.0})
                       for v, m in sweep["macro"].items()}
    sp2 = tmp_path / "sweep2.json"
    sp2.write_text(json.dumps(sweep2), encoding="utf-8")
    with pytest.raises(SystemExit):
        at.main(["--export", str(exp), "--sweep", str(sp2)])
    # a test-split sweep and a sweep of another export are refused
    for bad in (dict(sweep, split="test"), dict(sweep, export=str(tmp_path))):
        bp = tmp_path / "bad.json"
        bp.write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(SystemExit):
            at.main(["--export", str(exp), "--sweep", str(bp)])
    # final_eval's bytestudent system then runs at the new threshold
    system = fe.parse_system(f"bytestudent:{exp}")
    assert system.threshold == 0.3
