"""Review R3 fixes (lead, 8 Dec 2026): the per-language web budget spans
shards (issue 5), a resumed run refuses other hyperparameters or data
(issue 2), staging leaves the targets' document ids behind (issue 7), and
the Phase-1 driver passes the decontamination index to the trainer and
refuses without one (issue 1)."""
from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from microsplit import byte_student as bs  # noqa: E402
import test_byte_student as tbs  # noqa: E402


def test_chars_cap_is_per_language_across_shards(tmp_path):
    rng = random.Random(3)
    docs_a = [(f"a{i}", " ".join(tbs.synth_sentences(rng, 4)), [])
              for i in range(5)]
    docs_b = [(f"b{i}", " ".join(tbs.synth_sentences(rng, 4)), [])
              for i in range(5)]
    sa = tbs.write_teacher_shard(tmp_path / "a", docs_a, prefix="a.web")
    sb = tbs.write_teacher_shard(tmp_path / "b", docs_b, prefix="b.web")
    total_a = sum(len(t) for _i, t, _p in docs_a)
    total = total_a + sum(len(t) for _i, t, _p in docs_b)
    views = {"clean": 1.0}
    # no cap: everything
    _e, m = bs.build_language_windows("en", [sa, sb], None, 0.0, views,
                                      piece_chars=200, chars_cap=0, seed=0)
    assert m["web"]["chars"] == total and m["web"]["docs"] == 10
    # the exact total as the cap (what phase1_data writes): nothing lost
    _e, m = bs.build_language_windows("en", [sa, sb], None, 0.0, views,
                                      piece_chars=200, chars_cap=total,
                                      seed=0)
    assert m["web"]["chars"] == total and m["web"]["docs"] == 10
    # a cap inside shard A: shard B contributes nothing (the old per-shard
    # cap read up to the cap from EACH shard)
    cap = len(docs_a[0][1]) + 1
    _e, m = bs.build_language_windows("en", [sa, sb], None, 0.0, views,
                                      piece_chars=200, chars_cap=cap, seed=0)
    assert m["web"]["docs"] == 2          # doc-aligned: stops after crossing
    assert m["web"]["chars"] < total_a
    assert len(m["web"]["shards"]) == 1   # shard B never opened


def test_resume_refuses_changed_hyperparameters(tmp_path):
    trainer = tbs.load_trainer()
    args, _w = tbs._trainer_args(tmp_path, "r", 30)
    assert trainer.main(args + ["--stop-after", "10"]) == 0
    # same run name, other learning rate: refuse instead of continuing
    changed = list(args)
    i = changed.index("--lr")
    changed[i + 1] = "1e-3"
    with pytest.raises(SystemExit) as ei:
        trainer.main(changed)
    assert "REFUSING to resume" in str(ei.value) and "lr" in str(ei.value)
    # the unchanged invocation still resumes
    assert trainer.main(args) == 0


def test_stage_leaves_target_ids_behind(tmp_path):
    work = tmp_path / "work"
    tdir = work / "cuts" / "sat-3l-sm" / "en" / "x.p1-000.jsonl.targets"
    tdir.mkdir(parents=True)
    (tdir / "meta.json").write_text("{}")
    (tdir / "ids.json").write_text(json.dumps(["https://example.org/a"]))
    (tdir.parent / "x.p1-000.jsonl.json").write_text("{}")
    out = tmp_path / "stage"
    r = subprocess.run([sys.executable,
                        str(ROOT / "scripts/student/phase1_stage.py"),
                        "--work", str(work), "--out", str(out)],
                       cwd=str(ROOT), capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    staged = {p.name for p in out.rglob("*") if p.is_file()}
    assert "meta.json" in staged and "x.p1-000.jsonl.json" in staged
    assert "ids.json" not in staged


def test_driver_passes_and_requires_the_decontam_index():
    sh = (ROOT / "scripts/student/run_pipeline.sh").read_text()
    assert 'DECONTAM_INDEX="$ROOT/data/corpus/decontam"' in sh
    assert '"${decontam_args[@]}"' in sh
    assert "REFUSING: no decontamination index" in sh
    req = (ROOT / "scripts/student/phase1_required_data.py").read_text()
    assert '"data" / "corpus" / "decontam"' in req
