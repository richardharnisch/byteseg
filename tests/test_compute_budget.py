"""scripts/paper/compute_budget.py on synthetic logs and results."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "paper"))

import compute_budget as cb  # noqa: E402


def test_label_units_counted_once(tmp_path):
    """A unit's "labelled ... in Ns" line is followed by the driver's
    "[done] ... in Ns" line; only the [done] time counts. A "labelled"
    line with no [done] after it (an older driver) counts on its own."""
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "label.log").write_text("\n".join([
        "labelled 10 docs / 100 chars (100 bytes targets) in 139.39s -> a",
        "[done] sat-3l-sm en unit 0: 10 docs / 100 chars in 143s -> a",
        "labelled 10 docs / 100 chars (100 bytes targets) in 50.00s -> b",
        "labelled 10 docs / 100 chars (100 bytes targets) in 60.00s -> c",
        "[done] sat-3l-sm de unit 0: 10 docs / 100 chars in 61s -> c",
    ]) + "\n", encoding="utf-8")
    (logs / "train_x.log").write_text("\n".join([
        "step 50/100 loss 0.1 lr 1e-3 (10s)",
        "step 100/100 loss 0.1 lr 1e-3 (20s)",
        "step 50/100 loss 0.1 lr 1e-3 (5s)",  # restart
        "step 100/100 loss 0.1 lr 1e-3 (12s)",
    ]) + "\n", encoding="utf-8")
    (logs / "train.log").write_text(
        "step 100/100 loss 0.1 lr 1e-3 (30s)\n", encoding="utf-8")
    g = cb.gpu_seconds([logs])
    assert g["labelling_units"] == 3
    assert g["labelling_s"] == 143 + 50 + 61
    assert g["training_runs"] == 3
    assert g["training_s"] == 20 + 12 + 30


def test_cells_behind_symlinked_dirs_counted_once(tmp_path):
    cell = {"f1": 0.9, "seconds": 10.0,
            "command_line": "run_eval.py --threads 2"}
    d = tmp_path / "results" / "final" / "dev" / "sys" / "en"
    d.mkdir(parents=True)
    (d / "ud__clean.json").write_text(json.dumps(cell), encoding="utf-8")
    link_root = tmp_path / "results" / "phase1" / "root"
    link_root.mkdir(parents=True)
    os.symlink(tmp_path / "results" / "final" / "dev" / "sys",
               link_root / "sys")
    c = cb.cpu_seconds(tmp_path)
    assert c["evaluation_cells"] == 1
    assert c["evaluation_cells_core_s"] == 20.0
