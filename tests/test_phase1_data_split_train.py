"""phase1_data.py: a treebank whose train set is split over several files
(Czech PDT in UD v2.13: cs_pdt-ud-train-ca.conllu, ...) contributes ALL of
them as gold; the exact "*-ud-train.conllu" pattern used to drop Czech's
gold silently."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

spec = importlib.util.spec_from_file_location(
    "phase1_data", ROOT / "scripts/student/phase1_data.py")
p1d = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p1d)

from microsplit.student_train import ud_treebank_for_lang  # noqa: E402


def test_split_train_files_are_all_gold(tmp_path):
    work = tmp_path / "work"
    tg = work / "cuts" / "cs" / "cs.jsonl.targets"
    tg.mkdir(parents=True)
    for n in p1d.TARGET_FILES:
        (tg / n).write_bytes(b"x")
    cut = work / "cuts" / "cs" / "cs.jsonl"
    cut.write_text("{}\n", encoding="utf-8")
    (work / "label_plan.json").write_text(json.dumps(
        {"units": [{"lang": "cs", "unit": 0}]}), encoding="utf-8")
    marker = work / "state" / "label" / "sat-3l-sm" / "cs" / "000.done"
    marker.parent.mkdir(parents=True)
    marker.write_text(json.dumps({"unit": 0, "cut": str(cut),
                                  "targets": str(tg), "chars": 10}),
                      encoding="utf-8")
    ud = tmp_path / "ud"
    tb = ud / ud_treebank_for_lang("cs")
    tb.mkdir(parents=True)
    names = ["cs_pdt-ud-train-ca.conllu", "cs_pdt-ud-train-ct.conllu",
             "cs_pdt-ud-train-va.conllu"]
    for n in names + ["cs_pdt-ud-dev.conllu", "cs_pdt-ud-test.conllu"]:
        (tb / n).write_text("# text = A.\n1\tA\n\n", encoding="utf-8")
    assert p1d.main(["--work", str(work), "--teachers", "sat-3l-sm",
                     "--ud-root", str(ud)]) == 0
    data = json.loads((work / "data" / "sat-3l-sm.data.json")
                      .read_text(encoding="utf-8"))
    (g,) = data["gold"]
    assert g["lang"] == "cs"
    assert [Path(f).name for f in g["files"]] == names
