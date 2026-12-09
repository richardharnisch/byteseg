"""Tests for Q35: benchmark_langs.py - the Phase-2 language lists of D26
(every benchmark language, from the DEV tree, never the test tree), on a
SYNTHETIC devsets/UD tree in tmp_path, plus the CLI the driver consumes.

The synthetic world exercises all four cases the real one has: a language
with a benchmark treebank and a dev conllu (en -> UD_English-GUM), one
with a treebank but no dev file (th -> UD_Thai-PUD, test-only), one with
NO treebank at all (am, the language_info.csv 'ud' column is empty -
about 27 of the 81), and a code-switching pair (es-en, evaluation-only).
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

PY = sys.executable
BL = ROOT / "scripts" / "student" / "benchmark_langs.py"


def _load():
    spec = importlib.util.spec_from_file_location("benchmark_langs", BL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_world(tmp_path: Path) -> tuple[Path, Path]:
    """A synthetic devsets tree (en/th/am + the pair es-en + a directory
    with no cells + a root-level manifest file) and a synthetic UD root
    (en with train+dev, th with train only - no dev anywhere else)."""
    devsets = tmp_path / "devsets"
    for lang, cells in {"en": ("ud", "opus100"), "th": ("opus100",),
                        "am": ("opus100",), "es-en": ("ud",),
                        "nocells": ()}.items():
        d = devsets / lang
        d.mkdir(parents=True)
        for ds in cells:
            (d / f"{ds}.jsonl").write_text(
                json.dumps(f"{lang} {ds} sentence.") + "\n",
                encoding="utf-8")
    (devsets / "MANIFEST.json").write_text("{}", encoding="utf-8")
    ud = tmp_path / "ud"
    gum = ud / "UD_English-GUM"
    gum.mkdir(parents=True)
    (gum / "en_gum-ud-train.conllu").write_text("# text = train\n",
                                                encoding="utf-8")
    (gum / "en_gum-ud-dev.conllu").write_text("# text = dev\n",
                                              encoding="utf-8")
    pud = ud / "UD_Thai-PUD"
    pud.mkdir(parents=True)
    (pud / "th_pud-ud-train.conllu").write_text("# text = train\n",
                                                encoding="utf-8")
    return devsets, ud


def test_benchmark_languages_reads_the_dev_tree(tmp_path):
    bl = _load()
    devsets, _ud = make_world(tmp_path)
    # every directory holding at least one *.jsonl cell, sorted; the
    # manifest FILE and the cell-less directory are not languages
    assert bl.benchmark_languages(devsets) == \
        ["am", "en", "es-en", "th"]


def test_training_languages_drops_code_switching_pairs(tmp_path):
    bl = _load()
    devsets, _ud = make_world(tmp_path)
    bench = bl.benchmark_languages(devsets)
    assert bl.training_languages(bench) == ["am", "en", "th"]
    # any '-' in the name marks the pair, order is preserved
    assert bl.training_languages(["es-en", "tr-de", "en"]) == ["en"]
    assert bl.training_languages([]) == []


def test_ud_dev_languages_treebank_and_dev_split(tmp_path):
    bl = _load()
    _devsets, ud = make_world(tmp_path)
    langs = ["am", "en", "th", "es-en"]
    # en: benchmark treebank with a dev conllu; th: treebank but no dev
    # file (Thai-PUD is test-only); am / es-en: no treebank in the
    # benchmark at all - skipped, NOT a KeyError (D26)
    assert bl.ud_dev_languages(langs, ud) == ["en"]
    # a treebank directory without any dev conllu anywhere excludes the
    # language; an empty ud root excludes every language
    assert bl.ud_dev_languages(["en"], tmp_path / "nothing") == []
    assert bl.ud_dev_languages([], ud) == []


def test_cli_prints_space_separated_lists(tmp_path):
    devsets, ud = make_world(tmp_path)
    out = {}

    def run(*extra):
        r = subprocess.run([PY, str(BL), *extra], cwd=str(ROOT),
                            capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        return r.stdout.strip()

    out["all"] = run("--what", "all", "--devsets-root", str(devsets))
    out["train"] = run("--what", "train", "--devsets-root", str(devsets))
    out["uddev"] = run("--what", "uddev", "--devsets-root", str(devsets),
                       "--ud-root", str(ud))
    assert out["all"] == "am en es-en th"
    assert out["train"] == "am en th"
    assert out["uddev"] == "en"
    # --langs restricts the input list (the driver passes its own);
    # the given order is preserved
    assert run("--what", "train", "--devsets-root", str(devsets),
               "--langs", "es-en", "th", "am") == "th am"
    assert run("--what", "uddev", "--devsets-root", str(devsets),
               "--ud-root", str(ud), "--langs", "es-en", "th", "am",
               "en") == "en"
    # a missing devsets tree is a clear error, not an empty list
    r = subprocess.run([PY, str(BL), "--what", "all", "--devsets-root",
                        str(tmp_path / "missing")], cwd=str(ROOT),
                       capture_output=True, text=True)
    assert r.returncode != 0
    assert "no devsets tree" in r.stderr
