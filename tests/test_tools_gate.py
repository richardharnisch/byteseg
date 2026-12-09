"""D34 tools gate: tool discovery and the supported-language intersection
(the comparison itself is compare.py, tested in its own module)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "tools_gate", ROOT / "scripts/final_eval/tools_gate.py")
tg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tg)


def test_tool_dirs_and_supported_langs(tmp_path):
    (tmp_path / "tool:punkt:pretrained:nltk-3.10.4").mkdir()
    (tmp_path / "tool:blingfire:default:blingfire-0.1.8").mkdir()
    (tmp_path / "fastsat:sat-3l-sm:s256:fp32").mkdir()      # not a tool
    (tmp_path / "tool_punkt_pretrained_nltk-3.10.4.coverage.json").write_text(
        json.dumps({"supported": ["de", "en", "fi"]}), encoding="utf-8")
    found = tg.tool_dirs(tmp_path)
    assert [sid for sid, _ in found] == [
        "tool:blingfire:default:blingfire-0.1.8",
        "tool:punkt:pretrained:nltk-3.10.4"]
    cov = dict(found)
    langs = ["en", "th", "de", "ja"]
    # no coverage file -> every requested language (compare.py then
    # compares the cells that exist)
    assert tg.supported_langs(cov["tool:blingfire:default:blingfire-0.1.8"],
                              langs) == langs
    # requested order kept, unsupported dropped
    assert tg.supported_langs(cov["tool:punkt:pretrained:nltk-3.10.4"],
                              langs) == ["en", "de"]
    assert tg.supported_langs({"languages": {"th": {"supported": False}}},
                              langs) == ["en", "de", "ja"]


def test_nnsplit_load_uses_probed_code(monkeypatch):
    """bench_langs supports every language whose model is cached; load()
    must then not KeyError on a code outside the smoke-era CODES (zh)."""
    import sys
    import types
    loaded = []

    class _NN:
        @staticmethod
        def load(code):
            loaded.append(code)
            return types.SimpleNamespace(split=lambda texts: [[t] for t in texts])

    monkeypatch.setitem(sys.modules, "nnsplit", types.SimpleNamespace(NNSplit=_NN))
    sys.path.insert(0, str(ROOT / "scripts" / "baselines"))
    import adapter_nnsplit as an
    an._cache.pop("zh", None)
    an.load("default", "zh", None)
    assert loaded == ["zh"]


def test_out_names_unique_for_tools_sharing_a_name():
    sids = ["tool:spacy:sentencizer:spacy-3.8.18",
            "tool:spacy:xx_sent_ud:spacy-3.8.18",
            "tool:punkt:pretrained:nltk-3.10.4"]
    names = [tg.out_name(s, sids) for s in sids]
    assert names == ["spacy-sentencizer", "spacy-xx_sent_ud", "punkt"]
    assert len(set(names)) == len(names)
