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
