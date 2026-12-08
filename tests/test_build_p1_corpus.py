"""Tests for the Phase-1 corpus driver (scripts/desktop/build_p1_corpus.sh).

The driver runs scripts/corpus/sample.py through a counting proxy around
DecontamIndex.measure (written by the driver into tools/sample_wrapped.py)
so the manifest can report how many documents each decontamination rule
dropped. These tests prove, on synthetic data only (CPU-light, no
network):

1. --write-tools-only writes the driver's four helper tools;
2. sampling with the proxy installed writes BYTE-IDENTICAL output to a
   plain run: shard bytes and the dedup log compare byte for byte, and
   the shard sidecars and state file are equal modulo their timing
   fields (closed_at, elapsed_s) - the proxy observes, it does not
   alter the pipeline;
3. the proxy's reason log matches the sampler's skipped_contaminated
   counter, per rule, for a stream that triggers all three rules
   (exact_doc, exact_sentence, ngram13);
4. update_manifest.py (the driver's manifest builder) reports the run
   as done and consistent with the right counts.

Run: envs/corpus/bin/python -m pytest tests/test_build_p1_corpus.py -q
"""

from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from microsplit import corpus  # noqa: E402

DRIVER = ROOT / "scripts" / "desktop" / "build_p1_corpus.sh"
TOOL_NAMES = ("read_state.py", "check_index.py", "sample_wrapped.py",
              "update_manifest.py")
# timing fields that legitimately differ between two runs of the same work
TIMING_KEYS = {"elapsed_s", "closed_at"}


def _fineweb_rev() -> str:
    """FINEWEB_REV exactly as pinned in the driver (never a copy of it)."""
    return re.search(r'FINEWEB_REV="([0-9a-f]+)"',
                     DRIVER.read_text(encoding="utf-8")).group(1)


def _write_tools(out: Path) -> Path:
    subprocess.run(
        ["bash", str(DRIVER), "--write-tools-only",
         "--root", str(ROOT), "--out", str(out)],
        check=True, capture_output=True, text=True,
    )
    for name in TOOL_NAMES:
        assert (out / "tools" / name).is_file(), f"tool {name} not written"
    return out / "tools"


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


EVAL_SENTENCES = [
    "This is the first evaluation sentence with plenty of words in it.",
    "Second sentence, also long enough for a thirteen word n-gram "
    "overlap to appear inside it fully.",
    "PS. Love the new website!",
    "Thank you.",
]
MIN_CHARS = 150           # small docs, same value in every run here
BUDGET = 5000
SHARD_CHARS = 2000        # rolls several shards per run


def _build_index(tmp: Path) -> Path:
    """Synthetic eval corpus in the v219 layout (as test_corpus.py)."""
    ev = tmp / "English-TEST" / "test" / "clean"
    ev.mkdir(parents=True)
    (ev / "sentences.json").write_text(
        json.dumps(EVAL_SENTENCES), encoding="utf-8")
    (ev / "text.txt").write_text(" ".join(EVAL_SENTENCES), encoding="utf-8")
    sources = {
        "v219test": {
            "kind": "v219",
            "globs": ["*/test"],
            "lang_from": "parent_dir",
            "lang_map": {"English-TEST": "en"},
        },
    }
    idx_dir = tmp / "index"
    idx = corpus.DecontamIndex(idx_dir, load=False)
    idx.build(sources, idx_dir, root=tmp)
    return idx_dir


def _docs() -> list[dict]:
    """One synthetic stream: clean docs plus one case per skip rule."""
    def clean(i: int) -> dict:
        return {
            "id": f"clean{i:02d}",
            "text": (f"Clean document {i:02d} about ordinary topics. "
                     + "Rivers mountains and quiet towns fill the pages "
                       "of this ordinary text. " * 8),
        }

    docs = [clean(0)]
    docs.append({"id": "exact_doc", "text": " ".join(EVAL_SENTENCES)})
    docs.append(clean(1))
    docs.append({
        "id": "exact_sent",
        "text": ("Before anything else here. " + EVAL_SENTENCES[2]
                 + " After that we talk about more ordinary things and "
                   "continue writing for a while, then keep going with "
                   "more words until it is long enough to pass easily."),
    })
    docs.append(clean(2))
    docs.append({
        "id": "ngram",
        "text": ("Some opening words that are unrelated to anything "
                 "indexed here at all. "
                 + " ".join(EVAL_SENTENCES[1].split()[:15])
                 + " and then trailing words that are also unrelated "
                   "to everything else in the test index today."),
    })
    docs.append(clean(3))
    docs.append({"id": "short", "text": "Way too small to keep."})
    docs.append(clean(4))
    junk = "1 2 3 4 5 6 7 8 9 0 ! @ # $ % ^ & * ( ) - _ = + [ ] { } ; , . ? "
    docs.append({"id": "junk", "text": junk * 4})
    docs.append(clean(5))
    docs.append(clean(6))
    docs.append({"id": "dup", "text": clean(6)["text"]})
    docs.extend(clean(i) for i in range(7, 12))
    return docs


def _sample(out_dir: Path, idx_dir: Path, docs: list[dict]) -> dict:
    return corpus.sample_documents(
        lang="en",
        docs=iter(docs),
        budget_chars=BUDGET,
        out_dir=out_dir,
        source="fineweb",           # as the driver uses for en
        config="sample-10BT",
        revision=_fineweb_rev(),
        min_chars=MIN_CHARS,
        max_nonletter=0.25,
        shard_chars=SHARD_CHARS,
        decontam_index=corpus.DecontamIndex(idx_dir),
        on_contaminated="drop",
    )


def _drop_timing(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        for key in TIMING_KEYS:
            data.pop(key, None)
    return data


def test_driver_writes_tools(tmp_path):
    tools = _write_tools(tmp_path / "driver")
    # sample_wrapped.py must be importable as a module (the proxy entry
    # point) and must NOT run sample.py at import time
    mod = _load_module(tools / "sample_wrapped.py", "p1_wrapped_tools")
    assert callable(mod.install_proxy)


def test_counting_proxy_writes_identical_bytes(tmp_path):
    tools = _write_tools(tmp_path / "driver")
    wrapped = _load_module(tools / "sample_wrapped.py",
                           "p1_wrapped_proxy")
    idx_dir = _build_index(tmp_path)
    docs = _docs()
    reason_log = tmp_path / "decontam.en.reasons"

    plain_dir = tmp_path / "plain"
    stats_plain = _sample(plain_dir, idx_dir, docs)

    # sanity: the synthetic stream exercised every skip rule
    assert stats_plain["skipped_short"] == 1
    assert stats_plain["skipped_junk"] == 1
    assert stats_plain["skipped_dup"] == 1
    assert stats_plain["skipped_contaminated"] == 3
    assert stats_plain["done"] is True and stats_plain["chars"] >= BUDGET

    # same stream through the counting proxy
    proxy_dir = tmp_path / "wrapped"
    restore = wrapped.install_proxy(str(reason_log))
    try:
        stats_wrapped = _sample(proxy_dir, idx_dir, docs)
    finally:
        restore()

    # the proxy only observes: identical sampler decisions and bytes
    a, b = dict(stats_plain), dict(stats_wrapped)
    a.pop("elapsed_s"), b.pop("elapsed_s")
    assert a == b

    names = sorted(p.name for p in plain_dir.iterdir())
    assert names == sorted(p.name for p in proxy_dir.iterdir())
    assert len(names) > 0
    for name in names:
        p_plain, p_proxy = plain_dir / name, proxy_dir / name
        if name.endswith(".jsonl.zst") or name.endswith(".dedup.bin"):
            assert p_plain.read_bytes() == p_proxy.read_bytes(), name
        elif name.endswith(".json"):
            assert _drop_timing(p_plain) == _drop_timing(p_proxy), name
        else:
            pytest.fail(f"unexpected output file {name}")
    # at least two shards were rolled, so the identity holds across a
    # shard boundary too
    shards = [n for n in names if n.endswith(".jsonl.zst")]
    assert len(shards) >= 2

    # the reason log: one line per dropped document, per rule
    reasons = [ln for ln in reason_log.read_text(encoding="utf-8").splitlines()
               if ln.strip()]
    assert len(reasons) == stats_wrapped["skipped_contaminated"]
    counts = Counter(reasons)
    assert counts == {"exact_doc": 1, "exact_sentence": 1, "ngram13": 1}

    # cross-check every reason against a direct measure of the same docs
    # (a fresh, unproxied index instance)
    check = corpus.DecontamIndex(idx_dir)
    expected = Counter()
    for doc in docs:
        text = corpus.apply_newline_policy(doc["text"], "en")[0]
        if len(text) < MIN_CHARS:
            continue
        if corpus.nonletter_fraction(text) > 0.25:
            continue
        m = check.measure(text, "en")
        if m["contaminated"]:
            expected[m["reason"]] += 1
    assert expected == counts


def test_update_manifest_reports_the_run(tmp_path):
    tools = _write_tools(tmp_path / "driver")
    wrapped = _load_module(tools / "sample_wrapped.py", "p1_wrapped_man")
    idx_dir = _build_index(tmp_path)
    docs = _docs()
    out_dir = tmp_path / "corpus"
    reason_log = out_dir / "decontam.en.reasons"   # where the driver puts it
    restore = wrapped.install_proxy(str(reason_log))
    try:
        stats = _sample(out_dir, idx_dir, docs)
    finally:
        restore()

    subprocess.run(
        [sys.executable, str(tools / "update_manifest.py"),
         "--out", str(out_dir), "--budget", str(BUDGET),
         "--langs", "en"],
        check=True, capture_output=True, text=True,
        env={"P1_ROOT": str(ROOT), "PATH": "/usr/bin:/bin"},
    )
    manifest = json.loads((out_dir / "MANIFEST.json").read_text())
    assert manifest["budget_chars_per_language"] == BUDGET
    assert manifest["totals"]["languages_total"] == 1
    entry = manifest["languages"][0]
    assert entry["lang"] == "en"
    assert entry["status"] == "done"
    assert entry["consistent"] is True
    assert entry["source"] == "fineweb"
    assert entry["config"] == "sample-10BT"
    assert entry["revision"] == _fineweb_rev()
    assert entry["chars"] == stats["chars"]
    assert entry["documents"] == stats["n_docs_out"]
    assert entry["decontam_dropped"] == {
        "exact_doc": 1, "exact_sentence": 1, "ngram13": 1, "total": 3}
    assert entry["skips_final_invocation"]["contaminated"] == 3
    assert entry["skips_final_invocation"]["short"] == 1
    assert entry["skips_final_invocation"]["junk"] == 1
    assert entry["skips_final_invocation"]["dup"] == 1
    assert len(entry["shards"]) >= 2
    for shard in entry["shards"]:
        assert shard["zst_ok"] is True
        assert shard["first_record_ok"] is True
        assert re.fullmatch(r"[0-9a-f]{64}", shard["sha256"])
