"""Tests for the corpus build driver (scripts/desktop/build_p1_corpus.sh).

The driver runs scripts/corpus/sample.py through a counting proxy around
DecontamIndex.measure (written by the driver into tools/sample_wrapped.py)
so the manifest can report how many documents each decontamination rule
dropped. These tests prove, on synthetic data only (CPU-light, no
network):

Q20b (committed):
1. --write-tools-only writes the driver's helper tools;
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

Q21 (one corpus build for all 85 languages, parallel samplers):
5. tools/plan.py --plan full resolves all 85 languages with exactly
   microsplit.corpus.tier_budget() budgets (and --plan p1 = D10's 20 x
   100M; --langs/--hplt behave);
6. bad options are rejected (--plan/--jobs/--mem-start-gb/--shard-chars);
7. the scheduler starts the longest budgets first and starts --jobs
   samplers concurrently (start order from the driver's build.log);
8. the start guard: no sampler starts below --mem-start-gb, and after a
   sampler with a real RSS has finished, the threshold is mem-start-gb
   PLUS the largest sampler RSS seen so far, so a further language is
   deferred (a synthetic meminfo drives the guard; no SIGSTOP exists);
9. two concurrent synthetic samplers (--jobs 2, the fixture backend in
   tests/fixtures/fake_sampler.py) write the same bytes per language as
   sequential reference runs, and the manifest reports both done;
10. after a simulated kill (the driver process group is SIGKILLed
   mid-run, leaving a torn shard) a resume run continues every
   unfinished language and the manifest is consistent, with shard and
   dedup bytes identical to the reference;
11. the p1 view's cut lands on a document boundary and holds the
   requested characters within one document (whole documents only).

Run: envs/corpus/bin/python -m pytest tests/test_build_p1_corpus.py -q
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import signal
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from microsplit import corpus  # noqa: E402

DRIVER = ROOT / "scripts" / "desktop" / "build_p1_corpus.sh"
FAKE = ROOT / "tests" / "fixtures" / "fake_sampler.py"
TOOL_NAMES = ("read_state.py", "check_index.py", "check_pins.py",
              "sample_wrapped.py", "update_manifest.py", "plan.py",
              "p1_view.py")
# timing fields that legitimately differ between two runs of the same work
TIMING_KEYS = {"elapsed_s", "closed_at"}
_HAS_ZSTD = importlib.util.find_spec("zstandard") is not None
requires_zstd = pytest.mark.skipif(
    not _HAS_ZSTD, reason="zstandard required (run under envs/corpus)")
P1_LANGS = ("en de fr es ru pl it tr hi ko zh ja th ar fa he el vi fi"
            " ta").split()


def _pin(tools: Path, name: str) -> str:
    """A dataset revision pin exactly as in tools/plan.py (never a copy)."""
    return re.search(
        rf'{name} = "([^"]+)"',
        (tools / "plan.py").read_text(encoding="utf-8")).group(1)


def _fake_module():
    return _load_module(FAKE, "fake_sampler_fixture")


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
        revision=_pin(_write_tools(out_dir.parent / "driver0"), "FINEWEB_REV"),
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


# ------------------------------------------------------------ new helpers --

def _driver_env(tmp_path: Path, idx_dir: Path, mem_kb: int = 16_000_000,
                **extra) -> dict:
    """Environment for a driver run against the synthetic sampler backend
    (tests-only hooks of the driver: MEMINFO_SRC, P1_POLL_S, P1_INDEX,
    P1_SKIP_INDEX_CHECK, P1_SAMPLER_CMD)."""
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(
        f"MemFree: {mem_kb // 2} kB\nMemAvailable: {mem_kb} kB\n",
        encoding="utf-8")
    env = {
        **os.environ,
        "P1_ROOT": str(ROOT),
        "MEMINFO_SRC": str(meminfo),
        "P1_POLL_S": "0.1",
        "P1_SKIP_INDEX_CHECK": "1",
        "P1_INDEX": str(idx_dir),
        "P1_SAMPLER_CMD": str(FAKE),
    }
    env.update({k: str(v) for k, v in extra.items()})
    return env


def _run_driver(tmp_path: Path, out: Path, idx_dir: Path, args: list[str],
                env_extra: dict | None = None, expect_rc: int = 0):
    out.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(
        ["bash", str(DRIVER), "--root", str(ROOT), "--out", str(out), *args],
        env=_driver_env(tmp_path, idx_dir, **(env_extra or {})),
        capture_output=True, text=True, timeout=120,
    )
    assert r.returncode == expect_rc, f"rc={r.returncode}\n{r.stdout}\n{r.stderr}"
    return r


def _wait_for_log(out: Path, needle: str, times: int = 1,
                  timeout: float = 60.0) -> str:
    """Poll the driver's build.log until `needle` appears `times` times
    (the driver's own start-up - venv import check, plan resolution - can
    take tens of seconds on a loaded machine)."""
    deadline = time.monotonic() + timeout
    text = ""
    while time.monotonic() < deadline:
        if (out / "build.log").exists():
            text = (out / "build.log").read_text(encoding="utf-8")
            if text.count(needle) >= times:
                return text
        time.sleep(0.1)
    pytest.fail(f"build.log never showed {needle!r} x{times}:\n{text}")


def _starts(log: str) -> list[tuple[str, int]]:
    return [(m.group(1), int(m.group(2))) for m in re.finditer(
        r"(\S+): START sampler wrapper_pid=\d+ attempt=\d+ budget=(\d+)",
        log)]


def _reasons(out: Path, lang: str) -> Counter:
    p = out / f"decontam.{lang}.reasons"
    return Counter(ln for ln in p.read_text(encoding="utf-8").splitlines()
                   if ln.strip())


def _reference(fake, tmp_path: Path, idx_dir: Path, langs: list[str],
               tools: Path) -> dict:
    """Sequential in-process reference runs of the synthetic streams."""
    refs = {}
    for lang in langs:
        if lang == "en":
            src, cfg = "fineweb", "sample-10BT"
        elif lang == "yo":      # the driver's --hplt yo case
            src, cfg = "hplt", "+".join(corpus.HPLT_CODES[lang])
        else:
            src, cfg = "fw2", corpus.FW2_CONFIG[lang]
        rev = (_pin(tools, "FINEWEB_REV") if src == "fineweb"
               else _pin(tools, "FW2_REV") if src == "fw2"
               else "v3.0-manifest")
        refs[lang] = fake.sample_direct(
            lang, tmp_path / "ref" / lang, idx_dir, BUDGET, SHARD_CHARS,
            src, cfg, rev)
    return refs


def _assert_same_bytes(ref_dir: Path, drv_dir: Path,
                       drop: set[str] = TIMING_KEYS) -> None:
    """Per-language corpus files: driver output == reference output.
    `drop` names the state/sidecar keys that legitimately differ (timing
    fields always; per-invocation counters across a resume - the sampler
    counts the re-streamed prefix as duplicates, not re-measures)."""
    for name in sorted(p.name for p in ref_dir.iterdir()):
        r, d = ref_dir / name, drv_dir / name
        assert d.is_file(), f"driver output missing {name}"
        if name.endswith((".jsonl.zst", ".dedup.bin")):
            assert r.read_bytes() == d.read_bytes(), name
        elif name.endswith(".json"):
            a, b = _drop_timing(r), _drop_timing(d)
            for key in drop:
                a.pop(key, None), b.pop(key, None)
            assert a == b, name
        else:
            pytest.fail(f"unexpected output file {name}")


# state keys that differ between a single reference run and a resumed
# run (per-invocation counters of the FINAL invocation)
RESUME_DROP = TIMING_KEYS | {"accepted", "skipped_dup",
                             "skipped_contaminated"}


# ------------------------------------------------------------- Q20b tests --

def test_driver_writes_tools(tmp_path):
    tools = _write_tools(tmp_path / "driver")
    # sample_wrapped.py must be importable as a module (the proxy entry
    # point) and must NOT run sample.py at import time
    mod = _load_module(tools / "sample_wrapped.py", "p1_wrapped_tools")
    assert callable(mod.install_proxy)
    # the fixture's eval sentences must match this file's (the synthetic
    # index is built from these; the fixture embeds them in its stream)
    fake = _fake_module()
    assert fake.EVAL_SENTENCES == EVAL_SENTENCES


@requires_zstd    # the sampler writes jsonl.zst shards (corpus._require_zstd)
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


@requires_zstd    # the manifest's run needs zst shards (corpus._require_zstd)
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
    assert entry["revision"] == _pin(tools, "FINEWEB_REV")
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


# -------------------------------------------------------------- Q21 tests --

def test_plan_resolves_languages_and_budgets(tmp_path):
    tools = _write_tools(tmp_path / "driver")
    plan = str(tools / "plan.py")

    def run_plan(*args):
        r = subprocess.run([sys.executable, plan, *args],
                           capture_output=True, text=True,
                           env={"P1_ROOT": str(ROOT), "PATH": "/usr/bin:/bin"})
        return r

    # --plan full: all 85 languages, each at microsplit tier_budget()
    r = run_plan("--plan", "full")
    assert r.returncode == 0, r.stderr
    rows = [line.split() for line in r.stdout.strip().splitlines()]
    assert [row[0] for row in rows] == corpus.SAT_LANGUAGES
    assert len(rows) == 85
    for lang, budget, src, cfg, rev in rows:
        assert int(budget) == corpus.tier_budget(lang), lang
        if lang == "en":
            assert (src, cfg) == ("fineweb", "sample-10BT")
        else:
            assert (src, cfg) == ("fw2", corpus.FW2_CONFIG[lang])
        assert rev == _pin(tools, "FINEWEB_REV" if lang == "en" else "FW2_REV")
    for tier, want in (("high", 200_000_000), ("mid", 100_000_000),
                       ("low", 50_000_000)):
        langs = [l for l in corpus.SAT_LANGUAGES if corpus.TIERS[l] == tier]
        assert langs and all(int(next(
            r2[1] for r2 in rows if r2[0] == l)) == want for l in langs)

    # --plan p1: D10's 20 Phase-1 languages, 100M each, in D10 order
    r = run_plan("--plan", "p1")
    assert r.returncode == 0, r.stderr
    rows = [line.split() for line in r.stdout.strip().splitlines()]
    assert [row[0] for row in rows] == P1_LANGS
    assert all(int(row[1]) == 100_000_000 for row in rows)

    # --langs restricts (order kept); --hplt switches the source map
    r = run_plan("--plan", "full", "--langs", "yo,en,ta", "--hplt", "yo")
    assert r.returncode == 0, r.stderr
    rows = [line.split() for line in r.stdout.strip().splitlines()]
    assert [(row[0], row[2]) for row in rows] \
        == [("yo", "hplt"), ("en", "fineweb"), ("ta", "fw2")]
    assert rows[0][3] == "+".join(corpus.HPLT_CODES["yo"])
    assert rows[0][4] == "v3.0-manifest"
    # en has no HPLT source; unknown languages are rejected
    assert run_plan("--plan", "full", "--hplt", "en").returncode != 0
    assert run_plan("--plan", "full", "--langs", "xx").returncode != 0
    # the Phase-1 list for the p1-view tool
    r = run_plan("--print-p1-langs")
    assert r.returncode == 0 and r.stdout.split() == P1_LANGS


def test_driver_rejects_bad_options(tmp_path):
    for bad in (["--plan", "bogus"], ["--jobs", "0"], ["--jobs", "x"],
                ["--mem-start-gb", "abc"], ["--mem-start-gb", ""],
                ["--shard-chars", "0"], ["--chars", "ten"]):
        r = subprocess.run(["bash", str(DRIVER), *bad],
                           capture_output=True, text=True)
        assert r.returncode == 2, bad
        assert "usage:" in r.stderr or "invalid" in r.stderr


def test_scheduler_starts_longest_budgets_first(tmp_path):
    idx_dir = _build_index(tmp_path)
    out = tmp_path / "out"
    _run_driver(tmp_path, out, idx_dir,
                ["--plan", "full", "--langs", "yo,en,ta", "--jobs", "2"],
                env_extra={"P1_FAKE_CAP": "3000"})
    log = (out / "build.log").read_text(encoding="utf-8")
    # start order is longest budget first (en 200M, ta 100M, yo 50M),
    # not the --langs order, and the first two overlap under --jobs 2
    assert _starts(log) == [("en", 200_000_000), ("ta", 100_000_000),
                            ("yo", 50_000_000)]
    first_finish = log.index("FINISH sampler")
    assert log.index("en: START") < first_finish
    assert log.index("ta: START") < first_finish
    # capped budgets end "done" below the requested tier budget: the
    # driver stops each language with evidence and continues
    for lang in ("en", "ta", "yo"):
        assert (out / "logs" / f"{lang}.status").is_file()
    manifest = json.loads((out / "MANIFEST.json").read_text())
    assert manifest["budgets"] == {"en": 200_000_000, "ta": 100_000_000,
                                   "yo": 50_000_000}
    by_lang = {e["lang"]: e for e in manifest["languages"]}
    assert all(e["status"] == "error" and e["consistent"] is False
               for e in by_lang.values())
    # every start/finish line carries a UTC timestamp
    for line in log.splitlines():
        if "START sampler" in line or "FINISH sampler" in line:
            assert re.match(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z ", line)
            if "FINISH" in line:
                assert "peak_rss_kb=" in line


def test_start_guard_defers_new_samplers(tmp_path):
    idx_dir = _build_index(tmp_path)

    # phase A: below --mem-start-gb (default 1.5 GB) from the start ->
    # nothing is ever started (a synthetic meminfo drives the guard)
    out = tmp_path / "low"
    proc = subprocess.Popen(
        ["bash", str(DRIVER), "--root", str(ROOT), "--out", str(out),
         "--plan", "full", "--langs", "ku,ha", "--jobs", "2"],
        env=_driver_env(tmp_path, idx_dir, mem_kb=800_000),
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        start_new_session=True)
    try:
        log = _wait_for_log(out, "DEFERRED start (memory)")
        assert "START sampler" not in log
        assert "ku: DEFERRED start (memory)" in log
    finally:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=10)
    assert "START sampler" not in (out / "build.log").read_text()

    # phase B: mem 1.6 GB > 1.5 GB lets two samplers start, but after a
    # sampler with a real RSS has finished, the threshold is
    # mem-start-gb + largest sampler RSS seen so far, so the third
    # language is deferred
    out = tmp_path / "mid"
    proc = subprocess.Popen(
        ["bash", str(DRIVER), "--root", str(ROOT), "--out", str(out),
         "--plan", "full", "--langs", "ku,ha,jv", "--jobs", "2",
         "--chars", "3000", "--shard-chars", "1500"],
        env=_driver_env(tmp_path, idx_dir, mem_kb=1_600_000,
                        P1_FAKE_RSS_MB="200", P1_FAKE_SLOW_S="0.3"),
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        start_new_session=True)
    try:
        log = _wait_for_log(out, "FINISH sampler", times=2)
        assert [l for l, _ in _starts(log)] == ["ku", "ha"]
        for line in log.splitlines():
            if "FINISH sampler" in line:
                assert int(re.search(r"peak_rss_kb=(\d+)", line)
                           .group(1)) >= 100_000
        log = _wait_for_log(out, "jv: DEFERRED start (memory)")
        assert _starts(log) == [("ku", 3_000), ("ha", 3_000)]
        assert "jv: START" not in log
        # the guard line states the rule it applied
        assert re.search(
            r"jv: DEFERRED start \(memory\): MemAvailable 1600000 kB <= "
            r"guard \d+ kB \(mem-start 1.5 GB \+ max sampler RSS \d+ kB",
            log)
    finally:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=10)
    # running samplers are never signalled: no SIGSTOP/SIGCONT anywhere
    # (comments may mention the dropped mechanism; code may not)
    driver_code = re.sub(r"#[^\n]*", "",
                         DRIVER.read_text(encoding="utf-8"))
    assert "SIGSTOP" not in driver_code and "SIGCONT" not in driver_code
    assert "kill -STOP" not in driver_code and "kill -CONT" not in driver_code


@requires_zstd
def test_concurrent_jobs_match_sequential_bytes(tmp_path):
    idx_dir = _build_index(tmp_path)
    tools = _write_tools(tmp_path / "driver")
    fake = _fake_module()
    langs = ["af", "be"]
    refs = _reference(fake, tmp_path, idx_dir, langs, tools)

    out = tmp_path / "out"
    _run_driver(tmp_path, out, idx_dir,
                ["--plan", "full", "--langs", "af,be", "--chars",
                 str(BUDGET), "--shard-chars", str(SHARD_CHARS),
                 "--jobs", "2", "--p1-view", str(out / "p1view")],
                env_extra={"P1_FAKE_SLOW_S": "0.8"})

    # both samplers ran concurrently (both started before either ended)
    log = (out / "build.log").read_text(encoding="utf-8")
    assert [l for l, _ in _starts(log)] == ["af", "be"]
    first_finish = log.index("FINISH sampler")
    assert log.index("af: START") < first_finish
    assert log.index("be: START") < first_finish

    # per language, the concurrent run's bytes equal the sequential run
    for lang in langs:
        _assert_same_bytes(tmp_path / "ref" / lang, out)
        state = json.loads((out / f"state.{lang}.fw2.json").read_text())
        assert state["chars"] == refs[lang]["chars"]
        assert state["n_docs_out"] == refs[lang]["n_docs_out"]
        assert _reasons(out, lang) == \
            {"exact_sentence": 1, "ngram13": 1, "exact_doc": 1}

    manifest = json.loads((out / "MANIFEST.json").read_text())
    assert manifest["budgets"] == {lang: BUDGET for lang in langs}
    assert manifest["budget_chars_per_language"] == BUDGET
    by_lang = {e["lang"]: e for e in manifest["languages"]}
    for lang in langs:
        e = by_lang[lang]
        assert e["status"] == "done" and e["consistent"] is True
        assert e["chars"] == refs[lang]["chars"]
        assert e["peak_rss_kb"] > 0
        assert e["chars_per_s"] > 0
        assert e["source"] == "fw2" and e["config"] == \
            corpus.FW2_CONFIG[lang]
        assert e["revision"] == _pin(tools, "FW2_REV")
    # the p1 view was written; af/be are not Phase-1 languages, so all
    # 20 Phase-1 languages are listed as absent
    view = json.loads((out / "p1view" / "p1_view.json").read_text())
    assert view["totals"]["languages_present"] == 0
    assert sorted(view["languages"]) == sorted(P1_LANGS)


@requires_zstd
def test_resume_after_kill_continues_unfinished_languages(tmp_path):
    idx_dir = _build_index(tmp_path)
    tools = _write_tools(tmp_path / "driver")
    fake = _fake_module()
    langs = ["af", "be", "yo"]
    refs = _reference(fake, tmp_path, idx_dir, langs, tools)

    args = ["--plan", "full", "--langs", "af,be,yo", "--hplt", "yo",
            "--chars", str(BUDGET), "--shard-chars", str(SHARD_CHARS),
            "--jobs", "2"]

    # run 1: killed mid-run while both samplers are paused inside their
    # second shard (a torn shard + closed shard per language is the
    # resume case the sampler's crash recovery handles)
    out = tmp_path / "out"
    env = _driver_env(tmp_path, idx_dir,
                      P1_FAKE_SLOW_S="0.2", P1_FAKE_PAUSE_AFTER="12",
                      P1_FAKE_PAUSE_S="4")
    out.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        ["bash", str(DRIVER), "--root", str(ROOT), "--out", str(out), *args],
        env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        start_new_session=True)
    log = _wait_for_log(out, "START sampler", times=2)
    assert [l for l, _ in _starts(log)] == ["af", "be"]
    time.sleep(0.5)                      # inside the 4 s pause window
    os.killpg(proc.pid, signal.SIGKILL)  # our own process group only
    proc.wait(timeout=10)
    # the kill left no manifest yet
    assert not (out / "MANIFEST.json").exists()

    # run 2: the same command resumes - af and be resume mid-stream (the
    # torn shard is discarded and rebuilt identically), yo is sampled
    _run_driver(tmp_path, out, idx_dir, args)

    for lang in langs:
        _assert_same_bytes(tmp_path / "ref" / lang, out, drop=RESUME_DROP)
        assert _reasons(out, lang) == \
            {"exact_sentence": 1, "ngram13": 1, "exact_doc": 1}

    manifest = json.loads((out / "MANIFEST.json").read_text())
    by_lang = {e["lang"]: e for e in manifest["languages"]}
    assert manifest["totals"]["languages_done"] == 3
    for lang in langs:
        e = by_lang[lang]
        assert e["status"] == "done", e
        assert e["consistent"] is True, e
        assert e["chars"] == refs[lang]["chars"]
        assert e["documents"] == refs[lang]["n_docs_out"]
        assert e["decontam_dropped"]["total"] == 3
        # the kill left one unreaped invocation (no invocation line); the
        # resumed one is recorded with rc, wall and peak RSS
        lines = (out / "logs" / f"{lang}.invocations").read_text().strip()
        assert "rc=0" in lines and "peak_rss_kb=" in lines
    assert by_lang["yo"]["source"] == "hplt"
    assert by_lang["yo"]["config"] == "+".join(corpus.HPLT_CODES["yo"])
    assert by_lang["yo"]["revision"] == "v3.0-manifest"
    assert by_lang["af"]["source"] == "fw2"


@requires_zstd
def test_p1_view_cut_is_document_boundary(tmp_path):
    idx_dir = _build_index(tmp_path)
    tools = _write_tools(tmp_path / "driver")
    fake = _fake_module()
    out = tmp_path / "corpus"
    stats = fake.sample_direct("en", out, idx_dir, BUDGET, SHARD_CHARS,
                               "fineweb", "sample-10BT",
                               _pin(tools, "FINEWEB_REV"))

    view_file = tmp_path / "view" / "p1_view.json"

    def build_view(chars: str, extra=()):
        subprocess.run(
            [sys.executable, str(tools / "p1_view.py"), "--corpus",
             str(out), "--out", str(view_file), "--chars", chars,
             "--langs", "en", *extra],
            check=True, capture_output=True, text=True,
            env={"P1_ROOT": str(ROOT), "PATH": "/usr/bin:/bin"})

    def selected(entry) -> list[dict]:
        docs = []
        for s in entry["shards"]:
            taken = 0
            for _, rec in corpus.iter_jsonl_zst(out / s["file"]):
                if taken >= s["docs_view"]:
                    break
                docs.append(rec)
                taken += 1
        return docs

    # cut inside the corpus: whole documents only, within one document
    # of the requested characters
    build_view("1300")
    view = json.loads(view_file.read_text())
    entry = view["languages"]["en"]
    assert entry["complete"] is True
    assert entry["source"] == "fineweb" and entry["config"] == "sample-10BT"
    docs = selected(entry)
    assert len(docs) == entry["docs_view"]
    assert sum(d["n"] for d in docs) == entry["chars_view"]
    assert entry["chars_view"] >= 1300
    assert entry["chars_view"] - docs[-1]["n"] < 1300    # within one document
    assert entry["shards"][0]["docs_view"] < entry["shards"][0]["docs_total"]
    for s in entry["shards"]:
        assert s["docs_view"] <= s["docs_total"]

    # request beyond the corpus: everything, marked incomplete
    build_view("100000")
    view = json.loads(view_file.read_text())
    entry = view["languages"]["en"]
    assert entry["complete"] is False
    assert entry["chars_view"] == stats["chars"]
    docs = selected(entry)
    assert sum(d["n"] for d in docs) == stats["chars"]
    all_ids = []
    for shard in sorted(out.glob("en.fineweb-*.jsonl.zst")):
        if Path(str(shard) + ".json").exists():   # closed shards only
            for _, rec in corpus.iter_jsonl_zst(shard):
                all_ids.append(rec["id"])
    assert [d["id"] for d in docs] == all_ids
    # a non-Phase-1 language is refused
    r = subprocess.run(
        [sys.executable, str(tools / "p1_view.py"), "--corpus", str(out),
         "--out", str(view_file), "--langs", "yo"],
        capture_output=True, text=True,
        env={"P1_ROOT": str(ROOT), "PATH": "/usr/bin:/bin"})
    assert r.returncode != 0


# --------------------------------------------- Q22: PINS.sha256 (R2 minor 6) --

MERGED_ARRAYS = ("merged.ngrams.npy", "merged.sent.npy", "merged.doc.npy")


def _write_pins(idx_dir: Path, wrong: str | None = None,
                drop: str | None = None) -> Path:
    """Write a PINS.sha256 in sha256sum format into the index dir."""
    import hashlib

    lines = []
    for name in MERGED_ARRAYS:
        if name == drop:
            continue
        h = hashlib.sha256((idx_dir / name).read_bytes()).hexdigest()
        if name == wrong:
            h = "0" * 64
        lines.append(f"{h}  {name}")
    pins = idx_dir / "PINS.sha256"
    pins.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return pins


def test_check_pins_tool(tmp_path):
    """tools/check_pins.py verifies all three merged arrays against the
    pin file: missing entry, wrong digest and tampered file all fail;
    the matching pin file passes."""
    tools = _write_tools(tmp_path / "driver")
    idx_dir = _build_index(tmp_path)
    pins = _write_pins(idx_dir)
    r = subprocess.run(
        [sys.executable, str(tools / "check_pins.py"), str(idx_dir),
         str(pins)], capture_output=True, text=True,
        env={"P1_ROOT": str(ROOT), "PATH": "/usr/bin:/bin"})
    assert r.returncode == 0, r.stdout
    assert "all three merged arrays match" in r.stdout

    for wrong, drop, tamper in ((MERGED_ARRAYS[0], None, None),
                                (None, MERGED_ARRAYS[0], None),
                                (None, None, MERGED_ARRAYS[0])):
        good = (idx_dir / MERGED_ARRAYS[0]).read_bytes()
        try:
            if tamper:
                # pin the good file, THEN tamper the array on disk
                _write_pins(idx_dir)
                (idx_dir / tamper).write_bytes(good + b"\x00" * 8)
            else:
                _write_pins(idx_dir, wrong=wrong, drop=drop)
            r = subprocess.run(
                [sys.executable, str(tools / "check_pins.py"),
                 str(idx_dir), str(pins)],
                capture_output=True, text=True,
                env={"P1_ROOT": str(ROOT), "PATH": "/usr/bin:/bin"})
            assert r.returncode == 1, (wrong, drop, tamper, r.stdout)
            assert "problem(s)" in r.stdout
        finally:
            (idx_dir / MERGED_ARRAYS[0]).write_bytes(good)
    _write_pins(idx_dir)     # restore for other users of the fixture


def test_driver_refuses_unpinned_index(tmp_path):
    """R2 minor 6: the driver refuses to sample when PINS.sha256 is
    missing, and when the pinned sha256 of any of the three merged
    arrays does not match; a matching pin file lets the build proceed
    end to end."""
    idx_dir = _build_index(tmp_path)
    common = ["--plan", "full", "--langs", "ku", "--chars", "3000",
              "--shard-chars", "1500", "--jobs", "1"]

    # 1. missing pin file: fatal before any sampler starts
    out = tmp_path / "nopins"
    r = _run_driver(tmp_path, out, idx_dir, common,
                    env_extra={"P1_SKIP_INDEX_CHECK": "0"}, expect_rc=1)
    log = (out / "build.log").read_text(encoding="utf-8")
    assert "PINS.sha256 is missing" in log
    assert "START sampler" not in log
    assert not (out / "state.ku.fw2.json").exists()

    # 2. a mismatching pin: retried, then fatal (no sampling)
    _write_pins(idx_dir, wrong=MERGED_ARRAYS[0])
    out = tmp_path / "badpins"
    r = _run_driver(tmp_path, out, idx_dir, common,
                    env_extra={"P1_SKIP_INDEX_CHECK": "0",
                               "P1_PIN_RETRY_S": "0.05",
                               "P1_PIN_MAX_TRIES": "2"}, expect_rc=1)
    log = (out / "build.log").read_text(encoding="utf-8")
    assert "refusing to sample" in log and "after 2 checks" in log
    assert "START sampler" not in log

    # 3. a pin file missing the n-gram entry: refused (the n-gram
    #    array is the main protection)
    _write_pins(idx_dir, drop=MERGED_ARRAYS[0])
    out = tmp_path / "shortpins"
    r = _run_driver(tmp_path, out, idx_dir, common,
                    env_extra={"P1_SKIP_INDEX_CHECK": "0",
                               "P1_PIN_RETRY_S": "0.05",
                               "P1_PIN_MAX_TRIES": "1"}, expect_rc=1)
    log = (out / "build.log").read_text(encoding="utf-8")
    assert "refusing to sample" in log and "after 1 checks" in log
    assert "START sampler" not in log

    # 4. matching pins: the build proceeds and the manifest records them
    import hashlib

    _write_pins(idx_dir)
    out = tmp_path / "goodpins"
    _run_driver(tmp_path, out, idx_dir, common,
                env_extra={"P1_SKIP_INDEX_CHECK": "0",
                           "P1_MIN_NGRAMS": "1"})
    log = (out / "build.log").read_text(encoding="utf-8")
    assert "index verified against PINS.sha256" in log
    assert "START sampler" in log and "ku: complete" in log
    manifest = json.loads((out / "MANIFEST.json").read_text())
    entry = manifest["languages"][0]
    assert entry["lang"] == "ku" and entry["status"] == "done"
    block = manifest["decontam_index"]
    assert block["pins"].endswith("PINS.sha256")
    for name in MERGED_ARRAYS:
        want = hashlib.sha256((idx_dir / name).read_bytes()).hexdigest()
        key = name.removesuffix(".npy").replace(".", "_") + "_sha256"
        assert block[key] == want, key
    assert block["index_bytes"] > 0
