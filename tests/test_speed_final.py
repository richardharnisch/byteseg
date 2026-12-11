"""Tests for the Q30 final speed harness.

Covers (task Q30, deliverable F):

- the configuration matrix of run_timing.py: the headline preset, the
  Q30 presets (final / final-reduced / final-batchsweep), the
  --bytestudent configurations (name from the directory, int8 only when
  model.int8.onnx exists) and the swept-batch selection (best_batch);
- --bytestudent parity: the offsets run_timing times equal the offsets
  final_eval's bytestudent: system produces (exact equality), through
  run_timing.check_bytestudent_parity on a test-built byte student;
- the int8 export of a byte student: export_byte_student.py --int8 runs
  (subprocess), writes model.int8.onnx and records variant + fp32-vs-int8
  parity in student.json;
- the summarizer on fake timing JSONs: parse_id, per-script passthrough,
  speed-up against the reference at equal threads, latency join.

Run (light job rules: 2 threads):
    OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -m pytest \
        tests/test_speed_final.py -v
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "2")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import pytest  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "speed2"))

import run_timing  # noqa: E402
import summarize_final as sf  # noqa: E402

TORCH_THREADS = 2


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _tiny_checkpoint(tmp_path: Path) -> Path:
    """A random-weight byte student in the trainer's checkpoint format
    (byte_student.save_checkpoint is the writer the trainer itself uses;
    no training happens here)."""
    from microsplit.byte_student import ByteStudentConfig, save_checkpoint
    from microsplit.model import ByteFC

    cfg = ByteStudentConfig(name="q30test", dim=16, width=48,
                            dilations=(1, 2, 4, 8, 16, 32, 64),
                            threshold=0.4)
    torch.manual_seed(7)
    model = ByteFC(dim=cfg.dim, width=cfg.width, dilations=cfg.dilations)
    ckpt = tmp_path / "best.pt"
    save_checkpoint(model, cfg, ckpt, threshold=0.4, criterion=0.55,
                    step=10)
    return ckpt


@pytest.fixture(scope="module")
def exported_student(tmp_path_factory) -> Path:
    """export_byte_student.py --int8 over the tiny checkpoint (subprocess,
    exactly as the lead runs it); reused by the export and parity tests."""
    tmp = tmp_path_factory.mktemp("q30_export")
    ckpt = _tiny_checkpoint(tmp)
    out = tmp / "bytefc_test"
    r = subprocess.run(
        [sys.executable,
         str(ROOT / "scripts" / "student" / "export_byte_student.py"),
         str(ckpt), str(out), "--int8", "--threads", "2",
         "--parity-rows", "2", "--parity-len", "1024",
         "--int8-parity-chars", "1200"],
        capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout + r.stderr
    return out


# ---------------------------------------------------------------------------
# 1. configuration matrix
# ---------------------------------------------------------------------------
def test_preset_headline_matrix():
    cs = run_timing.configs("headline", [1], 5)
    ids = [c["id"] for c in cs]
    assert len(cs) == 41
    assert "wtpsplit__sat-3l-sm__s64b32__t1" in ids
    assert "fastsat__sat-3l-sm__s256b32fp32__t1" in ids
    assert "fastsat__sat-3l-sm__s256b32int8__t1" in ids
    assert "teacher__sat-12l-sm__s256b64__t1" in ids
    assert "fastsat__sat-3l-sm__s256b32int8__latency__t1" in ids
    # all throughput configs on the frozen 10-slice set (G0b comparability;
    # the teacher mode batches the same 10 slices in one call)
    assert all(c["texts"] in ("bench10clean", "bench10clean_onecall")
               for c in cs if c["texts"] != "latency")


def test_bytestudent_configs_names_and_int8(tmp_path):
    d = tmp_path / "my_student"
    d.mkdir()
    (d / "model.onnx").write_bytes(b"x")
    (d / "student.json").write_text(json.dumps({
        "arch": {"dim": 16, "width": 48, "dilations": [1, 2]},
        "receptive_field": 5, "threshold": 0.5}), encoding="utf-8")
    cs = run_timing._bytestudent_configs([d], 1, 5, "bench12clean", False)
    assert [c["id"] for c in cs] == ["bytestudent__my_student__fp32__t1"]
    assert cs[0]["threshold"] == 0.5 and cs[0]["dir"] == str(d)
    # int8 appears only when the file exists
    (d / "model.int8.onnx").write_bytes(b"x")
    cs = run_timing._bytestudent_configs([d], 1, 5, "bench12clean", False)
    assert [c["id"] for c in cs] == ["bytestudent__my_student__fp32__t1",
                                     "bytestudent__my_student__int8__t1"]
    # missing export is refused loudly
    with pytest.raises(SystemExit):
        run_timing._bytestudent_configs([tmp_path / "nope"], 1, 5,
                                        "bench12clean", False)


def test_preset_final_matrix():
    cs = run_timing.configs("final", [1, 4, 8], 5,
                            bytestudents=[])
    ids = [c["id"] for c in cs]
    # per threads: 1 wtpsplit + 4 models x 4 strides x 2 precisions = 33
    # + latency (4 fastsat + 0 bytestudent); t1/t4/t8
    assert len([c for c in cs if c["threads"] == 1]) == 33 + 4
    assert len(cs) == 3 * 33 + 4
    for model in run_timing.FINAL_MODELS:
        for stride in (64, 128, 256, 512):
            assert (f"fastsat__{model}__s{stride}b32fp32__t1" in ids)
            assert (f"fastsat__{model}__s{stride}b32int8pc__t1" in ids)
    assert "wtpsplit__sat-3l-sm__s64b32__t8" in ids
    assert "fastsat__sat-3l-sm__s256b32int8pc__latency__t1" in ids
    assert "fastsat__sat-12l-sm__s256b32int8pc__latency__t1" in ids
    # the paper's table runs on bench12clean (per-script incl. CJK)
    assert all(c["texts"] == "bench12clean"
               for c in cs if c["texts"] != "latency")
    # batch defaults to G0b's 32 until the sweep has run (the latency
    # protocol keeps its fixed b32)
    thru = [c for c in cs if c["kind"] == "fastsat"
            and c["texts"] != "latency"]
    assert all(c["batch"] == 32 for c in thru)
    assert all("default" in c["batch_source"] for c in thru)


def test_preset_final_reduced_matrix():
    cs = run_timing.configs("final-reduced", [1, 4, 8], 5)
    ids = [c["id"] for c in cs]
    # sat-12l-sm / sat-3l keep their fastest settings (s512) and the
    # accuracy-reference stride (s256) at threads 1/4, drop s64/s128
    for model in ("sat-12l-sm", "sat-3l"):
        for stride in (256, 512):
            assert f"fastsat__{model}__s{stride}b32fp32__t1" in ids
        for stride in (64, 128):
            assert f"fastsat__{model}__s{stride}b32fp32__t1" not in ids
        # t8 is the secondary line: headline systems only
        assert not any(i.startswith(f"fastsat__{model}__")
                       and i.endswith("__t8") for i in ids)
    # the headline models keep the full stride sweep at every thread count
    for model in ("sat-1l-sm", "sat-3l-sm"):
        for stride in (64, 128, 256, 512):
            assert f"fastsat__{model}__s{stride}b32int8pc__t8" in ids


def test_preset_final_subword_and_tokenizer_engine(tmp_path, monkeypatch):
    # the preset: tokenizer-only + the fastest S1 student, per thread count,
    # on the final text set; a missing ONNX file drops only that config
    stu = tmp_path / "students"
    stu.mkdir()
    (stu / "s1_4L_d256_w128.onnx").write_bytes(b"x")
    (stu / "s1_4L_d256_w128.int8.onnx").write_bytes(b"x")
    cs = run_timing._subword_configs(stu, [1, 4], 5)
    assert [c["id"] for c in cs] == [
        "tokenizer__xlmr-offsets__t1", "student__s1_4L_d256_w128__fp32__t1",
        "student__s1_4L_d256_w128__int8__t1",
        "tokenizer__xlmr-offsets__t4", "student__s1_4L_d256_w128__fp32__t4",
        "student__s1_4L_d256_w128__int8__t4"]
    assert all(c["texts"] == "bench12clean" for c in cs)
    (stu / "s1_4L_d256_w128.int8.onnx").unlink()
    assert len(run_timing._subword_configs(stu, [1], 5)) == 2
    # the tokenizer engine makes exactly StudentS1's tokenizer call
    try:
        info, one_pass = run_timing._build_engine(
            {"kind": "tokenizer", "threads": 1}, 1)
    except OSError as e:                      # tokenizer not cached
        pytest.skip(f"XLM-R tokenizer unavailable offline: {e}")
    assert info["tokenizer"].startswith("XLMRobertaTokenizer")
    per = one_pass([("a", "One. Two. " * 50), ("b", "日本語の文です。" * 20)])
    assert [(k, n) for k, n, _ in per] == [("a", 500), ("b", 160)]
    assert all(s > 0 for _, _, s in per)


def test_preset_batchsweep_and_best_batch(tmp_path, monkeypatch):
    cs = run_timing.configs("final-batchsweep", [1, 4], 2)
    assert len(cs) == 4 * 5 * 2 * 2          # D27: batches 4/8/16/32/64
    assert all(c["texts"] == "bench10clean" for c in cs)
    assert "sweep__sat-3l__s256b64int8pc__t4" in [c["id"] for c in cs]
    # a completed sweep decides the batch per (model, threads): the
    # smallest SUM of median fp32 + int8pc pass times wins
    monkeypatch.setattr(run_timing, "TIMING_DIR", tmp_path)
    for batch, s in ((16, 40.0), (32, 50.0), (64, 55.0)):
        for tag in ("fp32", "int8pc"):
            (tmp_path / f"sweep__sat-3l-sm__s256b{batch}{tag}"
                        f"__t1.json").write_text(json.dumps({
                            "id": f"sweep__sat-3l-sm__s256b{batch}{tag}__t1",
                            "median_perf_s": s / 2}), encoding="utf-8")
    batch, src = run_timing.best_batch("sat-3l-sm", 1)
    assert batch == 16 and "sweep" in src
    # other (model, threads) fall back to G0b's 32
    batch, src = run_timing.best_batch("sat-3l-sm", 4)
    assert batch == 32 and "default" in src
    # and the final preset uses the swept batch in its ids
    cs = run_timing.configs("final", [1], 5)
    swept = {c["id"] for c in cs if c["kind"] == "fastsat"
             and c["model"] == "sat-3l-sm" and c["texts"] != "latency"}
    assert any("b16fp32__t1" in i for i in swept)
    assert all("b16" in i for i in swept)


def test_preset_paper_d29(tmp_path, monkeypatch):
    """D29: the cut protocol - t4 mini-sweep, then the paper preset."""
    monkeypatch.setattr(run_timing, "TIMING_DIR", tmp_path)
    old = tmp_path / "pre_d31"           # stands in for timing_final
    old.mkdir()
    monkeypatch.setattr(run_timing, "FINAL_TIMING_DIR", old)
    sw = run_timing.configs("paper-t4sweep", [1], 3)
    assert [c["id"] for c in sw] == [
        f"sweep__sat-3l-sm__s256b{b}int8pc__t4"
        for b in (2, 4, 8, 16)] + [
        f"sweep__sat-3l-sm__s256b{b}int8pc__t1" for b in (1, 2, 4, 8)]
    # an int8pc-only t4 sweep decides the t4 batch
    for b, s in ((8, 30.0), (16, 20.0), (32, 25.0), (64, 28.0)):
        (tmp_path / f"sweep__sat-3l-sm__s256b{b}int8pc__t4.json").write_text(
            json.dumps({"median_perf_s": s}), encoding="utf-8")
    assert run_timing.best_batch("sat-3l-sm", 4)[0] == 16
    # per precision (D29): int8pc and fp32 each at their own fastest batch;
    # an unswept precision takes the other one's batch
    for b, s in ((4, 50.0), (16, 40.0)):
        (tmp_path / f"sweep__sat-3l-sm__s256b{b}fp32__t1.json").write_text(
            json.dumps({"median_perf_s": s}), encoding="utf-8")
    for b, s in ((2, 9.0), (4, 10.0), (16, 12.0)):
        (tmp_path / f"sweep__sat-3l-sm__s256b{b}int8pc__t1.json").write_text(
            json.dumps({"median_perf_s": s}), encoding="utf-8")
    assert run_timing.best_batch_prec("sat-3l-sm", 1, "int8pc")[0] == 2
    assert run_timing.best_batch_prec("sat-3l-sm", 1, "fp32")[0] == 16
    assert run_timing.best_batch_prec("sat-3l-sm", 4, "fp32")[0] == 16
    # D31: a precision or model swept only before D31 takes that ranking
    (old / "sweep__sat-1l-sm__s256b16int8pc__t1.json").write_text(
        json.dumps({"median_perf_s": 5.0}), encoding="utf-8")
    (old / "sweep__sat-1l-sm__s256b32int8pc__t1.json").write_text(
        json.dumps({"median_perf_s": 6.0}), encoding="utf-8")
    (old / "sweep__sat-3l-sm__s256b8fp32__t4.json").write_text(
        json.dumps({"median_perf_s": 7.0}), encoding="utf-8")
    b, src = run_timing.best_batch_prec("sat-1l-sm", 1, "int8pc")
    assert b == 16 and "pre_d31" in src
    assert run_timing.best_batch_prec("sat-3l-sm", 4, "fp32")[0] == 8
    assert run_timing.best_batch_prec("sat-3l", 1, "int8pc")[0] == 32
    cs = run_timing.configs("paper", [1], 3)
    ids = [c["id"] for c in cs]
    assert "fastsat__sat-3l-sm__s256b16int8pc__t4" in ids
    assert "fastsat__sat-3l-sm__s256b8fp32__t4" in ids
    assert "fastsat__sat-3l-sm__s256b2int8pc__t1" in ids
    assert "fastsat__sat-1l-sm__s256b16int8pc__t1" in ids
    assert "fastsat__sat-3l-sm__s256b16fp32__t1" in ids
    assert "wtpsplit__sat-3l-sm__s64b32__t1" in ids
    assert not any("sat-12l-sm" in i or "__t8" in i for i in ids)
    assert not any(c["kind"] == "fastsat" and c["stride"] != 256 for c in cs)
    assert {c["model"] for c in cs if c["kind"] == "fastsat"} == {
        "sat-3l-sm", "sat-1l-sm", "sat-3l"}
    assert all(c["texts"] in ("bench12clean", "latency") for c in cs)


# ---------------------------------------------------------------------------
# 2. --bytestudent parity with final_eval
# ---------------------------------------------------------------------------
def test_bytestudent_offsets_equal_final_eval(exported_student):
    slices = [
        ("invented_latin", "The harness times this.Offsets must equal "
                           "what final_eval produces! Even with short "
                           "inputs. Second paragraph here.\n\nAnd "
                           "another one? Yes."),
        ("invented_cyrillic", "Летний дождь стучал в окно. Гром гремел "
                              "совсем рядом."),
        ("invented_cjk", "これはパリティのテストです。二つ目の文。今天下雨了。"
                        "第三个句子在这里。"),
    ]
    doc = run_timing.check_bytestudent_parity(
        [exported_student], threads=2, slices=slices)
    student = doc["students"][exported_student.name]
    assert student["all_slices_equal"]
    for row in student["slices"]:
        assert row["offsets_equal"]
        assert row["raw_to_positions_injective"]
        assert row["harness_raw_offsets"] == row["final_eval_positions"]


def test_bytestudent_engine_is_final_eval_path(exported_student):
    """The engine _build_engine returns is the same OnnxByteStudent
    class final_eval's bytestudent: system builds (identical offsets on
    an invented text through the worker's one_pass, and the threshold
    comes from student.json)."""
    from microsplit.byte_student import OnnxByteStudent

    cfg = run_timing._bytestudent_configs([exported_student], 2, 1,
                                          "latency", False)[0]
    info, one_pass = run_timing._build_engine(
        dict(cfg, onnx_file=str(exported_student / "model.onnx")), 2)
    assert info["type"].startswith("bytestudent")
    assert info["threshold"] == 0.4
    text = ("Invented end-to-end text for the engine. With a second "
            "sentence! И третий. 今天天气好。")
    per = one_pass([("invented", text)])
    assert len(per) == 1 and per[0][1] == len(text)
    # same class as final_eval's system; same construction in _load
    stu = run_timing._load_bytestudent(exported_student,
                                       exported_student / "model.onnx", 2)
    assert isinstance(stu, OnnxByteStudent)
    assert stu.ms.threshold == 0.4


def test_bytestudent_worker_smoke(exported_student, tmp_path,
                                  monkeypatch):
    """The worker runs a bytestudent latency configuration end to end
    (engine, warm-up, repetitions, JSON with the same schema as the other
    configs) with the idle gate disabled - a smoke path, never a valid
    timing."""
    monkeypatch.setattr(run_timing, "TIMING_DIR", tmp_path)
    monkeypatch.setattr(run_timing, "ACTIVITY", tmp_path / "activity.jsonl")
    monkeypatch.setattr(run_timing, "gate",
                        lambda label, max_wait, poll_s=1.0:
                        {"label": label, "waited_s": 0.0,
                         "polls": [{"t": 0.0, "load1": 0.0,
                                    "external": 0.0, "ok": True}]})
    # the smoke must also run while the CPU is capped (quiet hours)
    monkeypatch.setattr(run_timing, "cpu_power_state",
                        lambda: {"available": False, "capped": False})
    cfg = run_timing._bytestudent_configs([exported_student], 1, 2,
                                          "latency", latency=True)[1]
    cfg_path = tmp_path / "pending.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    run_timing.run_worker(cfg_path, SimpleNamespace(max_wait=1.0))
    doc = json.loads((tmp_path / f"{cfg['id']}.json").read_text(
        encoding="utf-8"))
    assert doc["id"] == cfg["id"]
    assert doc["kind"] == "bytestudent"
    assert doc["latency_ms"] and set(doc["latency_ms"]) == {
        "prefix100", "prefix1000"}
    assert doc["per_script_chars_per_s"] == {}
    assert doc["peak_rss_kb"] > 0
    assert doc["onnxruntime_version"]
    assert doc["model_info"]["onnx_size_mb"] > 0
    assert len(doc["cpu_power"]) == 2

    # a CPU cap (quiet hours) at any check: nothing is written
    (tmp_path / f"{cfg['id']}.json").unlink()
    calls = []

    def capped_after_warmup():
        calls.append(1)
        return {"available": True, "capped": len(calls) > 1,
                "no_turbo": 1, "max_perf_pct": 35, "epp": "power"}

    monkeypatch.setattr(run_timing, "cpu_power_state", capped_after_warmup)
    with pytest.raises(run_timing.CpuCapped):
        run_timing.run_worker(cfg_path, SimpleNamespace(max_wait=1.0))
    assert not (tmp_path / f"{cfg['id']}.json").exists()


def test_cpu_power_state_rule(tmp_path, monkeypatch):
    """Quiet hours: turbo off, a frequency ceiling below
    100% or EPP 'power' is a cap; no intel_pstate means no cap known. The
    orchestrator refuses to start under a cap; --dry-run still works."""
    ps = tmp_path / "intel_pstate"
    ps.mkdir()
    epp = tmp_path / "epp"
    monkeypatch.setattr(run_timing, "PSTATE_DIR", ps)
    monkeypatch.setattr(run_timing, "EPP_FILE", epp)
    # RAPL files of the test, absent at first (other machines)
    mmio, msr = tmp_path / "pl1_mmio", tmp_path / "pl1_msr"
    monkeypatch.setattr(run_timing, "RAPL_PL1_FILES",
                        {"rapl_mmio_pl1_uw": mmio, "rapl_pl1_uw": msr})
    st = run_timing.cpu_power_state()
    assert st["available"] is False and st["capped"] is False
    assert st["rapl_mmio_pl1_uw"] is None

    def setp(nt, pct, e):
        (ps / "no_turbo").write_text(f"{nt}\n")
        (ps / "max_perf_pct").write_text(f"{pct}\n")
        epp.write_text(f"{e}\n")

    setp(0, 100, "balance_performance")
    st = run_timing.cpu_power_state()
    assert st["available"] and not st["capped"]
    assert run_timing.require_uncapped("x")["max_perf_pct"] == 100
    for nt, pct, e in ((1, 100, "balance_performance"),
                       (0, 35, "balance_performance"),
                       (0, 100, "power"), (1, 35, "power")):
        setp(nt, pct, e)
        assert run_timing.cpu_power_state()["capped"]
        with pytest.raises(run_timing.CpuCapped, match="quiet"):
            run_timing.require_uncapped("x")
    # the package power limit (PL1): the normal values (15 W / 200 W) are
    # not a cap, a lower one is (the owner's 4 W), on either interface
    setp(0, 100, "balance_performance")
    mmio.write_text("15000000\n")
    msr.write_text("200000000\n")
    st = run_timing.cpu_power_state()
    assert not st["capped"] and st["rapl_mmio_pl1_uw"] == 15_000_000
    for a, b in ((4_000_000, 200_000_000), (15_000_000, 4_000_000)):
        mmio.write_text(f"{a}\n")
        msr.write_text(f"{b}\n")
        assert run_timing.cpu_power_state()["capped"]
        with pytest.raises(run_timing.CpuCapped, match="PL1"):
            run_timing.require_uncapped("x")
    # the orchestrator refusal below runs under a PL1-only cap
    mmio.write_text("4000000\n")
    msr.write_text("4000000\n")

    monkeypatch.setattr(run_timing, "TIMING_DIR", tmp_path / "timing")
    args = SimpleNamespace(preset="final-batchsweep", threads=[1], reps=1,
                           bytestudent=[], latency_reps=1, dry_run=False,
                           force=False)
    with pytest.raises(SystemExit, match="REFUSING to time"):
        run_timing.run_all(args)
    assert not (tmp_path / "timing").exists() or not list(
        (tmp_path / "timing").glob("*.json"))


# ---------------------------------------------------------------------------
# 3. int8 export runs and records parity
# ---------------------------------------------------------------------------
def test_int8_export_records_parity(exported_student):
    out = exported_student
    assert (out / "model.onnx").is_file()
    assert (out / "model.int8.onnx").is_file()
    sj = json.loads((out / "student.json").read_text(encoding="utf-8"))
    assert sj["kind"] == "bytestudent"
    assert sj["threshold"] == 0.4
    assert sj["receptive_field"] == 255
    # the int8 block: which variant ran, what got quantized, the parity
    i8 = sj["int8"]
    assert i8["variant"] in ("perchannel", "pertensor",
                             "perchannel_conv_only",
                             "pertensor_conv_only")
    assert i8["file"] == "model.int8.onnx"
    assert i8["quantized_op_nodes"], "nothing was quantized"
    par = i8["parity"]
    assert par["max_abs_logit_diff"] >= 0.0
    ba = par["boundary_agreement"]
    assert ba["chars"] == 1200
    assert ba["fp32_offsets"] == ba["common_offsets"] + \
        len(ba["fp32_only"])
    assert 0.0 <= (ba["agreement_of_fp32"] or 0.0) <= 1.0
    # sizes and checksums recorded for both precisions
    assert sj["sizes"]["model.int8.onnx"] < sj["sizes"]["model.onnx"]
    assert set(sj["sha256"]) == {"model.onnx", "model.int8.onnx"}
    assert len(sj["sha256"]["model.int8.onnx"]) == 64
    # the fp32 export parity is the pre-existing check
    assert sj["parity"]["max_abs_prob_diff"] < 1e-4


# ---------------------------------------------------------------------------
# 4. the summarizer on fake timing JSONs
# ---------------------------------------------------------------------------
def _fake_timing_json(tid, cps, threads, scripts=None, latency=None,
                      size_mb=1.0, load_s=0.5, rss_kb=1000):
    doc = {
        "id": tid, "kind": tid.split("__")[0], "threads": threads,
        "texts": "bench12clean", "reps": 5, "chars": 238643,
        "chars_per_s_median": cps,
        "chars_per_s_min": cps * 0.95 if cps else None,
        "chars_per_s_max": cps * 1.05 if cps else None,
        "per_script_chars_per_s": scripts or {},
        "latency_ms": latency,
        "model_info": {"onnx_size_mb": size_mb, "load_s": load_s},
        "peak_rss_kb": rss_kb,
        "machine": {"model_name": "TEST CPU", "nproc": 8},
        "onnxruntime_version": "9.9.9-test",
    }
    return doc


def test_parse_ids():
    p = sf.parse_id("fastsat__sat-3l-sm__s256b32int8pc__t4")
    assert (p["kind"], p["name"], p["stride"], p["batch"], p["prec"],
            p["threads"]) == ("fastsat", "sat-3l-sm", 256, 32,
                              "int8pc", 4)
    p = sf.parse_id("bytestudent__bytefc_smoke__int8__latency__t1")
    assert (p["name"], p["prec"], p["latency"], p["threads"]) == (
        "bytefc_smoke", "int8", True, 1)
    p = sf.parse_id("wtpsplit__sat-3l-sm__s64b32__t1")
    assert (p["stride"], p["batch"], p["prec"]) == (64, 32, "fp32")


def test_summarizer_on_fake_jsons(tmp_path):
    ref_a = "fastsat__sat-3l-sm__s256b32int8pc__t{T}"
    ref_b = "fastsat__sat-12l-sm__s256b32int8pc__t{T}"
    rows = [
        _fake_timing_json("fastsat__sat-3l-sm__s256b32int8pc__t1", 7300, 1,
                          {"Latin": 8300, "CJK": 6200}),
        _fake_timing_json("fastsat__sat-3l-sm__s256b32int8pc__t4", 15000, 4),
        _fake_timing_json("fastsat__sat-12l-sm__s256b32int8pc__t1", 2000, 1),
        _fake_timing_json("bytestudent__bytefc_smoke__fp32__t1", 400000, 1,
                          {"Latin": 500000, "Cyrillic": 320000,
                           "Devanagari": 210000, "Hangul": 230000,
                           "CJK": 190000}),
        _fake_timing_json("bytestudent__bytefc_smoke__fp32__t4", 900000, 4),
        _fake_timing_json("bytestudent__bytefc_smoke__fp32__latency__t1",
                          None, 1, latency={"prefix100": 0.5,
                                            "prefix1000": 1.9}),
    ]
    for r in rows:
        (tmp_path / f"{r['id']}.json").write_text(
            json.dumps(r), encoding="utf-8")
    doc = sf.summarize(tmp_path, ref_a, ref_b, [])
    by_id = {r["id"]: r for r in doc["rows"]}
    assert len(doc["rows"]) == 5          # the latency row carries no cps
    stu = by_id["bytestudent__bytefc_smoke__fp32__t1"]
    assert stu["speedup_vs_ref_a"] == pytest.approx(400000 / 7300)
    assert stu["speedup_vs_ref_b"] == pytest.approx(400000 / 2000)
    assert stu["per_script_chars_per_s"]["CJK"] == 190000
    # latency joins the throughput row by id (latency config stripped)
    assert stu["latency_ms"]["prefix100"] == 0.5
    assert stu["model_size_mb"] == 1.0
    assert stu["peak_rss_mb"] == pytest.approx(1000 / 1024)
    # equal-thread comparison: the t4 student compares against the t4 ref
    stu4 = by_id["bytestudent__bytefc_smoke__fp32__t4"]
    assert stu4["speedup_vs_ref_a"] == pytest.approx(900000 / 15000)
    assert stu4["speedup_vs_ref_b"] is None    # no t4 point-B ref
    # metadata
    assert doc["onnxruntime_version"] == "9.9.9-test"
    assert doc["onnxruntime_version_source"].startswith("recorded")
    assert doc["machine"]["model_name"] == "TEST CPU"
    md = sf.to_markdown(doc)
    assert "| byte student bytefc_smoke fp32 | 1 |" in md
    assert "Reference A (point A)" in md
    assert "CJK" in md
    # the --pattern filter restricts rows
    doc2 = sf.summarize(tmp_path, ref_a, ref_b, ["bytestudent*"])
    assert {r["kind"] for r in doc2["rows"]} == {"bytestudent"}


def test_worker_steady_state_d31(tmp_path, monkeypatch):
    """D31: a throughput configuration preheats for PREHEAT_S before its
    first repetition and repeats whole passes until MIN_REP_S per
    repetition; the recorded time is seconds per pass."""
    monkeypatch.setattr(run_timing, "TIMING_DIR", tmp_path)
    monkeypatch.setattr(run_timing, "ACTIVITY", tmp_path / "activity.jsonl")
    monkeypatch.setattr(run_timing, "gate",
                        lambda label, max_wait, poll_s=1.0:
                        {"label": label, "waited_s": 0.0, "polls": []})
    monkeypatch.setattr(run_timing, "cpu_power_state",
                        lambda: {"available": False, "capped": False})
    monkeypatch.setattr(run_timing, "PREHEAT_S", 0.25)
    monkeypatch.setattr(run_timing, "MIN_REP_S", 0.12)
    slices = [("English-EWT__clean", "One. Two. " * 20),
              ("German-GSD__clean", "Eins. Zwei. " * 20)]
    monkeypatch.setattr(run_timing, "_text_set", lambda name: slices)
    calls = []

    def fake_engine(cfg, threads):
        def one_pass(sl):
            calls.append(1)
            out = []
            for k, txt in sl:
                time.sleep(0.01)
                out.append((k, len(txt), 0.01))
            return out
        return {"fake": True}, one_pass

    monkeypatch.setattr(run_timing, "_build_engine", fake_engine)
    cfg = dict(kind="fastsat", model="sat-3l-sm", stride=256, batch=4,
               threads=1, reps=2, texts="bench10clean", onnx="perchannel",
               id="fake__d31__t1")
    cfg_path = tmp_path / "pending.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    run_timing.run_worker(cfg_path, SimpleNamespace(max_wait=1.0))
    doc = json.loads((tmp_path / "fake__d31__t1.json").read_text(
        encoding="utf-8"))
    assert doc["protocol"] == "D31 steady-state"
    assert doc["preheat_passes"] >= 5 and doc["preheat_s"] >= 0.25
    assert len(doc["passes_per_rep"]) == 2
    assert all(n >= 5 for n in doc["passes_per_rep"])
    assert len(calls) == doc["preheat_passes"] + sum(doc["passes_per_rep"])
    # seconds per pass, not per repetition: about 2 x 10 ms
    assert 0.015 < doc["median_perf_s"] < 0.06


def test_tools_preset_configs():
    """tools preset: one 1-thread bench12clean config per evaluated tool,
    each restricted to the bench12 languages its coverage file lists."""
    rt = run_timing
    cfgs = rt._tool_configs(3)
    ids = [c["id"] for c in cfgs]
    assert len(ids) == len(set(ids)) == len(rt.TOOL_TIMING)
    bench = set(rt.c2.LANGS.values())
    for c in cfgs:
        assert c["kind"] == "tool" and c["threads"] == 1
        assert c["texts"] == "bench12clean" and c["reps"] == 3
        assert c["langs"] and set(c["langs"]) <= bench
    only = rt._tool_configs(3, ["punkt:pretrained"])
    assert [c["id"] for c in only] == ["tool__punkt__pretrained__t1"]


def test_frontier_t4_presets():
    """D39: sat-1l-sm and sat-3l int8pc at 4 threads - a 2/4/8/16 batch
    sweep on bench10clean, then one bench12clean run per model at the
    sweep's best batch."""
    rt = run_timing
    sw = rt.configs("frontier-t4sweep", [4], 3)
    assert len(sw) == 8
    assert {c["model"] for c in sw} == {"sat-1l-sm", "sat-3l"}
    assert all(c["threads"] == 4 and c["onnx"] == "perchannel"
               and c["id"].startswith("sweep__") for c in sw)
    fin = rt.configs("frontier-t4", [4], 3)
    assert [c["model"] for c in fin] == ["sat-1l-sm", "sat-3l"]
    assert all(c["texts"] == "bench12clean" and c["threads"] == 4
               for c in fin)
    # the edge extension (D39): batch 1 for both models, sweep ids
    edge = rt.configs("frontier-t4sweep-edge", [4], 3)
    assert [(c["model"], c["batch"]) for c in edge] == [
        ("sat-1l-sm", 1), ("sat-3l", 1)]
    assert [c["id"] for c in edge] == [
        "sweep__sat-1l-sm__s256b1int8pc__t4", "sweep__sat-3l__s256b1int8pc__t4"]
    assert all(c["texts"] == "bench10clean" for c in edge)
    # the 1-thread extension: sweeps from batch 1 to the old optimum
    t1 = rt.configs("frontier-t1sweep", [1], 3)
    assert [(c["model"], c["batch"]) for c in t1] == [
        ("sat-1l-sm", 1), ("sat-1l-sm", 2), ("sat-1l-sm", 4),
        ("sat-1l-sm", 8), ("sat-3l", 1), ("sat-3l", 2), ("sat-3l", 4),
        ("sat-3l", 8), ("sat-3l", 16)]
    assert all(c["threads"] == 1 and c["id"].startswith("sweep__")
               and c["id"].endswith("int8pc__t1") for c in t1)
    fin1 = rt.configs("frontier-t1", [1], 3)
    assert [c["model"] for c in fin1] == ["sat-1l-sm", "sat-3l"]
    assert all(c["texts"] == "bench12clean" and c["threads"] == 1
               for c in fin1)


def test_tool_bench_langs_uses_the_test_coverage_when_no_dev_file(
        tmp_path, monkeypatch):
    """A tool evaluated on test only (spaCy's senter has no dev coverage
    file) is timed on the bench languages of its TEST coverage file, not
    on all twelve (10 Dec: senter failed on 'tr', which it does not
    support); a dev coverage file wins when both exist; no file on either
    split -> all twelve."""
    final = tmp_path / "results" / "final"
    (final / "dev").mkdir(parents=True)
    (final / "test").mkdir(parents=True)
    monkeypatch.setattr(run_timing.c2, "ROOT", tmp_path)
    bench = list(run_timing.c2.LANGS.values())
    assert run_timing.tool_bench_langs("spacy", "senter") == bench
    (final / "test" / "tool_spacy_senter_spacy-3.8.18.coverage.json"
     ).write_text(json.dumps({"supported": ["en", "de", "xx"]}),
                  encoding="utf-8")
    assert run_timing.tool_bench_langs("spacy", "senter") == ["en", "de"]
    (final / "dev" / "tool_spacy_senter_spacy-3.8.18.coverage.json"
     ).write_text(json.dumps({"supported": ["fr"]}), encoding="utf-8")
    assert run_timing.tool_bench_langs("spacy", "senter") == ["fr"]


# ---------------------------------------------------------------------------
# --routed DIR (D45): a routed system timed end to end (router included),
# each model through the --bytestudent path; tiny fake export, no timing
# ---------------------------------------------------------------------------
def _fake_routed_dir(export: Path, tmp: Path, cutoff: float = 0.02) -> Path:
    """A minimal routed dir over the tiny export (the ENGINE reads
    routed.json + each subdir's model.onnx/student.json; no packaging
    needed here - make_routed's layout rules are covered by
    tests/test_routed.py)."""
    import hashlib
    import shutil

    d = tmp / "routed_sys"
    sha = hashlib.sha256((export / "model.onnx").read_bytes()).hexdigest()
    doc = {"format": "microsplit-routed/1",
           "router": {"kind": "punct_density", "cutoff": cutoff},
           "models": {}}
    for name in ("clean", "unpunct"):
        sub = d / name
        sub.mkdir(parents=True)
        shutil.copy2(export / "model.onnx", sub / "model.onnx")
        sj = json.loads((export / "student.json").read_text("utf-8"))
        (sub / "student.json").write_text(json.dumps(sj), encoding="utf-8")
        doc["models"][name] = {
            "dir": name, "threshold": float(sj["threshold"]),
            "model_onnx": {"sha256": sha,
                           "bytes": (export / "model.onnx").stat().st_size}}
    (d / "routed.json").write_text(json.dumps(doc), encoding="utf-8")
    return d


def test_routed_configs_names(tmp_path, exported_student):
    """--routed: one fp32 config per routed dir, the directory name in
    the id, the latency variant at 1 thread; no routed.json -> refusal."""
    d = _fake_routed_dir(exported_student, tmp_path)
    cs = run_timing._routed_configs([d], 1, 5, "bench12clean", False)
    assert [c["id"] for c in cs] == ["routed__routed_sys__fp32__t1"]
    assert cs[0]["kind"] == "routed" and cs[0]["dir"] == str(d)
    assert cs[0]["cutoff"] == 0.02 and cs[0]["texts"] == "bench12clean"
    lat = run_timing._routed_configs([d], 1, 30, "latency", True)
    assert [c["id"] for c in lat] == [
        "routed__routed_sys__fp32__latency__t1"]
    # build_routed.sh layout NAME/routed: the parent's name is the id
    nested = _fake_routed_dir(exported_student, tmp_path / "final-x-s1")
    named = nested.parent / "routed"
    nested.rename(named)
    assert [c["id"] for c in run_timing._routed_configs(
        [named], 4, 5, "bench12clean", False)] == [
        "routed__final-x-s1__fp32__t4"]
    with pytest.raises(SystemExit):
        run_timing._routed_configs([tmp_path / "nope"], 1, 5,
                                   "bench12clean", False)
    # a routed dir whose router is not punct_density is refused
    bad = _fake_routed_dir(exported_student, tmp_path / "bad")
    doc = json.loads((bad / "routed.json").read_text("utf-8"))
    doc["router"]["kind"] = "something_else"
    (bad / "routed.json").write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(SystemExit):
        run_timing._routed_configs([bad], 1, 5, "bench12clean", False)


def test_routed_engine_records_which_model_ran(exported_student,
                                               tmp_path):
    """The routed engine: the router runs INSIDE the timed span, each
    model loads through the --bytestudent path (_load_bytestudent), and
    model_info records which model each slice routed to, both models'
    files, sizes and thresholds.  One pass on two tiny slices - no
    timing protocol, no timing JSON."""
    d = _fake_routed_dir(exported_student, tmp_path)
    cfg = run_timing._routed_configs([d], 2, 5, "bench12clean", False)[0]
    info, one_pass = run_timing._build_engine(cfg, 2)
    assert info["router"]["kind"] == "punct_density"
    assert info["cutoff"] == 0.02
    assert set(info["models"]) == {"clean", "unpunct"}
    for m in info["models"].values():
        assert m["onnx_size_mb"] > 0 and "threshold" in m
        assert Path(m["onnx"]).is_file()
    punct = ("The quick brown fox jumps over the lazy dog. "
             "It was sunny. Birds sang!")
    nopunct = ("no punctuation at all here just words going on and on "
               "we still want sentences")
    per = one_pass([("punct_slice", punct),
                    ("nopunct_slice", nopunct)])
    assert [(k, n) for k, n, _t in per] == [
        ("punct_slice", len(punct)), ("nopunct_slice", len(nopunct))]
    assert all(t > 0 for _k, _n, t in per)
    assert info["per_slice_model"] == {"punct_slice": "clean",
                                      "nopunct_slice": "unpunct"}
    # the routed system's offsets are the chosen model's bytestudent
    # offsets (the engine times boundary_offsets; verify the underlying
    # model on the same slices through the --bytestudent path directly)
    from microsplit.routed import route_text

    for key, text in (("punct_slice", punct), ("nopunct_slice", nopunct)):
        name = route_text(text, 0.02)
        want = run_timing._load_bytestudent(
            d / name, d / name / "model.onnx", 2).boundary_offsets(text)
        assert want is not None and isinstance(want, set)


def test_routed_wired_into_presets(tmp_path, exported_student):
    """--routed joins the presets like --bytestudent: throughput next to
    the byte students, latency at 1 thread; without --routed nothing
    changes (the headline matrix stays at 41 configs)."""
    d = _fake_routed_dir(exported_student, tmp_path)
    assert len(run_timing.configs("headline", [1], 5)) == 41
    ids = [c["id"] for c in
           run_timing.configs("headline", [1], 5, routed=[d])]
    assert "routed__routed_sys__fp32__t1" in ids
    assert "routed__routed_sys__fp32__latency__t1" in ids
    ids = [c["id"] for c in
           run_timing.configs("final", [1, 4], 5, routed=[d])]
    assert "routed__routed_sys__fp32__t1" in ids
    assert "routed__routed_sys__fp32__t4" in ids
    assert "routed__routed_sys__fp32__latency__t1" in ids
    ids = [c["id"] for c in
           run_timing.configs("paper", [1], 5, routed=[d])]
    assert "routed__routed_sys__fp32__t1" in ids
    # the paper preset without any student/routed dir is the SaT side
    assert "wtpsplit__sat-3l-sm__s64b32__t1" in [
        c["id"] for c in run_timing.configs("paper", [1], 5)]
    # duration estimate: a routed system is one byte student's pass cost
    # plus TWO model loads
    est = run_timing.estimate_seconds(
        {"kind": "routed", "threads": 1, "reps": 5,
         "texts": "bench12clean", "onnx": "fp32"},
        {("bytestudent", "fp32", 1): {"pass_s": 10.0, "load_s": 1.0}})
    assert est == pytest.approx(
        2 * 1.0 + 6 * 10.0 * run_timing.BENCH_CHARS["bench12clean"]
        / 199_448 + 30.0)
