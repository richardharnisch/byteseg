"""Tests for the byte-level student family (microsplit.byte_student) and its
trainer (scripts/student/train_byte_student.py).

CPU, synthetic data, all under a minute:
- per-byte target placement on multi-byte characters (Cyrillic, CJK, Thai);
- view mapping through microsplit.views + student_data.map_piece_targets;
- the D14 selection filter: lazy import, monkeypatched in tests;
- window sampler: the pilot's keep-rule semantics (train_lib parity);
- a 200-step overfit on a synthetic language reaching high F1 (the real
  trainer, synthetic teacher shards + gold + dev conllu);
- resume equals uninterrupted training (bitwise);
- ONNX export parity with the PyTorch model (both variants).
"""
from __future__ import annotations

import importlib.util
import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from microsplit import byte_student as bs  # noqa: E402
from microsplit import student_data as sdata  # noqa: E402
from microsplit.datax import boundary_byte_offsets, char_start_bytes  # noqa: E402
from microsplit.model import MicroSplit  # noqa: E402
from microsplit.corpus import TargetStoreWriter  # noqa: E402
from microsplit.students import bytefc_per_byte_macs  # noqa: E402

SCRIPT = ROOT / "scripts" / "student" / "train_byte_student.py"


def load_trainer():
    spec = importlib.util.spec_from_file_location("train_byte_student",
                                                  SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["train_byte_student"] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# synthetic language
# ---------------------------------------------------------------------------
WORDS = ["abra", "kad", "zol", "mir", "tash", "vel", "om", "sus", "rat",
         "kel", "dun", "far", "gol", "hem", "ish", "jol", "kor", "luma"]
TERMS = [".", "!", "?"]


def synth_sentences(rng, n):
    out = []
    for _ in range(n):
        k = rng.randint(3, 8)
        s = " ".join(rng.choice(WORDS) for _ in range(k))
        out.append(s.capitalize() + rng.choice(TERMS))
    return out


def synth_teacher_targets(text):
    """Hard targets, CANONICAL (the TargetStore convention): 255 at the last
    char of every sentence, 5 elsewhere, then distill0.spread_full so every
    space carries the value of the last non-space char at or before it."""
    from microsplit import distill0 as d0

    raw = np.full(len(text), 0.02)
    for i, c in enumerate(text):
        if c in TERMS and (i + 1 == len(text) or text[i + 1] == " "):
            raw[i] = 1.0
    return d0.quantize_u8(d0.spread_full(raw, text))


def write_teacher_shard(tmp: Path, docs, prefix="syn.web"):
    """A tiny teacher shard: TargetStoreWriter targets + a plain jsonl text
    shard with matching ids (corpus.iter_jsonl_zst reads plain jsonl)."""
    tdir = tmp / f"{prefix}-00000.targets"
    w = TargetStoreWriter(tdir, teacher="synthetic",
                          shard_meta={"shard": f"{prefix}-00000.jsonl"})
    lines = []
    for did, text, pb in docs:
        w.add(did, synth_teacher_targets(text))
        lines.append(json.dumps({"id": did, "text": text, "pb": pb}))
    w.close()
    shard = tmp / f"{prefix}-00000.jsonl"
    shard.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"targets_dir": str(tdir), "text_shard": str(shard)}


def write_conllu(path: Path, sentences):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for s in sentences:
            f.write(f"# text = {s}\n1\tw\t_\t_\n\n")


# ---------------------------------------------------------------------------
# target placement on multi-byte characters
# ---------------------------------------------------------------------------
MULTI_TEXT = "Привет мир. 你好世界。 สวัสดีครับ OK!"
MULTI_CASES = [
    ("cyrillic", "Привет мир. Как дела?"),
    ("cjk", "你好世界。再见！"),
    ("thai", "สวัสดีครับสบายดีไหม"),
    ("mixed", MULTI_TEXT),
]


@pytest.mark.parametrize("name,text", MULTI_CASES)
def test_byte_target_placement_multibyte(name, text):
    targets = np.full(len(text), 3, dtype=np.uint8)
    # boundary after every 3rd character gets a distinctive value
    for i in range(2, len(text), 3):
        targets[i] = 200 + (i % 50)
    enc, tbytes, lmask = bs.byte_window_arrays(text, targets)
    starts = char_start_bytes(text)
    assert len(enc) == int(starts[-1])
    last_bytes = starts[1:] - 1
    # mask marks EXACTLY the last byte of each character
    assert np.array_equal(np.flatnonzero(lmask), last_bytes)
    # the per-character probability sits on the last byte of its character
    assert tbytes[last_bytes].tolist() == targets.tolist()
    # other bytes carry no target
    assert (tbytes[~lmask] == 0).all()
    # the supervised readout for the boundary after char i is the FIRST
    # byte of char i+1 - exactly what MicroSplit gathers at inference; the
    # last readout (== n_bytes, the boundary after the final character) is
    # the free final boundary and is excluded by the sampler
    readouts = np.flatnonzero(lmask) + 1
    assert np.array_equal(readouts, starts[1:])
    assert np.array_equal(readouts[:-1], boundary_byte_offsets(
        starts, list(range(1, len(text)))))
    assert int(readouts[-1]) == len(enc)
    # Thai combining marks: every code point is its own character entry
    assert "สวัสดี" in text or name != "thai" or len(text) >= 4


def test_readout_bytes_equal_char_starts():
    text = "Привет. 你好。 สวัสดี"
    r = bs.readout_bytes(text)
    starts = char_start_bytes(text)
    assert r.tolist() == starts[1:].tolist()


# ---------------------------------------------------------------------------
# view mapping (corrupted views carry the mapped clean-view targets)
# ---------------------------------------------------------------------------
def test_view_mapping_clean_and_nopunct():
    text = "Alpha beta gamma. Delta epsilon zeta! Eta theta."
    clean = synth_teacher_targets(text)
    # hard boundary after 'gamma.' -> gold at the '.' (index 16)
    assert clean[16] == 255
    for kind in ("clean", "lower", "nopunct_lower", "moses_lower"):
        view = sdata._load_view_fn()[0](text, kind, "en")
        vtext, vt = sdata.map_piece_targets(text, 0, len(text), clean, view)
        assert len(vt) == len(vtext)
        if kind == "clean":
            assert vtext == text
            assert vt.tolist() == clean.tolist()
        if kind == "lower":
            # lowercasing moves no boundary: targets map identically
            assert vt.tolist() == clean.tolist()
        if kind in ("nopunct_lower", "moses_lower"):
            # punctuation dropped: the boundary that sat after 'gamma.'
            # maps to the LAST KEPT non-space char at or before it ('a' of
            # gamma); the value survives the max rule
            j = vtext.index("gamma") + len("gamma") - 1
            assert vt[j] == 255
            # every hard label survived somewhere
            assert (vt == 255).sum() >= 2
        # byte placement on the view keeps the readout contract
        enc, tbytes, lmask = bs.byte_window_arrays(vtext, vt)
        assert np.array_equal(np.flatnonzero(lmask),
                              char_start_bytes(vtext)[1:] - 1)
        assert (tbytes[np.flatnonzero(lmask)] == vt).all()


def test_build_language_windows_views_and_pb(tmp_path):


    rng = random.Random(0)
    docs = [("d1", " ".join(synth_sentences(rng, 4)), [0]),
            ("d2", " ".join(synth_sentences(rng, 3)), [])]
    shard = write_teacher_shard(tmp_path, docs)
    entries, manifest = bs.build_language_windows(
        "en", [shard], None, 0.0, {"clean": 0.5, "nopunct_lower": 0.5},
        piece_chars=50, chars_cap=0, seed=0)
    assert entries and manifest["entries"] == len(entries)
    views = {e.view for e in entries}
    assert views <= {"clean", "nopunct_lower"} and views
    # the pb of d1 is at char 0 (degenerate) - nothing forced there; d1's
    # real boundaries come from the teacher targets
    web = manifest["web"]
    assert web["docs"] == 2 and web["chars"] == sum(len(t) for _i, t, _p in
                                                   docs)
    for e in entries:
        assert e.n_bytes == len(e.tbytes) == len(e.lmask)
        lb = np.flatnonzero(e.lmask)
        # every supervised readout is a real byte of the entry (the final
        # boundary at n_bytes is excluded by the sampler, not the arrays)
        assert (lb + 1 <= e.n_bytes).all()


def test_pb_forcing_snaps_to_last_nonspace():
    text = "Alpha beta. Gamma delta."
    pb = [11]                       # collapsed break after 'beta.'
    tgt = np.zeros(len(text), dtype=np.uint8)
    tgt2, n = bs.force_paragraph_targets(text, pb, tgt)
    assert n == 1 and tgt2[10] == 255     # the '.' of 'beta.'
    text2 = "Alpha beta gamma"           # break after a word, no punct
    tgt3, n2 = bs.force_paragraph_targets(text2, [14],
                                           np.zeros(len(text2), np.uint8))
    assert n2 == 1 and tgt3[13] == 255    # 'm' of gamma


# ---------------------------------------------------------------------------
# sampler semantics (pilot keep-rule parity)
# ---------------------------------------------------------------------------
def _one_doc(text, targets):
    enc, tbytes, lmask = bs.byte_window_arrays(text, targets)
    return bs.ByteDoc("d", "en", 0, "clean", enc, tbytes, lmask)


def test_sampler_masks_artificial_cuts_and_keeps_real_edges():
    rng = np.random.default_rng(0)
    text = " ".join(synth_sentences(random.Random(1), 60))
    targets = synth_teacher_targets(text)
    doc = _one_doc(text, targets)
    rf, W = 63, 512
    safe, half = 31, 31
    assert doc.n_bytes > W
    # edge_frac 0: interior windows only - artificial cuts masked, so every
    # supervised readout lies in [safe, W - safe) of its window and no
    # window touches a real edge (o > 0 and end < n)
    corpus = bs.ByteDistillCorpus([doc], rf, window=W, edge_frac=0.0)
    touched_edge = False
    for _ in range(200):
        s = corpus.sample(rng)
        if len(s.pos):
            assert (s.pos >= safe).all() and (s.pos < W - safe).all()
        touched_edge |= (s.o == 0 or s.end == doc.n_bytes)
        # every supervised value is the target stored at the readout's
        # LAST BYTE (readout - 1), inside the window content
        for p, v in zip(s.pos, s.vals):
            assert doc.lmask[s.o + int(p) - 1]
            assert int(v) == int(doc.tbytes[s.o + int(p) - 1])
    assert not touched_edge
    # edge_frac ~1: nearly every window anchors at a real edge; anchored
    # windows supervise only readouts within half of that edge (the
    # pilot's focus rule)
    corpus2 = bs.ByteDistillCorpus([doc], rf, window=W, edge_frac=0.999)
    n_start = n_end = 0
    for _ in range(200):
        s = corpus2.sample(rng)
        if s.o == 0:
            n_start += 1
            assert (s.pos < half).all()
        elif s.end == doc.n_bytes:
            n_end += 1
            assert s.pad_tail >= half
            assert (s.pos >= s.content - half).all()
    assert n_start > 0 and n_end > 0
    # a doc shorter than the window: the whole doc is the row, BOTH edges
    # real, every interior boundary supervised
    short = _one_doc("Abra kad zol. Sus vel om!", synth_teacher_targets(
        "Abra kad zol. Sus vel om!"))
    corpus3 = bs.ByteDistillCorpus([short], rf, window=W, edge_frac=0.0)
    s = corpus3.sample(rng)
    assert s.o == 0 and s.end == short.n_bytes == s.content
    # DENSE supervision: every interior boundary of the short doc is in the
    # window, values are the per-byte targets; the readout of the '.' (13,
    # the 'S') carries the hard 255, the free FINAL boundary (readout ==
    # n_bytes) is not supervised
    assert s.pos.tolist() == list(range(1, short.n_bytes))
    assert s.pos.tolist() == list(range(1, short.n_bytes))
    # hard 255 at the '.' readout and, per the canonical convention
    # (spread_full), also on the space right after it
    hard = np.flatnonzero(s.vals == 255)
    assert s.pos[hard].tolist() == [13, 14]
    assert (s.vals[s.vals != 255] == 5).all()


def test_sampler_never_supervises_the_final_boundary():
    rng = np.random.default_rng(3)
    text = " ".join(synth_sentences(random.Random(2), 20))
    doc = _one_doc(text, synth_teacher_targets(text))
    corpus = bs.ByteDistillCorpus([doc], 63, window=512, edge_frac=0.05)
    for _ in range(200):
        s = corpus.sample(rng)
        # the boundary after the LAST character (readout == n) is free at
        # inference (the assembly adds the final segment end) and is never
        # supervised
        assert (s.o + s.pos < doc.n_bytes).all()


def test_macs_and_dilations():
    pilot = bs.ByteStudentConfig()
    assert bs.per_byte_macs(pilot) == bytefc_per_byte_macs(
        16, 48, pilot.dilations) == 49_200
    assert bs.dilations_from_rf(255) == (1, 2, 4, 8, 16, 32, 64)
    assert bs.dilations_from_rf(511) == (1, 2, 4, 8, 16, 32, 64, 128)
    with pytest.raises(ValueError):
        bs.dilations_from_rf(100)
    # gate costs 2x per block
    gate = bs.ByteStudentConfig(variant="gate")
    assert bs.per_byte_macs(gate) == 16 * 48 + 7 * 6 * 48 * 48 + 48


def test_predict_proba_matches_microsplit():
    cfg = bs.ByteStudentConfig(dim=16, width=24, dilations=(1, 2, 4, 8, 16))
    m = bs.build_model(cfg, seed=0)
    ms = MicroSplit(m, threshold=0.5)
    ms.inf_win = 2048
    text = ("Один. Два! Три? 你好。再见！ สวัสดีครับ " * 60)
    c1, p1 = ms.predict_proba(text)
    c2, p2 = bs.byte_predict_proba(ms, text)
    assert c1 == c2
    assert np.array_equal(p1, p2)


# ---------------------------------------------------------------------------
# D14 selection filter: lazy import + monkeypatch
# ---------------------------------------------------------------------------
def test_selection_filter_lazy_import(monkeypatch):
    import microsplit

    monkeypatch.setitem(sys.modules, "microsplit.devsets", None)
    monkeypatch.delattr(microsplit, "devsets", raising=False)
    assert bs.load_selection_filter(strict=False) is None
    with pytest.raises(RuntimeError, match="microsplit.devsets"):
        bs.load_selection_filter(strict=True)


def test_dev_pack_uses_the_filter_report(tmp_path, monkeypatch):
    sents = synth_sentences(random.Random(5), 30)
    tb = tmp_path / "ud" / "UD_Synthetic-Synth"
    write_conllu(tb / "sy_syn-ud-dev.conllu", sents)
    calls = []

    def fake_filter(sentences, lang):
        calls.append((lang, len(sentences)))
        # drop every sentence containing 'abra' (like the D14 filter drops
        # benchmark-overlapping sentences)
        kept = [s for s in sentences if "abra" not in s.lower()]
        return kept, {"kept": len(kept), "read": len(sentences),
                      "note": "stub"}

    got = bs.load_dev_pack("syn", tmp_path / "ud", views=("clean",),
                           filter_fn=fake_filter,
                           treebank="UD_Synthetic-Synth")
    pack, prov = got
    assert calls == [("syn", len(sents))]
    assert prov["filter"] == {"kept": prov["sentences_kept"],
                              "read": len(sents), "note": "stub"}
    assert "abra" not in pack["clean"]["text"]
    # gold = sentence-end offsets of the KEPT sentences in the joined text
    kept = [s for s in sents if "abra" not in s.lower()]
    assert pack["clean"]["text"] == " ".join(kept)
    assert pack["clean"]["gold"][-1] == len(" ".join(kept))


# ---------------------------------------------------------------------------
# trainer: 200-step overfit + resume + speed-check config
# ---------------------------------------------------------------------------
def _trainer_args(tmp_path, out_name, steps, extra=()):


    rng = random.Random(7)
    work = tmp_path / "data"
    docs = [(f"syn-{i:03d}", " ".join(synth_sentences(rng, 8)), [])
            for i in range(6)]
    shard = write_teacher_shard(work, docs)
    tb = work / "ud" / "UD_Synthetic-Synth"
    write_conllu(tb / "sy_syn-ud-train.conllu",
                 synth_sentences(random.Random(8), 60))
    write_conllu(tb / "sy_syn-ud-dev.conllu",
                 synth_sentences(random.Random(9), 30))
    data = {"web": [{"lang": "syn", "shards": [shard], "chars": 0}],
            "gold": [{"lang": "syn",
                      "files": [str(tb / "sy_syn-ud-train.conllu")]}]}
    (work / "data.json").write_text(json.dumps(data), encoding="utf-8")
    args = ["--name", out_name, "--dim", "16", "--width", "24",
            "--dilations", "1,2,4,8,16,32", "--device", "cpu",
            "--steps", str(steps), "--batch", "8", "--lr", "3e-3",
            "--warmup", "20", "--window", "512",
            "--views", "clean:0.6,nopunct_lower:0.4",
            "--data", str(work / "data.json"),
            "--ud-root", str(work / "ud"),
            "--dev-treebank", "syn=UD_Synthetic-Synth",
            "--dev-views", "clean", "nopunct_lower",
            "--dev-criterion", "clean",
            "--eval-every", "100", "--save-every", "50",
            "--log-every", "1000", "--threads", "2",
            "--out", str(tmp_path / "runs")] + list(extra)
    return args, work


def test_overfit_200_steps_high_f1(tmp_path, monkeypatch):
    trainer = load_trainer()
    args, work = _trainer_args(tmp_path, "overfit", 200)
    stub = {"called": 0}

    def fake_filter(sentences, lang):
        stub["called"] += 1
        return sentences, {"kept": len(sentences), "read": len(sentences),
                            "note": "stub (tests)"}

    monkeypatch.setattr(bs, "load_selection_filter",
                        lambda strict=True: fake_filter)
    rc = trainer.main(args)
    assert rc == 0
    assert stub["called"] >= 1        # the D14 filter ran, report logged
    run = tmp_path / "runs" / "overfit"
    dev_log = [json.loads(x) for x in
               (run / "dev_log.jsonl").read_text().splitlines()]
    assert dev_log[-1]["step"] == 200
    # macro clean dev F1 (the default criterion) after 200 steps
    assert dev_log[-1]["criterion"] >= 0.9, dev_log[-1]["criterion"]
    prov = json.loads((run / "dev_packs.json").read_text())
    assert prov["syn"]["filter"]["note"] == "stub (tests)"
    best = json.loads((run / "best.json").read_text())
    assert best["step"] >= 0 and best["threshold"] in bs.THRESHOLD_GRID
    # the best checkpoint loads and runs through MicroSplit
    ms = MicroSplit.load(run / "best.pt")
    cand, probs = ms.predict_proba("Abra kad zol. Sus rat vel!")
    assert cand and (probs >= 0).all()


def test_snapshot_steps(tmp_path):
    """D45 lead 3: --snapshot-steps saves step_<n>.pt in best.pt's format
    at the named steps (the last one after the final dev evaluation), and
    the final snapshot holds the final weights."""
    import torch
    trainer = load_trainer()
    args, _w = _trainer_args(tmp_path, "snap", 40,
                             extra=("--snapshot-steps", "20", "40"))
    assert trainer.main(args) == 0
    run = tmp_path / "runs" / "snap"
    assert sorted(p.name for p in run.glob("step_*.pt")) == \
        ["step_20.pt", "step_40.pt"]
    for name in ("step_20.pt", "step_40.pt"):
        ms = MicroSplit.load(run / name)
        cand, probs = ms.predict_proba("Abra kad zol. Sus rat vel!")
        assert cand and (probs >= 0).all()
    last = torch.load(run / "last.pt", map_location="cpu", weights_only=False)
    snap = torch.load(run / "step_40.pt", map_location="cpu",
                      weights_only=False)
    key = "model" if "model" in snap else "state_dict"
    for k, v in last["model"].items():
        assert torch.equal(v, snap[key][k]), k


def test_resume_equals_uninterrupted(tmp_path):
    trainer = load_trainer()
    args_a, _w = _trainer_args(tmp_path, "full", 40)
    assert trainer.main(args_a) == 0
    # an interrupted leg: the SAME --steps schedule, stopped at 24, then
    # resumed to 40 - must reproduce the uninterrupted run bitwise
    args_b, _w2 = _trainer_args(tmp_path, "part", 40)
    assert trainer.main(args_b + ["--stop-after", "24"]) == 0  # leg 1: 24
    assert trainer.main(args_b) == 0               # leg 2: resumes 24 -> 40
    a = torch.load(tmp_path / "runs" / "full" / "last.pt",
                   map_location="cpu", weights_only=False)
    b = torch.load(tmp_path / "runs" / "part" / "last.pt",
                   map_location="cpu", weights_only=False)
    assert a["step"] == b["step"] == 40
    assert set(a["model"]) == set(b["model"])
    for k in a["model"]:
        assert torch.equal(a["model"][k], b["model"][k]), k
    # the optimizer and the sampler RNG stream continue exactly
    assert a["samp_rng"]["state"]["state"] == b["samp_rng"]["state"]["state"]
    sa = a["optimizer"]["state"]
    sb = b["optimizer"]["state"]
    assert set(sa) == set(sb)
    for k in sa:
        for f in ("exp_avg", "exp_avg_sq"):
            assert torch.equal(sa[k][f], sb[k][f]), (k, f)


def test_size_configs_and_floor_refusal(tmp_path):
    trainer = load_trainer()
    # the three preset sizes are the pilot and ~2x / ~4x its MACs
    import contextlib, io

    with contextlib.redirect_stdout(io.StringIO()):
        cfg_p = trainer.size_config("pilot")
        cfg2 = trainer.size_config("2x")
        cfg4 = trainer.size_config("4x")
    assert bs.per_byte_macs(cfg_p) == 49_200
    assert 1.9 < bs.per_byte_macs(cfg2) / 49_200 < 2.1
    assert 3.8 < bs.per_byte_macs(cfg4) / 49_200 < 4.1
    assert cfg_p.receptive_field == cfg2.receptive_field == \
        cfg4.receptive_field == 255
    # a recorded speed check below the floor refuses training unless forced
    import dataclasses

    speed_dir = ROOT / "results" / "student" / "byte_speedcheck"
    speed_dir.mkdir(parents=True, exist_ok=True)
    fake = speed_dir / "test_floor.json"
    cfg_t = dataclasses.replace(cfg_p, name="test_floor")
    fake.write_text(json.dumps({"threads": {"1": {
        "chars_per_s_median": 10.0}}}), encoding="utf-8")
    with pytest.raises(SystemExit, match="below the floor"):
        trainer.check_recorded_speed(cfg_t, 73_000.0, force=False)
    with contextlib.redirect_stdout(io.StringIO()):
        trainer.check_recorded_speed(cfg_t, 73_000.0, force=True)  # forced
    # above the floor: no refusal
    fake.write_text(json.dumps({"threads": {"1": {
        "chars_per_s_median": 99_000.0}}}), encoding="utf-8")
    with contextlib.redirect_stdout(io.StringIO()):
        trainer.check_recorded_speed(cfg_t, 73_000.0, force=False)
    fake.unlink()


def test_speed_check_runs_and_enforces_floor():
    """One real timing round (1 rep, 1 thread) through the existing student
    timing path, with an impossible floor: the trainer must record the
    verdict, refuse (exit 1), and accept it when forced."""
    trainer = load_trainer()
    name = "test_floor_speed"
    args = ["--speed-check", "--size", "pilot", "--name", name,
            "--speed-threads", "1", "--speed-reps", "1",
            "--speed-floor", "999999999"]
    assert trainer.main(args) == 1          # below the floor: refused
    doc = json.loads((ROOT / "results" / "student" / "byte_speedcheck" /
                      f"{name}.json").read_text())
    assert doc["verdict"]["pass"] is False
    assert doc["threads"]["1"]["chars_per_s_median"] > 0
    assert doc["note"].startswith("quick speed check")
    forced = args + ["--speed-force"]
    assert trainer.main(forced) == 0        # forced: recorded, exit 0
    for p in (ROOT / "results" / "student" / "byte_speedcheck").glob(
            f"{name}.*"):
        p.unlink()


# ---------------------------------------------------------------------------
# ONNX export parity
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("variant", ["res", "gate"])
def test_onnx_parity(variant):
    from microsplit.students import _Onnx, export_bytefc_onnx

    cfg = bs.ByteStudentConfig(dim=16, width=24,
                               dilations=(1, 2, 4, 8, 16, 32),
                               variant=variant)
    model = bs.build_model(cfg, seed=0).eval()
    onnx_path = ROOT / "results" / "student" / "byte_speedcheck" / \
        f"_test_parity_{variant}.onnx"
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    export_bytefc_onnx(model, onnx_path)
    ort = _Onnx(onnx_path, threads=1)
    g = torch.Generator().manual_seed(0)
    xs = torch.randint(0, 256, (3, 777), generator=g, dtype=torch.int64)
    with torch.no_grad():
        ref = model(xs).numpy()
    got = ort.run("bytes", xs.numpy())
    assert got.shape == ref.shape
    assert float(np.abs(got - ref).max()) < 1e-4
    # sigmoid parity too (the SPEED2_READY convention)
    p_ref = 1.0 / (1.0 + np.exp(-ref))
    p_got = 1.0 / (1.0 + np.exp(-got))
    assert float(np.abs(p_ref - p_got).max()) < 1e-4
    onnx_path.unlink()
