"""D34: the hashed byte n-gram variant of the byte student.

- the n-gram ids are deterministic functions of the bytes ending at each
  position (same n-gram -> same id, anywhere), in range, per order;
- config round trip (to_dict/from_dict/arch_dict), receptive field and
  MACs (the lookups add none);
- checkpoint round trip and the ONNX export: the exported graph computes
  the hash itself and matches PyTorch logits on random bytes;
- final_eval's bytestudent loader rebuilds the hash config from
  student.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from microsplit import byte_student as bs  # noqa: E402

CFG = bs.ByteStudentConfig(name="hash_t", dim=8, width=24,
                           dilations=(1, 2, 4), variant="hash",
                           hash_orders=(3, 4, 6), hash_buckets=4099,
                           hash_dim=8, threshold=0.4)


def test_ngram_ids_deterministic_and_in_range():
    text = "abcdef abcdef xyz abcdef"
    x = torch.tensor([list(text.encode())], dtype=torch.int64)
    ids = bs.byte_ngram_ids(x, (3, 4), 1000)
    assert len(ids) == 2
    for a in ids:
        assert a.shape == x.shape
        assert int(a.min()) >= 0 and int(a.max()) < 1000
    # "def" ends at positions 5, 12 and 23: the same 3-gram, the same id
    assert ids[0][0, 5] == ids[0][0, 12] == ids[0][0, 23]
    # the 4-gram "cdef" too, and orders do not share ids by construction
    assert ids[1][0, 5] == ids[1][0, 12]
    # an n-gram that differs in its first byte gets (almost surely) another
    # id: " xyz" vs "abcdef"-tails
    assert ids[0][0, 16] != ids[0][0, 5]


def test_config_roundtrip_rf_macs():
    d = CFG.to_dict()
    assert d["hash_orders"] == [3, 4, 6] and d["hash_buckets"] == 4099
    assert bs.ByteStudentConfig.from_dict(d) == CFG
    arch = CFG.arch_dict()
    assert arch["hash_dim"] == 8
    rebuilt = bs.ByteStudentConfig.from_dict(
        {**arch, "variant": "hash", "threshold": 0.4, "name": "hash_t"})
    assert rebuilt == CFG
    model = bs.build_model(CFG, seed=0)
    # conv field 15, n-gram reach 5 bytes to the left, declared on both
    # sides (MicroSplit's margins are symmetric; odd RF)
    assert model.receptive_field() == CFG.receptive_field == 1 + 2 * 7 + 2 * 5
    res = bs.ByteStudentConfig(dim=8, width=24, dilations=(1, 2, 4))
    assert bs.per_byte_macs(CFG) == bs.per_byte_macs(res) + 8 * 24
    # res/gate dicts are unchanged by D34
    assert "hash_orders" not in res.to_dict()
    assert "hash_orders" not in res.arch_dict()
    with pytest.raises(ValueError):
        bs.ByteStudentConfig(variant="hash")


def test_checkpoint_and_onnx_parity(tmp_path):
    ort = pytest.importorskip("onnxruntime")
    model = bs.build_model(CFG, seed=3).eval()
    ck = tmp_path / "m.pt"
    bs.save_checkpoint(model, CFG, ck, threshold=0.4)
    m2, cfg2, meta = bs.load_checkpoint(ck)
    assert cfg2 == CFG and meta["threshold"] == 0.4
    rng = np.random.default_rng(0)
    x = torch.from_numpy(rng.integers(0, 256, size=(2, 300)).astype(np.int64))
    with torch.no_grad():
        ref = m2.eval()(x).numpy()
    onnx_path = tmp_path / "m.onnx"
    torch.onnx.export(m2, (x,), str(onnx_path), input_names=["bytes"],
                      output_names=["logits"],
                      dynamic_axes={"bytes": {0: "b", 1: "l"},
                                    "logits": {0: "b", 1: "l"}},
                      opset_version=17, dynamo=False)
    sess = ort.InferenceSession(str(onnx_path),
                                providers=["CPUExecutionProvider"])
    for xx in (x, x[:, :37], x[:1, :5]):
        out = sess.run(None, {"bytes": xx.numpy()})[0]
        with torch.no_grad():
            want = m2(xx).numpy()
        assert out.shape == want.shape
        assert np.max(np.abs(out - want)) < 1e-4
    assert np.allclose(sess.run(None, {"bytes": x.numpy()})[0], ref,
                       atol=1e-4)


def test_export_script_and_final_eval_loader(tmp_path):
    """export_byte_student.py on a hash checkpoint, then final_eval's
    bytestudent segmenter on a short text (end-to-end, ONNX)."""
    pytest.importorskip("onnxruntime")
    import subprocess

    model = bs.build_model(CFG, seed=1)
    ck = tmp_path / "best.pt"
    bs.save_checkpoint(model, CFG, ck, threshold=0.4)
    out = tmp_path / "export"
    r = subprocess.run([sys.executable,
                        str(ROOT / "scripts/student/export_byte_student.py"),
                        str(ck), str(out), "--threads", "1"],
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    sj = json.loads((out / "student.json").read_text(encoding="utf-8"))
    assert sj["variant"] == "hash"
    assert sj["arch"]["hash_buckets"] == 4099
    assert sj["receptive_field"] == CFG.receptive_field

    from microsplit import final_eval as fe

    spec = fe.parse_system(f"bytestudent:{out}")
    seg = fe.system_boundary_segmenter(spec, threads=1)
    labels = seg("Hello there. This is a test. Another one follows here.")
    assert isinstance(labels, list)
