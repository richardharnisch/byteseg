"""Tests for the GPU paths (Q17): student training --device, the GPU
teacher engine (fastinfer_gpu.FastSatGPU) and its wiring.

CPU-runnable (codeserver, 2 threads, no CUDA):

- FastSatGPU on the CPU provider returns the same per-character
  probabilities as the wtpsplit SaT ONNX CPU teacher - the exact
  pipeline scripts/distill0/teacher.py uses (stride 256, block 512) -
  and the same probabilities as fastinfer.FastSat;
- worker-process piece tokenization (tok_workers) is result-identical
  to in-process tokenization;
- multi-document batching matches per-document calls (block from the
  call's max token count, wtpsplit's outer-batch semantics);
- train_student.py --device flag: choices/default (cpu), auto -> cpu
  without CUDA, cuda refused without CUDA; --prefetch plumbing;
- st.train's prefetch reader and device plumbing: identical parameters
  with prefetch on/off, data_wait_s logged;
- TrainState restores a checkpoint written by a CUDA run on CPU (the
  cuda_rng entry is skipped) - the cross-device resume path;
- label_shard.py's onnxgpu engine refuses to run without a CUDA
  session; through the MICROSPLIT_ONNXGPU_PROVIDERS validation hook
  its CPU part runs end to end and its target store is byte-identical
  in format (and payload) to the CPU `onnx` engine's.
- the fp16 -> fp32 converter: external-data roundtrip on a synthetic
  fp16 graph with fp16 initializers AND fp16 tensors in node
  attributes (Constant values, stored in raw_data) and a Cast(to=fp16);
  the converted proto has no FLOAT16 anywhere; TENSORS attributes too;
  no append on cache hit, torn entry reconverted; and the
  fp32-converted sat-3l-sm's parity vs the released fp16 wtpsplit
  reference on dev text (finding 3 of the Q17 transcript).
- the bench_gpu.sh deliverable: script syntax, the staged parity
  sources (dev/web text only) and the staged bench inputs.

GPU parts (skip without the needed CUDA runtime; they run on the
desktop in the matching venv):

- student-training parts need torch with CUDA: the clone's .venv
  (torch 2.7.1+cu126); st.train(device="cuda"): fp32 steps run,
  checkpoints save on CUDA and restore on CPU and back (cross-device
  resume), parameters finite; dev evaluation on the device matches the
  CPU run;
- the teacher part needs onnxruntime-gpu: the q17 .venv_ortgpu
  (onnxruntime-gpu 1.26.0); FastSatGPU CUDA vs the wtpsplit CPU
  reference on a small slice (torch is optional for it - the file
  imports torch lazily so this test also runs without torch).
The full 5-script x 200k-char parity of deliverable B runs via
scripts/desktop/parity_teacher_gpu.py on the desktop.

Run (light job rules: 2 threads):
    OMP_NUM_THREADS=2 nice -n 19 .venv/bin/python -m pytest \\
        tests/test_gpu_paths.py -q
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "2")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np  # noqa: E402
import pytest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

try:                       # torch is optional here: the teacher-engine
    import torch           # tests run under the onnxruntime-gpu venv
    HAS_TORCH = True       # (no torch); the student-training tests
except ImportError:        # need it and skip without.  # pragma: no cover
    torch = None
    HAS_TORCH = False

# applied per test by tests/conftest.py (a module-level set_num_threads
# is dead in a suite run: collection imports every module first)
TORCH_THREADS = 2

CORPUS = ROOT / "data" / "distill_pilot" / "corpus"
TRAIN_STUDENT = ROOT / "scripts" / "student" / "train_student.py"
LABEL_SHARD = ROOT / "scripts" / "corpus" / "label_shard.py"

PARITY_CHARS = 8_000          # CPU-runnable slice (the real parity is 200k)
STRIDE = 256                  # distill0's STRIDE (the targets pipeline)


def _load_script(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _have_wtpsplit_corpora() -> bool:
    return (CORPUS / "es" / "dev.txt").is_file()


def _torch_cuda_available() -> bool:
    return HAS_TORCH and torch.cuda.is_available()


def _ort_cuda_available() -> bool:
    try:
        import onnxruntime as ort

        return "CUDAExecutionProvider" in ort.get_available_providers()
    except Exception:
        return False


def _st():
    """microsplit.student_train (torch required)."""
    from microsplit import student_train as st

    return st


def _students():
    from microsplit.students import LocalSubwordTransformer, S1Config

    return S1Config, LocalSubwordTransformer


def _reference_cpu_probs(text: str) -> np.ndarray:
    """The distill0 targets pipeline: wtpsplit SaT (ONNX CPU),
    predict_proba(text, stride 256, block 512, batch 64)."""
    import onnxruntime as ort
    from wtpsplit import SaT

    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    so.inter_op_num_threads = 1
    sat = SaT("sat-3l-sm", ort_providers=["CPUExecutionProvider"],
              ort_kwargs={"sess_options": so})
    out = sat.predict_proba(text, stride=STRIDE, block_size=512,
                            batch_size=64)
    return np.asarray(out if isinstance(out, np.ndarray) else list(out)[0],
                      dtype=np.float64)


def _diff_stats(got: np.ndarray, ref: np.ndarray) -> dict:
    d = np.abs(got.astype(np.float64) - ref)
    b_got = set(np.flatnonzero(got > 0.25).tolist())
    b_ref = set(np.flatnonzero(ref > 0.25).tolist())
    union = b_got | b_ref
    return {"max_abs": float(d.max()), "mean_abs": float(d.mean()),
            "n_bound_got": len(b_got), "n_bound_ref": len(b_ref),
            "boundary_agreement": (len(b_got & b_ref) / len(union)
                                  if union else 1.0)}


# ---------------------------------------------------------------------------
# teacher engine on the CPU provider (codeserver-runnable)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not _have_wtpsplit_corpora(),
                    reason="data/distill_pilot corpus not present")
def test_fastsatgpu_cpu_matches_wtpsplit_reference():
    """FastSatGPU(CPU EP) == the wtpsplit SaT CPU teacher (the distill0
    targets pipeline): fp32 accumulation vs wtpsplit's fp16 gives the
    documented small difference; boundaries identical at 0.25."""
    from microsplit.fastinfer_gpu import FastSatGPU

    text = (CORPUS / "es" / "dev.txt").read_text(
        encoding="utf-8")[:PARITY_CHARS]
    gpu = FastSatGPU("sat-3l-sm", providers=["CPUExecutionProvider"],
                     onnx_batch=64, stride=STRIDE)
    got = gpu.predict_proba(text)
    ref = _reference_cpu_probs(text)
    stats = _diff_stats(got, ref)
    print("parity vs wtpsplit:", stats)
    assert stats["max_abs"] < 5e-4, stats
    assert stats["mean_abs"] < 1e-5, stats
    assert stats["boundary_agreement"] >= 0.995, stats


@pytest.mark.skipif(not _have_wtpsplit_corpora(),
                    reason="data/distill_pilot corpus not present")
def test_fastsatgpu_cpu_matches_fastsat():
    """FastSatGPU runs fastinfer.FastSat's exact pipeline: identical
    probabilities on the same session provider."""
    from microsplit import fastinfer
    from microsplit.fastinfer_gpu import FastSatGPU

    text = (CORPUS / "es" / "dev.txt").read_text(
        encoding="utf-8")[:PARITY_CHARS]
    fast = fastinfer.FastSat("sat-3l-sm", threads=2, onnx_batch=64,
                             stride=STRIDE)
    gpu = FastSatGPU("sat-3l-sm", providers=["CPUExecutionProvider"],
                     onnx_batch=64, stride=STRIDE, intra_threads=2)
    a = fast.predict_proba(text)
    b = gpu.predict_proba(text)
    assert a.shape == b.shape == (len(text),)
    assert np.abs(a - b).max() < 1e-7, np.abs(a - b).max()


@pytest.mark.skipif(not _have_wtpsplit_corpora(),
                    reason="data/distill_pilot corpus not present")
def test_worker_tokenization_is_result_identical():
    """tok_workers > 0 (spawn pool over cut_pieces pieces) returns
    exactly the in-process probabilities."""
    from microsplit.fastinfer_gpu import FastSatGPU

    text = (CORPUS / "es" / "dev.txt").read_text(
        encoding="utf-8")[:10_000]
    a = FastSatGPU("sat-3l-sm", providers=["CPUExecutionProvider"],
                   onnx_batch=64, stride=STRIDE,
                   tok_workers=0).predict_proba(text)
    gpu = FastSatGPU("sat-3l-sm", providers=["CPUExecutionProvider"],
                    onnx_batch=64, stride=STRIDE, tok_workers=2,
                    tok_piece_chars=2_000)
    try:
        b = gpu.predict_proba(text)
    finally:
        gpu.close()
    assert np.array_equal(a, b), np.abs(a - b).max()


def test_multidoc_batching_matches_single_calls(tmp_path):
    """predict_proba([a, b]) == per-text calls when every text is longer
    than the reduced block (510 tokens): the call's max token count sets
    the block exactly like wtpsplit's outer batch, so batching changes
    nothing."""
    pytest.importorskip("onnxruntime")
    from microsplit.fastinfer_gpu import FastSatGPU

    text = ("The quick brown fox jumps over the lazy dog. "
            "Nobody noticed the change. It happened quietly. ") * 400
    texts = [text[:12_000], text[5:16_000]]
    gpu = FastSatGPU("sat-3l-sm", providers=["CPUExecutionProvider"],
                     onnx_batch=32, stride=STRIDE)
    n_tok = len(gpu._tokenize_one(texts[0])[0])
    assert n_tok > 510, n_tok
    batched = gpu.predict_proba(texts)
    singles = [gpu.predict_proba(t) for t in texts]
    for b, s in zip(batched, singles):
        assert np.abs(b - s).max() < 1e-7, np.abs(b - s).max()
    # ragged batching: short + long text in one call keeps every array
    # len(text) long (empty prob positions for token-less chars)
    mixed = gpu.predict_proba(["", texts[0][:2_000]])
    assert len(mixed[0]) == 0
    assert len(mixed[1]) == 2_000


def test_profile_summary_reports_stages():
    pytest.importorskip("onnxruntime")
    from microsplit.fastinfer_gpu import FastSatGPU

    gpu = FastSatGPU("sat-3l-sm", providers=["CPUExecutionProvider"],
                     onnx_batch=64, stride=STRIDE)
    text = ("Sentences end here. And there. ") * 100
    gpu.predict_proba(text)
    p = gpu.profile_summary()
    assert p["n_calls"] == 1 and p["n_chars"] == len(text)
    assert p["ort_s"] > 0 and p["tokenize_s"] > 0
    assert p["n_rows"] >= 1


def test_ort_runs_on_one_persistent_thread():
    """D21: every sess.run of every predict_proba call runs on ONE thread
    (ORT's CUDA EP keeps per-thread GPU state that a thread per call
    leaked, ~110 MB per call on the desktop); close() ends that thread."""
    pytest.importorskip("onnxruntime")
    import threading

    from microsplit.fastinfer_gpu import FastSatGPU

    gpu = FastSatGPU("sat-3l-sm", providers=["CPUExecutionProvider"],
                     onnx_batch=4, stride=STRIDE)
    seen = set()
    real_run = gpu.sess.run

    class _Sess:                      # records the calling thread
        def __getattr__(self, k):
            return getattr(gpu_sess, k)

        def run(self, *a, **kw):
            # thread NAMES, not idents: an ident may be reused after a
            # per-call thread ends, a name of a new executor never is
            seen.add(threading.current_thread().name)
            return real_run(*a, **kw)

    gpu_sess = gpu.sess
    gpu.sess = _Sess()
    text = ("Sentences end here. And there. " * 60)
    for _ in range(5):
        gpu.predict_proba([text, text[:300]])
    assert len(seen) == 1, seen
    assert next(iter(seen)).startswith("fastsatgpu-ort"), seen
    t = gpu._run_pool
    assert t is not None
    gpu.close()
    assert gpu._run_pool is None


# ---------------------------------------------------------------------------
# train_student.py --device plumbing
# ---------------------------------------------------------------------------
def test_train_student_device_flag():
    ts = _load_script(TRAIN_STUDENT, "train_student_script")
    args = ts.build_parser().parse_args(
        ["--config", "c", "--data", "d", "--out", "o"])
    assert args.device == "cpu"          # default: codeserver unchanged
    assert args.prefetch == 1
    for spec in ("cuda", "auto"):
        args = ts.build_parser().parse_args(
            ["--config", "c", "--data", "d", "--out", "o",
             "--device", spec])
        assert args.device == spec
    with pytest.raises(SystemExit):
        ts.build_parser().parse_args(
            ["--config", "c", "--data", "d", "--out", "o",
             "--device", "tpu"])


def test_train_student_resolve_device():
    ts = _load_script(TRAIN_STUDENT, "train_student_script")
    assert ts.resolve_device("cpu") == "cpu"
    assert ts.resolve_device("auto") == ("cuda" if _torch_cuda_available()
                                         else "cpu")
    if _torch_cuda_available():
        assert ts.resolve_device("cuda") == "cuda"
    else:
        with pytest.raises(SystemExit, match="cuda"):
            ts.resolve_device("cuda")


# ---------------------------------------------------------------------------
# st.train device/prefetch plumbing (CPU-runnable)
# ---------------------------------------------------------------------------
def _toy_train(tmp_path, device=None, prefetch=1, steps=4, out_name="run"):
    st = _st()
    S1Config, LocalSubwordTransformer = _students()
    torch.manual_seed(0)
    cfg = S1Config("toy_2L_d32_w16", layers=2, d_model=32, window=16,
                   chunk=64, vocab=1000, threshold=0.5)
    model = LocalSubwordTransformer(cfg)
    if device is not None:
        model = model.to(device)
    rng = np.random.default_rng(7)
    ids = rng.integers(1, 1000, (64, 32))
    targets = np.zeros((64, 32), dtype=np.uint8)
    targets[:, 6::7] = 255
    store = _ToyStore(ids.astype(np.int64), targets)
    out = tmp_path / out_name
    last, _summary = st.train(
        model, store, out, seed=0, threads=2, batch=8, lr=1e-3,
        warmup=2, schedule="cosine", weight_decay=0.01, clip=1.0,
        total_steps=steps, edge_mask_on=True, pos_offsets=True,
        save_every=steps, eval_every=0, eval_fn=None, resume=False,
        log_fn=lambda m: None, device=device, prefetch=prefetch)
    return model, out, last


class _ToyStore:
    def __init__(self, ids, targets):
        self.ids = ids
        self.targets = targets
        self.n_blocks = ids.shape[0]
        self.block_tokens = ids.shape[1]

    def get(self, blocks):
        blocks = np.asarray(blocks, dtype=np.int64)
        return (self.ids[blocks], self.targets[blocks],
                np.zeros(len(blocks), np.uint8),
                np.zeros(len(blocks), np.uint8))


@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed")
def test_prefetch_does_not_change_training_results(tmp_path):
    """The background reader only moves npz reads in time: prefetch 0
    and 1 give bitwise-identical parameters (the existing RNG/state
    contract of resumable training holds on CPU)."""
    m0, _, last0 = _toy_train(tmp_path, device="cpu", prefetch=0,
                              out_name="sync")
    m1, out1, last1 = _toy_train(tmp_path, device=None, prefetch=1,
                                 out_name="async")
    assert last0 == last1 == 4
    for (k, a), (k2, b) in zip(m0.state_dict().items(),
                               m1.state_dict().items()):
        assert k == k2 and torch.equal(a, b), k
    # the starvation metric is logged per step and summarized
    log = [json.loads(l) for l in
           (out1 / "train_log.jsonl").read_text().splitlines()]
    assert len(log) == 4 and all("data_wait_s" in r for r in log)
    summary = json.loads((out1 / "train_summary.json").read_text())
    assert summary["device"] == "cpu" and summary["prefetch"] == 1
    assert "data_wait_s_total" in summary


@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed")
def test_trainstate_restores_cuda_written_checkpoint_on_cpu(tmp_path):
    """A checkpoint saved on CUDA (has cuda_rng) restores on a CPU
    model: the CUDA state is skipped when the model lives on CPU -
    the cross-device resume path (cpu-side of it)."""
    st = _st()
    S1Config, LocalSubwordTransformer = _students()
    torch.manual_seed(0)
    cfg = S1Config("toy_2L_d32_w16", layers=2, d_model=32, window=16,
                   chunk=64, vocab=1000, threshold=0.5)
    model = LocalSubwordTransformer(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, st.make_lr_lambda(2, 10))
    state = st.TrainState(model, opt, sched)
    ckpt = tmp_path / "last.pt"
    state.save(ckpt, step=3)
    # simulate the CUDA write: add a cuda_rng entry (any ByteTensor)
    doc = torch.load(ckpt, map_location="cpu", weights_only=False)
    doc["cuda_rng"] = torch.randint(0, 256, (16,), dtype=torch.uint8)
    torch.save(doc, ckpt)
    assert "cuda_rng" in torch.load(ckpt, weights_only=False)

    model2 = LocalSubwordTransformer(cfg)
    opt2 = torch.optim.AdamW(model2.parameters(), lr=1e-3)
    sched2 = torch.optim.lr_scheduler.LambdaLR(
        opt2, st.make_lr_lambda(2, 10))
    state2 = st.TrainState(model2, opt2, sched2)
    step = state2.restore(ckpt)
    assert step == 3
    for (k, a), (k2, b) in zip(model.state_dict().items(),
                               model2.state_dict().items()):
        assert torch.equal(a, b), k


@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed")
def test_soft_bce_loss_moves_targets_to_logits_device(tmp_path):
    st = _st()
    ids = torch.zeros(2, 8, dtype=torch.int64)
    tgt = np.full((2, 8), 255, dtype=np.uint8)
    logits = torch.zeros(2, 8)
    loss = st.soft_bce_loss(logits, tgt, None)
    assert np.isfinite(float(loss))


# ---------------------------------------------------------------------------
# label_shard.py onnxgpu engine
# ---------------------------------------------------------------------------
def test_label_shard_engines_and_default():
    ls = _load_script(LABEL_SHARD, "label_shard_script")
    assert hasattr(ls, "main")
    # the engine list from --help (main() builds its own parser)
    r = subprocess.run([sys.executable, str(LABEL_SHARD), "--help"],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0
    assert "onnxgpu" in r.stdout
    assert "{mock,wtpsplit,onnx,onnxgpu}" in r.stdout


def test_label_shard_onnxgpu_refuses_without_cuda(tmp_path):
    """On a machine without a CUDA ORT session the onnxgpu engine exits
    with a clear message instead of silently labelling on the CPU."""
    r = subprocess.run(
        [sys.executable, str(LABEL_SHARD), "--engine", "onnxgpu",
         "--shard", str(tmp_path / "nonexistent.jsonl.zst")],
        capture_output=True, text=True, timeout=300)
    if _ort_cuda_available():
        pytest.skip("CUDA present: refusal path not reachable")
    assert r.returncode != 0
    assert "no CUDAExecutionProvider" in (r.stdout + r.stderr), \
        r.stdout + r.stderr


def _tiny_shard(path) -> int:
    """Four short docs of es dev text (dev corpus as PLAIN TEXT input
    only) as a tiny shard + the sidecar ShardWriter writes (verify()
    resolves the shard from it); iter_jsonl_zst reads plain .jsonl too.
    Returns the total character count."""
    text = (CORPUS / "es" / "dev.txt").read_text(encoding="utf-8")
    docs = [text[i * 1500:(i + 1) * 1500] for i in range(4)]
    with open(path, "w", encoding="utf-8") as fh:
        for i, t in enumerate(docs):
            fh.write(json.dumps({"id": f"doc{i}", "text": t},
                                ensure_ascii=False) + "\n")
    (path.with_name(path.name + ".json")).write_text(json.dumps(
        {"shard": path.name, "n_docs": len(docs),
         "n_chars": sum(len(t) for t in docs), "dedup_log_bytes": None,
         "closed_at": 0}), encoding="utf-8")
    return sum(len(t) for t in docs)


@pytest.mark.skipif(not _have_wtpsplit_corpora(),
                    reason="data/distill_pilot corpus not present")
def test_label_shard_onnxgpu_output_matches_onnx_engine(tmp_path):
    """Deliverable B: the onnxgpu engine's target store is byte-identical
    in FORMAT to the CPU `onnx` engine's - same files, same
    offsets/ids/quantized probabilities, meta differing only in the
    engine fields.  The engine's CPU part runs end to end through the
    MICROSPLIT_ONNXGPU_PROVIDERS validation hook (stock fp16 file on
    the CPU EP); the CUDA session itself is desktop-only and skips
    here (test_fastsatgpu_cuda_vs_cpu_reference)."""
    shard = tmp_path / "tiny.jsonl"
    n_chars = _tiny_shard(shard)
    assert n_chars == 6_000, n_chars
    stores = {}
    for engine, extra_env in (
            ("onnx", {}),
            ("onnxgpu", {"MICROSPLIT_ONNXGPU_PROVIDERS":
                         "CPUExecutionProvider"})):
        out = tmp_path / f"targets_{engine}"
        env = dict(os.environ)
        env.update(extra_env)
        r = subprocess.run(
            [sys.executable, str(LABEL_SHARD), "--engine", engine,
             "--model", "sat-3l-sm", "--stride", "256",
             "--shard", str(shard), "--out", str(out),
             "--batch", "4", "--ort-batch", "64"],
            capture_output=True, text=True, timeout=600, env=env)
        assert r.returncode == 0, f"{engine}: {r.stdout}{r.stderr}"
        if engine == "onnxgpu":
            assert "VALIDATION providers" in r.stdout, r.stdout
        stores[engine] = out

    files = {"probs.u8", "offsets.npy", "ids.json", "meta.json"}
    for engine, out in stores.items():
        assert {p.name for p in out.iterdir()} == files, \
            sorted(p.name for p in out.iterdir())
    # byte-identical payload: same quantized probabilities, same
    # offsets, same ids (the engine changes the compute, never the
    # store format or values: both run FastSat's exact pipeline)
    for name in ("probs.u8", "offsets.npy", "ids.json"):
        a = (stores["onnx"] / name).read_bytes()
        b = (stores["onnxgpu"] / name).read_bytes()
        assert a == b, f"{name}: {len(a)} vs {len(b)} bytes"
    meta_onnx = json.loads((stores["onnx"] / "meta.json").read_text())
    meta_gpu = json.loads((stores["onnxgpu"] / "meta.json").read_text())
    assert meta_gpu["probs_checksum"] == meta_onnx["probs_checksum"]
    assert meta_gpu["n_docs"] == meta_onnx["n_docs"] == 4
    assert meta_gpu["n_chars"] == meta_onnx["n_chars"] == n_chars
    assert meta_gpu["teacher"] == meta_onnx["teacher"] == "sat-3l-sm"
    assert meta_gpu["quantization"] == meta_onnx["quantization"]
    assert meta_gpu["engine"] == "onnxgpu"
    assert meta_gpu["ort_batch"] == meta_onnx["ort_batch"] == 64
    assert "tok_workers" in meta_gpu and "tok_workers" not in meta_onnx
    # the store the GPU engine wrote passes the generic verifier
    r = subprocess.run(
        [sys.executable, str(LABEL_SHARD), "--verify",
         str(stores["onnxgpu"])], capture_output=True, text=True,
        timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "checksum ok=True" in r.stdout, r.stdout


# ---------------------------------------------------------------------------
# GPU parts (desktop; skip without CUDA)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not _torch_cuda_available(),
                    reason="no CUDA torch device")
def test_train_cuda_steps_and_cross_device_resume(tmp_path):
    """fp32 steps run on cuda; the checkpoint saved on cuda restores on
    cpu and back (cross-device resume); parameters stay finite."""
    st = _st()
    S1Config, LocalSubwordTransformer = _students()
    m_cuda, out, last = _toy_train(tmp_path, device="cuda", prefetch=1,
                                   steps=3, out_name="cudarun")
    assert last == 3
    for p in m_cuda.parameters():
        assert torch.isfinite(p).all()
    doc = torch.load(out / "last.pt", map_location="cpu",
                     weights_only=False)
    assert doc["step"] == 3 and "model" in doc
    assert all(t.device.type == "cpu" for t in doc["model"].values())

    # resume the cuda checkpoint on cpu, then save again
    m_cpu = LocalSubwordTransformer(m_cuda.cfg)
    opt = torch.optim.AdamW(m_cpu.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, st.make_lr_lambda(2, 10))
    state = st.TrainState(m_cpu, opt, sched)
    start = state.restore(out / "last.pt")
    assert start == 3
    state.save(out / "last_cpu.pt", step=start + 1)
    # and back onto cuda
    m_cuda2 = LocalSubwordTransformer(m_cuda.cfg).to("cuda")
    opt2 = torch.optim.AdamW(m_cuda2.parameters(), lr=1e-3)
    sched2 = torch.optim.lr_scheduler.LambdaLR(
        opt2, st.make_lr_lambda(2, 10))
    state2 = st.TrainState(m_cuda2, opt2, sched2)
    assert state2.restore(out / "last_cpu.pt") == start + 1


@pytest.mark.skipif(not _torch_cuda_available(),
                    reason="no CUDA torch device")
def test_student_dev_eval_on_device_matches_cpu():
    st = _st()
    S1Config, LocalSubwordTransformer = _students()
    torch.manual_seed(3)
    cfg = S1Config("toy_2L_d32_w16", layers=2, d_model=32, window=16,
                   chunk=64, vocab=1000, threshold=0.5)
    model = LocalSubwordTransformer(cfg).eval()
    text = ("The quick brown fox jumps. Over the lazy dog. "
            "Meanwhile the cat slept. Birds flew south! ") * 40
    cpu = st.student_char_probs_torch(model, text[:2000])
    got = st.student_char_probs_torch(model.to("cuda"), text[:2000])
    assert np.allclose(cpu, got, atol=1e-5), np.abs(cpu - got).max()
    assert ((got >= 0) & (got <= 1)).all()


@pytest.mark.skipif(not _ort_cuda_available(),
                    reason="no CUDA onnxruntime provider")
@pytest.mark.skipif(not _have_wtpsplit_corpora(),
                    reason="data/distill_pilot corpus not present")
def test_fastsatgpu_cuda_vs_cpu_reference():
    """The deliverable-B parity logic on a small slice: FastSatGPU on
    the CUDA EP vs the wtpsplit SaT CPU teacher (stride 256).  The full
    200k-char x 5-script parity runs via
    scripts/desktop/parity_teacher_gpu.py on the desktop."""
    from microsplit.fastinfer_gpu import CUDA_PROVIDERS, FastSatGPU

    text = (CORPUS / "es" / "dev.txt").read_text(
        encoding="utf-8")[:PARITY_CHARS]
    gpu = FastSatGPU("sat-3l-sm", providers=CUDA_PROVIDERS,
                     onnx_batch=64, stride=STRIDE)
    try:
        assert "CUDAExecutionProvider" in gpu.sess.get_providers()
        got = gpu.predict_proba(text)
    finally:
        gpu.close()
    ref = _reference_cpu_probs(text)
    stats = _diff_stats(got, ref)
    print("cuda parity vs wtpsplit cpu:", stats)
    assert stats["max_abs"] < 5e-3, stats
    assert stats["boundary_agreement"] >= 0.99, stats


# ---------------------------------------------------------------------------
# fp16 -> fp32 conversion (the deliverable-B fix; codeserver-runnable)
# ---------------------------------------------------------------------------
def _tiny_fp16_onnx(path) -> None:
    """A tiny fp16 model exercising every fp16 location the converter
    must rewrite: big fp16 initializers (one over the external-data
    threshold), small inline fp16 initializers, an fp16 tensor inside a
    node ATTRIBUTE (a Constant value - stored in raw_data, like every
    fp16 tensor: fp16 has no proto field), a Cast(to=FLOAT16) node and
    fp16 graph IO.

    z = ((Cast_to_fp16(x) + Gather(big[600k], idx)) + c) + const_k
    """
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    big = numpy_helper.from_array(
        np.full(600_000, 0.5, dtype=np.float16), "big")
    idx = numpy_helper.from_array(np.arange(4, dtype=np.int64), "idx")
    c = numpy_helper.from_array(np.full(4, 0.25, dtype=np.float16), "c")
    k = numpy_helper.from_array(
        np.array([0.125, 0.25, 0.5, 1.0], dtype=np.float16), "k")
    g = helper.make_graph(
        [helper.make_node("Cast", ["x"], ["x16"], to=TensorProto.FLOAT16),
         helper.make_node("Gather", ["big", "idx"], ["g"]),
         helper.make_node("Add", ["x16", "g"], ["y"]),
         helper.make_node("Add", ["y", "c"], ["y2"]),
         helper.make_node("Constant", [], ["kc"], value=k),
         helper.make_node("Add", ["y2", "kc"], ["z"])],
        "tiny",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT16, [4])],
        [helper.make_tensor_value_info("z", TensorProto.FLOAT16, [4])],
        [big, idx, c])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    onnx.save(m, str(path))


def _fp16_locations(m) -> list[str]:
    """Every remaining FLOAT16 location of a model proto (the converted
    graph must have none): initializers, node attribute tensors
    (TENSOR and TENSORS) and Cast targets, graph IO and value_info."""
    from onnx import AttributeProto, TensorProto

    out = []

    def _t(t, where):
        if t.data_type == TensorProto.FLOAT16:
            out.append(where)

    for i in m.graph.initializer:
        _t(i, f"initializer {i.name}")
    for n in m.graph.node:
        for a in n.attribute:
            if a.type == AttributeProto.TENSOR:
                _t(a.t, f"node {n.name} attribute {a.name}")
            elif a.type == AttributeProto.TENSORS:
                for t in a.tensors:
                    _t(t, f"node {n.name} attribute {a.name}")
            if a.name == "to" and a.i == TensorProto.FLOAT16:
                out.append(f"node {n.name} Cast to fp16")
    for vi in list(m.graph.input) + list(m.graph.output) \
            + list(m.graph.value_info):
        if vi.type.tensor_type.elem_type == TensorProto.FLOAT16:
            out.append(f"graph tensor {vi.name}")
    return out


def test_convert_fp16_to_fp32_external_data_roundtrip(tmp_path):
    """The converter rewrites initializers and graph IO to fp32, stores
    the big initializers as EXTERNAL DATA (protobuf refuses to
    serialize/parse the ~1 GB fp32 SaT protos; ORT loads external data
    natively), never appends to a stale .data sidecar, and reconverts
    a torn cache entry."""
    pytest.importorskip("onnx")
    import onnx
    import onnxruntime as ort
    from microsplit.fastinfer_gpu import (_fp32_cache_complete,
                                          convert_fp16_to_fp32)

    src = tmp_path / "tiny.onnx"
    _tiny_fp16_onnx(src)
    dst = tmp_path / "tiny.fp32.onnx"
    convert_fp16_to_fp32(src, dst)
    data = dst.with_name(dst.name + ".data")
    assert dst.exists() and data.exists() and data.stat().st_size > 0
    sz = data.stat().st_size
    m = onnx.load(str(dst), load_external_data=False)
    inits = {i.name: i for i in m.graph.initializer}
    assert inits["big"].data_type == onnx.TensorProto.FLOAT
    assert inits["big"].data_location == onnx.TensorProto.EXTERNAL
    assert inits["big"].external_data[0].key == "location"
    assert inits["big"].external_data[0].value == data.name
    # the streamed fp32 payload matches the fp32 element count (the
    # bug Q17b left: the payload was fp32 bytes but data_type stayed
    # FLOAT16 with the fp32 byte length, so ORT read the sidecar with
    # the wrong element size and the graph mixed fp16/fp32 tensors)
    assert inits["big"].dims == [600_000]
    assert data.stat().st_size == 600_000 * 4, \
        data.stat().st_size        # fp32 bytes, not fp16
    assert inits["idx"].data_type == onnx.TensorProto.INT64
    for vi in list(m.graph.input) + list(m.graph.output):
        assert vi.type.tensor_type.elem_type == onnx.TensorProto.FLOAT
    # no FLOAT16 anywhere in the converted proto: initializers, the
    # Constant node's value tensor (an fp16 raw_data attribute tensor
    # of the source graph), the Cast target and graph IO
    leftover = _fp16_locations(m)
    assert leftover == [], leftover
    const = next(n for n in m.graph.node if n.op_type == "Constant")
    from onnx import numpy_helper
    k32 = numpy_helper.to_array(
        const.attribute[0].t)      # loads the small inline tensor
    assert k32.dtype == np.float32
    assert np.allclose(k32, [0.125, 0.25, 0.5, 1.0]), k32
    cast = next(n for n in m.graph.node if n.op_type == "Cast")
    assert cast.attribute[0].i == onnx.TensorProto.FLOAT, \
        cast.attribute[0].i
    # the SOURCE graph stores its fp16 Constant value in raw_data (the
    # Q17b note: fp16 tensors are stored in raw_data - to_array must
    # read it, the converter must rewrite it)
    src_m = onnx.load(str(src))
    src_const = next(n for n in src_m.graph.node
                     if n.op_type == "Constant")
    assert src_const.attribute[0].t.raw_data, "fp16 not in raw_data?"
    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    sess = ort.InferenceSession(str(dst), so,
                                providers=["CPUExecutionProvider"])
    x = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    z = sess.run(None, {"x": x})[0]
    assert z.dtype == np.float32
    assert np.allclose(z, x + 0.5 + 0.25
                       + np.array([0.125, 0.25, 0.5, 1.0]), atol=1e-6), z
    # a second conversion of the same src is a cache hit and must NOT
    # append to the sidecar (onnx's external-data writer appends)
    assert _fp32_cache_complete(dst)
    assert convert_fp16_to_fp32(src, dst) == dst
    assert data.stat().st_size == sz, "sidecar grew: append bug"
    # a torn cache entry (sidecar deleted) is detected and reconverted
    data.unlink()
    assert not _fp32_cache_complete(dst)
    convert_fp16_to_fp32(src, dst)
    assert data.stat().st_size == sz
    # the onnxruntime-gpu venv has no `onnx` package: a complete cache
    # entry must still be found (and used) without it, and a torn one
    # must still be refused (desktop bench, 8 Dec: parity died on
    # `import onnx` with the fp32 copy already cached)
    import builtins
    real_import = builtins.__import__

    def no_onnx(name, *a, **k):
        if name == "onnx" or name.startswith("onnx."):
            raise ImportError("no onnx in this venv")
        return real_import(name, *a, **k)

    builtins.__import__ = no_onnx
    try:
        assert _fp32_cache_complete(dst)
        assert convert_fp16_to_fp32(src, dst) == dst
        assert data.stat().st_size == sz
        moved = data.with_name(data.name + ".moved")
        data.rename(moved)
        assert not _fp32_cache_complete(dst)
        moved.rename(data)
    finally:
        builtins.__import__ = real_import


def test_convert_fp16_to_fp32_tensors_attribute(tmp_path):
    """AttributeProto.TENSORS (a list of fp16 tensors in ONE attribute,
    each stored in raw_data) is converted too - checked on the proto
    directly because no runnable ONNX op carries a TENSORS attribute."""
    pytest.importorskip("onnx")
    import onnx
    from onnx import AttributeProto, TensorProto, helper, numpy_helper
    from microsplit.fastinfer_gpu import convert_fp16_to_fp32

    ts = [numpy_helper.from_array(np.full(3, 0.5, dtype=np.float16),
                                  f"t{i}") for i in range(2)]
    node = helper.make_node("FakeList", ["x"], ["y"], tensors=ts)
    node.domain = "fake"          # never run: ORT only sees the proto
    g = helper.make_graph(
        [node], "fake",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT16, [3])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT16, [3])])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    src = tmp_path / "tensors.onnx"
    onnx.save(m, str(src))
    dst = tmp_path / "tensors.fp32.onnx"
    convert_fp16_to_fp32(src, dst)
    conv = onnx.load(str(dst))
    a = conv.graph.node[0].attribute[0]
    assert a.type == AttributeProto.TENSORS
    for i, t in enumerate(a.tensors):
        assert t.data_type == TensorProto.FLOAT, (i, t.data_type)
        assert np.allclose(numpy_helper.to_array(t), 0.5), i
    assert _fp16_locations(conv) == [], _fp16_locations(conv)


@pytest.mark.skipif(not _have_wtpsplit_corpora(),
                    reason="data/distill_pilot corpus not present")
def test_fastsatgpu_fp32_converted_matches_wtpsplit_reference(tmp_path):
    """Finding 3 of the Q17 transcript, as a test: the fp32-CONVERTED
    model (initializers AND node-attribute tensors AND graph IO)
    matches the fp16 wtpsplit reference (the distill0 targets
    pipeline) up to the documented accumulation difference - this is
    the engine the CUDA path runs (fp32, because the GTX 1660 SUPER
    has no tensor cores: its fp16 CUDA-core rate is ~1/8 of fp32)."""
    from microsplit.fastinfer_gpu import FastSatGPU

    text = (CORPUS / "es" / "dev.txt").read_text(
        encoding="utf-8")[:PARITY_CHARS]
    gpu = FastSatGPU("sat-3l-sm", providers=["CPUExecutionProvider"],
                     onnx_batch=16, stride=STRIDE, dtype="fp32",
                     fp32_cache_dir=tmp_path)
    try:
        assert gpu.dtype == "fp32"
        got = gpu.predict_proba(text)
    finally:
        gpu.close()
    ref = _reference_cpu_probs(text)
    stats = _diff_stats(got, ref)
    print("fp32-converted vs fp16 reference:", stats)
    assert stats["max_abs"] < 5e-3, stats
    assert stats["mean_abs"] < 1e-5, stats
    # deliverable A: identical boundaries at the default threshold
    # (0.25) on this slice - measured: max|diff| 1.2e-3, 63/63
    # identical, matching finding 3 of the Q17 transcript
    assert stats["n_bound_got"] == stats["n_bound_ref"], stats
    assert stats["boundary_agreement"] == 1.0, stats


# ---------------------------------------------------------------------------
# bench_gpu.sh and its staged inputs (deliverable C')
# ---------------------------------------------------------------------------
def test_prepare_parity_refs_sources_are_dev_only():
    """The staged parity texts follow the task's text policy: web dev
    corpus or gold UD DEV splits only - no train or test split."""
    pp = _load_script(ROOT / "scripts" / "desktop" /
                      "prepare_parity_refs.py", "prepare_parity_refs")
    assert set(pp.SOURCES) == {"latin_en", "cyrillic_ru", "devanagari_hi",
                               "hangul_ko", "cjk_ja", "cjk_zh"}
    for name, (kind, rel, _lang, chars) in pp.SOURCES.items():
        p = ROOT / rel
        assert p.is_file(), (name, p)
        assert kind in ("corpus", "ud_dev"), (name, kind)
        assert "test" not in rel and "train" not in rel, (name, rel)
        assert rel.endswith("dev.txt") or rel.endswith("-ud-dev.conllu"), \
            (name, rel)
    assert pp.SOURCES["latin_en"][3] == 200_000      # 200k per web script
    assert pp.SOURCES["cjk_ja"][3] is None           # ud dev: all there is


def test_bench_scripts_exist_and_compile():
    """The bench driver scripts parse (bash -n) and the python helpers
    import cleanly (they defer heavy imports to main())."""
    for name in ("bench_gpu.sh", "parity_teacher_gpu.py",
                 "bench_teacher_gpu.py", "bench_student_gpu.py",
                 "bench_merge.py", "prepare_parity_refs.py",
                 "prepare_bench_inputs.py"):
        assert (ROOT / "scripts" / "desktop" / name).is_file(), name
    r = subprocess.run(["bash", "-n",
                        str(ROOT / "scripts" / "desktop" / "bench_gpu.sh")],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    for name in ("bench_teacher_gpu.py", "bench_student_gpu.py",
                 "bench_merge.py"):
        mod = _load_script(ROOT / "scripts" / "desktop" / name,
                           name.replace(".py", ""))
        assert callable(mod.main)


@pytest.mark.skipif(
    not (ROOT / "results" / "gpu" / "bench_text.txt").is_file(),
    reason="results/gpu bench inputs not staged")
def test_staged_bench_inputs_are_consistent():
    """The staged inputs the lead dpushes: the parity stage is complete
    (6 slices, texts match refs lengths, meta present) and the student
    blocks dir has the npz + manifest train_student.py reads."""
    import json as _json

    stage = ROOT / "results" / "gpu" / "parity"
    meta = _json.loads((stage / "meta.json").read_text(encoding="utf-8"))
    refs = sorted((stage / "refs").glob("*.npy"))
    texts = sorted((stage / "texts").glob("*.txt"))
    assert len(refs) == 6 and len(texts) == 6
    assert set(meta["sources"]) == {p.stem for p in refs}
    total = 0
    for p in refs:
        t = (stage / "texts" / f"{p.stem}.txt").read_text(encoding="utf-8")
        arr = np.load(p)
        assert arr.shape == (len(t),), (p.stem, arr.shape, len(t))
        assert arr.dtype == np.float32
        total += len(t)
    assert total >= 800_000, total          # 4 x 200k + 2 x ~20k
    blocks = ROOT / "results" / "gpu" / "student_blocks"
    man = _json.loads((blocks / "manifest.json").read_text(encoding="utf-8"))
    assert man["langs"] == ["bench"] and man["block_tokens"] == 512
    assert man["totals"]["blocks"] >= 4096      # batch 64 x 60 steps
    with np.load(blocks / "bench.npz") as z:
        assert z["ids"].shape == (man["totals"]["blocks"], 512)
        assert z["ids"].dtype == np.int32 and z["targets"].dtype == np.uint8
        assert int(z["ids"].max()) < 250002     # inside the S1 vocab
    bench_text = (ROOT / "results" / "gpu" / "bench_text.txt").read_text(
        encoding="utf-8")
    assert len(bench_text) == 300_000
