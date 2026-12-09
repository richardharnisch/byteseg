"""GPU SaT teacher engine: FastSat's exact numeric pipeline on CUDA.

The distill0 targets come from ``wtpsplit.SaT(sat-3l-sm).predict_proba(
text, stride=256, block_size=512, batch_size=64)`` on the ONNX CPU
provider (scripts/distill0/teacher.py).  ``fastinfer.FastSat`` already
replicates that numeric pipeline exactly - one XLM-R tokenizer pass
(add_special_tokens=False, offset mapping), wtpsplit's chunk plan over
tokens (block = min(512, max n_tokens of the call) reduced to 510,
stride grid, last chunk glued to the end), [CLS]/[SEP] framing, fp32
overlap averaging (wtpsplit accumulates fp16; fp32 is strictly more
accurate, measured max probability difference 2.4e-4), token->char
probabilities at the last character of every subword span.  This module
runs THE SAME pipeline through onnxruntime-gpu's
CUDAExecutionProvider so the GPU engine is a drop-in teacher:

- same tokenizer (one call, or pieces tokenized in worker processes -
  see below), same chunk plan, same averaging, same char mapping, so
  the per-character probabilities match the CPU teacher up to fp32
  accumulation and EP numerics;
- pipelining only decides WHEN work happens, never WHAT is computed:
  row blocks are built up front exactly like FastSat, ORT runs are
  submitted from a single worker thread while the main thread
  accumulates the previous block (ORT releases the GIL during Run, so
  the overlap is real), results are copied back once per ORT run;
- a stage profiler (``profile``) accumulates seconds per stage so the
  bottleneck is measurable, not guessed: tokenize / plan+fill / ort /
  accumulate / post.

Parallel tokenization: the batch tokenizer call is single-threaded
(measured ~1.5 M chars/s; at a GPU pace of a few hundred k chars/s that
is a 10-15% serial share).  With ``tok_workers > 0`` texts are cut into
pieces with ``student_data.cut_pieces`` (cut at whitespace: pieces end
right before a whitespace run and the next piece starts with it) and the
pieces are tokenized in a spawned worker process pool.  Per-piece
tokenization reproduces whole-text tokenization and token spans exactly
(tests/test_student_train.py::test_piece_cutting_reproduces_tokenization);
piece char ends are shifted to text-absolute offsets by the piece start.
The pool uses the "spawn" method, so it is safe next to an initialized
CUDA session (no fork of a CUDA context), and it is created lazily on
first use and reused across calls.

ONNX file: like FastSat, ``model_optimized.onnx`` (the wtpsplit/CPU
teacher file) by default; ``onnx_path`` accepts any .onnx (the bench
also measures the raw ``model.onnx``: the optimized export's
com.microsoft fusions can fall back to the CPU EP on CUDA, which the
stage profile exposes as an ort share that does not scale with batch
size).

ONNX fp16 -> fp32: the SaT exports (model[_optimized].onnx) are
FLOAT16 throughout - weights, attention_mask input and logits output.
On the CPU execution provider ORT computes fp16 ops in fp32 internally
(per-op upcast; that is what the wtpsplit CPU teacher runs), but the
CUDA execution provider executes NATIVE fp16 CUDA-core kernels, and
on the GTX 1660 SUPER (Turing WITHOUT tensor cores) fp16 peak is
0.6 TFLOP/s vs 4.8 fp32 - the measured GPU rate (0.575 TFLOP/s = 96%
of the fp16 ceiling) is exactly this.  FastSatGPU therefore converts
the model to fp32 on first use (dtype="auto", the default: fp32 when
CUDA is requested, the original file on the CPU provider) into a
cache dir (fp32_cache_dir / $MICROSPLIT_FP32_CACHE, default
~/.cache/microsplit-fp32) and runs THAT: fp16->fp32 weight conversion
is value-exact (the checkpoint values are unchanged, stored wider), the
activations keep fp32 precision (strictly more accurate than the
fp16-per-op storage of the reference), and the parity test measures
the difference against the CPU teacher.  The converted initializers
are saved as ONNX external data (a sidecar .data next to the cached
model): the .onnx proto stays ~2 MB, which sidesteps protobuf's
~1 GB serialize/parse arena limits (the fp32 sat-12l-sm proto would
be 1.1 GB) and halves the session-load memory; ORT loads external
data natively.
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .fastinfer import (CONTENT_BLOCK, MAX_BLOCK, _ragged_arange,
                        chunk_plan, get_tokenizer, resolve_onnx)

CUDA_PROVIDERS = ["CUDAExecutionProvider", "CPUExecutionProvider"]

#: opt-in cap on ONNX Runtime's CUDA arena (MiB), so a labeller can share
#: the 6 GB card with a training run (D34); unset = ORT defaults (unchanged)
GPU_MEM_ENV = "SATC_ORT_GPU_MEM_MB"


def cuda_provider_list(providers) -> list:
    """`providers` with the CUDA entry carrying provider options when
    $SATC_ORT_GPU_MEM_MB is set (gpu_mem_limit + kSameAsRequested, so the
    arena never grows past the cap); otherwise returned unchanged."""
    mb = os.environ.get(GPU_MEM_ENV, "").strip()
    if not mb:
        return list(providers)
    lim = int(float(mb) * (1 << 20))
    if lim <= 0:
        raise ValueError(f"{GPU_MEM_ENV}={mb!r}: must be positive")
    out = []
    for prov in providers:
        name = prov[0] if isinstance(prov, tuple) else prov
        if name == "CUDAExecutionProvider":
            opts = dict(prov[1]) if isinstance(prov, tuple) else {}
            opts.update({"gpu_mem_limit": lim,
                         "arena_extend_strategy": "kSameAsRequested"})
            out.append(("CUDAExecutionProvider", opts))
        else:
            out.append(prov)
    return out

# CUDA runtime libraries onnxruntime-gpu's CUDA EP dlopens (the pip
# nvidia-*cu12 wheels install them under site-packages/nvidia/<pkg>/lib;
# there are no system CUDA packages on the target machine).  libnvjitlink
# precedes libcudnn: cudnn's DT_NEEDED resolves through it.
_PIP_CUDA_LIBS = ("libcudart", "libnvjitlink", "libcublasLt", "libcublas",
                  "libcudnn")


def load_pip_cuda_libs() -> list[str]:
    """dlopen the pip CUDA 12 libraries (RTLD_GLOBAL) so the CUDA EP
    finds them without LD_LIBRARY_PATH (which cannot be set from inside
    a running process).  Returns the libs loaded; no-op when the wheels
    are absent (system CUDA) or the libs are already loadable."""
    import ctypes
    import glob
    import site

    loaded = []
    roots = []
    for sp in site.getsitepackages():
        roots += glob.glob(os.path.join(sp, "nvidia", "*", "lib"))
    roots += glob.glob(os.path.join(
        os.path.dirname(os.path.dirname(os.__file__)), "nvidia", "*", "lib"))
    for root in roots:
        for stem in _PIP_CUDA_LIBS:
            for lib in sorted(glob.glob(os.path.join(root, stem + ".so*"))):
                try:
                    ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
                    loaded.append(os.path.basename(lib))
                    break
                except OSError:
                    continue
    return loaded


# ---------------------------------------------------------------------------
# fp16 -> fp32 model conversion (the SaT exports are FLOAT16 throughout)
# ---------------------------------------------------------------------------
def _fp32_cache_complete(dst: Path) -> bool:
    """A cached fp32 model is usable only if every external-data file
    it references sits next to it (a crash between the sidecar write
    and the atomic rename leaves a stub).

    Without the `onnx` package (the onnxruntime-gpu venv) the check falls
    back to the converter's own layout: the sidecar `<dst>.data` exists
    and is non-empty. That is sound because the converter writes and
    closes the sidecar BEFORE the proto is renamed into place, so a
    present `dst` implies a finished sidecar."""
    try:
        import onnx
    except ImportError:
        data = dst.with_name(dst.name + ".data")
        return data.exists() and data.stat().st_size > 0

    try:
        m = onnx.load(str(dst), load_external_data=False)
    except Exception:
        return False
    for init in m.graph.initializer:
        if init.data_location == onnx.TensorProto.EXTERNAL:
            if not any((dst.parent / e.value).exists()
                       for e in init.external_data):
                return False
    return True


def convert_fp16_to_fp32(src: str | Path, dst: str | Path) -> Path:
    """Convert an fp16 ONNX model to fp32: initializers AND the tensor
    attributes of nodes (Constant / ConstantOfShape values - the
    attention scale feeding Div is one), graph IO, value_info and
    Cast(to=FLOAT16) targets.

    Exact for the weights (every fp16 value is representable in fp32);
    the activations stop being rounded to fp16 per op, which makes the
    fp32 model strictly more accurate than the fp16-per-op storage of
    the reference pipeline (parity measured, not assumed).  Atomic
    (data sidecar written first, then tmp proto + rename); needs the
    `onnx` package.

    Memory/size limits: fp32 initializers bigger than 1 MB are
    STREAMED to an EXTERNAL-DATA sidecar (<dst>.data, one tensor at a
    time, metadata only in the proto), so the .onnx proto stays ~2 MB
    - protobuf refuses to serialize/parse protos around 1 GB (the
    fp32 sat-12l-sm proto would be 1.1 GB, sat-3l-sm's 0.86 GB), and
    the ~4x numpy/proto copies of a 768 MB embedding have crashed
    long-lived processes.  ORT loads external data natively - keep
    the two files together in the cache dir.
    """
    from pathlib import Path

    src, dst = Path(src), Path(dst)
    # A complete cache entry needs no `onnx` package: the GPU runtime venv
    # (onnxruntime-gpu only) must be able to use a model converted by
    # another environment (desktop bench, 8 Dec: parity failed on
    # `import onnx` although the fp32 copy was cached).
    if dst.exists():
        if _fp32_cache_complete(dst):
            return dst
        print(f"incomplete fp32 cache entry {dst} (missing external "
              f"data); reconverting", flush=True)

    import numpy as np
    import onnx
    from onnx import AttributeProto, TensorProto, numpy_helper
    from onnx.external_data_helper import set_external_data

    EXTERNAL_MIN = 1024 * 1024        # 1 MB: stream, else keep inline

    def _t16_to_32(t):
        if t.data_type == TensorProto.FLOAT16:
            return numpy_helper.from_array(
                numpy_helper.to_array(t).astype(np.float32), t.name)
        return None

    m = onnx.load(str(src))
    data = dst.with_name(dst.name + ".data")
    tmp = dst.with_name(dst.name + ".tmp")
    # a stale sidecar would be APPENDED to below: remove it first
    for stale in (data, tmp, tmp.with_name(tmp.name + ".data")):
        stale.unlink(missing_ok=True)
    dst.parent.mkdir(parents=True, exist_ok=True)
    n16 = n_ext = 0
    with open(data, "wb") as df:
        for init in m.graph.initializer:
            if init.data_type != TensorProto.FLOAT16:
                continue
            arr = numpy_helper.to_array(init).astype(np.float32)
            if arr.nbytes > EXTERNAL_MIN:
                # metadata only in the proto; the payload is streamed.
                # data_type MUST be flipped to FLOAT too: the payload is
                # fp32 bytes and length is the fp32 byte count (a
                # FLOAT16-typed external tensor made ORT read the
                # sidecar with the wrong element size and the graph
                # type-check fail with mixed fp16/fp32 tensors).
                pos = df.tell()
                df.write(arr.data)     # zero-copy: no tobytes() twin
                set_external_data(init, location=data.name,
                                  offset=pos, length=arr.nbytes)
                init.data_location = TensorProto.EXTERNAL
                init.data_type = TensorProto.FLOAT
                init.ClearField("raw_data")
                n_ext += 1
            else:
                init.CopyFrom(numpy_helper.from_array(arr, init.name))
            n16 += 1
    nattr = 0
    for n in m.graph.node:
        for a in n.attribute:
            if a.type == AttributeProto.TENSOR:
                new = _t16_to_32(a.t)
                if new is not None:
                    a.t.CopyFrom(new)
                    nattr += 1
            elif a.type == AttributeProto.TENSORS:
                for i, t in enumerate(a.tensors):
                    new = _t16_to_32(t)
                    if new is not None:
                        a.tensors[i].CopyFrom(new)
                        nattr += 1
            if a.name == "to" and a.i == TensorProto.FLOAT16:
                a.i = TensorProto.FLOAT
                nattr += 1
    nio = 0
    for vi in list(m.graph.input) + list(m.graph.output) \
            + list(m.graph.value_info):
        if vi.type.tensor_type.elem_type == TensorProto.FLOAT16:
            vi.type.tensor_type.elem_type = TensorProto.FLOAT
            nio += 1
    onnx.save(m, str(tmp))
    tmp.replace(dst)
    print(f"converted {n16} fp16 initializers ({n_ext} streamed to "
          f"external data), {nattr} fp16 node attributes/Casts, {nio} "
          f"fp16 IO/value_info -> {dst} "
          f"({dst.stat().st_size / 1e6:.0f} MB proto + external data "
          f"{data.name}, {data.stat().st_size / 1e6:.0f} MB)",
          flush=True)
    return dst


def fp32_model_path(model: str | Path, onnx_path: str | Path | None,
                    cache_dir: str | Path | None = None) -> Path:
    """Path of the fp32 copy of the model's ONNX, converting on first
    use.  cache_dir: $MICROSPLIT_FP32_CACHE or
    ~/.cache/microsplit-fp32."""
    src = Path(onnx_path) if onnx_path is not None \
        else resolve_onnx(model)
    cache = Path(cache_dir or os.environ.get("MICROSPLIT_FP32_CACHE")
                 or Path.home() / ".cache" / "microsplit-fp32")
    key = f"{Path(model).stem if str(model) else 'model'}-{src.stem}"
    return convert_fp16_to_fp32(src, cache / f"{key}.fp32.onnx")


def _spawn_tok_pool(n_workers: int, tokenizer_name: str):
    """A lazy 'spawn' process pool for piece tokenization."""
    import multiprocessing as mp

    ctx = mp.get_context("spawn")
    return ctx.Pool(n_workers, initializer=_tok_worker_init,
                    initargs=(tokenizer_name,))


def _tok_worker_init(tokenizer_name: str) -> None:
    global _TOK
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from transformers import AutoTokenizer

    _TOK = AutoTokenizer.from_pretrained(tokenizer_name)


def _tok_worker_piece(piece: str) -> tuple[np.ndarray, np.ndarray]:
    """Token ids + char ends (piece-relative) of one piece."""
    global _TOK
    enc = _TOK(piece, return_offsets_mapping=True,
               add_special_tokens=False, verbose=False)
    ids = np.asarray(enc["input_ids"], dtype=np.int64).reshape(-1)
    offs = np.asarray(enc["offset_mapping"], dtype=np.int64).reshape(-1, 2)
    valid = offs[:, 1] > offs[:, 0]          # padding/empty spans dropped
    return ids[valid], offs[valid, 1]


class FastSatGPU:
    """Batched SaT teacher on the CUDA EP (FastSat numerics).

    Parameters
    ----------
    model: HF model name (sat-3l-sm), local snapshot dir, or .onnx file.
    onnx_path: explicit ONNX file (overrides `model` resolution).
    providers: ORT providers; default = CUDA + CPU fallback.  Pass
      ["CPUExecutionProvider"] to run the same optimized pipeline on
      the CPU (parity/dev machines without a GPU).
    onnx_batch: chunk rows per ORT run (tunable; no result change).
    stride/block_size: wtpsplit semantics (distill0: 256/512).
    tok_workers: piece-tokenizer worker processes (0 = one batched
      tokenizer call in-process, exactly like FastSat).
    tok_piece_chars: piece size for worker tokenization.
    intra_threads: CPU EP thread count (CUDA does the heavy lifting).
    profile: accumulate per-stage timings (see profile_summary()).
    """

    def __init__(self, model: str | Path = "sat-3l-sm", *,
                 onnx_path: str | Path | None = None,
                 providers: list[str] | None = None,
                 onnx_batch: int = 128, stride: int = 256,
                 block_size: int = MAX_BLOCK, tok_workers: int = 0,
                 tok_piece_chars: int = 200_000, intra_threads: int = 1,
                 profile: bool = True, tokenizer=None,
                 ort_profile_prefix: str | None = None,
                 dtype: str = "auto",
                 fp32_cache_dir: str | Path | None = None):
        import onnxruntime as ort

        self.model_name = str(model)
        self.providers = list(providers) if providers is not None \
            else CUDA_PROVIDERS
        if "CUDAExecutionProvider" in self.providers:
            load_pip_cuda_libs()
        want_fp32 = {"auto": "CUDAExecutionProvider" in self.providers,
                     "fp32": True, "fp16": False}.get(dtype)
        if want_fp32 is None:
            raise ValueError(f"unknown dtype {dtype!r} (auto/fp32/fp16)")
        if want_fp32:
            # the SaT exports are fp16 throughout; fp16 CUDA-core GEMMs
            # on this GPU (no tensor cores) run 8x below fp32 - convert
            self.onnx_path = fp32_model_path(model, onnx_path,
                                              fp32_cache_dir)
        else:
            self.onnx_path = Path(onnx_path) if onnx_path is not None \
                else resolve_onnx(model)
        self.dtype = "fp32" if want_fp32 else "fp16"
        self.onnx_batch = int(onnx_batch)
        self.stride = int(stride)
        self.block_size = int(block_size)
        self.tok_workers = int(tok_workers)
        self.tok_piece_chars = int(tok_piece_chars)
        self.profile_on = bool(profile)
        self.profile = {"tokenize_s": 0.0, "plan_fill_s": 0.0,
                        "ort_s": 0.0, "accum_s": 0.0, "post_s": 0.0,
                        "n_chars": 0, "n_rows": 0, "n_tokens": 0,
                        "n_calls": 0}
        so = ort.SessionOptions()
        so.intra_op_num_threads = int(intra_threads)
        so.inter_op_num_threads = 1
        so.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_ENABLE_ALL)
        self._ort_profile_files: list[str] = []
        if ort_profile_prefix:
            # ORT node-level profiling: sess.end_profiling() finalizes
            # <prefix>_<timestamp>.json after the first run
            so.enable_profiling = True
            so.profile_file_prefix = str(ort_profile_prefix)
            self._profiling = True
        else:
            self._profiling = False
        t0 = time.perf_counter()
        self.sess = ort.InferenceSession(str(self.onnx_path), so,
                                         providers=cuda_provider_list(
                                             self.providers))
        self.load_s = time.perf_counter() - t0
        eff = self.sess.get_providers()
        self._in_names = {i.name for i in self.sess.get_inputs()}
        assert {"input_ids", "attention_mask"} <= self._in_names, \
            self._in_names
        mask_type = {i.name: i.type for i in
                     self.sess.get_inputs()}["attention_mask"]
        self._mask_dtype = (np.float16 if "float16" in mask_type
                            else np.float32)
        self.tokenizer = tokenizer if tokenizer is not None \
            else get_tokenizer()
        self._cls = self.tokenizer.cls_token_id
        self._sep = self.tokenizer.sep_token_id
        self._pool = None
        # ONE persistent thread issues every sess.run: ORT's CUDA EP keeps
        # per-thread state (stream, cuBLAS/cuDNN handles and workspaces);
        # a fresh ThreadPoolExecutor per predict_proba call made every call
        # run on a new thread, and the per-thread state of finished threads
        # is not released - about 110 MB of GPU memory per call on the
        # desktop (2,886 MiB after 1 call vs 3,906 after 10, D21) until WSL
        # paged GPU memory and labelling fell to ~10k chars/s.
        self._run_pool = None

    # ------------------------------------------------------------------
    def _runner(self) -> ThreadPoolExecutor:
        if self._run_pool is None:
            self._run_pool = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="fastsatgpu-ort")
        return self._run_pool

    def close(self):
        if self._pool is not None:
            self._pool.terminate()
            self._pool = None
        if self._run_pool is not None:
            self._run_pool.shutdown(wait=True)
            self._run_pool = None

    def __del__(self):     # best effort; call close() explicitly
        try:
            self.close()
        except Exception:
            pass

    def _prof_add(self, key: str, dt: float) -> None:
        if self.profile_on:
            self.profile[key] = self.profile.get(key, 0.0) + float(dt)

    # ------------------------------------------------------------------
    def _tokenize_one(self, text: str) -> tuple[np.ndarray, np.ndarray]:
        """(ids int64 [N], char-ends int64 [N]) of one text (valid spans
        only) - the exact FastSat/wtpsplit token stream."""
        enc = self.tokenizer(text, return_offsets_mapping=True,
                             add_special_tokens=False, verbose=False)
        ids = np.asarray(enc["input_ids"], dtype=np.int64).reshape(-1)
        offs = np.asarray(enc["offset_mapping"], dtype=np.int64)
        offs = offs.reshape(-1, 2)
        valid = offs[:, 1] > offs[:, 0]
        return ids[valid], offs[valid, 1]

    def _tokenize_texts(self, texts: list[str]):
        """Per-text (ids, char-ends): one batched tokenizer call, or
        cut_pieces + a spawn pool (identical token streams, parallel)."""
        if self.tok_workers <= 0 or sum(len(t) for t in texts) \
                < 2 * self.tok_piece_chars:
            out = []
            for t in texts:
                if t:
                    ids, ends = self._tokenize_one(t)
                    out.append((ids, ends))
                else:
                    out.append((np.zeros(0, np.int64),
                                np.zeros(0, np.int64)))
            return out
        from .student_data import cut_pieces

        if self._pool is None:
            self._pool = _spawn_tok_pool(self.tok_workers,
                                         self.tokenizer.name_or_path)
        jobs = []           # (text_idx, piece_idx, piece_start, piece)
        for ti, t in enumerate(texts):
            for pi, (s, e) in enumerate(cut_pieces(t, self.tok_piece_chars)):
                jobs.append((ti, pi, s, t[s:e]))
        results = self._pool.map(_tok_worker_piece,
                                 [j[3] for j in jobs])
        per_text: dict[int, list] = {ti: [] for ti in range(len(texts))}
        for (ti, pi, s, _piece), (ids, ends) in zip(jobs, results):
            per_text[ti].append((pi, s, ids, ends))
        out = []
        for ti in range(len(texts)):
            parts = sorted(per_text[ti])
            ids = np.concatenate([p[2] for p in parts]) if parts \
                else np.zeros(0, np.int64)
            ends = np.concatenate([p[3] + p[1] for p in parts]) if parts \
                else np.zeros(0, np.int64)
            out.append((ids, ends))
        return out

    # ------------------------------------------------------------------
    def predict_proba(self, text_or_texts, stride: int | None = None):
        """Per-character sentence-boundary probabilities (float32).

        String input returns one (n_chars,) array; a list input returns
        one array per text (all texts of the call share one chunk grid
        block, exactly like wtpsplit's outer batch - the block comes
        from the call's max token count, so batching the same texts
        into one call or calling per text gives identical rows whenever
        every text has more tokens than the reduced block 510).
        """
        single = isinstance(text_or_texts, str)
        texts = [text_or_texts] if single else list(text_or_texts)
        saved = self.stride
        if stride is not None:
            self.stride = int(stride)
        try:
            out = self._predict_proba_batch(texts)
        finally:
            self.stride = saved
        return out[0] if single else out

    def _predict_proba_batch(self, texts: list[str]) -> list[np.ndarray]:
        if not texts:
            return []
        import numpy as np

        self.profile["n_calls"] += 1
        self.profile["n_chars"] += sum(len(t) for t in texts)

        t0 = time.perf_counter()
        tok = self._tokenize_texts(texts)
        n_tok = np.asarray([len(ids) for ids, _ in tok], dtype=np.int64)
        self._prof_add("tokenize_s", time.perf_counter() - t0)

        # ---- chunk plan over the batch (FastSat/wtpsplit) ------------
        t0 = time.perf_counter()
        max_tok = int(n_tok.max()) if len(n_tok) else 0
        block = min(self.block_size, max_tok)
        if block > CONTENT_BLOCK:
            block = CONTENT_BLOCK
        plans: list[tuple[int, int, int]] = []      # (text_idx, s, e)
        for i, n in enumerate(n_tok):
            for j in range(0, n, self.stride):
                s, e = j, j + block
                if e >= n:
                    e = n
                    s = max(e - block, 0)
                    plans.append((i, s, e))
                    break
                plans.append((i, s, e))
        K = len(plans)
        bases = np.concatenate(([0], np.cumsum(n_tok)[:-1])) \
            if len(n_tok) else np.zeros(0, np.int64)
        total_tok = int(n_tok.sum())
        flat_ids = np.concatenate([ids for ids, _ in tok]) if total_tok \
            else np.zeros(0, np.int64)
        flat_ends = np.concatenate([e for _, e in tok]) if total_tok \
            else np.zeros(0, np.int64)
        input_ids = np.zeros((K, block + 2), dtype=np.int64)
        attn = np.zeros((K, block + 2), dtype=self._mask_dtype)
        for k, (i, s, e) in enumerate(plans):
            fp = bases[i] + s
            input_ids[k, 0] = self._cls
            input_ids[k, 1:1 + (e - s)] = flat_ids[fp:fp + (e - s)]
            input_ids[k, 1 + (e - s)] = self._sep
            attn[k, :e - s + 2] = 1
        self._prof_add("plan_fill_s", time.perf_counter() - t0)
        self.profile["n_rows"] += K
        self.profile["n_tokens"] += total_tok

        # ---- pipelined ORT runs: submit block i+1, accumulate i ------
        acc = np.zeros(total_tok, dtype=np.float32)
        cnt = np.zeros(total_tok, dtype=np.int64)
        plan_i = np.asarray([p[0] for p in plans], dtype=np.int64)
        plan_s = np.asarray([p[1] for p in plans], dtype=np.int64)
        plan_e = np.asarray([p[2] for p in plans], dtype=np.int64)

        def run_block(b0: int, b1: int) -> tuple[np.ndarray, float]:
            t0 = time.perf_counter()
            logits = self.sess.run(
                None, {"input_ids": input_ids[b0:b1],
                       "attention_mask": attn[b0:b1]})[0]
            if self._profiling:
                self._ort_profile_files.append(self.sess.end_profiling())
            return logits, time.perf_counter() - t0

        def accum_block(logits: np.ndarray, b0: int, b1: int) -> None:
            nonlocal acc, cnt
            content = np.asarray(logits[:, 1:-1, 0], dtype=np.float32)
            lens = plan_e[b0:b1] - plan_s[b0:b1]
            pos = _ragged_arange(lens)
            tgt = np.repeat(bases[plan_i[b0:b1]] + plan_s[b0:b1],
                            lens) + pos
            rows = np.repeat(np.arange(b1 - b0, dtype=np.int64), lens)
            acc += np.bincount(tgt, weights=content[rows, pos],
                               minlength=total_tok)
            cnt += np.bincount(tgt, minlength=total_tok)

        t_ort = 0.0
        t_acc = 0.0
        blocks = [(b0, min(b0 + self.onnx_batch, K))
                  for b0 in range(0, K, self.onnx_batch)]
        if blocks:
            pool = self._runner()   # the persistent ORT thread (__init__)
            fut = pool.submit(run_block, *blocks[0])
            for bi in range(len(blocks)):
                logits, dt = fut.result()
                t_ort += dt
                if bi + 1 < len(blocks):
                    fut = pool.submit(run_block, *blocks[bi + 1])
                t0 = time.perf_counter()
                accum_block(logits, *blocks[bi])
                t_acc += time.perf_counter() - t0
        self._prof_add("ort_s", t_ort)
        self._prof_add("accum_s", t_acc)

        # ---- sigmoid + token->char mapping ---------------------------
        t0 = time.perf_counter()
        tok_prob = np.zeros(total_tok, dtype=np.float32)
        covered = cnt > 0
        if covered.any():
            tok_prob[covered] = 1.0 / (1.0 + np.exp(
                -acc[covered] / cnt[covered].astype(np.float32)))
        out = []
        ptr = 0
        for i, text in enumerate(texts):
            cp = np.zeros(len(text), dtype=np.float32)
            if n_tok[i]:
                ends = flat_ends[ptr:ptr + n_tok[i]]
                cp[ends - 1] = tok_prob[ptr:ptr + n_tok[i]]
            out.append(cp)
            ptr += n_tok[i]
        self._prof_add("post_s", time.perf_counter() - t0)
        return out

    # ------------------------------------------------------------------
    def profile_summary(self) -> dict:
        """Per-stage seconds + derived shares (the bottleneck report)."""
        p = dict(self.profile)
        host = (p.get("tokenize_s", 0.0) + p.get("plan_fill_s", 0.0)
                + p.get("accum_s", 0.0) + p.get("post_s", 0.0))
        p["host_s"] = host
        p["chars_per_s"] = (p["n_chars"] / p["ort_s"]
                            if p.get("ort_s") else None)
        return p
