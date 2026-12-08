# Desktop GPU bench, 8 December 2026 (GTX 1660 SUPER, 6 GB; WSL)

Sizing measurements for teacher labelling and GPU training. Not paper
numbers (the paper's speed table is CPU-only, from the P3 run, D7).

- `../gpu_bench_desktop/`: first run, clone at `db92cd0`, 17:19:51 to
  17:25:33 UTC. The fp32 variants and the parity step failed on
  `import onnx` in the onnxruntime-gpu venv (fixed in `c298810`). Its fp16
  numbers are valid: sat-3l-sm 25,135 chars/s, sat-12l-sm 6,235 chars/s
  (batched, b128).
- `bench_gpu.{json,log}`: second run, clone at `c298810`, 17:27:27 to
  17:36:08 UTC, exit 0.
  - Parity of the fp32 CUDA engine with the codeserver CPU teacher
    (sat-3l-sm, stride 256) on 6 scripts: boundary agreement 1.000 on
    all (509 to 3,594 boundaries each), max |prob diff| 0.0003 to 0.0022.
  - sat-3l-sm: fp16 24,544 / 24,558 chars/s; fp32 b64 125,484; fp32
    b128 7,874 (VRAM 5.8 GB, thrashing); b256 out of memory.
  - sat-12l-sm: every variant failed at session creation: GPU memory of
    the earlier sessions in the same process is not released (BFC arena).
    One model per process from now on.
  - Subword student training (ablation only): 6.75 steps/s at batch 16.
- `sweep_fp32_cuda.jsonl`: lead's sweep, one fresh process per variant,
  17:48:21 to 17:49:13 UTC, session providers checked to start with
  CUDA: sat-3l-sm fp32 b32 136,304 chars/s (3.9 GB VRAM), b64 131,355
  (4.9 GB); sat-12l-sm fp32 b16 31,831, b32 35,842 (4.3 GB), b64 34,103
  (5.8 GB). Script: `~/.hermes-sat-cascade/cache/scratch/gpu_sweep/`.
- `sweep_fp32.INVALID_cpu_fallback.jsonl`: the lead's first sweep
  attempt (17:37 to 17:47 UTC). It did not set the pip CUDA library
  path, the sessions fell back to the CPU (GPU memory stayed at the
  idle 389 MiB, about 4,700 chars/s), so these rows measure nothing
  useful. Kept, renamed, not used.
- `tmp_partials/`: the bench's per-step JSON and monitor series (its
  scratch checkpoints, 1.2 GB of subword-student training state, were
  deleted from the desktop's `/tmp`).
