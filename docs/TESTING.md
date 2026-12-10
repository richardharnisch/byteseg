# Testing (sat-cascade)

One command runs the full suite:

```bash
scripts/run_all_tests.sh                 # both environments, in order
scripts/run_all_tests.sh --reverse       # same suite, reversed file order
scripts/run_all_tests.sh --venv-only     # just the .venv process
scripts/run_all_tests.sh --corpus-only   # just the envs/corpus process
```

The script runs **one pytest process per environment**, exits non-zero on
any failure and prints a per-environment summary with the run time; each
environment's full log path is printed. `--reverse` exists to prove
order-independence (the suite once had order-dependent failures; see
"Isolation rules" below).

## Environments

| environment | python | runs | why |
|---|---|---|---|
| `.venv` (main) | 3.12.9 | every file under `tests/` | the research/test environment (torch, onnxruntime, wtpsplit, transformers, ...); the zstandard-only tests skip here |
| `envs/corpus` | 3.12.9 | `tests/test_build_p1_corpus.py`, `tests/test_corpus.py`, `tests/test_devsets.py` | the corpus pipeline needs `zstandard` + `xxhash`, which conflict with the main pins; these files' headers say "Run under envs/corpus". Under `.venv` the zst tests skip (`@requires_zstd`, `pytest.importorskip("zstandard")`) |
| tool envs (`envs/ersatz`, `envs/nnsplit`, `envs/trankit`, `envs/fullpunct`) | 3.9-3.12 | nothing directly | exercised **as subprocesses** by `tests/test_final_eval_tools.py` (one worker per tool, in the tool's own interpreter, `scripts/final_eval/tool_worker.py`) |
| `envs/sateval` | 3.12.9 | nothing | has no pytest and no test file targets it; it exists for `scripts/sateval/build_evalsets.py` runs without onnxruntime |

## Machine rule and the exact pytest invocation

codeserver co-runs evaluation jobs, so every pytest process the script
starts uses the mandated resource prefix (env assignments BEFORE
prlimit, one pytest process at a time):

```
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 nice -n 19 prlimit --as=8589934592 \
    <python> -m pytest ... -q --tb=short -rf -rs <files>
```

- 2 BLAS threads, `nice -n 19`, an 8 GiB address-space cap
  (`prlimit --as=8589934592`).
- Heavy ONNX-model tests create their onnxruntime sessions with the CPU
  memory arena disabled (`enable_cpu_mem_arena=False` in
  `tests/test_fastinfer.py`'s `wtp_models` fixture; `FastSat(...,
  arena=False)` in its `fast_models` fixture). The arena grows by
  power-of-two chunks and retains ~2 GB of address space per session
  after a batch-32 forward (the fp32 attention buffer is
  32*12*512*512 = 400 MB); four concurrent sat-1l/3l-sm sessions exceed
  the cap with the arena on. Arena-off changes the allocation strategy
  only - numerics are identical - and the suite passes the cap with it.
- `-rf -rs` lists every failure and skip; `-q` keeps the output compact.

## Process layout (since 10 Dec 2026)

The `.venv` part runs as one pytest process for all files except four
model-heavy files, which run in a pytest process each:
`tests/test_fastinfer.py`, `tests/test_distill0.py`,
`tests/test_segmenter.py` and `tests/test_sat_windows.py`
(`HEAVY_FILES` in the script). Within one long process, wtpsplit and
torch keep the address space that earlier modules used. After
`tests/test_fastinfer.py` this was about 2.6 GB resident and 3.9 GB of
address space. `test_segmenter.py`'s s1 parity test adds a peak of about
4.2 GB, so on 10 Dec the single process crossed the 8 GiB cap: ONNX
Runtime aborted in `Segmenter.__init__`. The numbers come from a pytest
plugin that recorded VmSize, VmPeak and VmRSS after every test, kept in
`~/sat-cascade-staging/drafts/vmtrack_2026-12-10.tsv`. Each heavy file
passes alone under the same cap.

`tests/test_build_p1_corpus.py::test_resume_after_kill_continues_unfinished_languages`
kills its driver at a fixed delay after two samplers start. It failed
once under heavy machine load (10 Dec, nice 19, with an evaluation job
running), and it passes alone and in the run below.

## Run time (codeserver, 10 Dec 2026, an evaluation job running)

| process | tests | time |
|---|---|---|
| `.venv`, all other files | 955 passed, 4 skipped | 2,076 s |
| `.venv` `test_distill0.py` | 34 passed | 42 s |
| `.venv` `test_fastinfer.py` | 62 passed | 915 s |
| `.venv` `test_sat_windows.py` | 8 passed | 45 s |
| `.venv` `test_segmenter.py` | 12 passed | 1,259 s |
| `envs/corpus` (3 corpus files) | 39 passed | 100 s |

The whole suite took about 75 minutes (`scripts/run_all_tests.sh`, exit 0).

## Earlier run time (codeserver, 8 Dec 2026, with another evaluation job running)

| environment | tests | time |
|---|---|---|
| `.venv` (whole `tests/`) | 851 passed, 11 skipped | 1250 s (~21 min) |
| `envs/corpus` (3 corpus files) | 35 passed | 18-41 s |

Measured with `scripts/run_all_tests.sh` under the resource prefix above;
`nice -n 19` plus the co-running evaluation job roughly doubles the wall
time versus an idle machine.

## Tests skipped by design

The 11 skips of a full `.venv` run on codeserver (all pinned data caches
present), each with its reason:

| tests | skip reason | by design? |
|---|---|---|
| `test_build_p1_corpus.py` (5: the shard-writing, manifest, concurrency, resume and p1-view tests) | `zstandard required (run under envs/corpus)` | yes - they run in the `envs/corpus` process of the same script invocation instead |
| `test_corpus.py` (2: shard round-trip tests) | `could not import 'zstandard'` (`pytest.importorskip`) | yes - same; they run under `envs/corpus` |
| `test_gpu_paths.py` (3) | `no CUDA torch device` / `no CUDA onnxruntime provider` | yes - codeserver has no CUDA; these need the GPU machine |
| `test_model_correctness.py` (1) | `run /tmp/opencode/evidence_before.py first to generate the pre-change baseline` | yes - scratch evidence dumps of the pre-change model; regenerate as the message says (SETUP.md "Absolute paths") |

Data-dependent skips that do NOT trigger on this machine (they fire only
when a pinned cache is absent): `test_masked.py` / `test_sat_windows.py`
(`data/built/...`), `test_fastinfer.py` (`results/speed/bench_texts/`),
`test_distill0.py` (HF cache for sat-1l-sm), `test_probes.py`
(`data/v219`), `test_release_checks.py` (zstd CLI).

There are **no network-only tests**: the suite is offline. The only
network use in the repository is asset fetching
(`scripts/setup/fetch_assets.sh`), never from a test; the tool-worker
subprocesses of `test_final_eval_tools.py` run the tools against local
model caches.

## Isolation rules (why the suite passes in one run)

Global state is process-wide, so the suite follows these rules
(enforced in `tests/conftest.py` and the files themselves):

1. **torch thread count** - `torch.set_num_threads` is process state.
   Test files declare their intent with a module-level `TORCH_THREADS`
   constant; the autouse fixture in `tests/conftest.py` snapshots the
   count before every test, applies the module's constant (if any) and
   restores the snapshot afterwards. A module-level
   `torch.set_num_threads(...)` would be dead in a suite run anyway
   (collection imports every module before any test runs, so only the
   last import's setting would survive) - and training helpers
   (`microsplit.student_train.train`) set the count from their config,
   which used to leak into later files. Convolution reduction order
   changes with the thread count; that is what made
   `test_masking_is_exact[1024-0]` order-dependent (see 3).
2. **module-name collisions** - two script directories export a
   top-level `common` module (`scripts/lexical/common.py` and
   `scripts/baselines/common.py`), and `test_final_eval_tools.py`
   imports baselines adapters in-process (binding
   `sys.modules["common"]`). Nothing may rely on a bare `import common`;
   `tests/test_lexical.py` loads `scripts/lexical/common.py` **by path**
   (`importlib.util.spec_from_file_location`, unique name).
3. **float32-fragile assertions** - an assertion must not sit at the
   float32 rounding limit. `test_masking_is_exact` used to assert
   `d != 0.0` for a receptive-field-edge byte whose true effect is
   ~1.4e-9 (measured in float64) while 1 ULP at that logit is ~1.2e-7:
   the float32 difference was a coin flip on the conv reduction order
   (exactly 0.0 at 1 thread, 1 ULP at 2/4). The edge rows are now
   asserted through a float64 copy of the same model; structurally-exact
   ("outside") and large-magnitude ("inside") rows stay float32.
4. **ORT memory** - see "Machine rule": big ONNX sessions in tests run
   arena-less to fit the address-space cap.

## What each environment's run covers

The `.venv` run collects every `tests/test_*.py` file
(`tests/test_q26_corruption.py` is excluded by the script while the q26
job owns it - remove the exclusion in `scripts/run_all_tests.sh` once
q26 is accepted). The `envs/corpus` run re-runs the three corpus files
with zstandard/xxhash installed, so the zst shard tests execute there
(and skip under `.venv`).
