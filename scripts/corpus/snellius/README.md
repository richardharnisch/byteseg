# Snellius job layout for the distillation corpus pipeline

Phase 0 item 4 of `sat-cascade/PLAN.md`. Everything below refers to files
owned by this pipeline: `scripts/corpus/`, `src/microsplit/corpus.py`,
`data/corpus/`, `results/corpus/`. Facts about Snellius (partitions, rates,
filesystems, purge, offline pattern) come from
`sat-cascade/research_notes/Tenfold faster sentence segmentation/snellius_compute.md`
and carry the sources cited there; every number below that is NOT from
that note is labelled *measured* (laptop smoke test, this repo) or
*arithmetic* (computed from measured rates and published table sizes).

## What runs where

| Step | Where | Template | Resumable |
|---|---|---|---|
| env setup (once) | login node / cbuild | `env_setup.sh` | n/a |
| model download (once) | `staging` job | `download_assets.sh` | idempotent |
| decontamination index (rebuilt when eval sets change) | login or rome task | `build_decontam_index.py` | rebuild |
| sampling, 85 languages | `rome` job array, 1 language/task | `sample_corpus_array.sh` | state + dedup log |
| teacher labelling, sat-12l-sm | `gpu_h100`/`gpu_a100` job array, shards/task | `teacher_label_array.sh` | skip-verified shards |
| contamination report | rome task | `measure_contamination.py` | idempotent |

Jobs are at most 1 h walltime: Snellius schedules jobs with walltime <= 1 h
on dedicated short-job nodes with much shorter waits (snellius_compute.md
section 4), and billing covers actual runtime only (section 2), so the
walltime can be generous without SBU cost. Long jobs are also unnecessary:
every step is chunked and resumable.

## Environment

venv + pip is the documented, supported path (snellius_compute.md section
5: `module load 2025`, `Python/3.13.1-GCCcore-14.2.0`, own venv, pip
install). `env_setup.sh` + `requirements.corpus.txt` create
`$PROJECT/sat-cascade/venvs/corpus` (numpy, zstandard, xxhash, datasets,
huggingface_hub, orjson, pytest). The teacher job additionally loads the
EasyBuild PyTorch/CUDA module and pip-installs onnxruntime-gpu (no SURF
module exists for ORT - snellius_compute.md section 5, gap). Apptainer is
the fallback if pip wheels misbehave: build on `rome`/`staging` (never on
the login node), run with `apptainer exec --nv`.

## Data placement

| Path | Content | Why |
|---|---|---|
| `$PROJECT/sat-cascade/corpus/samples/` | jsonl.zst text shards | persistent; ~4-6 GB for 10B chars (*measured* 0.44-0.56 B/char zstd-3: ru 2,005,067 chars -> 1,114,584 B) |
| `$PROJECT/sat-cascade/corpus/targets/` | uint8 teacher targets | persistent; 10B chars -> 10.1 GB (1 B/char + offsets/ids, *measured* on the 1M-char shard) |
| `$PROJECT/sat-cascade/corpus/decontam/` | index parts + merged memmap cache | persistent, ~2.2 GB (1.4 GB parts + 0.77 GB merged cache; rebuilt when eval sources change) |
| `$PROJECT/sat-cascade/hf-cache/` | pre-downloaded models | persistent; written by the staging job only |
| `scratch-shared` (optional) | staging copy for I/O-hot training | purged 14 days after last write; NEVER the only copy |

Rules this follows (snellius_compute.md section 6): scratch is purged
after 6 days (scratch-local) / 14 days (scratch-shared) with no warning
and no backup, so the corpus + targets live in **project space** (500 GB
requested; the pipeline needs ~15-20 GB, leaving room for the student
training runs). Node-local `$TMPDIR` (`--constraint=scratch-node`) is only
worth it for the student-training I/O pattern, not for this pipeline's
sequential shard reads. Home (200 GiB) stays for configs only.

## Offline policy

`download_assets.sh` (staging job) pre-downloads sat-12l-sm and sat-3l-sm
into `$HF_HOME = $PROJECT/sat-cascade/hf-cache`; every GPU job runs with
`HF_HUB_OFFLINE=1`. Sampling jobs need egress for the streaming reads:
SURF's ML team documents open ingress/egress on compute nodes, but a
third-party guide contradicts it (snellius_compute.md section 6, gap), so
the first sampling task also serves as the egress test; if it fails, move
sampling to `staging` partition jobs (2 SBU/thread-hour instead of 1
SBU/core-hour; the volume is ~15-25 GB total, fine for staging).

## SBU estimate

Rates: H100 192, A100 128, CPU thin 1 per core-hour, staging 2 per
thread-hour (snellius_compute.md section 2; EUR 17 per 1,000 SBU
institutional tariff).

| Step | Arithmetic | Estimate | SBU |
|---|---|---|---:|
| Sampling 10B chars | *measured* ~230k chars/s incl. streaming download, 1 core; 10B chars -> ~12 core-h; assume 3-10x slower production I/O + retries | 40-120 core-h | 40-120 |
| Decontamination scan (inline) | *measured* 0.6 ms/doc median, 2.7-3.0M chars/s incl. index load from the merged memmap cache (loads in <0.1 s); 10B chars | 3-6 core-h | 3-6 |
| Index build (v219+sepp+sateval, all eval variants) | current build ~15 min single core; rebuild per eval-set change | < 10 core-h | < 10 |
| Teacher targets, 10B chars, sat-12l-sm, stride 128 | ~212 MFLOPs/char (*arithmetic* from the plan's s64=400 / s256=106 table) -> 2.1e18 FLOPs; H100 660 TFLOPS at 15-35% MFU -> 3-7 h; + tokenizer 10B chars at ~2M chars/s/core (plan section 1) -> 1.4 core-h spread over the job's 16 cores | 4-10 H100-h | 770-1,920 |
| Teacher targets on A100 instead | 250 TFLOPS at 15-35% MFU -> 7-16 h | 8-16 A100-h | 1,020-2,050 |
| Total (CPU + one GPU route) | | | **~0.8k-2k SBU** |

This fits inside the plan's budget table (report section 6): "Data
preparation and decontamination (CPU) 2,000 to 4,000 core-hours" remains a
safe envelope at 3-50x our measured extrapolation, and "Teacher targets,
2 to 20 H100-hours (400-4,000 SBU)" brackets our 4-10 H100-hour
arithmetic. The measured rates come from the laptop smoke test
(`results/corpus/contamination_smoke1.json`, `run_manifest.json` in
`data/corpus/samples/smoke1`); Snellius network speed is the main unknown,
which is why the sampling row keeps a wide margin. At EUR 17/1,000 SBU
the total is ~EUR 14-34.

## Job discipline

- PID files: every array task writes `logs/<job>.<id>.pid` (PLAN.md rule
  for long runs); kills use only PIDs we started (no `pkill -f`).
- Walltime guard: the teacher loop stops at 50 min and exits; a re-submit
  of the same array continues where it stopped (done shards are skipped
  after `--verify` passes).
- Sampling tasks are idempotent: `state.<lang>.<source>.json` +
  `<lang>.<source>.dedup.bin` (append-only, fsynced) + per-shard sidecars
  mean a re-run replays the stream, skips accepted documents by hash,
  restarts a torn trailing shard and rewinds the dedup log exactly to the
  last closed shard (verified on the laptop: see
  `results/corpus/CORPUS.md`, "Sampler").
