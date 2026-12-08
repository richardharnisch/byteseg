# Phase-1 corpus build: driver, check build, and the full-build plan

Task Q20b (8 December 2026). Decision D10 in `docs/STATUS.md` moved the
Phase-1 corpus (20 languages x 100M characters) to the desktop; this file
documents the driver, the check build that validated it, and the exact
command for the full build. The build itself is NOT started by Q20b: the
lead launches it after gate G0c finishes. The corpus pipeline
(`scripts/corpus/sample.py`, `src/microsplit/corpus.py`) is unchanged and
was verified identical on both machines (sha256 below).

## 1. What runs where

- **codeserver** (`/home/richard/sat-cascade`): the repository, the driver
  `scripts/desktop/build_p1_corpus.sh`, this documentation, and the source
  of the decontamination index (`data/corpus/decontam`, 2,209,022,671
  bytes, 14 files, `merged.sent.npy` sha256 `c91ac078...10323d`,
  `merged.doc.npy` sha256 `b6442582...17a0c`).
- **desktop** (WSL2, clone at `/home/richard/sat-cascade-src`, NOT updated
  - no `git pull`, G0c ran from that tree; corpus code identical):
  the driver copy `/home/richard/p1_driver/build_p1_corpus.sh`
  (byte-identical to the repo: sha256 `be1c99203e1eda6d7ff362e4421db5fcbf6c49d30013e4f29e36ff21bad59deb`),
  the venv `/home/richard/sat-cascade-src/envs/corpus` (uv, Python 3.12.9,
  `requirements/corpus.txt`: datasets 5.2.0, numpy 2.5.4, zstandard 0.25.0,
  xxhash 4.1.0), the index copy
  `/home/richard/sat-cascade-src/data/corpus/decontam`
  (`du -sb` = 2,209,022,671 bytes = codeserver; `merged.*.npy` sha256
  match; the merged memmap is fresh, so `DecontamIndex.load()` memmaps
  and never rewrites the index), the Hugging Face cache
  `~/.cache/huggingface` (streaming uses byte ranges; the dataset part of
  the cache stayed at kilobytes for 6M sampled characters), and the
  output directory.

Code parity, checked 2026-12-08 (codeserver / desktop):

| file | sha256 (identical on both) |
|---|---|
| `scripts/corpus/sample.py` | `a6e2aa06057fd87fc17a640a4c1ac1c2471cd65228c5ac5bf2581fd8a7c83e7f` |
| `src/microsplit/corpus.py` | `e7fde783c665d0c584e0b40486372633220b25ad780f7d7ac12af5563b7864ce` |
| `requirements/corpus.txt` | `bfb453edbda99696082878b46adc6f9e9b133bc8df1fa37c0d8edac1132584f4` |

Dataset revisions are pinned in the driver to the values in
`results/corpus/config_sizes.json`: FineWeb `9bb295ddab0e05d785b879661af7260fed5140fc`
(en, config `sample-10BT`), FineWeb-2 `af9c13333eb981300149d5ca60a8e9d659b276b9`
(all other languages, configs from `microsplit.corpus.FW2_CONFIG`).

## 2. The driver

`scripts/desktop/build_p1_corpus.sh` (staged on the desktop as
`/home/richard/p1_driver/build_p1_corpus.sh`, run with `--root
/home/richard/sat-cascade-src`). Options: `--out DIR` (default
`<root>/data/corpus/p1`), `--langs LIST` (default the 20 D10 languages
`en de fr es ru pl it tr hi ko zh ja th ar fa he el vi fi ta`),
`--chars N` (default 100,000,000), `--root DIR`, `--write-tools-only`
(tests). Correct under `bash -n` on both machines; `shellcheck` is not
installed on either machine, so the shellcheck-clean requirement could
not be executed (quoting was reviewed by hand instead).

Per language: one sampler process (`nice -n 19`,
`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`), budget
`--chars`, `--shard-chars 100000000`, `--decontam-index`, 
`--on-contaminated drop`, `--revision` pinned. Up to 3 attempts per
language; a language that still fails (or whose stream ends early) gets a
`logs/<lang>.status` file and the build continues with the next language.
Everything is resumable: re-running the same command skips done
languages (state files) and resumes interrupted ones (the sampler's own
crash-resume: torn shard discarded, dedup log rewound to the last closed
shard). A `flock` on `build.lock` prevents two drivers on one output
directory.

**Counting proxy around `DecontamIndex.measure`.** The sampler's own
stats count contaminated documents as one number
(`skipped_contaminated`), but the manifest must report drops per rule
(exact doc / exact sentence / 13-gram). The driver runs the sampler
through `tools/sample_wrapped.py`, which monkeypatches
`microsplit.corpus.DecontamIndex.__init__` so each index instance gets a
`measure()` that (1) calls the original bound method with the same
arguments, (2) returns its result unchanged, and only (3) appends the
reason string to `decontam.<lang>.reasons` (flushed + fsynced per line)
when the original result says contaminated. The proxy observes only:
`tests/test_build_p1_corpus.py::test_counting_proxy_writes_identical_bytes`
samples the same synthetic stream twice - plain and through the proxy -
and asserts the shard bytes and dedup log are byte-for-byte identical
(sidecars and state equal modulo their timing fields), with the reason
log matching the sampler's own counter per rule. The reason log is also
exact across resumes, unlike the sampler's per-invocation counter.

**Memory guard** (exactly as the Q20 task specified): before each
language, and every 60 s while a sampler runs, `MemAvailable` is read
from `/proc/meminfo`; while it is below 2 GB the sampler is SIGSTOPped
(SIGCONT when it recovers, checked every 15 s), and a sampler is not
started in the first place below 2 GB. Only the driver's own child is
ever signalled - no `pkill`, no `killall`.

**Manifest** (`MANIFEST.json` in the output directory, rebuilt after
every language by `tools/update_manifest.py`): per language status,
source, config, revision, characters, documents, shards (file name,
bytes, sha256, sidecar counts, full-decode `zst_ok`, first-record
check), documents dropped per decontamination rule (from the reason
log), short/junk/dup/seen skips of the final invocation, invocations,
wall and paused seconds, sampler-internal seconds, UTC timestamps, and a
`consistent` cross-check (sidecar totals vs state, shard integrity,
pinned revision/config/budget). `shard_ok` fully decodes every shard;
sha256 values are cached across manifest rebuilds by size+mtime.

## 3. The check build (en, ru; 3M chars each)

Run on the desktop on 2026-12-08, started 12:39:17 UTC in tmux session
`p1check`, finished 12:57:37 UTC, into
`/home/richard/sat-cascade-src/data/corpus/p1_check/`:

```
tmux new-session -d -s p1check "bash /home/richard/p1_driver/build_p1_corpus.sh \
  --root /home/richard/sat-cascade-src \
  --out /home/richard/sat-cascade-src/data/corpus/p1_check \
  --langs en,ru --chars 3000000"
```

(The full build uses session name `p1corpus`; see section 4.)

Results (from `state.*.json`, `decontam.*.reasons` and `MANIFEST.json`):

| lang | source / config | revision | chars | docs | seen | short | junk | dup | dropped per rule | sampler s | chars/s |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| en | fineweb `sample-10BT` | `9bb295dd...` | 3,001,155 | 911 | 1,021 | 103 | 0 | 0 | exact_sentence 7, ngram13 0, exact_doc 0 | 29.06 | 103,274 |
| ru | fw2 `rus_Cyrl` | `af9c1333...` | 3,000,589 | 649 | 711 | 61 | 0 | 0 | exact_sentence 1, ngram13 0, exact_doc 0 | 11.43 | 262,519 |

- Both shards (`en.fineweb-00000.jsonl.zst`, 1,299,087 bytes, sha256
  `9ba07b9a9356cba9b7d0479cf26fdd2facec415a3f292ca518c7e89cb3b7c55a`;
  `ru.fw2-00000.jsonl.zst`, 1,668,707 bytes, sha256
  `a7ee7d1b8ccdcf3bbed45661d59cd99a9ab89a8a644c5e5080a06e8fa7ffd035`)
  passed the full zstd decode (`shard_ok`) and the sidecar/state
  cross-check; `MANIFEST.json` reports `consistent: true` for both.
- Read-back of ALL records (911 + 649): zero newline characters in any
  stored text; 14,739 (en) / 16,472 (ru) collapsed paragraph-break
  offsets retained in `pb`. Letter scripts: en 100.0% Latin; ru 96.5%
  Cyrillic, 3.5% Latin (brand names, normal for web text). Three random
  documents per language (seed 0) read back as coherent Latin-script
  English and Cyrillic-script Russian web text.
- Decontamination drops: 8 documents total (0.51% of 1,560 accepted),
  all via the exact-sentence rule - consistent with the measured rates
  in `results/corpus/CORPUS.md` section 3 (0.39% on the pilot, mostly
  exact-sentence flags on generic short sentences).

**Memory guard in action.** G0c's teacher phase held 5.8-7.0 GB of the
8 GB WSL VM while the check build started, so the guard refused to start
the en sampler for 15 min 19 s (12:39:17-12:54:36, logging MemAvailable
0.7-1.7 GB each minute). After G0c's memory freed (see section 6), both
samplers ran without a single pause (paused_s = 0); ru needed one extra
60 s wait (MemAvailable 2,046,232 kB < 2,097,152 kB at 12:55:37).

## 4. The full build (launched by the lead, after G0c finishes)

Exact command, on the desktop:

```
tmux new-session -d -s p1corpus 'bash /home/richard/p1_driver/build_p1_corpus.sh --root /home/richard/sat-cascade-src'
```

Defaults do the rest: output `/home/richard/sat-cascade-src/data/corpus/p1`,
the 20 D10 languages in order, 100M characters each, pinned revisions,
`--on-contaminated drop`. The driver creates the venv if missing (it
exists), verifies the index against the pinned size/hashes before
sampling, and rebuilds `MANIFEST.json` after every language.

Check progress:

```
tail -f /home/richard/sat-cascade-src/data/corpus/p1/build.log   # driver log (UTC)
cat  /home/richard/sat-cascade-src/data/corpus/p1/MANIFEST.json    # after each language
tmux attach -t p1corpus                                           # driver stdout
```

Resume after any interruption (crash, reboot, Ctrl-C, machine full):
just re-run the same tmux command. The `flock` prevents a second driver
while one runs; done languages are skipped; the interrupted language
resumes mid-stream (the sampler discards a torn trailing shard and
rewinds the dedup log). Do not start it while G0c (or any heavy job)
runs: the guard would hold it, but "one heavy job per machine" applies -
wait for G0c to finish.

## 5. Throughput and the full-build estimate

Measured sampler-internal rates (streaming download included, HF cache
cold for both datasets):

- en (FineWeb sample-10BT): 3,001,155 chars / 29.06 s = **103,274 chars/s**
- ru (FineWeb-2 rus_Cyrl): 3,000,589 chars / 11.43 s = **262,519 chars/s**
- combined (manifest `chars_per_s_sampler`): 6,001,744 chars / 40.49 s =
  **148,228 chars/s**

Competition note: both samples ran at 12:54:36-12:57:37 UTC in the brief
window when G0c's ~6-7 GB process had exited and nothing else was
running, so these rates are close to idle-machine rates. They are,
however, 3M-character windows at the very start of each stream: the
rates embed the desktop's ~9.6 MB/s download and the per-request
overheads of the first parquet row groups; longer runs amortize setup,
but languages with many short documents (more skips per accepted doc)
will sit below ru's rate.

Estimate for the full build (2.0B characters):

| scenario | assumption | sampler time |
|---|---|---|
| optimistic | en at en's rate, other 19 at ru's rate | 968 s + 19 x 381 s = ~2.3 h |
| combined | all 20 at the combined 148.2k chars/s | 2.0B / 148,228 = ~3.7 h |
| conservative | all 20 at en's 103.3k chars/s | 2.0B / 103,274 = ~5.4 h |

Add per language up to one 60 s guard-poll interval (the driver notices
completion on its next poll; <=20 min total) and a manifest rebuild
(seconds). **Best estimate: about 4 hours of sampler time on an idle
desktop, with 2.5-5.5 h as the plausible band.** If it is ever run next
to a heavy job, add the guard's wait/pause time - during the check build
G0c's peak kept the sampler waiting 15 min for 40 s of work, which is
why the full build waits for G0c to finish.

Disk: at the check build's compression (en 0.433, ru 0.556
bytes/char) the 2.0B-character corpus is ~0.9-1.1 GB of shards; the HF
dataset cache grows only by byte-range reads (kilobytes for 6M chars
sampled); the desktop has ~927 GB free.

## 6. G0c observation (for the lead)

The check build's guard log documents an event the lead should know
about: G0c's ~5.8-7.0 GB python exited between 12:53:36 and 12:54:36 UTC
(24-25 minutes after its 12:29:19 UTC launch), before the first corpus
sampler started at 12:54:36. At 13:00 UTC the g0c tmux session and
`results/distill0/driver.pid` were gone, and `driver_desktop.log` ends at
its first line after the skip notes: `[teacher_clean] start
2026-12-08T13:29:19+01:00` - no phase completion, no error line.
`results/distill0/ortgpu_probe/` was touched at 12:54 UTC. Nothing in
this run signalled or killed any process (the guard only ever stops its
own child, and no sampler existed before 12:54:36); the check build
consumed only niced CPU and a few hundred MB of RAM after 12:54. A new
GPU-heavy python (not started by this run) was already running at
13:01:43 UTC, so the lead was actively working on the machine at that
time. This section records the observation only; G0c's state is the
lead's to assess.

Lead's note (13:07 UTC, `docs/STATUS.md` D11). Cause, from the desktop's
`dmesg` and `journalctl --user`: at 12:54:32 UTC the kernel OOM killer
killed G0c's teacher (PID 11097, 4.8 GB resident) while another python
(PID 11983, 2.45 GB) was resident, and systemd then stopped the `g0c`
tmux scope. This run's guard log above shows its sampler did not exist
then, so PID 11983 was not this run's; the GPU python seen at 13:01:43 was
Q17's profiler (`profile_teacher_gpu.py`), not the lead's, and is the
likely source. Two corrections: the `ortgpu_probe/` time read from `ls` on
the desktop is local time (UTC+1), so it is 11:54 UTC (run Q15), not
12:54 UTC; and the throughput of section 5 was measured on an otherwise
idle desktop only because G0c had just died. From D11 on, the full build
runs alone on the desktop.
