# The full 85-language corpus build (one build, parallel samplers)

Task Q21 (driver, tests, plan), finished and verified in Q22; this file is
the operational document for the desktop build (decision: one build for
all 85 languages instead of separate Phase-1/Phase-2 builds; D10's
Phase-1 languages then read a prefix view of it).

## 1. What gets built

All 85 languages of `microsplit.corpus` (SaT's list), each at its tier
budget: 25 high x 200M + 32 mid x 100M + 28 low x 50M =
**9,600,000,000 characters**. Sources per language: en from FineWeb
`sample-10BT`, everything else FineWeb-2 (`FW2_CONFIG`), `--hplt`
languages from HPLT v3; dataset revisions pinned in `tools/plan.py` to
`results/corpus/config_sizes.json` values. Every document passes the
committed pipeline unchanged: newline policy, basic filters, exact
dedup, and the decontamination index with `--on-contaminated drop`
(the index's rules and the Q22 review-R2 fixes are in
`src/microsplit/corpus.py`; the driver only invokes and observes the
sampler).

## 2. Before launching: index rebuild + pins (lead, on codeserver)

The driver refuses to sample unless the index directory contains
`PINS.sha256` matching all three merged arrays (review R2 minor 6 - the
n-gram array is the main protection). After this run the index MUST be
rebuilt (the code refuses pre-Q22 indexes: `normalization_version`).

```
# rebuild (HEAVY: measured peak RSS 10.8 GB and 9.5 min on codeserver,
# 8 Dec 17:01 UTC, /usr/bin/time -v; the earlier "~2.5-3 GB" estimate
# was wrong. Run it alone, without a 4 GiB prlimit, and never on the
# 7.6 GB desktop):
prlimit --as=4294967296 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 19 \
  envs/corpus/bin/python scripts/corpus/build_decontam_index.py --verify

# then write the pin file (sha256sum format), from the index directory:
cd data/corpus/decontam && sha256sum merged.ngrams.npy merged.sent.npy \
    merged.doc.npy > PINS.sha256
```

The rebuild refuses any `data/v219/*` treebank directory that is not in
`lang_map` (R2 minor 7). The new index records
`normalization_version: 2` (apostrophe folding U+02BC/U+02BB, R2 minor
5; build-side newline policy for ja/km/my/zh doc units, R2 minor 3);
`load()` refuses anything older.

Then copy the updated code and the rebuilt index (WITH `PINS.sha256`)
to the desktop clone `/home/richard/sat-cascade-src`, and re-stage the
driver as `/home/richard/p1_driver/build_p1_corpus.sh`. Codeserver
sha256 after Q22 (verify the desktop copies match):

| file | sha256 |
|---|---|
| `scripts/desktop/build_p1_corpus.sh` | `a164ec061b4263ddf0e20d3fc93848807fb393fbfa59ef180db33685832d5d19` |
| `src/microsplit/corpus.py` | `0f26cb5c3d8e468a191e473646611b958464bdb023ef0a905a41bc82b5e8e073` |
| `scripts/corpus/sample.py` | `a6e2aa06057fd87fc17a640a4c1ac1c2471cd65228c5ac5bf2581fd8a7c83e7f` |

(`src/microsplit/devsets.py` is not used by the build; it is the D14
selection-set filter for the training side.)

## 3. The desktop command

Launch only when the desktop has NO other heavy job (D11: a heavy job
peaks at 6.3+ GB of the 7.6 GB and an OOM kill cost G0c 25 minutes):

```
tmux new-session -d -s corpus \
  'bash /home/richard/p1_driver/build_p1_corpus.sh \
   --root /home/richard/sat-cascade-src --plan full --jobs 4 \
   --out /home/richard/sat-cascade-src/data/corpus/full \
   --p1-view /home/richard/sat-cascade-src/data/corpus/p1_view'
```

- `--plan full` resolves all 85 languages with their `tier_budget()`
  budgets; `--langs`/`--chars` still override (the committed P1
  command `--plan p1` keeps its old behaviour).
- `--jobs 4`: up to 4 samplers at once, one language each, one thread
  each, longest budgets first (the 200M high-tier languages start
  first).
- `--p1-view` writes `data/corpus/p1_view/p1_view.json`, the Phase-1
  prefix view (section 6).
- The driver verifies `PINS.sha256` before sampling, then rebuilds
  `MANIFEST.json` after every language (flock-serialized) and logs
  every sampler start/finish with UTC time and kernel peak RSS.

## 4. Recommended `--jobs` (from measured RSS)

Measured on codeserver (this run, real index, invented documents,
single-threaded, `prlimit --as=4GiB`): after `DecontamIndex.load()` the
process sits at 37 MB; after 200 `measure()` calls on ~2.4k-char
documents the resident set plateaus at **VmHWM 801,812 kB (~0.8 GB)** -
the memmapped merged arrays (750 MB n-grams + 32 MB sentences) become
resident as `searchsorted` probes them. A sampler therefore steadies at
roughly 0.8 GB index + ~0.2-0.3 GB interpreter/datasets =
**~1.1 GB per sampler** (Q20b's desktop check build saw "a few hundred
MB" per sampler at startup; the plateau develops over the first
thousands of documents).

Desktop: 7.6 GB RAM, ~7.3 GB free when idle, 12 threads. Leaving
1.5 GB free (the guard's default `--mem-start-gb 1.5`) leaves ~5.8 GB
for samplers: at 1.1 GB/sampler the ceiling is 5. **Recommended
`--jobs 4`** (~4.4 GB of samplers, ~1.4 GB spare for the datasets
streaming buffers, which could not be measured in this run - it has no
network - and for WSL overhead; 4 of 12 threads busy). The start-only
memory guard makes larger values self-limiting rather than dangerous:
a new sampler starts only while `MemAvailable` is above 1.5 GB plus the
largest sampler RSS seen so far, and running samplers are never
signalled (D11).

## 5. Wall time and disk (from the measured rates)

Per-sampler rates measured on the desktop (Q20b check build, idle
machine, streaming download included): en 103,274 chars/s, ru 262,519,
combined 148,228. The desktop's ~9.6 MB/s download is not the
bottleneck at 4 samplers (~0.5-1 MB/s each of parquet+text).

| scenario (4 jobs) | aggregate chars/s | wall time for 9.6B |
|---|---:|---:|
| all languages at en's rate | 413,096 | 6.5 h |
| all at the combined rate (best estimate) | 592,912 | 4.5 h |
| all at ru's rate | 1,050,076 | 2.5 h |

**Best estimate: ~4.5-5 h** of sampler time (add <=20 min of scheduler
poll intervals and manifest rebuilds). Caveat: the rates are
3M-character windows from the start of each stream (Q21's planned
check build, which would have re-measured them on `--plan full`, never
sampled - see section 7), so treat 2.5-6.5 h as the band.

Disk: at the measured zstd-3 compression (en 0.433, ru 0.556, tr 0.439,
xh 0.361 bytes/char) the 9.6B characters are **~3.5-5.4 GB of shards**;
dedup logs add ~8 B per seen document (< 100 MB), sidecars/manifest/
logs are small. The desktop has ~927 GB free; the rebuilt index copy is
~2.2 GB.

## 6. Checking progress, resuming, and the Phase-1 prefix view

```
tail -f /home/richard/sat-cascade-src/data/corpus/full/build.log   # UTC starts/finishes
cat  /home/richard/sat-cascade-src/data/corpus/full/MANIFEST.json  # rebuilt after every language
tmux attach -t corpus                                             # driver stdout
```

Resume after any interruption (crash, reboot, Ctrl-C): re-run the same
tmux command. The `build.lock` flock prevents a second driver on the
same output; per-language locks prevent double samplers; done
languages are skipped (state files); an interrupted language resumes
mid-stream (torn trailing shard discarded, dedup log rewound to the
last closed shard). A language that fails 3 times or exhausts its
stream gets `logs/<lang>.status` and the build continues.

The Phase-1 prefix view (`--p1-view DIR`): for D10's 20 languages,
`DIR/p1_view.json` lists, per language, the shard files plus a
per-shard `docs_view` cut selecting the first 100M characters - the
smallest prefix of WHOLE documents whose cumulative character count
reaches 100M (the crossing document is included in full; a document is
never split; no text is copied). The Phase-1 reader takes, for each
listed shard in order, its first `docs_view` documents via
`microsplit.corpus.iter_jsonl_zst` (the same corpus directory is
read; `chars_view` is within one document of the request). The view is
rewritten automatically whenever a Phase-1 language progresses, under
the same `manifest.lock` as the manifest rebuild.

## 7. Check-build status (Q21/Q22)

Q21's check build (`--plan full --langs en,ta,yo --hplt yo --chars
1000000 --jobs 2 --shard-chars 500000`, output
`data/corpus/q21_check/`) produced **no sampling results**: its 13:27
UTC attempt died at the index check (the then-current index predated
D12 and was refused), it then assembled a working copy of the D12
rebuild at `data/corpus/q21_check/decontam_index/` (2.2 GB, 93.87M
13-gram hashes; sha256 of the source parts recorded in its
`index.json`), and its 14:18 UTC restart stopped at the environment
check when the run hit its price limit - no state files, shards or
manifest exist under `q21_check/`. Q22 could not re-run it: this run
has no network and the HF datasets are not cached, so the per-language
check-build table (source, revision, chars, docs, drops per rule,
chars/s, peak RSS, page-cache sharing) was never measured; the numbers
in sections 4-5 rest on Q20b's desktop measurements and this run's
codeserver RSS measurement instead. The driver behaviours the check
build would have exercised are covered by the test suite
(`tests/test_build_p1_corpus.py`: plan resolution, scheduler order,
start guard, concurrency byte-identity, kill+resume, p1 view, and the
new PINS.sha256 verification).
