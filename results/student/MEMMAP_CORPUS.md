# MEMMAP_CORPUS: the byte trainer's corpus on disk (Q29)

Phase 2 trains the byte student on all 81 benchmark languages at up to
20M characters each: about 2.9 GB of view bytes, i.e. about 8.7 GB of
in-RAM arrays (`enc` uint8 + `tbytes` uint8 + `lmask` bool, one byte per
UTF-8 byte per array) - on a 7.6 GB (WSL) desktop that also holds the
CUDA context.  `build_language_windows` (Q23) builds that list in RAM;
Phase 1 (20 languages, about 2.2 GB) fit, Phase 2 does not.

This run moves the corpus to a disk-backed cache and measures the two
paths on a synthetic multi-script corpus of 200M characters.

## 1. What is on disk (the design)

`microsplit.byte_student` (Q29), used by
`scripts/student/train_byte_student.py`:

- The builder writes **language by language** (peak host RAM = ONE
  language's pieces + its build transients, never the corpus):
  `<cache>/langs/<lang>/enc.npy` and `tbytes.npy` are the language's
  entries **concatenated in build order** (uint8), `entries.json` is the
  entries table - one row per entry with `(offset, length, lang, source,
  view)`.
- `lmask` is **not stored**: a byte is the last byte of a character iff
  the next byte is a UTF-8 start byte (not a continuation byte
  `0b10xxxxxx`), or it is the entry's last byte
  (`last_byte_mask_from_enc`, the same rule `datax.char_start_bytes`
  uses) - exactly the positions `byte_window_arrays` marks.  Proved
  equal by test (`tests/test_byte_corpus_memmap.py`) over
  Latin/Cyrillic/CJK/Thai/4-byte-emoji/combining-mark texts plus a
  50-string fuzz.  The cache therefore costs 2 bytes of disk per corpus
  byte, not 3.
- `ByteDistillCorpus` is **unchanged**: `MemmapByteDoc` hands it
  `np.load(..., mmap_mode="r")` slice views for `enc`/`tbytes` and a
  derived `lmask`, so the sampler, the edge semantics, the readout
  convention and the entry weighting are the SAME code as the in-memory
  path (R3 answers 1, 2 and 4 untouched).
- **Cache identity** (`manifest.json`, written LAST and atomically - a
  killed build never leaves a cache that looks complete):
  `builder_version`, the sha256 of the data spec (the same value
  `run_spec` stores), the views, the Moses backend (`--moses-backend`,
  D19), piece size, gold weight, seed, and the decontamination
  provenance (index dir, built_at, sha256 of its index.json).  A
  complete cache with a matching identity is reused (trainer resume via
  `--stop-after` legs, and later runs with the same data and seed); a
  mismatching one is refused (`REFUSING to reuse the corpus cache ...`),
  never silently rebuilt; an absent manifest means incomplete: languages
  with a matching `done.json` are kept, the rest are rebuilt, stale
  language dirs are dropped.
- Trainer flags: `--corpus-cache DIR` (default `<run dir>/corpus_cache`)
  and `--corpus-in-memory` (today's path, for comparison and tests).

## 2. Same training stream (bitwise)

- `tests/test_byte_corpus_memmap.py` (34 tests): the derived mask equals
  `byte_window_arrays`' lmask; cache entries equal the in-memory build
  entry by entry (order, lang, source, view, enc, tbytes, lmask) with
  docs backed by real `np.memmap` views; **200 batches bitwise equal**
  (inputs `xs`, readout rows, readout positions, target values) for the
  same seed; a full real-trainer run over the cache equals the
  `--corpus-in-memory` run bitwise (model, optimizer moments, sampler
  RNG state, per-step losses and supervised counts); trainer resume
  reuses the cache without rebuilding and equals the uninterrupted run;
  reuse / refusal / killed-build / damaged-file / stale-dir semantics.
- At 200M-character scale: the first **200 batches of the measurement
  corpus are bitwise equal** in every memmap run (fresh build and two
  reuse runs) against the in-memory run's captured batches
  (1,499,111 supervised positions compared per run).
- The pre-existing trainer tests still pass unchanged:
  `tests/test_byte_student.py` 20 passed (including
  `test_resume_equals_uninterrupted`, which now runs the memmap path by
  default), `tests/test_q26_corruption.py` 28 passed (the
  `--moses-backend` resume refusal fires through the cache-identity
  message), `tests/test_r3_fixes.py` + `tests/test_phase1.py` 12
  passed, `tests/test_triggers.py` + `tests/test_speed_final.py` 21
  passed.  No other test file was edited.

## 3. Measurements

Synthetic multi-script corpus, the existing test helpers' approach at
scale: 5 languages x 40M characters (Latin `en`, Cyrillic `ru`, Greek
`el`, CJK `zh`, Thai `th`; 9,428 docs of ~20k chars, hard-255 teacher
targets with the space fallback, one teacher shard per language, 120
gold conllu sentences per language), 200.02M web characters in total.
Views `clean:0.5,lower:0.5` (the view work is IDENTICAL in both paths -
it measures the corpus storage, not the corruption backends; the default
5-view mix would raise both builds' absolute times, not their
difference), `--piece-chars 3000`, `--gold-weight 0.1` (gold repeats to
10% of web chars), seed 0.  Built corpus: **78,812 entries,
408,741,816 bytes** (2.04 view bytes per web character, gold repetition
included; Latin pulls the average down from the 2.2 of the real mix).

Codeserver, shared (another job running the whole time), every command
under `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 nice -n 19 prlimit
--as=8589934592`, one heavy process at a time, the two paths back to
back.  ru_maxrss is the process high-water mark (includes the
interpreter; the numpy+torch baseline of the measurement script is
~230 MB).  Training: the pilot ByteFC (49,200 MACs/byte), batch 8,
window 2048, 10 warm-up + 100 timed steps, 2 torch threads.

| path | build / load | peak RSS at that point | steps/s (100) | train peak RSS | 1-min load |
|---|---:|---:|---:|---:|---|
| in-memory (run 1) | 132.7 s | 1,919 MB | 5.60 | 2,063 MB | 5.4 -> 6.3 |
| in-memory (run 2) | 110.6 s | 1,919 MB | 5.03 | 2,072 MB | 6.2 -> 6.5 |
| disk-backed (fresh build) | 105.1 s | 1,211 MB | 4.99 | 1,853 MB | 6.5 -> 5.9 |
| disk-backed (reuse, = a resume leg) | 0.6 s | 233 MB | 4.81 | 1,317 MB | 6.0 -> 6.3 |
| disk-backed (reuse, run 2) | 0.7 s | 233 MB | 5.29 | 1,237 MB | 6.2 -> 6.4 |

- **Build peak RSS**: 1,919 MB in RAM vs 1,211 MB on disk for this
  5-language corpus - and the gap grows with the corpus: the in-memory
  peak is the WHOLE corpus (~1.69 GB of arrays + transients over the
  baseline), the disk peak is ONE language's pieces plus its build
  transients (the largest, `zh`: ~315 MB of entry arrays + ~210 MB
  concatenation copies + ~160 MB of doc text + view transients).  At
  Phase-2 scale (81 languages, about 8.7 GB of arrays) the in-memory
  path does not fit the 7.6 GB host at all, while the disk path's build
  peak stays at one language (a 20M-char language is half of the 40M-char
  one measured here).
- **Build time**: no meaningful penalty (105.1 s vs 110.6/132.7 s under
  drifting load; the writes go to the page cache and are cheaper than the
  shard decode they follow).
- **Training steps/s**: at matched 1-minute load (~6.2-6.5) the paths
  agree within the noise band: in-memory 5.03 vs memmap 4.99 (fresh) /
  5.29 (reuse).  The first in-memory run (5.60) enjoyed the quietest
  window (load 5.4).  For reference BYTE_STUDENT.md section 7 measured
  12.1 steps/s for the same config on quieter cores - the absolute
  number is load-bound; the PATH comparison is the point.
- **Sampling cost isolated** (200 batches of 8, warm-up 100, alternating
  runs at load ~6): in-memory 0.45 / 0.85 ms per batch, memmap 1.71 /
  1.14 ms per batch - i.e. sampling from the memmap costs ~+0.3 to
  +1.3 ms per batch (the derived lmask pass over the entry plus the
  page-cache reads), against a ~190-200 ms training step at this size:
  **under 1% of the step; not slower in a way that matters.**
- **Disk**: the cache costs 2 bytes per corpus byte - 788 MB for this
  corpus (2 x 409 MB arrays + 11 MB of entry tables + manifests); the
  raw inputs (text shards + teacher targets) were 929 MB.  Phase 2
  (about 2.9 GB of bytes) needs about 5.8 GB of free disk for the cache.
- **Resume**: a complete matching cache loads in 0.6-0.7 s at 233 MB
  (tables + doc objects + memmap headers; nothing of the corpus itself
  is resident until sampled).

The memmap's resident pages are file-backed and reclaimable: the kernel
evicts them under pressure, unlike the in-memory path's anonymous
arrays, which is exactly the property the 7.6 GB desktop needs (the
CUDA context plus the training tensors must fit regardless of corpus
size).

## 4. Commands (real outputs)

Corpus generation (once, under $TMPDIR, deleted afterwards):

```
$ OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 nice -n 19 prlimit --as=8589934592 \
    .venv/bin/python $Q29_TMP/gen_corpus.py
en: 1914 docs, 40,000,349 chars (29s)
ru: 1913 docs, 40,019,182 chars (30s)
el: 1916 docs, 40,001,164 chars (36s)
zh: 1885 docs, 40,000,413 chars (38s)
th: 1916 docs, 40,000,217 chars (32s)
spec at $Q29_TMP/data.json; total 166s
```

Measurement runs (one JSON line each; `batches_bitwise_equal` compares
the first 200 batches against the in-memory run's captured batches):

```
$ ... .venv/bin/python $Q29_TMP/measure.py inmem
RESULT {"mode": "inmem", ..., "build_s": 132.7, "build_rss_mb": 1919.2,
  "entries": 78812, "total_bytes": 408741816, "batches": ...,
  "steps_per_s": 5.603, "train_rss_mb": 2063.3, ...}
$ ... .venv/bin/python $Q29_TMP/measure.py disk
corpus cache: complete at $Q29_TMP/corpus_cache (78812 entries, 408,741,816 bytes)
compared 200 batches against the in-memory run: bitwise equal
RESULT {"mode": "disk", ..., "build_s": 105.1, "build_rss_mb": 1211.4,
  "batches_compared": 200, "batches_bitwise_equal": true,
  "steps_per_s": 4.991, "train_rss_mb": 1852.8, ...}
$ ... .venv/bin/python $Q29_TMP/measure.py reuse
compared 200 batches against the in-memory run: bitwise equal
RESULT {"mode": "reuse", ..., "load_s": 0.6, "build_rss_mb": 233.5,
  "batches_bitwise_equal": true, "steps_per_s": 4.807,
  "train_rss_mb": 1317.4, ...}
(repeat: inmem 5.033 steps/s @ load 6.2-6.5; reuse 5.293 @ load 6.2-6.4,
 both with batches_bitwise_equal: true)
```

Sampling micro-benchmark (alternating, load ~6):

```
$ ... .venv/bin/python $Q29_TMP/bench_sampling.py memmap
SAMPLE {"path": "memmap", "ms_per_batch": [1.971, 1.643, 1.711], ...}
$ ... .venv/bin/python $Q29_TMP/bench_sampling.py inmem
SAMPLE {"path": "inmem", "ms_per_batch": [0.473, 0.45, 0.426], ...}
$ ... memmap   -> [0.597, 1.137, 1.308]
$ ... inmem    -> [1.07, 0.819, 0.845]
```

Tests:

```
$ OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 nice -n 19 prlimit --as=8589934592 \
    .venv/bin/python -m pytest tests/test_byte_corpus_memmap.py -q
34 passed in 11.03s
```

## 5. Not done / uncertain

- The measurement corpus uses `clean`/`lower` views, not the default
  5-view mix: the Moses backend dominates BUILD time and is identical in
  both paths, so it cancels; the storage comparison (the point here)
  does not depend on the view kinds.  The bitwise-equality tests cover
  `nopunct_lower` (punctuation-drop target mapping) and gold
  decontamination as well.
- Absolute steps/s numbers are load-bound (codeserver ran another job
  the whole time; 1-minute load 5.4-6.5 during the runs, reported per
  run).  The matched-load pairs and the isolated sampling benchmark are
  the comparison that matters; the paper's speed protocol (idle machine)
  is unchanged and unaffected.
- One trainer process per cache directory: two trainers building into the
  same `--corpus-cache` concurrently is not supported (the desktop runs
  one training at a time; a second run with the same data/seed would
  reuse, a different one would be refused).
- The cache is not fsync'd (the atomicity target is a killed process,
  not a machine crash): the manifest is written last via rename, which is
  what "a killed build never looks complete" needs.
- Trainer `config.json` now records the resolved `corpus_cache` path;
  runs made before Q29 resume unchanged (the `run_spec` fields are
  untouched, and their `data_sha256` is computed by the same rule).
