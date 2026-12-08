# BYTE_STUDENT: byte-level students distilled from SaT teacher targets (Q23)

D13 (docs/STATUS.md) moved the main student to the byte-level ByteFC family
(no tokenizer; the subword students are capped at 2.6x int8 SaT by the
tokenizer).  This work package adds the configurable student family, its
data pipeline (teacher target shards + gold UD + corrupted views), the
trainer, the pre-training speed gate, and the tests.

Owned files: `src/microsplit/byte_student.py`,
`scripts/student/train_byte_student.py`, `tests/test_byte_student.py`,
`results/student/BYTE_STUDENT.md`, and the ONNX/JSON outputs under
`results/student/byte_speedcheck/`.

## 1. The model family (`microsplit.byte_student`)

- `ByteStudentConfig(name, dim, width, dilations, variant, threshold)`:
  the pilot ByteFC dimensions (dim 16, width 48, dilations 1..64, RF 255)
  are the default.  `--rf` accepts any receptive field 2^k-1 (the doubling
  schedule `dilations_from_rf` reproduces the pilot's 255 -> 1..64);
  `--dilations` overrides the schedule explicitly.
- `variant "res"` (default) IS the pilot architecture:
  `microsplit.model.ByteFC` itself, so a checkpoint loads through
  `MicroSplit.load` and runs through the existing ONNX export and timing
  path unchanged (`export_bytefc_onnx`, `students.StudentS3`).
- `variant "gate"`: each residual block's update is gated by a second
  two-sided dilated conv, `h = h + GELU(BN(conv3d(h))) * sigmoid(gate3d(h))`
  - 2x the block MACs.  Measured on the synthetic task (section 4) it is
  NOT cheaper per accuracy point, so `res` stays the default; the trainer
  accepts `--variant gate` for a dev-data comparison if wanted.
- `per_byte_macs(cfg)`: dim*width + n_blocks * 3*width^2 * (2 if gate) +
  width; cross-checked against `students.bytefc_per_byte_macs` (49,200 for
  the pilot) in tests.

### Supervision convention (the one subtle decision)

The teacher's PER-CHARACTER probability p_i = P(boundary after char i) is
stored on the LAST BYTE of char i (verified for Cyrillic, CJK and Thai in
tests), giving each window (bytes, per-byte target values, per-byte
"last byte of a character" mask).  The training loss pairs the logit at
the READOUT byte `starts[i+1]` = (last byte of char i) + 1 with that value:
the readout is exactly the byte `MicroSplit.predict_proba` gathers for
candidate i+1 (logit[b] = P(boundary immediately before byte b)), so the
trained model keeps the ByteFC inference contract and the existing ONNX
export and timing path are used unchanged.  The final boundary of a text
(readout == n_bytes) is never supervised: like at inference, the assembly
adds the final segment end for free.  Gold boundaries are 1.0 at the last
non-whitespace character of every sentence
(`student_data.gold_text_and_targets`); web documents additionally get 1.0
forced at their collapsed paragraph-break positions (the corpus pipeline's
`pb` offsets) - flat web text has no paragraph marker at inference, so the
model must learn them.

### Data pipeline

`build_language_windows(lang, web_shards, gold_files, ...)` mirrors
`student_data.build_language`:

- web: `iter_web_docs` reads one teacher shard (`corpus.TargetShard` dir +
  its jsonl(.zst) text shard through `corpus.iter_jsonl_zst`, ids matched);
  targets are per-character uint8 and must match the text length.
- pieces are cut at whitespace (`cut_pieces`, default 3000 chars); views
  drawn per piece i.i.d. from the mixing weights (default
  `clean:0.34,moses_lower:0.33,nopunct_lower:0.17,lower:0.08,moses_nopunct:0.08`,
  the subword builder's default); each (language, view kind) is built
  through ONE batched `microsplit.views.make_views` call (the benchmark's
  own corruption); clean-view targets are mapped onto the view with the one
  fixed path `student_data.map_piece_targets`
  (`views.map_clean_probs_view` + `spread_full`).
- gold UD: v2.13 train conllu (`# text = ` sentences), optional
  decontamination through `student_data.load_decontam_index` +
  `decontam_gold_sentences`, repeated to the target gold:web char ratio
  (`--gold-weight`, default 0.1; a gold-only spec gets exactly one pass).
- every viewed piece becomes a `ByteDoc` training entry (enc bytes, target
  values at last bytes, last-byte mask); entries are byte-weighted.

### Corpus storage (Q29: disk-backed by default)

Phase 2 (81 languages, about 8.7 GB of arrays) does not fit the 7.6 GB
desktop's RAM, so the trainer now builds the corpus to a cache directory
(`--corpus-cache DIR`, default `<run dir>/corpus_cache`) and samples it
through `np.load(..., mmap_mode="r")` views: flat `enc`/`tbytes` uint8
arrays per language (entries concatenated in build order) plus an
entries table (offset, length, language, source, view).  The last-byte
mask is NOT stored - it is derived from `enc` (`last_byte_mask_from_enc`:
a byte ends a character iff the next byte is a UTF-8 start byte or it is
the entry's last byte; equal to `byte_window_arrays`' `lmask`, proved by
test) - so the cache costs 2 bytes of disk per corpus byte.
`ByteDistillCorpus` is unchanged: `MemmapByteDoc` feeds it memmap views,
and the training stream is bitwise identical to the in-RAM build (tested;
`results/student/MEMMAP_CORPUS.md` measures both paths on a 200M-char
synthetic corpus).  A manifest with the full identity (sha256 of the data
spec, views, Moses backend, piece size, gold weight, seed, decontamination
provenance, builder version) is written LAST and atomically: a killed
build never looks complete, a matching complete cache is reused (resume,
later runs with the same data and seed), a mismatching one is refused.
The builder works language by language, so peak host RAM while building
is bounded by ONE language's pieces.  `--corpus-in-memory` keeps today's
build-everything-in-RAM path for comparison and tests.

`ByteDistillCorpus` samples windows with the pilot trainer's
(`train_lib.TrainCorpus`) reviewed edge semantics: windows inside an entry
mask artificial cuts at `safe = (rf-1)//2`; `--edge-frac` (default 0.05)
anchors windows at REAL text edges with the exact inference edge
condition, and anchored windows supervise only readouts within `half` of
the edge.  The loss is soft BCE (value/255), one mean over every
supervised position of the batch.

### Dev evaluation and the D14 filter

`load_dev_pack` reads the benchmark treebank's UD dev split
(`student_train.ud_treebank_for_lang`, e.g. en -> UD_English-GUM),
preprocesses sentences exactly as SaT's evaluation does, and passes every
sentence through `microsplit.devsets.filter_selection_sentences`
(`--dev-filter require`, the default; `off` is a logged ablation).  The
filter's report is logged per dev set (stdout + `dev_packs.json`).  On the
real treebanks (measured 16:5x-17:0x UTC): en GUM 1117 read / 1066 kept
(51 short overlaps removed), ru Taiga 946 / 939, de GSD 799 / 788
(8 eligible + 3 short - matching D14's own measurement).  Gold = sentence-end offsets of
the kept sentences; corrupted views are built by `views.make_views` with
the gold mapped by `distill0.map_offsets_clean_to_corr`.

Scoring is the benchmark's scorer logic: per-character probabilities
through the true inference path (`byte_predict_proba`, asserted bitwise
equal to `MicroSplit.predict_proba`) -> threshold grid 0.05..0.95 ->
`distill0.boundary_offsets` -> non-paragraph boundary F1 per 10k-char
unit (`metrics2` counts, `distill0.counts_for_offsets`), macro over dev
languages.  The criterion is the macro over languages of the mean over
`--dev-criterion` views (default `clean` = macro clean dev F1) at the
single best grid threshold; the argmax threshold is exported with
best.pt.  One JSON record per evaluation goes to `dev_log.jsonl`; the
per-(lang, view) F1s and the selected threshold ride along.

## 2. The trainer (`scripts/student/train_byte_student.py`)

`--device {cpu,cuda}`, fp32 everywhere (no autocast; cudnn deterministic
on CUDA).  AdamW, linear warm-up (`--warmup`) then cosine decay
(`student_train.make_lr_lambda`), gradient clipping (`--clip`), resumable
`last.pt` (model/optimizer/scheduler/RNG states + step cursor; the corpus
build and window sampling are pure functions of `--seed`), `best.pt` by
the criterion with a deep-copied state dict, `train_log.jsonl` per
`--log-every` steps.  `--stop-after N` ends a leg early WITHOUT changing
the `--steps` schedule (keep `--steps` constant across the legs of one
run; resume-then-continue reproduces the uninterrupted stream bitwise -
tested).  Training refuses to start when the recorded speed check of the
configuration is below the floor (unless `--force`).  The training corpus
is disk-backed by default (`--corpus-cache`, see "Corpus storage (Q29)"
above; `--corpus-in-memory` for the in-RAM build) - on resume the
complete cache is reused (no rebuild), and the cache-identity refusal
fires before the `run_spec` resume check.

## 3. Speed before training (task C)

`--speed-check` exports the UNTRAINED model to ONNX
(`export_bytefc_onnx`) and times it through the existing student timing
path - `students.StudentS3`'s own `predict_proba`/`boundary_offsets`
methods over the 10 frozen clean benchmark slices that
`scripts/speed2/run_timing.py` uses (199,448 chars; TIMING ONLY: no
accuracy is computed on them, they never touch training or selection) -
at 1 and 4 threads, 1 warm-up + `--speed-reps` repetitions, median
chars/s, with the 1-minute load average recorded.  The trainer refuses a
configuration whose 1-thread median is below `--speed-floor` (default
73,000 = the 10x bar over int8 sat-3l-sm's 7,303 chars/s at 1 thread)
unless `--speed-force`.

**This is a quick check on a busy machine, NOT the paper's protocol**
(the paper's numbers come from `run_timing.py` on an idle machine at load
< 1.5).  Codeserver was busy for most of the afternoon (Q22/Q17c
running; earlier attempts recorded load averages 3.7-6.2, and the first
4x attempt measured 69,474 chars/s under peak contention and was
REFUSED - the gate works).  The three recorded checks below ran in the
quietest window available (1-minute load 1.9-3.0, 5 reps;
`results/student/byte_speedcheck/*.json`, which also record the load
average and per-slice medians):

| size | dim x width | dilations | RF | per-byte MACs | params | 1 thread | 4 threads | verdict |
|---|---|---|---|---:|---:|---:|---:|---|
| pilot | 16 x 48 | 1,2,4,8,16,32,64 | 255 | 49,200 (1.00x) | 54,369 | 388,279 | 690,149 | PASS |
| 2x    | 16 x 68 | 1,2,4,8,16,32,64 | 255 | 98,260 (2.00x) | 103,869 | 225,965 | 306,880 | PASS |
| 4x    | 16 x 96 | 1,2,4,8,16,32,64 | 255 | 195,168 (3.97x) | 201,393 | 130,977 | 194,455 | PASS |

Reference points: the pilot's G0b idle measurements were 412,678 /
977,549 chars/s (1/4 threads, `results/speed2/timing/`), so this window
cost the pilot ~6% at 1 thread and ~30% at 4; the 1-thread slowdown from
pilot to 4x is 2.96x for 3.97x MACs (the residual is the fixed per-char
candidate-extraction overhead).  All three sizes clear the 73,000 floor
at 1 thread (the 4x with 1.79x margin); on an idle machine the margins
will be larger, but the paper's speed table must come from the idle
protocol.

## 4. The gated variant: measured, rejected as default

Synthetic language (18 words, 3 terminals, soft teacher 0.95/0.02),
40 docs x 10 sentences, dev 200 sentences, 150 steps, window 2048,
batch 8, seed 0, lr 1.5e-3, views clean:0.6/nopunct_lower:0.4; criterion =
macro clean dev F1:

| config | per-byte MACs | step 0 | step 75 | step 150 |
|---|---:|---:|---:|---:|
| res w48 (the pilot) | 49,200 | 0.2977 | 0.9975 | 0.9975 |
| gate w34 (matched MACs) | 49,130 | 0.3520 | 0.9950 | 0.9851 |
| gate w48 (matched width) | 98,416 | 0.2977 | 0.9900 | 0.9874 |

At matched MACs the gate is not better (0.985-0.995 vs 0.998), and at
matched width it costs 2x MACs for no gain: the plain residual block is
cheaper per accuracy point on this task, so `res` is the default.  The
task saturates near 0.99 for every config, so this only rules the gate
OUT as a clear win; if the lead wants the question re-opened it must be
on real dev data (`--variant gate`), not on the synthetic ceiling.

## 5. The exact desktop training command (GTX 1660 SUPER 6 GB, WSL)

The lead provides `--data` (section 6) and runs, per size:

```bash
cd <sat-cascade> && OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 nice -n 10 \
  .venv/bin/python scripts/student/train_byte_student.py \
  --size 4x --device cuda --name byte-4x-v1 \
  --data data/student/byte_p1_data.json \
  --views clean:0.34,moses_lower:0.33,nopunct_lower:0.17,lower:0.08,moses_nopunct:0.08 \
  --gold-weight 0.1 --piece-chars 3000 --window 4096 --edge-frac 0.05 \
  --steps 12000 --batch 16 --lr 1e-3 --warmup 500 --clip 1.0 --seed 0 \
  --eval-every 1000 --save-every 500 --dev-langs en de fr es ru pl it tr hi ko \
  --dev-views clean nopunct_lower moses_lower --dev-criterion clean \
  --out results/student/byte_runs
```

Notes: run `--speed-check --size 4x` on CODESERVER when idle first (the
floor is a codeserver number; the recorded busy-window check above passes
already).  Keep `--steps` constant across interrupted legs (`--stop-after`
for a leg; resume is automatic from `last.pt`).  The 2x size is the
risk-lower alternative (`--size 2x`); the pilot size is available as the
capacity ablation.  Per-language char caps live in the data JSON.  The
run also builds `<run>/corpus_cache` (about 2x the corpus bytes on disk,
reused across the legs of the run; see "Corpus storage (Q29)" and
`results/student/MEMMAP_CORPUS.md`).

## 6. What the lead must provide

`--data` is a JSON file (or inline string):

```json
{
  "web": [
    {"lang": "en",
     "shards": [
       {"targets_dir": "data/corpus/out/en.fw2/en.fw2-00000.targets",
        "text_shard": "data/corpus/out/en.fw2/en.fw2-00000.jsonl.zst"}],
     "chars": 20000000}
  ],
  "gold": [
    {"lang": "en",
     "files": ["data/sateval/external/ud/v2.13/UD_English-GUM/en_gum-ud-train.conllu"]}
  ]
}
```

- `targets_dir`: a `corpus.TargetShard` directory (probs.u8 /
  offsets.npy / ids.json / meta.json; per-character uint8 teacher
  probabilities, quantization round(255p)).
- `text_shard`: the matching jsonl(.zst) shard (document ids must match
  ids.json; `pb` offsets are used to force paragraph boundaries to 1.0).
  Reading .jsonl.zst needs zstandard (envs/corpus); plain .jsonl works
  everywhere.
- `chars`: cap per language (0 = whole shard); the cap stops after the
  doc that crosses it.
- gold: any train conllu(s) per language; `--decontam-index <dir>` adds
  the exact/13-gram decontamination of gold sentences
  (`student_data.decontam_gold_sentences`; needs the index's hash
  backend - envs/corpus).

Dev is read from `--ud-root` (default
`data/sateval/external/ud/v2.13`) using the benchmark treebank per
language; `--dev-treebank LANG=UD_Treebank` overrides (the smoke tests
and my synthetic runs use it).  Until a language has a dev file it is
skipped with a log line (e.g. Thai-PUD has none).

## 7. Memory and throughput

Measured on codeserver (2 threads, busy; ru_maxrss):

- Training-step memory, batch 16 x window 4096: pilot w48 peak RSS 841 MB
  (~560 MB above the ~280 MB torch/numpy baseline); 4x w96 peak 1,418 MB
  (~1.1 GB of tensors).  On the 6 GB GPU the 4x size at batch 16 x 4096
  is therefore ~2 GB including the CUDA context - comfortable; batch 32
  x 4096 is an estimated ~3-3.5 GB (2x the measured tensors) and still
  fits.  fp32 only.
- Host: the corpus is DISK-BACKED by default (Q29, "Corpus storage"):
  the builder holds ONE language's pieces at a time (a 40M-char language
  measured a ~1.2 GB process peak including transients and the ~230 MB
  interpreter baseline, `results/student/MEMMAP_CORPUS.md`), the loader
  holds only the entries tables and doc objects (~233 MB for 79k
  entries), and the memmap's resident pages are file-backed and
  reclaimable - Phase 2's ~8.7 GB of arrays never sit in RAM next to the
  CUDA context (the cache costs ~5.8 GB of DISK for 2.9 GB of corpus
  bytes).  `--corpus-in-memory` keeps the old path for comparison: ~3
  bytes per character of arrays (enc + target values + last-byte mask)
  plus ~0.4 kB per piece, and each shard is decoded once during build
  (the shard text is transient).
- CPU training throughput (pilot, batch 8 x window 2048, 2 threads,
  busy): 12.1 steps/s = 163,801 supervised readouts/s (100 steps on gold
  UD English-EWT in 8.3 s).  The 4x size is ~4x the MACs per step.

## 8. Tests

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 nice -n 19 \
  .venv/bin/python -m pytest tests/test_byte_student.py -q
-> 20 passed in ~10-20 s (CPU, synthetic; well under a minute)

OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 nice -n 19 \
  .venv/bin/python -m pytest tests/test_byte_corpus_memmap.py -q
-> 34 passed in ~11 s (CPU, synthetic)
```

Coverage: multi-byte target placement (Cyrillic, CJK, Thai) incl. the
readout == MicroSplit gather byte; view mapping through
`views.make_views` + `map_piece_targets` for clean/lower/nopunct_lower/
moses_lower; pb snapping; the sampler's keep rule (artificial cuts
masked, real edges kept, anchored focus, dense supervision, final
boundary never supervised); MACs cross-checked against
`students.bytefc_per_byte_macs`; `byte_predict_proba` == `MicroSplit.predict_proba`
bitwise; the D14 filter's lazy import + monkeypatched stub (report
logged, dropped sentences absent); a 200-step overfit on a synthetic
language reaching macro clean dev F1 >= 0.9 through the REAL trainer
(teacher shards + gold conllu + dev conllu); resume equals uninterrupted
(bitwise model/optimizer/RNG); the three preset sizes (1.00x / 2.00x /
3.97x MACs); the floor gate (refusal, forcing, a real timing round); ONNX
export parity for both variants (max abs logit diff < 1e-4, sigmoid too).

## 9. Not done / uncertain

- No wall-clock accuracy claim of any kind here: the speed numbers in
  section 3 are a busy-machine quick check, not the paper's protocol.
- The CUDA path is untested on this machine (codeserver has no GPU);
  it follows `student_train.py`'s fp32/CUDA conventions (RNG state
  checkpointed, cudnn deterministic) and the desktop command above is
  what exercises it.
- The gate variant is implemented and tested but rejected as the
  default by the synthetic measurement (section 4); re-decide on real
  dev data if desired.
- The trainer reads each web shard once per language build; since Q29 the
  viewed corpus is disk-backed (rebuilt only when the cache identity
  changes, reused across legs and runs), so it is no longer limited to
  capped per-language inputs - Phase 2's 81-language build fits the 7.6 GB
  desktop (`results/student/MEMMAP_CORPUS.md`).  `--corpus-in-memory`
  keeps the in-RAM build for comparison and measurements.
- The dev F1 convention (predictions = `boundary_offsets` over candidate
  probabilities; the final text-end gold offset is a constant miss,
  exactly like the G0c arms and the pilot's evaluate_dev) matches the
  previous phase; a SaT-assembly-style evaluation belongs to the final
  evaluation package, not the selection loop.
