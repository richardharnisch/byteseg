# SPEED_FINAL_READY: the final speed harness (Q30)

Work package Q30 (task of 8 Dec 2026 evening): byte students in the timing
harness, int8 byte-student export, CJK speed slices, the `final` preset for
the paper's speed table, and `summarize_final.py`.

**Every number below is a SMOKE CHECK on a busy machine, never a result.**
Codeserver is busy (the lead's runs); nothing here takes a timing
measurement for the paper. All python ran under
`OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 nice -n 19 prlimit --as=8589934592`,
one process at a time. The paper's numbers come only from
`run_timing.py` on an idle machine (SPEED2_READY.md protocol).

Owned files (Q30): `scripts/speed2/run_timing.py`, `common2.py`,
`quantize_sat.py`, `summarize_final.py`, `scripts/speed2/build_cjk_slices.py`,
`scripts/student/export_byte_student.py`, `tests/test_speed_final.py`,
this file, new slices under `results/speed/bench_texts/`, new int8 models
under `results/speed2/int8/`.

## C. CJK speed slices — DONE

The 10 existing slices come from `data/v219/<tb>/test/clean/text.txt`:
`scripts/build_v219.py`'s conllu->clean-text builder
(`microsplit.ud_text.build_from_conllu(..., wrap=False)`) plus the cut
rule `common_speed.compute_slice` (first ~20,000 chars; paragraph boundary
within the last 1,000 chars, else after the last whitespace).
`data/v219` has no zh/ja treebanks, so the new slices are built from the
pinned UD v2.13 test conllu (`data/sateval/external/ud/v2.13/`) through
the SAME two code paths, by `scripts/speed2/build_cjk_slices.py`:

```
$ ... .venv/bin/python scripts/speed2/build_cjk_slices.py
Chinese-GSDSimp__clean: cut 19236 (full) chars 19236 sentences 500 sha256 29e37b90b8d7
Japanese-GSD__clean: cut 19959 (paragraph) chars 19959 sentences 478 sha256 af8c7cd7bae2
bench12clean total chars: 238,643 (bench10clean 199,448 + CJK 39,195)
wrote results/speed2/bench12.json
```

- New files only: `results/speed/bench_texts/Chinese-GSDSimp__clean.txt`
  (19,236 chars; the zh GSDSimp test set is that short, so the cut rule's
  "full" mode applies), `Japanese-GSD__clean.txt` (19,959 chars).
  `git status results/speed/bench_texts/` shows only the two new files;
  the 10 existing slices and `bench_text.json` are untouched
  (bench10clean stays byte-identical, G0b numbers stay comparable).
- These slices are TIMING INPUTS ONLY (per-script throughput, BRIEF
  section 4): no gold labels recorded, no accuracy computed on them, no
  model evaluation runs on them.
- `bench12clean` = the 10 clean slices + zh + ja = 238,643 chars
  (metadata `results/speed2/bench12.json`).
- `common2.py`: `TREEBANKS12`, `LANGS` + zh/ja, `SCRIPT_OF` + zh/ja ->
  "CJK" (Latin, Cyrillic, Devanagari, Hangul, CJK breakdown).

## Smoke byte student (input to A and B)

A small byte student trained with the EXISTING trainer (unedited),
on synthetic/smoke data only, under `$TMPDIR`
(`/home/richard/.hermes-sat-cascade/cache/scratch/q30smoke/`):

```
$ ... train_byte_student.py --size pilot --device cpu --name q30smoke \
    --steps 300 --batch 8 --eval-every 100 --views "clean:1.0" \
    --dev-views clean --dev-langs en --data $TMPDIR/q30smoke/data.json \
    --out $TMPDIR/q30smoke/run --threads 2
size pilot: dim 16 width 48 rf 255 variant res per-byte MACs 49,200 (1.00x the pilot's 49,200)
  en: 28 windows, 27,352 bytes, web 24 docs / 14,323 chars, gold 9 sentences (0.0s)
  dev en: 1117 sentences read, 1066 kept (filter dropped 51), 95,160 chars, views ['clean'] (2.4s)
dev @ step 100: criterion 0.63445 threshold 0.5 (best 0.13850 @ 0)
  saved best.pt (criterion 0.63445)
step 300/300 loss 0.0332 lr 0.00e+00 (41s)
done: best criterion 0.63445 at step 100 (threshold 0.5); artifacts in .../q30smoke
```

Training data: 24 invented documents (14,323 chars; Latin, Cyrillic,
CJK, Hangul, Devanagari invented sentences; synthetic uint8 teacher
targets written through `corpus.TargetStoreWriter`; synthetic gold
conllu).  Dev criterion 0.63445 is a SMOKE number (synthetic targets),
not a result.  Dev set: en UD dev through the trainer's own D14 path.

## B. int8 export of a byte student — DONE (D18 ablation 4)

`scripts/student/export_byte_student.py --int8` writes
`model.int8.onnx` next to `model.onnx` with ONNX Runtime dynamic
quantization.  Variant order: per-channel -> pertensor -> per-channel
Conv-only -> pertensor Conv-only; the FIRST variant whose session loads
and runs on the parity rows is kept (which one is recorded in
student.json under "int8").  fp32-vs-int8 parity recorded in the same
JSON: max abs logit difference on synthetic byte rows (the same
4x4096 rows as the fp32 export parity) + boundary-offset agreement
through `OnnxByteStudent` (the exact bytestudent: inference path) on
4,000 chars of invented NON-TEST text.  Accuracy on dev is the lead's
job afterwards (never computed here).

Smoke run (real output):

```
$ ... export_byte_student.py $TMPDIR/q30smoke/run/q30smoke/best.pt \
    $TMPDIR/q30smoke/exported --int8 --threads 2
checkpoint .../best.pt: variant res dim 16 width 48 dilations (1, 2, 4, 8, 16, 32, 64) rf 255 threshold 0.5 (best criterion 0.6344473007712083 @ step 100)
export: .../exported/model.onnx (0.23 MB, 0.4s)
parity: max |logit diff| = 5.25e-06, max |P diff| = 6.77e-07 on 4x4096 synthetic bytes
int8: kept variant perchannel (0.08 MB, 0.0s)
int8 parity: max |logit diff| = 2.075e-01, max |P diff| = 3.744e-02 on 4x4096 synthetic bytes; boundaries on 4000 invented chars: 99/99 common (int8 99)
end-to-end: OnnxByteStudent segmented 489 chars -> 12 boundary offsets, 297 candidates
wrote .../exported/student.json
```

- Kept variant: **per-channel dynamic** (`quantize_dynamic`,
  `weight_type=QInt8`, `per_channel=True`); the 9 Conv nodes became
  `ConvInteger` (+ 8 `DynamicQuantizeLinear`), sizes
  model.onnx 225,296 B -> model.int8.onnx 81,160 B (0.36x).
- Recorded parity (student.json "int8"): max abs logit diff
  2.075e-01, max abs prob diff 3.744e-02 on 4x4096 synthetic rows;
  boundary agreement on 4,000 invented chars: fp32 99 offsets, int8 99,
  99 common (agreement 1.0).  Quantization noise of a smoke model - the
  numbers describe the pipeline, not the student family's accuracy.
- `final_eval`'s `bytestudent:` system still always runs `model.onnx`
  (unchanged, read-only); the int8 file is an input to the speed
  harness and to the lead's dev accuracy runs.

## A. Byte students in the timing harness — DONE

`run_timing.py --bytestudent DIR` (repeatable; the configuration name
is the directory name) adds configurations (kind `bytestudent`) that
time the exported student end to end: fp32 (`model.onnx`) and, when
present, `model.int8.onnx`, at every thread count of the run and in the
latency block at 1 thread.  The engine (`_load_bytestudent` in
`run_timing.py`) mirrors `final_eval.system_boundary_segmenter`'s
`bytestudent` branch EXACTLY (read-only there): the same class
(`byte_student.OnnxByteStudent`, inheriting `StudentS3`'s
`predict_proba`/`boundary_offsets`), the same construction from
`student.json` (arch -> `build_model(seed=0)`, whose random weights are
never run - only the receptive field drives the window plan; checked
against the declared `receptive_field`), `MicroSplit` with
`student.json`'s threshold, same pre/post-processing.  Same JSON schema
as every other config (`run_worker` unchanged: reps, per-slice medians,
per-script, latency, peak RSS, model size, load time; plus
`onnxruntime_version`, now recorded in every timing JSON).

Parity evidence (deliverable A's exact-equality requirement):
`run_timing.py --check-bytestudent-parity --bytestudent DIR` runs the
harness engine and final_eval's `bytestudent:` segmenter on four
slices and proves the offsets identical; evidence JSON at
`results/speed2/bytestudent_parity.json`.  Real output (smoke student,
2 threads):

```
$ ... run_timing.py --check-bytestudent-parity --bytestudent $TMPDIR/q30smoke/bytefc_smoke --threads 2
  bytefc_smoke English-EWT__clean: harness 175 vs final_eval 175 positions, equal=True
  bytefc_smoke Russian-SynTagRus__clean: harness 255 vs final_eval 255 positions, equal=True
  bytefc_smoke Korean-Kaist__clean: harness 1278 vs final_eval 1278 positions, equal=True
  bytefc_smoke Chinese-GSDSimp__clean: harness 412 vs final_eval 412 positions, equal=True
bytefc_smoke: parity PASS over 4 slices
```

The harness times raw `boundary_offsets` sets; final_eval returns
official label positions via `offsets_to_label_positions`, so the check
compares the harness's offsets converted with the SAME function and
additionally asserts the conversion is injective on each slice (equal
label sets then imply equal raw offset sets).  Slices are timing inputs:
no gold labels are read, no accuracy is computed.

## D. The `final` preset and the duration estimate — DONE (not run: busy machine)

Presets added to `run_timing.py`:

- `final-batchsweep` - the batch sweep that fixes the final preset's
  batch: fastsat sat-1l-sm / sat-3l-sm / sat-12l-sm / sat-3l at stride
  256, ONNX batch {16, 32, 64} (extended to {4, 8, 16, 32, 64} by D27, 9 Dec), fp32 + int8 per-channel, threads 1 and
  4, bench10clean, reps 2 (48 configs).  The final preset then uses,
  per (model, threads), the swept batch with the smallest SUM of median
  fp32 + int8pc pass times - one batch per (model, threads), as the
  preset requires; before the sweep it defaults to 32 (G0b's choice)
  and the dry-run says so per configuration.
- `final` - the paper's table: threads 1, 4 and 8; fastsat sat-1l-sm,
  sat-3l-sm, sat-12l-sm, sat-3l at strides 64/128/256/512, fp32 + int8
  per-channel where the quantized model exists (all four exist, see
  below); wtpsplit library default (reference line only); every
  `--bytestudent` fp32 + int8; latency at 1 thread for the headline
  systems (sat-3l-sm s256 fp32/int8pc, sat-12l-sm s256 fp32/int8pc,
  every byte student).  Text set bench12clean, so per-script
  chars/s covers Latin, Cyrillic, Devanagari, Hangul AND CJK from the
  same runs.
- `final-reduced` - the over-8h proposal (below).

int8 per-channel sat-12l-sm and sat-3l did not exist;
`quantize_sat.py --models sat-12l-sm sat-3l --variants perchannel`
built them (the script now MERGES quantize.json instead of clobbering
it, and takes any frontier model; no accuracy run - the lead runs
accuracy):

```
$ ... quantize_sat.py --models sat-12l-sm sat-3l --variants perchannel
sat-12l-sm perchannel: 281.8 MB (fp32_raw 1113.5 MB), 19s
sat-3l perchannel: 215.0 MB (fp32_raw 856.0 MB), 11s
wrote results/speed2/quantize.json
```

Results/speed2/int8/ is gitignored (50 MB limit, same policy as the
Phase-0 int8 models); `results/speed2/quantize.json` (committed) records
paths, sizes, quantized op counts and walls.  Both load and run through
FastSat (smoke, 2 threads, invented text): sat-12l-sm offsets [9, 33];
sat-3l offsets [9, 17, 33].

**Dry-run and duration estimate.** `--dry-run` lists every
configuration with its swept-batch source and a per-config wall
estimate; totals (with the smoke byte student as the --bytestudent
argument; the lead's real student adds the same config count):

```
$ ... run_timing.py --preset final --bytestudent <dir> --dry-run
111 configurations, 5 already done
estimated wall time for the pending configurations: 25.8 h (+/-30%)
$ ... run_timing.py --preset final-reduced --bytestudent <dir> --dry-run
79 configurations, 5 already done
estimated wall time for the pending configurations: 7.7 h (+/-30%)
$ ... run_timing.py --preset final-batchsweep --threads 1 4 --reps 2 --dry-run
48 configurations, 0 already done
estimated wall time for the pending configurations: 3.8 h (+/-30%)
```

How the estimate is computed (`estimate_seconds` in run_timing.py; all
inputs are G0b's measured numbers, extrapolated with stated ratios,
roughly +/-30%): per config, wall = load_s + (reps+1) x pass_seconds +
30 s process overhead, where pass_seconds = chars(text set) / cps and
cps = G0b anchor cps x model ratio x stride ratio x thread ratio.
Anchors (bench10clean, results/speed2/timing/*.json): fastsat sat-3l-sm
s256 fp32 2,866 / 6,738 chars/s and int8 pertensor 7,303 / 14,946 at
t1 / t4; teacher sat-12l-sm s256b64 684 / 1,675 (its own anchor - no
double ratio); byte student (the pilot ByteFC, same size as the smoke
student) fp32 412,678 / 977,549, int8 125,184 / 286,919; wtpsplit
sat-3l-sm s64b32 797 / 1,792.  Ratios: stride cps ratios per model from
the earlier speed study (results/speed/time, the only measured stride
sweep; used only as RATIOS: sat-3l-sm s64 0.258, s128 0.530, s512 1.907
of s256; sat-1l-sm similar); sat-1l-sm = 2.87x sat-3l-sm cps (same
study); sat-3l ~= sat-12l-sm (equal MACs/char: 3x768^2 vs 12x384^2;
bigger embedding stated); int8pc ~= int8pt (G0b timed pertensor);
t8 = t4 cps x 1.12 (the old study's t12/t4 saturation); bench12clean =
1.197x bench10clean chars.

**The full `final` matrix is over 8 hours (25.8 h).  Proposed reduced
matrix (`final-reduced`, 7.7 h), keeping every frontier model's fastest
settings:**

- sat-12l-sm and sat-3l at strides 256 and 512 only (512 is their
  fastest - every model's throughput increases with stride in the
  measured sweep; 256 is the accuracy-reference stride); their s64/s128
  never are the fastest and no accuracy reference sits there.
- the t8 line (secondary, D2) only for the headline systems
  (sat-1l-sm, sat-3l-sm at all strides, wtpsplit, byte students);
- everything else unchanged (all 4 strides for sat-1l-sm/sat-3l-sm at
  t1/t4, both precisions, swept batch, wtpsplit reference, byte
  students, latency).

Orchestrator commands (idle machine only; resumable per config; the
sweep must run before the final preset so the swept batch is used):

    # 1) batch sweep (~3.8 h; runs fine overnight)
    nice -n 10 .venv/bin/python scripts/speed2/run_timing.py \
        --preset final-batchsweep --threads 1 4 --reps 2
    # 2) the paper's table (reduced matrix, ~7.7 h; full matrix: drop
    #    "final-reduced" for --preset final, ~25.8 h)
    nice -n 10 .venv/bin/python scripts/speed2/run_timing.py \
        --preset final-reduced --bytestudent <export_dir> [--bytestudent ...]
    # 3) the table
    .venv/bin/python scripts/speed2/summarize_final.py

The Q30 presets write `summary__<preset>.json` (never touching G0b's
committed `summary.json`, which only the headline/full presets
rewrite, as before).

## E. `summarize_final.py` — DONE

Reads the timing JSONs of a run and writes `<out>.json` + `<out>.md`
(default `results/speed2/final_table.*`): per system and thread count,
median chars/s with (min-max), per-script chars/s (Latin, Cyrillic,
Devanagari, Hangul, CJK), speed-up against the reference configuration
at the SAME thread count (--ref-a / --ref-b, fnmatch globs with {T} =
thread count; the lead fixes them from accuracy; default
`fastsat__sat-3l-sm__s256b*int8pc__t{T}` and the sat-12l-sm analogue;
the FASTEST matching id is the reference = the conservative speed-up),
latency (joined from the matching `__latency__t1` config), model size,
load time, peak RSS; plus the CPU model and the ONNX Runtime version
(read from the timing JSONs when run_timing recorded it, else the
current environment with the caveat printed).  Smoke check on G0b's
real JSONs (scratch output, not a new result): it reproduces
7,303 / 14,946 chars/s for int8 sat-3l-sm (1.0x ref A) and 56.5x / 65.4x
for the ByteFC pilot - exactly STATUS D13's numbers.

## F. Tests — DONE (11 passed)

`tests/test_speed_final.py`:

- config matrix: the headline preset's 41 t1 configurations and frozen
  texts; --bytestudent naming (directory name; int8 only when
  model.int8.onnx exists; missing exports refused);
  `final` (33 configs per thread count + latency; int8pc rows for all
  four frontier models; bench12clean; batch 32 default with source),
  `final-reduced` (sat-12l-sm/sat-3l keep s256+s512 at t1/t4, no t8 for
  them; headline models keep the full sweep at every thread count),
  `final-batchsweep` (48 configs) and `best_batch` picking the
  argmin-sum batch from fake sweep JSONs (this test caught a real
  regex bug: ids are `s256b16fp32`, not `s256b16__fp32`);
- --bytestudent parity with final_eval on a test-built byte student
  (exact equality + injectivity), the engine's construction (same
  OnnxByteStudent class, threshold from student.json), and a worker
  smoke run (gate disabled; monkeypatched TIMING_DIR; JSON schema,
  latency keys, RSS, ORT version recorded);
- int8 export: `export_byte_student.py --int8` as a subprocess, then
  student.json holds the kept variant, quantized op nodes, fp32-vs-int8
  logit/prob parity, boundary agreement block, sizes and sha256 for
  both files;
- the summarizer on fake timing JSONs: parse_id (incl.
  `bytefc_smoke`-style names), per-script passthrough, speed-ups at
  equal threads against both references, latency join, ORT version
  source, markdown rendering, --pattern filtering.

`tests/test_speed_final.py` 11 passed; neighbouring suites re-run and
green: `tests/test_phase1.py` + `tests/test_paper_numbers.py` (33
passed; the phase-1 helper exports through the extended
export_byte_student.py), `tests/test_final_eval.py` (27 passed).

## What is NOT done / uncertain

- **No timing was taken.** The `final` / `final-reduced` /
  `final-batchsweep` presets were only dry-run; the machine is busy.
  All numbers above are smoke checks or extrapolations.
- The batch sweep has not run (so `best_batch` currently defaults to
  32); the orchestrator must run it before the final preset.
- The duration estimate's ratios are stated assumptions with ~+/-30%
  error: sat-3l ~= sat-12l-sm compute, int8pc ~= int8pt speed, t8 =
  1.12x t4 cps, and the teacher-mode anchor for sat-12l-sm's per-slice
  fastsat time (per-slice calls may be slower than the one-call mode).
- The zh slice is 19,236 chars (the whole UD Chinese-GSDSimp test
  text; the cut rule's "full" mode) - slightly under the ~20k target
  because the treebank is that short.
- CJK slices come from the pinned UD v2.13 test conllu (data/v219 has
  no zh/ja).  They are timing inputs only; no accuracy evaluation runs
  on them here.
- int8 sat-12l-sm / sat-3l models: no accuracy run (the lead's job);
  results/speed2/int8/ is gitignored, so the .onnx files must be
  rebuilt (quantize_sat.py, ~30 s total) on any fresh checkout.
- The smoke byte student lives under $TMPDIR (session scratch); it is
  NOT an artefact - the lead's Phase-1 winner replaces it.


