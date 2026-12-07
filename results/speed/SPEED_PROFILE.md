# SaT speed profile on an idle machine (baseline for the 10x goal)

Date: 2026-11-26. All numbers come from the JSON files under `results/speed/` produced by the commands at the end of this document; nothing is claimed that was not run.

**Status: PARTIAL.** The orchestrator stopped the measurement matrix at run 58/104 (CPU needed for another experiment) and asked for this report from the data already on disk. Complete: benchmark text + cuts, the full accuracy matrix (measurement 1, accuracy side), throughput for sat-1l-sm and sat-3l-sm (ONNX), tokenizer statistics incl. the tokenizer floor (measurements 2b/3), and the analytic compute (measurement 4). Not run (stopped): throughput for sat-12l-sm, sat-3l, PyTorch sat-3l-sm, the full-benchmark-text cross-check, the stage breakdown (measurement 2), and the MicroSplit benchmark (measurement 5).

## Machine

- `lscpu` Model name: **AMD Ryzen 5 PRO 7540U w/ Radeon 740M Graphics** (6 cores / 12 threads, SMT2, max 4979 MHz)
- scaling governor: **powersave** (amd_pstate active), 30 GB RAM, NVMe
- This session was the only compute job; other agents only browsed (idle-machine 1-min load without this job's compute: ~1.2-1.5).

## Measurement protocol

- **Load gate**: before every timed run, the 1-minute load average *excluding our own job's recent compute* must be < 1.5.  Own contribution to the 1-min EMA is estimated from an activity ledger (`results/speed/activity.jsonl`): a segment of `n` busy threads that ran `d` s and ended `a` s ago contributes `n*(1-exp(-d/60))*exp(-a/60)`.  Otherwise: wait 15 s and re-poll (all runs eventually passed; per-run poll logs are in the JSONs).
- **Timing**: `time.perf_counter`; 1 warm-up + 3 repetitions per timed quantity; median reported, min..max given.  A wall-clock (`time.time`) vs perf-counter gap > 2 s inside a repetition marks a laptop suspend: the repetition is redone.  This happened once (sat-3l-sm s64b32 t4, rep 2: gap 843 s); the 3 recorded reps are clean.
- **Threads**: one process per (config, threads); OMP/MKL/OPENBLAS/NUMEXPR/VECLIB env pinned before imports; ONNX `SessionOptions.intra_op_num_threads` set and read back (assert; also inter_op=1); `torch.set_num_threads` for PyTorch; `TOKENIZERS_PARALLELISM=false`.
- **End-to-end** = string in -> list of sentences out (`list(SaT.split(text, stride=..., block_size=512, batch_size=...))`, model load excluded).
- Accuracy runs are thread-independent (predictions only); they ran at 12 threads and one config was re-run at 1 and 4 threads to confirm identical macro F1.

## Benchmark text (fixed)

Per test set and variant: the first ~20,000 characters of `data/v219/<tb>/test/<variant>/text.txt`, cut by the project's smoke rule (last paragraph boundary inside the limit if within the last 1,000 chars, else after the last whitespace <= 20,000; `scripts/baselines/common.py:load_slice`); gold/para/units restricted to the cut (`microsplit.probes.load_set`).  Exact cuts: 398,959 chars over 20 slices.

| set | variant | cut at (mode) | chars | gold | para | units |
|---|---|---|---:|---:|---:|---:|
| English-EWT (en) | clean | 19464 (paragraph) | 19,464 | 182 | 51 | 14 |
| English-EWT (en) | nopunct_all_lower | 19999 (whitespace) | 19,999 | 189 | 51 | 14 |
| German-GSD (de) | clean | 19999 (whitespace) | 19,999 | 254 | 0 | 255 |
| German-GSD (de) | nopunct_all_lower | 19995 (whitespace) | 19,995 | 262 | 0 | 263 |
| French-GSD (fr) | clean | 19996 (whitespace) | 19,996 | 153 | 0 | 154 |
| French-GSD (fr) | nopunct_all_lower | 19998 (whitespace) | 19,998 | 158 | 0 | 159 |
| Spanish-AnCora (es) | clean | 20000 (whitespace) | 20,000 | 122 | 9 | 10 |
| Spanish-AnCora (es) | nopunct_all_lower | 19535 (paragraph) | 19,535 | 123 | 10 | 11 |
| Russian-SynTagRus (ru) | clean | 19997 (whitespace) | 19,997 | 177 | 0 | 178 |
| Russian-SynTagRus (ru) | nopunct_all_lower | 19996 (whitespace) | 19,996 | 184 | 0 | 185 |
| Polish-PDB (pl) | clean | 19998 (whitespace) | 19,998 | 306 | 0 | 307 |
| Polish-PDB (pl) | nopunct_all_lower | 19997 (whitespace) | 19,997 | 314 | 0 | 315 |
| Italian-ISDT (it) | clean | 20000 (whitespace) | 20,000 | 182 | 0 | 183 |
| Italian-ISDT (it) | nopunct_all_lower | 19994 (whitespace) | 19,994 | 187 | 0 | 188 |
| Turkish-IMST (tr) | clean | 19997 (whitespace) | 19,997 | 334 | 10 | 11 |
| Turkish-IMST (tr) | nopunct_all_lower | 20000 (whitespace) | 20,000 | 340 | 10 | 11 |
| Hindi-HDTB (hi) | clean | 19999 (whitespace) | 19,999 | 224 | 0 | 225 |
| Hindi-HDTB (hi) | nopunct_all_lower | 19997 (whitespace) | 19,997 | 228 | 0 | 229 |
| Korean-Kaist (ko) | clean | 19998 (whitespace) | 19,998 | 419 | 0 | 420 |
| Korean-Kaist (ko) | nopunct_all_lower | 20000 (whitespace) | 20,000 | 430 | 0 | 431 |

**Timing text** = the full slices `English-EWT__clean` (19,464 chars, 0.246 tokens/char) + `Korean-Kaist__clean` (19,998 chars, 0.578 tokens/char) = **39,462 chars**; these two bracket the tokens/char range of the 10 sets.  (The planned extrapolation cross-check on all 20 slices was stopped; per-slice split times show ko-Kaist costs ~2.4x more per char than en-EWT.)

## 1. SaT speed/accuracy curve - accuracy (COMPLETE)

Macro non-paragraph boundary F1 over the 10 sets (metrics2 `counts_per_unit` in nonpara mode, predictions unioned with paragraph ends, wtpsplit default threshold: 0.25 for *-sm, 0.025 otherwise; block_size 512).  ONNX via `SaT(name, ort_providers=["CPUExecutionProvider"])` per AUDIT.md; PyTorch for sat-3l-sm.

| model | backend | stride | batch | clean F1 | nopunct_all_lower F1 | std F1 (clean) | std F1 (nopunct) |
|---|---|---:|---:|---:|---:|---:|---:|
| sat-1l-sm | onnx | 64 | 32 | 97.43 | 53.35 | 97.65 | 55.90 |
| sat-1l-sm | onnx | 128 | 32 | 97.57 | 53.25 | 97.78 | 55.80 |
| sat-1l-sm | onnx | 256 | 32 | 97.59 | 53.41 | 97.81 | 55.86 |
| sat-1l-sm | onnx | 512 | 32 | 96.27 | 50.37 | 96.49 | 52.55 |
| sat-1l-sm | onnx | 64 | 128 | 97.43 | 53.35 | 97.65 | 55.90 |
| sat-3l-sm | onnx | 64 | 32 | 98.64 | 71.41 | 98.82 | 72.76 |
| sat-3l-sm | onnx | 128 | 32 | 98.74 | 71.32 | 98.88 | 72.64 |
| sat-3l-sm | onnx | 256 | 32 | 98.75 | 71.02 | 98.90 | 72.37 |
| sat-3l-sm | onnx | 512 | 32 | 98.38 | 69.79 | 98.52 | 71.21 |
| sat-3l-sm | onnx | 64 | 128 | 98.64 | 71.41 | 98.82 | 72.76 |
| sat-12l-sm | onnx | 64 | 32 | 99.08 | 84.94 | 99.17 | 85.83 |
| sat-12l-sm | onnx | 128 | 32 | 99.16 | 84.44 | 99.23 | 85.35 |
| sat-12l-sm | onnx | 256 | 32 | 99.20 | 83.27 | 99.27 | 84.24 |
| sat-12l-sm | onnx | 512 | 32 | 99.06 | 81.54 | 99.13 | 82.57 |
| sat-12l-sm | onnx | 64 | 128 | 99.08 | 84.94 | 99.17 | 85.83 |
| sat-3l | onnx | 64 | 32 | 96.96 | 65.11 | 97.19 | 66.39 |
| sat-3l | onnx | 128 | 32 | 97.12 | 64.92 | 97.32 | 66.21 |
| sat-3l | onnx | 256 | 32 | 96.82 | 64.32 | 97.07 | 65.61 |
| sat-3l | onnx | 512 | 32 | 95.60 | 62.72 | 95.94 | 64.03 |
| sat-3l | onnx | 64 | 128 | 96.96 | 65.11 | 97.19 | 66.39 |
| sat-3l-sm | torch | 64 | 32 | 98.64 | 71.45 | 98.82 | 72.79 |
| sat-3l-sm | torch | 128 | 32 | 98.74 | 71.36 | 98.88 | 72.68 |
| sat-3l-sm | torch | 256 | 32 | 98.75 | 70.99 | 98.90 | 72.34 |
| sat-3l-sm | torch | 512 | 32 | 98.38 | 69.84 | 98.52 | 71.26 |
| sat-3l-sm | torch | 64 | 128 | 98.64 | 71.45 | 98.82 | 72.79 |

Checks performed:

- Derived path == library: `predict_proba` + `indices_to_sentences` + newline-split == `SaT.split()` exactly on Turkish-IMST__clean and Hindi-HDTB__clean for sat-3l-sm and sat-3l (the pilot's `--check-split` equivalent, recorded in the acc JSONs).
- ONNX == PyTorch for sat-3l-sm (s64b32: clean 98.64 both; nopunct 71.41 vs 71.45 - fp16 ONNX vs fp32 torch).
- Thread stability (sat-3l-sm onnx s64b32): macro F1 identical at 1, 4 and 12 threads (see table below).
- batch 32 vs 128 at stride 64: identical F1 on every model (batch only changes padding).
- wtpsplit at stride 512 leaves 2 tokens per 512-token period uncovered (`block_size` is reduced to 510 for CLS/SEP; `extract()`'s counts are 0 there -> NaN probabilities -> those subwords can never be predicted as sentence ends; wtpsplit prints a RuntimeWarning).  This is the library's own behavior and part of its measured speed/accuracy trade-off at s512.

| threads | sat-3l-sm onnx s64b32 clean F1 | nopunct_all_lower F1 |
|---:|---:|---:|
| 1 | 98.64 | 71.41 |
| 4 | 98.64 | 71.41 |
| 12 | 98.64 | 71.41 |

## 1b. SaT speed/accuracy curve - throughput (PARTIAL: stopped)

End-to-end chars/s on the 39,462-char timing text, median of 3 reps; format `median (min..max)`; **[gate: ...]** summarises the load check of that run.  Missing cells: not measured (stopped).

### sat-1l-sm (onnx)

| stride | batch | 1 thread | 4 threads | 12 threads |
|---:|---:|---|---|---|
| 64 | 32 | 1,695 (1,686..1,773) | 4,732 (4,647..4,808) | 4,718 (4,278..5,336) |
| 128 | 32 | 3,214 (3,117..3,224) | 8,921 (8,878..9,014) | 9,477 (9,438..10,275) |
| 256 | 32 | 6,304 (6,129..6,343) | 17,651 (17,411..17,775) | 18,858 (18,688..20,001) |
| 512 | 32 | 12,097 (11,477..12,133) | 33,778 (32,981..33,952) | 36,106 (36,073..38,732) |
| 64 | 128 | 1,619 (1,529..1,628) | 4,562 (4,403..4,589) | 5,208 (4,527..5,503) |

    - gate s64b32 t1: all reps started at external<=1.36; 2 poll(s) waited a total of 30s (external up to 1.7 while waiting)
    - gate s64b32 t4: all reps started at external<=1.49; 34 poll(s) waited a total of 510s (external up to 4.6 while waiting)
    - gate s64b32 t12: all reps started at external<=1.43; 10 poll(s) waited a total of 150s (external up to 2.0 while waiting)
    - gate s128b32 t1: all reps started at external<=1.03
    - gate s128b32 t4: all reps started at external<=1.02
    - gate s128b32 t12: all reps started at external<=1.50; 2 poll(s) waited a total of 30s (external up to 1.7 while waiting)
    - gate s256b32 t1: all reps started at external<=1.41
    - gate s256b32 t4: all reps started at external<=1.48
    - gate s256b32 t12: all reps started at external<=1.46; 3 poll(s) waited a total of 45s (external up to 2.4 while waiting)
    - gate s512b32 t1: all reps started at external<=0.95
    - gate s512b32 t4: all reps started at external<=1.22
    - gate s512b32 t12: all reps started at external<=1.44; 2 poll(s) waited a total of 30s (external up to 1.9 while waiting)
    - gate s64b128 t1: all reps started at external<=1.15
    - gate s64b128 t4: all reps started at external<=0.86
    - gate s64b128 t12: all reps started at external<=1.28; 2 poll(s) waited a total of 30s (external up to 1.9 while waiting)

### sat-3l-sm (onnx)

| stride | batch | 1 thread | 4 threads | 12 threads |
|---:|---:|---|---|---|
| 64 | 32 | 569 (567..572) | 1,482 (1,461..1,509) | 1,692 (1,560..1,835) |
| 128 | 32 | 1,170 (1,117..1,171) | 3,099 (3,018..3,134) | 3,082 (2,965..3,252) |
| 256 | 32 | 2,208 (2,160..2,242) | 6,096 (6,072..6,184) | 6,834 (6,537..7,007) |
| 512 | 32 | 4,211 (4,170..4,249) | 11,427 (11,425..11,432) | 14,100 (13,662..14,524) |
| 64 | 128 | 581 (566..584) | 1,527 (1,488..1,527) | 1,739 (1,588..1,802) |

    - gate s64b32 t1: all reps started at external<=0.86
    - gate s64b32 t4: all reps started at external<=1.44; 8 poll(s) waited a total of 120s (external up to 2.7 while waiting); 1 rep redone after wall-perf gap max 843s
    - gate s64b32 t12: all reps started at external<=1.49; 18 poll(s) waited a total of 270s (external up to 3.4 while waiting)
    - gate s128b32 t1: all reps started at external<=1.40; 6 poll(s) waited a total of 90s (external up to 1.9 while waiting)
    - gate s128b32 t4: all reps started at external<=0.88
    - gate s128b32 t12: all reps started at external<=1.43; 7 poll(s) waited a total of 105s (external up to 2.5 while waiting)
    - gate s256b32 t1: all reps started at external<=1.48
    - gate s256b32 t4: all reps started at external<=1.33
    - gate s256b32 t12: all reps started at external<=1.49; 2 poll(s) waited a total of 30s (external up to 1.9 while waiting)
    - gate s512b32 t1: all reps started at external<=1.42; 4 poll(s) waited a total of 60s (external up to 1.9 while waiting)
    - gate s512b32 t4: all reps started at external<=1.45; 4 poll(s) waited a total of 60s (external up to 2.1 while waiting)
    - gate s512b32 t12: all reps started at external<=1.47; 2 poll(s) waited a total of 30s (external up to 1.9 while waiting)
    - gate s64b128 t1: all reps started at external<=1.40; 1 poll(s) waited a total of 15s (external up to 1.7 while waiting)
    - gate s64b128 t4: all reps started at external<=1.41; 18 poll(s) waited a total of 270s (external up to 3.7 while waiting)
    - gate s64b128 t12: all reps started at external<=1.42; 26 poll(s) waited a total of 390s (external up to 3.6 while waiting)

### sat-12l-sm (onnx)

| stride | batch | 1 thread | 4 threads | 12 threads |
|---:|---:|---|---|---|
| 64 | 32 | not measured (stopped) | not measured (stopped) | not measured (stopped) |
| 128 | 32 | not measured (stopped) | not measured (stopped) | not measured (stopped) |
| 256 | 32 | not measured (stopped) | not measured (stopped) | not measured (stopped) |
| 512 | 32 | not measured (stopped) | not measured (stopped) | not measured (stopped) |
| 64 | 128 | not measured (stopped) | not measured (stopped) | not measured (stopped) |


### sat-3l (onnx)

| stride | batch | 1 thread | 4 threads | 12 threads |
|---:|---:|---|---|---|
| 64 | 32 | not measured (stopped) | not measured (stopped) | not measured (stopped) |
| 128 | 32 | not measured (stopped) | not measured (stopped) | not measured (stopped) |
| 256 | 32 | not measured (stopped) | not measured (stopped) | not measured (stopped) |
| 512 | 32 | not measured (stopped) | not measured (stopped) | not measured (stopped) |
| 64 | 128 | not measured (stopped) | not measured (stopped) | not measured (stopped) |


### sat-3l-sm (torch)

| stride | batch | 1 thread | 4 threads | 12 threads |
|---:|---:|---|---|---|
| 64 | 32 | not measured (stopped) | not measured (stopped) | not measured (stopped) |
| 128 | 32 | not measured (stopped) | not measured (stopped) | not measured (stopped) |
| 256 | 32 | not measured (stopped) | not measured (stopped) | not measured (stopped) |
| 512 | 32 | not measured (stopped) | not measured (stopped) | not measured (stopped) |
| 64 | 128 | not measured (stopped) | not measured (stopped) | not measured (stopped) |


Notes on the completed cells (sat-1l-sm and sat-3l-sm, ONNX):

- 12 threads over 4 threads: -1%..+23% across the 10 completed config pairs (median +11%; SMT does not help these 512x768 GEMMs); 4 threads is 2.6-3.1x 1 thread.
- Throughput scales ~1/redundancy: s512/s64 = 7.7x (sat-3l-sm) and 7.1x (sat-1l-sm) at t4, close to the analytic block/stride = 8x.
- batch 128 at stride 64: -4%..+14% across cells, no consistent gain (more padding per forward, fewer calls).

## 2. sat-3l-sm stage breakdown (NOT RUN - stopped)

The stage timing (tokenization / forward / post-processing) for sat-3l-sm ONNX at strides 64/256 and 1/12 threads was not run.  Only the tokenizer floor was measured (complete, below):

| variant | XLM-R tokenizer alone, macro chars/s (1 thread) |
|---|---:|
| clean | 1,973,135 |
| nopunct_all_lower | 1,904,932 |

(Single string per call - the `extract()` pattern - `TOKENIZERS_PARALLELISM=false`; warm-up + 3 reps.  This is the floor for any model that uses this tokenizer; it is 3-4 orders of magnitude above SaT's end-to-end throughput, i.e. SaT's cost is ~entirely the transformer forward - the stage breakdown would quantify the exact split.)

## 3. Tokens per character / bytes per character (COMPLETE)

| set | variant | tokens/char | bytes/char | tokens/word | tokenizer floor (chars/s) |
|---|---|---:|---:|---:|---:|
| English-EWT (en) | clean | 0.246 | 1.000 | 1.47 | 3,465,130 |
| English-EWT (en) | nopunct_all_lower | 0.229 | 1.000 | 1.34 | 3,526,828 |
| German-GSD (de) | clean | 0.224 | 1.013 | 1.44 | 3,694,698 |
| German-GSD (de) | nopunct_all_lower | 0.218 | 1.014 | 1.37 | 3,669,811 |
| French-GSD (fr) | clean | 0.262 | 1.030 | 1.60 | 3,541,128 |
| French-GSD (fr) | nopunct_all_lower | 0.233 | 1.030 | 1.39 | 1,720,986 |
| Spanish-AnCora (es) | clean | 0.237 | 1.019 | 1.44 | 2,009,420 |
| Spanish-AnCora (es) | nopunct_all_lower | 0.223 | 1.019 | 1.33 | 2,001,134 |
| Russian-SynTagRus (ru) | clean | 0.237 | 1.809 | 1.77 | 2,144,715 |
| Russian-SynTagRus (ru) | nopunct_all_lower | 0.218 | 1.832 | 1.58 | 2,387,525 |
| Polish-PDB (pl) | clean | 0.292 | 1.060 | 2.00 | 1,963,774 |
| Polish-PDB (pl) | nopunct_all_lower | 0.263 | 1.061 | 1.76 | 1,717,916 |
| Italian-ISDT (it) | clean | 0.253 | 1.007 | 1.61 | 1,445,672 |
| Italian-ISDT (it) | nopunct_all_lower | 0.228 | 1.007 | 1.40 | 1,736,790 |
| Turkish-IMST (tr) | clean | 0.257 | 1.103 | 2.01 | 1,837,090 |
| Turkish-IMST (tr) | nopunct_all_lower | 0.233 | 1.106 | 1.75 | 1,855,991 |
| Hindi-HDTB (hi) | clean | 0.269 | 2.566 | 1.29 | 1,369,108 |
| Hindi-HDTB (hi) | nopunct_all_lower | 0.259 | 2.591 | 1.29 | 1,401,552 |
| Korean-Kaist (ko) | clean | 0.578 | 2.450 | 2.48 | 1,280,469 |
| Korean-Kaist (ko) | nopunct_all_lower | 0.568 | 2.489 | 2.37 | 1,277,005 |
| **macro (clean)** | | 0.286 | 1.406 | 1.71 | 1,973,135 |
| **macro (nopunct_all_lower)** | | 0.267 | 1.415 | 1.56 | 1,904,932 |

## 4. Analytic compute, MFLOPs per input character (COMPLETE)

FLOPs = 2 x MACs.  Counted: Q/K/V/O projections (4 d^2), attention QK^T + AV (2 x S_mean x d), FFN (2 d x ffn), classifier (d x labels).  Ignored: embedding lookups, LayerNorm, softmax, biases, GELU, residuals.  Every chunk runs as a full (row, 512) padded block; chunk counts per slice come from the exact chunk plan replica with the real token counts, so per-stride redundancy is exact.  S_mean = 512 for the -sm models (full attention); for sat-1l/3l/12l the lookahead mask tril(+48/L) is summed exactly (S_mean 302/272/261).  Full assumptions and per-slice values: `results/speed/mflops.json`.

### SaT models (macro over the 10 clean sets)

| model | layers | labels | s64 | s128 | s256 | s512 |
|---|---:|---:|---:|---:|---:|---:|
| sat-1l | 1 | 111 | 32.4 | 16.5 | 8.5 | 4.6 |
| sat-1l-sm | 1 | 1 | 33.4 | 17.0 | 8.8 | 4.7 |
| sat-3l | 3 | 111 | 95.8 | 48.9 | 25.3 | 13.6 |
| sat-3l-sm | 3 | 1 | 100.1 | 51.1 | 26.4 | 14.2 |
| sat-12l | 12 | 111 | 381.2 | 194.5 | 100.5 | 53.9 |
| sat-12l-sm | 12 | 1 | 400.5 | 204.4 | 105.6 | 56.7 |

### Hypothetical students (macro MFLOPs/input char; no overlap; each unit processed once)

| student | clean | nopunct_all_lower | per-unit MFLOPs |
|---|---:|---:|---:|
| a_subword_tf_4L_d256_ffn1024_w128 | 1.946 | 1.821 | 6.816 (token) |
| b_subword_tf_6L_d384_ffn1536_w256 | 6.736 | 6.304 | 23.593 (token) |
| c_bytefc_dim16_w48_dil1-64 | 0.138 | 0.139 | 0.098 (byte) |
| d_byte_cnn_w128_10L | 1.382 | 1.391 | 0.983 (byte) |
| e_word_bigru_emb64_h256 | 0.555 | 0.565 | 3.343 (word) |

Student assumptions: (a)/(b) use the same XLM-R tokenizer (measured chars/token); (c)/(d) are per BYTE (measured bytes/char); (e) is per whitespace word (measured words/char; hashed-embedding dim 64 assumed; BiGRU = 3(in+hid)hid per direction per layer, layer-2 input 512, head 512->1).

## 5. MicroSplit (pilot-aug best.pt) (NOT RUN - stopped)

The end-to-end benchmark of `results/runs/pilot-aug/best.pt` (torch and a new ONNX export) was not run.  The scripts exist and are ready: `scripts/speed/bench_micro.py` (torch/onnx, threads, breakdown: candidate extraction vs forward), `scripts/speed/export_onnx_pilot.py` (new export path; `scripts/export_onnx.py` was not edited).  For orientation only (NOT an idle-machine measurement): the pilot's wall-time record under load was 22.1 s for ~1.6M chars at 4 threads (results/pilot/PILOT.md).

## Baseline that a new model must beat by 10x

Reference system: **SaT-3l-sm, ONNX, wtpsplit default split parameters (stride 64, block 512, batch 32), default threshold 0.25** - the configuration the pilot used.

| quantity | value | source |
|---|---|---|
| macro nonpara F1, clean | 98.64 | acc JSON |
| macro nonpara F1, nopunct_all_lower | 71.41 | acc JSON |
| end-to-end, 1 thread | 569 chars/s | time JSON |
| end-to-end, 4 threads | 1,482 chars/s | time JSON |
| end-to-end, 12 threads | 1,692 chars/s | time JSON |
| analytic compute | 100 MFLOPs/input char | mflops JSON |

A 10x-faster replacement must therefore reach roughly **>= 17,000 chars/s end-to-end at 12 threads** (or >= 15,000 at 4 threads) at comparable accuracy.  SaT's own best measured trade-off points: sat-3l-sm s512b32 = 98.38 / 69.79 F1 at 14,100 chars/s (12t); sat-1l-sm s512b32 = 96.27 / 50.37 F1 at 36,106 chars/s (12t).

## Commands (all run from `sat-cascade/` with `.venv/bin/python`)

```bash
# benchmark text + cuts
.venv/bin/python scripts/speed/build_bench_text.py
# measurement 3 + tokenizer floor (1 thread)
.venv/bin/python scripts/speed/tok_stats.py --threads 1
# measurement 4 (analytic; uses tok_stats.json)
.venv/bin/python scripts/speed/mflops.py
# measurement 1 accuracy, one process per config, e.g.:
.venv/bin/python scripts/speed/sat_accuracy.py --model sat-3l-sm --backend onnx --stride 64 --batch 32 --threads 12 --verify-split
.venv/bin/python scripts/speed/sat_accuracy.py --model sat-12l-sm --backend onnx --stride 256 --batch 32 --threads 12
.venv/bin/python scripts/speed/sat_accuracy.py --model sat-3l-sm --backend torch --stride 64 --batch 32 --threads 12
.venv/bin/python scripts/speed/sat_accuracy.py --model sat-3l-sm --backend onnx --stride 64 --batch 32 --threads 1   # stability
# measurement 1 throughput, one process per (config, threads):
.venv/bin/python scripts/speed/sat_timing.py --model sat-3l-sm --backend onnx --stride 64 --batch 32 --threads 4 --text-set time2
# the full matrix (sequential driver, resumable; stopped at 58/104):
nohup .venv/bin/python scripts/speed/run_matrix.py > results/speed/logs/matrix_driver.log 2>&1 &
# this report:
.venv/bin/python scripts/speed/make_report.py
```

Stopped-not-run scripts (ready, see docstrings): `scripts/speed/sat_breakdown.py` (measurement 2), `scripts/speed/export_onnx_pilot.py` + `scripts/speed/bench_micro.py` (measurement 5).

## Raw data (JSON)

- `results/speed/bench_text.json` - cuts, modes, counts
- `results/speed/acc/*.json` - 30 accuracy runs (25 planned + thread-stability; one stray s512b32 t4)
- `results/speed/time/*.json` - 30 timing runs, each with per-rep times, per-slice split, gate poll logs, suspend events
- `results/speed/tok_stats.json`, `results/speed/mflops.json`
- `results/speed/activity.jsonl` - own-activity ledger for the load gate
- `results/speed/logs/` - driver + per-run stdout

## Limitations

- Timing text is 2 slices (39,462 chars), not all 20; the planned bench20 cross-check was stopped.  Per-slice splits inside the JSONs let the en/ko cost asymmetry be accounted for.
- sat-12l-sm, sat-3l (ONNX) and PyTorch sat-3l-sm throughput cells, the sat-12l-sm 1-thread subset run, the stage breakdown and the MicroSplit benchmark are missing entirely (stopped).
- 12-thread runs on a 6-core SMT CPU gain little over 4 threads; governor is `powersave` (laptop, unplugged behavior not controlled).
- One accuracy model download stall (sat-1l-sm s64b128, ~50 min) happened because of a concurrent HF download; the accuracy itself was healthy (total compute 1.1 min) and is unaffected.
- Accuracy runs recorded single-pass wall times at 12 threads under no gate; treat them as informal only.

