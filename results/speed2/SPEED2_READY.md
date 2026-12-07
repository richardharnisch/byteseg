# SPEED2_READY: optimized SaT pipeline, int8 SaT, and student architectures

Phase 0 speed work package (PLAN.md item 2, gate G0b). Status: **ready for
the idle-machine timing run**. Everything below was run on this laptop as a
light job (2 threads, `nice -n 10`); **no wall-clock timing is claimed
anywhere in this file** — throughput/speed numbers come only from
`run_timing.py` on an idle machine, which has NOT been run yet.

Owned files: `scripts/speed2/`, `src/microsplit/fastinfer.py`,
`src/microsplit/students.py`, `results/speed2/`, `tests/test_fastinfer.py`,
`tests/test_students.py`.

## 1. Optimized SaT pipeline (`src/microsplit/fastinfer.py`)

`FastSat` = string(s) -> sentence-end offsets for any SaT ONNX model
(wtpsplit's `model_optimized.onnx`, CPUExecutionProvider, explicit
intra-op threads, inter-op pinned to 1, graph optimization level ALL):

- ONE batched fast-tokenizer pass (XLM-R fast tokenizer, offset mapping,
  `add_special_tokens=False`);
- chunking over TOKENS exactly like wtpsplit's `extract()` (block
  `min(512, max_tokens)` reduced to 510 for CLS/SEP, stride grid, tail
  chunk glued to the text end), replicated chunk-plan verified against
  `microsplit.probes.chunk_plan`;
- batched ONNX runs (tunable `onnx_batch`), chunk rows
  `[CLS] tokens [SEP]` zero-padded, fp16 attention mask (as wtpsplit's ORT
  wrapper feeds);
- overlap averaging with wtpsplit's uniform weighting, accumulated in
  **float32** (wtpsplit accumulates in fp16; measured effect below),
  scatter via `np.bincount` — no Python loop per character or per token
  (loops are per text and per ONNX batch only);
- vectorized token->char mapping: each subword's logit lands on the last
  character of its span (wtpsplit `token_to_char_probs`), valid-token mask
  = non-empty offset span (padding rows carry offset (0,0));
- vectorized sentence-end offsets: model boundaries
  `{prev_nonws(b)+1 : prob[b] > thr}` (whitespace attached to the left
  segment, like `indices_to_sentences`), plus one offset per "\n" cut
  (covers `split_on_input_newlines`: every single newline and every
  paragraph break), plus the final segment end.

### Equivalence to wtpsplit SaT (evidence: `results/speed2/equivalence.json`)

All 20 benchmark slices (10 languages x {clean, nopunct_all_lower}), both
sat-1l-sm and sat-3l-sm, strides 64 and 256, block 512, batch 32, default
thresholds (0.25), 2 threads, ONNX:

| measure | result |
|---|---|
| (model, stride, slice) runs | 80 |
| boundary sets identical to the wtpsplit assembly | **78 / 80** |
| total reference offsets across runs | 19,246 |
| differing offsets | 2 of 19,246 (**99.99 % agreement**) |
| max abs probability difference (vs `SaT.predict_proba`) | **5.3e-4** (tolerance 1e-3) |
| `SaT.split()` spot-checks (assembly replica vs split itself) | all equal (4 full slices) |

The two differing offsets (`results/speed2/equivalence_mismatch.json`) are
threshold-straddling artifacts of wtpsplit's fp16 accumulation: our fp32
pipeline puts the boundary probability at 0.250065 / 0.250008 where
wtpsplit's fp16 pipeline gets 0.249996 / 0.249996 (threshold 0.25). Both
boundary characters sit within 7e-5 of the threshold; the probability
difference at those characters is <= 6.9e-5.

Documented, intentional differences: whitespace characters get probability 0
instead of sigmoid(-inf) = 0; overlap-gap tokens (stride > block only, e.g.
stride 512) get 0 instead of wtpsplit's 0/0 = NaN — no boundary either way
(0 NaN positions occurred at strides 64/256); fp32 instead of fp16
accumulation.

Cross-validation: our fp32 pipeline at stride 256 reproduces the published
macro non-paragraph F1 exactly (`results/speed2/int8_accuracy.json`):
sat-3l-sm 98.75 clean / 71.02 nopunct_all_lower; sat-1l-sm 97.59 / 53.41
(results/speed/tables.md: 98.75 / 71.02 and 97.59 / 53.41).

## 2. int8 SaT (`scripts/speed2/quantize_sat.py`, `int8_accuracy.py`)

The released exports compute in **fp16 throughout** (all initializers fp16,
fp16 attention_mask input, fp16 logits), which `quantize_dynamic` cannot
ingest (fp16 scales rejected by DequantizeLinear; stale fp16 value
annotations). `quantize_sat.py` therefore converts the RAW export
(`model.onnx`, standard ops — the pre-optimized file's com.microsoft fused
ops break the quantizer's shape inference) to a true fp32 graph (lossless,
checked by ORT load + the accuracy control below) and quantizes THAT.
Dynamic-quantization registry coverage: MatMul, Attention, LSTM, Conv,
**Gather (the 250k-row embedding table)**, Transpose,
EmbedLayerNormalization. ORT re-applies load-time graph optimization to
the quantized models (session options: optimization level ALL).

Model sizes (MB):

| model | raw export (fp16) | fp32-converted (quantization input) | int8 pertensor | int8 perchannel | int8 matmul-only (embedding stays fp32) |
|---|---:|---:|---:|---:|---:|
| sat-1l-sm | 399 | 798 | 200 | 200 | 777 |
| sat-3l-sm | 428 | 856 | 215 | 215 | 792 |

The embedding table is the size story: quantizing it halves the model;
quantizing only the encoder MatMuls shrinks almost nothing.

Accuracy (all 20 slices, stride 256, macro non-paragraph F1, identical
units/cuts/thresholds to `scripts/speed/sat_accuracy.py`):

| model | variant | clean | nopunct_all_lower | delta clean | delta nopunct (vs fp32) |
|---|---|---:|---:|---:|---:|
| sat-3l-sm | fp32 (as shipped, model_optimized) | 98.75 | 71.02 | — | — |
| sat-3l-sm | fp32_raw (control: fp32-converted graph) | 98.75 | 71.01 | -0.00 | -0.01 |
| sat-3l-sm | int8 pertensor | 98.65 | 70.53 | -0.10 | -0.49 |
| sat-3l-sm | int8 perchannel | 98.66 | 71.06 | -0.09 | **+0.04** |
| sat-3l-sm | int8 matmul_only | 98.66 | 70.55 | -0.09 | -0.47 |
| sat-1l-sm | fp32 | 97.59 | 53.41 | — | — |
| sat-1l-sm | fp32_raw (control) | 97.59 | 53.39 | -0.00 | -0.02 |
| sat-1l-sm | int8 pertensor | 97.54 | 52.99 | -0.05 | -0.42 |
| sat-1l-sm | int8 perchannel | 97.50 | 53.20 | -0.09 | -0.21 |
| sat-1l-sm | int8 matmul_only | 97.56 | 52.93 | -0.03 | -0.47 |

Reading: per-channel int8 is the accuracy winner (sat-3l-sm: -0.09 clean,
+0.04 noisy); quantizing the embedding table costs essentially nothing on
top of quantizing the MatMuls (pertensor vs matmul_only differ by < 0.05);
the fp32 conversion itself is accuracy-neutral (control rows). Per-channel
is the variant the timing run should headline. Whether int8 is also
FASTER is hardware-dependent (ORT docs: needs VNNI/AVX512 or Arm dot
product; "not rare to get worse performance" otherwise) — that is exactly
what `run_timing.py` measures.

## 3. Students (`src/microsplit/students.py`, random weights)

S1 deep-narrow subword transformer (`LocalSubwordTransformer`): XLM-R
tokenizer (250k vocab), embedding table at width d (PCA initialization
from SaT's 768-d table implemented as a training-time option,
`init_s1_embeddings_from_sat` / `pca_project`; random init here), L
pre-LN layers, FFN 4d, sliding-window attention (window W = W//2 left +
W-1-W//2 right), one linear head. **One-pass scheme** (`local_chunk_plan`):
chunks of C tokens with overlap W-1 (step C-W+1); every token lies in
exactly one keep region `[start+W//2, end-R)` (first chunk keeps from 0,
tail chunk glued to the text end), so each token is scored exactly once
with its full local context inside its chunk; the overlap is context only,
never averaged (no SaT-style redundancy). Verified by
`test_local_chunk_plan_*`.

S2 byte stem + pooled word transformer (`ByteWordTransformer`): byte
embedding + dilated residual CNN stem over raw bytes, mean-pooling per
whitespace-delimited unit (maximal non-whitespace char run; runs longer
than `patch_chars` split into fixed-size patches — the spaceless-script
fallback; pooling via prefix-cumsum gather, no per-unit loop), local
window transformer over units, one head per unit; the unit's probability
lands on its LAST character (same convention as SaT's subword mapping).
Chunking: the same one-pass scheme over unit indices, with each chunk's
byte window extended by the stem's half receptive field so every kept
unit's pooled bytes see full stem context.

S3 ablation: the pilot ByteFC (`microsplit.model`, read-only;
`results/runs/pilot-aug/best.pt`), exported fresh to ONNX and wrapped in
the same offsets interface (window semantics of
`MicroSplit.predict_proba` kept).

Configs, parameters, ONNX parity (fixed-seed random batch; criterion max
abs diff < 1e-4 on logits AND sigmoid), and analytic compute (same
conventions as `results/speed/mflops.json`: matmuls only, FLOPs = 2*MACs,
embedding lookups/LayerNorm/softmax/GELU/biases ignored; chunks run as
padded static rows, so the padded count = n_chunks * C — the SaT table's
convention — with the honest note that on the ~20k-char benchmark slices
every chunk is full-width anyway):

| student | point | params (embedding) | parity (max abs logit diff) | ONNX fp32 -> int8 (MB) | MFLOPs/char clean (padded) | MFLOPs/char nopunct (padded) |
|---|---|---:|---:|---:|---:|---:|
| S1 8L-d192-W128 | A (~2.6) | 51.76M (48.00M) | 1.5e-06 | 207 -> 52 | **2.70** | 2.50 |
| S1 6L-d192-W128 | A | 50.87M (48.00M) | 1.4e-06 | 204 -> 51 | 2.03 | 1.88 |
| S1 4L-d256-W128 | A | 67.42M (64.00M) | 1.3e-06 | 270 -> 68 | 2.34 | 2.16 |
| S1 6L-d384-W256 | B (~10.6) | 107.44M (96.00M) | 2.1e-06 | 430 -> 108 | 8.48 | 7.78 |
| S1 8L-d320-W256 | B | 90.52M (80.00M) | 2.1e-06 | 362 -> 91 | 8.01 | 7.78 |
| S2 6L-d256-W64 (stem 96->128, dil 1..8) | A | 5.27M | 1.4e-06 | 21 -> 5.5 | **2.69** | 2.75 |
| S2 8L-d448-W128 (stem 128->256, dil 1..16) | B | 20.94M | 1.9e-06 | 84 -> 21 | 12.16 | 12.13 |
| S3 ByteFC pilot (54k params, RF 255) | ablation | 54,369 | 9.5e-06 | 0.2 -> 0.1 | 0.139 | 0.139 |

All parity checks PASS (< 1e-4 by 4-5 orders of magnitude). The S1 point-A
config lands at 2.70 padded MFLOPs/char (budget 2.6); the S1 point-B
configs land at 8.0-8.5 (budget 10.6, under); S2 point-B lands at 12.16
(over — Korean/Hindi's short words give 0.24 units/char; documented, the
timing run decides). Per-slice MFLOPs and unit counts:
`results/speed2/students.json`. S2 units match whitespace words (English:
3,266 units vs 3,257 words on the slice; the extras are long-run patches).

Every student has an end-to-end `string -> sentence-end offsets` path
using the SAME vectorized pre/post-processing as the SaT pipeline
(`StudentS1`, `StudentS2`, `StudentS3`; random weights, so accuracy is not
claimed — speed does not depend on the weights).

## 4. Timing harness (prepared, NOT run): `scripts/speed2/run_timing.py`

One OS process per configuration, sequential, **resumable** (per-config
JSON in `results/speed2/timing/`, rerun skips done configs; PID file), idle
gate before warm-up and every rep (1-min load < 1.5 minus own-activity EMA
from `results/speed2/activity.jsonl`), suspend detection with rep redo,
`time.perf_counter`, 1 warm-up + 5 reps, median + min/max, peak RSS
(`ru_maxrss` per worker), model size, model load time.

Per configuration it measures end-to-end chars/s (string in -> offsets
out) on the 10-language clean benchmark text (199,448 chars), with
per-slice times recorded so **Latin / Cyrillic / Devanagari / Hangul
chars/s come from the same runs**; plus single-string latency on 100-char
and 1,000-char English prefixes (median of 30, 1 thread); plus a teacher
throughput mode (batched `predict_proba` over all 10 slices in one call at
ONNX batch 64/128 — the corpus mode for Snellius target generation).

Configuration matrix:

- `wtpsplit`: SaT.split library default (sat-3l-sm, stride 64, batch 32) —
  the library-default reference line, never the headline;
- `fastsat`: our pipeline, sat-3l-sm, fp32 + int8 (pertensor), strides
  64/128/256/512 (preset `full`) or the point-A stride 256 (preset
  `headline`); perchannel int8 in `full`;
- `student`: all 8 students, fp32 + int8;
- `teacher`: sat-12l-sm and sat-3l-sm through our pipeline, batch 64/128,
  stride 256;
- each at 1 thread and 12 threads; latency configs at 1 thread.

**Exact command for the orchestrator (idle machine only):**

    cd /home/richard/Documents/academics/1b/natural-language-processing-1/name-that-llm/sat-cascade
    nice -n 10 .venv/bin/python scripts/speed2/run_timing.py --preset headline --threads 1 12 --reps 5

(`--dry-run` lists the 64 headline configurations; `--preset full`
extends to 84 with the full stride sweep and per-channel int8; `--force`
re-runs done configs; results land in `results/speed2/timing/` with
`summary.json`.)

**Estimated duration** (extrapolation, NOT a measurement: anchored on the
single measured point in `results/speed/tables.md` — sat-3l-sm onnx
s512b32 at 4 threads = 11,898 chars/s — with stride cost ratios from the
redundancy factors, assumed 12-thread/1-thread ORT scaling of ~2.4x/0.30x
of the 4-thread rate, assumed int8 speed = fp32 speed, and the measured
wtpsplit-default throughput of ~2,000 chars/s at 12 threads from
`results/speed/acc` walls):

- preset `headline`: about 3-4.5 hours total — roughly 35 min at 12
  threads + 2.5-3.5 h at 1 thread; dominated by the 1-thread sat-12l-sm
  teacher mode (~1.5 h) and the 1-thread wtpsplit-default baseline
  (~0.5-1 h);
- preset `full`: about 7-9 hours (adds the s64/s128/s512 sweep at fp32 +
  two int8 variants; the 1-thread stride-64 rows alone are ~3.5 h).

If that is too long, `--reps 3` cuts ~40 %, or run the 12-thread half
first (`--threads 12`), then the 1-thread half in a second idle window.

## 5. Tests

    OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -m pytest \
        tests/test_fastinfer.py tests/test_students.py -q
    -> 105 passed

(test_fastinfer.py: 62 — chunk-plan replica vs `probes.chunk_plan`, the
offsets rule vs a literal transcription of wtpsplit's assembly on 12 edge
cases + randomized stress over real multilingual slices, probability and
boundary equivalence for both models and both strides on real prefixes,
short-text block reduction, batch invariance, empty/whitespace texts.
test_students.py: 43 — one-pass chunk-plan invariants, S1/S2 forward and
ONNX parity, S2 pooling vs a naive loop, patch fallback, analytic MAC
formulas incl. the ByteFC 49,200 MACs/byte cross-check against
`results/speed/mflops.json`, PCA projection, end-to-end smoke for all
three families, S3 parity vs the torch path.)

## 6. What was NOT done / verified here

- No timing numbers of any kind (machine was busy; the timing protocol
  requires an idle machine).
- int8 wall-clock speed: unmeasured (hardware-dependent per ORT docs);
  only size and accuracy are claimed.
- Student accuracy: not claimed (random weights by design).
- The duration estimates in section 4 are extrapolations from one
  measured anchor, labeled as such.
- Snellius GPU teacher throughput: out of scope here (CPU harness only).
