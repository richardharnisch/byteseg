# Tenfold faster sentence segmentation: research plan

Status: revised draft, 26 November 2026, after an external review. Research
notes: `sat-cascade/research_notes/Tenfold faster sentence segmentation/`.
Measured numbers: `sat-cascade/results/speed/` (laptop, idle, ONNX Runtime).
Throughput tables are still being measured; every speed ratio below is an
operation count, not a wall-clock measurement, unless marked "measured".

## 1. Goal and success criterion

We want a multilingual sentence segmenter that is at least ten times faster
than SaT (Frohmann et al., EMNLP 2024), the current state of the art, at the
same accuracy.

**Baseline: SaT's whole speed-accuracy frontier, fully optimized.** The
frontier covers sat-1l-sm, sat-3l-sm, sat-12l-sm and sat-3l, over stride,
block size and batch size, in ONNX Runtime with graph optimization and with
int8 dynamic quantization. SaT gets the same vectorized pre- and
post-processing that we write for our own models, so that the speed-up
measures the model and not our engineering. We report the speed-up against
SaT's library defaults on a separate line, never as the headline.

**Primary claim (CPU).** At equal accuracy, our model is at least ten times
faster than the matching point of SaT's frontier. We measure end to end, from
input string to output sentences, on one CPU thread and on a full CPU node.
"Equal accuracy" is a non-inferiority test: the lower bound of the 95%
confidence interval of (our F1 minus SaT's F1) must be above -0.5 points on
clean text and above -1.0 point on text without punctuation and casing. The
test is a paired bootstrap over languages and documents. Two operating points
matter most:

- **A:** sat-3l-sm at stride 256 (measured on our 10-language subset: 98.8 F1
  on clean text, 71.0 on noisy text), the model the SaT authors recommend;
- **B:** sat-12l-sm, the most accurate model (99.2 clean, 83.3 to 84.9 noisy,
  depending on stride).

**GPU numbers are secondary.** On a GPU, SaT is probably limited by the host
side, not by the model. At stride 256, sat-3l-sm needs 26 MFLOPs per
character, so an A100 could run the model at about 4 million characters per
second. The XLM-R tokenizer processes about 2 million characters per second
per CPU thread (measured). A tenfold end-to-end gain on GPU would need a
parallel host pipeline and probably a model without a tokenizer. We report
GPU throughput with the host core count, and we do not claim tenfold on GPU.

**Evaluation.** SaT's benchmark, rebuilt with the authors' scripts and
checked against their released per-language results. The paper must
include these tables:

- clean macro F1 over 81 languages (UD, OPUS100, Ersatz);
- the corrupted versions of the same sets, built with SaT's own corruption
  code;
- the SEPP-NLG surprise test set;
- short sequences (sentence pairs, tweets).

Code-switching, TED transcripts, the five languages without spaces and the
ten worst languages go to an appendix. Every model uses one fixed threshold
for all corpora, as SaT does.

## 2. Evidence

**Measured SaT frontier** (10-language subset, macro non-paragraph F1; noisy
= no punctuation, lowercase; operations from the model configurations):

| SaT model | F1 clean, s64 | F1 clean, s256 | F1 noisy, s64 | F1 noisy, s256 | MFLOPs per char, s64 | MFLOPs per char, s256 |
|---|---:|---:|---:|---:|---:|---:|
| sat-1l-sm | 97.4 | 97.6 | 53.4 | 53.4 | 33 | 8.8 |
| sat-3l-sm | 98.6 | 98.8 | 71.4 | 71.0 | 100 | 26 |
| sat-12l-sm | 99.1 | 99.2 | 84.9 | 83.3 | 400 | 106 |

Stride 256 removes most of SaT's eight-fold window overlap at almost no cost
(at most 0.4 points for sat-3l-sm, 1.7 noisy points for sat-12l-sm).

**Measured wall-clock throughput** (laptop: AMD Ryzen 5 PRO 7540U, 6 cores,
12 threads, governor `powersave`; ONNX Runtime; end to end on 39,462
characters of English and Korean text; median of 3 runs, idle machine):

| Model and stride | 1 thread (chars/s) | 12 threads (chars/s) |
|---|---:|---:|
| sat-1l-sm, stride 64 | 1,695 | 4,718 |
| sat-1l-sm, stride 256 | 6,304 | 18,858 |
| sat-3l-sm, stride 64 (library default) | 569 | 1,692 |
| sat-3l-sm, stride 256 (point A) | 2,208 | 6,834 |
| **Tenfold target at point A** | **22,000** | **68,000** |

Stride 256 makes sat-3l-sm 3.9 times faster on one thread at no loss in
accuracy, which confirms that the default configuration is not a fair
baseline. Timings of sat-12l-sm were not completed; they follow in Phase 0.
The laptop has only 6 physical cores, so thread scaling is weak; the final
timing runs on an exclusive Snellius node.

The compute budgets are therefore:

| Target | Operations per character |
|---|---:|
| Point A (one tenth of sat-3l-sm at stride 256) | about 2.6 |
| Point B (one tenth of sat-12l-sm at stride 256) | about 10.6 |

**Clean text: a tenfold gain is very likely.** On clean text, sat-1l-sm is
within 1.2 points of sat-3l-sm, and our 54,000-parameter byte CNN, trained only
on UD, scores 96.3 on 17 UD test sets, 1.5 points below sat-3l-sm. Distilled
multilingual sequence labellers have reached 27 times faster CPU inference
(Tsai et al. 2019, POS accuracy 93.7 against 94.5) and 51 times faster batch
inference (XtremeDistil, ACL 2020, about 95% of the teacher's NER F1, a loss of
about 5 points).

**Noisy text: the gap is the main risk.** sat-1l-sm uses 8.8 MFLOPs per
character, 3.4 times the budget of point A, has gone through SaT's large
corrupted pretraining, and still scores 53.4 noisy against 71.0 for sat-3l-sm.
Depth matters on noisy text: 53, 71 and 85 F1 for 1, 3 and 12 layers. A model
within the point-A budget will plausibly land between 55 and 65 on noisy text,
not at 71. Point B has a four times larger budget and is therefore the more
realistic target for noisy text.

**Novelty.** We found no distilled SaT or WtP and no segmenter that is ten
times faster at SaT-level multilingual accuracy. The closest work changes only
the runtime of SaT's own weights (ONNX, wtpsplit-lite, an OpenVINO int8 port)
or ports Stanza to ONNX (MiniSBD, January 2026, no published speed numbers).
The training principle itself is not new: SaT's pretraining already learns
boundaries from clean-text newlines while it removes punctuation and casing,
and punctuation restoration uses the same idea. Our contribution is an
efficiency result: a much smaller model on SaT's full benchmark, with an
honest frontier comparison.

## 3. Method

**Teacher.** sat-12l-sm, with our own batched ONNX inference on GPU (not the
`split` function of the library), at stride 128 or 256.

**Targets.** The teacher's probabilities on the clean, punctuated view of
each text. The student receives corrupted views of the same text with these
targets. Soft probabilities, not thresholded labels, keep the teacher's own
uncertainty. A second loss term on the teacher's probabilities for the
corrupted view is an ablation only. It gives smoother targets, but it pulls
the student toward the teacher's errors on noisy text, and it multiplies the
teacher cost by the number of views.

**Gold supervision.** SaT's "-sm" models gain part of their accuracy from
supervised training on UD, OPUS100 and NLLB sentences. Without this, our
student would lose on annotation conventions, not on capacity. The student
therefore trains on the same supervised mixture with gold labels.

**Data.** About 10 billion characters over SaT's 85 languages:

- FineWeb-2 (ODC-BY; it covers all 84 non-English SaT languages under ISO
  639-3 codes, which need a mapping);
- HPLT v3, which keeps paragraph newlines (FineWeb-2 does not);
- SaT's own mC4 sample (Hugging Face `markus583/mC4-TEST`, 40.5 GB) as a
  check.

We remove every evaluation sentence by exact hash and 13-gram overlap. TED's
terms forbid training on TED content, so TED stays evaluation-only. One
newline policy for training must agree with how SaT's evaluation joins
sentences and with wtpsplit's `split_on_input_newlines`.

**Corruption.** We use SaT's exact corruption code: Moses punctuation-token
removal, the per-language separators, lowercasing, and the ASR-like and
social-media-like views with SaT's probabilities. We also train on sentence
pairs, because short inputs are a benchmark table.

**Students, in order of priority:**

1. **A deep, narrow subword transformer.** It uses the XLM-R tokenizer. Its
   embedding table is initialized from SaT's embeddings, projected to 192 to
   256 dimensions. It has local attention and processes long text in one
   pass. At a fixed budget, 8 layers of width 192 cost about as much as 4
   layers of width 256, and depth helps on noisy text. The embedding table
   holds lexical knowledge at no extra compute cost.
2. **A byte-level model with downsampling.** A byte CNN stem feeds a small
   transformer over pooled word units. It needs no tokenizer, which matters on
   GPU. A plain byte CNN is an ablation only: it gets about five times less
   compute per position than a subword model at the same budget, and our
   pilot CNN lost to one-feature lookups on noisy text.

**Controls that a reviewer will ask for:**

- compressed SaT itself (width-pruned sat-3l-sm, int8, single pass without
  overlap);
- sat-1l-sm fine-tuned with our recipe, which separates the effect of the
  recipe from the effect of the architecture.

## 4. Speed protocol

- **Hardware.** The headline numbers come from CPU: the laptop, and one
  exclusive Snellius `genoa` node (192 cores) at 1 thread, 1 socket and the
  full node. Secondary numbers come from one A100 and one H100, with the host
  core count stated.
- **Text.** A fixed 10-million-character multilingual sample. We also report
  throughput per script, because Korean and Hindi need about 2.5 bytes per
  character against 1.0 for English.
- **Measurement.** End to end, warm-up, 5 repetitions, median. We also report
  latency on short inputs, memory, model size and load time.
- **Other tools.** The frontier plot also shows Stanza, UDPipe, spaCy senter,
  nnsplit, blingfire, anySeg and MiniSBD.

## 5. Phases and decision gates

**Phase 0: laptop, starting now, about 1 week, no Snellius needed.**

1. **First, the decisive experiment.** Fine-tune sat-1l-sm on fully corrupted
   views, with clean-view targets from sat-3l-sm, on about 50 million
   characters in 10 languages (estimated 1 to 2 CPU hours). This tells us
   whether the recipe adds something that SaT's own training lacks.
2. **Speed and data checks:**
   - Measure the end-to-end speed of each student architecture with random
     weights, against SaT in our optimized pipeline and against int8 SaT.
     Speed does not depend on the weights.
   - Measure teacher throughput with our own batched inference.
   - Estimate label noise: compare sat-12l-sm and sat-3l-sm on clean
     FineWeb-2 text, and check about 200 boundaries by hand in 3 languages.
   - Test the language-code mapping and decontamination on a 1% sample.
3. **Harness.** Rebuild SaT's evaluation suite and reproduce the published
   numbers of sat-3l-sm and sat-12l-sm.
4. **Small student curve.** Train the deep, narrow student on 12.5, 25, 50 and
   100 million characters.

Gate G0:

- **(a) Harness.** Every claimed table reproduces SaT's macro F1 within 0.3
  points, and at least 90% of languages are within 0.5 points, on clean and
  on corrupted text.
- **(b) Speed.** At least one student architecture runs at least 15 times
  faster than SaT at point A, in the same optimized pipeline, on 1 and 12
  laptop threads.
- **(c) Recipe.** In the decisive experiment, noisy F1 rises from 53 to at
  least 63 with clean F1 unchanged. If the gain is below 5 points, the noisy
  half of claim A is not reachable, and Phase 1 targets point B and the clean
  claim only.

**Phase 1: Snellius pilot, about 1 week.** Train on 20 typologically diverse
languages and 2 billion characters with sat-12l-sm targets. Train the two
student families at 2 to 3 sizes each. Measure dev accuracy and CPU speed.

Gate G1:

- A student passes the non-inferiority test at point A or point B at ten
  times the speed.
- Kill rule: if the best student is below sat-1l-sm + 5 points on noisy text
  after 2 billion characters, we stop pursuing noisy-text parity and switch
  to the fallback claims in Section 7.

**Phase 2: scale-up, about 1 to 2 weeks.**

- Train on all 85 languages and about 10 billion characters.
- Train 2 to 3 final students on the frontier, with 3 seeds for the main
  student.
- Run the ablations: targets from the clean view against targets from the
  corrupted view; data size; embedding initialization; depth against width;
  int8.

**Phase 3: evaluation and release, about 1 week.**

- Run the mandatory tables, the speed protocol and the frontier plot.
- Analyse errors per language.
- Release the model, an ONNX file and a pip package.

## 6. Compute budget on Snellius (estimates)

Rates: A100 128 SBU per GPU-hour, H100 192, CPU 1 SBU per core-hour (SURF
documentation); SURF's 2026 institutional tariff is EUR 17 per 1,000 SBU.

| Item | Estimate | SBU |
|---|---|---:|
| Teacher targets, 10B characters, sat-12l-sm, own batched inference | 2 to 20 H100-hours | 400 to 4,000 |
| Student training, about 25 runs (data loading dominates) | 50 to 100 A100-hours | 6,400 to 12,800 |
| SaT baselines and evaluation on GPU | about 10 A100-hours | 1,300 |
| CPU speed benchmarks, exclusive `genoa` node | about 20 node-hours | 3,800 |
| Data preparation and decontamination (CPU) | 2,000 to 4,000 core-hours | 2,000 to 4,000 |
| **Total** | | **about 14,000 to 26,000** |

Request 50,000 SBU (GPU and CPU) and about 500 GB of project space. Home is
limited to 200 GiB, and scratch is purged after 6 to 14 days. Jobs of at most
1 hour run on dedicated short-job nodes, so the work uses short, resumable
jobs and job arrays.

## 7. Expected outcomes and fallbacks

In order of likelihood (my assessment):

1. **A tenfold speed-up on clean text at sat-3l-sm accuracy, on CPU.** Very
   likely.
2. **A tenfold speed-up at point B (sat-12l-sm level).** Plausible, because
   its budget is four times larger.
3. **A tenfold speed-up at point A on noisy text.** Uncertain; gate G0c tests
   it within the first week.

If only outcome 1 holds, a practical and honest result remains:

- the fast model segments punctuated text;
- a router sends spans without punctuation to SaT;
- we report the throughput gain on realistic corpora and SaT-equal accuracy
  on the corrupted benchmark tables.

That result is weaker on the benchmark, but still new.

## 8. Timeline and what I need from you

ACL 2027's ARR deadline is 4 January 2027, 39 days from now, including the
holidays. That is realistic only for a short paper on at most 20 languages,
and only if gate G1 passes by mid-December. Otherwise the next ARR cycle is
the target.

1. **Snellius access.** Use the SURF servicedesk form "Direct institute
   contract" with UvA credentials. Tick both "Snellius GPU" and "Snellius
   CPU" (GPU access is not given by default). Request 50,000 SBU and 500 GB
   of project space. The UvA ICT coordinator approves the request; the
   approval time is not published.
2. **Venue.** January 4 (short paper, 20 languages or fewer) or the next
   cycle.
3. **Go-ahead for Phase 0.** It needs no Snellius time and starts with the
   decisive experiment.
