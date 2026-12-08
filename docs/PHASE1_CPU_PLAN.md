# Phase 1 on CPU: plan (provisional until gates G0c and G0b report)

Written 8 December 2026 by the lead orchestrator. `BRIEF.md` wins where this
file disagrees with it. The decisions marked "gate" change when the gate
results arrive; the rest is fixed now so that the pipeline can be built while
Phase 0 runs.

## 1. Situation

- No GPU and no Snellius access yet. One machine: 4 cores, 8 threads,
  15 GB RAM. One heavy CPU job at a time. About 26 days to the ARR deadline.
- The CPU is therefore the scarce resource. Every experiment below has a
  CPU-hour estimate; the estimates are replaced by measurements as they
  arrive (teacher rate from G0c's teacher phase, student training rate from
  the first pilot run, inference rates from G0b).
- Clean-view targets change the economics. The student learns the
  teacher's boundaries on the *clean* text and sees corrupted views of the
  same text. The teacher's accuracy on noisy text therefore does not limit
  the targets; its clean-text accuracy does (sat-3l-sm 98.8, sat-12l-sm
  99.2 on the 10-language subset). sat-3l-sm targets are near-gold and four
  times cheaper than sat-12l-sm targets.

## 2. Scope of the claim

- Primary benchmark: SaT's main benchmark as rebuilt in
  `results/sateval/` (UD v2.13, OPUS100, Ersatz; clean and corrupted with
  Moses-noescape punctuation removal and lowercasing; `exclude_every_k=10`;
  fixed threshold per model).
- Non-inferiority is computed as a paired difference on exactly these sets,
  student against SaT, over the same evaluation units. The subset numbers
  98.8 / 71.0 (v219 bench cut, `nopunct_all_lower`) define the operating
  points but are not the test.
- Language scope (gate: decided after pilot P1a): the pilot uses the ten
  G0c languages (en de fr es ru pl it tr hi ko). The scale-up targets all
  85 SaT languages with fewer characters per language if the pilot's data
  curve shows that 1 to 2 million characters per language suffice;
  otherwise about 20 typologically diverse languages, including the
  languages without spaces (zh, ja, th, km, my). The paper states the scope
  in its title-level claim.

## 3. Method (fixed)

- **Teacher.** sat-3l-sm (point A) and sat-12l-sm (point B), through the
  optimized pipeline, stride 256, probabilities on the clean view, stored
  as uint8 as in distill0.
- **Targets.** Clean-view probabilities mapped onto each corrupted view
  (distill0's mapping code). Ablation: targets from the corrupted view.
- **Views.** Clean, and SaT's own corruption (`corrupt_asr` with Moses
  without HTML escaping, as validated in `results/sateval/SATEVAL.md`
  section 4), plus lowercase-only and punctuation-removal-only views at
  lower rates. Mixing ratios: gate (pilot).
- **Gold supervision.** UD training splits of the covered languages,
  sentences joined as SaT's evaluation joins them, with gold boundary
  labels, mixed into training at a fixed rate. Decontaminated against every
  evaluation set. OPUS100 stays evaluation-only (licence unverified).
- **Student.** `LocalSubwordTransformer` (S1) from
  `src/microsplit/students.py`: XLM-R tokenizer, embedding table
  initialized by PCA projection of SaT's table, pre-LN layers, local
  attention, one-pass inference without overlap averaging. Point A
  candidates: 8L-d192-W128 (2.70 MFLOPs/char) and 6L-d192-W128 (2.03);
  point B: 6L-d384-W256 (8.48) and 8L-d320-W256 (8.01). Which candidate
  carries each point: gate G0b (measured wall-clock ratio, not FLOPs).
- **Loss.** Binary cross-entropy on soft targets at every token, target at
  the last character of the token span (distill0 convention). Gold data
  uses hard labels.
- **Selection.** Checkpoint, threshold and mixing choices on dev data only:
  held-out web dev text with teacher clean-view boundaries, UD dev splits,
  OPUS100 dev where it exists. One fixed threshold per model for all
  corpora. Each final configuration is evaluated on the test sets once; the
  evaluation log is committed (`results/final/TEST_LOG.md`).

## 4. Experiments, in order, with CPU estimates

| ID | Experiment | Data | Estimate | Depends on |
|---|---|---|---|---|
| P1a-A | point-A student, seed 0 | 10 langs, 50M chars, sat-3l-sm clean targets (from G0c) + UD train | 4 to 8 h | G0c teacher phase, G0b |
| P1a-B | point-B student, seed 0 | same data | 10 to 20 h | G0b |
| P1a-curve | point-A student on 12.5 / 25 / 50% of the data | subsets | 4 to 8 h total | P1a-A |
| P1b | decision: language scope, teacher for point B, mixing | dev results only | - | P1a |
| P2-data | sampling, decontamination, teacher labels | scope from P1b | 5 to 15 h | P1b |
| P2-main | main student, seeds 0, 1, 2 | scope from P1b | 3 x 5 to 15 h | P2-data |
| P2-abl | ablations: corrupted-view targets; data size; random vs PCA embeddings; depth vs width; int8 vs fp32 (inference only) | reduced scale where possible | 20 to 40 h | P2-main seed 0 |
| P3-test | one logged test evaluation per final configuration; SaT frontier and other tools on the same sets | test sets | 10 to 20 h | P2 |
| P3-speed | final speed protocol, 1 thread and 8 threads, raw logs | benchmark text | 5 to 8 h | P2 |

Total: roughly 100 to 180 CPU hours. That fits before the deadline only if
the machine is never idle and nothing is run twice. Reduced-scale ablations
are allowed if the paper says so.

## 5. Gates in this phase

- **After P1a (dev only).** If the point-A student is within 0.5 F1 of
  sat-3l-sm on clean dev text and the G0b speed ratio holds, the clean half
  of claim A is on track. The noisy half follows the G0c verdict and the
  kill rule of the research plan (Section 5): if the best student is below
  sat-1l-sm + 5 points on noisy text, noisy parity is dropped and the
  fallback claims of the research plan (Section 7) apply, with the noisy
  gap measured and reported with confidence intervals.
- **Point B.** Pursued if G0b shows a point-B student at least ten times
  faster than sat-12l-sm in the same pipeline.

## 6. Pipeline work that starts now (subagents, light CPU only)

1. Student training: S1 training from distill0-format targets, view mixing,
   gold UD mixing, PCA initialization, resumable checkpoints, dev
   evaluation, threshold selection on dev, ONNX export.
2. Final evaluation: any segmenter (student ONNX, optimized SaT, other
   tools) on SaT's benchmark for a language list, clean and corrupted, with
   per-unit outputs; paired bootstrap (10,000 resamples) and the
   non-inferiority test; a test-set access log.
3. Training-view corruption with SaT's own `corrupt_asr` (Moses-noescape),
   checked against the built `-corrupted-asr-mosesne` evaluation files.
4. Paper skeleton with the official ACL template; number-check script
   skeleton.
5. Snellius job scripts for the same pipeline (prepared, not run).
