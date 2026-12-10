# Handoff: state of the project on 7 December 2026

This file tells you where the project stands and what to do next. Read it
first, then `SETUP.md` (how to rebuild the environment on a new machine),
then `PLAN.md` (shared plan and working rules) and
`reports/Tenfold faster sentence segmentation.md` (the research plan with
the evidence and the decision gates).

Work stopped on the original laptop on 7 December 2026. That machine will not
be used again. No experiment is running. Do not start an experiment without
the project owner's go-ahead.

## 1. Goal

A multilingual sentence segmenter that is at least ten times faster than SaT
(Segment any Text, Frohmann et al., EMNLP 2024) at equal accuracy. Speed is
measured end to end on CPU (1 thread and a full node) against SaT's fully
optimized speed-accuracy frontier, not against its library defaults.

| Operating point | SaT reference | F1 clean / noisy (10-language subset) | Compute budget for a tenfold student |
|---|---|---|---:|
| A | sat-3l-sm, stride 256 | 98.8 / 71.0 | about 2.6 MFLOPs per character |
| B | sat-12l-sm | 99.2 / 83.3 to 84.9 | about 10.6 MFLOPs per character |

"Noisy" means all punctuation removed and all text lowercased. "Equal
accuracy" is a non-inferiority test: the lower bound of the 95% confidence
interval of (student F1 minus SaT F1) must be above -0.5 on clean text and
above -1.0 on noisy text.

Target venue: ACL 2027 short paper through ARR, deadline 4 January 2027.
Snellius (SURF) access: the project owner planned to request GPU and CPU
access through the UvA "Direct institute contract" form (50,000 SBU, 500 GB
project space). No access existed when work stopped.

## 2. Phase 0 status (laptop phase)

| Item | Gate | Status | Report |
|---|---|---|---|
| SaT evaluation harness | G0a | Built and validated; full reproduction not run | `results/sateval/SATEVAL.md` |
| Optimized SaT pipeline, int8 SaT, student architectures | G0b | Built and tested; timing run not run | `results/speed2/SPEED2_READY.md` |
| Decisive experiment (fine-tune sat-1l-sm on corrupted text with clean-view targets) | G0c | Interrupted: teacher targets done for en, de, fr only | `results/distill0/DISTILL0.md`, `results/distill0/SMOKE.md` |
| Data pipeline for Snellius | - | Built and tested; Slurm templates ready | `results/corpus/CORPUS.md` |

What each finished item showed:

- **Harness (G0a).** It rebuilds SaT's benchmark for all 85 languages from
  the authors' scripts. Protocol details were settled against the authors'
  released per-language results: UD v2.13, `exclude_every_k=10`, Moses
  punctuation removal without HTML escaping, a macro over 81 languages. It
  reproduces the paper's table means (sat-3l-sm 91.63 against the published
  91.6; sat-3l 84.97 against 84.9). In 13 spot checks, clean cells are within
  0.0025 and corrupted cells within 0.51 of the released values. Not rebuilt:
  WASABI lyrics (needs a signed agreement) and two code-switching sets (the
  authors' preprocessing is not public).
- **Speed side (G0b).** The optimized SaT pipeline agrees with `SaT.split`
  on 99.99% of boundaries (2 of 19,246 differ, both at the 0.25 threshold:
  fp32 against fp16) and reproduces SaT's measured F1. Per-channel int8 SaT
  costs no accuracy (sat-3l-sm at stride 256: -0.09 clean, +0.04 noisy) and
  halves the model size. Seven student configurations exist with random
  weights, 2.0 to 2.7 MFLOPs per character (point A) and 8 to 12 (point B),
  all exported to ONNX with parity of about 1e-6. No wall-clock time of any
  student has been measured.
- **Decisive experiment (G0c).** The smoke run validated the full pipeline.
  Its baseline arm (unchanged sat-1l-sm) reproduced the measured SaT numbers
  exactly (97.59 clean, 53.41 noisy at stride 256). The full run stopped
  during the teacher pass. Training and evaluation never ran, so there is no
  G0c verdict yet.
- **Data pipeline.** All 85 SaT languages map to FineWeb-2 and HPLT v3
  configurations (verified against live metadata; even the smallest language
  has at least 500 million characters). Streaming sampler, exact
  deduplication, a decontamination index that covers every evaluation set we
  report (recall 99.79%), uint8 teacher-target storage (about 10 GB per 10
  billion characters), and Slurm job arrays.

## 3. Measured SaT baseline (laptop: AMD Ryzen 5 PRO 7540U, 6 cores)

Accuracy: macro non-paragraph F1 over 10 UD test sets (en, de, fr, es, ru,
pl, it, tr, hi, ko). Throughput: ONNX Runtime, end to end, idle machine,
median of 3 runs, 39,462 characters of English and Korean text. Source:
`results/speed/SPEED_PROFILE.md`.

| Model, stride | F1 clean | F1 noisy | chars/s, 1 thread | chars/s, 12 threads |
|---|---:|---:|---:|---:|
| sat-1l-sm, 64 | 97.4 | 53.4 | 1,695 | 4,718 |
| sat-1l-sm, 256 | 97.6 | 53.4 | 6,304 | 18,858 |
| sat-3l-sm, 64 (library default) | 98.6 | 71.4 | 569 | 1,692 |
| sat-3l-sm, 256 (point A) | 98.8 | 71.0 | 2,208 | 6,834 |
| sat-12l-sm, 64 | 99.1 | 84.9 | not measured | not measured |

The tenfold target at point A on this laptop is therefore about 22,000
characters per second on 1 thread and about 68,000 on 12 threads. These
throughput numbers are hardware-specific. Re-measure every system on the new
machine before you compare.

## 4. Main risk

On clean text, a tenfold student is very likely. On noisy text it is
uncertain. sat-1l-sm already uses 8.8 MFLOPs per character (3.4 times the
point-A budget) and still scores only 53.4 on noisy text, against 71.0 for
sat-3l-sm. Noisy-text accuracy grows with depth (53, 71 and 85 F1 for 1, 3
and 12 layers). Gate G0c tests whether training on corrupted text with
targets from the clean view adds noisy-text accuracy that SaT's own training
lacks. If noisy F1 of the fine-tuned sat-1l-sm does not rise by at least 5
points, the noisy half of point A is out of reach, and the project targets
point B and the clean-text claim instead (see Section 7 of the research
plan).

## 5. Next steps, in order

Run at most one CPU-heavy job at a time. Take every timing measurement on an
idle machine. Each step below needs the owner's go-ahead.

1. **Set up the machine** as described in `SETUP.md`, and run the tests.
2. **Finish the decisive experiment (G0c).** It resumes from its saved state
   and skips the completed languages:
   `setsid nohup bash scripts/distill0/run_full.sh > results/distill0/driver.log 2>&1 &`
   On the laptop the remaining work was estimated at 7.5 to 9 hours. The
   verdict rule is in `results/distill0/DISTILL0.md` and in `PLAN.md`.
3. **Timing run (G0b)** on an idle machine:
   `.venv/bin/python scripts/speed2/run_timing.py --preset headline --threads 1 12 --reps 5`
   (estimated 3 to 4.5 hours on the laptop). Pass: some student is at least
   15 times faster than SaT at point A in the same pipeline.
4. **Harness reproduction (G0a)** on the 10-language subset:
   `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/bin/python scripts/sateval/run_repro.py --models sat-1l-sm sat-3l-sm sat-12l-sm --langs en de fr es ru pl it tr hi ko --corrupt-suffix mosesne --results results/sateval/repro/subset10_main.json`
   (estimated 3 to 5 hours idle). Pass: every claimed table within 0.3 macro
   F1, at least 90% of languages within 0.5.
5. **Phase 1 on Snellius** once access exists and the gates are decided:
   templates in `scripts/corpus/snellius/` (sampling, teacher labelling) and
   the plan in Section 5 of the research plan.

## 6. Earlier work (paused, not part of the current goal)

Before the tenfold goal, the project studied why SaT beats small models on
text without punctuation. Those results stay in the repository and may be
useful for the paper's analysis section:

- `results/pilot/PILOT.md`: a 54,000-parameter byte CNN reaches 96.3 macro
  non-paragraph F1 on 17 UD test sets with punctuation (SaT-3l-sm 97.8) but
  18.7 without punctuation and casing (SaT-3l-sm 65.9).
- `results/lexical/`: lexical baselines. A hashed logistic regression reaches
  92 to 99 F1 without punctuation on Korean and Hindi, where a closed set of
  sentence-final words marks the end, but only 35 to 52 on the SVO
  languages. The C grid of that model hit its upper edge, so these numbers
  may understate it; the wider-C rerun was not completed.
- `results/sat_windows/`: SaT on matched context windows, 227 of 612 cells
  (sat-3l-sm only).
- `results/runs/masked-main-s0/`: a masked-context model, stopped at step
  8,450 of 18,750 (best dev F1 0.528 at epoch 4, not converged).
- `scripts/probes/`, `src/microsplit/probes.py`: a probe ladder over frozen
  encoders, code and tests only, no results.
- An external advisor ran a one-feature lookup probe whose script was lost
  when `/tmp` was cleared. Its numbers (for example, a 2-character suffix
  lookup scores 98.3 on Korean-Kaist without punctuation) are re-implemented
  by the one-feature records in `results/lexical/results.json`. The two sets
  of numbers have not been compared.

## 7. Working rules that apply on the new machine

See `PLAN.md` ("Engineering rules"). In short:

- one heavy CPU job at a time;
- timing only on an idle machine, end to end, with warm-up, repetitions and
  the median;
- never kill processes by name pattern; kill only the process IDs you started;
- never overwrite earlier results; write new runs to new directories;
- keep the repository private while it contains third-party data (see the
  licence section in `SETUP.md`);
- every claim in a report needs the output that supports it.
