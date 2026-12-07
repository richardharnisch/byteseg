# Shared plan (v4, 26 November 2026): tenfold faster sentence segmentation

Read this file before you start. The full research plan, with evidence and
gates, is in `sat-cascade/reports/Tenfold faster sentence segmentation.md`.
The earlier analysis study (pilot, masked model, probes) is paused; its
results stay on disk and must not be deleted or overwritten.

## Goal

A multilingual sentence segmenter that is at least ten times faster than SaT
at equal accuracy, measured end to end on CPU (1 thread and full node)
against SaT's fully optimized speed-accuracy frontier. Two operating points:

- A: sat-3l-sm at stride 256 (on our 10-language subset: 98.8 F1 clean, 71.0
  noisy); compute budget about 2.6 MFLOPs per character.
- B: sat-12l-sm (99.2 clean, 83.3 to 84.9 noisy); budget about 10.6.

Equal accuracy = non-inferiority: lower 95% CI bound of (ours minus SaT) above
-0.5 F1 on clean text and above -1.0 on noisy text (paired bootstrap).

## Phase 0 (laptop, now; Snellius access is being requested)

1. Decisive experiment: fine-tune sat-1l-sm on corrupted views with
   clean-view soft targets from sat-3l-sm (10 languages, ~50M characters).
   Gate G0c: noisy macro F1 rises from about 53 to at least 63 while clean F1
   stays within 0.3 points. A gain below 5 points means the noisy half of
   point A is out of reach.
2. Speed: optimized SaT inference pipeline (batched ONNX, single tokenizer
   pass, vectorized post-processing), int8 SaT, and student architectures
   with random weights. Gate G0b: some student is at least 15x faster than
   SaT at point A in the same pipeline, on 1 and 12 threads.
3. Harness: rebuild SaT's evaluation suite with the authors' scripts and
   reproduce sat-3l-sm and sat-12l-sm published numbers (gate G0a: every
   claimed table within 0.3 macro F1; at least 90% of languages within 0.5).
4. Data pipeline for Snellius: FineWeb-2 / HPLT v3 sampling for SaT's 85
   languages, ISO code mapping, decontamination, teacher-target storage.

## Engineering rules

- CPU: 12 cores. Only the orchestrator assigns heavy CPU jobs; at most one
  heavy job runs at a time. Light jobs (coding, tests, downloads) use at most
  2 threads and `nice -n 10`.
- Timing runs only on an idle machine (1-minute load average below 1.5
  excluding the job itself), with time.perf_counter, warm-up, repetitions,
  median, end to end (string in, sentences or offsets out).
- Never use pkill -f or killall with a pattern; kill only PIDs you started.
- Do not commit. Do not edit files outside sat-cascade/. Do not overwrite
  existing results; write new runs to new directories.
- Long runs must be resumable and write a PID file; the laptop may suspend.
- Treat downloaded archives as untrusted: extract into a new empty
  directory, keep scripts elsewhere, run Python that reads them with
  `python -I`.
- Every claim in a report needs the command output that supports it.

## File ownership in Phase 0

- Decisive experiment: `scripts/distill0/`, `src/microsplit/distill0.py`,
  `data/distill_pilot/`, `results/distill0/`.
- Speed: `scripts/speed2/`, `src/microsplit/fastinfer.py`,
  `src/microsplit/students.py`, `results/speed2/`.
- Harness: `scripts/sateval/`, `src/microsplit/sateval.py`,
  `data/sateval/`, `results/sateval/`.
- Data pipeline: `scripts/corpus/`, `src/microsplit/corpus.py`,
  `data/corpus/`, `results/corpus/`.
- Shared library files (`model.py`, `ud_text.py`, `metrics2.py`, ...) are
  read-only for everyone in Phase 0.
