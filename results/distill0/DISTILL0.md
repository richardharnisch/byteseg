# DISTILL0: Phase-0 decisive experiment (gate G0c) — clean-view targets under corruption

**Status: RUNNING — full run started 2026-11-27 12:14 CET (driver pid in
results/distill0/driver.pid). This file is finalized only when the run
completes; every number below is filled from the run's own outputs
(results/distill0/tables.json, logs, per-phase summaries).**

## Question

Does training sat-1l-sm on corrupted text with SOFT targets taken from
the CLEAN view of the same text add noisy-text accuracy that SaT's own
training lacks? Gate G0c (PLAN.md / report section 5): noisy macro F1
(cut i) of A1 >= 63 AND clean F1 of A1 >= A0 clean - 0.3 -> PASS; gain of
A1 over A0 on noisy < 5 points -> FAIL; otherwise INCONCLUSIVE.

## Arms

- **A0**: sat-1l-sm unchanged (baseline).
- **A1** (main): fine-tuned sat-1l-sm; targets from the CLEAN view
  (sat-3l-sm probabilities on the clean text, mapped onto the corrupted
  view).
- **A2** (control): same text, block order and schedule; targets =
  sat-3l-sm probabilities computed on the corrupted view itself.

## Pipeline (commands)

All scripts: `scripts/distill0/`, library: `src/microsplit/distill0.py`,
tests: `tests/test_distill0.py` (22 tests, pass; incl. Turkish-IMST and
Korean-Kaist first-paragraph equality with the v219 `nopunct_all_lower`
variant, and torch-vs-ONNX parity of the predict_proba replica).

    # main venv (.venv: torch 2.7.1+cpu, transformers 4.51.3, wtpsplit 2.2.2, onnxruntime)
    .venv/bin/python -m pytest tests/test_distill0.py -q
    # data venv (datasets + pyarrow only; fetched content treated as untrusted: python -I)
    scripts/distill0/.venv_data/bin/python -I scripts/distill0/fetch_data.py ...
    bash scripts/distill0/run_smoke.sh     # smoke (results/distill0/smoke/, SMOKE.md)
    setsid nohup bash scripts/distill0/run_full.sh > results/distill0/driver.log 2>&1 &
    .venv/bin/python scripts/distill0/analyze.py   # (run by the driver) -> tables.json/tables.md

Phase markers: results/distill0/state/*.done; logs:
results/distill0/logs/<phase>.log. One heavy CPU job at a time, 10
threads; resumable at every phase boundary and inside training
(last.pt); PID files results/distill0/driver.pid and
results/distill0/<arm>/train.pid.

## Data provenance (10 languages)

Streamed from Hugging Face (row-group streaming; no full shards
downloaded), in parquet order, first documents until the budgets filled.
Normalization: every whitespace run -> one space (newlines included —
FineWeb-2 documents have no paragraph breaks; this matches how evaluation
text is fed: SaT splits on newlines first, so the model never sees one).
Filters: >= 200 normalized chars, at least one of ".!?". Decontamination:
drop a document if any UD 2.19 dev/test sentence (>= 30 chars) of that
language occurs as an exact substring (30-char prefix scan + full
substring check; conservative reading of the task rule).

| item | value |
|---|---|
| English | HuggingFaceFW/fineweb, config `sample-10BT`, revision `9bb295ddab0e05d785b879661af7260fed5140fc` |
| de, fr, es, ru, pl, it, tr, hi, ko | HuggingFaceFW/fineweb-2, configs deu_Latn, fra_Latn, spa_Latn, rus_Cyrl, pol_Latn, ita_Latn, tur_Latn, hin_Deva, kor_Hang, revision `af9c13333eb981300149d5ca60a8e9d659b276b9` |
| budget | 5,000,000 train + 500,000 dev chars per language (the document crossing the boundary is included; dev may overshoot if one huge document crosses it) |
| actual train chars | en 5,011,883 / de 5,000,031 / fr 5,003,118 / es 5,000,073 / ru 5,000,527 / pl 5,005,343 / it 5,004,143 / tr 5,000,759 / hi 5,000,872 / ko 5,000,284 (total 50,027,033) |
| actual dev chars | en 500,077 / de 510,202 / fr 662,330 / es 508,346 / ru 531,128 / pl 501,394 / it 500,155 / tr 551,065 / hi 507,785 / ko 501,760 (total 5,274,242) |
| documents | train+dev per language in data/distill_pilot/corpus/<lang>/meta.json (ids, char counts); full fetch statistics in data/distill_pilot/raw/progress.json |
| decontamination drops | **1 document total** (en; a genuine UD-EWT dev/test sentence found in FineWeb). de/fr/es/ru/pl/it/tr/hi/ko: 0 |
| filter drops | short (<200 chars): en 1, de 0, fr 0, es 0, ru 0, pl 0, it 0, tr 0, hi 0, ko 193; no ".!?": en 0, de 3, fr 0, es 0, ru 0, pl 0, it 0, tr 0, hi 891, ko 1 |

## Teacher targets

sat-3l-sm in ONNX (`SaT("sat-3l-sm", ort_providers=["CPUExecutionProvider"])`),
**wtpsplit's own `predict_proba`** (not the probes.py replica — stated per
task), stride 256, block 512, batch 64, per-character boundary
probabilities on the CLEAN text, stored uint8 (round(p*255)); corrupted
view + index map; mapped targets computed in float (max over merged
positions) and quantized afterwards. A2 targets: predict_proba on the
corrupted view of the same training text, same storage rule. Dev gold:
teacher probabilities on the CLEAN dev text thresholded at 0.25, mapped
to the corrupted view; used (identically) for both arms' checkpoint
selection.

## Student and training recipe

- sat-1l-sm PyTorch weights via wtpsplit's registered model classes
  (`AutoModelForTokenClassification.from_pretrained("segment-any-text/sat-1l-sm")`).
- **Input embedding matrix frozen** (192,001,536 params); 7,485,697
  trainable.
- BCE on SOFT targets at every token: target of a token = mapped
  probability at the LAST character of its span (where wtpsplit reads
  boundaries); a token ending on a space inherits the last non-space
  value (same physical boundary).
- Blocks of 256 tokens fed as [CLS]+tokens+[SEP]; batch 32; AdamW lr
  3e-5 (torch default weight_decay 0.01); linear warm-up 100 steps then
  linear decay to 0; one pass; seed 0 (torch and permutation).
- Views: per language, the first n//3 clean characters are presented
  CLEAN with clean-view targets; the remaining 2/3 as nopunct_all_lower
  with mapped clean-view targets (A1) or corrupted-view targets (A2).
  Each character is seen exactly once (~1:2 by characters, ~one pass
  over ~50M chars).
- Checkpoints evaluated every 250 steps on held-out web dev text
  (first 120,000 chars per language and view), criterion = mean of clean
  and noisy dev F1 at threshold 0.25 against teacher clean-view dev
  boundaries; best kept per arm (results/distill0/<arm>/best.pt).

## Evaluation protocol

- v219 test splits of English-EWT, German-GSD, French-GSD,
  Spanish-AnCora, Russian-SynTagRus, Polish-PDB, Italian-ISDT,
  Turkish-IMST, Hindi-HDTB, Korean-Kaist; variants clean and
  nopunct_all_lower.
- Cuts: (i) exactly the results/speed/bench_text.json cuts; (ii) the
  full test texts.
- Non-paragraph macro F1 (src/microsplit/metrics2.py), FIXED threshold
  0.25, stride 256 (primary) and 64 (check), predictions via
  `SaT(...).split()` + `segments_to_offsets | para` — the exact
  sat_accuracy.py protocol (A0 through the same harness reproduces
  tables.md: 97.59 clean / 53.41 noisy at stride 256, bench cut).
- Students exported to ONNX (parity vs torch: max |P_onnx - P_torch| =
  5.95e-05 on the smoke model; full-run parity in
  results/distill0/<arm>/onnx/export.json).
- 95% bootstrap CIs over meta.json units (10k resamples, seed 0) and
  paired macro differences A1-A0, A2-A0, A1-A2 (same resample indexes
  within each set). Oracle-threshold F1 as a diagnostic only.

## Results

TBD (filled from results/distill0/tables.md after the run).

## Verdict

TBD.
