# Pilot go/no-go: does corruption-augmented small-model training close the corrupted-text gap to SaT?

Date: 2026-11-25. All commands run from `sat-cascade/` with `.venv/bin/python`.
All numbers below come from the files listed in "Outputs"; nothing is claimed
that was not produced by the runs described here.

## Verdict

**gap = macro non-paragraph F1(SaT-3L-sm) - macro non-paragraph F1(pilot-aug)
on `nopunct_all_lower` = 47.17 points, 95% CI [46.14, 48.20].**

Rule (fixed in advance): gap <= 5 points -> "niche plausible"; 5 < gap <= 15
-> "intermediate"; gap > 15 -> "context-or-knowledge framing".

47.17 > 15 -> **context-or-knowledge framing**.

Same gap vs SaT-3L (corruption-trained): 40.10 points, 95% CI [39.17, 41.02]
-> also context-or-knowledge framing.

## Model and training

One corruption-augmented `pilot-aug` model, trained with the existing
trainer, no source edits:

```bash
.venv/bin/python scripts/train_v3.py --config results/pilot/train_config.json
# + a 100-step smoke validation first:
.venv/bin/python scripts/train_v3.py --config results/pilot/train_config.json \
    --name pilot-aug-smoke --steps 100 --epochs 2
```

Config (results/pilot/train_config.json; trainer defaults where prompted):

| Field | Value | Source |
|---|---|---|
| run name / dir | `pilot-aug` -> `results/runs/pilot-aug/` | out_root default `results/runs` |
| steps | 12000 total (8 epochs x 1500 steps) | the earlier model's budget (scripts/train_micro.py: EPOCHS=8, STEPS_PER_EPOCH=1500, BATCH=8) |
| batch | 8 chunks/step | trainer default (= earlier model) |
| arch | ByteFC dim 16, width 48, dilations 1..64 -> RF 255 | default ByteFC (RF 255 as requested) |
| chunk | 2048 | trainer default max(2048, 8*safe=1016) |
| lr / wd | 1e-3 / 1e-4 | trainer defaults |
| seed / threads | 0 / 4 | config |
| threshold at train/dev | 0.5 (natural-ratio BCE) | as requested |
| edge_frac | 0.05 | trainer default |

Training corpus (exact spec: `results/pilot/train_spec.json`):
- 98 entries = 14 treebanks x 7 variants. All 17 treebanks were requested,
  but English-PUD, Russian-PUD, Spanish-PUD have no train split in UD 2.19
  (test-only); "all 17" therefore resolves to the 14 with a train split.
- Variants: clean-type = {clean, clean_flat, lower} (1/6 weight share each),
  corrupted = {nopunct_all_lower, nopunct_all_lower_flat, nopunct_all,
  nopunct_tok} (1/8 each). Group shares: clean-type 0.5000 / corrupted 0.5000
  (verified in `results/pilot/meta_summary.json`).
- Entry weight = (clean train chars) x (variant share); trainer.samples
  entries proportional to weight.
- Loaded corpus: "98 entries, 345,217,293 bytes, 35,232,852 candidates"
  (train.log), 54,369 parameters, RF 255.

Dev for checkpoint selection (results/pilot/dev_spec.json): 26 entries =
13 dev splits x {clean, nopunct_all_lower} (all treebanks with a dev split
minus Russian-Taiga, whose dev set is anomalous - excluded as instructed).
Note on the selection criterion: the requested criterion was the mean
non-paragraph dev F1, but the unmodified trainer
(`train_lib.run_training`) selects `best.pt` by mean STANDARD dev F1. Both
criteria select the SAME epoch here: epoch 8 maximizes both
(`metrics.json`: epoch-8 mean F1 0.64745 and mean F1 nonpara 0.59615 are
both run maxima), so `best.pt` is the nonpara-selected checkpoint too.
Dev trajectory (mean F1 / mean nonpara): 0.54942/0.49142 after epoch 1 ->
0.64745/0.59615 after epoch 8, monotone; no early stopping.

Training wall time: setup 02:36:25 -> done 09:56:16 (7h03m) under heavy
external load (machine load average 8-22 from other agents; the 12,000
steps themselves ran at 50 steps/2-20 s in the last hour).

## Evaluation protocol

```bash
.venv/bin/python scripts/pilot/eval_pilot.py --system trivial
.venv/bin/python scripts/pilot/eval_pilot.py --system micro_cnn
.venv/bin/python scripts/pilot/eval_pilot.py --system aug
nohup .venv/bin/python scripts/pilot/eval_pilot.py --system sat-3l-sm > results/pilot/eval_sat-3l-sm.log 2>&1 &
nohup bash -c ".venv/bin/python scripts/pilot/eval_pilot.py --system sat-3l \
    --sets Turkish-IMST__clean,Turkish-IMST__nopunct_all_lower --check-split \
    && .venv/bin/python scripts/pilot/eval_pilot.py --system sat-3l" \
    > results/pilot/eval_sat-3l.log 2>&1 &
.venv/bin/python scripts/pilot/analyze_pilot.py
.venv/bin/python scripts/pilot/check_sat_split.py > results/pilot/split_check.log 2>&1
```

- Sets: test split of all 17 treebanks, para layout, variants
  {clean, nopunct_all_lower} (34 set-variants).
- Truncation to bound SaT cost (exact spec: `results/pilot/test_cuts.json`,
  rule: keep the text whole if <= 150,000 chars; else cut at the largest
  paragraph end in [75,000, 150,000]; if none (no paragraph boundary near
  the cap, e.g. Russian-SynTagRus test's first paragraph spans ~685k chars),
  cut at the largest sentence end <= 150,000). Gold/para/units restricted
  to the kept prefix; the unit clipped at the cut is truncated to [start,
  cut).

  | Treebank (variant) | orig chars | cut at | kept chars | dropped gold |
  |---|---:|---|---:|---:|
  | Hindi-HDTB clean | 169,651 | sentence end | 149,941 | 223 |
  | Hindi-HDTB nopunct_all_lower | 165,120 | sentence end | 149,966 | 182 |
  | Polish-PDB clean | 196,170 | sentence end | 149,988 | 461 |
  | Polish-PDB nopunct_all_lower | 189,913 | sentence end | 149,852 | 426 |
  | Russian-SynTagRus clean | 903,087 | sentence end | 150,000 | 7,171 |
  | Russian-SynTagRus nopunct_all_lower | 869,478 | sentence end | 149,903 | 7,108 |
  | Spanish-AnCora clean | 278,948 | paragraph end | 146,568 | 931 |
  | Spanish-AnCora nopunct_all_lower | 271,912 | paragraph end | 149,467 | 906 |

  All other 13 treebanks x 2 variants are <= 150,000 chars and kept whole.
  No set crossed 150k in any variant except these four treebanks.

- Systems:
  - `pilot-aug`: `results/runs/pilot-aug/best.pt`, threshold 0.5.
  - `micro_cnn`: `results/micro_cnn.pt` (old clean-only 11-treebank v2
    checkpoint, RF 255), threshold 0.45 as previously tuned
    (`results/micro_threshold_tuned.json`).
  - `sat-3l-sm`: wtpsplit 2.2.2 `SaT("sat-3l-sm")`, default threshold.
  - `sat-3l`: `SaT("sat-3l")`, default threshold.
  - `trivial`: paragraph breaks only.
- SaT default thresholds (wtpsplit 2.2.2, `SaT._split.get_default_threshold`
  with style=None): 0.25 for `*-sm` models, 0.025 otherwise. SaT.split also
  applies `split_on_input_newlines=True` by default. The evaluation runs
  `predict_proba` (split()'s default params: stride=64, block_size=512,
  batch_size=32) and replicates split()'s exact two post-processing steps.
  Equality with the plain library call asserted/verified on real sets:
  `results/pilot/split_check.log` (both models x 2 sets, PASS; the same
  assertion also passed for the Turkish-IMST sets during the eval runs,
  see `results/pilot/eval_sat-3l.log`).
- Predictions of every system are unioned with the paragraph-end offsets
  (hard boundaries; the trivial system IS the paragraph breaks). Metrics:
  `metrics2.counts_per_unit` in `standard` and `nonpara` modes with the
  meta.json bootstrap units of the correct variant (identical units for
  every system).
- Wall time: `time.perf_counter` around one prediction pass per
  system x set x variant (no warmup, no repeats). The machine was loaded
  (load average 13-22, threads capped at 4 per process); these wall times
  are a cost record under contention, NOT the PLAN.md idle-machine speed
  protocol, and are only order-of-magnitude comparable.
- Oracle-threshold diagnostic (nopunct_all_lower only, diagnostic per plan):
  identical threshold grid 0.01..0.99 (step 0.01) for every learned system;
  MicroSplit keeps its native `>=` comparison on candidate offsets, SaT its
  native `>` on per-char probabilities; SaT sweep boundaries derived with
  wtpsplit's own `indices_to_sentences` + `segments_to_offsets` (no
  input-newline split - it only adds paragraph-end offsets, which the
  nonpara metric removes).

## Results

Macro non-paragraph F1 over the 17 test sets (bootstrap 95% CI, n=10000,
seed 0; `analysis.json` -> `macro`):

| System | clean | nopunct_all_lower |
|---|---|---|
| pilot-aug (0.5) | 96.32 [95.90, 96.61] | 18.69 [18.02, 19.31] |
| micro_cnn (0.45) | 89.31 [89.01, 89.59] | 0.01 [0.00, 0.03] |
| SaT-3L-sm (0.25) | 97.80 [97.49, 98.03] | 65.86 [65.04, 66.61] |
| SaT-3L (0.025) | 95.38 [94.64, 95.99] | 58.80 [58.07, 59.43] |
| paragraph-only | 0.00 | 0.00 |

Macro standard F1 (secondary; paragraph ends counted and added for free):

| System | clean | nopunct_all_lower |
|---|---|---|
| pilot-aug | 97.05 [96.80, 97.27] | 38.10 [37.17, 39.49] |
| micro_cnn | 89.93 [89.71, 90.15] | 21.30 [20.41, 22.88] |
| SaT-3L-sm | 98.33 [98.17, 98.49] | 71.30 [70.68, 72.06] |
| SaT-3L | 96.37 [95.83, 96.83] | 63.99 [63.45, 64.64] |
| paragraph-only | 21.30 [20.42, 22.82] | 21.30 [20.41, 22.89] |

Paired macro differences pilot-aug minus SaT (non-paragraph F1; per-set
unit resampling shared between the two systems, resample-wise macro mean;
n=10000, seed 0):

| Variant | vs | delta pts [95% CI] | frac resamples <= 0 |
|---|---|---|---|
| clean | SaT-3L-sm | -1.49 [-1.76, -1.25] | 1.0000 |
| clean | SaT-3L | +0.93 [+0.32, +1.63] | 0.0013 |
| nopunct_all_lower | SaT-3L-sm | -47.17 [-48.20, -46.14] | 1.0000 |
| nopunct_all_lower | SaT-3L | -40.10 [-41.02, -39.17] | 1.0000 |

Go/no-go gaps (SaT minus pilot-aug, nopunct_all_lower, nonpara):

| vs | gap pts [95% CI] | verdict |
|---|---|---|
| SaT-3L-sm | 47.17 [46.14, 48.20] | context-or-knowledge framing |
| SaT-3L | 40.10 [39.17, 41.02] | context-or-knowledge framing |

Oracle-threshold non-paragraph F1 on nopunct_all_lower (diagnostic;
macro over sets; used threshold in parentheses):

| System | macro F1 at used threshold | macro ORACLE F1 (best-thr range) |
|---|---|---|
| pilot-aug | 18.69 (0.50) | 38.53 (0.12-0.28 per set) |
| micro_cnn | 0.01 (0.45) | 0.95 (<= 0.01-0.03) |
| SaT-3L-sm | 65.86 (0.25) | 66.86 |
| SaT-3L | 58.80 (0.025) | 63.12 |

Full per-set tables (all 5 systems, both variants, nonpara + standard F1)
are in `results/pilot/tables.md`; per-set oracle thresholds in
`analysis.json` -> `oracle`.

Wall time per system (one pass over all kept test text, seconds; loaded
shared machine, 4-thread cap - see caveat above):

| System | clean | nopunct_all_lower |
|---|---:|---:|
| pilot-aug | 22.1 | 21.6 |
| micro_cnn | 29.2 | 30.3 |
| SaT-3L-sm | 2945.2 | 2518.2 |
| SaT-3L | 2516.7 | 2250.0 |
| paragraph-only | 0.0 | 0.0 |

## Reading of the pilot (all claims backed by the tables above)

- On clean text the trained-from-scratch byte model is competitive with
  SaT (within 1.49 points of SaT-3L-sm; better than SaT-3L by 0.93), so
  training + 255-byte receptive field is sufficient when punctuation is
  present.
- On nopunct_all_lower the same model collapses (18.69 macro nonpara), and
  corruption augmentation relative to the old clean-only checkpoint -
  which is at 0.01 - does lift it, but by an order of magnitude less than
  needed. Even the oracle threshold only reaches 38.53: calibration is
  part of the problem (0.5 -> ~0.15 roughly doubles F1), but the ceiling
  itself is ~28 points below SaT-3L-sm's used-threshold macro 65.86.
- SaT-3L-sm itself is remarkably robust (97.80 -> 65.86 under full
  punctuation+case removal). Under these conditions SaT-3L (corruption-
  trained variant) scores BELOW SaT-3L-sm on both variants at both its
  default (58.80 vs 65.86) and its oracle (63.12 vs 66.86) on these sets.
- **Correction (2026-11-25, advisor review):** an earlier version of this
  bullet read "context equalized (RF 255 everywhere), data augmentation
  done, both fixed at the ceiling". Both parts were wrong and are corrected
  here. (a) Context was NOT equalized: pilot-aug was evaluated with a
  255-byte receptive field, but SaT was evaluated full-context with its
  default chunking (block_size = 512 tokens, stride = 64 - overlapping
  windows of ~512 subword tokens each, i.e. typically several hundred
  characters of visible context, assembled across windows). This pilot
  therefore does not tell us what SaT does at matched visible context;
  that is exactly what the PLAN.md masked-context designs (RQ1-RQ2,
  SaT-side masking) still have to measure. (b) No training ceiling was
  reached: pilot-aug's dev mean F1 was still rising at the final epoch
  (epoch 8: mean F1 0.64745 / mean F1 nonpara 0.59615, both run maxima,
  monotone trajectory - see "Dev trajectory" above), so the 12,000-step
  budget stopped the model while it was still improving; the corrupted-
  text numbers for pilot-aug in this pilot are a lower bound for this
  architecture at this budget, not its ceiling. What the pilot does
  establish, at pilot scale: with the same ~50%-corrupted training data
  and this budget, the from-scratch byte model is already competitive on
  clean text (96.32 vs SaT-3L-sm's 97.80 nonpara) yet still trails by
  47.17 points [46.14, 48.20] on nopunct_all_lower at fixed thresholds -
  a gap far larger than the gap on clean text (1.49 points).

Go/no-go: **context-or-knowledge framing** - the paper question "is SaT's
advantage context or knowledge?" should be framed as a knowledge-gap
question, piloting toward masked-context/pretraining-probe designs that can
attribute it (PLAN.md RQ1-RQ2 with SaT-side masking, training-data scaling
as RQ3 support).

## Verification performed

- `split_check.log`: derived SaT path == `SaT.split()` exactly for both
  models on two real kept test sets (segment-count and full-text equality).
- Independent recomputation of the macro F1s and gaps from raw per-unit
  counts in the eval JSONs (points 18.69 / 65.86 / 58.80, gaps 47.17 /
  40.10) matches `analysis.json`.
- `counts.f1` verified == `metrics2.f1_from_counts` for all modes/set
  records of all five systems.
- Trainer's checkpoint-selection discrepancy checked from
  `results/runs/pilot-aug/metrics.json` (both criteria agree on epoch 8).
- The 100-step smoke run (`results/runs/pilot-aug-smoke/`) validated the
  full spec before the real training.

## Limitations / deviations (do not over-read)

- Single seed, single run of pilot-aug (PLAN calls for 3 seeds on learned
  models; the bootstrap CIs cover sampling noise within sets, not seed
  noise). The clean-side CIs are narrow; the corrupted-side gap (47 points)
  is far outside them.
- The trainer selects the checkpoint on mean standard dev F1; the requested
  nonpara criterion agrees in this run (documented above).
- micro_cnn is the frozen v2 checkpoint (no `receptive_field` metadata) at
  its tuned 0.45 threshold; on corrupted text its maximum probability over
  all candidates on several sets is below the sweep grid floor (e.g. 0.0068
  on Turkish-IMST nopunct_all_lower), so its oracle F1 is a floor.
- Wall times were recorded under external load (other agents, load average
  13-22); they are not PLAN.md speed measurements.
- SaT ran with the library's default chunking (stride=64, block_size=512),
  which is itself ~8x redundant compute per token by design.
- Units for Russian-SynTagRus test are sentence-level; its cut keeps 1,630
  of 8,800 sentences (see test_cuts.json).

## Outputs (files)

- Spec + metadata: `results/pilot/{train_spec,dev_spec,test_cuts,train_config,meta_summary}.json`
- Per-system raw results (per-unit tp/fp/fn, F1s, wall time, prediction
  probabilities for learned systems):
  `results/pilot/eval/{aug,micro_cnn,sat-3l-sm,sat-3l,trivial}.json`;
  SaT per-char probability dumps `results/pilot/probs/<model>/*.npy`
  (34 files per model, one per set-variant)
- Statistics: `results/pilot/analysis.json` (macro, paired, per-set paired,
  oracle sweep, go/no-go), `results/pilot/tables.md` (rendered tables)
- Logs: `results/pilot/train_aug.log`, `smoke_train.log`,
  `eval_sat-3l-sm.log`, `eval_sat-3l.log`, `analyze.log`, `split_check.log`;
  trainer artifacts `results/runs/pilot-aug/` (best.pt, config.json,
  train.log, metrics.json, dev_probs.json) and `results/runs/pilot-aug-smoke/`
- Scripts (new, pilot-only): `scripts/pilot/build_pilot_meta.py`,
  `scripts/pilot/eval_pilot.py`, `scripts/pilot/analyze_pilot.py`,
  `scripts/pilot/check_sat_split.py`
