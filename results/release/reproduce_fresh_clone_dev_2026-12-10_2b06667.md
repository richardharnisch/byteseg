# Reproduction of `p2-hash-t3l-s0` (microsplit byte student, split: dev)

- date: 2026-12-10T17:10:11Z; git commit 2b066674696e9b15c89e76bcc0f7e18b904508f1
- released model: `<home>/sat-cascade-staging/release/p2-hash-t3l-s0-fp32` (model.onnx sha256 `e8f3328021357541d27c85ae5736e2e7344b6ce245cfe6c9546dc237bc425241`, 67.9 MB)
- threshold 0.2 (checkpoint (best dev threshold)); precision fp32; variant hash; receptive field 269 bytes
- threshold-selection record (D35): `{"rule": "D35: argmax over the grid of mean(clean macro, sacrene macro) on the dev cells of all benchmark languages; ties -> higher threshold", "sweep": "<home>/sat-cascade-src/results/phase2/diag/threshold_sweep_p2-hash-t3l-s0.json", "sweep_sha256": "d084df5afd1edbc5da926beb0d8a2fdd31e8a8d57dcf0f18b3dc16fbed5c41c3", "grid": [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95], "langs": ["af", "am", "ar", "az", "be", "bg", "bn", "ca", "cs", "cy", "da", "de", "el", "en", "eo", "es", "et", "eu", "fa", "fi", "fr", "fy", "ga", "gd", "gl", "gu", "ha", "he", "hi", "hu", "hy", "id", "ig", "is", "it", "ja", "ka", "kk", "km", "kn", "ko", "ku", "ky", "la", "lt", "lv", "mg", "mk", "ml", "mr", "ms", "mt", "my", "ne", "nl", "no", "pa", "pl", "ps", "pt", "ro", "ru", "si", "sk", "sl", "sq", "sr", "sv", "ta", "te", "tg", "th", "tr", "uk", "ur", "uz", "vi", "xh", "yi", "zh", "zu"], "datasets": ["ud", "opus100", "ersatz"], "selected": 0.2, "selected_macros": {"mean": 0.6326551484290067, "clean": 0.8192978127983899, "sacrene": 0.44601248405962357}}`
- languages: en de (2 resolved); datasets: ud opus100 ersatz; variants: clean sacrene
- evalsets root: `<home>/sat-cascade/data/sateval/devsets` (dev split: no test data is read)

## 1. Evaluation (run_eval.py)

- cells: 8 evaluated, 0 skipped (existing), 4 missing evalsets
- WARNING: 4 evalset(s) missing in the requested grid (no cell was produced for them)
- 8 reproduced cell JSON(s) in the requested grid under `<home>/.hermes-sat-cascade/cache/scratch/repro_final/cells`
- test-access log: none (the dev split reads no test data; run_eval.py logs only test-split runs)

## 2. Committed cells of the same student

- matched export(s): `<home>/.hermes-sat-cascade/cache/scratch/fresh_clone.wz8TbL/clone/results/phase1/diag/exports/p2-hash-t3l-s0-int8`, `<home>/.hermes-sat-cascade/cache/scratch/fresh_clone.wz8TbL/clone/results/phase2/exports/p2-hash-t3l-s0`
- committed cells: system id `bytestudent:<home>/sat-cascade/results/phase2/exports/p2-hash-t3l-s0` under `<home>/.hermes-sat-cascade/cache/scratch/fresh_clone.wz8TbL/clone/results/phase1/dev/cells` (84 cell JSONs, 8 in the requested grid)

- compared cells: 8 of 8 reproduced (committed grid holds 8); **8 identical to 4 decimals**
- max |difference| 0.0000 points
- macro F1 (clean): reproduced 88.65 vs committed 88.65; difference +0.0000 points
- macro F1 (sacrene): reproduced 47.91 vs committed 47.91; difference +0.0000 points

| lang | dataset | variant | reproduced F1 | committed F1 | diff (points) | =4dp |
|---|---|---|---:|---:|---:|---|
| de | opus100 | clean | 0.748871 | 0.748871 | +0.0000 | yes |
| de | opus100 | sacrene | 0.420791 | 0.420791 | +0.0000 | yes |
| de | ud | clean | 0.944966 | 0.944966 | +0.0000 | yes |
| de | ud | sacrene | 0.516368 | 0.516368 | +0.0000 | yes |
| en | opus100 | clean | 0.914631 | 0.914631 | +0.0000 | yes |
| en | opus100 | sacrene | 0.532812 | 0.532812 | +0.0000 | yes |
| en | ud | clean | 0.937500 | 0.937500 | +0.0000 | yes |
| en | ud | sacrene | 0.446429 | 0.446429 | +0.0000 | yes |

## 3. Main table vs SaT (compare.py)

- reference: `fastsat:sat-3l-sm:s256:fp32` cells of `<home>/.hermes-sat-cascade/cache/scratch/fresh_clone.wz8TbL/clone/results/final/dev`; claim margins -0.5 (clean) / -1.0 (corrupted) points
- student system id of this run: `bytestudent:<home>/sat-cascade-staging/release/p2-hash-t3l-s0-fp32`

| variant | student macro F1 | SaT macro F1 | difference (points) | 95% CI (points) | verdict |
|---|---:|---:|---:|---|---|
| clean | 88.65 | 94.40 | -5.75 | [-6.35, -5.16] | **NOT NON-INFERIOR** |
| sacrene | 47.91 | 69.03 | -21.12 | [-22.34, -19.92] | **NOT NON-INFERIOR** |

compared languages: 2; margins clean -0.5 / non-clean -1.0 points; paired bootstrap 10000 resamples
overall claim: none (an overall verdict needs both the clean and the corrupted variant)

- compare JSON: `<home>/.hermes-sat-cascade/cache/scratch/repro_final/compare/student_vs_sat.json`; markdown: `<home>/.hermes-sat-cascade/cache/scratch/repro_final/compare/student_vs_sat.md`

## 4. Speed (run_timing.py --preset paper --bytestudent)

| threads | student chars/s | student record | SaT chars/s (timing_d31) | SaT record | speed-up |
|---:|---:|---|---:|---|---:|
| 1 | 111,424 | bytestudent__p2-hash-t3l-s0-fp32__fp32__t1 | 6,860 | fastsat__sat-3l-sm__s256b1int8pc__t1 | 16.2x |
| 4 | 224,784 | bytestudent__p2-hash-t3l-s0-fp32__fp32__t4 | 12,575 | fastsat__sat-3l-sm__s256b4int8pc__t4 | 17.9x |

Machines (the two records were timed on different machines):

- student timing (this run): `{"nproc": 8, "model_name": "11th Gen Intel(R) Core(TM) i7-1195G7 @ 2.90GHz"}`
- SaT reference (committed timing_d31): `{"nproc": 8, "model_name": "11th Gen Intel(R) Core(TM) i7-1195G7 @ 2.90GHz"}`

WARNING: the SaT records come from the paper's machine (11th Gen Intel(R) Core(TM) i7-1195G7 @ 2.90GHz); the speed-up against them is only meaningful when this run's machine matches it. The machine fields above are recorded side by side for exactly that check.

## 5. Steps

| step | status |
|---|---|
| 1 evaluate the released model (run_eval.py) | ok |
| 2 compare with the committed cells of the same student | ok |
| 3 main table vs SaT (compare.py) | ok |
| 4 speed table (run_timing.py) | ok |
| 5 this report (REPRODUCTION.md) | ok |

**RESULT: PASS** (exit 0 only if every step ran)
