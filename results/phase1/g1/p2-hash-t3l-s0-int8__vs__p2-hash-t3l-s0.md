# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/p2-hash-t3l-s0-int8 vs bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s0

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 4.3s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/p2-hash-t3l-s0-int8) | 83.40 |
| macro F1 B (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s0) | 83.45 |
| difference A-B (points) | -0.04 |
| percentile 95% CI (points) | [-0.08, -0.01] |
| margin (points) | -0.50 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 63.49 | 63.61 | -0.12 | [-0.27, -0.04] |
| de | opus100,ud | 84.53 | 84.69 | -0.16 | [-0.30, -0.05] |
| el | opus100,ud | 92.79 | 92.86 | -0.07 | [-0.30, +0.13] |
| en | opus100,ud | 92.58 | 92.61 | -0.02 | [-0.13, +0.08] |
| es | opus100,ud | 90.94 | 90.96 | -0.02 | [-0.11, +0.07] |
| fa | opus100,ud | 77.87 | 77.84 | +0.04 | [-0.06, +0.13] |
| fi | opus100,ud | 90.87 | 90.90 | -0.03 | [-0.14, +0.08] |
| fr | ud | 96.08 | 96.32 | -0.25 | [-0.44, -0.07] |
| he | opus100,ud | 89.46 | 89.57 | -0.11 | [-0.44, +0.20] |
| hi | ersatz,opus100,ud | 79.40 | 79.42 | -0.02 | [-0.11, +0.08] |
| it | opus100,ud | 90.02 | 90.06 | -0.04 | [-0.17, +0.11] |
| ja | ersatz,opus100,ud | 78.94 | 78.87 | +0.07 | [-0.03, +0.17] |
| ko | opus100,ud | 86.92 | 86.88 | +0.04 | [-0.05, +0.15] |
| pl | ersatz,opus100,ud | 88.88 | 88.89 | -0.01 | [-0.08, +0.06] |
| ru | ud | 57.71 | 57.80 | -0.09 | [-0.29, +0.09] |
| ta | ersatz,opus100,ud | 76.68 | 76.64 | +0.04 | [-0.07, +0.14] |
| th | opus100 | 67.19 | 67.14 | +0.05 | [-0.16, +0.27] |
| tr | opus100,ud | 93.49 | 93.54 | -0.06 | [-0.15, +0.02] |
| vi | opus100,ud | 87.76 | 87.89 | -0.12 | [-0.26, +0.01] |
| zh | opus100,ud | 82.45 | 82.45 | -0.00 | [-0.10, +0.11] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/p2-hash-t3l-s0-int8) | 48.67 |
| macro F1 B (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s0) | 48.71 |
| difference A-B (points) | -0.04 |
| percentile 95% CI (points) | [-0.10, +0.02] |
| margin (points) | -1.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 34.28 | 34.31 | -0.03 | [-0.20, +0.17] |
| de | opus100,ud | 46.68 | 46.86 | -0.18 | [-0.44, +0.08] |
| el | opus100,ud | 47.00 | 47.14 | -0.14 | [-0.53, +0.23] |
| en | opus100,ud | 49.04 | 48.96 | +0.08 | [-0.20, +0.35] |
| es | opus100,ud | 39.03 | 39.18 | -0.14 | [-0.37, +0.08] |
| fa | opus100,ud | 62.49 | 62.28 | +0.21 | [+0.01, +0.42] |
| fi | opus100,ud | 40.91 | 40.99 | -0.08 | [-0.31, +0.14] |
| fr | ud | 45.17 | 45.09 | +0.08 | [-0.24, +0.42] |
| he | opus100,ud | 41.80 | 41.89 | -0.09 | [-0.39, +0.17] |
| hi | ersatz,opus100,ud | 69.26 | 69.29 | -0.04 | [-0.16, +0.08] |
| it | opus100,ud | 36.98 | 36.94 | +0.03 | [-0.25, +0.33] |
| ja | ersatz,opus100,ud | 57.42 | 57.35 | +0.07 | [-0.07, +0.22] |
| ko | opus100,ud | 81.68 | 81.82 | -0.15 | [-0.26, -0.04] |
| pl | ersatz,opus100,ud | 37.11 | 37.19 | -0.07 | [-0.27, +0.13] |
| ru | ud | 35.51 | 35.66 | -0.14 | [-0.48, +0.17] |
| ta | ersatz,opus100,ud | 65.78 | 65.91 | -0.13 | [-0.54, +0.13] |
| th | opus100 | 63.21 | 63.17 | +0.05 | [-0.19, +0.30] |
| tr | opus100,ud | 56.25 | 56.36 | -0.11 | [-0.31, +0.08] |
| vi | opus100,ud | 34.98 | 34.93 | +0.05 | [-0.29, +0.38] |
| zh | opus100,ud | 28.82 | 28.86 | -0.04 | [-0.31, +0.27] |
