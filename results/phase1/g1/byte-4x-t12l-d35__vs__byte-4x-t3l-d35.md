# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/diag/exports/byte-4x-t12l-d35 vs bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/byte-4x-t3l-d35

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 28.7s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/diag/exports/byte-4x-t12l-d35) | 81.38 |
| macro F1 B (bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/byte-4x-t3l-d35) | 81.08 |
| difference A-B (points) | +0.30 |
| percentile 95% CI (points) | [+0.18, +0.43] |
| margin (points) | -0.50 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 57.93 | 57.78 | +0.15 | [-0.26, +0.95] |
| de | opus100,ud | 81.77 | 81.09 | +0.68 | [+0.13, +1.24] |
| el | opus100,ud | 87.71 | 87.69 | +0.02 | [-0.72, +0.71] |
| en | opus100,ud | 90.90 | 91.04 | -0.14 | [-0.54, +0.27] |
| es | opus100,ud | 88.73 | 88.98 | -0.25 | [-0.60, +0.10] |
| fa | opus100,ud | 73.48 | 72.60 | +0.88 | [+0.44, +1.32] |
| fi | opus100,ud | 90.05 | 89.68 | +0.37 | [-0.08, +0.83] |
| fr | ud | 94.50 | 94.44 | +0.06 | [-0.49, +0.60] |
| he | opus100,ud | 88.31 | 88.04 | +0.26 | [-0.30, +0.81] |
| hi | ersatz,opus100,ud | 76.56 | 76.13 | +0.43 | [+0.08, +0.79] |
| it | opus100,ud | 88.81 | 89.07 | -0.26 | [-0.70, +0.18] |
| ja | ersatz,opus100,ud | 76.90 | 75.87 | +1.03 | [+0.56, +1.49] |
| ko | opus100,ud | 83.65 | 84.01 | -0.36 | [-0.74, +0.02] |
| pl | ersatz,opus100,ud | 85.18 | 84.62 | +0.57 | [+0.27, +0.86] |
| ru | ud | 55.68 | 56.04 | -0.36 | [-1.66, +0.94] |
| ta | ersatz,opus100,ud | 73.58 | 72.44 | +1.14 | [+0.40, +2.00] |
| th | opus100 | 66.81 | 66.65 | +0.16 | [-0.58, +0.90] |
| tr | opus100,ud | 93.84 | 93.66 | +0.18 | [-0.07, +0.45] |
| vi | opus100,ud | 88.73 | 88.09 | +0.63 | [+0.23, +1.04] |
| zh | opus100,ud | 84.44 | 83.66 | +0.78 | [+0.40, +1.16] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/diag/exports/byte-4x-t12l-d35) | 36.43 |
| macro F1 B (bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/byte-4x-t3l-d35) | 36.58 |
| difference A-B (points) | -0.15 |
| percentile 95% CI (points) | [-0.39, +0.10] |
| margin (points) | -1.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 23.56 | 22.99 | +0.57 | [-0.16, +1.61] |
| de | opus100,ud | 32.91 | 34.04 | -1.13 | [-2.17, -0.14] |
| el | opus100,ud | 32.68 | 31.10 | +1.58 | [+0.33, +2.90] |
| en | opus100,ud | 26.91 | 27.20 | -0.28 | [-1.38, +0.84] |
| es | opus100,ud | 23.64 | 24.39 | -0.75 | [-1.72, +0.22] |
| fa | opus100,ud | 51.37 | 51.20 | +0.17 | [-0.43, +0.79] |
| fi | opus100,ud | 25.24 | 24.79 | +0.45 | [-0.46, +1.36] |
| fr | ud | 32.95 | 32.18 | +0.78 | [-0.48, +2.06] |
| he | opus100,ud | 22.92 | 25.44 | -2.52 | [-4.47, -0.68] |
| hi | ersatz,opus100,ud | 64.58 | 64.13 | +0.46 | [+0.05, +0.86] |
| it | opus100,ud | 23.09 | 24.14 | -1.05 | [-2.27, +0.12] |
| ja | ersatz,opus100,ud | 47.77 | 47.09 | +0.68 | [-0.02, +1.38] |
| ko | opus100,ud | 74.36 | 74.87 | -0.51 | [-1.16, +0.12] |
| pl | ersatz,opus100,ud | 18.64 | 19.61 | -0.98 | [-1.69, -0.27] |
| ru | ud | 26.70 | 27.90 | -1.20 | [-2.82, +0.41] |
| ta | ersatz,opus100,ud | 57.82 | 57.00 | +0.82 | [-0.35, +2.05] |
| th | opus100 | 61.66 | 60.55 | +1.11 | [+0.36, +1.89] |
| tr | opus100,ud | 46.89 | 46.89 | -0.00 | [-0.88, +0.89] |
| vi | opus100,ud | 16.48 | 18.14 | -1.65 | [-2.75, -0.54] |
| zh | opus100,ud | 18.37 | 17.99 | +0.38 | [-1.31, +2.04] |
