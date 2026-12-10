# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/byte-4x-hash2-t3l-d35 vs bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/byte-4x-hash-t3l-d35

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 16.9s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/byte-4x-hash2-t3l-d35) | 85.25 |
| macro F1 B (bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/byte-4x-hash-t3l-d35) | 85.04 |
| difference A-B (points) | +0.21 |
| percentile 95% CI (points) | [+0.04, +0.37] |
| margin (points) | -0.50 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 66.83 | 66.09 | +0.74 | [+0.25, +1.27] |
| de | opus100,ud | 88.06 | 87.74 | +0.31 | [-0.33, +0.97] |
| el | opus100,ud | 94.98 | 94.64 | +0.33 | [-0.33, +1.07] |
| en | opus100,ud | 92.76 | 92.76 | -0.01 | [-0.61, +0.55] |
| es | opus100,ud | 92.96 | 92.69 | +0.27 | [-0.15, +0.71] |
| fa | opus100,ud | 79.00 | 78.81 | +0.19 | [-0.32, +0.70] |
| fi | opus100,ud | 92.79 | 92.58 | +0.21 | [-0.21, +0.63] |
| fr | ud | 97.39 | 97.21 | +0.18 | [-0.33, +0.72] |
| he | opus100,ud | 90.21 | 91.06 | -0.86 | [-1.60, -0.10] |
| hi | ersatz,opus100,ud | 81.78 | 81.38 | +0.40 | [+0.00, +0.78] |
| it | opus100,ud | 91.60 | 92.05 | -0.45 | [-1.04, +0.12] |
| ja | ersatz,opus100,ud | 81.56 | 81.12 | +0.44 | [-0.12, +1.01] |
| ko | opus100,ud | 87.79 | 87.58 | +0.21 | [-0.20, +0.63] |
| pl | ersatz,opus100,ud | 91.13 | 90.63 | +0.50 | [+0.13, +0.88] |
| ru | ud | 59.83 | 58.60 | +1.24 | [-0.59, +3.09] |
| ta | ersatz,opus100,ud | 80.00 | 79.94 | +0.05 | [-1.09, +1.00] |
| th | opus100 | 67.44 | 67.99 | -0.55 | [-1.53, +0.40] |
| tr | opus100,ud | 94.34 | 93.80 | +0.54 | [+0.10, +0.99] |
| vi | opus100,ud | 89.59 | 90.03 | -0.44 | [-1.15, +0.28] |
| zh | opus100,ud | 84.98 | 84.16 | +0.82 | [+0.12, +1.54] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/byte-4x-hash2-t3l-d35) | 53.22 |
| macro F1 B (bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/byte-4x-hash-t3l-d35) | 52.92 |
| difference A-B (points) | +0.29 |
| percentile 95% CI (points) | [-0.02, +0.59] |
| margin (points) | -1.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 40.06 | 38.65 | +1.41 | [+0.34, +2.31] |
| de | opus100,ud | 54.23 | 54.58 | -0.34 | [-1.50, +0.81] |
| el | opus100,ud | 52.28 | 52.40 | -0.12 | [-1.59, +1.40] |
| en | opus100,ud | 52.39 | 53.73 | -1.34 | [-2.56, -0.13] |
| es | opus100,ud | 44.00 | 44.22 | -0.22 | [-1.46, +1.01] |
| fa | opus100,ud | 63.84 | 63.97 | -0.13 | [-1.01, +0.77] |
| fi | opus100,ud | 48.13 | 48.55 | -0.42 | [-1.64, +0.81] |
| fr | ud | 55.43 | 54.03 | +1.40 | [-0.56, +3.32] |
| he | opus100,ud | 47.53 | 46.39 | +1.14 | [-0.57, +2.78] |
| hi | ersatz,opus100,ud | 73.30 | 72.79 | +0.51 | [+0.01, +1.01] |
| it | opus100,ud | 43.28 | 41.93 | +1.35 | [-0.43, +3.13] |
| ja | ersatz,opus100,ud | 60.59 | 59.89 | +0.70 | [-0.30, +1.72] |
| ko | opus100,ud | 83.14 | 83.27 | -0.13 | [-0.75, +0.45] |
| pl | ersatz,opus100,ud | 43.34 | 42.38 | +0.96 | [+0.08, +1.86] |
| ru | ud | 40.05 | 38.75 | +1.30 | [-0.70, +3.22] |
| ta | ersatz,opus100,ud | 70.08 | 70.48 | -0.40 | [-1.41, +0.58] |
| th | opus100 | 63.32 | 63.34 | -0.02 | [-1.28, +1.32] |
| tr | opus100,ud | 57.61 | 58.15 | -0.54 | [-1.64, +0.54] |
| vi | opus100,ud | 38.51 | 38.20 | +0.31 | [-1.06, +1.68] |
| zh | opus100,ud | 33.22 | 32.74 | +0.47 | [-1.63, +2.52] |
