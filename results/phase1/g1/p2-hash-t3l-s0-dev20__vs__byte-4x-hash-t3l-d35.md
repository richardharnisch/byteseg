# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s0 vs bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/byte-4x-hash-t3l-d35

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 4.7s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s0) | 83.45 |
| macro F1 B (bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/byte-4x-hash-t3l-d35) | 85.04 |
| difference A-B (points) | -1.60 |
| percentile 95% CI (points) | [-1.78, -1.39] |
| margin (points) | -0.50 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 63.61 | 66.09 | -2.48 | [-2.93, -1.65] |
| de | opus100,ud | 84.69 | 87.74 | -3.05 | [-3.87, -2.24] |
| el | opus100,ud | 92.86 | 94.64 | -1.78 | [-2.53, -1.06] |
| en | opus100,ud | 92.61 | 92.76 | -0.15 | [-0.75, +0.43] |
| es | opus100,ud | 90.96 | 92.69 | -1.73 | [-2.34, -1.12] |
| fa | opus100,ud | 77.84 | 78.81 | -0.97 | [-1.59, -0.34] |
| fi | opus100,ud | 90.90 | 92.58 | -1.68 | [-2.39, -1.00] |
| fr | ud | 96.32 | 97.21 | -0.89 | [-1.59, -0.20] |
| he | opus100,ud | 89.57 | 91.06 | -1.50 | [-2.93, -0.19] |
| hi | ersatz,opus100,ud | 79.42 | 81.38 | -1.96 | [-2.45, -1.48] |
| it | opus100,ud | 90.06 | 92.05 | -1.99 | [-2.95, -1.17] |
| ja | ersatz,opus100,ud | 78.87 | 81.12 | -2.25 | [-2.93, -1.57] |
| ko | opus100,ud | 86.88 | 87.58 | -0.70 | [-1.21, -0.19] |
| pl | ersatz,opus100,ud | 88.89 | 90.63 | -1.74 | [-2.18, -1.31] |
| ru | ud | 57.80 | 58.60 | -0.80 | [-2.90, +1.31] |
| ta | ersatz,opus100,ud | 76.64 | 79.94 | -3.30 | [-4.26, -2.22] |
| th | opus100 | 67.14 | 67.99 | -0.85 | [-1.93, +0.22] |
| tr | opus100,ud | 93.54 | 93.80 | -0.26 | [-0.78, +0.25] |
| vi | opus100,ud | 87.89 | 90.03 | -2.14 | [-2.94, -1.33] |
| zh | opus100,ud | 82.45 | 84.16 | -1.71 | [-2.64, -0.77] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s0) | 48.71 |
| macro F1 B (bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/byte-4x-hash-t3l-d35) | 52.92 |
| difference A-B (points) | -4.21 |
| percentile 95% CI (points) | [-4.57, -3.86] |
| margin (points) | -1.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 34.31 | 38.65 | -4.34 | [-5.79, -3.24] |
| de | opus100,ud | 46.86 | 54.58 | -7.72 | [-9.35, -6.17] |
| el | opus100,ud | 47.14 | 52.40 | -5.26 | [-7.05, -3.51] |
| en | opus100,ud | 48.96 | 53.73 | -4.77 | [-6.21, -3.31] |
| es | opus100,ud | 39.18 | 44.22 | -5.05 | [-6.42, -3.68] |
| fa | opus100,ud | 62.28 | 63.97 | -1.69 | [-2.69, -0.65] |
| fi | opus100,ud | 40.99 | 48.55 | -7.56 | [-8.99, -6.09] |
| fr | ud | 45.09 | 54.03 | -8.94 | [-11.01, -6.87] |
| he | opus100,ud | 41.89 | 46.39 | -4.49 | [-6.50, -2.55] |
| hi | ersatz,opus100,ud | 69.29 | 72.79 | -3.49 | [-4.07, -2.90] |
| it | opus100,ud | 36.94 | 41.93 | -4.99 | [-7.20, -2.75] |
| ja | ersatz,opus100,ud | 57.35 | 59.89 | -2.54 | [-3.59, -1.48] |
| ko | opus100,ud | 81.82 | 83.27 | -1.45 | [-2.15, -0.78] |
| pl | ersatz,opus100,ud | 37.19 | 42.38 | -5.19 | [-6.24, -4.13] |
| ru | ud | 35.66 | 38.75 | -3.10 | [-5.52, -0.70] |
| ta | ersatz,opus100,ud | 65.91 | 70.48 | -4.57 | [-6.48, -2.46] |
| th | opus100 | 63.17 | 63.34 | -0.17 | [-1.46, +1.15] |
| tr | opus100,ud | 56.36 | 58.15 | -1.79 | [-2.96, -0.62] |
| vi | opus100,ud | 34.93 | 38.20 | -3.27 | [-4.75, -1.78] |
| zh | opus100,ud | 28.86 | 32.74 | -3.88 | [-6.03, -1.70] |
