# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/p2-hash-t3l-s0-int8 vs fastsat:sat-3l-sm:s256:fp32

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 4.1s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/p2-hash-t3l-s0-int8) | 83.40 |
| macro F1 B (fastsat:sat-3l-sm:s256:fp32) | 89.56 |
| difference A-B (points) | -6.15 |
| percentile 95% CI (points) | [-6.42, -5.83] |
| margin (points) | -0.50 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 63.49 | 71.65 | -8.16 | [-8.76, -6.36] |
| de | opus100,ud | 84.53 | 93.11 | -8.58 | [-9.49, -7.67] |
| el | opus100,ud | 92.79 | 97.31 | -4.52 | [-5.70, -3.43] |
| en | opus100,ud | 92.58 | 95.69 | -3.10 | [-3.89, -2.34] |
| es | opus100,ud | 90.94 | 96.46 | -5.51 | [-6.37, -4.70] |
| fa | opus100,ud | 77.87 | 80.07 | -2.20 | [-2.97, -1.42] |
| fi | opus100,ud | 90.87 | 96.24 | -5.37 | [-6.44, -4.37] |
| fr | ud | 96.08 | 99.44 | -3.36 | [-4.03, -2.71] |
| he | opus100,ud | 89.46 | 93.05 | -3.60 | [-5.08, -2.28] |
| hi | ersatz,opus100,ud | 79.40 | 87.52 | -8.12 | [-8.74, -7.49] |
| it | opus100,ud | 90.02 | 94.97 | -4.94 | [-5.89, -4.00] |
| ja | ersatz,opus100,ud | 78.94 | 87.48 | -8.54 | [-9.46, -7.61] |
| ko | opus100,ud | 86.92 | 89.59 | -2.67 | [-3.31, -2.04] |
| pl | ersatz,opus100,ud | 88.88 | 96.16 | -7.28 | [-7.84, -6.73] |
| ru | ud | 57.71 | 70.18 | -12.46 | [-16.26, -8.76] |
| ta | ersatz,opus100,ud | 76.68 | 88.72 | -12.04 | [-14.02, -10.13] |
| th | opus100 | 67.19 | 73.98 | -6.79 | [-8.26, -5.35] |
| tr | opus100,ud | 93.49 | 96.39 | -2.90 | [-3.62, -2.23] |
| vi | opus100,ud | 87.76 | 95.93 | -8.17 | [-9.28, -7.08] |
| zh | opus100,ud | 82.45 | 87.21 | -4.76 | [-5.89, -3.60] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/p2-hash-t3l-s0-int8) | 48.67 |
| macro F1 B (fastsat:sat-3l-sm:s256:fp32) | 64.59 |
| difference A-B (points) | -15.92 |
| percentile 95% CI (points) | [-16.35, -15.45] |
| margin (points) | -1.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 34.28 | 51.81 | -17.53 | [-19.35, -14.44] |
| de | opus100,ud | 46.68 | 69.41 | -22.73 | [-24.37, -21.08] |
| el | opus100,ud | 47.00 | 65.27 | -18.27 | [-20.63, -15.85] |
| en | opus100,ud | 49.04 | 68.66 | -19.61 | [-21.29, -17.90] |
| es | opus100,ud | 39.03 | 61.43 | -22.40 | [-23.97, -20.84] |
| fa | opus100,ud | 62.49 | 71.72 | -9.23 | [-10.37, -8.05] |
| fi | opus100,ud | 40.91 | 65.55 | -24.65 | [-26.35, -22.92] |
| fr | ud | 45.17 | 67.79 | -22.62 | [-24.82, -20.45] |
| he | opus100,ud | 41.80 | 62.38 | -20.58 | [-22.64, -18.61] |
| hi | ersatz,opus100,ud | 69.26 | 77.56 | -8.30 | [-9.05, -7.56] |
| it | opus100,ud | 36.98 | 58.22 | -21.25 | [-23.81, -18.76] |
| ja | ersatz,opus100,ud | 57.42 | 75.56 | -18.14 | [-19.58, -16.68] |
| ko | opus100,ud | 81.68 | 86.25 | -4.57 | [-5.38, -3.76] |
| pl | ersatz,opus100,ud | 37.11 | 61.01 | -23.89 | [-25.03, -22.77] |
| ru | ud | 35.51 | 52.07 | -16.56 | [-19.22, -13.77] |
| ta | ersatz,opus100,ud | 65.78 | 78.78 | -13.00 | [-16.39, -9.45] |
| th | opus100 | 63.21 | 48.26 | +14.96 | [+12.52, +17.50] |
| tr | opus100,ud | 56.25 | 64.60 | -8.36 | [-9.86, -6.86] |
| vi | opus100,ud | 34.98 | 50.81 | -15.83 | [-17.58, -14.12] |
| zh | opus100,ud | 28.82 | 54.67 | -25.86 | [-28.38, -23.35] |
