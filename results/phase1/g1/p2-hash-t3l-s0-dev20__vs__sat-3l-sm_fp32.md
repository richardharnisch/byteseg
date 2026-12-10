# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s0 vs fastsat:sat-3l-sm:s256:fp32

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 4.1s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s0) | 83.45 |
| macro F1 B (fastsat:sat-3l-sm:s256:fp32) | 89.56 |
| difference A-B (points) | -6.11 |
| percentile 95% CI (points) | [-6.37, -5.79] |
| margin (points) | -0.50 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 63.61 | 71.65 | -8.04 | [-8.63, -6.21] |
| de | opus100,ud | 84.69 | 93.11 | -8.42 | [-9.33, -7.51] |
| el | opus100,ud | 92.86 | 97.31 | -4.44 | [-5.67, -3.33] |
| en | opus100,ud | 92.61 | 95.69 | -3.08 | [-3.87, -2.32] |
| es | opus100,ud | 90.96 | 96.46 | -5.49 | [-6.34, -4.69] |
| fa | opus100,ud | 77.84 | 80.07 | -2.24 | [-3.02, -1.45] |
| fi | opus100,ud | 90.90 | 96.24 | -5.34 | [-6.40, -4.34] |
| fr | ud | 96.32 | 99.44 | -3.12 | [-3.77, -2.48] |
| he | opus100,ud | 89.57 | 93.05 | -3.49 | [-5.06, -2.14] |
| hi | ersatz,opus100,ud | 79.42 | 87.52 | -8.11 | [-8.74, -7.46] |
| it | opus100,ud | 90.06 | 94.97 | -4.90 | [-5.85, -3.97] |
| ja | ersatz,opus100,ud | 78.87 | 87.48 | -8.61 | [-9.53, -7.69] |
| ko | opus100,ud | 86.88 | 89.59 | -2.72 | [-3.35, -2.08] |
| pl | ersatz,opus100,ud | 88.89 | 96.16 | -7.27 | [-7.84, -6.71] |
| ru | ud | 57.80 | 70.18 | -12.38 | [-16.13, -8.70] |
| ta | ersatz,opus100,ud | 76.64 | 88.72 | -12.07 | [-14.05, -10.17] |
| th | opus100 | 67.14 | 73.98 | -6.84 | [-8.33, -5.36] |
| tr | opus100,ud | 93.54 | 96.39 | -2.84 | [-3.53, -2.20] |
| vi | opus100,ud | 87.89 | 95.93 | -8.04 | [-9.12, -7.00] |
| zh | opus100,ud | 82.45 | 87.21 | -4.76 | [-5.91, -3.59] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s0) | 48.71 |
| macro F1 B (fastsat:sat-3l-sm:s256:fp32) | 64.59 |
| difference A-B (points) | -15.88 |
| percentile 95% CI (points) | [-16.31, -15.41] |
| margin (points) | -1.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 34.31 | 51.81 | -17.49 | [-19.33, -14.41] |
| de | opus100,ud | 46.86 | 69.41 | -22.55 | [-24.17, -20.91] |
| el | opus100,ud | 47.14 | 65.27 | -18.13 | [-20.49, -15.73] |
| en | opus100,ud | 48.96 | 68.66 | -19.69 | [-21.38, -17.94] |
| es | opus100,ud | 39.18 | 61.43 | -22.26 | [-23.83, -20.68] |
| fa | opus100,ud | 62.28 | 71.72 | -9.44 | [-10.61, -8.24] |
| fi | opus100,ud | 40.99 | 65.55 | -24.57 | [-26.29, -22.81] |
| fr | ud | 45.09 | 67.79 | -22.71 | [-24.94, -20.49] |
| he | opus100,ud | 41.89 | 62.38 | -20.49 | [-22.51, -18.55] |
| hi | ersatz,opus100,ud | 69.29 | 77.56 | -8.27 | [-9.02, -7.52] |
| it | opus100,ud | 36.94 | 58.22 | -21.28 | [-23.81, -18.82] |
| ja | ersatz,opus100,ud | 57.35 | 75.56 | -18.21 | [-19.66, -16.74] |
| ko | opus100,ud | 81.82 | 86.25 | -4.42 | [-5.23, -3.62] |
| pl | ersatz,opus100,ud | 37.19 | 61.01 | -23.82 | [-24.96, -22.69] |
| ru | ud | 35.66 | 52.07 | -16.41 | [-19.06, -13.68] |
| ta | ersatz,opus100,ud | 65.91 | 78.78 | -12.87 | [-16.32, -9.26] |
| th | opus100 | 63.17 | 48.26 | +14.91 | [+12.48, +17.45] |
| tr | opus100,ud | 56.36 | 64.60 | -8.24 | [-9.76, -6.72] |
| vi | opus100,ud | 34.93 | 50.81 | -15.88 | [-17.63, -14.18] |
| zh | opus100,ud | 28.86 | 54.67 | -25.82 | [-28.38, -23.29] |
