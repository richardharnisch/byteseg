# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/rep-hash-s2/export vs fastsat:sat-3l-sm:s256:fp32

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 3.1s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/rep-hash-s2/export) | 84.97 |
| macro F1 B (fastsat:sat-3l-sm:s256:fp32) | 89.56 |
| difference A-B (points) | -4.59 |
| percentile 95% CI (points) | [-4.82, -4.31] |
| margin (points) | -0.50 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 65.60 | 71.65 | -6.05 | [-6.59, -4.67] |
| de | opus100,ud | 87.56 | 93.11 | -5.56 | [-6.32, -4.80] |
| el | opus100,ud | 94.20 | 97.31 | -3.10 | [-4.09, -2.24] |
| en | opus100,ud | 93.19 | 95.69 | -2.50 | [-3.20, -1.82] |
| es | opus100,ud | 92.37 | 96.46 | -4.09 | [-4.78, -3.41] |
| fa | opus100,ud | 78.56 | 80.07 | -1.51 | [-2.21, -0.78] |
| fi | opus100,ud | 93.02 | 96.24 | -3.22 | [-3.94, -2.52] |
| fr | ud | 96.63 | 99.44 | -2.80 | [-3.42, -2.19] |
| he | opus100,ud | 90.75 | 93.05 | -2.31 | [-3.46, -1.26] |
| hi | ersatz,opus100,ud | 81.54 | 87.52 | -5.98 | [-6.53, -5.41] |
| it | opus100,ud | 91.32 | 94.97 | -3.65 | [-4.72, -2.33] |
| ja | ersatz,opus100,ud | 81.50 | 87.48 | -5.98 | [-6.83, -5.12] |
| ko | opus100,ud | 87.64 | 89.59 | -1.95 | [-2.56, -1.36] |
| pl | ersatz,opus100,ud | 91.40 | 96.16 | -4.76 | [-5.23, -4.29] |
| ru | ud | 58.99 | 70.18 | -11.19 | [-14.22, -8.18] |
| ta | ersatz,opus100,ud | 79.93 | 88.72 | -8.78 | [-10.28, -7.49] |
| th | opus100 | 68.02 | 73.98 | -5.96 | [-7.37, -4.57] |
| tr | opus100,ud | 94.20 | 96.39 | -2.19 | [-2.82, -1.59] |
| vi | opus100,ud | 88.44 | 95.93 | -7.49 | [-8.43, -6.56] |
| zh | opus100,ud | 84.56 | 87.21 | -2.65 | [-3.65, -1.54] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/rep-hash-s2/export) | 52.76 |
| macro F1 B (fastsat:sat-3l-sm:s256:fp32) | 64.59 |
| difference A-B (points) | -11.83 |
| percentile 95% CI (points) | [-12.23, -11.40] |
| margin (points) | -1.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 39.58 | 51.81 | -12.23 | [-13.75, -9.48] |
| de | opus100,ud | 54.01 | 69.41 | -15.40 | [-17.11, -13.73] |
| el | opus100,ud | 51.28 | 65.27 | -13.99 | [-16.32, -11.63] |
| en | opus100,ud | 54.01 | 68.66 | -14.65 | [-16.25, -13.02] |
| es | opus100,ud | 43.48 | 61.43 | -17.95 | [-19.58, -16.36] |
| fa | opus100,ud | 64.57 | 71.72 | -7.15 | [-8.30, -6.00] |
| fi | opus100,ud | 49.06 | 65.55 | -16.49 | [-18.06, -14.94] |
| fr | ud | 51.51 | 67.79 | -16.29 | [-18.55, -14.07] |
| he | opus100,ud | 45.71 | 62.38 | -16.68 | [-18.92, -14.46] |
| hi | ersatz,opus100,ud | 72.76 | 77.56 | -4.80 | [-5.53, -4.07] |
| it | opus100,ud | 40.55 | 58.22 | -17.67 | [-19.85, -15.55] |
| ja | ersatz,opus100,ud | 60.27 | 75.56 | -15.29 | [-16.85, -13.73] |
| ko | opus100,ud | 83.04 | 86.25 | -3.21 | [-3.92, -2.49] |
| pl | ersatz,opus100,ud | 42.71 | 61.01 | -18.30 | [-19.45, -17.17] |
| ru | ud | 40.74 | 52.07 | -11.33 | [-13.99, -8.52] |
| ta | ersatz,opus100,ud | 70.17 | 78.78 | -8.61 | [-10.55, -6.80] |
| th | opus100 | 63.06 | 48.26 | +14.81 | [+12.29, +17.42] |
| tr | opus100,ud | 58.94 | 64.60 | -5.66 | [-7.02, -4.31] |
| vi | opus100,ud | 37.83 | 50.81 | -12.98 | [-14.74, -11.27] |
| zh | opus100,ud | 32.00 | 54.67 | -22.68 | [-25.36, -20.15] |
