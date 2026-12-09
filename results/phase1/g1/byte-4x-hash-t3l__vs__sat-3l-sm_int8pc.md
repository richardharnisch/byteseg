# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-hash-t3l/export vs fastsat:sat-3l-sm:s256:int8pc

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 2.8s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-hash-t3l/export) | 85.38 |
| macro F1 B (fastsat:sat-3l-sm:s256:int8pc) | 89.55 |
| difference A-B (points) | -4.17 |
| percentile 95% CI (points) | [-4.47, -3.91] |
| margin (points) | -0.50 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 66.88 | 71.62 | -4.74 | [-6.50, -3.81] |
| de | opus100,ud | 89.92 | 93.07 | -3.15 | [-3.80, -2.49] |
| el | opus100,ud | 95.88 | 97.48 | -1.61 | [-2.27, -0.99] |
| en | opus100,ud | 92.81 | 95.73 | -2.92 | [-3.69, -2.19] |
| es | opus100,ud | 94.31 | 96.52 | -2.21 | [-2.75, -1.70] |
| fa | opus100,ud | 76.72 | 80.12 | -3.39 | [-4.06, -2.75] |
| fi | opus100,ud | 94.01 | 96.25 | -2.24 | [-3.05, -1.52] |
| fr | ud | 98.73 | 99.55 | -0.82 | [-1.24, -0.41] |
| he | opus100,ud | 92.61 | 92.76 | -0.16 | [-1.07, +0.72] |
| hi | ersatz,opus100,ud | 82.83 | 87.39 | -4.55 | [-5.11, -4.01] |
| it | opus100,ud | 93.78 | 95.00 | -1.23 | [-2.37, +0.31] |
| ja | ersatz,opus100,ud | 80.77 | 87.36 | -6.59 | [-7.43, -5.77] |
| ko | opus100,ud | 86.57 | 89.61 | -3.04 | [-3.74, -2.35] |
| pl | ersatz,opus100,ud | 93.69 | 96.13 | -2.44 | [-2.80, -2.09] |
| ru | ud | 63.59 | 70.08 | -6.49 | [-10.25, -2.85] |
| ta | ersatz,opus100,ud | 80.09 | 89.00 | -8.92 | [-10.10, -7.82] |
| th | opus100 | 48.72 | 73.96 | -25.24 | [-27.55, -22.94] |
| tr | opus100,ud | 94.92 | 96.37 | -1.46 | [-1.93, -1.01] |
| vi | opus100,ud | 94.43 | 96.02 | -1.58 | [-2.15, -1.01] |
| zh | opus100,ud | 86.32 | 86.96 | -0.64 | [-1.56, +0.36] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-hash-t3l/export) | 40.63 |
| macro F1 B (fastsat:sat-3l-sm:s256:int8pc) | 64.40 |
| difference A-B (points) | -23.77 |
| percentile 95% CI (points) | [-24.50, -23.27] |
| margin (points) | -1.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 24.44 | 51.42 | -26.98 | [-34.62, -23.60] |
| de | opus100,ud | 46.71 | 68.97 | -22.26 | [-24.50, -20.06] |
| el | opus100,ud | 35.26 | 65.69 | -30.42 | [-33.65, -27.29] |
| en | opus100,ud | 35.15 | 68.53 | -33.39 | [-35.58, -31.29] |
| es | opus100,ud | 26.16 | 60.90 | -34.75 | [-36.65, -32.88] |
| fa | opus100,ud | 54.00 | 71.66 | -17.67 | [-19.30, -16.09] |
| fi | opus100,ud | 34.66 | 64.72 | -30.06 | [-32.25, -27.88] |
| fr | ud | 40.79 | 67.56 | -26.77 | [-29.54, -24.04] |
| he | opus100,ud | 32.83 | 62.14 | -29.31 | [-32.40, -26.35] |
| hi | ersatz,opus100,ud | 71.27 | 77.58 | -6.31 | [-7.25, -5.41] |
| it | opus100,ud | 26.08 | 57.62 | -31.54 | [-34.86, -28.29] |
| ja | ersatz,opus100,ud | 54.23 | 75.39 | -21.16 | [-22.89, -19.52] |
| ko | opus100,ud | 80.95 | 86.29 | -5.34 | [-6.18, -4.49] |
| pl | ersatz,opus100,ud | 26.79 | 60.81 | -34.02 | [-35.58, -32.54] |
| ru | ud | 25.75 | 51.74 | -26.00 | [-30.02, -21.96] |
| ta | ersatz,opus100,ud | 64.60 | 78.94 | -14.34 | [-15.81, -12.88] |
| th | opus100 | 38.95 | 48.23 | -9.27 | [-12.05, -6.56] |
| tr | opus100,ud | 47.87 | 64.31 | -16.44 | [-18.39, -14.59] |
| vi | opus100,ud | 24.37 | 50.58 | -26.21 | [-28.40, -24.08] |
| zh | opus100,ud | 21.77 | 54.83 | -33.06 | [-36.01, -30.15] |
