# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-hash2-t3l/export vs fastsat:sat-3l-sm:s256:int8pc

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 2.3s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-hash2-t3l/export) | 85.33 |
| macro F1 B (fastsat:sat-3l-sm:s256:int8pc) | 89.55 |
| difference A-B (points) | -4.22 |
| percentile 95% CI (points) | [-4.52, -3.99] |
| margin (points) | -0.50 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 65.42 | 71.62 | -6.20 | [-8.47, -5.15] |
| de | opus100,ud | 90.13 | 93.07 | -2.94 | [-3.59, -2.30] |
| el | opus100,ud | 95.96 | 97.48 | -1.52 | [-2.21, -0.90] |
| en | opus100,ud | 92.64 | 95.73 | -3.09 | [-3.79, -2.40] |
| es | opus100,ud | 94.53 | 96.52 | -1.99 | [-2.55, -1.47] |
| fa | opus100,ud | 77.03 | 80.12 | -3.09 | [-3.75, -2.45] |
| fi | opus100,ud | 94.02 | 96.25 | -2.23 | [-2.94, -1.56] |
| fr | ud | 98.91 | 99.55 | -0.64 | [-0.94, -0.34] |
| he | opus100,ud | 92.51 | 92.76 | -0.25 | [-1.06, +0.52] |
| hi | ersatz,opus100,ud | 82.85 | 87.39 | -4.54 | [-5.12, -3.96] |
| it | opus100,ud | 93.56 | 95.00 | -1.45 | [-2.58, +0.09] |
| ja | ersatz,opus100,ud | 81.04 | 87.36 | -6.32 | [-7.14, -5.53] |
| ko | opus100,ud | 86.53 | 89.61 | -3.08 | [-3.82, -2.34] |
| pl | ersatz,opus100,ud | 93.92 | 96.13 | -2.22 | [-2.55, -1.87] |
| ru | ud | 65.83 | 70.08 | -4.24 | [-7.32, -1.33] |
| ta | ersatz,opus100,ud | 80.95 | 89.00 | -8.05 | [-8.97, -7.20] |
| th | opus100 | 44.80 | 73.96 | -29.16 | [-31.70, -26.78] |
| tr | opus100,ud | 95.32 | 96.37 | -1.05 | [-1.44, -0.67] |
| vi | opus100,ud | 94.40 | 96.02 | -1.62 | [-2.18, -1.05] |
| zh | opus100,ud | 86.17 | 86.96 | -0.79 | [-1.70, +0.20] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-hash2-t3l/export) | 38.43 |
| macro F1 B (fastsat:sat-3l-sm:s256:int8pc) | 64.40 |
| difference A-B (points) | -25.97 |
| percentile 95% CI (points) | [-26.71, -25.46] |
| margin (points) | -1.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 23.35 | 51.42 | -28.07 | [-36.14, -24.59] |
| de | opus100,ud | 44.49 | 68.97 | -24.48 | [-26.73, -22.28] |
| el | opus100,ud | 35.52 | 65.69 | -30.17 | [-33.18, -27.26] |
| en | opus100,ud | 30.74 | 68.53 | -37.79 | [-40.11, -35.48] |
| es | opus100,ud | 24.00 | 60.90 | -36.90 | [-38.85, -35.00] |
| fa | opus100,ud | 50.56 | 71.66 | -21.11 | [-22.73, -19.55] |
| fi | opus100,ud | 31.61 | 64.72 | -33.10 | [-35.34, -30.82] |
| fr | ud | 36.18 | 67.56 | -31.38 | [-34.76, -27.93] |
| he | opus100,ud | 33.84 | 62.14 | -28.30 | [-31.15, -25.43] |
| hi | ersatz,opus100,ud | 68.57 | 77.58 | -9.00 | [-10.01, -8.02] |
| it | opus100,ud | 23.41 | 57.62 | -34.21 | [-37.10, -31.39] |
| ja | ersatz,opus100,ud | 53.36 | 75.39 | -22.04 | [-23.71, -20.41] |
| ko | opus100,ud | 80.36 | 86.29 | -5.93 | [-6.80, -5.08] |
| pl | ersatz,opus100,ud | 23.64 | 60.81 | -37.17 | [-38.65, -35.72] |
| ru | ud | 27.78 | 51.74 | -23.96 | [-27.93, -19.92] |
| ta | ersatz,opus100,ud | 66.15 | 78.94 | -12.79 | [-14.17, -11.46] |
| th | opus100 | 34.08 | 48.23 | -14.14 | [-17.07, -11.26] |
| tr | opus100,ud | 42.49 | 64.31 | -21.83 | [-23.87, -19.78] |
| vi | opus100,ud | 20.43 | 50.58 | -30.15 | [-32.28, -28.05] |
| zh | opus100,ud | 18.01 | 54.83 | -36.82 | [-39.46, -34.24] |
