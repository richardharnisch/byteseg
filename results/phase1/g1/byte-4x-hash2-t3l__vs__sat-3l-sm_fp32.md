# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-hash2-t3l/export vs fastsat:sat-3l-sm:s256:fp32

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 2.4s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-hash2-t3l/export) | 85.33 |
| macro F1 B (fastsat:sat-3l-sm:s256:fp32) | 89.56 |
| difference A-B (points) | -4.23 |
| percentile 95% CI (points) | [-4.53, -4.00] |
| margin (points) | -0.50 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 65.42 | 71.65 | -6.23 | [-8.68, -5.10] |
| de | opus100,ud | 90.13 | 93.11 | -2.98 | [-3.65, -2.31] |
| el | opus100,ud | 95.96 | 97.31 | -1.34 | [-1.95, -0.76] |
| en | opus100,ud | 92.64 | 95.69 | -3.05 | [-3.75, -2.37] |
| es | opus100,ud | 94.53 | 96.46 | -1.93 | [-2.47, -1.42] |
| fa | opus100,ud | 77.03 | 80.07 | -3.05 | [-3.72, -2.39] |
| fi | opus100,ud | 94.02 | 96.24 | -2.22 | [-2.91, -1.55] |
| fr | ud | 98.91 | 99.44 | -0.53 | [-0.83, -0.23] |
| he | opus100,ud | 92.51 | 93.05 | -0.54 | [-1.42, +0.28] |
| hi | ersatz,opus100,ud | 82.85 | 87.52 | -4.67 | [-5.26, -4.09] |
| it | opus100,ud | 93.56 | 94.97 | -1.41 | [-2.55, +0.13] |
| ja | ersatz,opus100,ud | 81.04 | 87.48 | -6.44 | [-7.27, -5.64] |
| ko | opus100,ud | 86.53 | 89.59 | -3.06 | [-3.82, -2.31] |
| pl | ersatz,opus100,ud | 93.92 | 96.16 | -2.24 | [-2.59, -1.89] |
| ru | ud | 65.83 | 70.18 | -4.35 | [-7.23, -1.59] |
| ta | ersatz,opus100,ud | 80.95 | 88.72 | -7.76 | [-8.69, -6.90] |
| th | opus100 | 44.80 | 73.98 | -29.18 | [-31.72, -26.77] |
| tr | opus100,ud | 95.32 | 96.39 | -1.07 | [-1.46, -0.67] |
| vi | opus100,ud | 94.40 | 95.93 | -1.53 | [-2.11, -0.96] |
| zh | opus100,ud | 86.17 | 87.21 | -1.04 | [-1.96, -0.03] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-hash2-t3l/export) | 38.43 |
| macro F1 B (fastsat:sat-3l-sm:s256:fp32) | 64.59 |
| difference A-B (points) | -26.16 |
| percentile 95% CI (points) | [-26.92, -25.64] |
| margin (points) | -1.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 23.35 | 51.81 | -28.46 | [-36.77, -24.95] |
| de | opus100,ud | 44.49 | 69.41 | -24.92 | [-27.18, -22.71] |
| el | opus100,ud | 35.52 | 65.27 | -29.75 | [-32.74, -26.90] |
| en | opus100,ud | 30.74 | 68.66 | -37.91 | [-40.27, -35.61] |
| es | opus100,ud | 24.00 | 61.43 | -37.43 | [-39.39, -35.55] |
| fa | opus100,ud | 50.56 | 71.72 | -21.16 | [-22.80, -19.60] |
| fi | opus100,ud | 31.61 | 65.55 | -33.94 | [-36.18, -31.70] |
| fr | ud | 36.18 | 67.79 | -31.61 | [-35.04, -28.19] |
| he | opus100,ud | 33.84 | 62.38 | -28.54 | [-31.62, -25.34] |
| hi | ersatz,opus100,ud | 68.57 | 77.56 | -8.99 | [-10.00, -7.99] |
| it | opus100,ud | 23.41 | 58.22 | -34.81 | [-37.66, -32.03] |
| ja | ersatz,opus100,ud | 53.36 | 75.56 | -22.20 | [-23.92, -20.52] |
| ko | opus100,ud | 80.36 | 86.25 | -5.89 | [-6.75, -5.03] |
| pl | ersatz,opus100,ud | 23.64 | 61.01 | -37.37 | [-38.84, -35.94] |
| ru | ud | 27.78 | 52.07 | -24.29 | [-28.34, -20.15] |
| ta | ersatz,opus100,ud | 66.15 | 78.78 | -12.63 | [-14.00, -11.29] |
| th | opus100 | 34.08 | 48.26 | -14.17 | [-17.14, -11.21] |
| tr | opus100,ud | 42.49 | 64.60 | -22.12 | [-24.13, -20.10] |
| vi | opus100,ud | 20.43 | 50.81 | -30.38 | [-32.52, -28.26] |
| zh | opus100,ud | 18.01 | 54.67 | -36.66 | [-39.25, -34.08] |
