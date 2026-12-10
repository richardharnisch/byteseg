# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/diag/exports/byte-4x-t12l-d35 vs fastsat:sat-3l-sm:s256:fp32

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 2.4s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/diag/exports/byte-4x-t12l-d35) | 81.38 |
| macro F1 B (fastsat:sat-3l-sm:s256:fp32) | 89.56 |
| difference A-B (points) | -8.18 |
| percentile 95% CI (points) | [-8.45, -7.85] |
| margin (points) | -0.50 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 57.93 | 71.65 | -13.71 | [-14.58, -11.66] |
| de | opus100,ud | 81.77 | 93.11 | -11.34 | [-12.42, -10.24] |
| el | opus100,ud | 87.71 | 97.31 | -9.60 | [-10.83, -8.33] |
| en | opus100,ud | 90.90 | 95.69 | -4.79 | [-5.72, -3.88] |
| es | opus100,ud | 88.73 | 96.46 | -7.72 | [-8.65, -6.80] |
| fa | opus100,ud | 73.48 | 80.07 | -6.59 | [-7.61, -5.54] |
| fi | opus100,ud | 90.05 | 96.24 | -6.18 | [-7.37, -5.06] |
| fr | ud | 94.50 | 99.44 | -4.94 | [-5.74, -4.15] |
| he | opus100,ud | 88.31 | 93.05 | -4.75 | [-6.28, -3.27] |
| hi | ersatz,opus100,ud | 76.56 | 87.52 | -10.96 | [-11.67, -10.23] |
| it | opus100,ud | 88.81 | 94.97 | -6.16 | [-7.33, -5.03] |
| ja | ersatz,opus100,ud | 76.90 | 87.48 | -10.58 | [-11.54, -9.59] |
| ko | opus100,ud | 83.65 | 89.59 | -5.94 | [-6.76, -5.13] |
| pl | ersatz,opus100,ud | 85.18 | 96.16 | -10.98 | [-11.67, -10.29] |
| ru | ud | 55.68 | 70.18 | -14.50 | [-17.78, -11.20] |
| ta | ersatz,opus100,ud | 73.58 | 88.72 | -15.14 | [-17.47, -12.83] |
| th | opus100 | 66.81 | 73.98 | -7.16 | [-8.55, -5.80] |
| tr | opus100,ud | 93.84 | 96.39 | -2.55 | [-3.33, -1.84] |
| vi | opus100,ud | 88.73 | 95.93 | -7.21 | [-8.24, -6.20] |
| zh | opus100,ud | 84.44 | 87.21 | -2.77 | [-3.76, -1.71] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/diag/exports/byte-4x-t12l-d35) | 36.43 |
| macro F1 B (fastsat:sat-3l-sm:s256:fp32) | 64.59 |
| difference A-B (points) | -28.16 |
| percentile 95% CI (points) | [-28.72, -27.66] |
| margin (points) | -1.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 23.56 | 51.81 | -28.25 | [-32.61, -24.36] |
| de | opus100,ud | 32.91 | 69.41 | -36.50 | [-38.64, -34.34] |
| el | opus100,ud | 32.68 | 65.27 | -32.59 | [-35.36, -29.68] |
| en | opus100,ud | 26.91 | 68.66 | -41.74 | [-43.69, -39.80] |
| es | opus100,ud | 23.64 | 61.43 | -37.80 | [-39.61, -36.02] |
| fa | opus100,ud | 51.37 | 71.72 | -20.35 | [-21.68, -19.00] |
| fi | opus100,ud | 25.24 | 65.55 | -40.32 | [-42.22, -38.43] |
| fr | ud | 32.95 | 67.79 | -34.84 | [-37.17, -32.57] |
| he | opus100,ud | 22.92 | 62.38 | -39.46 | [-42.35, -36.52] |
| hi | ersatz,opus100,ud | 64.58 | 77.56 | -12.98 | [-13.79, -12.18] |
| it | opus100,ud | 23.09 | 58.22 | -35.14 | [-38.12, -32.21] |
| ja | ersatz,opus100,ud | 47.77 | 75.56 | -27.79 | [-29.45, -26.08] |
| ko | opus100,ud | 74.36 | 86.25 | -11.89 | [-12.90, -10.84] |
| pl | ersatz,opus100,ud | 18.64 | 61.01 | -42.37 | [-43.65, -41.08] |
| ru | ud | 26.70 | 52.07 | -25.37 | [-28.89, -21.90] |
| ta | ersatz,opus100,ud | 57.82 | 78.78 | -20.95 | [-22.85, -19.04] |
| th | opus100 | 61.66 | 48.26 | +13.41 | [+11.01, +15.86] |
| tr | opus100,ud | 46.89 | 64.60 | -17.71 | [-19.52, -15.93] |
| vi | opus100,ud | 16.48 | 50.81 | -34.33 | [-36.34, -32.38] |
| zh | opus100,ud | 18.37 | 54.67 | -36.31 | [-38.96, -33.66] |
