# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/byte-4x-hash2-t3l-d35 vs fastsat:sat-3l-sm:s256:fp32

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 16.0s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/byte-4x-hash2-t3l-d35) | 85.25 |
| macro F1 B (fastsat:sat-3l-sm:s256:fp32) | 89.56 |
| difference A-B (points) | -4.31 |
| percentile 95% CI (points) | [-4.52, -4.04] |
| margin (points) | -0.50 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 66.83 | 71.65 | -4.82 | [-5.30, -3.37] |
| de | opus100,ud | 88.06 | 93.11 | -5.06 | [-5.79, -4.34] |
| el | opus100,ud | 94.98 | 97.31 | -2.33 | [-3.27, -1.47] |
| en | opus100,ud | 92.76 | 95.69 | -2.93 | [-3.69, -2.21] |
| es | opus100,ud | 92.96 | 96.46 | -3.50 | [-4.15, -2.87] |
| fa | opus100,ud | 79.00 | 80.07 | -1.07 | [-1.76, -0.36] |
| fi | opus100,ud | 92.79 | 96.24 | -3.45 | [-4.25, -2.69] |
| fr | ud | 97.39 | 99.44 | -2.05 | [-2.63, -1.47] |
| he | opus100,ud | 90.21 | 93.05 | -2.85 | [-4.15, -1.65] |
| hi | ersatz,opus100,ud | 81.78 | 87.52 | -5.74 | [-6.32, -5.17] |
| it | opus100,ud | 91.60 | 94.97 | -3.36 | [-4.43, -2.23] |
| ja | ersatz,opus100,ud | 81.56 | 87.48 | -5.92 | [-6.72, -5.12] |
| ko | opus100,ud | 87.79 | 89.59 | -1.80 | [-2.42, -1.20] |
| pl | ersatz,opus100,ud | 91.13 | 96.16 | -5.03 | [-5.50, -4.57] |
| ru | ud | 59.83 | 70.18 | -10.34 | [-13.18, -7.53] |
| ta | ersatz,opus100,ud | 80.00 | 88.72 | -8.72 | [-9.90, -7.55] |
| th | opus100 | 67.44 | 73.98 | -6.54 | [-7.94, -5.12] |
| tr | opus100,ud | 94.34 | 96.39 | -2.05 | [-2.57, -1.55] |
| vi | opus100,ud | 89.59 | 95.93 | -6.34 | [-7.17, -5.48] |
| zh | opus100,ud | 84.98 | 87.21 | -2.23 | [-3.19, -1.18] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/byte-4x-hash2-t3l-d35) | 53.22 |
| macro F1 B (fastsat:sat-3l-sm:s256:fp32) | 64.59 |
| difference A-B (points) | -11.37 |
| percentile 95% CI (points) | [-11.79, -10.93] |
| margin (points) | -1.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 40.06 | 51.81 | -11.75 | [-13.29, -9.11] |
| de | opus100,ud | 54.23 | 69.41 | -15.18 | [-16.84, -13.52] |
| el | opus100,ud | 52.28 | 65.27 | -12.99 | [-15.30, -10.63] |
| en | opus100,ud | 52.39 | 68.66 | -16.26 | [-17.89, -14.64] |
| es | opus100,ud | 44.00 | 61.43 | -17.43 | [-19.05, -15.85] |
| fa | opus100,ud | 63.84 | 71.72 | -7.88 | [-9.05, -6.70] |
| fi | opus100,ud | 48.13 | 65.55 | -17.42 | [-19.10, -15.72] |
| fr | ud | 55.43 | 67.79 | -12.37 | [-14.48, -10.28] |
| he | opus100,ud | 47.53 | 62.38 | -14.86 | [-17.13, -12.52] |
| hi | ersatz,opus100,ud | 73.30 | 77.56 | -4.26 | [-4.96, -3.59] |
| it | opus100,ud | 43.28 | 58.22 | -14.95 | [-17.42, -12.52] |
| ja | ersatz,opus100,ud | 60.59 | 75.56 | -14.97 | [-16.45, -13.50] |
| ko | opus100,ud | 83.14 | 86.25 | -3.11 | [-3.91, -2.31] |
| pl | ersatz,opus100,ud | 43.34 | 61.01 | -17.67 | [-18.80, -16.53] |
| ru | ud | 40.05 | 52.07 | -12.02 | [-14.68, -9.38] |
| ta | ersatz,opus100,ud | 70.08 | 78.78 | -8.70 | [-10.89, -6.47] |
| th | opus100 | 63.32 | 48.26 | +15.06 | [+12.70, +17.54] |
| tr | opus100,ud | 57.61 | 64.60 | -6.99 | [-8.43, -5.58] |
| vi | opus100,ud | 38.51 | 50.81 | -12.30 | [-14.06, -10.52] |
| zh | opus100,ud | 33.22 | 54.67 | -21.46 | [-24.36, -18.57] |
