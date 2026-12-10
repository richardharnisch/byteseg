# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/byte-4x-t3l-d35 vs fastsat:sat-3l-sm:s256:fp32

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 31.5s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/byte-4x-t3l-d35) | 81.08 |
| macro F1 B (fastsat:sat-3l-sm:s256:fp32) | 89.56 |
| difference A-B (points) | -8.48 |
| percentile 95% CI (points) | [-8.77, -8.14] |
| margin (points) | -0.50 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 57.78 | 71.65 | -13.86 | [-14.91, -11.81] |
| de | opus100,ud | 81.09 | 93.11 | -12.02 | [-13.05, -10.98] |
| el | opus100,ud | 87.69 | 97.31 | -9.62 | [-10.89, -8.31] |
| en | opus100,ud | 91.04 | 95.69 | -4.65 | [-5.58, -3.75] |
| es | opus100,ud | 88.98 | 96.46 | -7.48 | [-8.33, -6.60] |
| fa | opus100,ud | 72.60 | 80.07 | -7.47 | [-8.53, -6.41] |
| fi | opus100,ud | 89.68 | 96.24 | -6.55 | [-7.77, -5.42] |
| fr | ud | 94.44 | 99.44 | -5.00 | [-5.76, -4.22] |
| he | opus100,ud | 88.04 | 93.05 | -5.01 | [-6.74, -3.34] |
| hi | ersatz,opus100,ud | 76.13 | 87.52 | -11.39 | [-12.11, -10.67] |
| it | opus100,ud | 89.07 | 94.97 | -5.90 | [-6.97, -4.86] |
| ja | ersatz,opus100,ud | 75.87 | 87.48 | -11.61 | [-12.52, -10.69] |
| ko | opus100,ud | 84.01 | 89.59 | -5.58 | [-6.41, -4.78] |
| pl | ersatz,opus100,ud | 84.62 | 96.16 | -11.55 | [-12.25, -10.83] |
| ru | ud | 56.04 | 70.18 | -14.14 | [-17.72, -10.55] |
| ta | ersatz,opus100,ud | 72.44 | 88.72 | -16.27 | [-18.51, -14.01] |
| th | opus100 | 66.65 | 73.98 | -7.32 | [-8.67, -5.94] |
| tr | opus100,ud | 93.66 | 96.39 | -2.73 | [-3.52, -2.00] |
| vi | opus100,ud | 88.09 | 95.93 | -7.84 | [-8.92, -6.75] |
| zh | opus100,ud | 83.66 | 87.21 | -3.56 | [-4.55, -2.51] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/byte-4x-t3l-d35) | 36.58 |
| macro F1 B (fastsat:sat-3l-sm:s256:fp32) | 64.59 |
| difference A-B (points) | -28.01 |
| percentile 95% CI (points) | [-28.55, -27.52] |
| margin (points) | -1.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 22.99 | 51.81 | -28.82 | [-33.46, -25.03] |
| de | opus100,ud | 34.04 | 69.41 | -35.37 | [-37.52, -33.22] |
| el | opus100,ud | 31.10 | 65.27 | -34.17 | [-36.89, -31.40] |
| en | opus100,ud | 27.20 | 68.66 | -41.46 | [-43.58, -39.36] |
| es | opus100,ud | 24.39 | 61.43 | -37.05 | [-38.96, -35.16] |
| fa | opus100,ud | 51.20 | 71.72 | -20.52 | [-21.81, -19.17] |
| fi | opus100,ud | 24.79 | 65.55 | -40.77 | [-42.69, -38.89] |
| fr | ud | 32.18 | 67.79 | -35.62 | [-37.92, -33.31] |
| he | opus100,ud | 25.44 | 62.38 | -36.95 | [-39.36, -34.53] |
| hi | ersatz,opus100,ud | 64.13 | 77.56 | -13.44 | [-14.23, -12.64] |
| it | opus100,ud | 24.14 | 58.22 | -34.08 | [-36.92, -31.25] |
| ja | ersatz,opus100,ud | 47.09 | 75.56 | -28.47 | [-30.01, -26.92] |
| ko | opus100,ud | 74.87 | 86.25 | -11.38 | [-12.32, -10.42] |
| pl | ersatz,opus100,ud | 19.61 | 61.01 | -41.39 | [-42.71, -40.07] |
| ru | ud | 27.90 | 52.07 | -24.17 | [-27.49, -20.87] |
| ta | ersatz,opus100,ud | 57.00 | 78.78 | -21.78 | [-23.54, -19.95] |
| th | opus100 | 60.55 | 48.26 | +12.30 | [+9.96, +14.75] |
| tr | opus100,ud | 46.89 | 64.60 | -17.71 | [-19.46, -16.03] |
| vi | opus100,ud | 18.14 | 50.81 | -32.67 | [-34.64, -30.77] |
| zh | opus100,ud | 17.99 | 54.67 | -36.68 | [-39.46, -34.01] |
