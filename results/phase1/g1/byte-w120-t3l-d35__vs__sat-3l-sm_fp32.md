# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/byte-w120-t3l-d35 vs fastsat:sat-3l-sm:s256:fp32

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 31.1s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/byte-w120-t3l-d35) | 80.86 |
| macro F1 B (fastsat:sat-3l-sm:s256:fp32) | 89.56 |
| difference A-B (points) | -8.69 |
| percentile 95% CI (points) | [-8.97, -8.36] |
| margin (points) | -0.50 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 59.34 | 71.65 | -12.30 | [-13.23, -10.32] |
| de | opus100,ud | 80.74 | 93.11 | -12.37 | [-13.34, -11.38] |
| el | opus100,ud | 88.47 | 97.31 | -8.84 | [-10.29, -7.46] |
| en | opus100,ud | 90.74 | 95.69 | -4.94 | [-5.83, -4.07] |
| es | opus100,ud | 87.49 | 96.46 | -8.96 | [-10.01, -7.96] |
| fa | opus100,ud | 73.68 | 80.07 | -6.39 | [-7.25, -5.49] |
| fi | opus100,ud | 88.52 | 96.24 | -7.71 | [-8.98, -6.52] |
| fr | ud | 93.37 | 99.44 | -6.06 | [-6.96, -5.19] |
| he | opus100,ud | 87.91 | 93.05 | -5.14 | [-7.02, -3.37] |
| hi | ersatz,opus100,ud | 77.64 | 87.52 | -9.88 | [-10.61, -9.16] |
| it | opus100,ud | 88.21 | 94.97 | -6.76 | [-8.16, -5.25] |
| ja | ersatz,opus100,ud | 77.17 | 87.48 | -10.31 | [-11.23, -9.41] |
| ko | opus100,ud | 84.12 | 89.59 | -5.48 | [-6.28, -4.69] |
| pl | ersatz,opus100,ud | 82.12 | 96.16 | -14.04 | [-14.85, -13.24] |
| ru | ud | 52.18 | 70.18 | -18.00 | [-21.37, -14.67] |
| ta | ersatz,opus100,ud | 75.93 | 88.72 | -12.79 | [-14.58, -11.13] |
| th | opus100 | 66.16 | 73.98 | -7.82 | [-9.20, -6.48] |
| tr | opus100,ud | 93.01 | 96.39 | -3.38 | [-4.24, -2.59] |
| vi | opus100,ud | 86.93 | 95.93 | -9.00 | [-10.26, -7.75] |
| zh | opus100,ud | 83.51 | 87.21 | -3.70 | [-4.68, -2.67] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/byte-w120-t3l-d35) | 39.00 |
| macro F1 B (fastsat:sat-3l-sm:s256:fp32) | 64.59 |
| difference A-B (points) | -25.59 |
| percentile 95% CI (points) | [-26.11, -25.12] |
| margin (points) | -1.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 24.99 | 51.81 | -26.82 | [-31.59, -23.04] |
| de | opus100,ud | 35.84 | 69.41 | -33.57 | [-35.54, -31.55] |
| el | opus100,ud | 33.43 | 65.27 | -31.84 | [-34.19, -29.42] |
| en | opus100,ud | 32.98 | 68.66 | -35.67 | [-37.54, -33.79] |
| es | opus100,ud | 27.77 | 61.43 | -33.66 | [-35.30, -32.02] |
| fa | opus100,ud | 52.80 | 71.72 | -18.91 | [-20.21, -17.60] |
| fi | opus100,ud | 28.04 | 65.55 | -37.52 | [-39.31, -35.75] |
| fr | ud | 33.94 | 67.79 | -33.86 | [-35.97, -31.73] |
| he | opus100,ud | 27.29 | 62.38 | -35.09 | [-37.99, -32.19] |
| hi | ersatz,opus100,ud | 65.99 | 77.56 | -11.58 | [-12.39, -10.79] |
| it | opus100,ud | 28.06 | 58.22 | -30.16 | [-32.68, -27.58] |
| ja | ersatz,opus100,ud | 48.89 | 75.56 | -26.66 | [-28.27, -25.06] |
| ko | opus100,ud | 74.85 | 86.25 | -11.40 | [-12.44, -10.36] |
| pl | ersatz,opus100,ud | 22.89 | 61.01 | -38.12 | [-39.31, -36.95] |
| ru | ud | 28.68 | 52.07 | -23.38 | [-26.33, -20.37] |
| ta | ersatz,opus100,ud | 62.97 | 78.78 | -15.81 | [-17.28, -14.33] |
| th | opus100 | 60.69 | 48.26 | +12.44 | [+10.11, +14.82] |
| tr | opus100,ud | 48.02 | 64.60 | -16.58 | [-18.35, -14.87] |
| vi | opus100,ud | 21.06 | 50.81 | -29.75 | [-31.69, -27.93] |
| zh | opus100,ud | 20.86 | 54.67 | -33.81 | [-36.52, -31.19] |
