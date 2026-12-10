# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/abl-deep/export vs fastsat:sat-3l-sm:s256:fp32

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 3.4s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/abl-deep/export) | 82.89 |
| macro F1 B (fastsat:sat-3l-sm:s256:fp32) | 89.56 |
| difference A-B (points) | -6.66 |
| percentile 95% CI (points) | [-6.93, -6.36] |
| margin (points) | -0.50 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 61.66 | 71.65 | -9.99 | [-10.61, -8.40] |
| de | opus100,ud | 85.38 | 93.11 | -7.74 | [-8.59, -6.90] |
| el | opus100,ud | 89.99 | 97.31 | -7.31 | [-8.70, -6.01] |
| en | opus100,ud | 91.34 | 95.69 | -4.35 | [-5.20, -3.53] |
| es | opus100,ud | 91.06 | 96.46 | -5.40 | [-6.18, -4.64] |
| fa | opus100,ud | 75.03 | 80.07 | -5.04 | [-5.91, -4.17] |
| fi | opus100,ud | 91.55 | 96.24 | -4.69 | [-5.68, -3.76] |
| fr | ud | 96.36 | 99.44 | -3.08 | [-3.67, -2.51] |
| he | opus100,ud | 89.14 | 93.05 | -3.92 | [-5.32, -2.58] |
| hi | ersatz,opus100,ud | 78.79 | 87.52 | -8.73 | [-9.39, -8.09] |
| it | opus100,ud | 91.12 | 94.97 | -3.85 | [-4.91, -2.79] |
| ja | ersatz,opus100,ud | 76.01 | 87.48 | -11.47 | [-12.38, -10.54] |
| ko | opus100,ud | 84.69 | 89.59 | -4.90 | [-5.66, -4.16] |
| pl | ersatz,opus100,ud | 88.12 | 96.16 | -8.04 | [-8.64, -7.47] |
| ru | ud | 57.58 | 70.18 | -12.60 | [-15.92, -9.34] |
| ta | ersatz,opus100,ud | 75.33 | 88.72 | -13.39 | [-15.76, -11.17] |
| th | opus100 | 66.30 | 73.98 | -7.67 | [-9.27, -6.15] |
| tr | opus100,ud | 94.06 | 96.39 | -2.33 | [-2.99, -1.73] |
| vi | opus100,ud | 90.01 | 95.93 | -5.92 | [-6.97, -4.93] |
| zh | opus100,ud | 84.39 | 87.21 | -2.82 | [-3.75, -1.79] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/abl-deep/export) | 39.37 |
| macro F1 B (fastsat:sat-3l-sm:s256:fp32) | 64.59 |
| difference A-B (points) | -25.22 |
| percentile 95% CI (points) | [-25.76, -24.73] |
| margin (points) | -1.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 28.91 | 51.81 | -22.90 | [-27.05, -19.22] |
| de | opus100,ud | 38.62 | 69.41 | -30.79 | [-32.98, -28.60] |
| el | opus100,ud | 36.86 | 65.27 | -28.41 | [-30.78, -25.98] |
| en | opus100,ud | 29.02 | 68.66 | -39.63 | [-41.75, -37.50] |
| es | opus100,ud | 27.91 | 61.43 | -33.52 | [-35.42, -31.66] |
| fa | opus100,ud | 54.92 | 71.72 | -16.79 | [-18.12, -15.43] |
| fi | opus100,ud | 26.27 | 65.55 | -39.29 | [-41.15, -37.41] |
| fr | ud | 36.03 | 67.79 | -31.76 | [-34.20, -29.35] |
| he | opus100,ud | 27.95 | 62.38 | -34.44 | [-37.32, -31.55] |
| hi | ersatz,opus100,ud | 68.09 | 77.56 | -9.47 | [-10.25, -8.71] |
| it | opus100,ud | 27.37 | 58.22 | -30.86 | [-33.64, -28.13] |
| ja | ersatz,opus100,ud | 46.33 | 75.56 | -29.23 | [-30.78, -27.62] |
| ko | opus100,ud | 77.02 | 86.25 | -9.22 | [-10.15, -8.32] |
| pl | ersatz,opus100,ud | 19.67 | 61.01 | -41.34 | [-42.72, -39.99] |
| ru | ud | 33.56 | 52.07 | -18.51 | [-21.66, -15.51] |
| ta | ersatz,opus100,ud | 62.59 | 78.78 | -16.19 | [-18.65, -13.78] |
| th | opus100 | 59.38 | 48.26 | +11.13 | [+8.71, +13.59] |
| tr | opus100,ud | 47.63 | 64.60 | -16.98 | [-18.75, -15.22] |
| vi | opus100,ud | 21.99 | 50.81 | -28.82 | [-30.80, -26.90] |
| zh | opus100,ud | 17.28 | 54.67 | -37.40 | [-39.88, -34.91] |
