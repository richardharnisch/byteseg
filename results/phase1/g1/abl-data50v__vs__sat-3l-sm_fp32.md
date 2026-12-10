# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/abl-data50v/export vs fastsat:sat-3l-sm:s256:fp32

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 2.2s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/abl-data50v/export) | 84.53 |
| macro F1 B (fastsat:sat-3l-sm:s256:fp32) | 89.56 |
| difference A-B (points) | -5.03 |
| percentile 95% CI (points) | [-5.28, -4.75] |
| margin (points) | -0.50 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 65.42 | 71.65 | -6.22 | [-6.80, -4.87] |
| de | opus100,ud | 86.74 | 93.11 | -6.38 | [-7.19, -5.57] |
| el | opus100,ud | 94.23 | 97.31 | -3.07 | [-3.98, -2.26] |
| en | opus100,ud | 92.17 | 95.69 | -3.51 | [-4.30, -2.75] |
| es | opus100,ud | 91.90 | 96.46 | -4.56 | [-5.23, -3.90] |
| fa | opus100,ud | 78.44 | 80.07 | -1.63 | [-2.36, -0.88] |
| fi | opus100,ud | 92.25 | 96.24 | -3.98 | [-4.88, -3.16] |
| fr | ud | 96.53 | 99.44 | -2.90 | [-3.56, -2.25] |
| he | opus100,ud | 90.95 | 93.05 | -2.11 | [-3.23, -1.06] |
| hi | ersatz,opus100,ud | 81.61 | 87.52 | -5.91 | [-6.48, -5.32] |
| it | opus100,ud | 91.13 | 94.97 | -3.84 | [-4.96, -2.55] |
| ja | ersatz,opus100,ud | 79.87 | 87.48 | -7.61 | [-8.43, -6.78] |
| ko | opus100,ud | 86.63 | 89.59 | -2.96 | [-3.62, -2.29] |
| pl | ersatz,opus100,ud | 90.53 | 96.16 | -5.64 | [-6.14, -5.13] |
| ru | ud | 60.27 | 70.18 | -9.91 | [-13.27, -6.71] |
| ta | ersatz,opus100,ud | 79.01 | 88.72 | -9.71 | [-11.08, -8.43] |
| th | opus100 | 65.46 | 73.98 | -8.52 | [-10.16, -6.89] |
| tr | opus100,ud | 93.47 | 96.39 | -2.92 | [-3.47, -2.39] |
| vi | opus100,ud | 90.26 | 95.93 | -5.67 | [-6.56, -4.83] |
| zh | opus100,ud | 83.66 | 87.21 | -3.55 | [-4.64, -2.43] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/abl-data50v/export) | 49.81 |
| macro F1 B (fastsat:sat-3l-sm:s256:fp32) | 64.59 |
| difference A-B (points) | -14.79 |
| percentile 95% CI (points) | [-15.22, -14.33] |
| margin (points) | -1.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 36.53 | 51.81 | -15.27 | [-17.47, -12.18] |
| de | opus100,ud | 51.81 | 69.41 | -17.60 | [-19.27, -15.90] |
| el | opus100,ud | 46.76 | 65.27 | -18.52 | [-20.53, -16.45] |
| en | opus100,ud | 49.09 | 68.66 | -19.57 | [-21.52, -17.62] |
| es | opus100,ud | 39.41 | 61.43 | -22.03 | [-23.66, -20.40] |
| fa | opus100,ud | 62.31 | 71.72 | -9.40 | [-10.60, -8.19] |
| fi | opus100,ud | 45.16 | 65.55 | -20.40 | [-22.09, -18.68] |
| fr | ud | 50.22 | 67.79 | -17.57 | [-20.06, -15.13] |
| he | opus100,ud | 40.57 | 62.38 | -21.81 | [-24.34, -19.32] |
| hi | ersatz,opus100,ud | 72.25 | 77.56 | -5.32 | [-6.03, -4.59] |
| it | opus100,ud | 39.08 | 58.22 | -19.15 | [-21.41, -16.90] |
| ja | ersatz,opus100,ud | 58.07 | 75.56 | -17.49 | [-19.14, -15.88] |
| ko | opus100,ud | 81.66 | 86.25 | -4.59 | [-5.38, -3.82] |
| pl | ersatz,opus100,ud | 38.05 | 61.01 | -22.96 | [-24.15, -21.78] |
| ru | ud | 37.06 | 52.07 | -15.01 | [-17.85, -12.21] |
| ta | ersatz,opus100,ud | 69.48 | 78.78 | -9.30 | [-11.74, -6.94] |
| th | opus100 | 61.51 | 48.26 | +13.25 | [+10.83, +15.77] |
| tr | opus100,ud | 55.94 | 64.60 | -8.66 | [-10.10, -7.22] |
| vi | opus100,ud | 33.52 | 50.81 | -17.29 | [-19.08, -15.53] |
| zh | opus100,ud | 27.65 | 54.67 | -27.02 | [-29.57, -24.40] |
