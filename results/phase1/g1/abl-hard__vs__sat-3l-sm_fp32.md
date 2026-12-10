# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/abl-hard/export vs fastsat:sat-3l-sm:s256:fp32

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 2.9s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/abl-hard/export) | 85.00 |
| macro F1 B (fastsat:sat-3l-sm:s256:fp32) | 89.56 |
| difference A-B (points) | -4.56 |
| percentile 95% CI (points) | [-4.78, -4.28] |
| margin (points) | -0.50 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 66.22 | 71.65 | -5.42 | [-5.93, -3.92] |
| de | opus100,ud | 87.55 | 93.11 | -5.56 | [-6.32, -4.82] |
| el | opus100,ud | 94.65 | 97.31 | -2.65 | [-3.60, -1.78] |
| en | opus100,ud | 92.88 | 95.69 | -2.81 | [-3.55, -2.09] |
| es | opus100,ud | 92.88 | 96.46 | -3.58 | [-4.20, -2.97] |
| fa | opus100,ud | 79.13 | 80.07 | -0.94 | [-1.64, -0.26] |
| fi | opus100,ud | 92.69 | 96.24 | -3.55 | [-4.41, -2.76] |
| fr | ud | 97.06 | 99.44 | -2.37 | [-2.99, -1.79] |
| he | opus100,ud | 90.69 | 93.05 | -2.36 | [-3.41, -1.37] |
| hi | ersatz,opus100,ud | 81.55 | 87.52 | -5.97 | [-6.56, -5.38] |
| it | opus100,ud | 91.85 | 94.97 | -3.12 | [-4.29, -1.75] |
| ja | ersatz,opus100,ud | 80.51 | 87.48 | -6.97 | [-7.82, -6.13] |
| ko | opus100,ud | 87.58 | 89.59 | -2.01 | [-2.68, -1.37] |
| pl | ersatz,opus100,ud | 90.64 | 96.16 | -5.52 | [-6.02, -5.03] |
| ru | ud | 57.93 | 70.18 | -12.25 | [-15.48, -9.06] |
| ta | ersatz,opus100,ud | 80.00 | 88.72 | -8.72 | [-10.18, -7.45] |
| th | opus100 | 67.89 | 73.98 | -6.09 | [-7.35, -4.82] |
| tr | opus100,ud | 93.90 | 96.39 | -2.49 | [-3.13, -1.90] |
| vi | opus100,ud | 90.35 | 95.93 | -5.58 | [-6.43, -4.73] |
| zh | opus100,ud | 84.04 | 87.21 | -3.17 | [-4.20, -2.10] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/abl-hard/export) | 53.03 |
| macro F1 B (fastsat:sat-3l-sm:s256:fp32) | 64.59 |
| difference A-B (points) | -11.56 |
| percentile 95% CI (points) | [-11.97, -11.10] |
| margin (points) | -1.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 40.37 | 51.81 | -11.44 | [-12.67, -8.69] |
| de | opus100,ud | 54.48 | 69.41 | -14.93 | [-16.74, -13.11] |
| el | opus100,ud | 51.80 | 65.27 | -13.47 | [-15.61, -11.33] |
| en | opus100,ud | 54.17 | 68.66 | -14.49 | [-16.05, -12.89] |
| es | opus100,ud | 43.90 | 61.43 | -17.53 | [-19.13, -15.98] |
| fa | opus100,ud | 64.21 | 71.72 | -7.51 | [-8.70, -6.34] |
| fi | opus100,ud | 48.40 | 65.55 | -17.16 | [-18.74, -15.56] |
| fr | ud | 54.21 | 67.79 | -13.58 | [-15.75, -11.42] |
| he | opus100,ud | 46.43 | 62.38 | -15.95 | [-18.17, -13.72] |
| hi | ersatz,opus100,ud | 72.94 | 77.56 | -4.62 | [-5.33, -3.92] |
| it | opus100,ud | 42.55 | 58.22 | -15.68 | [-17.99, -13.42] |
| ja | ersatz,opus100,ud | 59.51 | 75.56 | -16.05 | [-17.55, -14.53] |
| ko | opus100,ud | 83.07 | 86.25 | -3.18 | [-3.91, -2.43] |
| pl | ersatz,opus100,ud | 41.99 | 61.01 | -19.02 | [-20.16, -17.88] |
| ru | ud | 38.68 | 52.07 | -13.39 | [-16.38, -10.31] |
| ta | ersatz,opus100,ud | 70.58 | 78.78 | -8.20 | [-10.57, -5.61] |
| th | opus100 | 64.70 | 48.26 | +16.45 | [+13.99, +18.95] |
| tr | opus100,ud | 58.69 | 64.60 | -5.91 | [-7.40, -4.45] |
| vi | opus100,ud | 37.83 | 50.81 | -12.98 | [-14.74, -11.23] |
| zh | opus100,ud | 32.12 | 54.67 | -22.55 | [-25.48, -19.59] |
