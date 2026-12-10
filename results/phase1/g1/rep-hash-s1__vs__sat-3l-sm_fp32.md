# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/rep-hash-s1/export vs fastsat:sat-3l-sm:s256:fp32

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 2.5s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/rep-hash-s1/export) | 84.77 |
| macro F1 B (fastsat:sat-3l-sm:s256:fp32) | 89.56 |
| difference A-B (points) | -4.78 |
| percentile 95% CI (points) | [-5.02, -4.50] |
| margin (points) | -0.50 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 65.99 | 71.65 | -5.66 | [-6.16, -4.15] |
| de | opus100,ud | 87.49 | 93.11 | -5.62 | [-6.43, -4.83] |
| el | opus100,ud | 93.77 | 97.31 | -3.53 | [-4.48, -2.65] |
| en | opus100,ud | 92.81 | 95.69 | -2.88 | [-3.68, -2.10] |
| es | opus100,ud | 92.21 | 96.46 | -4.25 | [-4.97, -3.55] |
| fa | opus100,ud | 78.92 | 80.07 | -1.16 | [-1.89, -0.37] |
| fi | opus100,ud | 92.29 | 96.24 | -3.95 | [-4.81, -3.12] |
| fr | ud | 96.54 | 99.44 | -2.90 | [-3.55, -2.24] |
| he | opus100,ud | 90.08 | 93.05 | -2.97 | [-4.26, -1.75] |
| hi | ersatz,opus100,ud | 81.70 | 87.52 | -5.82 | [-6.36, -5.30] |
| it | opus100,ud | 91.04 | 94.97 | -3.92 | [-5.00, -2.67] |
| ja | ersatz,opus100,ud | 81.70 | 87.48 | -5.78 | [-6.62, -4.93] |
| ko | opus100,ud | 87.34 | 89.59 | -2.25 | [-2.86, -1.65] |
| pl | ersatz,opus100,ud | 90.82 | 96.16 | -5.34 | [-5.83, -4.87] |
| ru | ud | 60.44 | 70.18 | -9.74 | [-12.87, -6.68] |
| ta | ersatz,opus100,ud | 78.85 | 88.72 | -9.87 | [-11.55, -8.34] |
| th | opus100 | 66.38 | 73.98 | -7.60 | [-9.11, -6.08] |
| tr | opus100,ud | 93.96 | 96.39 | -2.43 | [-2.96, -1.91] |
| vi | opus100,ud | 88.92 | 95.93 | -7.01 | [-7.87, -6.15] |
| zh | opus100,ud | 84.24 | 87.21 | -2.97 | [-3.94, -1.94] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/rep-hash-s1/export) | 51.79 |
| macro F1 B (fastsat:sat-3l-sm:s256:fp32) | 64.59 |
| difference A-B (points) | -12.80 |
| percentile 95% CI (points) | [-13.23, -12.35] |
| margin (points) | -1.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 38.71 | 51.81 | -13.10 | [-15.09, -10.31] |
| de | opus100,ud | 53.28 | 69.41 | -16.13 | [-17.76, -14.50] |
| el | opus100,ud | 49.41 | 65.27 | -15.86 | [-18.17, -13.54] |
| en | opus100,ud | 52.17 | 68.66 | -16.49 | [-18.22, -14.78] |
| es | opus100,ud | 42.44 | 61.43 | -18.99 | [-20.64, -17.43] |
| fa | opus100,ud | 64.07 | 71.72 | -7.65 | [-8.73, -6.56] |
| fi | opus100,ud | 45.92 | 65.55 | -19.64 | [-21.25, -18.01] |
| fr | ud | 51.08 | 67.79 | -16.72 | [-18.89, -14.51] |
| he | opus100,ud | 44.54 | 62.38 | -17.84 | [-19.88, -15.82] |
| hi | ersatz,opus100,ud | 72.57 | 77.56 | -4.99 | [-5.70, -4.28] |
| it | opus100,ud | 41.02 | 58.22 | -17.21 | [-19.38, -15.05] |
| ja | ersatz,opus100,ud | 59.96 | 75.56 | -15.60 | [-17.05, -14.11] |
| ko | opus100,ud | 83.07 | 86.25 | -3.18 | [-3.94, -2.42] |
| pl | ersatz,opus100,ud | 40.31 | 61.01 | -20.69 | [-21.89, -19.55] |
| ru | ud | 38.44 | 52.07 | -13.63 | [-16.54, -10.58] |
| ta | ersatz,opus100,ud | 69.35 | 78.78 | -9.43 | [-11.98, -6.99] |
| th | opus100 | 61.89 | 48.26 | +13.64 | [+11.17, +16.16] |
| tr | opus100,ud | 57.55 | 64.60 | -7.05 | [-8.58, -5.54] |
| vi | opus100,ud | 38.17 | 50.81 | -12.64 | [-14.43, -10.79] |
| zh | opus100,ud | 31.91 | 54.67 | -22.76 | [-25.65, -19.87] |
