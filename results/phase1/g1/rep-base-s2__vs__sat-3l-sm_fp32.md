# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/rep-base-s2/export vs fastsat:sat-3l-sm:s256:fp32

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 3.1s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/rep-base-s2/export) | 81.26 |
| macro F1 B (fastsat:sat-3l-sm:s256:fp32) | 89.56 |
| difference A-B (points) | -8.30 |
| percentile 95% CI (points) | [-8.63, -7.94] |
| margin (points) | -0.50 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 61.17 | 71.65 | -10.48 | [-11.46, -8.53] |
| de | opus100,ud | 81.60 | 93.11 | -11.51 | [-12.60, -10.43] |
| el | opus100,ud | 88.51 | 97.31 | -8.80 | [-10.12, -7.49] |
| en | opus100,ud | 91.10 | 95.69 | -4.59 | [-5.53, -3.69] |
| es | opus100,ud | 87.97 | 96.46 | -8.49 | [-9.53, -7.46] |
| fa | opus100,ud | 74.29 | 80.07 | -5.78 | [-6.67, -4.87] |
| fi | opus100,ud | 90.38 | 96.24 | -5.85 | [-7.01, -4.77] |
| fr | ud | 94.93 | 99.44 | -4.51 | [-5.29, -3.76] |
| he | opus100,ud | 88.25 | 93.05 | -4.80 | [-6.59, -3.13] |
| hi | ersatz,opus100,ud | 77.01 | 87.52 | -10.51 | [-11.28, -9.74] |
| it | opus100,ud | 89.12 | 94.97 | -5.84 | [-7.10, -4.64] |
| ja | ersatz,opus100,ud | 75.82 | 87.48 | -11.66 | [-12.60, -10.71] |
| ko | opus100,ud | 84.11 | 89.59 | -5.48 | [-6.27, -4.71] |
| pl | ersatz,opus100,ud | 86.30 | 96.16 | -9.87 | [-10.55, -9.19] |
| ru | ud | 53.15 | 70.18 | -17.02 | [-21.30, -12.88] |
| ta | ersatz,opus100,ud | 74.55 | 88.72 | -14.17 | [-16.73, -11.44] |
| th | opus100 | 64.96 | 73.98 | -9.01 | [-10.60, -7.47] |
| tr | opus100,ud | 93.95 | 96.39 | -2.44 | [-3.03, -1.87] |
| vi | opus100,ud | 85.06 | 95.93 | -10.88 | [-12.13, -9.61] |
| zh | opus100,ud | 82.93 | 87.21 | -4.28 | [-5.24, -3.28] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/rep-base-s2/export) | 36.04 |
| macro F1 B (fastsat:sat-3l-sm:s256:fp32) | 64.59 |
| difference A-B (points) | -28.55 |
| percentile 95% CI (points) | [-29.20, -28.05] |
| margin (points) | -1.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 24.26 | 51.81 | -27.55 | [-34.09, -23.58] |
| de | opus100,ud | 30.74 | 69.41 | -38.67 | [-40.86, -36.48] |
| el | opus100,ud | 29.71 | 65.27 | -35.56 | [-38.37, -32.69] |
| en | opus100,ud | 25.01 | 68.66 | -43.64 | [-45.59, -41.74] |
| es | opus100,ud | 23.26 | 61.43 | -38.17 | [-39.94, -36.40] |
| fa | opus100,ud | 50.62 | 71.72 | -21.10 | [-22.48, -19.74] |
| fi | opus100,ud | 23.91 | 65.55 | -41.64 | [-43.54, -39.74] |
| fr | ud | 32.38 | 67.79 | -35.41 | [-37.84, -32.98] |
| he | opus100,ud | 24.77 | 62.38 | -37.62 | [-40.59, -34.39] |
| hi | ersatz,opus100,ud | 65.00 | 77.56 | -12.56 | [-13.41, -11.72] |
| it | opus100,ud | 25.77 | 58.22 | -32.46 | [-35.21, -29.65] |
| ja | ersatz,opus100,ud | 44.63 | 75.56 | -30.93 | [-32.65, -29.26] |
| ko | opus100,ud | 75.84 | 86.25 | -10.41 | [-11.28, -9.53] |
| pl | ersatz,opus100,ud | 18.31 | 61.01 | -42.69 | [-43.92, -41.44] |
| ru | ud | 24.90 | 52.07 | -27.17 | [-30.82, -23.61] |
| ta | ersatz,opus100,ud | 60.25 | 78.78 | -18.52 | [-20.79, -16.07] |
| th | opus100 | 60.05 | 48.26 | +11.79 | [+9.45, +14.25] |
| tr | opus100,ud | 47.79 | 64.60 | -16.81 | [-18.55, -15.09] |
| vi | opus100,ud | 17.20 | 50.81 | -33.61 | [-35.64, -31.65] |
| zh | opus100,ud | 16.40 | 54.67 | -38.27 | [-40.78, -35.78] |
