# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/abl-data25v/export vs fastsat:sat-3l-sm:s256:fp32

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 2.5s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/abl-data25v/export) | 83.37 |
| macro F1 B (fastsat:sat-3l-sm:s256:fp32) | 89.56 |
| difference A-B (points) | -6.19 |
| percentile 95% CI (points) | [-6.45, -5.91] |
| margin (points) | -0.50 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 62.92 | 71.65 | -8.72 | [-9.50, -7.43] |
| de | opus100,ud | 86.17 | 93.11 | -6.95 | [-7.81, -6.08] |
| el | opus100,ud | 92.97 | 97.31 | -4.33 | [-5.41, -3.32] |
| en | opus100,ud | 92.02 | 95.69 | -3.67 | [-4.52, -2.85] |
| es | opus100,ud | 90.61 | 96.46 | -5.85 | [-6.60, -5.12] |
| fa | opus100,ud | 77.41 | 80.07 | -2.66 | [-3.48, -1.83] |
| fi | opus100,ud | 91.15 | 96.24 | -5.09 | [-6.06, -4.15] |
| fr | ud | 95.07 | 99.44 | -4.36 | [-5.22, -3.54] |
| he | opus100,ud | 89.87 | 93.05 | -3.18 | [-4.50, -1.95] |
| hi | ersatz,opus100,ud | 80.25 | 87.52 | -7.27 | [-7.86, -6.66] |
| it | opus100,ud | 90.74 | 94.97 | -4.23 | [-5.44, -2.90] |
| ja | ersatz,opus100,ud | 77.72 | 87.48 | -9.76 | [-10.72, -8.81] |
| ko | opus100,ud | 85.78 | 89.59 | -3.81 | [-4.50, -3.14] |
| pl | ersatz,opus100,ud | 88.97 | 96.16 | -7.20 | [-7.75, -6.64] |
| ru | ud | 58.62 | 70.18 | -11.56 | [-14.63, -8.57] |
| ta | ersatz,opus100,ud | 78.04 | 88.72 | -10.67 | [-12.75, -8.88] |
| th | opus100 | 65.46 | 73.98 | -8.52 | [-10.04, -7.00] |
| tr | opus100,ud | 92.52 | 96.39 | -3.87 | [-4.52, -3.23] |
| vi | opus100,ud | 88.68 | 95.93 | -7.25 | [-8.20, -6.30] |
| zh | opus100,ud | 82.38 | 87.21 | -4.84 | [-5.89, -3.74] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/abl-data25v/export) | 47.05 |
| macro F1 B (fastsat:sat-3l-sm:s256:fp32) | 64.59 |
| difference A-B (points) | -17.54 |
| percentile 95% CI (points) | [-18.01, -17.07] |
| margin (points) | -1.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 32.95 | 51.81 | -18.86 | [-21.49, -15.89] |
| de | opus100,ud | 48.28 | 69.41 | -21.13 | [-22.96, -19.30] |
| el | opus100,ud | 43.81 | 65.27 | -21.46 | [-23.74, -19.15] |
| en | opus100,ud | 46.22 | 68.66 | -22.44 | [-24.18, -20.74] |
| es | opus100,ud | 36.16 | 61.43 | -25.27 | [-26.97, -23.60] |
| fa | opus100,ud | 60.73 | 71.72 | -10.99 | [-12.21, -9.78] |
| fi | opus100,ud | 43.64 | 65.55 | -21.91 | [-23.74, -20.08] |
| fr | ud | 44.38 | 67.79 | -23.41 | [-25.96, -20.86] |
| he | opus100,ud | 37.78 | 62.38 | -24.60 | [-27.12, -22.19] |
| hi | ersatz,opus100,ud | 70.24 | 77.56 | -7.32 | [-8.09, -6.57] |
| it | opus100,ud | 33.45 | 58.22 | -24.77 | [-27.41, -22.10] |
| ja | ersatz,opus100,ud | 54.24 | 75.56 | -21.32 | [-23.16, -19.56] |
| ko | opus100,ud | 79.49 | 86.25 | -6.76 | [-7.57, -5.96] |
| pl | ersatz,opus100,ud | 34.69 | 61.01 | -26.32 | [-27.60, -25.06] |
| ru | ud | 34.48 | 52.07 | -17.59 | [-20.49, -14.72] |
| ta | ersatz,opus100,ud | 66.88 | 78.78 | -11.90 | [-14.35, -9.59] |
| th | opus100 | 61.64 | 48.26 | +13.38 | [+11.01, +15.82] |
| tr | opus100,ud | 55.08 | 64.60 | -9.53 | [-11.06, -8.06] |
| vi | opus100,ud | 30.66 | 50.81 | -20.15 | [-22.05, -18.29] |
| zh | opus100,ud | 26.24 | 54.67 | -28.43 | [-31.36, -25.49] |
