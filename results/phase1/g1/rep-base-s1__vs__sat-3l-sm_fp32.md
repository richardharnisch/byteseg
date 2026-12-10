# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/rep-base-s1/export vs fastsat:sat-3l-sm:s256:fp32

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 2.6s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/rep-base-s1/export) | 80.24 |
| macro F1 B (fastsat:sat-3l-sm:s256:fp32) | 89.56 |
| difference A-B (points) | -9.31 |
| percentile 95% CI (points) | [-9.65, -8.94] |
| margin (points) | -0.50 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 60.01 | 71.65 | -11.64 | [-12.86, -9.61] |
| de | opus100,ud | 78.95 | 93.11 | -14.16 | [-15.36, -12.98] |
| el | opus100,ud | 88.53 | 97.31 | -8.77 | [-10.14, -7.39] |
| en | opus100,ud | 90.18 | 95.69 | -5.51 | [-6.79, -4.33] |
| es | opus100,ud | 86.46 | 96.46 | -10.00 | [-11.10, -8.92] |
| fa | opus100,ud | 73.12 | 80.07 | -6.96 | [-7.86, -6.04] |
| fi | opus100,ud | 88.92 | 96.24 | -7.32 | [-8.60, -6.06] |
| fr | ud | 92.36 | 99.44 | -7.08 | [-7.99, -6.18] |
| he | opus100,ud | 87.68 | 93.05 | -5.37 | [-7.42, -3.51] |
| hi | ersatz,opus100,ud | 75.76 | 87.52 | -11.76 | [-12.53, -11.01] |
| it | opus100,ud | 87.09 | 94.97 | -7.88 | [-9.37, -6.47] |
| ja | ersatz,opus100,ud | 74.37 | 87.48 | -13.11 | [-14.09, -12.11] |
| ko | opus100,ud | 84.22 | 89.59 | -5.38 | [-6.20, -4.58] |
| pl | ersatz,opus100,ud | 82.19 | 96.16 | -13.98 | [-14.79, -13.16] |
| ru | ud | 53.28 | 70.18 | -16.90 | [-20.33, -13.49] |
| ta | ersatz,opus100,ud | 73.43 | 88.72 | -15.29 | [-19.01, -11.97] |
| th | opus100 | 66.14 | 73.98 | -7.84 | [-9.22, -6.46] |
| tr | opus100,ud | 93.54 | 96.39 | -2.85 | [-3.71, -2.04] |
| vi | opus100,ud | 85.25 | 95.93 | -10.69 | [-12.00, -9.40] |
| zh | opus100,ud | 83.41 | 87.21 | -3.80 | [-4.84, -2.70] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/rep-base-s1/export) | 36.67 |
| macro F1 B (fastsat:sat-3l-sm:s256:fp32) | 64.59 |
| difference A-B (points) | -27.93 |
| percentile 95% CI (points) | [-28.52, -27.42] |
| margin (points) | -1.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 20.48 | 51.81 | -31.32 | [-37.37, -27.33] |
| de | opus100,ud | 35.06 | 69.41 | -34.35 | [-36.40, -32.32] |
| el | opus100,ud | 30.94 | 65.27 | -34.33 | [-37.02, -31.53] |
| en | opus100,ud | 27.98 | 68.66 | -40.67 | [-42.65, -38.66] |
| es | opus100,ud | 25.58 | 61.43 | -35.85 | [-37.69, -34.07] |
| fa | opus100,ud | 50.73 | 71.72 | -20.99 | [-22.28, -19.65] |
| fi | opus100,ud | 24.01 | 65.55 | -41.54 | [-43.34, -39.74] |
| fr | ud | 31.79 | 67.79 | -36.00 | [-38.51, -33.57] |
| he | opus100,ud | 26.79 | 62.38 | -35.60 | [-38.17, -32.85] |
| hi | ersatz,opus100,ud | 63.34 | 77.56 | -14.22 | [-15.07, -13.40] |
| it | opus100,ud | 26.87 | 58.22 | -31.36 | [-33.92, -28.81] |
| ja | ersatz,opus100,ud | 46.54 | 75.56 | -29.02 | [-30.49, -27.52] |
| ko | opus100,ud | 75.52 | 86.25 | -10.73 | [-11.70, -9.78] |
| pl | ersatz,opus100,ud | 19.05 | 61.01 | -41.95 | [-43.23, -40.67] |
| ru | ud | 28.74 | 52.07 | -23.33 | [-26.11, -20.57] |
| ta | ersatz,opus100,ud | 57.67 | 78.78 | -21.11 | [-24.08, -18.33] |
| th | opus100 | 61.03 | 48.26 | +12.77 | [+10.28, +15.35] |
| tr | opus100,ud | 47.69 | 64.60 | -16.92 | [-18.69, -15.19] |
| vi | opus100,ud | 16.58 | 50.81 | -34.23 | [-36.21, -32.28] |
| zh | opus100,ud | 16.92 | 54.67 | -37.75 | [-40.72, -34.52] |
