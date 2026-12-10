# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/byte-4x-hash-t3l-d35 vs fastsat:sat-3l-sm:s256:fp32

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 32.5s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/byte-4x-hash-t3l-d35) | 85.04 |
| macro F1 B (fastsat:sat-3l-sm:s256:fp32) | 89.56 |
| difference A-B (points) | -4.51 |
| percentile 95% CI (points) | [-4.74, -4.24] |
| margin (points) | -0.50 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 66.09 | 71.65 | -5.56 | [-6.06, -4.11] |
| de | opus100,ud | 87.74 | 93.11 | -5.37 | [-6.12, -4.62] |
| el | opus100,ud | 94.64 | 97.31 | -2.66 | [-3.65, -1.75] |
| en | opus100,ud | 92.76 | 95.69 | -2.93 | [-3.70, -2.18] |
| es | opus100,ud | 92.69 | 96.46 | -3.76 | [-4.40, -3.15] |
| fa | opus100,ud | 78.81 | 80.07 | -1.26 | [-1.93, -0.58] |
| fi | opus100,ud | 92.58 | 96.24 | -3.65 | [-4.50, -2.88] |
| fr | ud | 97.21 | 99.44 | -2.23 | [-2.83, -1.65] |
| he | opus100,ud | 91.06 | 93.05 | -1.99 | [-3.07, -0.98] |
| hi | ersatz,opus100,ud | 81.38 | 87.52 | -6.14 | [-6.73, -5.55] |
| it | opus100,ud | 92.05 | 94.97 | -2.92 | [-4.00, -1.61] |
| ja | ersatz,opus100,ud | 81.12 | 87.48 | -6.36 | [-7.18, -5.53] |
| ko | opus100,ud | 87.58 | 89.59 | -2.01 | [-2.68, -1.37] |
| pl | ersatz,opus100,ud | 90.63 | 96.16 | -5.53 | [-6.03, -5.05] |
| ru | ud | 58.60 | 70.18 | -11.58 | [-14.78, -8.40] |
| ta | ersatz,opus100,ud | 79.94 | 88.72 | -8.77 | [-10.26, -7.49] |
| th | opus100 | 67.99 | 73.98 | -5.99 | [-7.39, -4.57] |
| tr | opus100,ud | 93.80 | 96.39 | -2.59 | [-3.20, -1.99] |
| vi | opus100,ud | 90.03 | 95.93 | -5.90 | [-6.76, -5.05] |
| zh | opus100,ud | 84.16 | 87.21 | -3.05 | [-4.07, -1.96] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/byte-4x-hash-t3l-d35) | 52.92 |
| macro F1 B (fastsat:sat-3l-sm:s256:fp32) | 64.59 |
| difference A-B (points) | -11.67 |
| percentile 95% CI (points) | [-12.09, -11.21] |
| margin (points) | -1.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 38.65 | 51.81 | -13.16 | [-14.67, -10.32] |
| de | opus100,ud | 54.58 | 69.41 | -14.83 | [-16.59, -13.04] |
| el | opus100,ud | 52.40 | 65.27 | -12.87 | [-15.07, -10.60] |
| en | opus100,ud | 53.73 | 68.66 | -14.93 | [-16.46, -13.32] |
| es | opus100,ud | 44.22 | 61.43 | -17.21 | [-18.78, -15.69] |
| fa | opus100,ud | 63.97 | 71.72 | -7.75 | [-8.92, -6.58] |
| fi | opus100,ud | 48.55 | 65.55 | -17.01 | [-18.57, -15.42] |
| fr | ud | 54.03 | 67.79 | -13.77 | [-15.85, -11.67] |
| he | opus100,ud | 46.39 | 62.38 | -16.00 | [-18.37, -13.64] |
| hi | ersatz,opus100,ud | 72.79 | 77.56 | -4.78 | [-5.46, -4.10] |
| it | opus100,ud | 41.93 | 58.22 | -16.29 | [-18.63, -14.03] |
| ja | ersatz,opus100,ud | 59.89 | 75.56 | -15.67 | [-17.16, -14.19] |
| ko | opus100,ud | 83.27 | 86.25 | -2.97 | [-3.73, -2.22] |
| pl | ersatz,opus100,ud | 42.38 | 61.01 | -18.63 | [-19.75, -17.50] |
| ru | ud | 38.75 | 52.07 | -13.32 | [-16.34, -10.17] |
| ta | ersatz,opus100,ud | 70.48 | 78.78 | -8.30 | [-10.65, -5.70] |
| th | opus100 | 63.34 | 48.26 | +15.08 | [+12.65, +17.58] |
| tr | opus100,ud | 58.15 | 64.60 | -6.45 | [-7.92, -5.02] |
| vi | opus100,ud | 38.20 | 50.81 | -12.61 | [-14.36, -10.86] |
| zh | opus100,ud | 32.74 | 54.67 | -21.93 | [-24.95, -18.86] |
