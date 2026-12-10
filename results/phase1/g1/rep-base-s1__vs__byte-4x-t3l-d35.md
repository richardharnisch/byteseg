# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/rep-base-s1/export vs bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/byte-4x-t3l-d35

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 3.4s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/rep-base-s1/export) | 80.24 |
| macro F1 B (bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/byte-4x-t3l-d35) | 81.08 |
| difference A-B (points) | -0.84 |
| percentile 95% CI (points) | [-1.05, -0.62] |
| margin (points) | -0.50 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 60.01 | 57.78 | +2.23 | [+1.27, +2.89] |
| de | opus100,ud | 78.95 | 81.09 | -2.14 | [-2.97, -1.32] |
| el | opus100,ud | 88.53 | 87.69 | +0.84 | [-0.32, +2.01] |
| en | opus100,ud | 90.18 | 91.04 | -0.86 | [-1.71, -0.14] |
| es | opus100,ud | 86.46 | 88.98 | -2.52 | [-3.19, -1.84] |
| fa | opus100,ud | 73.12 | 72.60 | +0.52 | [-0.15, +1.19] |
| fi | opus100,ud | 88.92 | 89.68 | -0.77 | [-1.51, -0.06] |
| fr | ud | 92.36 | 94.44 | -2.08 | [-2.83, -1.35] |
| he | opus100,ud | 87.68 | 88.04 | -0.36 | [-1.31, +0.48] |
| hi | ersatz,opus100,ud | 75.76 | 76.13 | -0.37 | [-0.95, +0.20] |
| it | opus100,ud | 87.09 | 89.07 | -1.98 | [-2.78, -1.20] |
| ja | ersatz,opus100,ud | 74.37 | 75.87 | -1.50 | [-2.19, -0.83] |
| ko | opus100,ud | 84.22 | 84.01 | +0.20 | [-0.35, +0.78] |
| pl | ersatz,opus100,ud | 82.19 | 84.62 | -2.43 | [-2.89, -1.97] |
| ru | ud | 53.28 | 56.04 | -2.76 | [-4.83, -0.71] |
| ta | ersatz,opus100,ud | 73.43 | 72.44 | +0.99 | [-1.01, +3.14] |
| th | opus100 | 66.14 | 66.65 | -0.51 | [-1.56, +0.50] |
| tr | opus100,ud | 93.54 | 93.66 | -0.13 | [-0.58, +0.36] |
| vi | opus100,ud | 85.25 | 88.09 | -2.85 | [-3.60, -2.10] |
| zh | opus100,ud | 83.41 | 83.66 | -0.25 | [-0.90, +0.42] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/rep-base-s1/export) | 36.67 |
| macro F1 B (bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/byte-4x-t3l-d35) | 36.58 |
| difference A-B (points) | +0.08 |
| percentile 95% CI (points) | [-0.29, +0.42] |
| margin (points) | -1.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 20.48 | 22.99 | -2.50 | [-4.81, -1.40] |
| de | opus100,ud | 35.06 | 34.04 | +1.02 | [-0.49, +2.56] |
| el | opus100,ud | 30.94 | 31.10 | -0.15 | [-1.91, +1.64] |
| en | opus100,ud | 27.98 | 27.20 | +0.78 | [-0.81, +2.37] |
| es | opus100,ud | 25.58 | 24.39 | +1.19 | [-0.19, +2.58] |
| fa | opus100,ud | 50.73 | 51.20 | -0.47 | [-1.36, +0.42] |
| fi | opus100,ud | 24.01 | 24.79 | -0.77 | [-2.17, +0.62] |
| fr | ud | 31.79 | 32.18 | -0.39 | [-2.32, +1.60] |
| he | opus100,ud | 26.79 | 25.44 | +1.35 | [-0.67, +3.48] |
| hi | ersatz,opus100,ud | 63.34 | 64.13 | -0.79 | [-1.41, -0.16] |
| it | opus100,ud | 26.87 | 24.14 | +2.73 | [+1.09, +4.37] |
| ja | ersatz,opus100,ud | 46.54 | 47.09 | -0.55 | [-1.56, +0.48] |
| ko | opus100,ud | 75.52 | 74.87 | +0.65 | [-0.21, +1.54] |
| pl | ersatz,opus100,ud | 19.05 | 19.61 | -0.56 | [-1.57, +0.44] |
| ru | ud | 28.74 | 27.90 | +0.83 | [-1.32, +2.99] |
| ta | ersatz,opus100,ud | 57.67 | 57.00 | +0.67 | [-1.52, +2.75] |
| th | opus100 | 61.03 | 60.55 | +0.47 | [-0.53, +1.49] |
| tr | opus100,ud | 47.69 | 46.89 | +0.80 | [-0.40, +2.04] |
| vi | opus100,ud | 16.58 | 18.14 | -1.56 | [-2.93, -0.18] |
| zh | opus100,ud | 16.92 | 17.99 | -1.07 | [-3.36, +1.30] |
