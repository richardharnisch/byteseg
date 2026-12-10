# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/rep-base-s2/export vs bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/byte-4x-t3l-d35

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 3.0s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/rep-base-s2/export) | 81.26 |
| macro F1 B (bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/byte-4x-t3l-d35) | 81.08 |
| difference A-B (points) | +0.18 |
| percentile 95% CI (points) | [-0.05, +0.39] |
| margin (points) | -0.50 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 61.17 | 57.78 | +3.38 | [+2.63, +4.02] |
| de | opus100,ud | 81.60 | 81.09 | +0.51 | [-0.21, +1.21] |
| el | opus100,ud | 88.51 | 87.69 | +0.82 | [-0.47, +2.06] |
| en | opus100,ud | 91.10 | 91.04 | +0.05 | [-0.54, +0.63] |
| es | opus100,ud | 87.97 | 88.98 | -1.01 | [-1.63, -0.40] |
| fa | opus100,ud | 74.29 | 72.60 | +1.69 | [+1.00, +2.38] |
| fi | opus100,ud | 90.38 | 89.68 | +0.70 | [+0.06, +1.37] |
| fr | ud | 94.93 | 94.44 | +0.49 | [-0.26, +1.23] |
| he | opus100,ud | 88.25 | 88.04 | +0.21 | [-0.56, +0.93] |
| hi | ersatz,opus100,ud | 77.01 | 76.13 | +0.88 | [+0.35, +1.42] |
| it | opus100,ud | 89.12 | 89.07 | +0.06 | [-0.79, +0.82] |
| ja | ersatz,opus100,ud | 75.82 | 75.87 | -0.06 | [-0.65, +0.53] |
| ko | opus100,ud | 84.11 | 84.01 | +0.10 | [-0.44, +0.65] |
| pl | ersatz,opus100,ud | 86.30 | 84.62 | +1.68 | [+1.25, +2.08] |
| ru | ud | 53.15 | 56.04 | -2.88 | [-5.60, -0.41] |
| ta | ersatz,opus100,ud | 74.55 | 72.44 | +2.10 | [+0.50, +4.02] |
| th | opus100 | 64.96 | 66.65 | -1.69 | [-2.80, -0.60] |
| tr | opus100,ud | 93.95 | 93.66 | +0.29 | [-0.15, +0.76] |
| vi | opus100,ud | 85.06 | 88.09 | -3.04 | [-3.76, -2.30] |
| zh | opus100,ud | 82.93 | 83.66 | -0.72 | [-1.42, -0.01] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/rep-base-s2/export) | 36.04 |
| macro F1 B (bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/byte-4x-t3l-d35) | 36.58 |
| difference A-B (points) | -0.54 |
| percentile 95% CI (points) | [-0.95, -0.20] |
| margin (points) | -1.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 24.26 | 22.99 | +1.27 | [-1.63, +2.40] |
| de | opus100,ud | 30.74 | 34.04 | -3.31 | [-4.91, -1.70] |
| el | opus100,ud | 29.71 | 31.10 | -1.39 | [-3.35, +0.61] |
| en | opus100,ud | 25.01 | 27.20 | -2.19 | [-3.96, -0.44] |
| es | opus100,ud | 23.26 | 24.39 | -1.13 | [-2.56, +0.33] |
| fa | opus100,ud | 50.62 | 51.20 | -0.58 | [-1.56, +0.38] |
| fi | opus100,ud | 23.91 | 24.79 | -0.87 | [-2.35, +0.57] |
| fr | ud | 32.38 | 32.18 | +0.20 | [-1.72, +2.16] |
| he | opus100,ud | 24.77 | 25.44 | -0.67 | [-3.15, +1.86] |
| hi | ersatz,opus100,ud | 65.00 | 64.13 | +0.87 | [+0.25, +1.51] |
| it | opus100,ud | 25.77 | 24.14 | +1.63 | [+0.00, +3.30] |
| ja | ersatz,opus100,ud | 44.63 | 47.09 | -2.47 | [-3.62, -1.33] |
| ko | opus100,ud | 75.84 | 74.87 | +0.97 | [+0.14, +1.81] |
| pl | ersatz,opus100,ud | 18.31 | 19.61 | -1.30 | [-2.30, -0.32] |
| ru | ud | 24.90 | 27.90 | -3.00 | [-5.61, -0.40] |
| ta | ersatz,opus100,ud | 60.25 | 57.00 | +3.25 | [+1.44, +5.54] |
| th | opus100 | 60.05 | 60.55 | -0.50 | [-1.56, +0.57] |
| tr | opus100,ud | 47.79 | 46.89 | +0.90 | [-0.20, +2.00] |
| vi | opus100,ud | 17.20 | 18.14 | -0.93 | [-2.33, +0.44] |
| zh | opus100,ud | 16.40 | 17.99 | -1.59 | [-3.84, +0.63] |
