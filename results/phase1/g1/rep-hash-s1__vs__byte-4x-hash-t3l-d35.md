# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/rep-hash-s1/export vs bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/byte-4x-hash-t3l-d35

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 9.2s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/rep-hash-s1/export) | 84.77 |
| macro F1 B (bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/byte-4x-hash-t3l-d35) | 85.04 |
| difference A-B (points) | -0.27 |
| percentile 95% CI (points) | [-0.44, -0.09] |
| margin (points) | -0.50 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 65.99 | 66.09 | -0.10 | [-0.61, +0.50] |
| de | opus100,ud | 87.49 | 87.74 | -0.25 | [-0.94, +0.41] |
| el | opus100,ud | 93.77 | 94.64 | -0.87 | [-1.51, -0.24] |
| en | opus100,ud | 92.81 | 92.76 | +0.05 | [-0.40, +0.49] |
| es | opus100,ud | 92.21 | 92.69 | -0.49 | [-0.94, -0.02] |
| fa | opus100,ud | 78.92 | 78.81 | +0.11 | [-0.46, +0.70] |
| fi | opus100,ud | 92.29 | 92.58 | -0.30 | [-0.83, +0.23] |
| fr | ud | 96.54 | 97.21 | -0.67 | [-1.30, -0.03] |
| he | opus100,ud | 90.08 | 91.06 | -0.98 | [-2.11, +0.15] |
| hi | ersatz,opus100,ud | 81.70 | 81.38 | +0.32 | [-0.05, +0.69] |
| it | opus100,ud | 91.04 | 92.05 | -1.01 | [-1.56, -0.46] |
| ja | ersatz,opus100,ud | 81.70 | 81.12 | +0.58 | [+0.03, +1.16] |
| ko | opus100,ud | 87.34 | 87.58 | -0.23 | [-0.74, +0.27] |
| pl | ersatz,opus100,ud | 90.82 | 90.63 | +0.19 | [-0.21, +0.60] |
| ru | ud | 60.44 | 58.60 | +1.84 | [-0.11, +3.75] |
| ta | ersatz,opus100,ud | 78.85 | 79.94 | -1.10 | [-2.05, -0.24] |
| th | opus100 | 66.38 | 67.99 | -1.61 | [-2.83, -0.45] |
| tr | opus100,ud | 93.96 | 93.80 | +0.16 | [-0.26, +0.59] |
| vi | opus100,ud | 88.92 | 90.03 | -1.11 | [-1.87, -0.37] |
| zh | opus100,ud | 84.24 | 84.16 | +0.08 | [-0.67, +0.84] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/rep-hash-s1/export) | 51.79 |
| macro F1 B (bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/byte-4x-hash-t3l-d35) | 52.92 |
| difference A-B (points) | -1.13 |
| percentile 95% CI (points) | [-1.47, -0.81] |
| margin (points) | -1.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 38.71 | 38.65 | +0.06 | [-1.57, +1.07] |
| de | opus100,ud | 53.28 | 54.58 | -1.29 | [-2.69, +0.07] |
| el | opus100,ud | 49.41 | 52.40 | -2.99 | [-4.82, -1.13] |
| en | opus100,ud | 52.17 | 53.73 | -1.56 | [-2.94, -0.20] |
| es | opus100,ud | 42.44 | 44.22 | -1.78 | [-3.16, -0.42] |
| fa | opus100,ud | 64.07 | 63.97 | +0.10 | [-0.83, +1.01] |
| fi | opus100,ud | 45.92 | 48.55 | -2.63 | [-4.09, -1.22] |
| fr | ud | 51.08 | 54.03 | -2.95 | [-5.00, -0.94] |
| he | opus100,ud | 44.54 | 46.39 | -1.85 | [-3.61, -0.08] |
| hi | ersatz,opus100,ud | 72.57 | 72.79 | -0.22 | [-0.68, +0.25] |
| it | opus100,ud | 41.02 | 41.93 | -0.91 | [-2.67, +0.83] |
| ja | ersatz,opus100,ud | 59.96 | 59.89 | +0.07 | [-0.97, +1.11] |
| ko | opus100,ud | 83.07 | 83.27 | -0.21 | [-0.81, +0.38] |
| pl | ersatz,opus100,ud | 40.31 | 42.38 | -2.07 | [-3.08, -1.07] |
| ru | ud | 38.44 | 38.75 | -0.31 | [-2.48, +1.92] |
| ta | ersatz,opus100,ud | 69.35 | 70.48 | -1.13 | [-2.19, -0.03] |
| th | opus100 | 61.89 | 63.34 | -1.44 | [-2.69, -0.25] |
| tr | opus100,ud | 57.55 | 58.15 | -0.60 | [-1.71, +0.54] |
| vi | opus100,ud | 38.17 | 38.20 | -0.03 | [-1.47, +1.41] |
| zh | opus100,ud | 31.91 | 32.74 | -0.83 | [-2.91, +1.23] |
