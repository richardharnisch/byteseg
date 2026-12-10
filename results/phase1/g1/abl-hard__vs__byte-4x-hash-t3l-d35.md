# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/abl-hard/export vs bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/byte-4x-hash-t3l-d35

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 2.5s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/abl-hard/export) | 85.00 |
| macro F1 B (bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/byte-4x-hash-t3l-d35) | 85.04 |
| difference A-B (points) | -0.04 |
| percentile 95% CI (points) | [-0.12, +0.03] |
| margin (points) | -0.50 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 66.22 | 66.09 | +0.13 | [-0.15, +0.45] |
| de | opus100,ud | 87.55 | 87.74 | -0.19 | [-0.48, +0.10] |
| el | opus100,ud | 94.65 | 94.64 | +0.01 | [-0.34, +0.37] |
| en | opus100,ud | 92.88 | 92.76 | +0.12 | [-0.11, +0.35] |
| es | opus100,ud | 92.88 | 92.69 | +0.18 | [-0.03, +0.40] |
| fa | opus100,ud | 79.13 | 78.81 | +0.32 | [+0.02, +0.62] |
| fi | opus100,ud | 92.69 | 92.58 | +0.10 | [-0.13, +0.34] |
| fr | ud | 97.06 | 97.21 | -0.14 | [-0.46, +0.14] |
| he | opus100,ud | 90.69 | 91.06 | -0.37 | [-0.96, +0.09] |
| hi | ersatz,opus100,ud | 81.55 | 81.38 | +0.17 | [-0.02, +0.37] |
| it | opus100,ud | 91.85 | 92.05 | -0.20 | [-0.52, +0.08] |
| ja | ersatz,opus100,ud | 80.51 | 81.12 | -0.61 | [-0.88, -0.34] |
| ko | opus100,ud | 87.58 | 87.58 | -0.00 | [-0.22, +0.21] |
| pl | ersatz,opus100,ud | 90.64 | 90.63 | +0.01 | [-0.15, +0.17] |
| ru | ud | 57.93 | 58.60 | -0.67 | [-1.32, -0.02] |
| ta | ersatz,opus100,ud | 80.00 | 79.94 | +0.05 | [-0.19, +0.30] |
| th | opus100 | 67.89 | 67.99 | -0.10 | [-0.88, +0.67] |
| tr | opus100,ud | 93.90 | 93.80 | +0.09 | [-0.12, +0.30] |
| vi | opus100,ud | 90.35 | 90.03 | +0.32 | [+0.03, +0.63] |
| zh | opus100,ud | 84.04 | 84.16 | -0.12 | [-0.41, +0.17] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/abl-hard/export) | 53.03 |
| macro F1 B (bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/byte-4x-hash-t3l-d35) | 52.92 |
| difference A-B (points) | +0.11 |
| percentile 95% CI (points) | [-0.02, +0.26] |
| margin (points) | -1.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 40.37 | 38.65 | +1.72 | [+1.21, +2.64] |
| de | opus100,ud | 54.48 | 54.58 | -0.10 | [-0.64, +0.42] |
| el | opus100,ud | 51.80 | 52.40 | -0.60 | [-1.28, +0.02] |
| en | opus100,ud | 54.17 | 53.73 | +0.44 | [-0.17, +1.04] |
| es | opus100,ud | 43.90 | 44.22 | -0.32 | [-0.82, +0.18] |
| fa | opus100,ud | 64.21 | 63.97 | +0.24 | [-0.24, +0.73] |
| fi | opus100,ud | 48.40 | 48.55 | -0.15 | [-0.71, +0.40] |
| fr | ud | 54.21 | 54.03 | +0.19 | [-0.54, +0.85] |
| he | opus100,ud | 46.43 | 46.39 | +0.04 | [-0.60, +0.68] |
| hi | ersatz,opus100,ud | 72.94 | 72.79 | +0.15 | [-0.10, +0.40] |
| it | opus100,ud | 42.55 | 41.93 | +0.62 | [-0.06, +1.31] |
| ja | ersatz,opus100,ud | 59.51 | 59.89 | -0.38 | [-0.86, +0.09] |
| ko | opus100,ud | 83.07 | 83.27 | -0.20 | [-0.46, +0.04] |
| pl | ersatz,opus100,ud | 41.99 | 42.38 | -0.39 | [-0.78, +0.01] |
| ru | ud | 38.68 | 38.75 | -0.07 | [-1.06, +0.90] |
| ta | ersatz,opus100,ud | 70.58 | 70.48 | +0.10 | [-0.16, +0.36] |
| th | opus100 | 64.70 | 63.34 | +1.36 | [+0.50, +2.24] |
| tr | opus100,ud | 58.69 | 58.15 | +0.54 | [+0.11, +1.00] |
| vi | opus100,ud | 37.83 | 38.20 | -0.37 | [-0.93, +0.15] |
| zh | opus100,ud | 32.12 | 32.74 | -0.62 | [-1.41, +0.17] |
