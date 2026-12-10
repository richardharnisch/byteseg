# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/rep-hash-s2/export vs bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/byte-4x-hash-t3l-d35

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 4.3s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/rep-hash-s2/export) | 84.97 |
| macro F1 B (bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/byte-4x-hash-t3l-d35) | 85.04 |
| difference A-B (points) | -0.07 |
| percentile 95% CI (points) | [-0.24, +0.09] |
| margin (points) | -0.50 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 65.60 | 66.09 | -0.49 | [-1.12, -0.01] |
| de | opus100,ud | 87.56 | 87.74 | -0.19 | [-0.80, +0.43] |
| el | opus100,ud | 94.20 | 94.64 | -0.44 | [-1.10, +0.26] |
| en | opus100,ud | 93.19 | 92.76 | +0.43 | [-0.09, +0.95] |
| es | opus100,ud | 92.37 | 92.69 | -0.33 | [-0.76, +0.10] |
| fa | opus100,ud | 78.56 | 78.81 | -0.25 | [-0.80, +0.33] |
| fi | opus100,ud | 93.02 | 92.58 | +0.43 | [-0.01, +0.87] |
| fr | ud | 96.63 | 97.21 | -0.57 | [-1.18, +0.03] |
| he | opus100,ud | 90.75 | 91.06 | -0.32 | [-1.04, +0.40] |
| hi | ersatz,opus100,ud | 81.54 | 81.38 | +0.17 | [-0.22, +0.57] |
| it | opus100,ud | 91.32 | 92.05 | -0.73 | [-1.30, -0.17] |
| ja | ersatz,opus100,ud | 81.50 | 81.12 | +0.38 | [-0.19, +0.97] |
| ko | opus100,ud | 87.64 | 87.58 | +0.06 | [-0.42, +0.54] |
| pl | ersatz,opus100,ud | 91.40 | 90.63 | +0.77 | [+0.40, +1.14] |
| ru | ud | 58.99 | 58.60 | +0.39 | [-1.73, +2.40] |
| ta | ersatz,opus100,ud | 79.93 | 79.94 | -0.01 | [-0.47, +0.47] |
| th | opus100 | 68.02 | 67.99 | +0.03 | [-1.04, +1.08] |
| tr | opus100,ud | 94.20 | 93.80 | +0.39 | [-0.07, +0.89] |
| vi | opus100,ud | 88.44 | 90.03 | -1.59 | [-2.30, -0.87] |
| zh | opus100,ud | 84.56 | 84.16 | +0.40 | [-0.33, +1.16] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/rep-hash-s2/export) | 52.76 |
| macro F1 B (bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/byte-4x-hash-t3l-d35) | 52.92 |
| difference A-B (points) | -0.16 |
| percentile 95% CI (points) | [-0.48, +0.17] |
| margin (points) | -1.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 39.58 | 38.65 | +0.93 | [-0.16, +1.94] |
| de | opus100,ud | 54.01 | 54.58 | -0.56 | [-2.05, +0.91] |
| el | opus100,ud | 51.28 | 52.40 | -1.11 | [-2.66, +0.39] |
| en | opus100,ud | 54.01 | 53.73 | +0.28 | [-1.02, +1.60] |
| es | opus100,ud | 43.48 | 44.22 | -0.74 | [-2.02, +0.55] |
| fa | opus100,ud | 64.57 | 63.97 | +0.61 | [-0.32, +1.56] |
| fi | opus100,ud | 49.06 | 48.55 | +0.52 | [-0.90, +1.92] |
| fr | ud | 51.51 | 54.03 | -2.52 | [-4.40, -0.61] |
| he | opus100,ud | 45.71 | 46.39 | -0.68 | [-2.76, +1.34] |
| hi | ersatz,opus100,ud | 72.76 | 72.79 | -0.02 | [-0.52, +0.47] |
| it | opus100,ud | 40.55 | 41.93 | -1.38 | [-2.85, +0.14] |
| ja | ersatz,opus100,ud | 60.27 | 59.89 | +0.38 | [-0.67, +1.43] |
| ko | opus100,ud | 83.04 | 83.27 | -0.23 | [-0.85, +0.38] |
| pl | ersatz,opus100,ud | 42.71 | 42.38 | +0.33 | [-0.64, +1.31] |
| ru | ud | 40.74 | 38.75 | +1.99 | [-0.46, +4.40] |
| ta | ersatz,opus100,ud | 70.17 | 70.48 | -0.32 | [-1.64, +0.90] |
| th | opus100 | 63.06 | 63.34 | -0.27 | [-1.52, +0.97] |
| tr | opus100,ud | 58.94 | 58.15 | +0.79 | [-0.32, +1.90] |
| vi | opus100,ud | 37.83 | 38.20 | -0.37 | [-1.77, +1.05] |
| zh | opus100,ud | 32.00 | 32.74 | -0.74 | [-2.68, +1.24] |
