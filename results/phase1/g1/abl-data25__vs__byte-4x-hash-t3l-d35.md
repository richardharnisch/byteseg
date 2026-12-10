# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/abl-data25/export vs bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/byte-4x-hash-t3l-d35

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 3.3s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/abl-data25/export) | 83.85 |
| macro F1 B (bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/byte-4x-hash-t3l-d35) | 85.04 |
| difference A-B (points) | -1.19 |
| percentile 95% CI (points) | [-1.42, -0.99] |
| margin (points) | -0.50 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 65.00 | 66.09 | -1.09 | [-2.60, -0.36] |
| de | opus100,ud | 86.51 | 87.74 | -1.23 | [-2.05, -0.40] |
| el | opus100,ud | 94.93 | 94.64 | +0.29 | [-0.54, +1.05] |
| en | opus100,ud | 92.56 | 92.76 | -0.21 | [-0.79, +0.38] |
| es | opus100,ud | 92.14 | 92.69 | -0.55 | [-1.07, -0.02] |
| fa | opus100,ud | 78.01 | 78.81 | -0.80 | [-1.46, -0.12] |
| fi | opus100,ud | 92.58 | 92.58 | -0.01 | [-0.57, +0.56] |
| fr | ud | 95.32 | 97.21 | -1.88 | [-2.61, -1.16] |
| he | opus100,ud | 89.74 | 91.06 | -1.33 | [-2.37, -0.38] |
| hi | ersatz,opus100,ud | 79.67 | 81.38 | -1.71 | [-2.28, -1.11] |
| it | opus100,ud | 89.63 | 92.05 | -2.42 | [-3.64, -1.30] |
| ja | ersatz,opus100,ud | 77.70 | 81.12 | -3.42 | [-4.19, -2.65] |
| ko | opus100,ud | 84.17 | 87.58 | -3.41 | [-4.12, -2.70] |
| pl | ersatz,opus100,ud | 89.79 | 90.63 | -0.85 | [-1.28, -0.42] |
| ru | ud | 60.43 | 58.60 | +1.83 | [-0.42, +3.95] |
| ta | ersatz,opus100,ud | 77.32 | 79.94 | -2.62 | [-4.00, -1.30] |
| th | opus100 | 67.73 | 67.99 | -0.26 | [-1.51, +0.97] |
| tr | opus100,ud | 94.04 | 93.80 | +0.24 | [-0.21, +0.71] |
| vi | opus100,ud | 87.30 | 90.03 | -2.73 | [-3.57, -1.91] |
| zh | opus100,ud | 82.50 | 84.16 | -1.66 | [-2.58, -0.74] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/abl-data25/export) | 20.03 |
| macro F1 B (bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/byte-4x-hash-t3l-d35) | 52.92 |
| difference A-B (points) | -32.89 |
| percentile 95% CI (points) | [-33.59, -32.42] |
| margin (points) | -1.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 12.28 | 38.65 | -26.37 | [-33.50, -24.65] |
| de | opus100,ud | 7.77 | 54.58 | -46.81 | [-49.01, -44.60] |
| el | opus100,ud | 6.55 | 52.40 | -45.85 | [-48.67, -43.05] |
| en | opus100,ud | 4.15 | 53.73 | -49.58 | [-51.53, -47.66] |
| es | opus100,ud | 3.42 | 44.22 | -40.80 | [-42.47, -39.19] |
| fa | opus100,ud | 35.76 | 63.97 | -28.21 | [-30.15, -26.28] |
| fi | opus100,ud | 4.33 | 48.55 | -44.21 | [-46.09, -42.31] |
| fr | ud | 3.71 | 54.03 | -50.32 | [-52.70, -47.98] |
| he | opus100,ud | 20.94 | 46.39 | -25.45 | [-28.43, -22.61] |
| hi | ersatz,opus100,ud | 48.06 | 72.79 | -24.73 | [-25.94, -23.58] |
| it | opus100,ud | 5.78 | 41.93 | -36.15 | [-39.04, -33.28] |
| ja | ersatz,opus100,ud | 33.32 | 59.89 | -26.57 | [-28.45, -24.73] |
| ko | opus100,ud | 71.86 | 83.27 | -11.41 | [-12.45, -10.41] |
| pl | ersatz,opus100,ud | 7.17 | 42.38 | -35.21 | [-36.57, -33.88] |
| ru | ud | 19.87 | 38.75 | -18.88 | [-22.74, -15.37] |
| ta | ersatz,opus100,ud | 52.05 | 70.48 | -18.43 | [-22.61, -14.61] |
| th | opus100 | 24.97 | 63.34 | -38.37 | [-39.95, -36.76] |
| tr | opus100,ud | 21.52 | 58.15 | -36.63 | [-39.45, -33.81] |
| vi | opus100,ud | 6.42 | 38.20 | -31.78 | [-33.84, -29.74] |
| zh | opus100,ud | 10.68 | 32.74 | -22.06 | [-24.72, -19.28] |
