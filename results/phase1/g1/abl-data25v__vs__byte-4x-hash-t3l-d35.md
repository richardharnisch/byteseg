# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/abl-data25v/export vs bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/byte-4x-hash-t3l-d35

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 3.5s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/abl-data25v/export) | 83.37 |
| macro F1 B (bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/byte-4x-hash-t3l-d35) | 85.04 |
| difference A-B (points) | -1.68 |
| percentile 95% CI (points) | [-1.88, -1.50] |
| margin (points) | -0.50 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 62.92 | 66.09 | -3.17 | [-4.52, -2.56] |
| de | opus100,ud | 86.17 | 87.74 | -1.58 | [-2.35, -0.82] |
| el | opus100,ud | 92.97 | 94.64 | -1.67 | [-2.43, -0.94] |
| en | opus100,ud | 92.02 | 92.76 | -0.75 | [-1.21, -0.31] |
| es | opus100,ud | 90.61 | 92.69 | -2.09 | [-2.63, -1.54] |
| fa | opus100,ud | 77.41 | 78.81 | -1.40 | [-2.05, -0.76] |
| fi | opus100,ud | 91.15 | 92.58 | -1.43 | [-2.03, -0.85] |
| fr | ud | 95.07 | 97.21 | -2.13 | [-2.98, -1.30] |
| he | opus100,ud | 89.87 | 91.06 | -1.19 | [-2.23, -0.21] |
| hi | ersatz,opus100,ud | 80.25 | 81.38 | -1.13 | [-1.59, -0.66] |
| it | opus100,ud | 90.74 | 92.05 | -1.31 | [-2.07, -0.60] |
| ja | ersatz,opus100,ud | 77.72 | 81.12 | -3.40 | [-4.12, -2.70] |
| ko | opus100,ud | 85.78 | 87.58 | -1.80 | [-2.36, -1.26] |
| pl | ersatz,opus100,ud | 88.97 | 90.63 | -1.67 | [-2.09, -1.23] |
| ru | ud | 58.62 | 58.60 | +0.02 | [-2.13, +2.19] |
| ta | ersatz,opus100,ud | 78.04 | 79.94 | -1.90 | [-2.80, -1.00] |
| th | opus100 | 65.46 | 67.99 | -2.53 | [-3.70, -1.36] |
| tr | opus100,ud | 92.52 | 93.80 | -1.28 | [-1.80, -0.77] |
| vi | opus100,ud | 88.68 | 90.03 | -1.35 | [-2.07, -0.61] |
| zh | opus100,ud | 82.38 | 84.16 | -1.79 | [-2.60, -0.95] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/abl-data25v/export) | 47.05 |
| macro F1 B (bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/byte-4x-hash-t3l-d35) | 52.92 |
| difference A-B (points) | -5.87 |
| percentile 95% CI (points) | [-6.28, -5.52] |
| margin (points) | -1.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 32.95 | 38.65 | -5.70 | [-7.98, -4.61] |
| de | opus100,ud | 48.28 | 54.58 | -6.30 | [-7.97, -4.59] |
| el | opus100,ud | 43.81 | 52.40 | -8.59 | [-10.63, -6.49] |
| en | opus100,ud | 46.22 | 53.73 | -7.51 | [-9.18, -5.90] |
| es | opus100,ud | 36.16 | 44.22 | -8.06 | [-9.41, -6.66] |
| fa | opus100,ud | 60.73 | 63.97 | -3.24 | [-4.25, -2.24] |
| fi | opus100,ud | 43.64 | 48.55 | -4.91 | [-6.46, -3.40] |
| fr | ud | 44.38 | 54.03 | -9.64 | [-11.79, -7.52] |
| he | opus100,ud | 37.78 | 46.39 | -8.61 | [-10.75, -6.45] |
| hi | ersatz,opus100,ud | 70.24 | 72.79 | -2.54 | [-3.12, -1.96] |
| it | opus100,ud | 33.45 | 41.93 | -8.47 | [-10.88, -6.11] |
| ja | ersatz,opus100,ud | 54.24 | 59.89 | -5.65 | [-6.93, -4.40] |
| ko | opus100,ud | 79.49 | 83.27 | -3.78 | [-4.63, -2.96] |
| pl | ersatz,opus100,ud | 34.69 | 42.38 | -7.69 | [-8.78, -6.61] |
| ru | ud | 34.48 | 38.75 | -4.27 | [-6.91, -1.72] |
| ta | ersatz,opus100,ud | 66.88 | 70.48 | -3.60 | [-4.90, -2.14] |
| th | opus100 | 61.64 | 63.34 | -1.70 | [-3.07, -0.32] |
| tr | opus100,ud | 55.08 | 58.15 | -3.07 | [-4.31, -1.85] |
| vi | opus100,ud | 30.66 | 38.20 | -7.53 | [-9.23, -5.93] |
| zh | opus100,ud | 26.24 | 32.74 | -6.50 | [-8.76, -4.23] |
