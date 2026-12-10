# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/abl-data50v/export vs bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/byte-4x-hash-t3l-d35

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 2.5s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/abl-data50v/export) | 84.53 |
| macro F1 B (bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/byte-4x-hash-t3l-d35) | 85.04 |
| difference A-B (points) | -0.52 |
| percentile 95% CI (points) | [-0.69, -0.36] |
| margin (points) | -0.50 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 65.42 | 66.09 | -0.66 | [-1.53, -0.08] |
| de | opus100,ud | 86.74 | 87.74 | -1.01 | [-1.63, -0.38] |
| el | opus100,ud | 94.23 | 94.64 | -0.41 | [-0.97, +0.14] |
| en | opus100,ud | 92.17 | 92.76 | -0.59 | [-1.06, -0.13] |
| es | opus100,ud | 91.90 | 92.69 | -0.80 | [-1.27, -0.33] |
| fa | opus100,ud | 78.44 | 78.81 | -0.37 | [-0.90, +0.19] |
| fi | opus100,ud | 92.25 | 92.58 | -0.33 | [-0.84, +0.16] |
| fr | ud | 96.53 | 97.21 | -0.67 | [-1.39, +0.04] |
| he | opus100,ud | 90.95 | 91.06 | -0.12 | [-0.94, +0.64] |
| hi | ersatz,opus100,ud | 81.61 | 81.38 | +0.24 | [-0.17, +0.64] |
| it | opus100,ud | 91.13 | 92.05 | -0.92 | [-1.62, -0.27] |
| ja | ersatz,opus100,ud | 79.87 | 81.12 | -1.25 | [-1.80, -0.69] |
| ko | opus100,ud | 86.63 | 87.58 | -0.95 | [-1.47, -0.42] |
| pl | ersatz,opus100,ud | 90.53 | 90.63 | -0.11 | [-0.50, +0.28] |
| ru | ud | 60.27 | 58.60 | +1.67 | [-0.16, +3.48] |
| ta | ersatz,opus100,ud | 79.01 | 79.94 | -0.94 | [-1.69, -0.23] |
| th | opus100 | 65.46 | 67.99 | -2.53 | [-3.72, -1.39] |
| tr | opus100,ud | 93.47 | 93.80 | -0.33 | [-0.76, +0.12] |
| vi | opus100,ud | 90.26 | 90.03 | +0.23 | [-0.41, +0.87] |
| zh | opus100,ud | 83.66 | 84.16 | -0.51 | [-1.27, +0.27] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/abl-data50v/export) | 49.81 |
| macro F1 B (bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/byte-4x-hash-t3l-d35) | 52.92 |
| difference A-B (points) | -3.12 |
| percentile 95% CI (points) | [-3.48, -2.79] |
| margin (points) | -1.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 36.53 | 38.65 | -2.12 | [-3.89, -0.96] |
| de | opus100,ud | 51.81 | 54.58 | -2.76 | [-4.25, -1.29] |
| el | opus100,ud | 46.76 | 52.40 | -5.64 | [-7.67, -3.70] |
| en | opus100,ud | 49.09 | 53.73 | -4.64 | [-6.23, -3.07] |
| es | opus100,ud | 39.41 | 44.22 | -4.82 | [-6.19, -3.46] |
| fa | opus100,ud | 62.31 | 63.97 | -1.65 | [-2.61, -0.67] |
| fi | opus100,ud | 45.16 | 48.55 | -3.39 | [-4.78, -2.01] |
| fr | ud | 50.22 | 54.03 | -3.80 | [-5.82, -1.83] |
| he | opus100,ud | 40.57 | 46.39 | -5.82 | [-7.99, -3.66] |
| hi | ersatz,opus100,ud | 72.25 | 72.79 | -0.54 | [-1.01, -0.07] |
| it | opus100,ud | 39.08 | 41.93 | -2.85 | [-4.69, -1.04] |
| ja | ersatz,opus100,ud | 58.07 | 59.89 | -1.82 | [-2.93, -0.74] |
| ko | opus100,ud | 81.66 | 83.27 | -1.62 | [-2.28, -0.95] |
| pl | ersatz,opus100,ud | 38.05 | 42.38 | -4.33 | [-5.30, -3.37] |
| ru | ud | 37.06 | 38.75 | -1.69 | [-4.00, +0.58] |
| ta | ersatz,opus100,ud | 69.48 | 70.48 | -1.00 | [-2.49, +0.30] |
| th | opus100 | 61.51 | 63.34 | -1.83 | [-3.12, -0.54] |
| tr | opus100,ud | 55.94 | 58.15 | -2.21 | [-3.31, -1.08] |
| vi | opus100,ud | 33.52 | 38.20 | -4.68 | [-6.17, -3.25] |
| zh | opus100,ud | 27.65 | 32.74 | -5.09 | [-7.02, -3.08] |
