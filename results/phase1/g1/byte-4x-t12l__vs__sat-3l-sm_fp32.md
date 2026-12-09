# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-t12l/export vs fastsat:sat-3l-sm:s256:fp32

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 2.8s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-t12l/export) | 82.53 |
| macro F1 B (fastsat:sat-3l-sm:s256:fp32) | 89.56 |
| difference A-B (points) | -7.03 |
| percentile 95% CI (points) | [-7.40, -6.76] |
| margin (points) | -0.50 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 68.29 | 71.65 | -3.36 | [-6.39, -2.25] |
| de | opus100,ud | 86.72 | 93.11 | -6.40 | [-7.27, -5.52] |
| el | opus100,ud | 93.31 | 97.31 | -3.99 | [-5.12, -2.95] |
| en | opus100,ud | 90.53 | 95.69 | -5.16 | [-6.11, -4.25] |
| es | opus100,ud | 93.60 | 96.46 | -2.85 | [-3.43, -2.30] |
| fa | opus100,ud | 74.24 | 80.07 | -5.83 | [-6.70, -4.98] |
| fi | opus100,ud | 93.64 | 96.24 | -2.60 | [-3.34, -1.88] |
| fr | ud | 98.29 | 99.44 | -1.14 | [-1.60, -0.72] |
| he | opus100,ud | 91.94 | 93.05 | -1.11 | [-1.99, -0.28] |
| hi | ersatz,opus100,ud | 81.83 | 87.52 | -5.69 | [-6.28, -5.11] |
| it | opus100,ud | 92.37 | 94.97 | -2.59 | [-3.78, -1.18] |
| ja | ersatz,opus100,ud | 77.10 | 87.48 | -10.38 | [-11.31, -9.45] |
| ko | opus100,ud | 81.56 | 89.59 | -8.04 | [-8.89, -7.16] |
| pl | ersatz,opus100,ud | 92.13 | 96.16 | -4.03 | [-4.47, -3.60] |
| ru | ud | 58.57 | 70.18 | -11.61 | [-15.68, -7.78] |
| ta | ersatz,opus100,ud | 79.58 | 88.72 | -9.14 | [-10.39, -7.97] |
| th | opus100 | 22.32 | 73.98 | -51.66 | [-54.15, -49.20] |
| tr | opus100,ud | 94.27 | 96.39 | -2.11 | [-2.57, -1.67] |
| vi | opus100,ud | 93.58 | 95.93 | -2.35 | [-2.97, -1.76] |
| zh | opus100,ud | 86.64 | 87.21 | -0.57 | [-1.42, +0.34] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-t12l/export) | 17.28 |
| macro F1 B (fastsat:sat-3l-sm:s256:fp32) | 64.59 |
| difference A-B (points) | -47.31 |
| percentile 95% CI (points) | [-48.13, -46.82] |
| margin (points) | -1.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 3.46 | 51.81 | -48.35 | [-59.27, -43.97] |
| de | opus100,ud | 4.14 | 69.41 | -65.27 | [-66.99, -63.51] |
| el | opus100,ud | 5.32 | 65.27 | -59.95 | [-62.55, -57.40] |
| en | opus100,ud | 2.23 | 68.66 | -66.42 | [-67.98, -64.88] |
| es | opus100,ud | 2.82 | 61.43 | -58.61 | [-60.21, -57.01] |
| fa | opus100,ud | 36.87 | 71.72 | -34.84 | [-36.73, -32.99] |
| fi | opus100,ud | 3.50 | 65.55 | -62.05 | [-63.73, -60.34] |
| fr | ud | 1.34 | 67.79 | -66.46 | [-68.41, -64.44] |
| he | opus100,ud | 2.08 | 62.38 | -60.30 | [-62.51, -58.02] |
| hi | ersatz,opus100,ud | 62.80 | 77.56 | -14.76 | [-15.85, -13.72] |
| it | opus100,ud | 3.01 | 58.22 | -55.21 | [-58.01, -52.34] |
| ja | ersatz,opus100,ud | 40.12 | 75.56 | -35.43 | [-37.31, -33.62] |
| ko | opus100,ud | 72.23 | 86.25 | -14.02 | [-15.05, -13.02] |
| pl | ersatz,opus100,ud | 2.73 | 61.01 | -58.28 | [-59.38, -57.19] |
| ru | ud | 6.42 | 52.07 | -45.65 | [-49.45, -41.72] |
| ta | ersatz,opus100,ud | 59.13 | 78.78 | -19.65 | [-21.31, -18.07] |
| th | opus100 | 6.53 | 48.26 | -41.73 | [-44.37, -39.06] |
| tr | opus100,ud | 24.16 | 64.60 | -40.45 | [-42.82, -38.08] |
| vi | opus100,ud | 6.17 | 50.81 | -44.65 | [-46.64, -42.71] |
| zh | opus100,ud | 0.54 | 54.67 | -54.13 | [-56.04, -52.18] |
